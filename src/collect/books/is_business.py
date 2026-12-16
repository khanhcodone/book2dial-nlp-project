from __future__ import annotations

import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any
from bs4 import BeautifulSoup, Tag

from src.collect.openstax_parser import clean_text

SKIP_TAGS = ("table", "img", "figure", "svg", "pre", "code", "script", "style")
SKIP_SECTION_TITLES = {
    "summary",
    "key takeaways",
    "exercises",
    "study questions",
    "references",
    "learning objectives",
    "introduction",
}


def _strip_noise(root: Tag) -> None:
    for tag in root.find_all(list(SKIP_TAGS)):
        tag.decompose()


def _resolve_spine_docs(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """Return ordered list of (zip_member_path, manifest_id) from EPUB OPF spine."""
    container_xml = ET.fromstring(zf.read("META-INF/container.xml"))
    rootfile_el = container_xml.find(".//{*}rootfile")
    if rootfile_el is None or not rootfile_el.attrib.get("full-path"):
        return []

    opf_path = rootfile_el.attrib["full-path"]
    opf_dir = posixpath.dirname(opf_path)
    opf_xml = ET.fromstring(zf.read(opf_path))

    manifest: dict[str, tuple[str, str]] = {}
    for item in opf_xml.findall(".//{*}manifest/{*}item"):
        item_id = item.attrib.get("id", "")
        href = item.attrib.get("href", "")
        media_type = item.attrib.get("media-type", "")
        if item_id and href:
            resolved = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else posixpath.normpath(href)
            manifest[item_id] = (resolved, media_type)

    ordered_docs: list[tuple[str, str]] = []
    for itemref in opf_xml.findall(".//{*}spine/{*}itemref"):
        idref = itemref.attrib.get("idref", "")
        if idref in manifest:
            member_path, media_type = manifest[idref]
            if "html" in media_type or member_path.endswith((".xhtml", ".html", ".htm")):
                if member_path not in {p for p, _ in ordered_docs}:
                    ordered_docs.append((member_path, idref))
    return ordered_docs


def _extract_heading_label(heading_tag: Tag) -> str:
    txt = clean_text(heading_tag.get_text(" ", strip=True))
    return re.sub(r"^\d+(\.\d+)*[\s:.-]+", "", txt).strip() or txt


def _parse_single_chapter_html(html_bytes: bytes, fallback_title: str) -> dict[str, Any]:
    soup = BeautifulSoup(html_bytes, "lxml")
    body = soup.body or soup
    _strip_noise(body)

    headings = body.find_all(["h1", "h2", "h3"])
    chapter_title = clean_text(headings[0].get_text(" ", strip=True)) if headings else fallback_title

    objectives: list[str] = []
    introduction_parts: list[str] = []
    summary_parts: list[str] = []
    bold_terms: list[str] = []
    seen_bold: set[str] = set()

    for b_tag in body.find_all(["b", "strong"]):
        term = clean_text(b_tag.get_text(" ", strip=True))
        key = term.lower()
        if 2 <= len(term) <= 100 and key not in seen_bold:
            seen_bold.add(key)
            bold_terms.append(term)

    sections: list[dict[str, str]] = []
    current_mode: str = "body"
    current_sec_title: str | None = None
    current_sec_paras: list[str] = []

    def flush_section() -> None:
        nonlocal current_sec_title, current_sec_paras
        if current_sec_title and current_sec_paras:
            joined = "\n\n".join(current_sec_paras).strip()
            if joined:
                sections.append({"title": current_sec_title, "text": joined})
        current_sec_title = None
        current_sec_paras = []

    for el in body.find_all(["h1", "h2", "h3", "p"], recursive=True):
        if el.name in ("h1", "h2", "h3"):
            flush_section()
            label = clean_text(el.get_text(" ", strip=True))
            norm_label = re.sub(r"[^a-z0-9\s]+", "", label.lower()).strip()
            if "learning objective" in norm_label or norm_label == "objectives":
                current_mode = "objectives"
            elif "introduction" in norm_label:
                current_mode = "introduction"
            elif "summary" in norm_label or "key takeaway" in norm_label:
                current_mode = "summary"
            elif norm_label in SKIP_SECTION_TITLES:
                current_mode = "skip"
            else:
                current_mode = "section"
                current_sec_title = _extract_heading_label(el)
                current_sec_paras = []
        elif el.name == "p":
            if el.find_parent(["h1", "h2", "h3", "table", "figure", "pre", "code"]):
                continue
            txt = clean_text(el.get_text(" ", strip=True))
            if not txt:
                continue
            if current_mode == "objectives":
                objectives.append(txt)
            elif current_mode == "introduction":
                introduction_parts.append(txt)
            elif current_mode == "summary":
                summary_parts.append(txt)
            elif current_mode == "section":
                current_sec_paras.append(txt)
            elif current_mode == "skip":
                continue
            else:
                current_sec_title = current_sec_title or chapter_title
                current_sec_paras.append(txt)

    flush_section()

    if not sections:
        fallback_paras = [
            clean_text(p.get_text(" ", strip=True))
            for p in body.find_all("p")
            if not p.find_parent(list(SKIP_TAGS)) and clean_text(p.get_text(" ", strip=True))
        ]
        if fallback_paras:
            sections.append({"title": chapter_title, "text": "\n\n".join(fallback_paras)})

    return {
        "title": chapter_title,
        "objectives": objectives,
        "introduction": "\n\n".join(introduction_parts).strip(),
        "summary": "\n\n".join(summary_parts).strip(),
        "bold_terms": bold_terms,
        "concepts": [],
        "sections": sections,
    }


def extract_chapters(epub_path: Path) -> list[dict[str, Any]]:
    """Extract chapter dicts from an EPUB where each chapter is its own document file."""
    chapters: list[dict[str, Any]] = []
    with zipfile.ZipFile(epub_path, "r") as zf:
        spine_docs = _resolve_spine_docs(zf)
        if not spine_docs:
            html_members = sorted(
                name
                for name in zf.namelist()
                if name.lower().endswith((".xhtml", ".html", ".htm"))
                and "toc" not in Path(name).stem.lower()
                and "nav" not in Path(name).stem.lower()
            )
            spine_docs = [(m, Path(m).stem) for m in html_members]

        for idx, (member_path, _) in enumerate(spine_docs, start=1):
            stem_lower = Path(member_path).stem.lower()
            if any(k in stem_lower for k in ("cover", "titlepage", "copyright", "contents", "toc", "nav")):
                continue
            try:
                raw_bytes = zf.read(member_path)
            except KeyError:
                continue
            chap = _parse_single_chapter_html(raw_bytes, fallback_title=f"Chapter {idx}")
            if chap["sections"] or chap["introduction"] or chap["summary"]:
                chapters.append(chap)

    return chapters
