"""Adapter for "Information Systems for Business and Beyond" (2019, Pressbooks EPUB)."""
from __future__ import annotations

import posixpath
import re
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any
from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from src.collect.openstax_parser import clean_text

SKIP_TAGS = ("table", "img", "figure", "svg", "pre", "code", "script", "style")
SKIP_SECTION_TITLES = {
    "exercises",
    "study questions",
    "references",
    "learning objectives",
    "index",
    "glossary",
    "lab",
    "labs",
}
FOOTNOTE_MARK = re.compile(r"\s*\[\s*\d+\s*\]")
MAX_BOLD_TERM_WORDS = 6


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


def _pop_chapter_title(body: Tag) -> str:
    """Return the chapter title and remove its heading block (it also holds the bare number)."""
    title_tag = body.find(class_="chapter-title")
    if title_tag is None:
        return ""
    title = clean_text(title_tag.get_text(" ", strip=True))
    (body.find(class_="chapter-title-wrap") or title_tag).decompose()
    return title


def _pop_objectives(body: Tag) -> list[str]:
    """Return the items of the learning objectives box and remove the box from the body."""
    objectives: list[str] = []
    for box in body.find_all(class_="textbox--learning-objectives"):
        for item in box.find_all("li"):
            txt = clean_text(item.get_text(" ", strip=True)).rstrip(";.")
            txt = re.sub(r";\s*and$", "", txt).strip()
            if txt:
                objectives.append(txt)
        box.decompose()
    return objectives


def _block_text(el: Tag) -> str:
    """Return the text of a <p> or <li>, or "" when an enclosing <li> already provides it."""
    if el.find_parent(["h1", "h2", "h3"]):
        return ""
    if el.name == "li" and el.find("p"):
        return ""  # its <p> children are visited on their own
    if any(not parent.find("p") for parent in el.find_parents("li")):
        return ""  # nested item, already part of the outer item's text
    return clean_text(FOOTNOTE_MARK.sub("", el.get_text(" ", strip=True)))


def _bold_terms(el: Tag) -> list[str]:
    """Return short bold phrases; numbering and full bold sentences are not terms."""
    terms = []
    for tag in el.find_all(["b", "strong"]):
        term = clean_text(tag.get_text(" ", strip=True)).strip(" .,:;")
        if re.search(r"[A-Za-z]{2}", term) and len(term.split()) <= MAX_BOLD_TERM_WORDS:
            terms.append(term)
    return terms


def _parse_single_chapter_html(html_bytes: bytes) -> dict[str, Any] | None:
    """Parse one chapter document; return None for front matter, part pages and the index."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html_bytes, "lxml")
    body = soup.body or soup
    chapter_title = _pop_chapter_title(body)
    if not chapter_title:
        return None
    _strip_noise(body)
    objectives = _pop_objectives(body)

    introduction_parts: list[str] = []
    summary_parts: list[str] = []
    bold_terms: dict[str, str] = {}  # lower-case key -> first spelling, in reading order
    sections: list[dict[str, str]] = []
    mode = "section"
    skip_level = 0
    section_title = chapter_title  # text before the first heading, if any
    section_parts: list[str] = []

    def flush_section() -> None:
        if section_parts:
            sections.append({"title": section_title, "text": "\n\n".join(section_parts)})
            section_parts.clear()

    for el in body.find_all(["h1", "h2", "h3", "p", "li"]):
        if el.name in ("h1", "h2", "h3"):
            label = _extract_heading_label(el)
            if not label:
                continue
            level = int(el.name[1])
            if mode == "skip" and level > skip_level:
                continue  # sub-heading inside a skipped part such as Exercises or Labs
            flush_section()
            norm_label = re.sub(r"[^a-z0-9\s]+", "", label.lower()).strip()
            if norm_label == "introduction":
                mode = "introduction"
            elif norm_label in ("summary", "key takeaways"):
                mode = "summary"
            elif norm_label in SKIP_SECTION_TITLES:
                mode = "skip"
                skip_level = level
            else:
                mode = "section"
                section_title = label
            continue

        if mode == "skip":
            continue
        txt = _block_text(el)
        if not txt:
            continue
        if mode == "introduction":
            introduction_parts.append(txt)
        elif mode == "summary":
            summary_parts.append(txt)
        else:
            section_parts.append(txt)
        for term in _bold_terms(el):
            bold_terms.setdefault(term.lower(), term)

    flush_section()

    return {
        "title": chapter_title,
        "objectives": objectives,
        "introduction": "\n\n".join(introduction_parts),
        "summary": "\n\n".join(summary_parts),
        "bold_terms": list(bold_terms.values()),
        "concepts": [],
        "sections": sections,
    }


def extract_chapters(epub_path: Path) -> list[dict[str, Any]]:
    """Extract chapter dicts; every chapter of this book is its own document in the spine."""
    chapters: list[dict[str, Any]] = []
    with zipfile.ZipFile(epub_path, "r") as zf:
        for member_path, _ in _resolve_spine_docs(zf):
            chap = _parse_single_chapter_html(zf.read(member_path))
            if chap is not None and chap["sections"]:
                chapters.append(chap)
    if not chapters:
        raise ValueError(f"No chapter found in {epub_path}: this adapter expects class 'chapter-title'.")
    return chapters
