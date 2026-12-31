"""Adapter for Telecommunications and Networking (Mitra et al., 2023, EPUB)."""

from __future__ import annotations

import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

SOURCE_METADATA = {
    "book": "Telecommunications and Networking",
    "authors": "Mitra et al.",
    "year": 2023,
    "license": "CC BY-NC-SA 4.0",
    "url": "",
    "no_ai_ban_confirmed": False,
    "notes": "Has chapter objectives; missing intro/summary/key terms; exclude 6 HTML files with ChatGPT paste.",
}

# Điền tên/đường dẫn 6 file HTML dán từ ChatGPT sau khi kiểm tra mục lục EPUB.
EXCLUDED_CHAPTER_FILES: set[str] = set()

SKIP_TAGS = ("table", "img", "figure", "svg", "pre", "code", "script", "style")
SPACE_RE = re.compile(r"\s+")


def _resolve_spine_docs(zf: zipfile.ZipFile) -> list[str]:
    container_xml = ET.fromstring(zf.read("META-INF/container.xml"))
    rootfile = container_xml.find(".//{*}rootfile")
    if rootfile is None or not rootfile.attrib.get("full-path"):
        return []

    opf_path = rootfile.attrib["full-path"]
    opf_dir = posixpath.dirname(opf_path)
    opf_xml = ET.fromstring(zf.read(opf_path))

    manifest: dict[str, str] = {}
    for item in opf_xml.findall(".//{*}manifest/{*}item"):
        item_id = item.attrib.get("id", "")
        href = item.attrib.get("href", "")
        if item_id and href:
            resolved = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else posixpath.normpath(href)
            manifest[item_id] = resolved

    docs: list[str] = []
    for itemref in opf_xml.findall(".//{*}spine/{*}itemref"):
        idref = itemref.attrib.get("idref", "")
        member = manifest.get(idref)
        if member and member not in EXCLUDED_CHAPTER_FILES:
            docs.append(member)
    return docs


def extract_chapters(epub_path: Path, book_id: str = "telecom_networking") -> list[dict[str, Any]]:
    """Extract chapter/section records expected by src.collect.book_parser."""
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(epub_path) as zf:
        available = set(zf.namelist())
        members = _resolve_spine_docs(zf)
        for idx, member in enumerate(members, start=1):
            if member not in available:
                continue
            soup = BeautifulSoup(zf.read(member), "html.parser")
            for tag in soup.find_all(list(SKIP_TAGS)):
                tag.decompose()
            heading_el = soup.find(["h1", "h2", "h3"])
            title = SPACE_RE.sub(" ", heading_el.get_text(" ", strip=True)).strip() if heading_el else Path(member).stem
            paragraphs: list[dict[str, str]] = []
            for p_idx, p in enumerate(soup.find_all("p"), start=1):
                cleaned = SPACE_RE.sub(" ", p.get_text(" ", strip=True)).strip()
                if cleaned:
                    paragraphs.append({"id": f"{book_id}_d{idx}_p{p_idx}", "context": cleaned})
            if not paragraphs:
                continue
            records.append(
                {
                    "title": SOURCE_METADATA["book"],
                    "section_title": title,
                    "chapter_file": member,
                    "paragraphs": paragraphs,
                    "chapter_learning_objectives": [],
                    "chapter_summary": "",
                    "chapter_introduction": "",
                    "bold_terms": [],
                    "chapter_concept": [],
                    "source": dict(SOURCE_METADATA),
                }
            )
    return records
