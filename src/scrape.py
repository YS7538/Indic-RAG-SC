"""Collect source text while retaining enough provenance to reproduce the corpus."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader


# These are deliberately easy to replace: government information architectures change.
DEFAULT_SOURCES = {
    "pm_kisan": "https://pmkisan.gov.in/",
    "ayushman_bharat": "https://nha.gov.in/PM-JAY",
}


def detect_language(text: str) -> str:
    """Return a coarse label so downstream analysis knows the source language mix.

    A source page may be bilingual; labelling it `mixed` is more honest than forcing
    it into Hindi or English before individual chunks can be inspected.
    """
    devanagari = len(re.findall(r"[\u0900-\u097F]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if devanagari and latin:
        return "mixed"
    if devanagari:
        return "hindi"
    return "english"


def extract_html_text(html: str) -> str:
    """Extract readable text from HTML, excluding navigation that pollutes retrieval."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()
    return "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())


def extract_pdf_text(path: Path) -> str:
    """Read text-layer PDFs; scanned PDFs need OCR before entering this pipeline."""
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_local_source(path: Path) -> str:
    """Load a saved HTML/PDF source, enabling reproducible work when a site blocks bots."""
    if path.suffix.lower() == ".pdf":
        return extract_pdf_text(path)
    return extract_html_text(path.read_text(encoding="utf-8", errors="replace"))


def download_source(url: str, timeout_seconds: int = 30) -> tuple[str, str]:
    """Download a source and return its text plus content type for PDF detection."""
    response = requests.get(
        url,
        headers={"User-Agent": "IndicRAG-SC research project contact: replace-with-your-email"},
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "").lower()
    if "pdf" in content_type or url.lower().endswith(".pdf"):
        # pypdf reads paths, so use an isolated temporary file rather than polluting data/.
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(response.content)
        try:
            return extract_pdf_text(temporary_path), content_type
        finally:
            temporary_path.unlink(missing_ok=True)
    return extract_html_text(response.text), content_type


def collect_source(scheme: str, location: str, is_local: bool = False) -> dict[str, Any]:
    """Create one raw record in a stable schema, regardless of URL or local input."""
    if is_local:
        text = read_local_source(Path(location))
        url = Path(location).resolve().as_uri()
    else:
        text, _ = download_source(location)
        url = location
    return {"source": scheme, "url": url, "language": detect_language(text), "raw_text": text}


def write_raw_records(records: list[dict[str, Any]], output_path: Path) -> None:
    """Write a JSON array so a reader can inspect every raw source in one file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_source_argument(values: list[str]) -> dict[str, str]:
    """Parse `scheme=location` CLI values without hiding malformed experiment inputs."""
    parsed = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected scheme=location, got: {value}")
        scheme, location = value.split("=", 1)
        parsed[scheme] = location
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect official scheme source text.")
    parser.add_argument("--source", action="append", default=[], help="scheme=https://... (repeatable)")
    parser.add_argument("--local", action="append", default=[], help="scheme=path/to/file.html_or.pdf")
    parser.add_argument("--output", default="data/raw_sources.json")
    args = parser.parse_args()

    web_sources = parse_source_argument(args.source)
    local_sources = parse_source_argument(args.local)
    if not web_sources and not local_sources:
        web_sources = DEFAULT_SOURCES
    records = [collect_source(scheme, url) for scheme, url in web_sources.items()]
    records.extend(collect_source(scheme, path, is_local=True) for scheme, path in local_sources.items())
    write_raw_records(records, Path(args.output))
    print(f"Saved {len(records)} raw source record(s) to {args.output}")


if __name__ == "__main__":
    main()
