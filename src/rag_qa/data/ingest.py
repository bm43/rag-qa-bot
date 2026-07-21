"""
Ingestion: raw device docs / technician reports / schematics -> docs

Two decisions here that the rest of the pipeline depends on:

PDF = 1 doc per PAGE, not file

doc_id` is derived deterministically from the path. important not to mess up
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from rag_qa.schemas import Document, Modality

logger = logging.getLogger(__name__)

TEXT_EXTS = {".pdf", ".txt", ".md", ".docx"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff"}

_SLUG_UNSAFE = re.compile(r"[^a-zA-Z0-9]+")

# --- PM209 (MPMQA) ------------------------------------------------------------------
PM209_SPLITS = ("train", "val", "test")

# 'Table' regions are empty *containers*: they carry a bounding box but no `ocr_info`.
# The actual cell text lives in separate 'Text' regions positioned inside that box, so a
# table is reconstructed geometrically rather than read off the Table region itself.
PM209_TABLE_STRUCTURE = "Table"

# Vertical tolerance (pixels) for treating two regions as being on the same visual line.
# Regions are stored in annotation order, which is *mostly* reading order but places
# container regions out of sequence, so page text is re-sorted by (line band, x).
PM209_LINE_BAND = 10.0

# Joins reconstructed table cells within a row. Keeping a row on one line makes it a
# single semantic unit, so "Base cover | Palm-rest assembly | M2.5x13 | 6" preserves the
# component -> screw-type association that row-major flattening destroys.
PM209_CELL_SEPARATOR = " | "

# Minimum vertical overlap (as a fraction of the shorter box) for two cells to count as
# the same table row. Rows are grouped by box overlap rather than by rounding y into
# fixed bins: cell heights vary 2x within one row, and fixed bins split cells that are
# only a few pixels apart whenever they straddle a bucket edge.
PM209_ROW_OVERLAP = 0.5

_PM209_PAGE_SUFFIX = re.compile(r"_(\d+)$")


def make_doc_id(path: Path, root: Path) -> str:
    """Stable, filesystem-independent id from a file's path relative to the corpus root."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = Path(path.name)
    return _SLUG_UNSAFE.sub("-", rel.with_suffix("").as_posix()).strip("-").lower()


def _is_ignorable(path: Path) -> bool:
    """Skip OS/archive cruft that would otherwise become junk documents."""
    parts = path.parts
    if any(p.startswith(".") for p in parts):          # .DS_Store, dotdirs
        return True
    return "__MACOSX" in parts                          # zip extraction artifact


def ingest_directory(raw_dir: str | Path, ocr_enabled: bool = True) -> list[Document]:
    """Walk `raw_dir`, dispatch each file by extension, return parsed documents.

    Files are processed in sorted order for reproducibility. A file that fails to parse
    is logged and skipped rather than aborting the run — one corrupt PDF should not cost
    you the other 208 manuals.
    """
    root = Path(raw_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"raw_dir does not exist: {root}")

    documents: list[Document] = []
    skipped: dict[str, int] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file() or _is_ignorable(path):
            continue

        ext = path.suffix.lower()
        try:
            if ext in TEXT_EXTS:
                documents.extend(parse_text_file(path, root))
            elif ext in IMAGE_EXTS:
                documents.append(parse_image_file(path, root, ocr_enabled))
            else:
                skipped[ext or "<none>"] = skipped.get(ext or "<none>", 0) + 1
        except Exception as exc:  # noqa: BLE001 - resilience is the point here
            logger.warning("skipping %s: %s", path, exc)
            skipped["<failed>"] = skipped.get("<failed>", 0) + 1

    if skipped:
        logger.info("ingest skipped by extension: %s", skipped)
    logger.info("ingested %d documents from %s", len(documents), root)
    return documents


def parse_text_file(path: Path, root: Path | None = None) -> list[Document]:
    """Extract text from a PDF/txt/md/docx.

    Returns a *list* because PDFs produce one `Document` per page (see module docstring).
    Non-paginated formats return a single-element list.
    """
    root = root or path.parent
    ext = path.suffix.lower()

    if ext == ".pdf":
        return _parse_pdf(path, root)
    if ext in {".txt", ".md"}:
        return _parse_plaintext(path, root)
    if ext == ".docx":
        return _parse_docx(path, root)
    raise ValueError(f"unsupported text extension: {ext}")


def _parse_pdf(path: Path, root: Path) -> list[Document]:
    """One `Document` per page, carrying `page_no` for downstream label joins."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    base_id = make_doc_id(path, root)
    num_pages = len(reader.pages)
    documents: list[Document] = []

    for page_no, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            # Scanned/image-only page: no embedded text layer. Real content may still be
            # there visually, recoverable only via OCR — see _ocr_image.
            logger.debug("no extractable text on %s p%d", path.name, page_no)
            continue
        documents.append(
            Document(
                doc_id=f"{base_id}::p{page_no}",
                source_path=str(path),
                modality=Modality.TEXT,
                text=text,
                metadata={"page_no": page_no, "num_pages": num_pages, "format": "pdf"},
            )
        )

    if not documents:
        logger.warning("%s: no extractable text on any of %d pages (scanned?)", path, num_pages)
    return documents


def _parse_plaintext(path: Path, root: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [
        Document(
            doc_id=make_doc_id(path, root),
            source_path=str(path),
            modality=Modality.TEXT,
            text=text,
            metadata={"format": path.suffix.lower().lstrip(".")},
        )
    ]


def _parse_docx(path: Path, root: Path) -> list[Document]:
    try:
        import docx  # python-docx
    except ImportError as exc:
        raise ImportError(
            "python-docx is required for .docx files; install it or remove .docx from TEXT_EXTS"
        ) from exc

    text = "\n".join(p.text for p in docx.Document(str(path)).paragraphs).strip()
    if not text:
        return []
    return [
        Document(
            doc_id=make_doc_id(path, root),
            source_path=str(path),
            modality=Modality.TEXT,
            text=text,
            metadata={"format": "docx"},
        )
    ]


def parse_image_file(path: Path, root: Path | None = None, ocr_enabled: bool = True) -> Document:
    """Wrap a schematic image as an IMAGE `Document`, OCR'ing labels if enabled.

    `image_path` is always set (CLIP consumes it in milestone 4); `text` holds OCR'd
    callouts when available, so a schematic is reachable by both dense text search and
    image retrieval.
    """
    root = root or path.parent
    return Document(
        doc_id=make_doc_id(path, root),
        source_path=str(path),
        modality=Modality.IMAGE,
        text=_ocr_image(path) if ocr_enabled else "",
        image_path=str(path),
        metadata={"format": path.suffix.lower().lstrip(".")},
    )


def _ocr_image(path: Path) -> str:
    """OCR an image, returning "" if OCR is unavailable.

    NOTE: pytesseract and the tesseract binary are NOT installed in the milestone-1
    environment, so this currently returns "" for every image. Schematics still ingest
    (image_path is set), they simply carry no searchable text yet. Install both to enable:
        pip install pytesseract && brew install tesseract
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        logger.debug("pytesseract unavailable; no OCR text for %s", path.name)
        return ""

    try:
        with Image.open(path) as img:
            return pytesseract.image_to_string(img).strip()
    except Exception as exc:  # noqa: BLE001 - a tesseract failure must not abort ingest
        logger.warning("OCR failed for %s: %s", path, exc)
        return ""


# ======================================================================================
# PM209 (MPMQA) loader
# ======================================================================================
# PM209 is NOT ingestible by `ingest_directory`: its 10,018 manual pages are stored as
# .jpg page images with no text layer, so a filesystem walk yields 10,018 empty IMAGE
# documents. The text lives in the JSONL annotations, where each line is one page holding
# pre-extracted per-region OCR words. So the JSONL is the source of truth and the images
# are a side-channel (kept on Document.image_path for the multimodal stage).
#
# Retrieval unit is the PAGE: one Document per page, text = its regions concatenated in
# reading order. Individual regions average only ~13 words ('English', 'SAFETY
# INFORMATION'), too small to embed meaningfully, whereas a page averages ~280 words.
# Every region is preserved in metadata["regions"], so region-level labels can still be
# joined later without re-parsing.


def _pm209_region_text(region: dict) -> str:
    """Join a region's OCR words into a string; "" for image/table regions."""
    return " ".join(w["word"] for w in region.get("ocr_info") or [])


def _pm209_reading_order(regions: list[dict]) -> list[dict]:
    """Sort regions top-to-bottom, then left-to-right within a line band."""
    return sorted(regions, key=lambda r: _pm209_sort_key(r["shape"]))


def _pm209_sort_key(shape: dict) -> tuple[int, float]:
    """Reading-order key: line band first, then horizontal position."""
    return (round(shape["y"] / PM209_LINE_BAND), shape["x"])


def _vertical_overlap_ratio(a: dict, b: dict) -> float:
    """Fraction of the shorter box's height that overlaps the other box vertically."""
    overlap = min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"])
    if overlap <= 0:
        return 0.0
    shorter = min(a["height"], b["height"])
    return overlap / shorter if shorter > 0 else 0.0


def _pm209_group_rows(cells: list[dict]) -> list[list[dict]]:
    """Group table cells into visual rows by vertical overlap.

    Each row is anchored on its first (topmost) cell and later cells are compared against
    that anchor rather than against the row's growing extent — otherwise one unusually
    tall cell would chain two adjacent rows together.
    """
    rows: list[dict] = []
    for cell in sorted(cells, key=lambda c: (c["shape"]["y"], c["shape"]["x"])):
        for row in rows:
            if _vertical_overlap_ratio(cell["shape"], row["anchor"]) >= PM209_ROW_OVERLAP:
                row["cells"].append(cell)
                break
        else:
            rows.append({"anchor": cell["shape"], "cells": [cell]})
    return [sorted(r["cells"], key=lambda c: c["shape"]["x"]) for r in rows]


def _contains(outer: dict, inner: dict) -> bool:
    """True if `inner`'s center point falls within `outer`'s box.

    Center-point containment rather than full overlap: cell boxes routinely extend a few
    pixels past a table's border, and requiring full containment would drop those cells.
    """
    cx = inner["x"] + inner["width"] / 2
    cy = inner["y"] + inner["height"] / 2
    return (
        outer["x"] <= cx <= outer["x"] + outer["width"]
        and outer["y"] <= cy <= outer["y"] + outer["height"]
    )


def _pm209_reconstruct_tables(regions: list[dict]) -> tuple[list[dict], set[str]]:
    """Rebuild tables from their scattered cell regions.

    Returns the reconstructed table blocks (each with its own shape, so it can be placed
    in reading order alongside normal regions) and the set of region ids consumed as
    cells. Callers MUST exclude the consumed ids from the normal text flow, or every cell
    is emitted twice — once inside its row and once as a loose line.
    """
    tables = [r for r in regions if r["structure"] == PM209_TABLE_STRUCTURE]
    if not tables:
        return [], set()

    assignments: dict[str, list[dict]] = {t["id"]: [] for t in tables}
    consumed: set[str] = set()

    for region in regions:
        if region["structure"] == PM209_TABLE_STRUCTURE or not _pm209_region_text(region):
            continue
        containing = [t for t in tables if _contains(t["shape"], region["shape"])]
        if not containing:
            continue
        # Nested tables: assign the cell to the tightest enclosing one.
        best = min(containing, key=lambda t: t["shape"]["width"] * t["shape"]["height"])
        assignments[best["id"]].append(region)
        consumed.add(region["id"])

    blocks: list[dict] = []
    for table in tables:
        cells = assignments[table["id"]]
        if not cells:
            # Container with no text inside — a purely graphical table, nothing to rebuild.
            continue
        lines = [
            PM209_CELL_SEPARATOR.join(_pm209_region_text(c) for c in row)
            for row in _pm209_group_rows(cells)
        ]
        blocks.append(
            {
                "shape": table["shape"],
                "text": "\n".join(lines),
                "region_ids": [c["id"] for c in cells],
                "num_rows": len(lines),
                "num_cells": len(cells),
            }
        )

    return blocks, consumed


def parse_pm209_page(record: dict, root: Path, split: str | None = None) -> Document | None:
    """Convert one PM209 JSONL record into a page-level `Document`.

    Returns None for pages whose regions are all non-textual (pure diagram pages) — they
    would otherwise enter the index as empty documents that match nothing.
    """
    regions = record.get("bounding_boxes") or []
    table_blocks, consumed = _pm209_reconstruct_tables(regions)

    # Emit units = loose text regions + reconstructed table blocks, interleaved by
    # position so a table appears where it actually sits on the page. Each unit keeps the
    # region ids it came from: a whole table collapses into ONE unit, so chunking can
    # split between units without ever cutting a reconstructed table row in half.
    units: list[tuple[tuple[int, float], str, list[str]]] = [
        (_pm209_sort_key(r["shape"]), _pm209_region_text(r), [r["id"]])
        for r in regions
        if r["id"] not in consumed and _pm209_region_text(r)
    ]
    units += [
        (_pm209_sort_key(b["shape"]), b["text"], b["region_ids"]) for b in table_blocks
    ]
    units.sort(key=lambda u: u[0])

    region_meta = [
        {
            "id": r["id"],
            "structure": r["structure"],
            "text": _pm209_region_text(r),
            "in_table": r["id"] in consumed,
        }
        for r in _pm209_reading_order(regions)
    ]

    page_text = "\n".join(text for _, text, _ids in units).strip()
    if not page_text:
        logger.debug("%s: no textual regions, skipping", record["id"])
        return None

    page_id = record["id"]
    manual_id = _PM209_PAGE_SUFFIX.sub("", page_id)
    page_match = _PM209_PAGE_SUFFIX.search(page_id)
    image_path = root / record["image_filename"]

    return Document(
        doc_id=page_id,
        source_path=str(image_path),
        modality=Modality.TEXT,          # text is the retrieval signal; image is auxiliary
        text=page_text,
        image_path=str(image_path),
        metadata={
            "dataset": "pm209",
            "manual_id": manual_id,
            "page_no": int(page_match.group(1)) if page_match else None,
            "split": split,
            "num_regions": len(regions),
            "num_text_regions": sum(1 for r in region_meta if r["text"]),
            "num_tables": len(table_blocks),
            "table_rows": sum(b["num_rows"] for b in table_blocks),
            "regions": region_meta,      # region ids -> text, for label joins
            # Reading-order emit units; chunking packs these without splitting one.
            "units": [{"text": t, "region_ids": ids} for _key, t, ids in units],
        },
    )


def load_pm209(
    pm209_root: str | Path,
    splits: tuple[str, ...] = PM209_SPLITS,
    manual_ids: set[str] | None = None,
) -> list[Document]:
    """Load PM209 pages as `Document`s, optionally restricted to specific manuals.

    `manual_ids` filters to given manuals (e.g. a frozen corpus slice). Lines are cheaply
    pre-filtered by substring before JSON parsing — records average ~35 KB and train.jsonl
    is 246 MB, so parsing every line to load one manual would be needlessly slow.
    """
    root = Path(pm209_root)
    data_dir = root / "data"
    if not data_dir.is_dir():
        raise NotADirectoryError(f"expected PM209 data/ dir at {data_dir}")

    documents: list[Document] = []
    empty_pages = 0

    for split in splits:
        path = data_dir / f"{split}.jsonl"
        if not path.exists():
            logger.warning("missing split file: %s", path)
            continue

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if manual_ids and not any(m in line for m in manual_ids):
                    continue
                record = json.loads(line)
                if manual_ids and _PM209_PAGE_SUFFIX.sub("", record["id"]) not in manual_ids:
                    continue  # substring pre-filter can over-match; confirm exactly
                doc = parse_pm209_page(record, root, split)
                if doc is None:
                    empty_pages += 1
                else:
                    documents.append(doc)

    documents.sort(key=lambda d: (d.metadata["manual_id"], d.metadata["page_no"] or 0))
    logger.info(
        "loaded %d PM209 pages from %s (%d pages had no text)",
        len(documents), ", ".join(splits), empty_pages,
    )
    return documents
