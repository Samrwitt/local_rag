"""Turn one file into text plus interpreted time and place signals.

Text comes from the file itself when it has a text layer. Photos and
scanned PDFs go through Tesseract. OCR is interpreted into city, country,
language, and trip roles — not stored as raw OCR alone.

Videos are not opened frame-by-frame. Only container metadata (headers/tags)
is decoded into searchable trip data.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image

from local_rag.geo import country_at, nearest_city
from local_rag.place import interpret_place

TEXT_EXT = {".txt", ".md", ".markdown", ".csv", ".json", ".html", ".htm", ".rst", ".log"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".gif", ".heic", ".heif"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".aiff", ".opus"}

MAX_TEXT_CHARS = 200_000
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P_NS = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
SS_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


@dataclass
class Extracted:
    kind: str
    text: str = ""
    captured_at: str | None = None
    time_source: str | None = None
    country: str | None = None
    city: str | None = None
    language: str | None = None
    roles: list[str] = field(default_factory=list)
    venues: list[str] = field(default_factory=list)
    place_source: str | None = None
    lat: float | None = None
    lon: float | None = None
    warnings: list[str] = field(default_factory=list)
    ocr_used: bool = False
    interpreted: str = ""
    enrichment: dict = field(default_factory=dict)
    device: str | None = None
    duration: float | None = None
    content_hash: str | None = None


def kind_for(path: Path) -> str | None:
    """Return a content kind, or None when only filesystem metadata is available."""
    ext = path.suffix.lower()
    if ext in TEXT_EXT:
        return "text"
    if ext == ".pdf":
        return "pdf"
    if ext == ".docx":
        return "docx"
    if ext == ".pptx":
        return "pptx"
    if ext in {".xlsx", ".xlsm"}:
        return "xlsx"
    if ext in IMAGE_EXT:
        return "image"
    if ext in VIDEO_EXT:
        return "video"
    if ext in AUDIO_EXT:
        return "audio"
    return None


def extract(path: Path) -> Extracted:
    kind = kind_for(path)
    if kind is None:
        return _extract_other(path)
    from local_rag.ops.limits import prefer_native_documents
    # Fast mode must not instantiate a large document model before trying native parsers.
    if kind in {"pdf", "docx", "pptx", "xlsx"} and not prefer_native_documents():
        docling_result = _try_docling(path, kind)
        if docling_result is not None:
            return _apply_place(docling_result, path.name)
    if kind == "text":
        result = _extract_text(path)
    elif kind == "pdf":
        result = _extract_pdf(path)
    elif kind == "docx":
        result = _extract_docx(path)
    elif kind == "pptx":
        result = _extract_pptx(path)
    elif kind == "xlsx":
        result = _extract_xlsx(path)
    elif kind == "image":
        result = _extract_image(path)
    elif kind in {"video", "audio"}:
        result = _extract_video(path)
        result.kind = kind
    else:
        result = _extract_other(path)
    if kind in {'pdf','docx','pptx','xlsx'}:
        result.enrichment={**(result.enrichment or {}),'extractor':'native','extraction_mode':'fast_native' if prefer_native_documents() else 'native_fallback'}
    return _apply_place(result, path.name)


def _try_docling(path: Path, kind: str) -> Extracted | None:
    """Use Docling when installed; return None so callers keep legacy parsers."""
    try:
        from local_rag.models.docling_extract import extract_with_docling
    except ImportError:
        return None
    packed = extract_with_docling(path)
    if packed is None:
        return None
    text, enrichment, warnings = packed
    from local_rag.structured import structured_enrichment

    captured, source = _date_from_text(text)
    if captured is None:
        captured, source = _time_from_mtime(path)
    enrichment = {**enrichment, **structured_enrichment(text)}
    return Extracted(
        kind=kind,
        text=text,
        captured_at=captured,
        time_source=source,
        warnings=warnings,
        enrichment=enrichment,
    )


def _extract_other(path: Path) -> Extracted:
    """Filesystem metadata card only — no content analysis."""
    warnings = ["metadata only — content extraction not available for this type"]
    captured_at = None
    time_source = None
    try:
        st = path.stat()
        from datetime import datetime, timezone

        captured_at = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).date().isoformat()
        time_source = "filesystem"
    except OSError as exc:
        warnings.append(str(exc))
    return Extracted(kind="other", captured_at=captured_at, time_source=time_source, warnings=warnings)


def _apply_place(result: Extracted, name: str) -> Extracted:
    gps_city = None
    if result.lat is not None and result.lon is not None:
        near = nearest_city(result.lat, result.lon, country=result.country)
        if near:
            gps_city = near["city"]
            enrichment = dict(result.enrichment or {})
            enrichment["nearest_city"] = near
            result.enrichment = enrichment
    place = interpret_place(
        result.text,
        path_name=name,
        gps_country=result.country,
        gps_city=gps_city,
    )
    if place.country:
        result.country = place.country
    # Prefer text/path city when present; otherwise use GPS nearest-city approx.
    result.city = place.city or gps_city
    result.language = place.language
    result.roles = place.roles
    result.venues = place.venues
    result.place_source = place.place_source or ("gps_nearest_city" if gps_city and not place.city else place.place_source)
    if gps_city and not place.city:
        result.place_source = "gps_nearest_city"
    result.interpreted = "\n".join(place.summary_lines)
    place_enrichment = place.enrichment if hasattr(place, "enrichment") else {}
    merged = dict(result.enrichment or {})
    merged.update(place_enrichment)
    result.enrichment = merged
    return result


def _date_from_text(text: str) -> tuple[str | None, str | None]:
    match = re.search(r"\b((?:19|20)\d{2})[-/.](\d{2})[-/.](\d{2})\b", text or "")
    if match:
        year, month, day = (int(part) for part in match.groups())
        try:
            return datetime(year, month, day).isoformat(timespec="seconds"), "document"
        except ValueError:
            pass
    year_only = re.search(r"\b((?:19|20)\d{2})\b", text or "")
    if year_only:
        try:
            return datetime(int(year_only.group(1)), 1, 1).isoformat(timespec="seconds"), "document"
        except ValueError:
            return None, None
    return None, None


def _extract_text(path: Path) -> Extracted:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in {".html", ".htm"}:
        raw = re.sub(r"(?is)<script.*?>.*?</script>", " ", raw)
        raw = re.sub(r"(?is)<style.*?>.*?</style>", " ", raw)
        raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    text = raw
    warnings = []
    captured, source = _time_from_name(path.name)
    body_date, body_source = _date_from_text(text)
    if body_date:
        captured, source = body_date, body_source
    if captured is None:
        captured, source = _time_from_mtime(path)
    return Extracted(
        kind="text",
        text=text,
        captured_at=captured,
        time_source=source,
        warnings=warnings,
    )


def _extract_docx(path: Path) -> Extracted:
    warnings = []
    try:
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        return Extracted(kind="docx", warnings=[f"could not read docx: {exc}"])
    root = ET.fromstring(xml)
    paragraphs = []
    for para in root.iter(f"{W_NS}p"):
        parts: list[str] = []
        for node in para.iter():
            if node.tag == f"{W_NS}t":
                parts.append(node.text or "")
            elif node.tag == f"{W_NS}tab":
                parts.append("\t")
            elif node.tag == f"{W_NS}br":
                parts.append("\n")
        line = "".join(parts).strip()
        if line:
            paragraphs.append(line)
    text = "\n\n".join(paragraphs)
    if not text:
        warnings.append("docx had no text")
    captured, source = _date_from_text(text)
    if captured is None:
        captured, source = _time_from_mtime(path)
    return Extracted(
        kind="docx",
        text=text,
        captured_at=captured,
        time_source=source,
        warnings=warnings,
    )


def _extract_pptx(path: Path) -> Extracted:
    """Extract slide text from PPTX (OOXML) without external deps."""
    warnings = []
    slides: list[str] = []
    try:
        with zipfile.ZipFile(path) as archive:
            names = sorted(
                n for n in archive.namelist()
                if n.startswith("ppt/slides/slide") and n.endswith(".xml")
            )
            for name in sorted(names, key=lambda n: int(re.search(r"slide(\d+)\.xml$", n).group(1))):
                root = ET.fromstring(archive.read(name))
                paragraphs=[]
                for para in root.iter(f"{A_NS}p"):
                    parts=[]
                    for node in para.iter():
                        if node.tag==f"{A_NS}t":parts.append(node.text or '')
                        elif node.tag==f"{A_NS}br":parts.append('\n')
                    paragraph=''.join(parts).strip()
                    if paragraph:paragraphs.append(paragraph)
                line='\n'.join(paragraphs)
                if line:
                    slide_number = int(re.search(r"slide(\d+)\.xml$", name).group(1))
                    slides.append(f"Slide {slide_number}: {line}")
    except (zipfile.BadZipFile, KeyError, OSError, ET.ParseError) as exc:
        return Extracted(kind="pptx", warnings=[f"could not read pptx: {exc}"])
    text = "\n\n".join(slides)
    if not text:
        warnings.append("pptx had no text")
    captured, source = _date_from_text(text)
    if captured is None:
        captured, source = _time_from_mtime(path)
    return Extracted(
        kind="pptx",
        text=text,
        captured_at=captured,
        time_source=source,
        warnings=warnings,
    )


def _stored_number_text(raw, number_format):
    """Preserve explicit format units/percentages and zero-padded identifiers."""
    from decimal import Decimal, localcontext
    if len(number_format) > 512:
        raise ValueError('Number format exceeds the verified format budget')
    value = Decimal(raw)
    sections = number_format.split(';')
    chosen = sections[1] if value < 0 and len(sections) > 1 else (sections[2] if value == 0 and len(sections) > 2 else sections[0])
    masked = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', lambda m: ' ' * len(m[0]), chosen)
    placeholder = re.search(r'[0#?]', masked)
    if not placeholder:
        return raw
    percentages = masked.count('%')
    if percentages > 1:
        raise ValueError('Repeated percentage formatting is not supported')
    if percentages:
        with localcontext() as context:
            context.prec = max(128, len(value.as_tuple().digits) + 4)
            raw = str(value * 100)
    elif re.fullmatch(r'0{2,}', masked.strip()) and value == value.to_integral_value():
        raw = ('-' if value < 0 else '') + str(abs(int(value))).zfill(len(masked.strip()))
    code = re.search(r'\[\$([A-Z]{3})(?:-[^\]]+)?\]', chosen)
    currency = code[1] if code else None
    if currency is None:
        locale_free = re.sub(r'\[\$-[^\]]+\]', '', chosen)
        symbol = re.search(r'[$€£¥₹]', locale_free)
        currency = symbol[0] if symbol else ''
    prefix, suffix = [], []
    for literal in re.finditer(r'"([^"]*)"|\\(.)', chosen):
        text = literal[1] if literal[1] is not None else literal[2]
        text = re.sub(r'[$€£¥₹]', '', text).strip()
        if text:
            (prefix if literal.start() < placeholder.start() else suffix).append(text)
    return ' '.join(part for part in [currency, *prefix, raw + ('%' if percentages else ''), *suffix] if part)


def _extract_xlsx(path: Path, on_row=None) -> Extracted:
    """Stream stored cells without materializing empty spreadsheet rectangles."""
    import posixpath
    warnings, lines = [], []
    try:
        with zipfile.ZipFile(path) as archive:
            book = ET.fromstring(archive.read('xl/workbook.xml'))
            relations = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
            targets = {rel.attrib['Id']: rel.attrib.get('Target', '') for rel in relations if rel.attrib.get('TargetMode') != 'External'}
            shared = []
            if 'xl/sharedStrings.xml' in archive.namelist():
                with archive.open('xl/sharedStrings.xml') as stream:
                    for _, node in ET.iterparse(stream, events=('end',)):
                        if node.tag == f'{SS_NS}si':
                            shared.append(''.join(t.text or '' for t in node.iter(f'{SS_NS}t')))
                            node.clear()
            date_styles, style_formats = set(), {}
            epoch_1904 = book.find(f'{SS_NS}workbookPr')
            epoch_1904 = epoch_1904 is not None and epoch_1904.attrib.get('date1904') in {'1','true'}
            if 'xl/styles.xml' in archive.namelist():
                from openpyxl.styles.numbers import BUILTIN_FORMATS, is_date_format
                style_root = ET.fromstring(archive.read('xl/styles.xml'))
                formats = dict(BUILTIN_FORMATS)
                for fmt in style_root.iter(f'{SS_NS}numFmt'):
                    formats[int(fmt.attrib['numFmtId'])] = fmt.attrib.get('formatCode','')
                styles = style_root.find(f'{SS_NS}cellXfs')
                if styles is not None:
                    style_formats = {i:formats.get(int(style.attrib.get('numFmtId',0)), '') for i, style in enumerate(styles)}
                    date_styles = {i for i, fmt in style_formats.items() if is_date_format(fmt)}
            missing_formulas = 0
            for sheet in book.iter(f'{SS_NS}sheet'):
                if on_row:
                    on_row(sheet.attrib.get('name','?'), 0, [])
                target = targets.get(sheet.attrib.get(f'{R_NS}id'), '')
                target = target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl',target))
                if not target.startswith('xl/') or target not in archive.namelist():
                    warnings.append('Worksheet relationship unavailable')
                    continue
                with archive.open(target) as stream:
                    for _, row in ET.iterparse(stream, events=('end',)):
                        if row.tag != f'{SS_NS}row':
                            continue
                        cells, stored_cells = [], []
                        for cell in row.iter(f'{SS_NS}c'):
                            value_node = cell.find(f'{SS_NS}v')
                            raw = value_node.text if value_node is not None else None
                            kind = cell.attrib.get('t')
                            if kind == 'inlineStr':
                                raw = ''.join(t.text or '' for t in cell.iter(f'{SS_NS}t'))
                            elif raw is not None and kind == 's':
                                raw = shared[int(raw)]
                            elif raw is not None and kind == 'b':
                                raw = 'TRUE' if raw == '1' else 'FALSE'
                            elif raw is not None and kind in {None, 'n'} and int(cell.attrib.get('s',0)) in date_styles:
                                from openpyxl.utils.datetime import from_excel, MAC_EPOCH, WINDOWS_EPOCH
                                raw = from_excel(float(raw), MAC_EPOCH if epoch_1904 else WINDOWS_EPOCH).isoformat()
                            elif raw is not None and kind in {None, 'n'}:
                                raw = _stored_number_text(raw, style_formats.get(int(cell.attrib.get('s',0)), 'General'))
                            if raw is None:
                                formula = cell.find(f'{SS_NS}f') is not None
                                missing_formulas += int(formula)
                                if formula:
                                    stored_cells.append((cell.attrib.get('r','?'), None))
                                continue
                            stored_cells.append((cell.attrib.get('r','?'), raw))
                            cells.append(f"{cell.attrib.get('r','?')}:{raw}")
                        if on_row:
                            on_row(sheet.attrib.get('name','?'), int(row.attrib.get('r','0')), stored_cells)
                        elif cells:
                            lines.append(f"Sheet {sheet.attrib.get('name','?')}: " + ' | '.join(cells))
                        row.clear()
            if missing_formulas:
                warnings.append(f'{missing_formulas} formula cells have no stored result; recalculation is unavailable')
    except Exception as exc:
        return Extracted(kind='xlsx', warnings=[f'could not read xlsx: {exc}'])
    text = '\n'.join(lines)
    if not text and on_row is None:
        warnings.append('xlsx had no readable cached cell values')
    captured, source = _date_from_text(text)
    if captured is None:
        captured, source = _time_from_mtime(path)
    return Extracted(kind='xlsx', text=text, captured_at=captured, time_source=source, warnings=warnings,
                     enrichment={'spreadsheet': {'coverage': 'all sheets; stored cell values; formulas are not recalculated'}})


def _extract_pdf(path: Path) -> Extracted:
    warnings = []
    quality = "ok"
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", str(path), "-"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        proc = None
        warnings.append(f"pdftotext failed: {exc}")
        quality = "tool_missing" if isinstance(exc, FileNotFoundError) else "timeout"
    text = (proc.stdout if proc else "") or ""
    err = ((proc.stderr if proc else "") or "").lower()
    if proc and proc.returncode != 0:
        if "encrypted" in err or "password" in err:
            warnings.append("pdf is encrypted — content locked")
            quality = "encrypted"
        elif "damaged" in err or "corrupt" in err or "xref" in err:
            warnings.append("pdf appears corrupt or damaged")
            quality = "corrupt"
        else:
            warnings.append(f"pdftotext exit {proc.returncode}")
            quality = "partial"
    text = text.strip()
    ocr_used = False
    if quality not in {"encrypted"} and len(re.sub(r"\s+", "", text)) < 40:
        ocr_text, ocr_warning = _ocr_pdf_pages(path)
        if ocr_warning:
            warnings.append(ocr_warning)
        if ocr_text:
            text = ocr_text
            ocr_used = True
            quality = "ocr"
            warnings.append("pdf had no text layer; used OCR")
        elif not text:
            warnings.append("pdf produced no text")
            quality = "empty" if quality == "ok" else quality
    captured, source = _date_from_text(text)
    if captured is None:
        captured, source = _pdf_creation_time(path)
    if captured is None:
        captured, source = _time_from_mtime(path)
    from local_rag.structured import structured_enrichment

    enrichment = {"extraction_quality": quality, **structured_enrichment(text)}
    return Extracted(
        kind="pdf",
        text=text,
        captured_at=captured,
        time_source=source,
        warnings=warnings,
        ocr_used=ocr_used,
        enrichment=enrichment,
    )


def _pdf_creation_time(path: Path) -> tuple[str | None, str | None]:
    try:
        proc = subprocess.run(
            ["pdfinfo", str(path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None, None
    for line in proc.stdout.splitlines():
        if line.startswith("CreationDate:"):
            raw = line.split(":", 1)[1].strip()
            parsed = _parse_pdf_date(raw)
            if parsed:
                return parsed, "pdf"
    return None, None


def _parse_pdf_date(raw: str) -> str | None:
    head = raw[:24].strip()
    for fmt in ("%a %b %d %H:%M:%S %Y", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(head, fmt).isoformat(timespec="seconds")
        except ValueError:
            continue
    match = re.search(r"(20\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", raw)
    if match:
        y, mo, d, h, mi, s = match.groups()
        try:
            return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s)).isoformat(timespec="seconds")
        except ValueError:
            return None
    return None


def _ocr_pdf_pages(path: Path, max_pages: int = 5) -> tuple[str, str | None]:
    pages = _pdf_page_count(path)
    last = min(pages or 1, max_pages)
    with tempfile.TemporaryDirectory(prefix="localrag-pdf-") as tmp:
        prefix = str(Path(tmp) / "page")
        try:
            subprocess.run(
                ["pdftoppm", "-png", "-r", "140", "-f", "1", "-l", str(last), str(path), prefix],
                capture_output=True,
                timeout=90,
                check=False,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
            return "", f"could not rasterize pdf: {exc}"
        chunks = []
        from local_rag.vision import run_ocr

        for image in sorted(Path(tmp).glob("page*.png")):
            text, warning = run_ocr(image)
            if warning:
                return "", warning
            kept = _usable_ocr(text)
            if kept:
                chunks.append(kept)
        if not chunks:
            return "", "OCR on the pdf pages did not produce readable words"
        if pages and pages > max_pages:
            return "\n\n".join(chunks), f"OCR stopped after {max_pages} of {pages} pages"
        return "\n\n".join(chunks), None


def _pdf_page_count(path: Path) -> int | None:
    try:
        proc = subprocess.run(
            ["pdfinfo", str(path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("Pages:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


def _open_image(path: Path):
    """Open common image formats; HEIC via pillow-heif or heif-convert fallback."""
    ext = path.suffix.lower()
    if ext in {".heic", ".heif"}:
        try:
            from pillow_heif import register_heif_opener  # type: ignore

            register_heif_opener()
            return Image.open(path), None
        except Exception:
            pass
        with tempfile.TemporaryDirectory(prefix="localrag-heic-") as tmp:
            out = Path(tmp) / "converted.jpg"
            for cmd in (
                ["heif-convert", str(path), str(out)],
                ["magick", str(path), str(out)],
            ):
                try:
                    proc = subprocess.run(cmd, capture_output=True, timeout=45, check=False)
                except (FileNotFoundError, subprocess.TimeoutExpired):
                    continue
                if out.exists() and out.stat().st_size > 0:
                    return Image.open(out), f"heic converted via {cmd[0]}"
            return None, "HEIC support unavailable (install pillow-heif or libheif tools)"
    return Image.open(path), None


def _extract_image(path: Path, *, text_only: bool = False) -> Extracted:
    warnings = []
    lat = lon = None
    captured = source = None
    device = None
    raw_meta: dict = {"filesystem": _filesystem_raw(path)}
    try:
        lat, lon, captured, source, device = _image_exif(path)
        raw_meta["exif"] = {
            "lat": lat,
            "lon": lon,
            "captured_at": captured,
            "time_source": source,
            "device": device,
        }
    except Exception as exc:
        warnings.append(f"exif unreadable: {exc}")
        raw_meta["exif_error"] = str(exc)
    country = None
    if lat is not None and lon is not None:
        try:
            country = country_at(lat, lon)
        except FileNotFoundError as exc:
            warnings.append(str(exc))
        if country is None:
            warnings.append("GPS point did not fall inside a country polygon")
    else:
        warnings.append("no GPS; place may still come from OCR text")
    if captured is None:
        captured, source = _time_from_name(path.name)
    if captured is None:
        captured, source = _time_from_mtime(path)
    raw_meta["normalized"] = {
        "captured_at": captured,
        "time_source": source,
        "country": country,
        "device": device,
    }

    from local_rag.vision import clip_scene_tags, heuristic_scene_tags, scene_text_block

    ocr_path = path
    clip_path = path
    cleanup: Path | None = None
    if path.suffix.lower() in {".heic", ".heif"}:
        image, heic_note = _open_image(path)
        if heic_note:
            warnings.append(heic_note)
        if image is None:
            return Extracted(
                kind="image",
                captured_at=captured,
                time_source=source,
                country=country,
                lat=lat,
                lon=lon,
                device=device,
                warnings=warnings,
                enrichment={"raw": raw_meta},
            )
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            image.convert("RGB").save(tmp.name, format="JPEG", quality=90)
            ocr_path = Path(tmp.name)
            clip_path = ocr_path
            cleanup = ocr_path
    try:
        from local_rag.models.ocr_engine import run_best_ocr

        text, ocr_warning, ocr_backend = run_best_ocr(ocr_path, interactive=True) if text_only else run_best_ocr(ocr_path)
        raw_meta["ocr_backend"] = ocr_backend
        ocr_used = False
        kept = _usable_ocr(text, min_words=1 if text_only else 3) if text else None
        if ocr_warning:
            warnings.append(ocr_warning)
        elif not kept:
            warnings.append("OCR discarded: not enough readable words")
            text = ""
        else:
            text = kept
            ocr_used = True

        if text_only:
            return Extracted(kind='image',text=text,captured_at=captured,time_source=source,
                             country=country,lat=lat,lon=lon,device=device,warnings=warnings,
                             ocr_used=ocr_used,enrichment={'raw':raw_meta})

        # Florence-2 caption when enabled/cached (exclusive load).
        try:
            from local_rag.models.florence import caption_image, florence_available

            if florence_available():
                caption, cap_meta = caption_image(clip_path)
                if caption:
                    text = f"{text}\nCaption: {caption}".strip() if text else f"Caption: {caption}"
                    raw_meta["florence_caption"] = {"text": caption, **cap_meta}
                    warnings.append("Florence-2 caption added (inferred)")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"florence skipped: {exc}")

        # CLIP / heuristic scene tags fill the gap when a photo has little/no OCR text.
        scene_tags = clip_scene_tags(clip_path)
        tag_source = "clip" if scene_tags else None
        if not scene_tags:
            scene_tags = heuristic_scene_tags(path, text or "")
            tag_source = "heuristic" if scene_tags else None
        scene_block = scene_text_block(scene_tags)
        if scene_block:
            text = f"{text}\n{scene_block}".strip() if text else scene_block
            warnings.append(
                "CLIP scene tags added (inferred)"
                if tag_source == "clip"
                else "heuristic scene tags added (inferred)"
            )
            raw_meta["visual_tags"] = {
                "source": tag_source,
                "inferred": True,
                "tags": [{"label": n, "confidence": c} for n, c in scene_tags],
            }

        # GeoCLIP when GPS missing.
        if lat is None or lon is None:
            try:
                from local_rag.models.geoclip_model import estimate_location, geoclip_available

                if geoclip_available():
                    geo = estimate_location(clip_path)
                    raw_meta["geoclip"] = geo
                    if geo.get("lat") is not None and geo.get("lon") is not None:
                        lat = float(geo["lat"])
                        lon = float(geo["lon"])
                        warnings.append("place estimated by GeoCLIP (inferred)")
                        try:
                            country = country_at(lat, lon) or country
                        except Exception:
                            pass
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"geoclip skipped: {exc}")
    finally:
        if cleanup is not None:
            cleanup.unlink(missing_ok=True)

    return Extracted(
        kind="image",
        text=text,
        captured_at=captured,
        time_source=source,
        country=country,
        lat=lat,
        lon=lon,
        device=device,
        warnings=warnings,
        ocr_used=ocr_used,
        enrichment={"raw": raw_meta},
    )


def _image_exif(path: Path) -> tuple[float | None, float | None, str | None, str | None, str | None]:
    image, note = _open_image(path)
    if image is None:
        raise RuntimeError(note or "unreadable image")
    try:
        exif = image.getexif()
        if not exif:
            return None, None, None, None, None
        captured = None
        source = None
        sub = exif.get_ifd(34665) if hasattr(exif, "get_ifd") else {}
        for key in (36867, 36868):
            raw = sub.get(key) if sub else None
            parsed = _parse_exif_datetime(raw)
            if parsed:
                captured, source = parsed, "exif"
                break
        if captured is None:
            parsed = _parse_exif_datetime(exif.get(306))
            if parsed:
                captured, source = parsed, "exif"
        captured = _with_offset(captured, sub)
        gps = exif.get_ifd(34853) if hasattr(exif, "get_ifd") else {}
        lat, lon = _gps_lat_lon(gps)
        if captured is None and gps:
            parsed = _gps_datetime(gps)
            if parsed:
                captured, source = parsed, "gps"
        make = exif.get(271)
        model = exif.get(272)
        device_parts = []
        for part in (make, model):
            if isinstance(part, bytes):
                part = part.decode("utf-8", "ignore")
            if part:
                device_parts.append(str(part).strip())
        device = " ".join(device_parts) or None
        return lat, lon, captured, source, device
    finally:
        try:
            image.close()
        except Exception:
            pass


def _gps_lat_lon(gps: dict) -> tuple[float | None, float | None]:
    if not gps or 2 not in gps or 4 not in gps:
        return None, None
    try:
        lat = _dms_to_deg(gps[2])
        lon = _dms_to_deg(gps[4])
    except (TypeError, ValueError, ZeroDivisionError):
        return None, None
    lat_ref = gps.get(1, "N")
    lon_ref = gps.get(3, "E")
    if isinstance(lat_ref, bytes):
        lat_ref = lat_ref.decode("ascii", "ignore")
    if isinstance(lon_ref, bytes):
        lon_ref = lon_ref.decode("ascii", "ignore")
    if str(lat_ref).upper().startswith("S"):
        lat = -lat
    if str(lon_ref).upper().startswith("W"):
        lon = -lon
    return lat, lon


def _ratio(value) -> float:
    if isinstance(value, tuple) and len(value) == 2 and value[1]:
        return float(value[0]) / float(value[1])
    return float(value)


def _dms_to_deg(value) -> float:
    degrees, minutes, seconds = value
    return _ratio(degrees) + _ratio(minutes) / 60 + _ratio(seconds) / 3600


def _with_offset(captured: str | None, sub: dict | None) -> str | None:
    if not captured or not sub:
        return captured
    offset = sub.get(36881) or sub.get(36882) or sub.get(36880)
    if isinstance(offset, str) and re.fullmatch(r"[+-]\d{2}:\d{2}", offset.strip()):
        return captured + offset.strip()
    return captured


def _parse_exif_datetime(raw) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    raw = raw.strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).isoformat(timespec="seconds")
        except ValueError:
            continue
    return None


def _gps_datetime(gps: dict) -> str | None:
    date_raw = gps.get(29)
    time_raw = gps.get(7)
    if not isinstance(date_raw, str):
        return None
    try:
        year, month, day = [int(part) for part in date_raw.split(":")]
        if time_raw and len(time_raw) >= 3:
            hour, minute, second = (_ratio(time_raw[0]), _ratio(time_raw[1]), _ratio(time_raw[2]))
            return datetime(year, month, day, int(hour), int(minute), int(second)).isoformat(timespec="seconds")
        return datetime(year, month, day).isoformat(timespec="seconds")
    except (TypeError, ValueError):
        return None


def _filesystem_raw(path: Path) -> dict:
    raw: dict = {"path": str(path), "name": path.name, "suffix": path.suffix.lower()}
    try:
        st = path.stat()
        raw.update(
            {
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
                "mtime_iso": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                "inode": int(getattr(st, "st_ino", 0) or 0) or None,
            }
        )
    except OSError as exc:
        raw["error"] = str(exc)
    return raw


def _extract_video(path: Path) -> Extracted:
    """Decode container metadata only. Do not open or OCR video frames."""
    warnings = []
    meta = _ffprobe(path)
    raw_meta = {"filesystem": _filesystem_raw(path), "ffprobe": dict(meta)}
    # A year in the file name (Italy_2019.mp4) beats a later container clock.
    captured, source = _time_from_name(path.name)
    if captured is None and meta.get("creation_time"):
        captured = _parse_iso_loose(meta["creation_time"])
        source = "container" if captured else None
    if captured is None:
        captured, source = _time_from_mtime(path)

    media_kind = "audio" if path.suffix.lower() in AUDIO_EXT else "video"
    lines = [
        f"File: {path.name}",
        f"Type: {media_kind}",
        "Source: container metadata only (no frame reading, no speech, no transcription).",
    ]
    if meta.get("duration") is not None:
        lines.append(f"Duration: {meta['duration']:.1f} seconds")
    if meta.get("format_name"):
        lines.append(f"Container: {meta['format_name']}")
    if meta.get("width") and meta.get("height"):
        lines.append(f"Resolution: {meta['width']}x{meta['height']}")
    if meta.get("codec"):
        lines.append(f"Codec: {meta['codec']}")
    if meta.get("fps"):
        lines.append(f"Frame rate: {meta['fps']:.2f} fps")
    if meta.get("bit_rate"):
        lines.append(f"Bitrate: {meta['bit_rate']}")
    if meta.get("title"):
        lines.append(f"Title: {meta['title']}")
    if meta.get("comment"):
        lines.append(f"Comment: {meta['comment']}")
    if meta.get("location"):
        lines.append(f"Location tag: {meta['location']}")
    if meta.get("artist"):
        lines.append(f"Artist: {meta['artist']}")
    if meta.get("album"):
        lines.append(f"Album: {meta['album']}")
    if meta.get("description"):
        lines.append(f"Description: {meta['description']}")
    if meta.get("creation_time"):
        lines.append(f"Creation time tag: {meta['creation_time']}")
    lines.append(f"Path name: {path.name}")
    if not any(meta.get(key) for key in ("title", "comment", "location", "description")):
        warnings.append("video had few descriptive tags; place may come from the file name or date")
    if not meta:
        warnings.append("ffprobe unavailable or returned no metadata")

    country = None
    lat = lon = None
    if meta.get("lat") is not None and meta.get("lon") is not None:
        lat, lon = meta["lat"], meta["lon"]
        try:
            country = country_at(lat, lon)
        except FileNotFoundError as exc:
            warnings.append(str(exc))

    raw_meta["normalized"] = {
        "captured_at": captured,
        "time_source": source,
        "country": country,
        "duration": meta.get("duration"),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "codec": meta.get("codec"),
        "fps": meta.get("fps"),
    }
    return Extracted(
        kind="video",
        text="\n".join(lines)[:MAX_TEXT_CHARS],
        captured_at=captured,
        time_source=source,
        country=country,
        lat=lat,
        lon=lon,
        duration=meta.get("duration"),
        device=meta.get("encoder") or meta.get("artist"),
        warnings=warnings,
        ocr_used=False,
        enrichment={
            "raw": raw_meta,
            "av": {
                "width": meta.get("width"),
                "height": meta.get("height"),
                "codec": meta.get("codec"),
                "fps": meta.get("fps"),
                "bit_rate": meta.get("bit_rate"),
                "format_name": meta.get("format_name"),
            },
        },
    )


def _ffprobe(path: Path) -> dict:
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration,format_name,bit_rate:format_tags="
                "creation_time,title,comment,description,location,artist,album,encoder,com.apple.quicktime.location.ISO6709"
                ":stream=index,codec_type,codec_name,width,height,avg_frame_rate,bit_rate",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return {}
    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return {}
    fmt = payload.get("format") or {}
    tags = {str(k).lower(): v for k, v in (fmt.get("tags") or {}).items()}
    duration = None
    if fmt.get("duration"):
        try:
            duration = float(fmt["duration"])
        except (TypeError, ValueError):
            duration = None
    location = (
        tags.get("location")
        or tags.get("com.apple.quicktime.location.iso6709")
        or tags.get("location-eng")
    )
    lat = lon = None
    if location:
        match = re.search(r"([+-]\d+\.?\d*)([+-]\d+\.?\d*)", str(location))
        if match:
            try:
                lat = float(match.group(1))
                lon = float(match.group(2))
            except ValueError:
                lat = lon = None
    width = height = codec = fps = None
    bit_rate = fmt.get("bit_rate")
    for stream in payload.get("streams") or []:
        if stream.get("codec_type") == "video":
            width = stream.get("width") or width
            height = stream.get("height") or height
            codec = stream.get("codec_name") or codec
            rate = stream.get("avg_frame_rate") or ""
            if isinstance(rate, str) and "/" in rate:
                try:
                    num, den = rate.split("/", 1)
                    if float(den):
                        fps = float(num) / float(den)
                except (TypeError, ValueError, ZeroDivisionError):
                    fps = None
            bit_rate = bit_rate or stream.get("bit_rate")
            break
        if stream.get("codec_type") == "audio" and codec is None:
            codec = stream.get("codec_name")
            bit_rate = bit_rate or stream.get("bit_rate")
    return {
        "duration": duration,
        "format_name": fmt.get("format_name"),
        "creation_time": tags.get("creation_time"),
        "title": tags.get("title"),
        "comment": tags.get("comment"),
        "description": tags.get("description"),
        "location": location,
        "artist": tags.get("artist"),
        "album": tags.get("album"),
        "encoder": tags.get("encoder"),
        "lat": lat,
        "lon": lon,
        "width": width,
        "height": height,
        "codec": codec,
        "fps": fps,
        "bit_rate": bit_rate,
    }


def _tesseract(path: Path) -> tuple[str, str | None]:
    """Delegate to vision.run_ocr (preprocess + eng/amh/tir tessdata)."""
    from local_rag.vision import run_ocr

    return run_ocr(path)


def _usable_ocr(text: str, *, min_words: int = 3) -> str | None:
    cleaned = re.sub(r"[^\S\n]+", " ", text or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if min_words == 1 and re.fullmatch(r'[^\W_]{2,}(?:[ .,:/-]+[^\W_]+)*[.!?]?', cleaned):
        return cleaned[:MAX_TEXT_CHARS]
    # Latin + Ethiopic letters so Amharic OCR can contribute to "about" answers.
    words = re.findall(r"[A-Za-z\u1200-\u137F]{3,}", cleaned)
    if len(words) < min_words:
        return None
    letters = re.findall(r"[A-Za-z\u1200-\u137F]", cleaned)
    if not letters:
        return None
    # Reject garbage with almost no word-like tokens relative to letter soup.
    if len(words) * 5 < len(letters) / 2:
        return None
    return cleaned[:MAX_TEXT_CHARS]


def _time_from_mtime(path: Path) -> tuple[str, str]:
    stamp = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    return stamp, "file_modified"


def _time_from_name(name: str) -> tuple[str | None, str | None]:
    match = re.search(r"(20\d{2}|19\d{2})[-_.](\d{2})[-_.](\d{2})", name)
    if match:
        year, month, day = (int(part) for part in match.groups())
        try:
            return datetime(year, month, day).isoformat(timespec="seconds"), "filename"
        except ValueError:
            pass
    # Prefer a year in the file name over a later container rewrite when present.
    year_only = re.search(r"(?:^|[_\W])((?:19|20)\d{2})(?:[_\W]|$)", name)
    if year_only:
        try:
            return datetime(int(year_only.group(1)), 1, 1).isoformat(timespec="seconds"), "filename"
        except ValueError:
            return None, None
    return None, None


def _parse_iso_loose(raw: str) -> str | None:
    raw = raw.strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(raw).replace(tzinfo=None).isoformat(timespec="seconds")
    except ValueError:
        return None
