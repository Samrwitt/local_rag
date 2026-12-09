# Phase 02 — Metadata extraction and enrichment

Status: PARTIAL — core offline path strengthened; GeoCLIP abstained

## Existing assessment
Pillow EXIF, country polygons, place interpretation, ffprobe AV tags, evidence AttributeEvidence packing, relations/trip scoring already present.

## Problems addressed this session
1. No offline nearest-city for GPS (country-only).
2. Raw filesystem/EXIF/ffprobe values not preserved distinctly from normalized fields.
3. AV stream fields (resolution/codec/fps/bitrate) missing from ffprobe parse.
4. Provenance bundle incomplete in processing enrichment.
5. Relations ignored perceptual near-duplicates.

## Solution
| Change | File |
|---|---|
| `nearest_city` + city centroid list | `geo.py` |
| GPS city into place + raw enrichment | `extract.py`, `place.py` |
| ffprobe streams + AV enrichment | `extract.py` |
| `_provenance` + raw preserve | `processing/pipeline.py` |
| phash relation signal | `relations.py` |
| Tests | `tests/test_metadata_enrichment.py` |

## Test commands and actual results

```text
python3 -m unittest tests.test_metadata_enrichment tests.test_discovery_indexing -v
```

**Result (2026-12-09c):** 22 OK (5 metadata + 17 discovery).

Also: `python3 tests/test_place_false_positives.py` → ok.

## Decisions
- Task 13 GeoCLIP/GeoSpot: **not implemented** — would add a large model dependency; abstain until approved (AGENTS.md).
- Nearest city is `city_approx` only — never presented as street address.
- Prefer text/path city over GPS nearest when both exist.

## Remaining limitations
- City list is major capitals/hubs only (~40); remote GPS may abstain.
- Full ExifTool binary not required; Pillow EXIF covers common tags.
- Event/trip grouping still pairwise relations (no editable trip entities UI).
- GeoCLIP blocked pending dependency approval.

## Next
Phase 03 document OCR audit/improvements, then continue phases 04+.
