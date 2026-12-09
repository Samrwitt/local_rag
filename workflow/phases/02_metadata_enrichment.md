# Phase 02 — Metadata extraction and enrichment
Read ../../AGENTS.md and ../TESTING.md. Audit existing implementation first. Each task requires tests and evidence.

## 10. Comprehensive metadata extraction
Use ExifTool and filesystem utilities for EXIF/IPTC/XMP, paths, sizes, timestamps, capture dates, device, GPS and technical properties.

## 11. Metadata normalization
Normalize units, dates, timezones, languages and locations while preserving raw values, missingness and provenance.

## 12. Geographic metadata extraction
Validate embedded GPS and reverse geocode offline with GeoNames or equivalent; preserve precision and distinguish nearest city from exact address.

## 13. Intelligent visual geolocation
Evaluate GeoCLIP and optionally GeoSpot for GPS-less photos; combine candidate predictions with OCR, landmarks and context. Abstain when uncertain; scores are not calibrated probabilities by default.

## 14. Contextual metadata enrichment
Use filenames, folders, dates, devices, nearby geotagged photos and semantic similarity as clues, not proof. Preserve conflicting evidence.

## 15. Event and trip identification
Group related files into events, trips, meetings and projects using temporal, geographic and semantic evidence; permit corrections.

## 16. Video and audio metadata indexing
Use FFprobe and ExifTool for duration, resolution, frame rate, codecs, bitrate, device, tags, date and location where available. No transcription, frame extraction, scene analysis or content embeddings.

## 17. Metadata confidence and provenance
Store original, extracted, inferred and user-confirmed values separately, including evidence, precision and confidence. Corrections must not modify originals.

## Phase gate
Run relevant unit, integration and regression tests. Record actual commands/results and blockers in the phase report. Update progress only from evidence. Do not mark incomplete requirements verified.
