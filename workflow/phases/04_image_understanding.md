# Phase 04 — Image understanding and visual search
Read ../../AGENTS.md and ../TESTING.md. Audit existing implementation first. Each task requires tests and evidence.

## 25. Intelligent image understanding
Evaluate Florence-2 Base for descriptions, object detection and scene tags. Label AI-generated content as inferred.

## 26. Visual object and scene recognition
Support natural-language retrieval of objects, scenes and activities; do not treat predicted objects as verified facts.

## 27. Visual embeddings
Evaluate SigLIP 2 Base for text-to-image, image-to-image and zero-shot classification. Store visual vectors independently from text vectors.

## 28. Hybrid image understanding
Combine OCR, captions, tags, metadata, geographic evidence and visual vectors, supporting multiple simultaneous constraints.

## 29. Advanced on-demand image reasoning
Optionally evaluate Qwen3-VL 2B for detailed questions about selected images, not bulk indexing.

## 30. Image processing optimization
Use resizing, bounded batches, lazy loading, caching and resource limits; preserve registry entries when vision fails.

## Phase gate
Run relevant unit, integration and regression tests. Record actual commands/results and blockers in the phase report. Update progress only from evidence. Do not mark incomplete requirements verified.
