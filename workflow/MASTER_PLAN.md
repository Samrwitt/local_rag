# Shelf — Master plan
Build a local-first desktop personal knowledge assistant that finds, understands and organizes authorized files, and answers ordinary users in clear language. Documents and images receive content processing; audio/video metadata only. Basic registry, exact search, filters and structured answers must work without any generative LLM or external service. Never invent facts or modify originals without explicit authorization. English and Amharic, typos, paraphrases and conversational context are core requirements. Use existing architecture where practical.

## Roadmap (109 tasks)
1. [File discovery and indexing](phases/01_discovery_indexing.md)
2. [Metadata extraction and enrichment](phases/02_metadata_enrichment.md)
3. [Document understanding and OCR](phases/03_document_ocr.md)
4. [Image understanding and visual search](phases/04_image_understanding.md)
5. [Text embeddings, search and retrieval](phases/05_search_retrieval.md)
6. [Advanced question understanding](phases/06_question_understanding.md)
7. [Structured queries and reasoning](phases/07_structured_reasoning.md)
8. [Question answering and language models](phases/08_question_answering.md)
9. [Coherent answers and presentation](phases/09_answer_presentation.md)
10. [Intelligent file organization](phases/10_file_organization.md)
11. [Desktop application and UI/UX](phases/11_desktop_ui.md)
12. [Performance, privacy and reliability](phases/12_performance_security.md)
13. [Testing and evaluation](phases/13_testing_evaluation.md)

## Execution order
Audit first, fix unsafe deletion, caps, cancellation and filesystem access before broad indexing. Security and testing apply from the first change, not only in their named phases. Implement one task or tightly coupled batch at a time. Use an end-to-end minimal search/answer path early; expand incrementally. Model choices are candidates, not mandatory untested dependencies.
