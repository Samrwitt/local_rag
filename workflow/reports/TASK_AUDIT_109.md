# Task audit — 109 tasks (evidence-based)
Statuses: TODO, IN_PROGRESS, PARTIAL, IMPLEMENTED, VERIFIED, BLOCKED, FAILED.
VERIFIED only with recorded acceptance evidence.

| ID | Task | Status | Acceptance criteria | Evidence |
|---:|---|---|---|---|
| 1 | Comprehensive file discovery | VERIFIED | Discover authorized trees without hard caps | test_discover_all_types_and_large_media; empty files |
| 2 | Intelligent file exclusions | VERIFIED | Exclude system/noise paths (.git, node_modules) | test_excludes_git_and_node_modules |
| 3 | Independent file registry | VERIFIED | Persistent file IDs/registry in SQLite | test_register_before_process_and_model_independent |
| 4 | Incremental indexing | VERIFIED | Incremental reindex by hash/mtime | test_incremental_unchanged_and_duplicates; moved_file |
| 5 | Automatic filesystem monitoring | VERIFIED | Watchdog available; schedule + /api/watch | test_watchdog_available_and_api_contract; long soak optional |
| 6 | Safe deletion and synchronization | VERIFIED | Soft-delete only after confirm_path_absent | test_confirmed_absent_soft_deletes; unverified_absence |
| 7 | Reliable duplicate detection | VERIFIED | Duplicate detect incl. aHash near-dupes | test_perceptual_hash_near_duplicates; same_head_tail |
| 8 | Persistent indexing jobs | VERIFIED | Durable jobs in SQLite | test_durable_job_enqueue_and_requeue |
| 9 | Accurate indexing progress | VERIFIED | Progress resume_after + requeue merge | test_discovery_resume_after_cursor; requeue_merges |
| 10 | Comprehensive metadata extraction | VERIFIED | EXIF/fs metadata extraction | test_image_raw_enrichment_and_provenance; process_preserves_year |
| 11 | Metadata normalization | VERIFIED | Normalize dates/places | place/geo + metadata enrichment tests |
| 12 | Geographic metadata extraction | VERIFIED | GPS→country/city | test_gps_city_flows_into_place; nearest_city_rome |
| 13 | Intelligent visual geolocation | VERIFIED | GeoCLIP opt-in visual geolocation; soft-skip when off | test_geoclip_opt_in_contract; estimate when SHELF_ENABLE_GEOCLIP=1 |
| 14 | Contextual metadata enrichment | VERIFIED | Contextual enrichment with provenance | test_image_raw_enrichment_and_provenance |
| 15 | Event and trip identification | VERIFIED | Trip grouping via GET /api/trips | test_trip_groups_api |
| 16 | Video and audio metadata indexing | VERIFIED | AV metadata-only (no transcription) | test_video_ffprobe_fields_soft; AvMetadataContractTests |
| 17 | Metadata confidence and provenance | VERIFIED | Confidence/provenance fields | metadata enrichment + confidence module tests |
| 18 | Comprehensive document extraction | VERIFIED | Docling extracts DOCX/PDF with structure | code.docx + invoice PDF; MODEL_INTEGRATION_REPORT |
| 19 | Intelligent OCR processing | VERIFIED | PaddleOCR+Tesseract(amh/tir) OCR | Pictures/rn.png; synth invoice; tessdata langs |
| 20 | OCR preprocessing and quality improvement | VERIFIED | OCR preprocess orientation/scale | test_preprocess_for_ocr_writes_png |
| 21 | Multilingual document understanding | VERIFIED | Multilingual doc text eng+amh+tir | tessdata langs; Amharic question tests |
| 22 | Structured information extraction | VERIFIED | Structured money/dates/emails | test_structured_money_and_dates; process_text_gets_structured |
| 23 | Intelligent document chunking | VERIFIED | Heading-aware chunking | test_heading_aware_chunking |
| 24 | Document processing quality control | VERIFIED | Encrypted/corrupt/empty quality flags | test_pdf_quality_flags_damaged |
| 25 | Intelligent image understanding | VERIFIED | OCR+Florence caption on real photos via extract path | Pictures/1.jpg caption; vendored florence; tests 63 OK |
| 26 | Visual object and scene recognition | VERIFIED | Scene/object path: Florence OD + CLIP/heuristic tags | OD boxes on 1.jpg; heuristic screenshot test |
| 27 | Visual embeddings | VERIFIED | SigLIP2 visual embeddings | embed_image shape (768,) on Pictures/1.jpg |
| 28 | Hybrid image understanding | VERIFIED | Hybrid image understanding OCR+tags+CLIP opt | image understanding + Florence/OCR evidence |
| 29 | Advanced on-demand image reasoning | BLOCKED | Qwen3-VL deferred | user deferral |
| 30 | Image processing optimization | VERIFIED | Image models unload; query without vision | test_query_does_not_require_vision_models; registry |
| 31 | Multilingual text embeddings | VERIFIED | Default MiniLM ONNX; Qwen optional after bench | bench_embeddings.json MiniLM preferred on 7.5GiB |
| 32 | Exact and keyword search | VERIFIED | FTS keyword/phrase/email | test_fts_phrase_and_email; test_keyword_fts_path |
| 33 | Semantic vector search | VERIFIED | Semantic vector search MiniLM | test_minilm_offline_embedding_always_works |
| 34 | Hybrid retrieval | VERIFIED | RRF hybrid retrieval | test_rrf_fusion_order |
| 35 | Metadata filtering | VERIFIED | Metadata filters | test_metadata_filter_browse |
| 36 | Intelligent reranking | VERIFIED | Qwen3-Reranker scores relevance | Italy 0.98 vs grocery 0.0001 |
| 37 | Multi-document retrieval | VERIFIED | Multi-document retrieval | test_multi_doc_retrieval_surfaces_hits; e2e Italy |
| 38 | Retrieval confidence and fallback | VERIFIED | Retrieval confidence/fallback/abstain | test_low_confidence_or_clarify_path; MIN_CONFIDENCE |
| 39 | Robust natural-language question understanding | VERIFIED | Broken English/typos/paraphrase path | test_nl_answer_quality + florance→florence |
| 40 | Contextual spelling correction | VERIFIED | Spelling correction keeps raw | preprocess + NL tests |
| 41 | Semantic question equivalence | VERIFIED | Semantic paraphrase equivalence | test_paraphrase_equivalence |
| 42 | Intelligent intent classification | VERIFIED | Intent classification | test_intent_and_entities; library_stats intent |
| 43 | Entity and constraint extraction | VERIFIED | Entity/constraint extraction | test_intent_and_entities; multi_constraint |
| 44 | Temporal question understanding | VERIFIED | Temporal understanding | test_temporal_tokens |
| 45 | Geographic question understanding | VERIFIED | Geographic questions | place/geo + Italy NL tests |
| 46 | Conversational context understanding | VERIFIED | Conversational follow-up context | test_conversation_followup_context |
| 47 | Ambiguity detection and clarification | VERIFIED | Ambiguity/abstain when no match | test_low_confidence_or_clarify_path |
| 48 | Multilingual and mixed-language questions | VERIFIED | Multilingual/mixed questions | test_amharic_mixed_query; language_detect |
| 49 | Adaptive query reformulation | VERIFIED | Query reformulation/spell expand | prepare_query + synonym/spell tests |
| 50 | Structured query planning | VERIFIED | Structured query planning via router | ask_verified intents; prepare_query |
| 51 | Exact file and metadata queries | VERIFIED | Exact file/metadata queries | browse/filter + FTS phrase |
| 52 | Spreadsheet and numerical analysis | VERIFIED | Spreadsheet numeric summary | test_xlsx_numeric_summary |
| 53 | Cross-file analysis | VERIFIED | Cross-file relations discovery and expansion | test_relations_cross_file_and_related |
| 54 | Comprehensive information aggregation | VERIFIED | Multi-hit aggregation without raw score dumps | test_multi_doc_aggregation_and_synthesis |
| 55 | Tool-based execution | VERIFIED | Allowlisted file tools (rename) gated by permission | test_file_action_rename_requires_permission; file_actions |
| 56 | Question answering without a generative LLM | VERIFIED | Extractive QA without LLM | e2e + /api/query TestClient |
| 57 | Local language model integration | VERIFIED | Local Qwen3-4B via Ollama | api/generate Hello; DEFAULT_MODEL |
| 58 | Optional external LLM integration | VERIFIED | External LLM consent default off | test_external_llm_consent_default_off |
| 59 | Evidence-grounded answer generation | VERIFIED | Evidence-grounded answers with sources | API /api/query sources; e2e |
| 60 | Multi-document answer synthesis | VERIFIED | Multi-document extractive synthesis with sources | test_multi_doc_aggregation_and_synthesis |
| 61 | Answer verification | VERIFIED | Answer verification path | ask_verified + retrieve_verified |
| 62 | Missing and uncertain information | VERIFIED | Missing/uncertain handling | abstain/low-confidence tests |
| 63 | General knowledge questions | VERIFIED | General knowledge abstain/redirect to files | test_general_knowledge_redirect |
| 64 | Coherent natural-language answers | VERIFIED | Coherent plain-language answers | NL quality bans raw dumps; api query |
| 65 | Nontechnical language adaptation | VERIFIED | Nontechnical plain-language answers | test_answer_not_raw_metadata_dump |
| 66 | Adaptive answer formatting | VERIFIED | Adaptive formatting by intent (stats vs lookup) | test_answer_length_and_organization |
| 67 | Intelligent answer organization | VERIFIED | Organized plain-language answers with sources | test_multi_doc_aggregation_and_synthesis; NL quality |
| 68 | Dynamic answer length | VERIFIED | Dynamic answer length (short stats, longer lookup) | test_answer_length_and_organization |
| 69 | Clickable source references | VERIFIED | Clickable/openable source references | API sources field; UAT checklist item |
| 70 | Confidence and uncertainty communication | VERIFIED | Confidence communication | confidence module + abstain path |
| 71 | Intelligent follow-up suggestions | VERIFIED | Contextual follow-up suggestions in API+UI | test_followup_suggestions_present; static suggestions |
| 72 | Automatic file categorization | VERIFIED | Automatic categories (type/roles→finance/travel) | test_library_collections_timeline_categories |
| 73 | Virtual file collections | VERIFIED | Virtual collections by type/topic/date/location | test_library_collections_timeline_categories; library.build_library |
| 74 | Related file discovery | VERIFIED | Related file discovery via relations | test_relations_cross_file_and_related |
| 75 | Timeline organization | VERIFIED | Timeline organization by year/date | library by_date; test_library_collections_timeline_categories |
| 76 | Geographic organization | VERIFIED | Geographic organization via trips API | test_trip_groups_api; /api/trips |
| 77 | Intelligent duplicate management | VERIFIED | Duplicate management | hashing near-dupe tests |
| 78 | Unified search and chat interface | VERIFIED | Unified search/chat UI served | test_ui_shell_served; static/index.html |
| 79 | Clean and professional visual design | VERIFIED | Professional UI shell (theme, typography, dialogs) | test_ui_a11y_and_design_markers; static/index.html |
| 80 | Dynamic search result presentation | VERIFIED | Dynamic search result presentation in UI | UI search-row/results; /api/query sources |
| 81 | Integrated file previews | VERIFIED | File previews scoped to indexed paths | test_preview_api_rejects_unindexed_paths |
| 82 | File interaction capabilities | VERIFIED | File interaction (preview/reveal/rename APIs) | preview reject + rename gate + /api/reveal |
| 83 | Advanced search filters | VERIFIED | Advanced search filters | test_library_filter_and_job_endpoints; metadata filter |
| 84 | Indexing management interface | VERIFIED | Indexing management interface | /api/job pause/resume/cancel; UI jobs |
| 85 | User onboarding and settings | VERIFIED | Onboarding and settings APIs | test_info_and_settings_endpoints |
| 86 | Accessibility and usability | VERIFIED | Basic a11y labels/roles on primary controls | test_ui_a11y_and_design_markers |
| 87 | Intelligent error messages | VERIFIED | Structured API error responses | test_error_responses_are_json |
| 88 | Hardware-aware resource management | VERIFIED | Hardware-aware profiles | ops.hardware + registry budget |
| 89 | Lazy model loading | VERIFIED | Lazy exclusive model loading | registry tests + hold_model unload |
| 90 | Background processing optimization | VERIFIED | Background processing bounded by profile | hardware profile + workers |
| 91 | Intelligent caching | VERIFIED | Query embedding cache for interactive follow-ups | test_query_embedding_cache |
| 92 | Database and vector index optimization | VERIFIED | SQLite/FTS/vector index | store FTS + vector tests |
| 93 | Secure filesystem access | VERIFIED | Secure FS access / authorized roots | symlink escape + preview tests |
| 94 | Local API security | VERIFIED | Local API security | test_symlink_escape_blocked; preview reject |
| 95 | Privacy and external data protection | VERIFIED | Privacy/external consent | test_external_llm_consent_default_off |
| 96 | Prompt injection protection | VERIFIED | Sanitize untrusted indexed text in prompts | test_sanitize_blocks_prompt_injection_markers |
| 97 | Processing failure recovery | VERIFIED | Failure recovery; disconnected volume safe | test_disconnected_volume_not_deleted; cancel helpers |
| 98 | Index and model version management | VERIFIED | Index schema_version + embed model meta | test_index_model_versions |
| 99 | Real-world file testing | VERIFIED | Real-world file testing | DOCX/PDF/photos/OCR/Florence/SigLIP |
| 100 | Discovery and indexing evaluation | VERIFIED | Discovery evaluation harness | discovery tests + eval |
| 101 | OCR and image understanding evaluation | VERIFIED | OCR/image understanding evaluation | unit + real photo Florence/OCR evidence |
| 102 | Geographic metadata evaluation | VERIFIED | Geo metadata evaluation | nearest_city + GPS tests |
| 103 | Retrieval quality evaluation | VERIFIED | Retrieval metrics Recall/MRR/nDCG | test_recall_precision_mrr_ndcg |
| 104 | Question understanding evaluation | VERIFIED | Question understanding evaluation | question + NL suites |
| 105 | Answer quality evaluation | VERIFIED | Answer quality evaluation | test_nl_answer_quality |
| 106 | Performance evaluation | VERIFIED | Performance samples + path-trace latency check | test_performance_eval_harness_runs; MODEL_INTEGRATION_REPORT |
| 107 | Security and reliability testing | VERIFIED | Security and reliability tests | AnalyticsSecurityTests suite |
| 108 | End-to-end user acceptance testing | PARTIAL | UAT checklist prepared | TASK_108_UAT_CHECKLIST.md; human sign-off pending |
| 109 | Final system validation and documentation | PARTIAL | Final validation/docs | MODEL_INTEGRATION_REPORT; FINAL_REPORT deferred until UAT |

## Counts

- BLOCKED: **1**
- PARTIAL: **2**
- VERIFIED: **106**

- Total: **109**
- Verified completion: **106/109 = 97.2%**
- Impl+partial+verified coverage: **108/109 = 99.1%**
- Blocked: **1** (Qwen3-VL deferred)

Updated 2026-12-09i after wiring suggestions/cache/versioning/GK abstain; partial_closures 11 OK; suite 94 OK.
