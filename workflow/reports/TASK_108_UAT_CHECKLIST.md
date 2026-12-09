# Task 108 — Manual UAT (concise)

## Launch

From the project root:

```bash
cd /home/lenovo/local_rag
./Run-Shelf.sh
```

Or:

```bash
cd /home/lenovo/local_rag
./scripts/run_shelf.sh
```

The app opens in the browser. Logs: `data/shelf-launch.log`.

**Do not** send personal files to cloud AI. Keep answer mode on local Ollama unless you explicitly enable external LLM.

## Checklist (Pass / Fail / Notes)

1. [ ] App starts; UI loads without a traceback.
2. [ ] Index an authorized folder (e.g. Documents or a small subfolder). Progress updates; originals unchanged.
3. [ ] Exact search finds a known filename.
4. [ ] Typo / broken English (e.g. “vedio from florance”) still returns useful results.
5. [ ] Ask about a known DOCX/PDF — answer is plain language with openable sources (not raw JSON).
6. [ ] Photo with text: OCR words appear in answer or sources.
7. [ ] Photo without GPS: place is either unknown or clearly marked inferred.
8. [ ] Follow-up question keeps context (e.g. ask about a trip, then “what was the hotel total?”).
9. [ ] Amharic or mixed query does not crash.
10. [ ] Local AI (Qwen3-4B) polish works or shows a clear offline message.
11. [ ] External Gemini/LLM stays off until consent is given in settings.
12. [ ] Preview/open only works for indexed/authorized files.
13. [ ] While indexing a folder, chat becomes usable after a few searchable files (or immediately if a library already exists). Compact status bar shows found / searchable / remaining; pause/resume/cancel work without killing chat.
14. [ ] Ask a question during indexing — answer returns without waiting for the whole folder; if coverage is incomplete, the answer says indexing is still running (does not hard-claim “does not exist”).
15. [ ] After indexing finishes more files, a newly processed file is findable without restarting Shelf.

## Sign-off

| Field | Value |
|---|---|
| Tester | |
| Date | |
| Result | Pass / Fail |
| Notes | |
