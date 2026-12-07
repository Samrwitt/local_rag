# Shipping Shelf to another PC

Shelf runs **on their computer** and only sees **their** files.

## Easiest: send the zip

From this project:

```bash
./scripts/build_share_zip.sh
```

That writes:

- `~/Desktop/Shelf/` — ready folder  
- `~/Desktop/Shelf-app.zip` — what to send  

**Do not** include your `.env` or your `data/index.sqlite` (the script already excludes them).

## On their PC (send them START_HERE.txt — also inside the zip)

**Do not tell them to only double-click the .sh** — on Linux that often opens an editor or flashes and closes.

Tell them:

1. Unzip `Shelf-app.zip`
2. Open **Terminal**
3. Run:

```bash
cd ~/Desktop/Shelf          # or wherever they unzipped
chmod +x Run-Shelf.sh scripts/run_shelf.sh
./Run-Shelf.sh
```

4. First run needs **internet** and can take several minutes (`python3` + `python3-venv` required).
5. If Python is missing: `sudo apt install -y python3 python3-venv python3-pip`
6. Optional: edit `.env` and add `GEMINI_API_KEY`

Windows: `scripts\run_shelf.bat` (Python from python.org).

If it fails: send you `Shelf/data/shelf-launch.log`.

## Notes

- Trash / clear in the app wipes the search cache only — never their real files.
- Project README / Shelf source folders are skipped when indexing so they do not become fake “trip” results.
- Release check before you ship: `PYTHONPATH=. python3 -m local_rag file-eval`
