"""Windows release acceptance test. Launch the exact extracted archive via its BAT."""

import argparse
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import tempfile
import time
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright


def wait_for(check, *, timeout=120, description):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = check()
        if result:
            return result
        time.sleep(0.3)
    raise AssertionError(f"Timed out waiting for {description}")


def make_pdf(path):
    text = b"BT /F1 14 Tf 60 700 Td (Invoice from Westwind Paper Supplies) Tj 0 -25 Td (Total due: 320.50 USD) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(text) + text + b"\nendstream",
    ]
    pdf, offsets = bytearray(b"%PDF-1.4\n"), [0]
    for i, item in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(b"%d 0 obj\n" % i + item + b"\nendobj\n")
    start = len(pdf)
    pdf.extend(b"xref\n0 %d\n0000000000 65535 f \n" % len(offsets))
    for offset in offsets[1:]:
        pdf.extend(b"%010d 00000 n \n" % offset)
    pdf.extend(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(offsets), start))
    path.write_bytes(pdf)


@contextmanager
def launch(bundle, evidence, suffix, context):
    log = evidence / f"launcher-{suffix}.log"
    env = {**os.environ, "GEMINI_API_KEY": "", "SHELF_ENABLE_FLORENCE": "0", "SHELF_ENABLE_PADDLEOCR": "0"}
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            ["cmd.exe", "/d", "/c", "Run-Shelf.bat", "--no-window"],
            cwd=bundle, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        try:
            def address():
                contents = log.read_text(encoding="utf-8", errors="replace")
                if process.poll() is not None:
                    raise AssertionError(f"Run-Shelf.bat stopped ({process.returncode})\n{contents}")
                found = re.search(r"Browser address (http://127\.0\.0\.1:\d+/)", contents)
                return found[1] if found else None

            url = wait_for(address, description="Run-Shelf.bat to start")

            def ready():
                try:
                    return context.request.get(url, timeout=1500).ok
                except Exception:
                    return False

            wait_for(ready, description="Shelf HTTP server")
            yield url
        finally:
            if process.poll() is None:
                try:
                    process.send_signal(signal.CTRL_BREAK_EVENT)
                    process.wait(timeout=12)
                except (OSError, subprocess.TimeoutExpired):
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False)
                    process.wait(timeout=10)

            def port_closed():
                with socket.socket() as probe:
                    probe.settimeout(0.5)
                    return probe.connect_ex(("127.0.0.1", 34857)) != 0

            wait_for(port_closed, timeout=15, description="the bundled Ollama process to stop")


def run_checks(zip_path, evidence):
    with tempfile.TemporaryDirectory(prefix="Shelf Windows copy & test ") as temp, \
            tempfile.TemporaryDirectory(prefix="Shelf index acceptance ", dir=Path.home()) as fixture:
        bundle = Path(temp) / "Shelf"
        with ZipFile(zip_path) as archive:
            archive.extractall(temp)
        fixture = Path(fixture)
        folder = fixture / "Trips café ሰላም"
        (folder / "Nested notes").mkdir(parents=True)
        invoice = folder / "Westwind invoice café ሰላም.pdf"
        make_pdf(invoice)
        note = folder / "Nested notes" / "Packing list.txt"
        note.write_text("Packing checklist for the Westwind Paper Supplies trip.", encoding="utf-8")
        single = fixture / "Standalone café ሰላም.txt"
        single.write_text("Standalone selection for the second conversation.", encoding="utf-8")

        checks = []

        def passed(name, **details):
            checks.append({"check": name, **details})
            (evidence / "checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"PASS {name} {details}", flush=True)

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch()
                context = browser.new_context()
                page = context.new_page()
                page.on("dialog", lambda dialog: dialog.accept())
                page.set_default_timeout(20000)

                def api(url, endpoint, payload=None):
                    if payload is None:
                        response = context.request.get(url + endpoint, timeout=90000)
                    else:
                        response = context.request.post(url + endpoint, data=payload, timeout=90000)
                    assert response.ok, (endpoint, response.status, response.text())
                    return response.json()

                def chat_files(url, chat):
                    return {row["name"] for row in api(url, f"api/chats/{chat}/files")["files"]}

                def library(url, chat=None):
                    result = api(url, "api/library" + (f"?chat_id={chat}" if chat else ""))
                    return {row["name"] for row in result["files"]}

                def finish_job(url, job_id):
                    def terminal():
                        status = api(url, "api/job")
                        return status if status["id"] == job_id and status["state"] != "running" else None
                    return wait_for(terminal, description=f"index job {job_id} to finish")

                def open_picker():
                    page.locator('[data-view="add"]').click()
                    page.locator("#place-select").select_option(value=str(Path.home()))
                    page.locator("#folder-select").select_option(value=str(fixture))

                with launch(bundle, evidence, "first", context) as url:
                    assert not library(url)
                    api(url, "api/onboarding/complete", {})
                    page.goto(url)
                    expect(page.locator("#ready-label")).to_contain_text("Add files")
                    chat = page.evaluate("localStorage.getItem('shelf-chat-id')")
                    assert chat
                    open_picker()
                    page.locator("#folder-select").select_option(value=str(folder))
                    expect(page.locator("#file-select").locator("option", has_text=invoice.name)).to_have_count(1)
                    with page.expect_response(lambda res: res.url == url + "api/index") as request:
                        page.locator("#index-folder-btn").click()
                    started = request.value.json()
                    assert started["chat_id"] == chat, started
                    result = finish_job(url, started["job_id"])
                    (evidence / "folder-job.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                    assert result["state"] == "done", result
                    stats = result["stats"]
                    assert all(stats[key] == 2 for key in ("discovered", "registered", "processed", "committed", "associated")), stats
                    expected = {invoice.name, note.name}
                    assert chat_files(url, chat) == expected
                    assert library(url, chat) == expected and library(url) == expected
                    expect(page.locator("#ready-label")).to_contain_text("2 files in this chat")
                    page.locator('[data-view="library"]').click()
                    expect(page.locator("#library-body")).to_contain_text(invoice.name)
                    expect(page.locator("#library-body")).to_contain_text(note.name)
                    passed("folder picker, commit, chat association and library refresh", chat=chat, files=2)

                    page.locator('[data-view="search"]').click()
                    with page.expect_response(lambda res: res.url == url + "api/query", timeout=90000) as response:
                        page.locator("#question").fill(invoice.name)
                        page.locator("#question").press("Enter")
                    assert invoice.name in {row.get("name") for row in response.value.json()["sources"]}
                    expect(page.locator("#ask-btn")).to_be_enabled()
                    with page.expect_response(lambda res: res.url == url + "api/query", timeout=90000) as response:
                        page.locator("#question").fill("What is the total amount due on the Westwind invoice?")
                        page.locator("#question").press("Enter")
                    answer = response.value.json()
                    assert "320.50" in (answer.get("answer") or ""), answer
                    assert any(row.get("name") == invoice.name for row in answer["sources"]), answer
                    expect(page.locator("#messages")).to_contain_text("320.50")
                    expect(page.locator("#ask-btn")).to_be_enabled()
                    passed("filename search and grounded PDF answer")

                    page.locator("#new-chat-btn").click()
                    page.wait_for_function("(original) => localStorage.getItem('shelf-chat-id') !== original", arg=chat)
                    other = page.evaluate("localStorage.getItem('shelf-chat-id')")
                    assert not chat_files(url, other)
                    open_picker()
                    page.locator("#file-select").select_option(value=str(single))
                    with page.expect_response(lambda res: res.url == url + "api/index") as request:
                        page.locator("#index-file-btn").click()
                    started = request.value.json()
                    assert started["chat_id"] == other
                    result = finish_job(url, started["job_id"])
                    assert result["state"] == "done" and result["stats"]["associated"] == 1, result
                    assert chat_files(url, other) == {single.name} and chat_files(url, chat) == expected
                    page.locator('[data-view="library"]').click()
                    expect(page.locator("#library-body")).to_contain_text(single.name)
                    expect(page.locator("#library-body")).not_to_contain_text(invoice.name)
                    passed("single-file picker and chat isolation", chat=other, files=1)

                    drive_path = str(single).replace("\\", "/")
                    mixed_path = drive_path[0].lower() + drive_path[1:]
                    retry = api(url, "api/index", {"chat_id": other, "paths": [mixed_path]})
                    repeated = finish_job(url, retry["job_id"])
                    assert repeated["state"] == "done" and repeated["stats"]["attached"] == 0, repeated
                    assert len(library(url)) == 3
                    missing = api(url, "api/index", {"chat_id": other, "paths": [str(fixture / "Missing.txt")]})
                    failure = finish_job(url, missing["job_id"])
                    assert failure["state"] == "error" and failure["stats"]["committed"] == 0, failure
                    passed("drive-letter case and forward-slash alias, missing file failure")

                with launch(bundle, evidence, "restart", context) as url:
                    assert chat_files(url, other) == {single.name}
                    assert chat_files(url, chat) == expected and library(url) == expected | {single.name}
                    answer = api(url, "api/query", {
                        "chat_id": chat, "question": "What is the total amount due on the Westwind invoice?",
                    })
                    assert "320.50" in (answer.get("answer") or ""), answer
                    passed("same chats, library and PDF answer after restart")
                with closing(sqlite3.connect(bundle / "data" / "index.sqlite")) as database:
                    assert database.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
                passed("SQLite integrity check")
        finally:
            log = bundle / "data" / "indexing.log"
            if log.is_file():
                shutil.copyfile(log, evidence / "indexing.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    assert os.name == "nt", "Run on a native Windows runner."
    args.evidence.mkdir(parents=True, exist_ok=True)
    with args.zip.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == args.sha256, f"Archive SHA-256 mismatch: {digest}"
    print(f"Testing Windows artifact {args.zip.name} {digest}", flush=True)
    run_checks(args.zip, args.evidence)


if __name__ == "__main__":
    main()
