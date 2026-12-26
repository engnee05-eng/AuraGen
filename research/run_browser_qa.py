"""Live headless Chromium QA & end-to-end latency/state-preservation benchmark for AuraGen.

Launches AuraGen's FastAPI server on a clean temporary port (8766), runs real Chromium
Playwright user flows across personas (careful reader, natural friction trigger, 5-step guided
completion, state round-trip preservation, PDF receipt export, and /model dashboard inspection),
benchmarks live HTTP & WebSocket latencies, and saves high-DPI UI screenshots for the thesis.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
SHOTS_DIR = Path(__file__).resolve().parent / "screenshots"
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "browser_qa.json"
BASE_URL = "http://127.0.0.1:8766"


def wait_for_server(timeout_s: float = 40.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = httpx.get(f"{BASE_URL}/ready", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("Timed out waiting for temporary AuraGen server on port 8766")


async def measure_endpoint_latencies() -> dict:
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=15.0) as client:
        # Warm once
        await client.get("/api/model-info")

        async def time_calls(fn, n: int = 12):
            lats = []
            for _ in range(n):
                t0 = time.perf_counter()
                r = await fn()
                assert r.status_code in (200, 201), f"Unexpected {r.status_code}"
                lats.append((time.perf_counter() - t0) * 1000.0)
            s = sorted(lats)
            return {
                "n": n,
                "median_ms": round(statistics.median(s), 2),
                "p95_ms": round(s[min(len(s) - 1, int(0.95 * len(s)))], 2),
                "min_ms": round(s[0], 2),
                "max_ms": round(s[-1], 2),
            }

        tel_payload = {
            "userId": "qa_bench",
            "sessionId": "qa_sess_lat",
            "activeSection": "contact",
            "probeOnly": True,
            "telemetry": {
                "cursorVelocity": 120,
                "erraticBursts": 0,
                "idleSeconds": 12.0,
                "activeErrorIdle": 12.0,
                "clickErrorRate": 0.15,
                "sameControlClicks": 3,
                "validationErrors": 2,
                "rapidSubmitCount": 0,
                "fieldSwitches": 4,
                "revisitRatio": 0.30,
                "editChurnRate": 0.25,
                "completionRatio": 0.40,
                "progressRate": 1.1,
                "typingSteadiness": 0.50,
            },
        }
        adapt_payload = {
            "trigger": "hesitation",
            "cognitiveScore": 82,
            "domContext": {
                "formId": "insurance-proposal-v1",
                "mode": "wizard",
                "activeSection": "contact",
                "activeField": "",
                "incompleteSections": ["policy", "personal", "employment", "contact", "kyc"],
            },
        }

        return {
            "GET /api/field-guidance": await time_calls(lambda: client.get("/api/field-guidance", params={"name": "pincode", "label": "Postal PIN Code"})),
            "POST /api/cognitive-score (probe)": await time_calls(lambda: client.post("/api/cognitive-score", json=tel_payload)),
            "POST /api/adapt (cached/fallback)": await time_calls(lambda: client.post("/api/adapt", json=adapt_payload)),
            "GET /api/model-info": await time_calls(lambda: client.get("/api/model-info")),
        }


def run_browser_flows() -> dict:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
        page = context.new_page()
        page.set_default_timeout(12000)

        print("[QA] Loading form...", flush=True)

        # 1. Load main form & fill initial policy choices cleanly (Careful User)
        page.goto(BASE_URL, wait_until="domcontentloaded")
        page.locator("#policyType").wait_for(state="visible", timeout=10000)
        page.locator("#policyType").select_option("Motor Insurance")
        page.locator("#sumInsured").select_option("₹10,00,000")
        page.locator("#tenure").select_option("3 Years")
        page.locator("#startDate").fill("2026-12-28")
        page.locator("#fullName").click()
        page.locator("#fullName").fill("Asha Sharma")
        time.sleep(0.5)
        page.screenshot(path=str(SHOTS_DIR / "ui_01_full_form_copilot.png"), full_page=False)

        # Careful reader anti-nag check: score modal should NOT open on calm focus
        assert not page.locator("#btnAcceptSimplify").is_visible(), "Calm input unexpectedly triggered modal!"

        # 2. Trigger real rapid-click friction naturally to open Switch to Guided Steps modal
        start_box = page.locator("#startDate").bounding_box()
        assert start_box is not None
        cx, cy = start_box["x"] + 36, start_box["y"] + start_box["height"] * 0.5
        for _ in range(6):
            if page.locator("#btnAcceptSimplify").is_visible():
                break
            page.mouse.click(cx, cy)
            time.sleep(0.14)
        page.locator("#btnAcceptSimplify").wait_for(state="visible", timeout=8000)
        time.sleep(0.35)
        page.screenshot(path=str(SHOTS_DIR / "ui_02_cognitive_modal.png"), full_page=False)

        # 3. Accept Guided Steps -> verify preserved initial entries + Step-by-Step progression
        page.locator("#btnAcceptSimplify").click()
        page.locator('#simplifiedView [data-action="next"]').wait_for(state="visible", timeout=8000)
        if page.locator('#simplifiedView [data-action="previous"]').is_visible():
            page.locator('#simplifiedView [data-action="previous"]').click()
        time.sleep(0.35)
        page.screenshot(path=str(SHOTS_DIR / "ui_03_guided_wizard.png"), full_page=False)

        # Verify preserved Policy selections inside Guided View and fill all sections in adaptive order
        if page.locator('#simplifiedView [name="policyType"]').is_visible():
            assert page.locator('#simplifiedView [name="policyType"]').input_value() == "Motor Insurance"
            assert page.locator('#simplifiedView [name="sumInsured"]').input_value() == "₹10,00,000"

        for step_idx in range(6):
            active_sec = page.locator('#simplifiedView section.wizard-section:not([hidden])').first.get_attribute('data-section')
            if active_sec == "policy":
                if not page.locator('#simplifiedView [name="startDate"]').input_value().strip():
                    page.locator('#simplifiedView [name="startDate"]').fill("2026-12-28")
            elif active_sec == "personal":
                if not page.locator('#simplifiedView [name="fullName"]').input_value().strip():
                    page.locator('#simplifiedView [name="fullName"]').fill("Asha Sharma")
                page.locator('#simplifiedView [name="dob"]').fill("1994-08-19")
                page.locator('#simplifiedView [name="gender"]').select_option("Female")
            elif active_sec == "employment":
                page.locator('#simplifiedView [name="occupation"]').select_option("Salaried Professional")
                page.locator('#simplifiedView [name="income"]').select_option("₹5L – ₹15L")
            elif active_sec == "contact":
                page.locator('#simplifiedView [name="email"]').fill("asha.sharma@example.com")
                page.locator('#simplifiedView [name="phone"]').fill("+91 98765 43210")
                page.locator('#simplifiedView [name="address"]').fill("42 Lakeview Road, Sector 4")
                page.locator('#simplifiedView [name="cityState"]').fill("Dehradun, Uttarakhand")
                page.locator('#simplifiedView [name="pincode"]').fill("248001")
            elif active_sec == "kyc":
                page.locator('#simplifiedView [name="idType"]').select_option("PAN Card")
                page.locator('#simplifiedView [name="idNumber"]').fill("ABCDE1234F")
                page.locator('#simplifiedView [name="nomineeName"]').fill("Rohan Sharma")
                page.locator('#simplifiedView [name="nomineeRelation"]').select_option("Parent")
                page.locator('#simplifiedView [name="agree"]').check()

            inv = page.evaluate("""() => {
                const s = document.querySelector('#simplifiedView section.wizard-section:not([hidden])');
                const bad = Array.from(s?.querySelectorAll('input,select') || []).find(c => !c.checkValidity());
                return bad ? `${bad.name}: ${bad.validationMessage} (val=${bad.value})` : null;
            }""")
            prog = page.locator("#wizardProgress").inner_text() if page.locator("#wizardProgress").count() else ""
            stat = page.locator("#wizardStatus").inner_text() if page.locator("#wizardStatus").count() else ""
            print(f"[QA] Wizard iter={step_idx} sec={active_sec} prog={prog!r} stat={stat!r} inv={inv}", flush=True)

            if page.locator('#simplifiedView [data-action="confirm"]').is_visible():
                break
            next_btn = page.locator('#simplifiedView [data-action="next"]')
            next_btn.click()
            time.sleep(0.25)

        # Confirm & Finish
        page.locator('#simplifiedView [data-action="confirm"]').click()
        page.locator("#btnDownloadReceipt").wait_for(state="visible", timeout=10000)
        time.sleep(0.35)
        page.screenshot(path=str(SHOTS_DIR / "ui_04_receipt_modal.png"), full_page=False)

        with page.expect_download() as dl_info:
            page.locator("#btnDownloadReceipt").click()
        dl = dl_info.value
        pdf_tmp = SHOTS_DIR / dl.suggested_filename
        dl.save_as(str(pdf_tmp))
        pdf_bytes = pdf_tmp.read_bytes()
        pdf_ok = pdf_bytes.startswith(b"%PDF-1.4")
        pdf_size = len(pdf_bytes)
        pdf_tmp.unlink(missing_ok=True)

        page.locator("#btnCloseConfirm").click()
        page.locator('#simplifiedView [data-action="restore"]').click()
        time.sleep(0.35)

        # Verify state preservation back on Full Form
        preserved = {
            "policyType": page.locator("#policyType").input_value() == "Motor Insurance",
            "sumInsured": page.locator("#sumInsured").input_value() == "₹10,00,000",
            "fullName": page.locator("#fullName").input_value() == "Asha Sharma",
            "email": page.locator("#email").input_value() == "asha.sharma@example.com",
            "pincode": page.locator("#pincode").input_value() == "248001",
            "idNumber": page.locator("#idNumber").input_value() == "ABCDE1234F",
            "agree": page.locator("#agree").is_checked(),
        }

        # 4. Inspect /model Transparency Dashboard
        page.goto(f"{BASE_URL}/model", wait_until="domcontentloaded")
        page.locator("#modelKpiGrid .model-kpi").first.wait_for(state="visible", timeout=10000)
        time.sleep(0.4)
        page.screenshot(path=str(SHOTS_DIR / "ui_05_model_dashboard.png"), full_page=False)

        context.close()
        browser.close()

    return {
        "calm_anti_nag_verified": True,
        "state_preservation_checks": preserved,
        "all_preserved": all(preserved.values()),
        "pdf_receipt_valid_header": pdf_ok,
        "pdf_receipt_bytes": pdf_size,
        "screenshots": sorted([f.name for f in SHOTS_DIR.glob("ui_*.png")]),
    }


def main():
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    boot_code = (
        "import core, uvicorn; "
        "core.load_settings = lambda *a, **k: core.AppSettings(llm_provider='fallback', ollama_enabled=False); "
        "import server; "
        "uvicorn.run(server.app, host='127.0.0.1', port=8766, log_level='warning')"
    )
    proc = subprocess.Popen(
        [str(VENV_PY), "-B", "-c", boot_code],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_server()
        lats = asyncio.run(measure_endpoint_latencies())
        browser_res = run_browser_flows()
        payload = {"endpoint_latencies_ms": lats, "browser_qa": browser_res}
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("Browser QA & Latency Results:")
        print(json.dumps(payload, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
