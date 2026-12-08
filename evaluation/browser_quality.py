"""Real Chromium end-to-end checks, using the local baseline service."""
from pathlib import Path
import json
import subprocess
import sys
import time
from urllib.request import urlopen
from playwright.sync_api import sync_playwright, expect

URL = "http://127.0.0.1:8765"
OUT = Path("qa-artifacts")
OUT.mkdir(exist_ok=True)

def run():
    import os
    backend = os.getenv("QA_BACKEND", "baseline")
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8765"], env={**os.environ, "CACA_BACKEND": backend, "CACA_DIAGNOSTICS": "1" if backend == "qwen" else "0"})
    checks = []
    try:
        for _ in range(100):
            try:
                with urlopen(URL + "/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Server did not start")
        with sync_playwright() as p:
            engine=os.getenv("QA_BROWSER","chromium")
            browser = getattr(p,engine).launch()
            for width, height, label in [(1440, 900, "desktop"), (390, 844, "mobile")]:
                page = browser.new_page(viewport={"width": width, "height": height}, bypass_csp=bool(os.getenv("QA_AXE_PATH")))
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(URL)
                expect(page.locator("#backend")).to_contain_text("qwen-instruct" if backend == "qwen" else "rule-based")
                page.screenshot(path=str(OUT / f"{label}-initial.png"), full_page=True)
                field = page.get_by_role("textbox", name="Message")
                field.fill("My name is Alex.")
                field.press("Enter")
                expect(page.get_by_text("I'll remember that for this conversation.", exact=False)).to_be_visible(timeout=180000)
                field.fill("What is my name?")
                page.get_by_role("button", name="Send", exact=True).click()
                expect(page.get_by_text("Your name is Alex.", exact=False)).to_be_visible()
                if label == "mobile":
                    page.locator(".inspector-disclosure summary").click()
                expect(page.locator("#memory")).to_contain_text("Alex")
                expect(page.locator("#intent")).to_have_text("recall")
                expect(page.locator("#turns")).to_have_text("2")
                expect(page.locator("#timings")).to_contain_text("Policy / generation")
                if backend == "qwen":
                    field.fill("Suggest two ways to practise Python.")
                    field.press("Enter")
                    expect(page.locator("#source")).to_have_text("qwen-instruct", timeout=180000)
                    expect(page.locator("#diagnostics")).to_contain_text("Sentiment:", timeout=180000)
                    assert len(page.locator(".turn.agent .bubble").last.inner_text()) > 10
                if os.getenv("CACA_DIALOGUE_ACT_MODEL"):
                    expect(page.locator("#diagnostics")).to_contain_text("supervised-dialogue-act", timeout=180000)
                page.screenshot(path=str(OUT / f"{label}-conversation.png"), full_page=True)
                if label == "mobile":
                    page.locator(".inspector-disclosure summary").click()
                    page.screenshot(path=str(OUT / "mobile-chat.png"), full_page=True)
                    page.locator(".inspector-disclosure summary").click()
                if os.getenv("QA_AXE_PATH"):
                    page.add_script_tag(path=os.environ["QA_AXE_PATH"])
                    audit=page.evaluate("""async () => {const r=await axe.run(document,{runOnly:{type:"tag",values:["wcag2a","wcag2aa","wcag21aa"]}});return r.violations.map(v=>({id:v.id,impact:v.impact,nodes:v.nodes.map(n=>n.target)}))}""")
                    print(json.dumps({"viewport":label,"axe_violations":audit}))
                    assert not [v for v in audit if v["impact"] in ("critical","serious")],audit
                page.get_by_role("button", name="Correct name").click()
                expect(field).to_have_value("My name is ")
                field.fill("My name is Jordan.")
                field.press("Enter")
                expect(page.locator("#memory")).to_contain_text("Jordan")
                page.get_by_role("button", name="Forget name").click()
                expect(page.locator("#memory")).to_contain_text("No facts recorded")
                field.fill("My name is Alex.")
                field.press("Enter")
                expect(page.locator("#memory")).to_contain_text("Alex")
                page.get_by_role("button", name="Clear memory & transcript").click()
                expect(page.locator("#memory")).to_contain_text("No facts recorded",timeout=180000)
                expect(page.get_by_text("Your name is Alex.",exact=False)).to_have_count(0)
                field.fill("<img src=x onerror=alert(1)>")
                field.press("Enter")
                expect(page.get_by_text("<img src=x onerror=alert(1)>",exact=True).first).to_be_visible(timeout=180000)
                expect(page.locator("#messages img")).to_have_count(0)
                expect(page.locator("#send")).to_be_enabled(timeout=180000)
                page.get_by_role("button", name="New chat").click()
                expect(page.get_by_text("Your name is Alex.", exact=False)).to_have_count(0)
                expect(page.locator("#memory")).to_contain_text("No facts recorded")
                field.fill("What is my name?")
                field.press("Enter")
                expect(page.get_by_text("You haven't told me your name yet.", exact=False)).to_be_visible()
                no_overflow = page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                assert no_overflow, f"Horizontal overflow on {label}"
                assert not errors, errors
                checks.append({"viewport": label, "dimensions": [width,height], "backend_loaded": True, "keyboard_send": True, "button_send": True, "multi_turn_recall": True, "reset_isolation": True, "no_horizontal_overflow": no_overflow, "uncaught_js_errors": errors})
                page.close()
            browser.close()
        print(json.dumps({"checks": checks, "backend": backend, "browser": engine}, indent=2))
    finally:
        server.terminate()
        server.wait(timeout=10)

if __name__ == "__main__":
    run()
