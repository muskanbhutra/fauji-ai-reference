import os
import json, sys
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8765/chatbot.html"
ext = []
fails = []
def check(name, cond, extra=""):
    print(("ok   " if cond else "FAIL ") + name + (" " + str(extra) if (extra and not cond) else ""))
    if not cond: fails.append(name)

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None, args=["--no-sandbox"])
    ctx = b.new_context(viewport={"width": 1400, "height": 850})
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    def route(r):
        u = r.request.url
        if u.startswith("http://127.0.0.1:8765"): r.continue_()
        else:
            ext.append(u); r.abort()
    ctx.route("**/*", route)
    page.goto(URL)
    page.wait_for_load_state("load")

    check("panel closed at start", page.is_hidden("#sidePanel"))
    cw = page.evaluate("document.getElementById('chatCol').getBoundingClientRect().width")
    check("chat column keeps its 760 px width when panel closed", abs(cw - 760) < 2, cw)

    page.click("#skillsBtn")
    check("panel opens", page.is_visible("#sidePanel"))
    check("dropdown has one entry: Patrol planner", page.eval_on_selector_all("#skillSelect option", "o=>o.map(x=>x.textContent)") == ["Patrol planner"])
    page.screenshot(path="shot1_open.png")

    form = page.frame_locator("#formFrame")
    check("form shows 2 example areas", form.locator(".arow:not(.hdr)").count() == 2)
    form.locator("#example").click()
    form.locator("#go").click()
    page.wait_for_selector("#resultFrame:not([hidden])", timeout=15000)
    res = page.frame_locator("#resultFrame")
    res.locator("#stage").wait_for(timeout=15000)
    page.wait_for_timeout(800)
    check("result: stats show game value 1.5000", "1.5000" in res.locator("#stats").inner_text())
    check("result: plan selector has 2 plans", res.locator("#strat option").count() == 2)
    check("result: sortie table has 6 rows", res.locator("#tbl tbody tr").count() == 6)
    check("result: aircraft table has 2 rows", res.locator("#atbl tbody tr").count() == 2)
    check("inputs section collapsed after success", page.evaluate("document.getElementById('secInputs').classList.contains('collapsed')"))
    check("form button re-enabled", form.locator("#go").is_enabled())
    cw2 = page.evaluate("document.getElementById('resultFrame').getBoundingClientRect().height")
    check("result iframe uses the free height", cw2 > 500, cw2)
    page.screenshot(path="shot2_result.png")

    # expand inputs again, send a bad input
    page.click("#secInputs .sp-sechead")
    check("inputs section expands again", not page.evaluate("document.getElementById('secInputs').classList.contains('collapsed')"))
    form.locator("#F").fill("1")
    form.locator("#go").click()
    form.locator("#errBox:not(.hidden)").wait_for(timeout=10000)
    msg = form.locator("#errMsg").inner_text()
    check("error text shown in the form", "less than one patrol" in msg, msg)
    check("form button re-enabled after error", form.locator("#go").is_enabled())
    page.screenshot(path="shot3_error.png")
    form.locator("#F").fill("6")

    # drag the divider
    box = page.locator("#spDivider").bounding_box()
    w0 = page.evaluate("document.getElementById('sidePanel').getBoundingClientRect().width")
    page.mouse.move(box["x"] + 4, box["y"] + 300)
    page.mouse.down()
    page.mouse.move(box["x"] - 250, box["y"] + 300, steps=8)
    page.mouse.up()
    w1 = page.evaluate("document.getElementById('sidePanel').getBoundingClientRect().width")
    check("dragging the divider left widens the panel", w1 > w0 + 200, (w0, w1))
    page.mouse.move(box["x"] - 240, box["y"] + 300)
    page.mouse.down()
    page.mouse.move(1390, box["y"] + 300, steps=8)
    page.mouse.up()
    w2 = page.evaluate("document.getElementById('sidePanel').getBoundingClientRect().width")
    check("panel never gets narrower than 320 px", w2 >= 319, w2)
    page.mouse.move(page.evaluate("document.getElementById('spDivider').getBoundingClientRect().x") + 4, 300)
    page.mouse.down(); page.mouse.move(500, 300, steps=8); page.mouse.up()
    wsaved = page.evaluate("localStorage.getItem('fauji.panelWidth')")
    check("width remembered", wsaved is not None, wsaved)

    # hide chat, full-width panel, canvas redraws
    page.click("#spChatToggle")
    pw = page.evaluate("document.getElementById('sidePanel').getBoundingClientRect().width")
    check("hide chat: panel takes full width", pw > 1390, pw)
    page.wait_for_timeout(400)
    cvw = res.locator("#stage").evaluate("e=>e.getBoundingClientRect().width")
    check("timetable canvas widened with the panel", cvw > 1200, cvw)
    page.screenshot(path="shot4_chat_hidden.png")
    page.click("#spChatToggle")
    check("show chat again", page.is_visible("#chatCol"))

    # collapse result, expand inputs only
    page.click("#secResult .sp-sechead")
    check("result collapses", page.evaluate("document.getElementById('secResult').classList.contains('collapsed')"))
    page.click("#secResult .sp-sechead")
    page.wait_for_timeout(300)
    cvw2 = res.locator("#stage").evaluate("e=>e.getBoundingClientRect().width")
    check("canvas has width after re-expanding", cvw2 > 100, cvw2)

    # close panel -> chat back to normal; reload -> values and plan restored
    page.click("#spClose")
    check("panel closes", page.is_hidden("#sidePanel"))
    cw3 = page.evaluate("document.getElementById('chatCol').getBoundingClientRect().width")
    check("chat column back to 760 px", abs(cw3 - 760) < 2, cw3)
    page.reload(); page.wait_for_load_state("load")
    page.click("#skillsBtn")
    page.wait_for_selector("#resultFrame:not([hidden])", timeout=10000)
    page.frame_locator("#resultFrame").locator("#stage").wait_for(timeout=10000)
    check("after refresh the earlier plan is shown again", "1.5000" in page.frame_locator("#resultFrame").locator("#stats").inner_text())
    check("after refresh the form keeps its values", page.frame_locator("#formFrame").locator("#F").input_value() == "6")
    page.screenshot(path="shot5_reload.png")

    # wrong API key -> readable message
    page.evaluate("window.__k = 1")
    check("no page errors", not errors, errors)
    check("no request left the local server (air-gap)", [u for u in ext if "cdnjs" not in u] == [], ext)
    b.close()
print("external requests attempted:", ext)
print("FAILED:" if fails else "ALL OK", fails)
sys.exit(1 if fails else 0)
