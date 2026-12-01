import os
import json, urllib.request
from playwright.sync_api import sync_playwright
URL = "http://127.0.0.1:8765/chatbot.html"
fails = []
def check(name, cond, extra=""):
    print(("ok   " if cond else "FAIL ") + name + (" " + str(extra)[:300] if (extra and not cond) else ""))
    if not cond: fails.append(name)
def calls(): return json.loads(urllib.request.urlopen("http://127.0.0.1:8765/_calls").read())
def idle(page, n=None):
    # wait until the answer has arrived: 2 more messages (question + reply) and the Send button free again
    page.wait_for_function("(%d < 0 || messages.length >= %d) && !document.getElementById('sendBtn').disabled" % (-1 if n is None else n, -1 if n is None else n), timeout=15000)
def send(page, text):
    n = page.evaluate("messages.length")
    page.fill("#promptInput", text); page.click("#sendBtn"); idle(page, n + 2)

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None, args=["--no-sandbox"])
    ctx = b.new_context(viewport={"width": 1300, "height": 850})
    ext = []
    def route(r):
        u = r.request.url
        if u.startswith("http://127.0.0.1:8765"): r.continue_()
        elif "marked" in u: r.fulfill(content_type="application/javascript", body="window.marked={parse:t=>t};")
        else: ext.append(u); r.abort()
    ctx.route("**/*", route)
    page = ctx.new_page(); errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append("console:" + m.text) if m.type == "error" else None)
    page.goto(URL); page.wait_for_load_state("load")

    # 1. no plan yet: no chip, ordinary chat unchanged
    check("no chip before a plan exists", page.locator("#planChip").count() == 0)
    send(page, "What is a CAP?")
    c = calls()
    check("no plan: /chat got no plan text", c["plan_prompts"][-1] is None)
    check("no plan: router was asked", len(c["route"]) == 1)
    check("no plan: turn is not marked as private", page.evaluate("messages[1].with_doc") is False)

    # 2. generate a plan -> chip appears
    page.click("#skillsBtn")
    form = page.frame_locator("#formFrame")
    form.locator("#example").click(); form.locator("#go").click()
    page.wait_for_selector("#resultFrame:not([hidden])", timeout=15000)
    page.wait_for_selector("#planChip", timeout=5000)
    chip = page.text_content("#planChip")
    check("chip says the plan is attached", "Patrol plan attached" in chip)
    check("chip has Explain this plan and x", "Explain this plan" in chip and page.locator("#planChip .x").count() == 1)
    stored = page.evaluate("sessionStorage.getItem('patrolPlanText')")
    check("plan text stored", stored and "Game value z*: 1.5" in stored and "AC-1 (3 patrols, 6 flying hours)" in stored, stored)
    check("plan text has both plans", "Plan 1, probability 0.5: High=3, Medium=3." in stored and "Plan 2, probability 0.5: High=2, Medium=4." in stored)
    page.screenshot(path="plan_chip.png")

    # 3. a typed question carries the plan
    send(page, "Why does Medium get more patrols in Plan 2?")
    c = calls()
    pp = c["plan_prompts"][-1]
    check("question reached /chat", c["chat"][-1] == "Why does Medium get more patrols in Plan 2?")
    check("server built the plan prompt", pp and "=== PATROL PLAN ===" in pp and "Game value z*: 1.5" in pp, pp)
    check("plan prompt carries the question", pp and "Question: Why does Medium get more patrols in Plan 2?" in pp)
    check("plan attached: router NOT asked", len(c["route"]) == 1, c["route"])
    check("plan attached: a question with patrol words reaches /chat, no offer", page.locator("#skillOffer").count() == 0)
    check("answer shown", "Stub answer." in page.text_content("#chatWindow"))
    check("sources list starts with the plan", "Attached patrol plan" in page.text_content("#chatWindow"))
    check("plan turn marked private (feedback without conversation)", page.evaluate("messages[messages.length-1].with_doc") is True)

    # 4. x detaches: next question has no plan, chip stays with Attach again, text kept
    page.click("#planChip .x")
    check("after x: chip says not attached", "not attached" in page.text_content("#planChip") and "Attach again" in page.text_content("#planChip"))
    check("after x: text kept in storage", page.evaluate("!!sessionStorage.getItem('patrolPlanText')"))
    send(page, "How many sorties does AC-1 fly?")
    c = calls()
    check("detached: /chat got no plan", c["plan_prompts"][-1] is None)
    check("detached: router asked again", len(c["route"]) == 2, c["route"])
    page.screenshot(path="plan_detached.png")

    # 4b. detached + a planning request -> the planner offer comes back
    page.fill("#promptInput", "Plan patrols for my 5 aircraft over 8 airfields"); page.click("#sendBtn")
    page.wait_for_selector("#skillOffer", timeout=10000)
    check("detached: planning request offers the planner", "Open the planner?" in page.text_content("#skillOffer"))
    check("offer guide has the sentence about the attached plan", "After the plan is made" in page.text_content("#skillOffer") and "questions about it" in page.text_content("#skillOffer"))
    n = page.evaluate("messages.length")
    page.click("#skillOffer >> text=No, just answer"); idle(page, n + 2)

    # 5. Attach again -> plan is sent again, no new Generate needed
    page.click("#planChip >> text=Attach again")
    check("attach again: chip attached", "Patrol plan attached" in page.text_content("#planChip"))
    send(page, "How many sorties does AC-1 fly?")
    check("re-attached: plan sent again", calls()["plan_prompts"][-1] and "AC-1 (3 patrols" in calls()["plan_prompts"][-1])

    # 6. Explain this plan -> ready-made question, no router call, plan attached
    n_route = len(calls()["route"])
    n = page.evaluate("messages.length")
    page.click("#planChip >> text=Explain this plan"); idle(page, n + 2)
    c = calls()
    check("explain: canned question sent", c["chat"][-1].startswith("Explain this patrol plan:"), c["chat"][-1])
    check("explain: router not asked", len(c["route"]) == n_route)
    check("explain: plan attached to it", c["plan_prompts"][-1] and "=== PATROL PLAN ===" in c["plan_prompts"][-1])
    check("explain: typing box empty afterwards", page.input_value("#promptInput") == "")

    # 7. refresh: chip comes back from storage (chat itself starts empty)
    page.reload(); page.wait_for_load_state("load")
    check("after refresh: chip restored, attached", page.locator("#planChip").count() == 1 and "Patrol plan attached" in page.text_content("#planChip"))
    page.click("#planChip .x"); page.reload(); page.wait_for_load_state("load")
    check("after refresh: detached state restored", "not attached" in page.text_content("#planChip"))
    page.click("#planChip >> text=Attach again")

    # 8. plan + uploaded file -> server says so, page shows the error, nothing breaks
    page.evaluate("docs = [{doc_id:'d1', name:'a.pdf', busy:false}]; renderChips();")
    page.fill("#promptInput", "Question with both"); page.click("#sendBtn")
    page.wait_for_function("document.getElementById('status').textContent.startsWith('Error')", timeout=10000)
    st = page.text_content("#status")
    check("plan + file: clear message", "Remove the file or the patrol plan" in st, st)
    page.evaluate("docs = []; renderChips();")
    idle(page)

    # 9. new Generate replaces the text and attaches again
    page.click("#planChip .x")
    if page.is_hidden("#sidePanel"): page.click("#skillsBtn")
    if page.evaluate("document.getElementById('secInputs').classList.contains('collapsed')"): page.click("#secInputs .sp-sechead")
    form.locator("#N").fill("3"); form.locator("#go").click()
    page.wait_for_function("(sessionStorage.getItem('patrolPlanText')||'').includes('Inputs: 3 aircraft')", timeout=15000)
    check("new plan: chip attached again", "Patrol plan attached" in page.text_content("#planChip"))

    check("nothing loaded from the internet", ext == [], ext)
    errs = [e for e in errors if "status of 400" not in e]     # the 400 is the expected plan+file refusal
    check("no page errors", errs == [], errs)
    b.close()
print("\n%d failed" % len(fails) if fails else "\nall passed")
