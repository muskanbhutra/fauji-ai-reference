import os
import sys, json, urllib.request
from playwright.sync_api import sync_playwright
URL = "http://127.0.0.1:8765/chatbot.html"
fails = []
def check(name, cond, extra=""):
    print(("ok   " if cond else "FAIL ") + name + (" " + str(extra) if (extra and not cond) else ""))
    if not cond: fails.append(name)
def calls(): return json.loads(urllib.request.urlopen("http://127.0.0.1:8765/_calls").read())

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None, args=["--no-sandbox"])
    ctx = b.new_context(viewport={"width": 1300, "height": 800})
    ext = []
    def route(r):
        u = r.request.url
        if u.startswith("http://127.0.0.1:8765"): r.continue_()
        elif "marked" in u: r.fulfill(content_type="application/javascript", body="window.marked={parse:t=>t};")
        else: ext.append(u); r.abort()
    ctx.route("**/*", route)
    page = ctx.new_page(); errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL); page.wait_for_load_state("load")

    # 1. ordinary question -> straight to /chat, no offer
    page.fill("#promptInput", "What does the doctrine say about air patrols?")
    page.click("#sendBtn")
    page.wait_for_function("messages.length >= 2 && messages[1].content.length > 0", timeout=10000)
    check("ordinary question: no offer shown", page.locator("#skillOffer").count() == 0)
    check("ordinary question: reached /chat", calls()["chat"] == ["What does the doctrine say about air patrols?"], calls())
    check("ordinary question: router was asked", len(calls()["route"]) == 1)
    page.wait_for_function("!document.getElementById('sendBtn').disabled")

    # 2. patrol request -> offer with guide, nothing sent to /chat
    n_chat = len(calls()["chat"]); n_msgs = page.evaluate("messages.length")
    page.fill("#promptInput", "Plan patrols for my 5 aircraft over 8 airfields")
    page.click("#sendBtn")
    page.wait_for_selector("#skillOffer", timeout=10000)
    offer = page.text_content("#skillOffer")
    check("offer asks 'Open the planner?'", "Open the planner?" in offer)
    check("offer shows what it does / how it works / inputs",
          all(t in offer for t in ["What it does", "How it works", "What you need to provide", "Aircraft in the fleet", "Turnaround"]))
    check("offer: nothing sent to /chat yet", len(calls()["chat"]) == n_chat)
    check("offer: message not added to the chat yet", page.evaluate("messages.length") == n_msgs)
    check("offer: typed text stays in the box", page.input_value("#promptInput") == "Plan patrols for my 5 aircraft over 8 airfields")
    page.screenshot(path="route_offer.png")

    # 3. 'No, just answer' -> goes to /chat as before
    page.click("#skillOffer >> text=No, just answer")
    page.wait_for_function("messages.length >= %d" % (n_msgs + 2), timeout=10000)
    check("'No, just answer': offer removed", page.locator("#skillOffer").count() == 0)
    check("'No, just answer': message reached /chat", calls()["chat"][-1] == "Plan patrols for my 5 aircraft over 8 airfields")
    page.wait_for_function("!document.getElementById('sendBtn').disabled")

    # 4. patrol request + Enter key -> offer; 'Open planner' opens the panel, clears the box
    n_chat = len(calls()["chat"])
    page.fill("#promptInput", "Please schedule patrols for 3 aircraft")
    page.press("#promptInput", "Enter")
    page.wait_for_selector("#skillOffer", timeout=10000)
    check("Enter key also shows the offer", True)
    page.click("#skillOffer >> text=Open planner")
    check("'Open planner': panel opens", page.is_visible("#sidePanel"))
    check("'Open planner': offer removed", page.locator("#skillOffer").count() == 0)
    check("'Open planner': typing box cleared", page.input_value("#promptInput") == "")
    check("'Open planner': nothing sent to /chat", len(calls()["chat"]) == n_chat)
    page.screenshot(path="route_opened.png")

    # 5. Guide section in the panel
    check("panel has a Guide section, collapsed", page.evaluate("document.getElementById('secGuide').classList.contains('collapsed')"))
    page.click("#secGuide .sp-sechead")
    check("Guide section expands and has the text", "What you need to provide" in page.text_content("#guideBody"))
    page.screenshot(path="route_guide.png")
    page.click("#secGuide .sp-sechead")

    # 6. router too slow -> falls through to the normal chat after 5 s
    n_chat = len(calls()["chat"])
    page.fill("#promptInput", "slowrouter please plan patrols")
    page.click("#sendBtn")
    page.wait_for_function("messages.length >= 6", timeout=15000)
    page.wait_for_function("!document.getElementById('sendBtn').disabled && messages[messages.length-1].content.length > 0", timeout=15000)
    check("slow router: message still answered by /chat", len(calls()["chat"]) == n_chat + 1)
    page.wait_for_function("!document.getElementById('sendBtn').disabled")

    # 7. router unreachable (blocked) -> normal chat
    n_chat = len(calls()["chat"])
    page.route("**/skills/route", lambda r: r.abort())
    page.fill("#promptInput", "Plan patrols for 2 aircraft")
    page.click("#sendBtn")
    page.wait_for_function("messages.length >= 8", timeout=10000)
    page.wait_for_function("!document.getElementById('sendBtn').disabled && messages[messages.length-1].content.length > 0", timeout=15000)
    check("router unreachable: message still answered by /chat", len(calls()["chat"]) == n_chat + 1)
    page.wait_for_function("!document.getElementById('sendBtn').disabled")
    page.unroute("**/skills/route")

    # 8. empty box -> nothing happens
    n_route = len(calls()["route"])
    page.fill("#promptInput", "   ")
    page.click("#sendBtn")
    page.wait_for_timeout(300)
    check("empty message: router not called", len(calls()["route"]) == n_route)

    # 9. the patrol planner itself still works
    page.fill("#promptInput", "")
    form = page.frame_locator("#formFrame")
    form.locator("#example").click(); form.locator("#go").click()
    page.frame_locator("#resultFrame").locator("#stage").wait_for(timeout=15000)
    page.wait_for_timeout(500)
    check("planner still produces a timetable", "1.5000" in page.frame_locator("#resultFrame").locator("#stats").inner_text())
    check("no page errors", not errors, errors)
    check("nothing requested from outside the local server (except marked, stubbed)", ext == [], ext)
    b.close()
print("FAILED:" if fails else "ALL OK", fails)
sys.exit(1 if fails else 0)
