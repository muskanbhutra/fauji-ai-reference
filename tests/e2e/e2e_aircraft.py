"""Browser test for the aircraft-specification skill in the side panel of the redesigned page (chatbot_v4.html),
against the stub server (fake model) and the real aircraft library in data/aircraft/. run_e2e.sh runs it.
Screenshots land in tests/e2e/_work/."""
import os
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8765/chatbot_v4.html"
fails, ext = [], []


def check(name, cond, extra=""):
    print(("ok   " if cond else "FAIL ") + name + (" " + str(extra) if (extra and not cond) else ""))
    if not cond:
        fails.append(name)


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None, args=["--no-sandbox"])
    ctx = b.new_context(viewport={"width": 1400, "height": 900}, accept_downloads=True)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def route(r):
        u = r.request.url
        if u.startswith("http://127.0.0.1:8765"):
            r.continue_()
        elif "marked" in u and "/skills/" not in r.request.frame.url:   # the chat page's Markdown library (the CDN is offline here)
            r.fulfill(content_type="application/javascript", body="window.marked={parse:t=>t};")
        else:
            ext.append((u, r.request.frame.url))
            r.abort()
    ctx.route("**/*", route)
    page.goto(URL)
    page.wait_for_load_state("load")

    page.click("#skillsBtn")
    check("panel opens", page.is_visible("#sidePanel"))
    opts = page.eval_on_selector_all("#skillSelect option", "o=>o.map(x=>x.textContent)")
    check("dropdown: Patrol planner + Aircraft specifications", opts == ["Patrol planner", "Aircraft specifications"], opts)

    # ---- switch to the aircraft skill
    page.select_option("#skillSelect", "aircraft_specs")
    form = page.frame_locator("#formFrame")
    form.locator("#cats .pick").first.wait_for(timeout=10000)
    check("picker: 5 categories", form.locator("#cats .cat").count() == 5, form.locator("#cats .cat").count())
    check("picker: 7 aircraft", form.locator("#cats .pick").count() == 7)
    check("guide shows the aircraft text", "aircraft library" in page.inner_text("#guideBody"))
    check("result says no comparison yet", "No comparison yet" in page.inner_text("#resultEmpty"))
    check("button disabled with nothing chosen", not form.locator("#go").is_enabled())

    form.locator("label.pick", has_text="Dassault Rafale").locator("input").check()
    form.locator("label.pick", has_text="Sukhoi Su-30MKI").locator("input").check()
    check("count shows 2 of 4", form.locator("#count").inner_text() == "2 of 4 chosen")
    form.locator("#go").click()
    page.wait_for_selector("#resultFrame:not([hidden])", timeout=10000)
    rep = page.frame_locator("#resultFrame")
    rep.locator("#tbl tbody tr").first.wait_for(timeout=10000)
    heads = rep.locator("#tbl thead th").all_inner_texts()
    check("report: criterion column + 2 aircraft", len(heads) == 3 and "Dassault Rafale" in heads[1], heads)
    check("report: 26 criteria + 7 group rows", rep.locator("#tbl tbody tr").count() == 33, rep.locator("#tbl tbody tr").count())
    mtow = rep.locator("#tbl tbody tr", has_text="Max take-off weight").locator("td").all_inner_texts()
    check("Rafale MTOW shown as 24,500 kg", mtow[1].startswith("24,500 kg"), mtow)
    check("Su-30MKI MTOW shown as 38,800 kg", mtow[2].startswith("38,800 kg"), mtow)
    speed = rep.locator("#tbl tbody tr", has_text="Max speed").locator("td").all_inner_texts()
    check("Mach written as 'Mach 1.8'", speed[1].startswith("Mach 1.8"), speed)
    check("sources listed under the table", rep.locator("#sources li").count() >= 3, rep.locator("#sources li").count())
    check("every source has a link", rep.locator("#sources li a").count() == rep.locator("#sources li").count())
    check("inputs collapsed after the report appears", page.evaluate("document.getElementById('secInputs').classList.contains('collapsed')"))
    page.screenshot(path="air1_notes_on.png")

    # ---- notes switch
    check("notes visible by default", rep.locator("td .note").first.is_visible())
    rep.locator("#showNotes").uncheck()
    check("notes hidden after unticking", not rep.locator("td .note").first.is_visible())
    page.screenshot(path="air2_notes_off.png")
    rep.locator("#showNotes").check()

    # ---- CSV
    with page.expect_download() as d:
        rep.locator("#csv").click()
    path = d.value.path()
    text = open(path, encoding="utf-8-sig").read()
    check("CSV file name", d.value.suggested_filename == "aircraft_comparison_rafale_su30mki.csv", d.value.suggested_filename)
    check("CSV: header + 26 rows", len(text.strip().splitlines()) == 27, len(text.strip().splitlines()))
    check("CSV has the Rafale MTOW", "24,500 kg" in text)

    # ---- step 3: the compared aircraft are attached to the chat
    def calls():
        return page.request.get("http://127.0.0.1:8765/_calls").json()

    def send_and_wait(text=None, click=None):
        n = len(calls()["chat"])
        if click:
            page.click(click)
        else:
            page.fill("#promptInput", text)
            page.click("#sendBtn")
        page.wait_for_function("n => fetch('http://127.0.0.1:8765/_calls').then(r => r.json()).then(j => j.chat.length > n)", arg=n, timeout=10000)
        page.wait_for_function("() => !document.getElementById('stopBtn') || document.getElementById('stopBtn').disabled", timeout=10000)
        return calls()

    chip = page.locator("#aircraftChip")
    check("chip: aircraft attached", chip.is_visible() and "Aircraft attached: Dassault Rafale, Sukhoi Su-30MKI" in chip.inner_text(), chip.inner_text() if chip.count() else "")
    check("chip offers Compare these aircraft", chip.locator("button", has_text="Compare these aircraft").count() == 1)
    n_route = len(calls()["route"])
    c = send_and_wait(click="#aircraftChip button:has-text('Compare these aircraft')")
    check("ready question sent", c["chat"][-1].startswith("Compare these aircraft:"), c["chat"][-1])
    check("ready question carries the aircraft", c["aircraft"][-1] == ["rafale", "su30mki"], c["aircraft"][-1])
    check("server built the aircraft prompt", c["aircraft_prompts"] >= 1)
    c = send_and_wait("Which of these suits a high-altitude strike?")
    check("typed question carries the aircraft", c["aircraft"][-1] == ["rafale", "su30mki"], c["aircraft"][-1])
    check("router not asked while aircraft are attached", len(c["route"]) == n_route, c["route"][n_route:])
    srcs = page.locator(".sources .doc").all_text_contents()
    check("answer sources start with the aircraft library", srcs and srcs[0] == "Aircraft library: Dassault Rafale", srcs[:3])
    page.click("#aircraftChip button.x")
    check("after x: chip says not attached", "Aircraft not attached" in chip.inner_text())
    c = send_and_wait("What does the doctrine say about air superiority?")
    check("after x: no aircraft sent", c["aircraft"][-1] is None, c["aircraft"][-1])
    check("after x: router asked again", len(c["route"]) == n_route + 1)
    page.click("#aircraftChip button:has-text('Attach again')")
    check("attach again: chip attached", "Aircraft attached" in chip.inner_text())
    page.screenshot(path="air6_chip.png")

    # ---- at most 4
    page.click("#secInputs .sp-sechead")
    for name in ["HAL Tejas", "HAL Prachand"]:
        form.locator("label.pick", has_text=name).locator("input").check()
    check("4 chosen", form.locator("#count").inner_text() == "4 of 4 chosen")
    check("a 5th cannot be ticked", form.locator("label.pick", has_text="Boeing C-17").locator("input").is_disabled())
    form.locator("#go").click()
    page.wait_for_timeout(1500)
    rep = page.frame_locator("#resultFrame")
    rep.locator("#tbl tbody tr").first.wait_for(timeout=10000)
    check("report with 4 aircraft", rep.locator("#tbl thead th").count() == 5, rep.locator("#tbl thead th").count())
    page.screenshot(path="air3_four.png")

    # ---- switch to patrol and back: both keep their state
    page.select_option("#skillSelect", "patrol_planning")
    pf = page.frame_locator("#formFrame")
    pf.locator("#example").wait_for(timeout=10000)
    check("patrol form back after switching", pf.locator("#go").inner_text() == "Generate timetable")
    pf.locator("#example").click()
    pf.locator("#go").click()
    page.wait_for_selector("#resultFrame:not([hidden])", timeout=15000)
    page.frame_locator("#resultFrame").locator("#stage").wait_for(timeout=15000)
    page.wait_for_timeout(800)
    check("patrol planner still works (game value 1.5000)", "1.5000" in page.frame_locator("#resultFrame").locator("#stats").inner_text())
    page.locator("#planChip").wait_for(timeout=5000)
    check("one at a time: new plan attached", "Patrol plan attached" in page.inner_text("#planChip"))
    check("one at a time: aircraft detached by the plan", "Aircraft not attached" in chip.inner_text())
    c = send_and_wait("How many patrols does AC-1 fly?")
    check("plan question sends no aircraft", c["aircraft"][-1] is None)
    page.click("#aircraftChip button:has-text('Attach again')")
    check("one at a time: aircraft attached again", "Aircraft attached" in chip.inner_text())
    check("one at a time: plan detached by the aircraft", "Patrol plan not attached" in page.inner_text("#planChip"))
    c = send_and_wait("Which has the higher ceiling?")
    check("aircraft question sends the 4 aircraft, no plan", c["aircraft"][-1] == ["rafale", "su30mki", "tejas", "prachand"], c["aircraft"][-1])
    page.select_option("#skillSelect", "aircraft_specs")
    form = page.frame_locator("#formFrame")
    form.locator("#cats .pick").first.wait_for(timeout=10000)
    checked = form.locator("#cats input:checked").count()
    check("selection remembered (4 still ticked)", checked == 4, checked)
    page.frame_locator("#resultFrame").locator("#tbl tbody tr").first.wait_for(timeout=10000)
    check("last comparison shown again", page.frame_locator("#resultFrame").locator("#tbl thead th").count() == 5)

    # ---- reload the tab: the skill and the report stay
    page.reload(); page.wait_for_load_state("load")
    page.click("#skillsBtn")
    check("after reload the panel opens on Aircraft specifications", page.input_value("#skillSelect") == "aircraft_specs")
    page.frame_locator("#resultFrame").locator("#tbl tbody tr").first.wait_for(timeout=10000)
    check("after reload the report is shown", page.frame_locator("#resultFrame").locator("#tbl thead th").count() == 5)
    check("after reload the aircraft chip is back, attached", "Aircraft attached: Dassault Rafale" in page.inner_text("#aircraftChip"))
    page.click("#newChatBtn")
    check("New chat removes the aircraft chip", page.locator("#aircraftChip").count() == 0)
    check("New chat removes the plan chip", page.locator("#planChip").count() == 0)
    c = send_and_wait("What is force protection?")
    check("after New chat no aircraft are sent", c["aircraft"][-1] is None)
    check("after New chat the router is asked again", c["route"][-1] == "what is force protection?", c["route"][-1:])

    # ---- step 4: the router offers the aircraft skill
    def type_and_offer(text):
        page.fill("#promptInput", text)
        page.click("#sendBtn")
        page.locator("#skillOffer").wait_for(timeout=10000)
        return page.inner_text("#skillOffer .sp-offer-q")

    q = type_and_offer("Compare the Rafale and the Tejas")
    check("offer names both aircraft", q == "Compare Dassault Rafale and HAL Tejas in the side panel?", q)
    check("offer has Open comparison", page.locator("#skillOffer button.sp-yes").inner_text() == "Open comparison")
    check("nothing sent to the chat yet", len(calls()["chat"]) == len(c["chat"]))
    c = send_and_wait(click="#skillOffer button.sp-yes")
    check("Open comparison: the typed question is sent", c["chat"][-1] == "Compare the Rafale and the Tejas", c["chat"][-1])
    check("Open comparison: sent with both aircraft", c["aircraft"][-1] == ["rafale", "tejas"], c["aircraft"][-1])
    check("Open comparison: panel on Aircraft specifications", page.input_value("#skillSelect") == "aircraft_specs")
    page.frame_locator("#resultFrame").locator("#tbl thead th").nth(2).wait_for(timeout=10000)
    heads = page.frame_locator("#resultFrame").locator("#tbl thead th").all_inner_texts()
    check("Open comparison: report shows Rafale and Tejas", len(heads) == 3 and "Dassault Rafale" in heads[1] and "HAL Tejas" in heads[2], heads)
    ff = page.frame_locator("#formFrame")
    ff.locator("#cats .pick").first.wait_for(timeout=10000)
    ticked = [t.strip() for t in ff.locator("label.pick:has(input:checked)").all_inner_texts()]
    check("Open comparison: picker shows the two aircraft ticked", len(ticked) == 2 and any("Rafale" in t for t in ticked) and any("Tejas" in t for t in ticked), ticked)
    check("Open comparison: chip attached", "Aircraft attached: Dassault Rafale, HAL Tejas" in page.inner_text("#aircraftChip"))
    page.screenshot(path="air7_routed.png")

    page.click("#newChatBtn")
    q = type_and_offer("Give me the specifications of the F-35")
    check("aircraft not in the library: offer to open the picker", "Open the aircraft picker?" in q and
          page.locator("#skillOffer button.sp-yes").inner_text() == "Open picker", q)
    n = len(calls()["chat"])
    page.click("#skillOffer button.sp-yes")
    page.wait_for_timeout(800)
    check("Open picker: nothing sent, question stays in the box",
          len(calls()["chat"]) == n and page.input_value("#promptInput") == "Give me the specifications of the F-35")
    check("Open picker: panel on Aircraft specifications", page.input_value("#skillSelect") == "aircraft_specs")

    page.fill("#promptInput", "")
    q = type_and_offer("Compare the Su-30MKI with others")
    check("one aircraft: offer to show its specifications", q == "Show the specifications of Sukhoi Su-30MKI in the side panel?", q)
    c = send_and_wait(click="#skillOffer button:has-text('No, just answer')")
    check("No, just answer: question sent without aircraft", c["chat"][-1] == "Compare the Su-30MKI with others" and c["aircraft"][-1] is None)
    check("No, just answer: no chip", page.locator("#aircraftChip").count() == 0)

    q = type_and_offer("Please plan patrols for 3 aircraft")
    check("patrol offer unchanged", q == "This looks like a patrol-planning problem. Open the planner?", q)
    page.click("#skillOffer button.sp-yes")
    check("Open planner switches the panel from aircraft to patrol", page.input_value("#skillSelect") == "patrol_planning")
    page.frame_locator("#formFrame").locator("#solveBtn, button").first.wait_for(timeout=10000)

    # ---- phone width
    phone = b.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    phone.route("**/*", route)
    m = phone.new_page()
    m.on("pageerror", lambda e: errors.append(str(e)))
    m.goto(URL); m.wait_for_load_state("load")
    m.click("#skillsBtn")
    m.select_option("#skillSelect", "aircraft_specs")
    mf = m.frame_locator("#formFrame")
    mf.locator("#cats .pick").first.wait_for(timeout=10000)
    mf.locator("label.pick", has_text="Dassault Rafale").locator("input").check()
    mf.locator("label.pick", has_text="HAL Tejas").locator("input").check()
    m.screenshot(path="air4_phone_picker.png")
    mf.locator("#go").click()
    m.wait_for_selector("#resultFrame:not([hidden])", timeout=10000)
    mr = m.frame_locator("#resultFrame")
    mr.locator("#tbl tbody tr").first.wait_for(timeout=10000)
    m.wait_for_timeout(500)
    m.screenshot(path="air5_phone_report.png")
    sticky = mr.locator("#tbl td.crit").first.evaluate("e => getComputedStyle(e).position")
    check("phone: criterion column stays in place while scrolling sideways", sticky == "sticky", sticky)

    check("no script errors", not errors, errors)
    skill_ext = [u for u, f in ext if "/skills/" in f]
    check("skill pages load nothing from the internet", not skill_ext, skill_ext)
    b.close()

print("e2e_aircraft:", "PASSED" if not fails else "FAILED: " + ", ".join(fails))
raise SystemExit(1 if fails else 0)
