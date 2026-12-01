// Page test for server/chatbot_v4.html with a simulated server and a simulated Google sign-in (no GPU, no network).
// Run on the Mac:  NODE_PATH=<folder with node_modules/jsdom> node tests/test_chatbot_v4_page.js
const { JSDOM, VirtualConsole, ResourceLoader } = require("jsdom");
const fs = require("fs"), path = require("path");
const { TextDecoder } = require("util");
const pageFile = path.join(__dirname, "..", "server", "chatbot_v4.html");
const html = fs.readFileSync(pageFile, "utf8");

let routerSkill = "none", calls = [], clipboard = null, errors = [], chat401Once = false;
const enc = new TextEncoder();
const b64 = o => Buffer.from(JSON.stringify(o)).toString("base64url");
const jwt = (email, expInSeconds = 3600) => `${b64({ alg: "RS256" })}.${b64({ email, exp: Math.floor(Date.now() / 1000) + expInSeconds })}.sig`;
function streamBody(lines) { let i = 0; return { getReader: () => ({ read: async () => i < lines.length ? { value: enc.encode(lines[i++] + "\n"), done: false } : { done: true } }) }; }
async function fakeFetch(url, opts = {}) {
  const body = opts.body && typeof opts.body === "string" ? JSON.parse(opts.body) : null;
  const headers = Object.fromEntries(new Headers(opts.headers || {}));
  calls.push({ url, body, headers });
  if (url.endsWith("/chat") && chat401Once) { chat401Once = false; return { ok: false, status: 401, statusText: "Unauthorized", json: async () => ({ detail: "Sign in required." }) }; }
  if (url.endsWith("/skills/route")) return { ok: true, status: 200, json: async () => ({ skill: routerSkill }) };
  if (url.endsWith("/chat")) return { ok: true, status: 200, body: streamBody([
    JSON.stringify({ turn_id: "t1", sources: [{ doc_id: "doc A", snippet: "excerpt" }] }),
    JSON.stringify({ turn_id: "t1", chunk: "Hello " }), JSON.stringify({ turn_id: "t1", chunk: "world" }),
    JSON.stringify({ turn_id: "t1", done: true })]) };
  if (url.endsWith("/feedback/details")) return { ok: true, status: 200, json: async () => ({}) };
  if (url.endsWith("/feedback")) return { ok: true, status: 200, json: async () => ({}) };
  return { ok: false, status: 404, statusText: "x", json: async () => ({}) };
}
// local files (skills/*.js, *.css, iframes) are loaded for real; web addresses (marked, Google's script) are not fetched
class Loader extends ResourceLoader { fetch(url, o) { return /^https?:/.test(url) ? Promise.resolve(Buffer.from("")) : super.fetch(url, o); } }
const vc = new VirtualConsole(); vc.on("jsdomError", e => { const m = String(e.message || e); if (!/Not implemented: navigation/.test(m)) errors.push(m); });

// one page, with a fake sessionStorage (file:// pages have none), a fake marked and a fake Google sign-in
function makeDom(store = {}) {
  const g = { initialized: null, prompts: 0, disabled: false, cb: null };
  const dom = new JSDOM(html, { runScripts: "dangerously", resources: new Loader(), url: "file://" + pageFile, virtualConsole: vc, pretendToBeVisual: true,
    beforeParse(w) {
      w.fetch = fakeFetch; w.Headers = Headers; w.TextDecoder = TextDecoder; w.AbortController = AbortController; w.marked = { parse: s => "<p>" + s + "</p>" };
      w.crypto.randomUUID = () => "sess-1"; Object.defineProperty(w.navigator, "clipboard", { value: { writeText: async t => { clipboard = t; } } });
      Object.defineProperty(w, "sessionStorage", { value: { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: k => { delete store[k]; }, clear: () => { Object.keys(store).forEach(k => delete store[k]); } } });
      w.google = { accounts: { id: { initialize: o => { g.initialized = o; g.cb = o.callback; }, renderButton: () => {}, prompt: () => { g.prompts++; }, disableAutoSelect: () => { g.disabled = true; } } } };
      w.__gsiLoaded = true;
    } });
  return { dom, w: dom.window, d: dom.window.document, g, store };
}
const sleep = ms => new Promise(r => setTimeout(r, ms));
let fails = 0;
const check = (name, ok) => { console.log((ok ? "PASS " : "FAIL ") + name); if (!ok) fails++; };

(async () => {
  const A = makeDom(); const w = A.w, d = A.d, $ = id => d.getElementById(id);
  await sleep(600);
  check("page loads without script errors", errors.length === 0);

  // ---- signed out
  check("signed out: the sign-in screen covers the page, no account button", !$("signin").hidden && $("userWrap").hidden);
  check("Google sign-in is started with our client ID", A.g.initialized && A.g.initialized.client_id === "YOUR_CLIENT_ID.apps.googleusercontent.com");
  check("page keeps the shared API key (as agreed, for now)", /const API_KEY = "[^"]{20,}";/.test(html));
  check("sign-in screen tells users that feedback is saved with their email and the conversation", $("signin").textContent.includes("email address and the conversation"));

  // a message sent while signed out waits (nothing reaches the server) and is sent after sign-in
  $("promptInput").value = "What is force protection?"; $("promptInput").dispatchEvent(new w.Event("input"));
  $("sendBtn").click(); await sleep(200);
  check("a request made while signed out is held back (nothing sent to the server)", calls.length === 0);
  const token1 = jwt("Officer@Gmail.com");
  A.g.cb({ credential: token1 }); await sleep(400);
  check("after signing in: sign-in screen gone, account button shows the initial and the address", $("signin").hidden && !$("userWrap").hidden && $("userBtn").textContent === "O" && $("userEmail").textContent === "Officer@Gmail.com");
  check("the held-back question is then sent", calls.some(c => c.url.endsWith("/chat")));
  const chatCall = calls.find(c => c.url.endsWith("/chat"));
  check("chat call carries 'Authorization: Bearer <token>' and no x-api-key", chatCall.headers.authorization === "Bearer " + token1 && !("x-api-key" in chatCall.headers));
  check("the Skills router call is signed in the same way", calls.filter(c => c.url.endsWith("/skills/route")).every(c => c.headers.authorization === "Bearer " + token1 && !("x-api-key" in c.headers)));
  check("token kept in the tab's session storage", A.store["fauji.idToken"] === token1);
  check("answer rendered with Sources and 4 icons", $("msg-1").querySelector(".response").textContent === "Hello world" && !!$("msg-1").querySelector("details.sources") && $("msg-1").querySelectorAll(".toolbar button").length === 4);
  check("Send back / Stop disabled after streaming; input cleared", !$("sendBtn").disabled && $("stopBtn").disabled && $("promptInput").value === "");

  // ---- the usual page behaviour, now signed in
  $("msg-1").querySelectorAll(".toolbar button")[0].click(); await sleep(50);
  check("copy puts the answer text on the clipboard", clipboard === "Hello world");
  let promptUsed = false; w.prompt = () => { promptUsed = true; return ""; };
  $("msg-1").querySelectorAll(".toolbar button")[2].click(); await sleep(100);
  const fb = calls.find(c => c.url.endsWith("/feedback"));
  check("thumbs up sends turn_id + vote to /feedback, signed in", !!fb && fb.body.turn_id === "t1" && fb.body.vote === "up" && fb.headers.authorization === "Bearer " + token1);
  check("thumbs up button marked active", $("msg-1").querySelectorAll(".toolbar button")[2].className === "active-up");
  check("a plain answer is voted with skill null and with_document false", fb.body.skill === null && fb.body.with_document === false);
  // ---- thumbs down: the reasons form (no browser prompt box)
  calls = [];
  $("msg-1").querySelectorAll(".toolbar button")[3].click(); await sleep(150);
  const fbDown = calls.find(c => c.url.endsWith("/feedback"));
  check("thumbs down saves the vote first (comment empty, conversation included)", !!fbDown && fbDown.body.vote === "down" && fbDown.body.comment === null && fbDown.body.messages.length === 2);
  check("thumbs down opens the form instead of the browser prompt box", !!$("fb-form-1") && !promptUsed);
  check("the form offers the reasons", $("fb-form-1").querySelectorAll(".fb-chip").length === 7);
  const chips = $("fb-form-1").querySelectorAll(".fb-chip");
  chips[0].click(); chips[4].click(); chips[4].click(); chips[4].click();
  $("fb-form-1").querySelector("textarea").value = "  Cited the 1982 source.  ";
  calls = []; $("fb-form-1").querySelector(".fb-actions .primary").click(); await sleep(150);
  const det = calls.find(c => c.url.endsWith("/feedback/details"));
  check("Send posts the ticked reasons and the comment to /feedback/details, signed in", !!det && det.body.turn_id === "t1" && JSON.stringify(det.body.reasons) === JSON.stringify(["wrong", "repeats"]) && det.body.comment === "Cited the 1982 source." && det.headers.authorization === "Bearer " + token1);
  check("the details record does not repeat the conversation", !("messages" in det.body));
  check("the form closes after Send", !$("fb-form-1"));
  calls = []; $("msg-1").querySelectorAll(".toolbar button")[3].click(); await sleep(150);
  $("fb-form-1").querySelectorAll(".fb-actions button")[1].click(); await sleep(50);
  check("Skip closes the form and sends no details", !$("fb-form-1") && !calls.some(c => c.url.endsWith("/feedback/details")));
  calls = []; $("msg-1").querySelectorAll(".toolbar button")[3].click(); await sleep(150);
  $("fb-form-1").querySelector(".fb-actions .primary").click(); await sleep(50);
  check("Send with nothing ticked or written sends nothing", !$("fb-form-1") && !calls.some(c => c.url.endsWith("/feedback/details")));
  $("msg-1").querySelectorAll(".toolbar button")[3].click(); await sleep(150);
  $("msg-1").querySelectorAll(".toolbar button")[2].click(); await sleep(100);
  check("thumbs up while the form is open removes the form", !$("fb-form-1"));
  const before = calls.filter(c => c.url.endsWith("/chat")).length;
  $("msg-1").querySelectorAll(".toolbar button")[1].click(); await sleep(300);
  check("regenerate asks /chat again", calls.filter(c => c.url.endsWith("/chat")).length === before + 1);
  $("newChatBtn").click(); await sleep(50);
  check("New chat empties the conversation (welcome state back)", $("chatWindow").children.length === 0);
  calls = []; d.querySelector(".ex").click(); await sleep(300);
  check("clicking an example sends that question", calls.some(c => c.url.endsWith("/chat") && c.body.messages[0].content.startsWith("Explain the purpose")));
  $("newChatBtn").click(); calls = []; routerSkill = "patrol_planning";
  $("promptInput").value = "Plan a patrol for tomorrow"; $("sendBtn").click(); await sleep(300);
  check("patrol request shows the 'open the planner?' offer and is not sent to /chat", !!$("skillOffer") && !calls.some(c => c.url.endsWith("/chat")));
  check("Skills button opens the side panel", ($("skillsBtn").click(), !$("sidePanel").hidden));
  routerSkill = "none";
  check("paperclip is wired to the file input", $("attachBtn").getAttribute("onclick").includes("fileInput") && $("fileInput").accept === ".pdf,.docx,.txt");

  // ---- the server rejects the token (401): sign in again once, then the request is repeated
  $("skillsBtn").click(); $("newChatBtn").click(); calls = []; chat401Once = true;
  $("promptInput").value = "Second question"; $("sendBtn").click(); await sleep(300);
  check("401 from the server: the sign-in screen comes back and the request waits", !$("signin").hidden && calls.filter(c => c.url.endsWith("/chat")).length === 1);
  const token2 = jwt("officer@gmail.com");
  A.g.cb({ credential: token2 }); await sleep(400);
  const chats = calls.filter(c => c.url.endsWith("/chat"));
  check("after signing in again the same request is sent once more with the new token", chats.length === 2 && chats[1].headers.authorization === "Bearer " + token2 && $("signin").hidden);

  // ---- account menu and sign out
  check("account menu is closed until the button is clicked", $("userMenu").hidden);
  $("userBtn").click(); check("account menu opens", !$("userMenu").hidden);
  $("signOutBtn").click(); await sleep(50);
  check("Sign out stops auto sign-in and clears everything kept in the tab", A.g.disabled && Object.keys(A.store).length === 0);

  // ---- a page refresh within the hour, and an expired token
  const B = makeDom({ "fauji.idToken": jwt("back@gmail.com") }); await sleep(600);
  check("refresh with a valid token: no sign-in screen, address shown, no sign-in prompt", B.d.getElementById("signin").hidden && B.d.getElementById("userEmail").textContent === "back@gmail.com" && B.g.prompts === 0);
  const C = makeDom({ "fauji.idToken": jwt("late@gmail.com", -60) }); await sleep(600);
  check("expired token in the tab: sign-in screen, and Google is asked to sign the user in again", !C.d.getElementById("signin").hidden && C.g.prompts === 1);

  // ---- patrol plan + New chat (unchanged behaviour), signed in
  const D = makeDom({ "fauji.idToken": jwt("plan@gmail.com"), patrolPlanText: "PLAN TEXT", patrolPlanAttached: "1" }); await sleep(600);
  check("seeded plan shows 'Patrol plan attached' chip and is sent as plan_context", !!D.d.getElementById("planChip") && D.w.currentPlanContext() === "PLAN TEXT");
  // a follow-up question while a patrol plan is attached: voted with the skill label, and NOT treated as an uploaded file
  D.d.getElementById("promptInput").value = "Why is leg 2 so long?"; D.d.getElementById("sendBtn").click(); await sleep(400);
  const planChat = calls.filter(c => c.url.endsWith("/chat")).pop();
  check("the plan travels only in plan_context of /chat", !!planChat && planChat.body.plan_context === "PLAN TEXT" && !JSON.stringify(planChat.body.messages).includes("PLAN TEXT"));
  calls = []; D.d.getElementById("msg-1").querySelectorAll(".toolbar button")[2].click(); await sleep(100);
  const planVote = calls.find(c => c.url.endsWith("/feedback"));
  check("a plan follow-up vote carries skill 'patrol_planning', with_document false, and the conversation", !!planVote && planVote.body.skill === "patrol_planning" && planVote.body.with_document === false && planVote.body.messages.length === 2 && !JSON.stringify(planVote.body).includes("PLAN TEXT"));
  D.d.getElementById("newChatBtn").click(); await sleep(50);
  check("New chat removes the plan chip and stops sending the plan", !D.d.getElementById("planChip") && D.w.currentPlanContext() === "" && D.store.patrolPlanText === "");

  check("no unexpected script errors during the whole run", errors.length === 0);
  console.log(fails ? `\n${fails} check(s) FAILED` : "\nAll checks passed"); process.exit(fails ? 1 : 0);
})();
