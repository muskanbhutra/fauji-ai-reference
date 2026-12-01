// PWA checks: manifest, icons, page tags, and the service worker's rules (with fake caches and network).
// Run on the Mac:  node tests/test_pwa.js
const fs = require("fs"), path = require("path"), vm = require("vm");
const dir = path.join(__dirname, "..", "server");
let fails = 0;
const check = (n, ok) => { console.log((ok ? "PASS " : "FAIL ") + n); if (!ok) fails++; };
const pngSize = f => { const b = fs.readFileSync(path.join(dir, f)); return b.slice(0, 8).toString("hex") === "89504e470d0a1a0a" ? [b.readUInt32BE(16), b.readUInt32BE(20)] : null; };

// ---- manifest, icons, page
const m = JSON.parse(fs.readFileSync(path.join(dir, "manifest.webmanifest"), "utf8"));
check("manifest: name, standalone, start_url, theme colour", m.name && m.display === "standalone" && m.start_url === "./chatbot.html" && /^#/.test(m.theme_color));
check("manifest has 192 and 512 icons plus a maskable one", ["192x192", "512x512"].every(s => m.icons.some(i => i.sizes === s && i.purpose === "any")) && m.icons.some(i => i.purpose === "maskable"));
check("every manifest icon exists with its stated size", m.icons.every(i => { const s = pngSize(i.src); return s && i.sizes === s[0] + "x" + s[1]; }));
check("apple-touch-icon is 180x180", JSON.stringify(pngSize("icons/apple-touch-icon.png")) === "[180,180]");
const html = fs.readFileSync(path.join(dir, "chatbot_v4.html"), "utf8");
check("page links the manifest, theme colour and apple icon", ["rel=\"manifest\" href=\"manifest.webmanifest\"", "name=\"theme-color\"", "rel=\"apple-touch-icon\" href=\"icons/apple-touch-icon.png\""].every(x => html.includes(x)));
check("page registers sw.js only on http(s)", html.includes("register('sw.js')") && html.includes("location.protocol.indexOf('http') === 0"));

check("viewport allows notches and the on-screen keyboard", html.includes("viewport-fit=cover") && html.includes("interactive-widget=resizes-content"));
check("phone layout rules present (max-width 700px, full-screen Skills panel, 16px input)", html.includes("@media (max-width: 700px)") && html.includes("#layout.open #chatCol { display: none; }") && html.includes("#promptInput { font-size: 16px; }"));

// ---- service worker rules
const ORIGIN = "https://user.github.io";
const store = new Map(); let online = true, networkBody = "v1", netCalls = [], handlers = {};
const keyOf = r => typeof r === "string" ? r : r.url;
const caches = {
  keys: async () => ["fauji-pwa-v0", "fauji-pwa-v1"], delete: async () => true,
  match: async r => store.get(keyOf(r)) ? store.get(keyOf(r)).clone() : undefined,
  open: async () => ({ put: async (r, res) => { store.set(keyOf(r), res); } })
};
const sandbox = { self: { location: { origin: ORIGIN }, addEventListener: (t, f) => { handlers[t] = f; }, skipWaiting() {}, clients: { claim: async () => {} } },
  caches, URL, Response, Promise, console,
  fetch: async (u, o) => { netCalls.push([String(u.href || u), o]); if (!online) throw new TypeError("offline"); return new Response(networkBody, { status: 200 }); } };
vm.createContext(sandbox); vm.runInContext(fs.readFileSync(path.join(dir, "sw.js"), "utf8"), sandbox);
const run = async (method, url, mode = "no-cors") => { let p = null; handlers.fetch({ request: { method, url, mode }, respondWith: x => { p = x; } }); return p ? await p : null; };

(async () => {
  check("POST (chat, feedback, upload) is not touched", (await run("POST", ORIGIN + "/chat")) === null);
  check("calls to the tunnel server (other address) are not touched", (await run("GET", "https://YOUR-TUNNEL.trycloudflare.com/health")) === null);
  let r = await run("GET", ORIGIN + "/chatbot.html", "navigate");
  check("page comes from the network when online", (await r.text()) === "v1" && netCalls[0][1].cache === "no-cache");
  networkBody = "v2 with new tunnel address";
  r = await run("GET", ORIGIN + "/chatbot.html", "navigate");
  check("a changed page (new tunnel address) is picked up, not the old saved copy", (await r.text()) === "v2 with new tunnel address");
  online = false;
  r = await run("GET", ORIGIN + "/chatbot.html", "navigate");
  check("offline: the last saved page still opens", (await r.text()) === "v2 with new tunnel address");
  let failed = false; try { await run("GET", ORIGIN + "/never-seen.js"); } catch (e) { failed = true; }
  check("offline and never saved: the request fails normally", failed);
  online = true; await run("GET", ORIGIN + "/skills/patrol_timetable.html?ts=1"); await run("GET", ORIGIN + "/skills/patrol_timetable.html?ts=2");
  check("?ts=... reloads share one saved copy", [...store.keys()].filter(k => k.includes("patrol_timetable")).length === 1);
  const cdn = "https://cdnjs.cloudflare.com/ajax/libs/marked/4.3.0/marked.min.js";
  await run("GET", cdn); netCalls = []; await run("GET", cdn);
  check("marked (CDN) is kept after the first load", netCalls.length === 0);
  console.log(fails ? `\n${fails} check(s) FAILED` : "\nAll checks passed"); process.exit(fails ? 1 : 0);
})();
