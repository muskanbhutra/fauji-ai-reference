"""Builds the folder the browser tests open: chatbot_v3.html with its two URLs pointed at the local stub server,
plus the skills/ files. Output: tests/e2e/_work/site/  (run_e2e.sh calls this)."""
import os, re, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "..", "server")
SITE = os.path.join(HERE, "_work", "site")

shutil.rmtree(SITE, ignore_errors=True)
os.makedirs(os.path.join(SITE, "skills"))
html = open(os.path.join(SERVER, "chatbot_v3.html")).read()
html, n1 = re.subn(r'^const CHAT_URL = .*$', 'const CHAT_URL = "http://127.0.0.1:8765/chat";', html, flags=re.M)
html, n2 = re.subn(r'^const FEEDBACK_URL = .*$', 'const FEEDBACK_URL = "http://127.0.0.1:8765/feedback";', html, flags=re.M)
assert n1 == 1 and n2 == 1, "CHAT_URL / FEEDBACK_URL lines not found in chatbot_v3.html"
open(os.path.join(SITE, "chatbot.html"), "w").write(html)
# the redesigned page, same URL change (used by e2e_aircraft.py)
v4 = open(os.path.join(SERVER, "chatbot_v4.html"), encoding="utf-8").read()
v4, n1 = re.subn(r'^const CHAT_URL = .*$', 'const CHAT_URL = "http://127.0.0.1:8765/chat";', v4, flags=re.M)
v4, n2 = re.subn(r'^const FEEDBACK_URL = .*$', 'const FEEDBACK_URL = "http://127.0.0.1:8765/feedback";', v4, flags=re.M)
assert n1 == 1 and n2 == 1, "CHAT_URL / FEEDBACK_URL lines not found in chatbot_v4.html"
# the redesigned page signs in with Google: in the test copy Google's script is replaced by a stand-in that signs in at once
# as e2e@example.com, with a token that never expires; stub_server.py accepts any bearer token ending in ".e2e-sig"
import base64, json
def _b64(o): return base64.urlsafe_b64encode(json.dumps(o).encode()).decode().rstrip("=")
E2E_TOKEN = _b64({"alg": "none"}) + "." + _b64({"email": "e2e@example.com", "exp": 4102444800}) + ".e2e-sig"
GIS_TAG = '<script src="https://accounts.google.com/gsi/client" async defer onload="window.__gsiLoaded = true; if (window.gsiReady) window.gsiReady();"></script>'
assert v4.count(GIS_TAG) == 1, "Google sign-in script tag not found in chatbot_v4.html"
v4 = v4.replace(GIS_TAG, '<script>window.google={accounts:{id:{initialize:function(o){o.callback({credential:"%s"});},renderButton:function(){},prompt:function(){},disableAutoSelect:function(){}}}};window.__gsiLoaded=true;</script>' % E2E_TOKEN)
open(os.path.join(SITE, "chatbot_v4.html"), "w", encoding="utf-8").write(v4)
for name in os.listdir(os.path.join(SERVER, "skills")):
    if name.endswith((".html", ".js", ".css")):                       # not the .bak_* copies
        shutil.copy(os.path.join(SERVER, "skills", name), os.path.join(SITE, "skills", name))
print("site built in", SITE)
