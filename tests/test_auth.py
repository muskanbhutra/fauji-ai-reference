"""Checks for server/auth.py: Google token checking, the old-key switch-over, and the middleware.
Run from the Fauji_LLM folder:   python tests/test_auth.py
Needs: fastapi, httpx, google-auth, cachecontrol, requests, cryptography. No internet: Google's keys are replaced by a test key."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from google.auth import crypt, jwt

import auth

KEY = "server-key"
CID = auth.GOOGLE_CLIENT_ID


def make_signer():
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    pub = priv.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    return crypt.RSASigner.from_string(pem, "k1"), pub


GOOD_SIGNER, GOOD_PUB = make_signer()
OTHER_SIGNER, _ = make_signer()
FETCHES = []
FAIL_FETCH = [False]


def fake_fetch_certs(request, url):          # stands in for Google's public keys
    FETCHES.append(url)
    if FAIL_FETCH[0]:
        raise OSError("no route to Google")
    return {"k1": GOOD_PUB}


auth._g_id_token._fetch_certs = fake_fetch_certs


def token(email="Officer@Gmail.com", aud=CID, iss="https://accounts.google.com", exp_in=3600, verified=True, signer=GOOD_SIGNER):
    now = int(time.time())
    return jwt.encode(signer, {"iss": iss, "aud": aud, "sub": "123", "email": email, "email_verified": verified,
                               "iat": now, "exp": now + exp_in}).decode()


def reset():
    auth._verified.clear(); FETCHES.clear(); FAIL_FETCH[0] = False; auth.ALLOW_API_KEY = True


def status_of(authorization=None, api_key=None):
    try:
        return auth.authenticate(authorization, api_key, KEY)
    except auth.AuthError as e:
        return e.status


RESULTS = []


def check(name, ok):
    RESULTS.append(ok); print(("PASS " if ok else "FAIL ") + name)


reset()
check("good token -> the (lower-cased) Gmail address", status_of("Bearer " + token()) == "officer@gmail.com")
reset(); t = token(); status_of("Bearer " + t); n = len(FETCHES); status_of("Bearer " + t)
check("same token again: remembered, no new key fetch", len(FETCHES) == n)
reset()
check("token for another app (wrong audience) -> 401", status_of("Bearer " + token(aud="someone-else.apps.googleusercontent.com")) == 401)
check("expired token -> 401", status_of("Bearer " + token(exp_in=-3600)) == 401)
check("not signed by Google's key -> 401", status_of("Bearer " + token(signer=OTHER_SIGNER)) == 401)
check("tampered token -> 401", status_of("Bearer " + token()[:-6] + "AAAAAA") == 401)
check("wrong issuer -> 401", status_of("Bearer " + token(iss="https://evil.example")) == 401)
check("email not verified -> 401", status_of("Bearer " + token(verified=False)) == 401)
check("garbage after Bearer -> 401", status_of("Bearer not.a.jwt") == 401)
check("Authorization without Bearer -> 401", status_of("Basic abc") == 401)
reset(); FAIL_FETCH[0] = True
check("Google's keys unreachable -> 503, not a wrong 'invalid sign-in'", status_of("Bearer " + token()) == 503)
reset()
check("old API key accepted during the switch-over (shows as api-key)", status_of(api_key=KEY) == "api-key")
check("wrong API key -> 401", status_of(api_key="nope") == 401)
check("no credentials -> 401", status_of() == 401)
auth.ALLOW_API_KEY = False
check("API key switched off -> 401", status_of(api_key=KEY) == 401)
check("API key off: Google sign-in still works", status_of("Bearer " + token()) == "officer@gmail.com")
reset()

# ---- the middleware, wired as in chatbot_server_v3.py (auth first, CORS around it)
app = FastAPI()
app.add_middleware(auth.AuthMiddleware, api_key=KEY)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health")
def health(): return {"status": "ok"}


@app.post("/who")
def who(): return {"user": auth.require_user()}


@app.post("/who_async")
async def who_async(): return {"user": auth.require_user()}


@app.post("/stream")
def stream():
    def gen():
        yield auth.require_user() + "\n"
        yield "done\n"
    return StreamingResponse(gen(), media_type="text/plain")


c = TestClient(app)
H = {"Origin": "https://compeconcode.github.io"}
r = c.post("/who", headers={**H, "Authorization": "Bearer " + token()})
check("middleware: good token reaches a sync endpoint, which sees the user", r.status_code == 200 and r.json() == {"user": "officer@gmail.com"})
r = c.post("/who_async", headers={"Authorization": "Bearer " + token("b@x.org")})
check("middleware: async endpoint sees the user too", r.json() == {"user": "b@x.org"})
r = c.post("/stream", headers={"Authorization": "Bearer " + token()})
check("middleware: a streamed answer sees the user", r.text.startswith("officer@gmail.com"))
r = c.post("/who", headers={**H, "x-api-key": KEY})
check("middleware: old key works and shows as api-key", r.json() == {"user": "api-key"})
r = c.post("/who", headers=H)
check("middleware: no credentials -> 401 with the CORS header (so the browser can read it)", r.status_code == 401 and r.headers.get("access-control-allow-origin") == "*")
r = c.post("/who", headers={**H, "Authorization": "Bearer " + token(exp_in=-3600)})
check("middleware: expired token -> 401 with a readable message", r.status_code == 401 and "sign in" in r.json()["detail"].lower())
check("middleware: /health needs no sign-in", c.get("/health").status_code == 200)
r = c.options("/who", headers={**H, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type"})
check("browser permission check (OPTIONS) passes, and allows the Authorization header",
      r.status_code == 200 and "authorization" in r.headers.get("access-control-allow-headers", "").lower())
raised = False
try:
    auth.require_user()
except Exception as e:
    raised = getattr(e, "status_code", None) == 401
check("require_user() outside a signed-in request -> 401", raised)
check("the user does not leak into the next request", c.post("/who", headers=H).status_code == 401)
check("the token text appears in no response", "eyJ" not in c.post("/who", headers={**H, "Authorization": "Bearer " + token()}).text)

print("\nAll checks passed" if all(RESULTS) else "\n%d check(s) FAILED" % RESULTS.count(False))
sys.exit(0 if all(RESULTS) else 1)
