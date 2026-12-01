"""fauji.ai sign-in check (step 3 of the feedback / login plan).

Question answered for every request: who is calling? A request must carry either
  Authorization: Bearer <Google ID token>    the redesigned page, after "Sign in with Google"
or, during the switch-over only,
  x-api-key: <the old shared key>            old pages, and calls between our own servers
AuthMiddleware checks this once, for every request, before any endpoint runs. For a good request it stores the
caller's Gmail address in `current_user` (the old-key callers show up as "api-key"); otherwise it answers 401 itself.
The token is read from the header, checked, and forgotten: it is never stored and never printed.

How a Google token is checked (google-auth does the work): the signature against Google's public keys (downloaded
once and cached), that it was issued for OUR client ID, that it has not expired, and that Google has verified the
email address. The email is taken from the token, never from anything the page sends in a request body.

Environment (both optional):
  FAUJI_GOOGLE_CLIENT_ID   the OAuth client ID (default: the fauji.ai one below)
  FAUJI_ALLOW_API_KEY      "1" (default) the old key is still accepted; "0" only Google sign-in is accepted

Server needs:  pip install google-auth requests cachecontrol
"""
import hashlib
import hmac
import json
import os
import threading
import time
from contextvars import ContextVar

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

GOOGLE_CLIENT_ID = os.environ.get(
    "FAUJI_GOOGLE_CLIENT_ID", "YOUR_CLIENT_ID.apps.googleusercontent.com")
ALLOW_API_KEY = os.environ.get("FAUJI_ALLOW_API_KEY", "1") != "0"

# The signed-in user of the request being handled (None outside a request). Set by AuthMiddleware.
current_user: ContextVar = ContextVar("current_user", default=None)


class AuthError(Exception):
    def __init__(self, message, status=401):
        super().__init__(message)
        self.status = status


try:
    import cachecontrol
    import requests
    from google.auth.transport import requests as _g_requests
    from google.oauth2 import id_token as _g_id_token
    from google.auth import exceptions as _g_exceptions
    _g_request = _g_requests.Request(session=cachecontrol.CacheControl(requests.session()))   # caches Google's keys
    GOOGLE_AVAILABLE = True
except ImportError:
    GOOGLE_AVAILABLE = False

_verified = {}                 # sha256(token) -> (email, expiry time): a token is fully checked once, then remembered until it expires
_lock = threading.Lock()


def _verify_google(token: str) -> str:
    key = hashlib.sha256(token.encode()).hexdigest()
    now = time.time()
    with _lock:
        hit = _verified.get(key)
        if hit and hit[1] > now:
            return hit[0]
    try:
        info = _g_id_token.verify_oauth2_token(token, _g_request, GOOGLE_CLIENT_ID, clock_skew_in_seconds=10)
    except _g_exceptions.TransportError:     # Google's keys could not be fetched (a network problem, not the user's fault)
        raise AuthError("The server could not check your sign-in with Google. Try again in a moment.", 503)
    except (ValueError, _g_exceptions.GoogleAuthError):   # bad signature, wrong audience or issuer, expired, malformed
        raise AuthError("Your sign-in is not valid or has expired. Please sign in again.")
    except Exception:                        # anything else while fetching the keys
        raise AuthError("The server could not check your sign-in with Google. Try again in a moment.", 503)
    email = info.get("email")
    if info.get("email_verified") is not True or not isinstance(email, str) or not email:
        raise AuthError("Your Google account has no verified email address.")
    email = email.lower()
    with _lock:
        if len(_verified) > 2000:            # keep the table small: drop what has expired
            for k in [k for k, v in _verified.items() if v[1] <= now]:
                del _verified[k]
        _verified[key] = (email, float(info["exp"]))
    return email


def authenticate(authorization, api_key, server_key) -> str:
    """The caller's identity (a Gmail address, or "api-key"), or AuthError."""
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise AuthError("Sign in required.")
        if not GOOGLE_AVAILABLE:
            raise AuthError("Google sign-in is not installed on the server (pip install google-auth requests cachecontrol).", 503)
        return _verify_google(token.strip())
    if api_key and ALLOW_API_KEY and server_key and hmac.compare_digest(api_key.encode(), server_key.encode()):
        return "api-key"
    raise AuthError("Sign in required.")


class AuthMiddleware:
    """Plain ASGI middleware (not BaseHTTPMiddleware, so streamed answers and client disconnects behave as before).
    Add it BEFORE CORSMiddleware so that its 401 answers also get the CORS headers and the browser can read them."""
    PUBLIC_PATHS = ("/health",)

    def __init__(self, app, api_key):
        self.app = app
        self.api_key = api_key

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] == "OPTIONS" or scope["path"] in self.PUBLIC_PATHS:
            return await self.app(scope, receive, send)      # (OPTIONS = the browser's permission check, it carries no credentials)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        try:
            user = await run_in_threadpool(authenticate, headers.get("authorization"), headers.get("x-api-key"), self.api_key)
        except AuthError as e:
            body = json.dumps({"detail": str(e)}).encode()
            await send({"type": "http.response.start", "status": e.status,
                        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})
            return
        token = current_user.set(user)
        try:
            await self.app(scope, receive, send)
        finally:
            current_user.reset(token)


def require_user():
    """For endpoints: the signed-in user, or 401. (doc_upload.py and skills_api.py call check_key(...) in every
    endpoint; the server's check_key now calls this, so they needed no change.)"""
    user = current_user.get()
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in required.")
    return user
