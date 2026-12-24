"""Shared web login, API keys, and the gate every request passes first.

Manage credentials inside the running API container:
  python access.py login USERNAME      set the shared web login (asks for a password)
  python access.py key add NAME        create an API key, shown once
  python access.py key list
  python access.py key revoke NAME
"""
import getpass
import hashlib
import hmac
import json
import secrets
import sys

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.requests import cookie_parser
from store import WEB, db

COOKIE = "asruf_session"
SESSION_HOURS = 24
KEY_PREFIX = "asruf_"
# Compared against when no login exists, so timing reveals nothing.
UNUSABLE = "00" * 16 + ":" + "00" * 32


def schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS web_login (
        single boolean PRIMARY KEY DEFAULT true CHECK (single),
        username text NOT NULL, password text NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sessions (
        token text PRIMARY KEY, expires timestamptz NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS api_keys (
        id uuid PRIMARY KEY DEFAULT gen_random_uuid(), name text NOT NULL UNIQUE,
        digest text NOT NULL UNIQUE, created timestamptz DEFAULT now(), revoked timestamptz)""")


def digest(token):
    # Enough for random 256-bit tokens. Passwords use scrypt.
    return hashlib.sha256(token.encode()).hexdigest()


def scrypt(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1,
                          maxmem=2**26, dklen=32)


def hash_password(password):
    salt = secrets.token_bytes(16)
    return salt.hex() + ":" + scrypt(password, salt).hex()


def verify(password, stored):
    salt, expected = map(bytes.fromhex, stored.split(":"))
    return hmac.compare_digest(scrypt(password, salt), expected)


def sign_in(username, password):
    """Return a new session token, or None."""
    with db() as conn:
        row = conn.execute("SELECT username,password FROM web_login").fetchone()
    valid = verify(password, row["password"] if row else UNUSABLE)
    known = hmac.compare_digest(username.encode(), (row["username"] if row else "").encode())
    if not (row and valid and known):
        return None
    token = secrets.token_urlsafe(32)
    with db() as conn:
        conn.execute("INSERT INTO sessions VALUES (%s, now() + make_interval(hours => %s))",
                     (digest(token), SESSION_HOURS))
    return token


def sign_out(token):
    with db() as conn:
        conn.execute("DELETE FROM sessions WHERE token=%s", (digest(token),))


def session_owner(token):
    if not token:
        return None
    with db() as conn:
        row = conn.execute("SELECT 1 FROM sessions WHERE token=%s AND expires > now()",
                           (digest(token),)).fetchone()
    return WEB if row else None


def key_owner(key):
    if not key or not key.startswith(KEY_PREFIX):
        return None
    with db() as conn:
        row = conn.execute("SELECT id FROM api_keys WHERE digest=%s AND revoked IS NULL",
                           (digest(key),)).fetchone()
    return str(row["id"]) if row else None


class Gate:
    """Refuse unauthenticated requests before their body is read.

    Every path is closed unless listed here. The web session opens /jobs only,
    and an API key opens /v1 only.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            if scope["type"] == "lifespan":
                await self.app(scope, receive, send)
            return
        path, headers = scope["path"], Headers(scope=scope)
        if path in ("/health", "/session"):
            return await self.app(scope, receive, send)
        if path == "/jobs" or path.startswith("/jobs/"):
            token = cookie_parser(headers.get("cookie", "")).get(COOKIE)
            owner, reason = await run_in_threadpool(session_owner, token), "Sign in to continue."
        elif path.startswith("/v1/"):
            owner = await run_in_threadpool(key_owner, headers.get("x-api-key"))
            reason = "Missing or invalid API key."
        else:
            return await refuse(send, 404, "Not found.")
        if not owner:
            return await refuse(send, 401, reason)
        scope.setdefault("state", {})["owner"] = owner
        await self.app(scope, receive, send)


async def refuse(send, status, detail):
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
        (b"connection", b"close")]})
    await send({"type": "http.response.body", "body": body})


def main(args):
    with db() as conn:
        schema(conn)
        if len(args) == 2 and args[0] == "login":
            password = getpass.getpass("New password (12 or more characters): ")
            if len(password) < 12 or password != getpass.getpass("Repeat password: "):
                sys.exit("Passwords must match and have 12 or more characters. Nothing changed.")
            conn.execute("DELETE FROM web_login")
            conn.execute("INSERT INTO web_login(username,password) VALUES (%s,%s)",
                         (args[1], hash_password(password)))
            conn.execute("DELETE FROM sessions")
            print("Web login saved. Everyone must sign in again.")
        elif len(args) == 3 and args[:2] == ["key", "add"]:
            key = KEY_PREFIX + secrets.token_urlsafe(32)
            conn.execute("INSERT INTO api_keys(name,digest) VALUES (%s,%s)", (args[2], digest(key)))
            print(f"API key for {args[2]}. Copy it now, it is not shown again:\n{key}")
        elif args == ["key", "list"]:
            for row in conn.execute("SELECT name,created,revoked FROM api_keys ORDER BY created"):
                print(row["name"], f"{row['created']:%Y-%m-%d}", "revoked" if row["revoked"] else "active")
        elif len(args) == 3 and args[:2] == ["key", "revoke"]:
            done = conn.execute("UPDATE api_keys SET revoked=now() WHERE name=%s AND revoked IS NULL",
                                (args[2],)).rowcount
            print("Revoked." if done else "No active key with that name.")
        else:
            sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
