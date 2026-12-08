"""Password hashing (scrypt) and cookie sessions."""
import hashlib
import hmac
import secrets
import time

from .db import Database

SESSION_SECONDS = 12 * 3600
MIN_PASSWORD = 8


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def set_password(db: Database, username: str, password: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"Password must be at least {MIN_PASSWORD} characters")
    salt = secrets.token_bytes(16)
    db.execute("INSERT OR REPLACE INTO users (username, salt, hash) VALUES (?,?,?)",
               (username, salt, _hash(password, salt)))
    db.execute("DELETE FROM sessions WHERE username=?", (username,))


def login(db: Database, username: str, password: str) -> str | None:
    rows = db.query("SELECT * FROM users WHERE username=?", (username,))
    salt = rows[0]["salt"] if rows else b"\0" * 16
    digest = _hash(password, salt)  # same work whether or not the user exists
    if not rows or not hmac.compare_digest(digest, rows[0]["hash"]):
        return None
    token = secrets.token_urlsafe(32)
    db.execute("DELETE FROM sessions WHERE expires<?", (time.time(),))
    db.execute("INSERT INTO sessions VALUES (?,?,?)",
               (_token_hash(token), username, time.time() + SESSION_SECONDS))
    return token


def user_for(db: Database, token: str | None) -> str | None:
    if not token:
        return None
    rows = db.query("SELECT username FROM sessions WHERE token_hash=? AND expires>?",
                    (_token_hash(token), time.time()))
    return rows[0]["username"] if rows else None


def logout(db: Database, token: str) -> None:
    db.execute("DELETE FROM sessions WHERE token_hash=?", (_token_hash(token),))
