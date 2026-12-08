"""SQLite accounts and per-user review history."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATA_DIR = Path(os.environ.get("FEEDBACKLENS_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "feedbacklens.sqlite3"
SESSION_DAYS = 30


def _connect():
    con = sqlite3.connect(DB_PATH, timeout=20)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    return con


def initialize_db():
    with _connect() as con:
        con.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                email TEXT UNIQUE,
                email_verified INTEGER NOT NULL DEFAULT 1,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS review_history (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                review TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                topic TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS history_user_date ON review_history(user_id, created_at DESC);
            CREATE TABLE IF NOT EXISTS pending_registrations (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                code_salt BLOB NOT NULL,
                code_hash BLOB NOT NULL,
                expires_at TEXT NOT NULL,
                resend_after TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
        """)
        user_columns = {row[1] for row in con.execute("PRAGMA table_info(users)")}
        if "email" not in user_columns:
            con.execute("ALTER TABLE users ADD COLUMN email TEXT")
            con.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_email_unique ON users(email)")
        if "email_verified" not in user_columns:
            con.execute("ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 1")


def _password_digest(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)


def create_user(username: str, password: str) -> int:
    username = username.strip().lower()
    if not 3 <= len(username) <= 32 or not all(ch.isalnum() or ch in "._-" for ch in username):
        raise ValueError("Username must be 3–32 characters using letters, numbers, dots, underscores or hyphens.")
    if len(password) < 12 or len(password) > 1024:
        raise ValueError("Use a password with 12–1024 characters.")
    salt = secrets.token_bytes(16)
    digest = _password_digest(password, salt)
    now = datetime.now(timezone.utc).isoformat()
    try:
        with _connect() as con:
            cur = con.execute("INSERT INTO users(username,salt,password_hash,created_at) VALUES(?,?,?,?)", (username, salt, digest, now))
            return int(cur.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise ValueError("That username is already in use.") from exc


def _verification_digest(code: str, salt: bytes) -> bytes:
    return hashlib.scrypt(code.encode("ascii"), salt=salt, n=2**14, r=8, p=1, dklen=32)


def _validate_registration(username: str, email: str, password: str):
    username = username.strip().lower()
    email = email.strip().lower()
    if not 3 <= len(username) <= 32 or not all(ch.isalnum() or ch in "._-" for ch in username):
        raise ValueError("Username must be 3–32 characters using letters, numbers, dots, underscores or hyphens.")
    if not 3 <= len(email) <= 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise ValueError("Enter a valid email address.")
    if not 12 <= len(password) <= 1024:
        raise ValueError("Use a password with 12–1024 characters.")
    return username, email


def create_pending_registration(username: str, email: str, password: str, code: str):
    username, email = _validate_registration(username, email, password)
    salt = secrets.token_bytes(16)
    digest = _password_digest(password, salt)
    code_salt = secrets.token_bytes(16)
    code_hash = _verification_digest(code, code_salt)
    now = datetime.now(timezone.utc)
    expires = (now + timedelta(minutes=10)).isoformat()
    resend_after = (now + timedelta(seconds=60)).isoformat()
    try:
        with _connect() as con:
            con.execute("DELETE FROM pending_registrations WHERE expires_at<=?", (now.isoformat(),))
            if con.execute("SELECT 1 FROM users WHERE username=? OR email=?", (username, email)).fetchone():
                raise ValueError("That username or email is already registered. Try signing in.")
            if con.execute("SELECT 1 FROM pending_registrations WHERE username=? OR email=?", (username, email)).fetchone():
                raise ValueError("A confirmation is already pending. Use Resend code or try another username/email.")
            con.execute(
                "INSERT INTO pending_registrations(username,email,salt,password_hash,code_salt,code_hash,expires_at,resend_after,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (username, email, salt, digest, code_salt, code_hash, expires, resend_after, now.isoformat()),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("A confirmation is already pending. Use Resend code or try another username/email.") from exc
    return username, email


def delete_pending_registration(email: str):
    with _connect() as con:
        con.execute("DELETE FROM pending_registrations WHERE email=?", (email.strip().lower(),))


def rotate_pending_code(email: str, code: str):
    email = email.strip().lower()
    now = datetime.now(timezone.utc)
    code_salt = secrets.token_bytes(16)
    code_hash = _verification_digest(code, code_salt)
    with _connect() as con:
        pending = con.execute("SELECT id,resend_after,expires_at FROM pending_registrations WHERE email=?", (email,)).fetchone()
        if pending is None:
            raise ValueError("No pending sign-up was found for that email. Start by creating an account.")
        if datetime.fromisoformat(pending["resend_after"]) > now:
            raise ValueError("Wait a minute before requesting another code.")
        expires = (now + timedelta(minutes=10)).isoformat()
        resend_after = (now + timedelta(seconds=60)).isoformat()
        con.execute(
            "UPDATE pending_registrations SET code_salt=?,code_hash=?,expires_at=?,resend_after=?,attempts=0 WHERE id=?",
            (code_salt, code_hash, expires, resend_after, pending["id"]),
        )
    return email


def verify_pending_registration(email: str, code: str):
    email = email.strip().lower()
    if not re.fullmatch(r"\d{6}", code):
        raise ValueError("Enter the six-digit confirmation code.")
    error = None
    result = None
    with _connect() as con:
        pending = con.execute("SELECT * FROM pending_registrations WHERE email=?", (email,)).fetchone()
        if pending is None:
            error = "No pending sign-up was found for that email. Start by creating an account again."
        elif datetime.fromisoformat(pending["expires_at"]) <= datetime.now(timezone.utc):
            con.execute("DELETE FROM pending_registrations WHERE id=?", (pending["id"],))
            error = "That code has expired. Start sign-up again to get a new code."
        elif pending["attempts"] >= 5:
            error = "Too many incorrect attempts. Request a new code."
        elif not hmac.compare_digest(_verification_digest(code, pending["code_salt"]), pending["code_hash"]):
            con.execute("UPDATE pending_registrations SET attempts=attempts+1 WHERE id=?", (pending["id"],))
            error = "That code is incorrect. Check the email and try again."
        else:
            try:
                cur = con.execute(
                    "INSERT INTO users(username,email,email_verified,salt,password_hash,created_at) VALUES(?,?,1,?,?,?)",
                    (pending["username"], pending["email"], pending["salt"], pending["password_hash"], datetime.now(timezone.utc).isoformat()),
                )
                result = (int(cur.lastrowid), pending["username"])
                con.execute("DELETE FROM pending_registrations WHERE id=?", (pending["id"],))
            except sqlite3.IntegrityError:
                con.execute("DELETE FROM pending_registrations WHERE id=?", (pending["id"],))
                error = "That username or email is already registered. Try signing in."
    if error:
        raise ValueError(error)
    return result


def verify_user(username: str, password: str):
    with _connect() as con:
        user = con.execute("SELECT id,username,salt,password_hash FROM users WHERE username=?", (username.strip().lower(),)).fetchone()
    if user is None or len(password) > 1024:
        return None
    if not hmac.compare_digest(_password_digest(password, user["salt"]), user["password_hash"]):
        return None
    return {"id": user["id"], "username": user["username"]}


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    expires = (datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)).isoformat()
    with _connect() as con:
        con.execute("DELETE FROM sessions WHERE expires_at < ?", (datetime.now(timezone.utc).isoformat(),))
        con.execute("INSERT INTO sessions(token_hash,user_id,expires_at) VALUES(?,?,?)", (token_hash, user_id, expires))
    return token


def get_session_user(token: str | None):
    if not token:
        return None
    digest = hashlib.sha256(token.encode()).hexdigest()
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as con:
        row = con.execute("SELECT u.id,u.username FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>?", (digest, now)).fetchone()
    return dict(row) if row else None


def delete_session(token: str | None):
    if token:
        digest = hashlib.sha256(token.encode()).hexdigest()
        with _connect() as con:
            con.execute("DELETE FROM sessions WHERE token_hash=?", (digest,))


def save_history(user_id: int, rows: list[dict]):
    if len(rows) > 500:
        raise ValueError("Save up to 500 reviews at a time.")
    if any(len(str(row["review"])) > 10000 for row in rows):
        raise ValueError("Each saved review must be 10,000 characters or fewer.")
    now = datetime.now(timezone.utc).isoformat()
    values = [(user_id, str(row["review"]), str(row["sentiment"]), str(row["topic"]), now) for row in rows]
    with _connect() as con:
        con.executemany("INSERT INTO review_history(user_id,review,sentiment,topic,created_at) VALUES(?,?,?,?,?)", values)


def read_history(user_id: int, limit: int = 100):
    with _connect() as con:
        rows = con.execute("SELECT id,review,sentiment,topic,created_at FROM review_history WHERE user_id=? ORDER BY created_at DESC,id DESC LIMIT ?", (user_id, limit)).fetchall()
    return [dict(row) for row in rows]


def delete_history_item(user_id: int, item_id: int):
    with _connect() as con:
        cur = con.execute("DELETE FROM review_history WHERE user_id=? AND id=?", (user_id, item_id))
    return cur.rowcount > 0


initialize_db()
