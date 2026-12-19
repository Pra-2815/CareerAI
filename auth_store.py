"""
auth_store.py - Lightweight local user authentication (Sign Up / Sign In) for CareerAI.

Stores salted PBKDF2-HMAC-SHA256 password hashes in `users.json` (never plaintext).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(ROOT_DIR, "users.json")


def _load_users(path: str = USERS_FILE) -> dict:
    if not os.path.exists(path):
        return {"users": {}}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) and isinstance(data.get("users"), dict) else {"users": {}}
    except Exception:
        return {"users": {}}


def _save_users(data: dict, path: str = USERS_FILE) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)


def _hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return dk.hex()


def register_user(username: str, password: str, full_name: str = "", path: str = USERS_FILE) -> tuple[bool, str]:
    u = re.sub(r"[^a-zA-Z0-9_.-]", "", (username or "").strip().lower())
    if len(u) < 3:
        return False, "Username must be at least 3 characters (letters, numbers, _ . -)."
    if len(password or "") < 4:
        return False, "Password must be at least 4 characters."

    data = _load_users(path=path)
    if u in data["users"]:
        return False, "That username is already taken. Please sign in or choose another."

    salt = secrets.token_hex(16)
    data["users"][u] = {
        "username": u,
        "full_name": (full_name or u).strip(),
        "salt": salt,
        "pw_hash": _hash_password(password, salt),
    }
    _save_users(data, path=path)
    return True, f"Account created for {u}!"


def authenticate_user(username: str, password: str, path: str = USERS_FILE) -> tuple[bool, dict | None, str]:
    u = re.sub(r"[^a-zA-Z0-9_.-]", "", (username or "").strip().lower())
    data = _load_users(path=path)
    rec = data["users"].get(u)
    if not rec:
        return False, None, "Account not found. Please check your username or sign up."
    expected = rec.get("pw_hash", "")
    actual = _hash_password(password or "", rec.get("salt", ""))
    if not hmac.compare_digest(expected, actual):
        return False, None, "Incorrect password. Please try again."
    return True, {"username": u, "full_name": rec.get("full_name", u)}, "Signed in successfully."
