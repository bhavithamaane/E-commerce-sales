"""Authentication and user account management for Admin and Customer roles."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

RoleType = Literal["admin", "customer"]


@dataclass(frozen=True)
class UserSession:
    """Authenticated user session details."""

    username: str
    role: RoleType
    display_name: str
    customer_id: str | None = None


def _hash_password(password: str, salt: str) -> str:
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000,
    )
    return digest.hex()


def _default_users() -> dict[str, dict]:
    admin_salt = "sic_admin_salt_v1"
    cust1_salt = "sic_cust1_salt_v1"
    cust2_salt = "sic_cust2_salt_v1"
    return {
        "admin": {
            "username": "admin",
            "role": "admin",
            "display_name": "Store Administrator",
            "customer_id": None,
            "salt": admin_salt,
            "password_hash": _hash_password("admin123", admin_salt),
        },
        "customer": {
            "username": "customer",
            "role": "customer",
            "display_name": "Alex Morgan",
            "customer_id": "C2001",
            "salt": cust1_salt,
            "password_hash": _hash_password("cust123", cust1_salt),
        },
        "maya": {
            "username": "maya",
            "role": "customer",
            "display_name": "Maya Patel",
            "customer_id": "C2002",
            "salt": cust2_salt,
            "password_hash": _hash_password("maya123", cust2_salt),
        },
    }


def load_users(users_path: Path) -> dict[str, dict]:
    """Load user store from JSON, initializing default Admin & Customer accounts if absent."""
    if not users_path.exists():
        users_path.parent.mkdir(parents=True, exist_ok=True)
        defaults = _default_users()
        users_path.write_text(json.dumps(defaults, indent=2), encoding="utf-8")
        return defaults

    return json.loads(users_path.read_text(encoding="utf-8"))


def save_users(users_path: Path, users: dict[str, dict]) -> None:
    """Persist user store to JSON."""
    users_path.parent.mkdir(parents=True, exist_ok=True)
    users_path.write_text(json.dumps(users, indent=2), encoding="utf-8")


def authenticate_user(
    users_path: Path,
    username: str,
    password: str,
    expected_role: RoleType,
) -> tuple[bool, UserSession | None, str]:
    """Authenticate a user against the requested role ('admin' or 'customer')."""
    clean_user = username.strip().lower()
    if not clean_user or not password:
        return False, None, "Please enter both username and password."

    users = load_users(users_path)
    record = users.get(clean_user)
    if record is None:
        return False, None, "Invalid username or password."

    if record.get("role") != expected_role:
        return (
            False,
            None,
            f"This account belongs to the '{record.get('role')}' portal, not '{expected_role}'.",
        )

    candidate_hash = _hash_password(password, record["salt"])
    if not secrets.compare_digest(candidate_hash, record["password_hash"]):
        return False, None, "Invalid username or password."

    session = UserSession(
        username=record["username"],
        role=record["role"],
        display_name=record["display_name"],
        customer_id=record.get("customer_id"),
    )
    return True, session, "Login successful."


def register_customer(
    users_path: Path,
    username: str,
    password: str,
    display_name: str,
) -> tuple[bool, UserSession | None, str]:
    """Register a new customer account with a unique generated Customer ID."""
    clean_user = username.strip().lower()
    clean_name = display_name.strip()

    if len(clean_user) < 3 or " " in clean_user:
        return False, None, "Username must be at least 3 characters with no spaces."
    if len(password) < 4:
        return False, None, "Password must be at least 4 characters long."
    if not clean_name:
        return False, None, "Please provide your full name."

    users = load_users(users_path)
    if clean_user in users:
        return False, None, f"Username '{clean_user}' is already taken."

    existing_nums = [
        int(str(u["customer_id"])[1:])
        for u in users.values()
        if u.get("customer_id") and str(u["customer_id"]).startswith("C")
        and str(u["customer_id"])[1:].isdigit()
    ]
    next_cust_num = max(existing_nums, default=2200) + 1
    if next_cust_num < 2201:
        next_cust_num = 2201
    customer_id = f"C{next_cust_num}"

    salt = secrets.token_hex(8)
    users[clean_user] = {
        "username": clean_user,
        "role": "customer",
        "display_name": clean_name,
        "customer_id": customer_id,
        "salt": salt,
        "password_hash": _hash_password(password, salt),
    }
    save_users(users_path, users)

    session = UserSession(
        username=clean_user,
        role="customer",
        display_name=clean_name,
        customer_id=customer_id,
    )
    return True, session, f"Account created! Your Customer ID is {customer_id}."
