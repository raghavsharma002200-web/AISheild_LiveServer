"""
auth.py
=======
Authentication, user management, and security utilities for AIShield.

- SQLite user storage with Werkzeug password hashing.
- Admin user creation on first run from ADMIN_USERNAME / ADMIN_PASSWORD.
- Login rate limiting (locks after 5 failed attempts within 5 minutes).
- Safe local redirect URL validation.
"""

import os
import re
import secrets
import sqlite3
import time
from urllib.parse import urlparse, urljoin
from flask import request, session
from werkzeug.security import generate_password_hash, check_password_hash

def load_dotenv_if_present():
    """Loads local .env file into os.environ if present and not already defined."""
    env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_file):
        try:
            with open(env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k, v = k.strip(), v.strip().strip('"').strip("'")
                        if k and k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass

load_dotenv_if_present()

DB_PATH = os.environ.get(
    "AISHIELD_DB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "aishield.db")
)

RATE_LIMIT_MAX_ATTEMPTS = 5
RATE_LIMIT_WINDOW_SECONDS = 300  # 5 minutes
LOCKOUT_DURATION_SECONDS = 300  # 5 minutes lockout

GENERIC_AUTH_ERROR = "Invalid username or password"


def get_db():
    """Returns a SQLite connection with row_factory set to sqlite3.Row."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes the SQLite tables for users and rate limiting."""
    conn = get_db()
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                email TEXT COLLATE NOCASE,
                first_name TEXT,
                last_name TEXT,
                organization TEXT,
                google_sub TEXT,
                auth_provider TEXT NOT NULL DEFAULT 'local',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Safely migrate existing SQLite databases created before Google OAuth / profile fields
        cursor = conn.execute("PRAGMA table_info(users)")
        existing_cols = {row[1] for row in cursor.fetchall()}
        if "email" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN email TEXT")
        if "first_name" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN first_name TEXT")
        if "last_name" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN last_name TEXT")
        if "organization" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN organization TEXT")
        if "google_sub" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN google_sub TEXT")
        if "auth_provider" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN auth_provider TEXT NOT NULL DEFAULT 'local'")

        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_sub
            ON users (google_sub)
            WHERE google_sub IS NOT NULL
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS login_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ip_address TEXT NOT NULL,
                username TEXT NOT NULL,
                attempted_at REAL NOT NULL,
                success INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_attempts_ip_time 
            ON login_attempts (ip_address, attempted_at)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                source TEXT NOT NULL,
                client_ip TEXT,
                attack_category TEXT NOT NULL,
                severity TEXT NOT NULL,
                score REAL NOT NULL,
                details TEXT
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_alerts_time 
            ON alerts (timestamp DESC)
        """)
    conn.close()


def ensure_admin_account():
    """
    On startup or first run, creates the admin account if no admin exists.
    Reads credentials from ADMIN_USERNAME and ADMIN_PASSWORD.
    Prints clear instructions if either variable is missing.
    """
    init_db()
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username FROM users WHERE role = 'admin' LIMIT 1")
    admin = cursor.fetchone()

    if not admin:
        admin_user = (os.environ.get("ADMIN_USERNAME") or "").strip()
        admin_pass = (os.environ.get("ADMIN_PASSWORD") or "").strip()

        if not admin_user or not admin_pass:
            print("\n" + "=" * 76)
            print(" [AIShield Security Notice] No administrator account found in database!")
            print(" To initialize the admin account, set the following environment variables:")
            print("   ADMIN_USERNAME=<your_admin_username>")
            print("   ADMIN_PASSWORD=<your_strong_password>")
            print(" Example (PowerShell):")
            print('   $env:ADMIN_USERNAME="admin"')
            print('   $env:ADMIN_PASSWORD="SecureAdminPassword123!"')
            print('   python app.py')
            print(" Example (Linux/macOS):")
            print('   export ADMIN_USERNAME="admin"')
            print('   export ADMIN_PASSWORD="SecureAdminPassword123!"')
            print('   python app.py')
            print("=" * 76 + "\n")
        else:
            hashed = generate_password_hash(admin_pass)
            try:
                with conn:
                    conn.execute(
                        "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'admin')",
                        (admin_user, hashed),
                    )
                print(f"[AIShield] Initialized admin user '{admin_user}' from environment variables.")
            except sqlite3.IntegrityError:
                # User already exists with a different role, promote to admin
                with conn:
                    conn.execute(
                        "UPDATE users SET role = 'admin', password_hash = ? WHERE username = ?",
                        (hashed, admin_user),
                    )
                print(f"[AIShield] Updated existing user '{admin_user}' to admin.")
    conn.close()


def is_rate_limited(ip_address: str) -> bool:
    """
    Returns True if the client IP has exceeded the max failed attempts
    within the lockout window.
    """
    conn = get_db()
    cursor = conn.cursor()
    cutoff = time.time() - RATE_LIMIT_WINDOW_SECONDS

    # Count failed attempts from this IP within the window
    cursor.execute(
        "SELECT COUNT(*) as failed_count FROM login_attempts WHERE ip_address = ? AND success = 0 AND attempted_at >= ?",
        (ip_address, cutoff),
    )
    row = cursor.fetchone()
    conn.close()

    if row and row["failed_count"] >= RATE_LIMIT_MAX_ATTEMPTS:
        return True
    return False


def record_login_attempt(ip_address: str, username: str, success: bool):
    """Records a login attempt and purges stale records older than 1 day."""
    conn = get_db()
    now = time.time()
    with conn:
        conn.execute(
            "INSERT INTO login_attempts (ip_address, username, attempted_at, success) VALUES (?, ?, ?, ?)",
            (ip_address, username, now, 1 if success else 0),
        )
        # Periodic cleanup of old attempt logs
        conn.execute("DELETE FROM login_attempts WHERE attempted_at < ?", (now - 86400,))
    conn.close()


_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _user_dict(row) -> dict:
    """Formats a SQLite users row into a safe session user dictionary."""
    first = (row["first_name"] if "first_name" in row.keys() else "") or ""
    last = (row["last_name"] if "last_name" in row.keys() else "") or ""
    full_name = f"{first} {last}".strip()
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "email": (row["email"] if "email" in row.keys() else None) or "",
        "first_name": first,
        "last_name": last,
        "display_name": full_name or row["username"],
    }


def authenticate_user(identifier: str, password: str, ip_address: str):
    """
    Validates username OR email + password credentials with rate limiting.
    Returns: (user_dict, error_message)
    Always returns generic error message to prevent account enumeration.
    """
    identifier = (identifier or "").strip()
    password = password or ""

    # Check rate limit first
    if is_rate_limited(ip_address):
        record_login_attempt(ip_address, identifier, success=False)
        return None, GENERIC_AUTH_ERROR

    if not identifier or not password:
        record_login_attempt(ip_address, identifier, success=False)
        return None, GENERIC_AUTH_ERROR

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, username, password_hash, role, email, first_name, last_name
        FROM users
        WHERE username = ?
           OR (email IS NOT NULL AND email != '' AND LOWER(email) = LOWER(?))
        LIMIT 1
        """,
        (identifier, identifier),
    )
    user = cursor.fetchone()
    conn.close()

    if not user or not check_password_hash(user["password_hash"], password):
        record_login_attempt(ip_address, identifier, success=False)
        return None, GENERIC_AUTH_ERROR

    record_login_attempt(ip_address, identifier, success=True)
    return _user_dict(user), None


def register_user(
    username: str = "",
    password: str = "",
    confirm_password: str = None,
    role: str = "user",
    first_name: str = "",
    last_name: str = "",
    email: str = "",
    organization: str = "",
):
    """
    Registers a new user in SQLite with a salted hashed password.
    Supports full profile registration (First Name, Last Name, Email, Organization)
    and auto-derives a unique username when omitted.
    """
    first_name = (first_name or "").strip()
    last_name = (last_name or "").strip()
    email = (email or "").strip().lower()
    organization = (organization or "").strip()[:80]
    username = (username or "").strip()
    password = password or ""

    if not first_name and not username:
        return None, "Please enter your first name."
    if first_name and len(first_name) > 50:
        return None, "First name must be under 50 characters."
    if last_name and len(last_name) > 50:
        return None, "Last name must be under 50 characters."

    if email:
        if not _EMAIL_RE.match(email) or len(email) > 120:
            return None, "Please enter a valid email address."
    elif not username:
        return None, "Please enter your email address."

    if not password:
        return None, "Please provide a password."
    if len(password) < 6:
        return None, "Password must be at least 6 characters long."

    if confirm_password is not None and password != confirm_password:
        return None, "Passwords do not match."

    conn = get_db()
    cursor = conn.cursor()

    if email:
        cursor.execute("SELECT id FROM users WHERE LOWER(email) = ?", (email,))
        if cursor.fetchone():
            conn.close()
            return None, "An account with this email already exists. Please sign in instead."

    if username:
        if len(username) < 3 or len(username) > 30:
            conn.close()
            return None, "Username must be between 3 and 30 characters."
        if not username.replace("_", "").replace("-", "").isalnum():
            conn.close()
            return None, "Username may only contain letters, numbers, underscores, and hyphens."
        cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
        if cursor.fetchone():
            conn.close()
            return None, f"Username '{username}' is already taken. Please choose another."
    else:
        username = _derive_unique_username(cursor, email, f"{first_name} {last_name}".strip())

    hashed = generate_password_hash(password)
    try:
        with conn:
            cursor.execute(
                """
                INSERT INTO users (username, password_hash, role, email, first_name, last_name, organization, auth_provider)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'local')
                """,
                (username, hashed, role, email or None, first_name, last_name, organization),
            )
            user_id = cursor.lastrowid
        conn.close()
        display_name = f"{first_name} {last_name}".strip() or username
        return {
            "id": user_id,
            "username": username,
            "role": role,
            "email": email,
            "first_name": first_name,
            "last_name": last_name,
            "display_name": display_name,
        }, None
    except sqlite3.IntegrityError:
        conn.close()
        return None, "An account with those details already exists."
    except Exception as exc:
        conn.close()
        return None, f"Registration failed: {exc}"


def is_google_oauth_configured() -> bool:
    """Returns True when GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET are both set."""
    client_id = (os.environ.get("GOOGLE_CLIENT_ID") or "").strip()
    client_secret = (os.environ.get("GOOGLE_CLIENT_SECRET") or "").strip()
    return bool(client_id and client_secret)


def _derive_unique_username(cursor, email: str, full_name: str = "") -> str:
    """Generates a valid, collision-free username from a Google email or display name."""
    raw = (email.split("@", 1)[0] if email and "@" in email else full_name) or "google_user"
    base = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_-")
    if len(base) < 3:
        base = f"user_{base}" if base else "google_user"
    base = base[:24]

    candidate = base
    suffix = 1
    while True:
        cursor.execute("SELECT id FROM users WHERE username = ?", (candidate,))
        if not cursor.fetchone():
            return candidate
        candidate = f"{base[:20]}_{suffix}"
        suffix += 1


def get_or_create_google_user(
    google_sub: str,
    email: str,
    full_name: str = "",
    first_name: str = "",
    last_name: str = "",
):
    """
    Finds or provisions a SQLite user account authenticated via Google OAuth 2.0.
    Returns: (user_dict, error_message)
    """
    google_sub = (google_sub or "").strip()
    email = (email or "").strip().lower()
    if not google_sub or not email:
        return None, "Google account did not return a valid verified email address."

    if not first_name and full_name:
        parts = full_name.strip().split(None, 1)
        first_name = parts[0]
        last_name = last_name or (parts[1] if len(parts) > 1 else "")

    admin_email = (os.environ.get("ADMIN_EMAIL") or "").strip().lower()
    assigned_role = "admin" if (admin_email and email == admin_email) else "user"

    conn = get_db()
    cursor = conn.cursor()

    # 1. Existing Google-linked user
    cursor.execute(
        "SELECT id, username, role, email, first_name, last_name FROM users WHERE google_sub = ?",
        (google_sub,),
    )
    existing = cursor.fetchone()
    if existing:
        if existing["email"] != email:
            with conn:
                conn.execute("UPDATE users SET email = ? WHERE id = ?", (email, existing["id"]))
        res = _user_dict(existing)
        res["email"] = email
        conn.close()
        return res, None

    # 2. Existing user matching verified email -> link google_sub
    cursor.execute(
        "SELECT id, username, role, email, first_name, last_name FROM users WHERE LOWER(email) = ?",
        (email,),
    )
    by_email = cursor.fetchone()
    if by_email:
        with conn:
            conn.execute(
                "UPDATE users SET google_sub = ?, auth_provider = 'google' WHERE id = ?",
                (google_sub, by_email["id"]),
            )
        res = _user_dict(by_email)
        res["email"] = email
        conn.close()
        return res, None

    # 3. Provision a brand-new user record
    username = _derive_unique_username(cursor, email, full_name)
    unusable_hash = generate_password_hash(secrets.token_hex(32))
    try:
        with conn:
            cursor.execute(
                """
                INSERT INTO users (username, password_hash, role, email, first_name, last_name, google_sub, auth_provider)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'google')
                """,
                (username, unusable_hash, assigned_role, email, first_name, last_name, google_sub),
            )
            user_id = cursor.lastrowid
        conn.close()
        display_name = f"{first_name} {last_name}".strip() or username
        return {
            "id": user_id,
            "username": username,
            "role": assigned_role,
            "email": email,
            "first_name": first_name,
            "last_name": last_name,
            "display_name": display_name,
        }, None
    except Exception as exc:
        conn.close()
        return None, f"Unable to provision Google user: {exc}"


def get_user_by_id(user_id: int):
    """Fetches user record by ID."""
    if not user_id:
        return None
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, username, role, email, first_name, last_name FROM users WHERE id = ?",
        (user_id,),
    )
    user = cursor.fetchone()
    conn.close()
    if user:
        return _user_dict(user)
    return None


def get_client_ip() -> str:
    """Extracts client IP, honoring X-Forwarded-For if behind a reverse proxy."""
    if request.headers.get("X-Forwarded-For"):
        return request.headers.get("X-Forwarded-For").split(",")[0].strip()
    return request.remote_addr or "127.0.0.1"


def get_current_user():
    """Returns currently logged-in user dict or None."""
    user_id = session.get("user_id")
    if not user_id:
        return None
    return get_user_by_id(user_id)


def is_safe_redirect_url(target: str) -> bool:
    """
    Validates that target URL is a safe local redirect URL to avoid open-redirect vulnerabilities.
    Must start with a single '/', not contain backslashes, and resolve to same host.
    """
    if not target:
        return False
    target = target.strip()
    # Reject protocol-relative URLs (//attacker.com) and backslashes (\attacker.com)
    if not target.startswith("/") or target.startswith("//") or "\\" in target:
        return False

    ref_url = urlparse(request.host_url)
    test_url = urlparse(urljoin(request.host_url, target))
    return test_url.scheme in ("http", "https") and ref_url.netloc == test_url.netloc


# =========================================================================
# Persistent Alert History & Incident Feed
# =========================================================================
def record_alert(source: str, client_ip: str, attack_category: str, severity: str, score: float, details: str = ""):
    """Inserts a detected intrusion alert into the SQLite alerts table."""
    conn = get_db()
    with conn:
        conn.execute(
            """
            INSERT INTO alerts (source, client_ip, attack_category, severity, score, details)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                source or "unknown",
                client_ip or "N/A",
                (attack_category or "unknown").lower(),
                (severity or "MEDIUM").upper(),
                round(float(score), 4),
                details or ""
            )
        )
    conn.close()


def get_alerts(limit: int = 100, category: str = None, severity: str = None):
    """Retrieves recent alerts with optional category or severity filters."""
    conn = get_db()
    cursor = conn.cursor()
    query = "SELECT id, timestamp, source, client_ip, attack_category, severity, score, details FROM alerts"
    params = []
    conditions = []

    if category and category.lower() != "all":
        conditions.append("attack_category = ?")
        params.append(category.lower())
    if severity and severity.lower() != "all":
        conditions.append("severity = ?")
        params.append(severity.upper())

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY id DESC LIMIT ?"
    params.append(min(int(limit), 500))

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    return [
        {
            "id": r["id"],
            "timestamp": r["timestamp"],
            "source": r["source"],
            "client_ip": r["client_ip"],
            "attack_category": r["attack_category"],
            "severity": r["severity"],
            "score": r["score"],
            "details": r["details"],
        }
        for r in rows
    ]


def clear_alerts():
    """Purges all records from the alerts table."""
    conn = get_db()
    with conn:
        conn.execute("DELETE FROM alerts")
    conn.close()


def get_alert_stats():
    """Computes aggregate alert statistics across all recorded events."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) as total FROM alerts")
    total = cursor.fetchone()["total"]

    cursor.execute("SELECT severity, COUNT(*) as count FROM alerts GROUP BY severity")
    by_severity = {r["severity"]: r["count"] for r in cursor.fetchall()}

    cursor.execute("SELECT attack_category, COUNT(*) as count FROM alerts GROUP BY attack_category")
    by_category = {r["attack_category"]: r["count"] for r in cursor.fetchall()}

    conn.close()
    return {
        "total_alerts": total,
        "by_severity": by_severity,
        "by_category": by_category,
    }

