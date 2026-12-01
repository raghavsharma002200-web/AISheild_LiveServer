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
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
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


def authenticate_user(username: str, password: str, ip_address: str):
    """
    Validates credentials with rate limiting.
    Returns: (user_dict, error_message)
    Always returns generic error message to prevent username enumeration.
    """
    username = (username or "").strip()
    password = password or ""

    # Check rate limit first
    if is_rate_limited(ip_address):
        # Still record the blocked attempt
        record_login_attempt(ip_address, username, success=False)
        return None, GENERIC_AUTH_ERROR

    if not username or not password:
        record_login_attempt(ip_address, username, success=False)
        return None, GENERIC_AUTH_ERROR

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, password_hash, role FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    conn.close()

    if not user:
        record_login_attempt(ip_address, username, success=False)
        return None, GENERIC_AUTH_ERROR

    if not check_password_hash(user["password_hash"], password):
        record_login_attempt(ip_address, username, success=False)
        return None, GENERIC_AUTH_ERROR

    # Successful login
    record_login_attempt(ip_address, username, success=True)
    return {
        "id": user["id"],
        "username": user["username"],
        "role": user["role"],
    }, None


def register_user(username: str, password: str, confirm_password: str = None, role: str = "user"):
    """
    Registers a new user in the SQLite database with a hashed password.
    Returns: (user_dict, error_message)
    """
    username = (username or "").strip()
    password = password or ""

    if not username:
        return None, "Please provide a username."
    if len(username) < 3:
        return None, "Username must be at least 3 characters long."
    if len(username) > 30:
        return None, "Username must be under 30 characters."
    if not username.replace("_", "").replace("-", "").isalnum():
        return None, "Username may only contain letters, numbers, underscores, and hyphens."

    if not password:
        return None, "Please provide a password."
    if len(password) < 6:
        return None, "Password must be at least 6 characters long."

    if confirm_password is not None and password != confirm_password:
        return None, "Passwords do not match."

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
    existing = cursor.fetchone()

    if existing:
        conn.close()
        return None, f"Username '{username}' is already taken. Please choose another."

    hashed = generate_password_hash(password)
    try:
        with conn:
            cursor.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                (username, hashed, role),
            )
            user_id = cursor.lastrowid
        conn.close()
        return {
            "id": user_id,
            "username": username,
            "role": role,
        }, None
    except sqlite3.IntegrityError:
        conn.close()
        return None, f"Username '{username}' is already taken."
    except Exception as exc:
        conn.close()
        return None, f"Registration failed: {exc}"



def get_user_by_id(user_id: int):
    """Fetches user record by ID."""
    if not user_id:
        return None
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, role FROM users WHERE id = ?", (user_id,))
    user = cursor.fetchone()
    conn.close()
    if user:
        return {"id": user["id"], "username": user["username"], "role": user["role"]}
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

