"""
tests/test_auth.py
==================
Pytest test suite for AIShield authentication, authorization, and security defenses:
- Unauthenticated access is blocked across all endpoints (redirect for HTML, 401 JSON for APIs).
- Public /health endpoint stays accessible and leaks no secrets.
- Invalid credentials fail with generic error message.
- Correct credentials authenticate successfully and set secure session cookies.
- Open redirect validation on ?next parameter.
- Logout terminates the active session.
- Rate limiting locks out client after 5 failed attempts.
- Role-based authorization: /api/train is restricted to admin only.
- Inactivity timeout expires sessions after 30 minutes.
- CSRF validation protects mutating endpoints.
"""

import os
import time
import pytest
from werkzeug.security import generate_password_hash

# Set test environment variables before importing app
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["SECRET_KEY"] = "test-secret-key-for-pytest-execution"
os.environ["ADMIN_USERNAME"] = "admin"
os.environ["ADMIN_PASSWORD"] = "AdminSecurePass123!"

import auth
from app import app as flask_app


@pytest.fixture
def client(tmp_path):
    """Provides a fresh Flask test client with an isolated SQLite database."""
    test_db = str(tmp_path / "test_aishield.db")
    auth.DB_PATH = test_db

    # Re-initialize DB and create test users
    auth.init_db()

    conn = auth.get_db()
    with conn:
        # Create admin user
        conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'admin')",
            ("admin", generate_password_hash("AdminSecurePass123!")),
        )
        # Create standard user
        conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'user')",
            ("standard_user", generate_password_hash("UserPass456!")),
        )
    conn.close()

    flask_app.config["TESTING"] = True
    flask_app.config["WTF_CSRF_ENABLED"] = True

    with flask_app.test_client() as client:
        yield client


def get_session_csrf_token(client):
    """Helper to retrieve CSRF token established on visiting a page."""
    with client.session_transaction() as sess:
        if "_csrf_token" not in sess:
            sess["_csrf_token"] = "valid-test-csrf-token"
        return sess["_csrf_token"]


# =========================================================================
# 1. Unauthenticated Access is Blocked
# =========================================================================
def test_unauthenticated_dashboard_redirects_to_login(client):
    res = client.get("/")
    assert res.status_code == 302
    assert "/login" in res.headers["Location"]


def test_unauthenticated_api_endpoints_return_401(client):
    endpoints = [
        ("POST", "/predict", {}),
        ("POST", "/predict_csv", {}),
        ("GET", "/sample/normal", None),
        ("POST", "/api/train", {}),
        ("POST", "/api/website-analyze", {"url": "https://example.com"}),
    ]

    for method, path, json_data in endpoints:
        # Visit first to set session and obtain csrf token
        csrf = get_session_csrf_token(client)
        headers = {"X-CSRFToken": csrf}

        if method == "POST":
            res = client.post(path, json=json_data, headers=headers)
        else:
            res = client.get(path, headers=headers)

        assert res.status_code == 401, f"{path} returned {res.status_code} instead of 401"
        data = res.get_json()
        assert data is not None
        assert "error" in data
        assert "Authentication required" in data["error"]


def test_health_endpoint_is_public_and_safe(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert "model_trained" in data
    # Ensure no credentials or debug information is leaked
    assert "user" not in data
    assert "password" not in data
    assert "secret" not in data


# =========================================================================
# 2. Login Credential Validation & Rate Limiting
# =========================================================================
def test_wrong_password_fails_with_generic_message(client):
    csrf = get_session_csrf_token(client)
    res = client.post(
        "/login",
        data={"username": "admin", "password": "WrongPassword!", "csrf_token": csrf},
    )
    assert res.status_code == 401
    assert b"Invalid username or password" in res.data


def test_nonexistent_user_fails_with_generic_message(client):
    csrf = get_session_csrf_token(client)
    res = client.post(
        "/login",
        data={"username": "does_not_exist", "password": "AnyPassword123!", "csrf_token": csrf},
    )
    assert res.status_code == 401
    assert b"Invalid username or password" in res.data


def test_rate_limiting_after_5_failed_attempts(client):
    for i in range(5):
        csrf = get_session_csrf_token(client)
        res = client.post(
            "/login",
            data={"username": "admin", "password": f"WrongAttempt{i}!", "csrf_token": csrf},
            environ_base={"REMOTE_ADDR": "198.51.100.42"},
        )
        assert res.status_code == 401

    # 6th attempt (even with CORRECT password) should be locked out
    csrf = get_session_csrf_token(client)
    res = client.post(
        "/login",
        data={"username": "admin", "password": "AdminSecurePass123!", "csrf_token": csrf},
        environ_base={"REMOTE_ADDR": "198.51.100.42"},
    )
    assert res.status_code == 401
    assert b"Invalid username or password" in res.data


# =========================================================================
# 3. Successful Login, Session Handling & Next URL Validation
# =========================================================================
def test_correct_login_and_logout_flow(client):
    csrf = get_session_csrf_token(client)

    # 1. Login with valid admin credentials
    res = client.post(
        "/login",
        data={"username": "admin", "password": "AdminSecurePass123!", "csrf_token": csrf},
    )
    assert res.status_code == 302
    assert res.headers["Location"] == "/"

    # 2. Access protected dashboard
    dash_res = client.get("/")
    assert dash_res.status_code == 200
    assert b"admin" in dash_res.data
    assert b"Log Out" in dash_res.data

    # 3. Logout
    with client.session_transaction() as sess:
        logged_in_csrf = sess["_csrf_token"]

    logout_res = client.post(
        "/logout",
        data={"csrf_token": logged_in_csrf},
    )
    assert logout_res.status_code == 302
    assert "/login" in logout_res.headers["Location"]

    # 4. Accessing dashboard again redirects back to login
    revisit = client.get("/")
    assert revisit.status_code == 302
    assert "/login" in revisit.headers["Location"]


def test_login_redirect_validates_safe_local_next_url(client):
    csrf = get_session_csrf_token(client)

    # Valid local next URL
    res_valid = client.post(
        "/login?next=/sample/normal",
        data={"username": "admin", "password": "AdminSecurePass123!", "csrf_token": csrf},
    )
    assert res_valid.status_code == 302
    assert res_valid.headers["Location"] == "/sample/normal"

    # Log out to reset session
    with client.session_transaction() as sess:
        curr_csrf = sess["_csrf_token"]
    client.post("/logout", data={"csrf_token": curr_csrf})

    # Malicious open redirect attempt should default to "/"
    new_csrf = get_session_csrf_token(client)
    res_invalid = client.post(
        "/login?next=https://attacker-phishing.com/steal",
        data={"username": "admin", "password": "AdminSecurePass123!", "csrf_token": new_csrf},
    )
    assert res_invalid.status_code == 302
    assert res_invalid.headers["Location"] == "/"


# =========================================================================
# 4. Role-based Authorization (/api/train admin only)
# =========================================================================
def test_admin_only_training_endpoint(client, monkeypatch):
    # Mock training execution so tests focus strictly on authorization logic
    monkeypatch.setattr(
        "app.run_training",
        lambda **kwargs: {"accuracy": 0.99, "f1": 0.98}
    )
    monkeypatch.setattr(
        "predict.reload_pipeline",
        lambda: None
    )

    csrf = get_session_csrf_token(client)

    # 1. Login as standard user
    client.post(
        "/login",
        data={"username": "standard_user", "password": "UserPass456!", "csrf_token": csrf},
    )

    with client.session_transaction() as sess:
        user_csrf = sess["_csrf_token"]

    # Standard user attempting /api/train must receive 403 Forbidden
    res_forbidden = client.post(
        "/api/train",
        json={"n_samples": 2000},
        headers={"X-CSRFToken": user_csrf},
    )
    assert res_forbidden.status_code == 403
    data = res_forbidden.get_json()
    assert "Administrator privileges required" in data["error"]

    # Logout standard user
    client.post("/logout", data={"csrf_token": user_csrf})

    # 2. Login as admin
    csrf = get_session_csrf_token(client)
    client.post(
        "/login",
        data={"username": "admin", "password": "AdminSecurePass123!", "csrf_token": csrf},
    )
    with client.session_transaction() as sess:
        admin_csrf = sess["_csrf_token"]

    # Admin attempting /api/train should succeed with 200 OK
    res_admin = client.post(
        "/api/train",
        json={"n_samples": 2000},
        headers={"X-CSRFToken": admin_csrf},
    )
    assert res_admin.status_code == 200
    assert res_admin.get_json()["status"] == "ok"


# =========================================================================
# 5. Inactivity Timeout (30 minutes)
# =========================================================================
def test_inactivity_timeout_expires_session(client):
    csrf = get_session_csrf_token(client)
    client.post(
        "/login",
        data={"username": "admin", "password": "AdminSecurePass123!", "csrf_token": csrf},
    )

    # Fast-forward last_activity by 31 minutes (1860 seconds ago)
    with client.session_transaction() as sess:
        sess["last_activity"] = time.time() - 1860
        logged_in_csrf = sess["_csrf_token"]

    # Next API request should trigger inactivity expiration (401)
    res = client.post(
        "/predict",
        json={"duration": 0},
        headers={"X-CSRFToken": logged_in_csrf},
    )
    assert res.status_code == 401
    assert "Session expired due to inactivity" in res.get_json()["error"]


# =========================================================================
# 6. CSRF Protection
# =========================================================================
def test_mutating_requests_without_csrf_are_rejected(client):
    # Log in first
    csrf = get_session_csrf_token(client)
    client.post(
        "/login",
        data={"username": "admin", "password": "AdminSecurePass123!", "csrf_token": csrf},
    )

    # Post to /predict without CSRF token
    res = client.post("/predict", json={"duration": 0})
    assert res.status_code == 403
    assert "CSRF" in res.get_json()["error"]


# =========================================================================
# 7. Google OAuth 2.0 Sign-In Flow
# =========================================================================
def test_google_login_unconfigured_shows_helpful_error(client, monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET", raising=False)

    res = client.get("/auth/google")
    assert res.status_code == 503
    assert b"Google Sign-In is not configured yet" in res.data


def test_google_login_redirects_and_callback_authenticates_user(client, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client-id.apps.googleusercontent.com")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "test-client-secret")

    # 1. Start Google login flow
    res = client.get("/auth/google?next=/")
    assert res.status_code == 302
    location = res.headers["Location"]
    assert "accounts.google.com/o/oauth2/v2/auth" in location
    assert "code_challenge=" in location

    with client.session_transaction() as sess:
        state = sess["google_oauth_state"]

    # 2. Invalid state must be rejected with 403
    bad_cb = client.get("/auth/google/callback?code=fake-code&state=wrong-state")
    assert bad_cb.status_code == 403

    # Re-initiate to get a fresh state & code_verifier
    client.get("/auth/google")
    with client.session_transaction() as sess:
        valid_state = sess["google_oauth_state"]

    class DummyResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    monkeypatch.setattr(
        "app.requests.post",
        lambda *args, **kwargs: DummyResp(200, {"access_token": "mock-google-token"}),
    )
    monkeypatch.setattr(
        "app.requests.get",
        lambda *args, **kwargs: DummyResp(
            200,
            {
                "sub": "google-sub-123456",
                "email": "visitor.student@gmail.com",
                "email_verified": True,
                "name": "Visitor Student",
            },
        ),
    )

    cb = client.get(f"/auth/google/callback?code=auth-code-xyz&state={valid_state}")
    assert cb.status_code == 302
    assert cb.headers["Location"] == "/"

    with client.session_transaction() as sess:
        assert sess["username"] == "visitor_student"
        assert sess["role"] == "user"
        assert sess["auth_provider"] == "google"

    # Dashboard is now accessible
    dash = client.get("/")
    assert dash.status_code == 200
    assert b"Visitor Student" in dash.data or b"visitor_student" in dash.data


def test_manual_signup_with_name_email_and_returning_email_login(client):
    # Fetch register page to get CSRF token
    reg_page = client.get("/register")
    assert reg_page.status_code == 200
    assert b"First Name" in reg_page.data
    assert b"Last Name" in reg_page.data
    assert b"Email Address" in reg_page.data

    with client.session_transaction() as sess:
        csrf = sess["_csrf_token"]

    # Register manually with First Name, Last Name, Email, Organization
    reg_res = client.post(
        "/register",
        data={
            "first_name": "Priya",
            "last_name": "Verma",
            "email": "priya.verma@chitkara.edu.in",
            "organization": "Chitkara Lab",
            "password": "MyStrongPassword123!",
            "confirm_password": "MyStrongPassword123!",
            "csrf_token": csrf,
        },
        follow_redirects=False,
    )
    assert reg_res.status_code == 302
    assert reg_res.headers["Location"] == "/"

    dash = client.get("/")
    assert dash.status_code == 200
    assert b"Priya Verma" in dash.data

    # Log out
    with client.session_transaction() as sess:
        logged_csrf = sess["_csrf_token"]
    client.post("/logout", data={"csrf_token": logged_csrf})

    # Returning user logs in using their Email Address in the top login bar
    login_csrf = get_session_csrf_token(client)
    login_res = client.post(
        "/login",
        data={
            "username": "priya.verma@chitkara.edu.in",
            "password": "MyStrongPassword123!",
            "csrf_token": login_csrf,
        },
        follow_redirects=False,
    )
    assert login_res.status_code == 302
    assert login_res.headers["Location"] == "/"

    # Duplicate email registration must fail cleanly
    client.post("/logout", data={"csrf_token": get_session_csrf_token(client)})
    dup_csrf = get_session_csrf_token(client)
    dup_res = client.post(
        "/register",
        data={
            "first_name": "Priya",
            "last_name": "Verma",
            "email": "priya.verma@chitkara.edu.in",
            "password": "AnotherPassword123!",
            "confirm_password": "AnotherPassword123!",
            "csrf_token": dup_csrf,
        },
    )
    assert dup_res.status_code == 400
    assert b"already exists" in dup_res.data
