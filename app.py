import base64
import hashlib
import hmac
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import secrets
import time
import threading
import re
import requests
from datetime import timedelta
from functools import wraps
from urllib.parse import urlencode, urlparse

from flask import (
    Flask, render_template, request, jsonify, redirect,
    url_for, session
)

import utils
import predict as predictor
from train_model import run_training
import auth
import server_log_analyzer

app = Flask(__name__)

# Load .env file automatically if present (for local VS Code development)
auth.load_dotenv_if_present()

# =========================================================================
# Security & Session Configuration
# =========================================================================
secret_key = os.environ.get("SECRET_KEY")
if not secret_key:
    # Ephemeral key with clear startup warning
    secret_key = secrets.token_hex(32)
    print("\n" + "!" * 76)
    print(" [AIShield Security Warning] SECRET_KEY environment variable is not set!")
    print(" A temporary in-memory key has been generated for this session.")
    print(" To persist user sessions across restarts, set SECRET_KEY:")
    print("   export SECRET_KEY='<random-secure-secret-string>'")
    print("!" * 76 + "\n")

app.config["SECRET_KEY"] = secret_key
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("SESSION_COOKIE_SECURE", "false").lower() == "true"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(minutes=30)

INACTIVITY_TIMEOUT_SECONDS = 30 * 60  # 30 minutes

# Initialize Database & Admin on startup
auth.init_db()
auth.ensure_admin_account()

MODELS_DIR = utils.CONFIG["paths"]["models_dir"]

# Guards against two overlapping /api/train requests
_train_lock = threading.Lock()
_training_in_progress = False


def _model_is_trained() -> bool:
    required = ["preprocessor.joblib", "feature_selector.joblib", "random_forest.joblib"]
    return all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in required)


# =========================================================================
# CSRF & Inactivity Handlers
# =========================================================================
def get_csrf_token():
    """Generates or retrieves the session-bound CSRF token."""
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(32)
    return session["_csrf_token"]


app.jinja_env.globals["csrf_token"] = get_csrf_token


def validate_csrf():
    """Validates the incoming CSRF token against session['_csrf_token']."""
    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        token = (
            request.headers.get("X-CSRFToken")
            or request.headers.get("X-CSRF-Token")
            or request.form.get("csrf_token")
            or (request.get_json(silent=True) or {}).get("csrf_token")
        )
        expected = session.get("_csrf_token")
        if not expected or not token or not hmac.compare_digest(str(token), str(expected)):
            if request.is_json or request.path.startswith(("/api/", "/predict", "/sample/")):
                return jsonify({"error": "Invalid or missing CSRF token."}), 403
            return _render_login_page(
                error="Security token expired or invalid. Please try again.",
                username=request.form.get("username", ""),
                status_code=403,
            )
    return None


@app.before_request
def security_before_request():
    # 1. Inactivity Timeout Check
    if "user_id" in session:
        last_active = session.get("last_activity")
        now = time.time()
        if last_active and (now - last_active > INACTIVITY_TIMEOUT_SECONDS):
            session.clear()
            if request.is_json or request.path.startswith(("/api/", "/predict", "/sample/")):
                return jsonify({"error": "Session expired due to inactivity. Please log in again."}), 401
            return redirect(url_for("login", next=request.path))
        session["last_activity"] = now

    # Ensure CSRF token is initialized for all visitor sessions
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(32)

    # 2. CSRF Validation for mutating requests
    csrf_error = validate_csrf()
    if csrf_error:
        return csrf_error


# =========================================================================
# Route Protection Decorators
# =========================================================================
def login_required(is_api=False):
    """Ensures the user is logged in. Returns 401 for API, redirects for HTML."""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if "user_id" not in session:
                if is_api or request.is_json or request.path.startswith(("/api/", "/predict", "/sample/")):
                    return jsonify({"error": "Authentication required. Please log in."}), 401
                return redirect(url_for("login", next=request.path))
            return f(*args, **kwargs)
        return decorated_function
    return decorator


def admin_required(is_api=True):
    """Restricts endpoint to authenticated users with role='admin'."""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if "user_id" not in session:
                if is_api or request.is_json or request.path.startswith(("/api/", "/predict", "/sample/")):
                    return jsonify({"error": "Authentication required. Please log in."}), 401
                return redirect(url_for("login", next=request.path))
            if session.get("role") != "admin":
                return jsonify({"error": "Forbidden: Administrator privileges required."}), 403
            return f(*args, **kwargs)
        return decorated_function
    return decorator


# =========================================================================
# Authentication Routes
# =========================================================================
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"


def _start_user_session(user: dict, auth_provider: str = "local"):
    """Clears any prior session state and initializes an authenticated session."""
    session.clear()
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["display_name"] = user.get("display_name") or user["username"]
    session["role"] = user["role"]
    session["auth_provider"] = auth_provider
    if user.get("email"):
        session["email"] = user["email"]
    session["last_activity"] = time.time()
    session["_csrf_token"] = secrets.token_hex(32)


def _google_redirect_uri() -> str:
    configured = (os.environ.get("GOOGLE_REDIRECT_URI") or "").strip()
    return configured or url_for("google_callback", _external=True)


def _render_login_page(error=None, username="", status_code=200):
    resp = render_template(
        "login.html",
        error=error,
        username=username,
        google_enabled=auth.is_google_oauth_configured(),
        google_callback_url=_google_redirect_uri(),
    )
    return (resp, status_code) if status_code != 200 else resp


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        if "user_id" in session:
            next_url = request.args.get("next")
            if next_url and auth.is_safe_redirect_url(next_url):
                return redirect(next_url)
            return redirect(url_for("index"))
        return _render_login_page()

    # POST request
    username = request.form.get("username", "")
    password = request.form.get("password", "")
    client_ip = auth.get_client_ip()

    user, error = auth.authenticate_user(username, password, client_ip)
    if error or not user:
        return _render_login_page(error=auth.GENERIC_AUTH_ERROR, username=username, status_code=401)

    _start_user_session(user, auth_provider="local")

    next_url = request.args.get("next") or request.form.get("next")
    if next_url and auth.is_safe_redirect_url(next_url):
        return redirect(next_url)
    return redirect(url_for("index"))


def _render_register_page(
    error=None,
    first_name="",
    last_name="",
    email="",
    organization="",
    status_code=200,
):
    resp = render_template(
        "register.html",
        error=error,
        first_name=first_name,
        last_name=last_name,
        email=email,
        organization=organization,
        google_enabled=auth.is_google_oauth_configured(),
    )
    return (resp, status_code) if status_code != 200 else resp


@app.route("/register", methods=["GET", "POST"])
@app.route("/signup", methods=["GET", "POST"])
def register():
    """Allows any visiting user to sign up manually with name, email, and password."""
    if request.method == "GET":
        if "user_id" in session:
            return redirect(url_for("index"))
        return _render_register_page()

    # POST request
    first_name = request.form.get("first_name", "")
    last_name = request.form.get("last_name", "")
    email = request.form.get("email", "")
    organization = request.form.get("organization", "")
    username = request.form.get("username", "")
    password = request.form.get("password", "")
    confirm_password = request.form.get("confirm_password", "")

    user, error = auth.register_user(
        username=username,
        password=password,
        confirm_password=confirm_password,
        role="user",
        first_name=first_name,
        last_name=last_name,
        email=email,
        organization=organization,
    )
    if error:
        return _render_register_page(
            error=error,
            first_name=first_name,
            last_name=last_name,
            email=email,
            organization=organization,
            status_code=400,
        )

    _start_user_session(user, auth_provider="local")
    return redirect(url_for("index"))


@app.route("/auth/google")
def google_login():
    """Initiates Google OAuth 2.0 + PKCE authentication flow."""
    if not auth.is_google_oauth_configured():
        return _render_login_page(
            error=(
                "Google Sign-In is not configured yet. Add GOOGLE_CLIENT_ID and "
                "GOOGLE_CLIENT_SECRET to your .env file and restart the server."
            ),
            status_code=503,
        )

    state = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")

    session["google_oauth_state"] = state
    session["google_code_verifier"] = code_verifier

    next_url = request.args.get("next", "")
    if next_url and auth.is_safe_redirect_url(next_url):
        session["oauth_next"] = next_url
    else:
        session.pop("oauth_next", None)

    params = {
        "client_id": os.environ["GOOGLE_CLIENT_ID"].strip(),
        "redirect_uri": _google_redirect_uri(),
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "prompt": "select_account",
    }
    return redirect(f"{GOOGLE_AUTH_URL}?{urlencode(params)}")


@app.route("/auth/google/callback")
def google_callback():
    """Handles Google OAuth 2.0 callback, verifies tokens/state, and signs the user in."""
    if not auth.is_google_oauth_configured():
        return _render_login_page(error="Google Sign-In is not configured.", status_code=503)

    if request.args.get("error"):
        return _render_login_page(error="Google sign-in was cancelled or denied.", status_code=401)

    expected_state = session.pop("google_oauth_state", None)
    code_verifier = session.pop("google_code_verifier", None)
    next_url = session.pop("oauth_next", None)
    received_state = request.args.get("state", "")
    code = request.args.get("code", "")

    if not expected_state or not received_state or not hmac.compare_digest(str(expected_state), str(received_state)):
        return _render_login_page(error="Invalid Google login state token. Please try again.", status_code=403)

    if not code or not code_verifier:
        return _render_login_page(error="Missing Google authorization code. Please try again.", status_code=400)

    try:
        token_resp = requests.post(
            GOOGLE_TOKEN_URL,
            data={
                "client_id": os.environ["GOOGLE_CLIENT_ID"].strip(),
                "client_secret": os.environ["GOOGLE_CLIENT_SECRET"].strip(),
                "code": code,
                "code_verifier": code_verifier,
                "grant_type": "authorization_code",
                "redirect_uri": _google_redirect_uri(),
            },
            timeout=10,
        )
        if token_resp.status_code != 200:
            return _render_login_page(error="Failed to verify authorization code with Google.", status_code=401)

        access_token = token_resp.json().get("access_token")
        if not access_token:
            return _render_login_page(error="Google did not issue an access token.", status_code=401)

        userinfo_resp = requests.get(
            GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=10,
        )
        if userinfo_resp.status_code != 200:
            return _render_login_page(error="Could not fetch Google account profile.", status_code=401)

        profile = userinfo_resp.json()
    except requests.RequestException:
        return _render_login_page(error="Unable to reach Google authentication servers.", status_code=502)

    if not profile.get("email_verified"):
        return _render_login_page(error="Your Google account email must be verified to sign in.", status_code=403)

    user, error = auth.get_or_create_google_user(
        google_sub=profile.get("sub", ""),
        email=profile.get("email", ""),
        full_name=profile.get("name", ""),
        first_name=profile.get("given_name", ""),
        last_name=profile.get("family_name", ""),
    )
    if error or not user:
        return _render_login_page(error=error or "Google sign-in failed.", status_code=401)

    _start_user_session(user, auth_provider="google")

    if next_url and auth.is_safe_redirect_url(next_url):
        return redirect(next_url)
    return redirect(url_for("index"))


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    if request.is_json:
        return jsonify({"status": "ok", "message": "Successfully logged out."})
    return redirect(url_for("login"))


# =========================================================================
# Dashboard Route
# =========================================================================
@app.route("/")
@login_required(is_api=False)
def index():
    current_user = {
        "username": session.get("username", "User"),
        "display_name": session.get("display_name") or session.get("username", "User"),
        "email": session.get("email", ""),
        "role": session.get("role", "user"),
    }
    alert_stats = auth.get_alert_stats()
    return render_template(
        "index.html",
        feature_groups=utils.FEATURE_GROUPS,
        categorical_options=utils.CATEGORICAL_OPTIONS,
        model_ready=_model_is_trained(),
        current_user=current_user,
        alert_stats=alert_stats,
    )


# =========================================================================
# Website Security Analyzer Logic
# =========================================================================
def _normalize_website_url(value: str) -> str:
    value = (value or "").strip()
    if not value:
        raise ValueError("Please enter a website URL or domain.")
    if not re.match(r"^https?://", value, re.I):
        value = "https://" + value
    parsed = urlparse(value)
    if parsed.username or parsed.password:
        raise ValueError("Usernames and passwords are not allowed in the URL.")
    if not parsed.hostname:
        raise ValueError("Enter a valid public website, for example example.com")
    if parsed.port not in (None, 80, 443):
        raise ValueError("Custom ports are not supported. Use standard HTTP/HTTPS ports.")
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS websites are supported.")
    return value.rstrip("/") or value


def _resolve_public_ips(hostname: str):
    """Resolve a hostname and reject private/local destinations (basic SSRF protection)."""
    import ipaddress
    import socket

    try:
        infos = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve {hostname}: {exc}") from exc

    ips = sorted({info[4][0] for info in infos})
    if not ips:
        raise ValueError("The hostname did not resolve to an IP address.")
    for raw_ip in ips:
        ip = ipaddress.ip_address(raw_ip)
        if not ip.is_global:
            raise ValueError("For safety, AIShield only scans publicly routable websites.")
    return ips


def _fetch_website(url: str):
    """Fetch a public website while inspecting the redirect chain and response headers."""
    current = url
    redirects = []
    response = None

    for _ in range(6):
        parsed = urlparse(current)
        hostname = parsed.hostname
        if not hostname:
            raise ValueError("Invalid redirect target.")
        ips = _resolve_public_ips(hostname)

        response = requests.get(
            current,
            headers={"User-Agent": "AIShield-Website-Analyzer/1.0"},
            timeout=12,
            allow_redirects=False,
            stream=True,
        )
        location = response.headers.get("Location")
        if response.is_redirect and location:
            next_url = requests.compat.urljoin(current, location)
            redirects.append({"from": current, "to": next_url, "status": response.status_code})
            response.close()
            current = next_url
            continue
        break
    else:
        raise ValueError("Too many redirects (more than 5).")

    if response is None:
        raise RuntimeError("No HTTP response received.")

    content_length = response.headers.get("Content-Length")
    try:
        declared_size = int(content_length) if content_length else None
    except ValueError:
        declared_size = None

    # Read at most 512 KiB: enough for title/technology hints without downloading large files.
    body = response.raw.read(512 * 1024, decode_content=True)
    final_url = response.url
    return response, body, redirects, final_url, ips, declared_size


def _tls_details(hostname: str, port: int = 443):
    import datetime as dt
    import ssl
    import socket

    context = ssl.create_default_context()
    try:
        with socket.create_connection((hostname, port), timeout=8) as sock:
            with context.wrap_socket(sock, server_hostname=hostname) as tls_sock:
                cert = tls_sock.getpeercert()
                expires = cert.get("notAfter")
                expires_iso = None
                days_left = None
                if expires:
                    expiry = dt.datetime.strptime(expires, "%b %d %H:%M:%S %Y %Z").replace(tzinfo=dt.timezone.utc)
                    expires_iso = expiry.isoformat()
                    days_left = (expiry - dt.datetime.now(dt.timezone.utc)).days
                return {
                    "valid": True,
                    "tls_version": tls_sock.version(),
                    "cipher": tls_sock.cipher()[0] if tls_sock.cipher() else None,
                    "expires": expires_iso,
                    "days_until_expiry": days_left,
                }
    except Exception as exc:
        return {"valid": False, "error": str(exc)}


def _website_security_checks(response, body: bytes, final_url: str):
    headers = {k.lower(): v for k, v in response.headers.items()}
    checks = [
        ("Content-Security-Policy", "content-security-policy"),
        ("Strict-Transport-Security", "strict-transport-security"),
        ("X-Content-Type-Options", "x-content-type-options"),
        ("X-Frame-Options / frame-ancestors", "x-frame-options"),
        ("Referrer-Policy", "referrer-policy"),
        ("Permissions-Policy", "permissions-policy"),
        ("Cross-Origin-Opener-Policy", "cross-origin-opener-policy"),
        ("Cross-Origin-Resource-Policy", "cross-origin-resource-policy"),
    ]
    results = []
    for label, key in checks:
        present = key in headers
        if label == "X-Frame-Options / frame-ancestors" and not present:
            csp = headers.get("content-security-policy", "").lower()
            present = "frame-ancestors" in csp
        results.append({"name": label, "present": present})

    cookie_headers = response.headers.getlist("Set-Cookie") if hasattr(response.headers, "getlist") else []
    cookies = []
    for raw in cookie_headers[:20]:
        low = raw.lower()
        name = raw.split("=", 1)[0].strip() if "=" in raw else "unknown"
        cookies.append({
            "name": name,
            "secure": "secure" in low,
            "http_only": "httponly" in low,
            "same_site": "samesite" in low,
        })

    body_text = body.decode("utf-8", errors="ignore")
    title_match = re.search(r"<title[^>]*>(.*?)</title>", body_text, re.I | re.S)
    title = re.sub(r"\s+", " ", title_match.group(1)).strip()[:180] if title_match else None

    technology = []
    server = response.headers.get("Server")
    powered = response.headers.get("X-Powered-By")
    if server:
        technology.append(f"Server header: {server}")
    if powered:
        technology.append(f"X-Powered-By: {powered}")
    body_lower = body_text.lower()
    for marker, name in [("wp-content/", "WordPress"), ("_next/static", "Next.js"), ("__next_data__", "Next.js"), ("ng-version=", "Angular")]:
        if marker in body_lower and name not in technology:
            technology.append(name)

    present_count = sum(1 for item in results if item["present"])
    return {
        "https": urlparse(final_url).scheme.lower() == "https",
        "header_coverage": {"present": present_count, "total": len(results)},
        "headers": results,
        "cookies": cookies,
        "title": title,
        "technology_hints": technology,
    }


@app.route("/api/website-analyze", methods=["POST"])
@login_required(is_api=True)
def website_analyze():
    """Defensive HTTP/TLS/header analysis; protected by authentication."""
    import time

    payload = request.get_json(silent=True) or {}
    try:
        input_url = _normalize_website_url(payload.get("url"))
        started = time.perf_counter()
        response, body, redirects, final_url, ips, declared_size = _fetch_website(input_url)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        parsed_final = urlparse(final_url)
        security = _website_security_checks(response, body, final_url)
        tls = _tls_details(parsed_final.hostname) if parsed_final.scheme.lower() == "https" else {"valid": False, "error": "Site is not using HTTPS."}

        observations = []
        if security["https"]:
            observations.append("HTTPS is enabled for the final URL.")
        else:
            observations.append("The final URL is using HTTP instead of HTTPS.")
        missing = [x["name"] for x in security["headers"] if not x["present"]]
        if missing:
            observations.append(f"{len(missing)} recommended HTTP security header checks were not observed.")
        else:
            observations.append("All checked HTTP security headers were observed.")
        if redirects:
            observations.append(f"The site used {len(redirects)} redirect(s) before the final response.")
        if security["cookies"]:
            weak_cookie_count = sum(not (c["secure"] and c["http_only"] and c["same_site"]) for c in security["cookies"])
            if weak_cookie_count:
                observations.append(f"{weak_cookie_count} cookie(s) did not show all Secure, HttpOnly and SameSite attributes.")

        return jsonify({
            "domain": parsed_final.hostname,
            "input_url": input_url,
            "final_url": final_url,
            "status_code": response.status_code,
            "status_text": response.reason,
            "reachable": True,
            "response_time_ms": elapsed_ms,
            "content_type": response.headers.get("Content-Type", ""),
            "content_length": declared_size if declared_size is not None else len(body),
            "server": response.headers.get("Server"),
            "ip_addresses": ips,
            "redirects": redirects,
            "tls": tls,
            "security": security,
            "observations": observations,
            "note": "This is a defensive HTTP/TLS/header check. It does not prove that a website is free of vulnerabilities and does not expose private visitor traffic.",
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except requests.RequestException as exc:
        return jsonify({"error": f"Could not reach the website: {exc}"}), 502
    except Exception as exc:
        return jsonify({"error": f"Website analysis failed: {exc}"}), 502


# =========================================================================
# Public Health Check
# =========================================================================
@app.route("/health")
def health():
    """Public health endpoint: reveals only service status and model presence."""
    return jsonify({"status": "ok", "model_trained": _model_is_trained()})


# =========================================================================
# Prediction & Inference Endpoints
# =========================================================================
@app.route("/predict", methods=["POST"])
@login_required(is_api=True)
def predict_route():
    if not _model_is_trained():
        return jsonify({"error": "No trained model found yet. Click 'Train Now' above, "
                                  "or run `python train_model.py` from the Shell."}), 400

    payload = request.get_json(force=True, silent=True) or {}
    try:
        result = predictor.predict_single(payload)
        # Record persistent alert on attack detection
        if result.get("verdict") == "ATTACK":
            score = float(result.get("final_score", 0.0))
            severity = "CRITICAL" if score >= 0.85 else "HIGH" if score >= 0.65 else "MEDIUM"
            auth.record_alert(
                source="Single Record",
                client_ip=auth.get_client_ip(),
                attack_category="hybrid_ids",
                severity=severity,
                score=score,
                details=f"Supervised: {round(result.get('supervised_score', 0)*100)}%, Anomaly: {round(result.get('anomaly_score', 0)*100)}%"
            )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Prediction failed: {exc}"}), 400

    return jsonify(result)


@app.route("/predict_csv", methods=["POST"])
@login_required(is_api=True)
def predict_csv_route():
    if not _model_is_trained():
        return jsonify({"error": "No trained model found yet. Click 'Train Now' above, "
                                  "or run `python train_model.py` from the Shell."}), 400

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        out_df = predictor.predict_csv_bytes(file.read())
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Could not process CSV: {exc}"}), 400

    n_attack = int((out_df["verdict"] == "ATTACK").sum())
    preview_cols = ["verdict", "final_score", "supervised_score", "anomaly_score"]
    preview = out_df[preview_cols].round(4).to_dict(orient="records")

    if n_attack > 0:
        max_score = float(out_df["final_score"].max()) if len(out_df) else 0.0
        auth.record_alert(
            source=f"Batch: {file.filename[:30]}",
            client_ip=auth.get_client_ip(),
            attack_category="batch_anomaly",
            severity="HIGH" if (n_attack / max(1, len(out_df))) > 0.4 else "MEDIUM",
            score=max_score,
            details=f"{n_attack} attacks flagged out of {len(out_df)} rows"
        )

    return jsonify({
        "n_rows": len(out_df),
        "n_attack": n_attack,
        "n_normal": len(out_df) - n_attack,
        "rows": preview[:200],   # cap what we ship to the browser
        "truncated": len(out_df) > 200,
    })


@app.route("/sample/<kind>")
@login_required(is_api=True)
def sample_route(kind):
    if kind not in ("normal", "dos", "probe", "r2l", "u2r"):
        return jsonify({"error": "Unknown sample kind."}), 400
    row = utils.sample_record(kind)
    row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
    return jsonify(row)


# =========================================================================
# Server Traffic Log Analyzer & Persistent Alert Endpoints
# =========================================================================
@app.route("/api/alerts", methods=["GET"])
@login_required(is_api=True)
def alerts_route():
    """Returns persistent incident alerts and distribution statistics."""
    limit = request.args.get("limit", 100)
    category = request.args.get("category")
    severity = request.args.get("severity")
    alerts = auth.get_alerts(limit=limit, category=category, severity=severity)
    stats = auth.get_alert_stats()
    return jsonify({"status": "ok", "alerts": alerts, "stats": stats})


@app.route("/api/alerts/clear", methods=["POST"])
@admin_required(is_api=True)
def clear_alerts_route():
    """Purges persistent alert history. Admin only."""
    auth.clear_alerts()
    return jsonify({"status": "ok", "message": "Alert history cleared successfully."})


@app.route("/api/analyze-server-log", methods=["POST"])
@login_required(is_api=True)
def analyze_server_log_route():
    """
    Parses and defensively scores server access logs (Nginx / Apache / Proxy).
    Detects directory probes, sensitive file scanning, and traffic bursts.
    """
    if "file" not in request.files:
        return jsonify({"error": "No log file uploaded."}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        # Read up to 10MB safely
        raw_bytes = file.read(10 * 1024 * 1024)
        content = raw_bytes.decode("utf-8", errors="replace")
        analysis = server_log_analyzer.analyze_log_content(content)

        # Record top detected incidents into persistent alerts table
        for inc in analysis.get("incidents", [])[:20]:
            auth.record_alert(
                source=f"Log: {file.filename[:25]}",
                client_ip=inc.get("ip", "N/A"),
                attack_category=inc.get("attack_category", "probe"),
                severity=inc.get("severity", "HIGH"),
                score=0.92 if inc.get("severity") == "CRITICAL" else 0.75,
                details=f"{inc.get('method')} {inc.get('path')[:70]} - {inc.get('description')}"
            )

        return jsonify(analysis)
    except Exception as exc:
        return jsonify({"error": f"Failed to analyze server log: {exc}"}), 400


# =========================================================================
# Administrative Model Training Route
# =========================================================================
@app.route("/api/train", methods=["POST"])
@admin_required(is_api=True)
def train_route():
    """
    Trains a starter model directly from the browser.
    Restricted to administrator accounts only.
    """
    global _training_in_progress

    if not _train_lock.acquire(blocking=False):
        return jsonify({"error": "Training is already in progress -- please wait."}), 409

    try:
        _training_in_progress = True
        payload = request.get_json(silent=True) or {}
        n_samples = int(payload.get("n_samples", 8000))
        n_samples = max(2000, min(n_samples, 60000))

        metrics = run_training(dataset="synthetic", n_samples=n_samples, verbose=False)
        predictor.reload_pipeline()

        return jsonify({"status": "ok", "metrics": metrics})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Training failed: {exc}"}), 500
    finally:
        _training_in_progress = False
        _train_lock.release()


if __name__ == "__main__":
    # Replit sets $PORT automatically; 8080 matches the port mapped in .replit.
    # host="0.0.0.0" is required for Replit's proxy/webview to reach the app.
    port = int(os.environ.get("PORT", 8080))
    debug = os.environ.get("AISHIELD_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug, use_reloader=debug)
