"""
app.py
========
AIShield's Flask web app -- Replit-ready.

Routes:
    GET  /              -> dashboard (single-record form + CSV batch upload)
    POST /predict        -> score one record, submitted as JSON  {feature: value, ...}
    POST /predict_csv     -> score an uploaded CSV file, returns JSON list of rows
    GET  /sample/<kind>   -> kind in {normal, dos, probe, r2l, u2r}; returns a sample
                             record (JSON) used by the "Load Sample" buttons
    POST /api/train        -> trains a starter model from inside the browser (no shell
                             access needed -- this is what powers the "Train Now" button
                             shown when no model exists yet)
    GET  /health          -> simple JSON health/status check (is a model trained?)

Run locally:
    python app.py
Then open http://127.0.0.1:8080

On Replit: click the Run button (see .replit / run.sh) -- the webview opens automatically.
"""
import os
import threading
import re
import requests
from urllib.parse import urlparse

from flask import Flask, render_template, request, jsonify

import utils
import predict as predictor
from train_model import run_training

app = Flask(__name__)

MODELS_DIR = utils.CONFIG["paths"]["models_dir"]

# Guards against two overlapping /api/train requests (e.g. a double-click)
_train_lock = threading.Lock()
_training_in_progress = False


def _model_is_trained() -> bool:
    required = ["preprocessor.joblib", "feature_selector.joblib", "random_forest.joblib"]
    return all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in required)


@app.route("/")
def index():
    return render_template(
        "index.html",
        feature_groups=utils.FEATURE_GROUPS,
        categorical_options=utils.CATEGORICAL_OPTIONS,
        model_ready=_model_is_trained(),
    )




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
def website_analyze():
    """Free website reachability + defensive HTTP/TLS/header analysis; no traffic API required."""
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


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_trained": _model_is_trained()})


@app.route("/predict", methods=["POST"])
def predict_route():
    if not _model_is_trained():
        return jsonify({"error": "No trained model found yet. Click 'Train Now' above, "
                                  "or run `python train_model.py` from the Shell."}), 400

    payload = request.get_json(force=True, silent=True) or {}
    try:
        result = predictor.predict_single(payload)
    except Exception as exc:  # noqa: BLE001 -- surface a clean error to the UI
        return jsonify({"error": f"Prediction failed: {exc}"}), 400

    return jsonify(result)


@app.route("/predict_csv", methods=["POST"])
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

    return jsonify({
        "n_rows": len(out_df),
        "n_attack": n_attack,
        "n_normal": len(out_df) - n_attack,
        "rows": preview[:200],   # cap what we ship to the browser
        "truncated": len(out_df) > 200,
    })


@app.route("/sample/<kind>")
def sample_route(kind):
    if kind not in ("normal", "dos", "probe", "r2l", "u2r"):
        return jsonify({"error": "Unknown sample kind."}), 400
    row = utils.sample_record(kind)
    row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
    return jsonify(row)


@app.route("/api/train", methods=["POST"])
def train_route():
    """
    Trains a starter model directly from the browser -- lets AIShield work on
    Replit (or anywhere else) with just the Run button, no Shell access needed.
    Uses a modest synthetic dataset by default so it finishes in well under a
    minute even on a small Replit instance.
    """
    global _training_in_progress

    if not _train_lock.acquire(blocking=False):
        return jsonify({"error": "Training is already in progress -- please wait."}), 409

    try:
        _training_in_progress = True
        payload = request.get_json(silent=True) or {}
        n_samples = int(payload.get("n_samples", 8000))
        n_samples = max(2000, min(n_samples, 60000))  # keep it sane for free-tier instances

        metrics = run_training(dataset="synthetic", n_samples=n_samples, verbose=False)
        predictor.reload_pipeline()  # make the freshly trained model available immediately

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
