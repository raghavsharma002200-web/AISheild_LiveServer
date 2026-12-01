"""
tests/test_server_monitoring.py
===============================
Tests for Task 2 Server Traffic Monitoring upgrades:
- Server access log parsing and threat heuristic detection (Nginx, Apache, Proxy).
- Log file upload API endpoint (/api/analyze-server-log).
- Persistent incident alerts API (/api/alerts) and filtering.
- Incident clearance endpoint (/api/alerts/clear) authorization.
"""

import io
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import pytest
from werkzeug.security import generate_password_hash

import auth
import server_log_analyzer
from app import app as flask_app


@pytest.fixture
def client(tmp_path):
    test_db = str(tmp_path / "test_aishield_monitor.db")
    auth.DB_PATH = test_db
    auth.init_db()

    conn = auth.get_db()
    with conn:
        conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'admin')",
            ("admin", generate_password_hash("AdminPass123!")),
        )
        conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'user')",
            ("analyst", generate_password_hash("AnalystPass123!")),
        )
    conn.close()

    flask_app.config["TESTING"] = True

    with flask_app.test_client() as client:
        yield client


def get_csrf(client):
    with client.session_transaction() as sess:
        if "_csrf_token" not in sess:
            sess["_csrf_token"] = "valid-test-csrf-token"
        return sess["_csrf_token"]


SAMPLE_SERVER_LOG = """
192.168.1.10 - - [27/Nov/2026:10:00:01 +0000] "GET /index.html HTTP/1.1" 200 1420 "https://example.com" "Mozilla/5.0"
192.168.1.10 - - [27/Nov/2026:10:00:05 +0000] "GET /about HTTP/1.1" 200 890 "https://example.com" "Mozilla/5.0"
203.0.113.55 - - [27/Nov/2026:10:01:10 +0000] "GET /.env HTTP/1.1" 404 153 "-" "curl/7.68.0"
203.0.113.55 - - [27/Nov/2026:10:01:12 +0000] "GET /.git/config HTTP/1.1" 404 153 "-" "curl/7.68.0"
198.51.100.99 - - [27/Nov/2026:10:02:15 +0000] "GET /download?file=../../../../etc/passwd HTTP/1.1" 403 210 "-" "Scanner/1.0"
198.51.100.12 - - [27/Nov/2026:10:03:00 +0000] "GET /items?id=1%20UNION%20SELECT%20null,password%20FROM%20users-- HTTP/1.1" 500 520 "-" "sqlmap/1.4"
""".strip()


def test_log_analyzer_logic_detects_probes_and_injections():
    result = server_log_analyzer.analyze_log_content(SAMPLE_SERVER_LOG)
    assert result["total_lines"] == 6
    assert result["parsed_requests"] == 6
    assert result["unique_ips"] == 4
    assert result["incident_count"] >= 3

    # Check that critical/high threats are flagged
    threat_ips = [item["ip"] for item in result["ip_threat_summary"] if item["threat_level"] in ("CRITICAL", "HIGH")]
    assert "203.0.113.55" in threat_ips
    assert "198.51.100.99" in threat_ips
    assert "198.51.100.12" in threat_ips

    # Recommendations should suggest blocking scanners and protecting hidden files
    assert len(result["recommendations"]) > 0


def test_analyze_server_log_endpoint_authenticated(client):
    csrf = get_csrf(client)
    # Log in as analyst
    client.post(
        "/login",
        data={"username": "analyst", "password": "AnalystPass123!", "csrf_token": csrf},
    )

    with client.session_transaction() as sess:
        user_csrf = sess["_csrf_token"]

    data = {
        "file": (io.BytesIO(SAMPLE_SERVER_LOG.encode("utf-8")), "access.log"),
    }
    res = client.post(
        "/api/analyze-server-log",
        data=data,
        content_type="multipart/form-data",
        headers={"X-CSRFToken": user_csrf},
    )
    assert res.status_code == 200
    json_data = res.get_json()
    assert json_data["total_lines"] == 6
    assert json_data["parsed_requests"] == 6
    assert len(json_data["ip_threat_summary"]) > 0


def test_alerts_endpoint_records_and_retrieves_incidents(client):
    csrf = get_csrf(client)
    client.post(
        "/login",
        data={"username": "analyst", "password": "AnalystPass123!", "csrf_token": csrf},
    )

    with client.session_transaction() as sess:
        user_csrf = sess["_csrf_token"]

    # Record test alert
    auth.record_alert(
        source="Test Log",
        client_ip="10.0.0.5",
        attack_category="dos",
        severity="CRITICAL",
        score=0.98,
        details="Volumetric SYN flood simulation",
    )

    res = client.get("/api/alerts?category=dos", headers={"X-CSRFToken": user_csrf})
    assert res.status_code == 200
    json_data = res.get_json()
    assert json_data["status"] == "ok"
    assert len(json_data["alerts"]) >= 1
    alert = json_data["alerts"][0]
    assert alert["attack_category"] == "dos"
    assert alert["severity"] == "CRITICAL"
    assert alert["client_ip"] == "10.0.0.5"


def test_clear_alerts_endpoint_admin_restricted(client):
    csrf = get_csrf(client)

    # 1. Standard user cannot clear alerts (403)
    client.post(
        "/login",
        data={"username": "analyst", "password": "AnalystPass123!", "csrf_token": csrf},
    )
    with client.session_transaction() as sess:
        user_csrf = sess["_csrf_token"]

    res_user = client.post("/api/alerts/clear", headers={"X-CSRFToken": user_csrf})
    assert res_user.status_code == 403

    # Logout standard user
    client.post("/logout", data={"csrf_token": user_csrf})

    # 2. Admin can clear alerts (200)
    csrf = get_csrf(client)
    client.post(
        "/login",
        data={"username": "admin", "password": "AdminPass123!", "csrf_token": csrf},
    )
    with client.session_transaction() as sess:
        admin_csrf = sess["_csrf_token"]

    res_admin = client.post("/api/alerts/clear", headers={"X-CSRFToken": admin_csrf})
    assert res_admin.status_code == 200
    assert res_admin.get_json()["status"] == "ok"
