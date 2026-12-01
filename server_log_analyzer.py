"""
server_log_analyzer.py
======================
Defensive Server Log File Analyzer for AIShield.

Allows system administrators to analyze access logs (Nginx, Apache,
Reverse Proxy, or CSV) from their own servers to identify attacks,
vulnerability scanners, brute-force attempts, and anomalous traffic bursts.
"""

import re
import io
from collections import defaultdict
from typing import Dict, List, Any

# Standard Apache/Nginx Combined & Common Log Format regex
COMBINED_LOG_REGEX = re.compile(
    r'^(\S+)\s+\S+\s+\S+\s+\[([^\]]+)\]\s+"([A-Z]+)\s+([^"\s]+)(?:\s+HTTP/[0-9.]+)?\"\s+(\d{3})\s+(\S+)(?:\s+"([^"]*)"\s+"([^"]*)")?',
    re.IGNORECASE,
)

# Known malicious scanning & attack signatures in URI paths or parameters
ATTACK_SIGNATURES = [
    # Sensitive file probing / Config exposure
    (r"\.(?:env|git|svn|hg|bzr)(?:/|$)", "probe", "HIGH", "Configuration file exposure probe (.env/.git)"),
    (r"(?:wp-config\.php|config\.php|settings\.py|database\.yml)", "probe", "HIGH", "Database configuration file probe"),
    (r"(?:phpinfo\.php|info\.php|test\.php)", "probe", "MEDIUM", "PHP environment disclosure probe"),
    (r"(?:phpmyadmin|pma|adminer|mysql-admin)", "probe", "HIGH", "Database administration interface scan"),
    (r"(?:server-status|server-info|\.aws/credentials)", "probe", "HIGH", "Server metadata/credential probe"),

    # Directory Traversal / LFI
    (r"(?:\.\./|\.\.\\|%2e%2e%2f|%2e%2e/)", "r2l", "HIGH", "Directory traversal / Local File Inclusion attempt"),
    (r"(?:/etc/passwd|/etc/shadow|/proc/self|win\.ini|boot\.ini)", "r2l", "CRITICAL", "System file access attempt"),

    # Command Execution / RCE / Injection
    (r"(?:;|\||`|\$\().*(?:cat|ls|whoami|curl|wget|bash|sh|powershell|cmd\.exe)", "u2r", "CRITICAL", "Remote Command Injection probe"),
    (r"(?:\$\{jndi:(?:ldap|rmi|dns):)", "u2r", "CRITICAL", "Log4j / JNDI injection exploit attempt"),

    # SQL Injection Probing
    (r"(?:union(?:\s+all)?\s+select|select.*from|order\s+by\s+\d+|--\s*$|'\s*or\s*'1'='1|waitfor\s+delay)", "probe", "CRITICAL", "SQL Injection probing signature"),

    # Brute Force / Credential Stuffing Targets
    (r"(?:xmlrpc\.php|wp-login\.php)", "r2l", "HIGH", "CMS credential brute-force / XMLRPC attack vector"),
]


def parse_log_line(line: str) -> Dict[str, Any]:
    """Parses a single log line (Combined, Common, or CSV)."""
    line = line.strip()
    if not line:
        return None

    # 1. Try Combined/Common log format
    match = COMBINED_LOG_REGEX.match(line)
    if match:
        ip, timestamp, method, path, status, size, referer, user_agent = match.groups()
        try:
            status_code = int(status)
        except ValueError:
            status_code = 0
        try:
            bytes_sent = int(size) if size != "-" else 0
        except ValueError:
            bytes_sent = 0

        return {
            "ip": ip,
            "timestamp": timestamp,
            "method": method.upper(),
            "path": path,
            "status": status_code,
            "bytes": bytes_sent,
            "user_agent": user_agent or "-",
            "raw": line,
        }

    # 2. Try simple CSV fallback (ip,method,path,status)
    parts = [p.strip().strip('"') for p in line.split(",")]
    if len(parts) >= 4:
        try:
            return {
                "ip": parts[0],
                "timestamp": parts[1] if len(parts) > 4 else "N/A",
                "method": parts[1].upper() if len(parts) == 4 else parts[2].upper(),
                "path": parts[2] if len(parts) == 4 else parts[3],
                "status": int(parts[3] if len(parts) == 4 else parts[4]),
                "bytes": 0,
                "user_agent": "-",
                "raw": line,
            }
        except (ValueError, IndexError):
            pass

    return None


def analyze_log_content(content: str) -> Dict[str, Any]:
    """
    Parses and analyzes uploaded server access log content.
    Returns structured threat statistics, incident feed, and defensive recommendations.
    """
    lines = content.splitlines()
    total_lines = len(lines)
    parsed_entries = []

    ip_stats = defaultdict(lambda: {
        "requests": 0,
        "errors_4xx": 0,
        "errors_5xx": 0,
        "post_count": 0,
        "bytes_total": 0,
        "suspicious_hits": 0,
        "signatures": set(),
        "paths": [],
    })

    path_stats = defaultdict(lambda: {"count": 0, "status_counts": defaultdict(int)})
    incidents = []

    for idx, raw_line in enumerate(lines):
        entry = parse_log_line(raw_line)
        if not entry:
            continue

        parsed_entries.append(entry)
        ip = entry["ip"]
        path = entry["path"]
        method = entry["method"]
        status = entry["status"]

        # Aggregate IP statistics
        stat = ip_stats[ip]
        stat["requests"] += 1
        stat["bytes_total"] += entry["bytes"]
        if method == "POST":
            stat["post_count"] += 1
        if 400 <= status < 500:
            stat["errors_4xx"] += 1
        elif 500 <= status < 600:
            stat["errors_5xx"] += 1
        if len(stat["paths"]) < 10:
            stat["paths"].append(path)

        # Aggregate Path statistics
        path_stat = path_stats[path]
        path_stat["count"] += 1
        path_stat["status_counts"][status] += 1

        # Check for attack signatures in path or query string
        for pattern, cat, sev, desc in ATTACK_SIGNATURES:
            if re.search(pattern, path, re.I):
                stat["suspicious_hits"] += 1
                stat["signatures"].add(desc)
                incidents.append({
                    "line_number": idx + 1,
                    "ip": ip,
                    "timestamp": entry["timestamp"],
                    "method": method,
                    "path": path,
                    "status": status,
                    "attack_category": cat,
                    "severity": sev,
                    "description": desc,
                })
                break

    # Analyze IP-level behavior (Bursts, Scanners, Brute-Force)
    ip_threat_summary = []
    total_threat_ips = 0

    for ip, stat in ip_stats.items():
        reqs = stat["requests"]
        err4xx = stat["errors_4xx"]
        err_ratio = err4xx / reqs if reqs > 0 else 0
        hits = stat["suspicious_hits"]

        threat_level = "NORMAL"
        reasons = list(stat["signatures"])

        if hits > 0:
            threat_level = "CRITICAL" if any("CRITICAL" in s for s in stat["signatures"]) else "HIGH"
        elif reqs >= 30 and err_ratio > 0.6:
            threat_level = "HIGH"
            reasons.append(f"Directory brute-forcing / scanner behavior ({round(err_ratio*100)}% 4xx errors)")
        elif reqs >= 100:
            threat_level = "MEDIUM"
            reasons.append(f"High traffic burst ({reqs} requests)")
        elif stat["post_count"] >= 15 and err_ratio > 0.4:
            threat_level = "HIGH"
            reasons.append(f"Credential stuffing / authentication abuse ({stat['post_count']} POST requests)")

        if threat_level != "NORMAL":
            total_threat_ips += 1

        ip_threat_summary.append({
            "ip": ip,
            "requests": reqs,
            "errors_4xx": err4xx,
            "threat_level": threat_level,
            "suspicious_hits": hits,
            "reasons": reasons,
            "sample_paths": stat["paths"][:3],
        })

    # Sort IPs by threat level and request count
    severity_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "NORMAL": 3}
    ip_threat_summary.sort(key=lambda x: (severity_order.get(x["threat_level"], 99), -x["requests"]))

    # Top targeted paths
    sorted_paths = sorted(path_stats.items(), key=lambda kv: kv[1]["count"], reverse=True)[:15]
    top_paths = [
        {
            "path": p,
            "count": d["count"],
            "status_summary": dict(d["status_counts"])
        }
        for p, d in sorted_paths
    ]

    # Generate actionable defensive recommendations
    recommendations = []
    if any(item["threat_level"] in ("CRITICAL", "HIGH") for item in ip_threat_summary):
        top_offenders = [item["ip"] for item in ip_threat_summary if item["threat_level"] in ("CRITICAL", "HIGH")][:3]
        recommendations.append(f"Configure firewall or iptables rules to drop traffic from aggressive scanning IPs: {', '.join(top_offenders)}.")
    if any(re.search(r"\.(?:env|git)", i["path"]) for i in incidents):
        recommendations.append("Ensure web server configuration blocks all public access to hidden directories (.env, .git, .svn) with HTTP 403.")
    if any(i["attack_category"] == "r2l" for i in incidents):
        recommendations.append("Implement rate-limiting and CAPTCHA/MFA on login and XMLRPC endpoints to neutralize credential stuffing.")
    if not recommendations:
        recommendations.append("No critical intrusion signatures detected in this log sample. Maintain continuous log monitoring.")

    return {
        "total_lines": total_lines,
        "parsed_requests": len(parsed_entries),
        "unique_ips": len(ip_stats),
        "threat_ips_count": total_threat_ips,
        "incident_count": len(incidents),
        "incidents": incidents[:100],  # Return up to 100 recent incidents
        "ip_threat_summary": ip_threat_summary[:20],  # Top 20 relevant IPs
        "top_paths": top_paths,
        "recommendations": recommendations,
    }
