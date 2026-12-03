# AIShield Changelog & Upgrade Plan

All notable changes and architectural upgrades to the AIShield intrusion detection platform are documented in this file.

---

## [Google OAuth 2.0 Sign-In & Registration] - Completed

### Added
- **Google OAuth 2.0 + PKCE Authentication (`/auth/google`, `/auth/google/callback`)**:
  - Added prominent **"Continue with Google"** button on `templates/login.html` and **"Sign up with Google"** button on `templates/register.html` styled for the dark cybersecurity theme.
  - Validates OAuth `state` against CSRF attacks, enforces PKCE (`S256` `code_challenge`), requires `email_verified=True` from Google OpenID Connect userinfo, and automatically provisions SQLite user accounts (`google_sub`, `email`, `auth_provider='google'`).
  - Added environment variables `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, optional `GOOGLE_REDIRECT_URI`, and optional `ADMIN_EMAIL`.
  - Added automated pytest coverage for Google OAuth flow and state validation (`tests/test_auth.py`).

## [Task 1: Security & Authentication Hardening] - Completed

### Added
- **Authentication & Authorization System (`auth.py`)**:
  - Secure user database in SQLite (`aishield.db`) storing usernames and one-way cryptographic password hashes via Werkzeug (`scrypt`/`pbkdf2:sha256`).
  - Automatic provisioning of initial administrator account on startup from `ADMIN_USERNAME` and `ADMIN_PASSWORD` environment variables, with explicit setup instructions if variables are missing.
  - Role-based access control: distinguishes standard users from administrators. Restricts model training (`/api/train`) strictly to administrators.
- **Login Rate Limiting**:
  - Protects against brute-force attacks by tracking failed authentication attempts per client IP in SQLite.
  - Automatically locks out authentication for 5 minutes after 5 consecutive failed attempts.
  - Returns a uniform, generic error message (`Invalid username or password`) on both failed credentials and lockout to prevent username enumeration.
- **Session Security & Timeout**:
  - Cryptographic session cookies with `HttpOnly=True` (mitigates XSS cookie theft) and `SameSite=Lax` (mitigates CSRF).
  - 30-minute inactivity timeout: sessions inactive for longer than 30 minutes are automatically invalidated.
  - `SECRET_KEY` loaded securely from environment variable, with ephemeral fallback and clear warning if omitted.
- **CSRF Defense**:
  - Session-bound cryptographic CSRF tokens (`session['_csrf_token']`).
  - CSRF validation enforced across all state-mutating HTTP methods (`POST`, `PUT`, `DELETE`, `PATCH`).
  - Automated inclusion in `templates/login.html` form, `templates/index.html` meta tags, and all asynchronous `fetch()` API calls in `static/script.js`.
- **Route Protection**:
  - Protected endpoints: `/`, `/predict`, `/predict_csv`, `/sample/<kind>`, `/api/train`, `/api/website-analyze`.
  - API endpoints return `401 Unauthorized` JSON responses with clear error payloads instead of redirecting.
  - Web dashboard (`/`) redirects unauthenticated users to `/login?next=<path>` with strict local URL validation preventing open-redirect attacks.
  - Public `/health` endpoint remains accessible while strictly suppressing sensitive system or credential details.
- **Login UI (`templates/login.html`)**:
  - Cyber-themed dark UI matching dashboard design language and brand shield icon.
  - Centered card layout optimized for desktop, tablet, and mobile displays.
  - Show/hide password visibility toggle with interactive icons.
  - Inline error notifications and real-time button loading states (`Signing in...` spinner).
- **Automated Test Suite (`tests/test_auth.py`)**:
  - 11 comprehensive automated pytest tests covering unauthenticated blocking, rate limiting, credential verification, local next URL safety, role authorization, inactivity expiration, and CSRF enforcement.

### Changed
- **Server Debug Mode**:
  - Removed hardcoded `debug=True` from `app.run()`. Debug mode is now disabled by default and toggled via the `AISHIELD_DEBUG` environment variable.
- **Dashboard Top Bar (`templates/index.html`)**:
  - Added user profile section showing logged-in username and role badge.
  - Added secure one-click CSRF-protected logout button.
- **Dependencies (`requirements.txt`)**:
  - Added `pytest>=7.0` for automated testing.

---

## [Task 2: Server Traffic Monitoring & Dashboard Upgrades] - Plan & Implementation

### Upgrade Plan

1. **Server Traffic Log File Analyzer (`/api/analyze-server-log`)**:
   - **Need**: Network administrators monitoring their own web/application servers need to ingest real server logs (Nginx, Apache Combined log format, or reverse proxy access logs) rather than only synthetic NSL-KDD CSV files.
   - **Feature**: Provide a dedicated "Server Log Analyzer" tab allowing users to upload `.log` or `.txt` files from their own servers. The parser extracts timestamps, client IPs, HTTP methods, status codes, response sizes, and requested URIs.
   - **Defensive Intelligence**: Maps HTTP access log behavioral metrics to intrusion detection heuristics (e.g. 4xx error rates, URI directory traversal scans, `.env`/config probing, DoS bursts) and evaluates threat levels with the hybrid fusion engine.

2. **Persistent Alert History & Threat Feed (`/api/alerts`, `/api/alerts/clear`)**:
   - **Need**: When traffic analysis identifies attacks, security operators need persistent audit trails to review incidents, investigate repeated attacker IPs, and export reports.
   - **Feature**: Store detection alerts in an SQLite `alerts` table whenever threats are detected (from Single Record predictions, Batch CSVs, or Server Log uploads).
   - **UI**: Add an interactive "Alert History" tab with severity badges (Critical, High, Medium, Low), attack classification tags (DoS, Probe, R2L, U2R), time filters, and one-click incident dismissal.

3. **Live Threat Analytics & Visual Metric Cards**:
   - **Need**: High-level visual telemetry of traffic distributions, threat ratios, and model consensus.
   - **Feature**: Metric stat cards displaying Total Scanned Flows, Threat Ratio, Blocked Attacks, and Active Anomaly Rates.
   - **UI**: Responsive SVG-based visual distribution chart illustrating attack categories (DoS, Probe, R2L, U2R, Normal) and threat severity velocity over time without requiring heavy third-party CDN scripts.

4. **Defensive Scope Guarantee**:
   - Built exclusively for monitoring, parsing, and securing the user's *own* servers and authorized logs. No scanning, probing, or attack capabilities added.
