# 🛡️ AIShield: Hybrid ML-Based Network Intrusion Detection System

A Flask web dashboard around a hybrid ML pipeline that classifies network traffic as
**✅ Normal** or **🚨 Attack**, combining four supervised classifiers with an
unsupervised anomaly detector.

```
Network Traffic → Preprocessing → Feature Selection → ML Models → Hybrid Fusion → Alert
```

## Why "Hybrid"?

1. **Supervised ensemble** (soft-voting): Random Forest + XGBoost + SVM + Neural Network —
   trained to recognize known attack signatures (DoS, Probe/Port-Scan, R2L/Brute-Force, U2R).
2. **Unsupervised anomaly layer**: Isolation Forest, trained only on normal traffic — flags
   traffic that statistically "looks weird" even if no supervised model has seen that exact
   attack pattern before.
3. **Fusion**: `final_score = α · supervised_score + (1 − α) · anomaly_score`, thresholded into
   a final verdict. This is what gives AIShield better robustness than any single model alone.

## Project Structure

```
AIShield/
├── app.py                # Flask web app (dashboard + JSON endpoints, incl. /api/train)
├── train_model.py        # CLI + run_training(): loads/generates data, trains the ensemble, saves to models/
├── predict.py            # Loads trained pipeline; used by app.py AND as a standalone batch-scoring CLI
├── utils.py              # Shared core: data loading/synthesis, preprocessing, all 5 models, fusion logic
├── requirements.txt
├── .replit                # Replit run command + port mapping + deployment (gunicorn) config
├── run.sh                 # Replit's Run button executes this: pip install, then start the app
├── models/               # Trained model artifacts land here after training (.joblib files)
├── dataset/              # Put NSL-KDD / CIC-IDS2017 / UNSW-NB15 files here (or let it auto-generate synthetic data)
├── templates/
│   └── index.html        # Dashboard UI (single-record form + CSV batch upload + Train Now button)
├── static/
│   ├── style.css         # Dark cybersecurity dashboard theme
│   └── script.js         # Form submission, sample loading, CSV upload, training -- all via fetch()
└── README.md
```

> **Why is there a `utils.py` even though it wasn't in the requested layout?**
> `train_model.py` (which builds the models) and `predict.py` / `app.py` (which load and use
> them) need to share the *exact same* class definitions — that's a hard requirement of
> Python's `joblib`/pickle serialization, not a style choice. Keeping one shared module avoids
> duplicating hundreds of lines of preprocessing/model code between the two scripts.

## 🔐 Environment Variables & Security Configuration

AIShield enforces authentication across all dashboard routes and APIs. Before launching the server for the first time, configure the administrator credentials and security secret key:

| Variable | Required | Default | Description |
|---|---|---|---|
| `ADMIN_USERNAME` | **Yes (1st run)** | — | Username for initial administrator account provisioning. |
| `ADMIN_PASSWORD` | **Yes (1st run)** | — | Secure password for administrator account (stored hashed). |
| `SECRET_KEY` | Recommended | Random ephemeral | Cryptographic key used to sign session cookies. |
| `AISHIELD_DEBUG` | Optional | `false` | Set to `true` to enable Flask debug mode (off by default). |
| `AISHIELD_DB_PATH`| Optional | `aishield.db` | File path to SQLite database for users and alert audits. |
| `GOOGLE_CLIENT_ID` | Optional (Google Login) | — | Google Cloud OAuth 2.0 Client ID for "Continue with Google". |
| `GOOGLE_CLIENT_SECRET` | Optional (Google Login) | — | Google Cloud OAuth 2.0 Client Secret. |
| `GOOGLE_REDIRECT_URI` | Optional | Auto-detected | Explicit callback URL (e.g. `http://127.0.0.1:8080/auth/google/callback`). |
| `ADMIN_EMAIL` | Optional | — | Google email address automatically promoted to `admin` upon Google login. |
| `PORT` | Optional | `8080` | Port for Flask web server. |

### First-Time Login Steps

1. **Set Environment Variables**:

   - **Windows PowerShell**:
     ```powershell
     $env:ADMIN_USERNAME="admin"
     $env:ADMIN_PASSWORD="YourStrongPassword123!"
     $env:SECRET_KEY="generate-a-strong-32-byte-hex-string"
     ```

   - **Linux / macOS / Bash**:
     ```bash
     export ADMIN_USERNAME="admin"
     export ADMIN_PASSWORD="YourStrongPassword123!"
     export SECRET_KEY="generate-a-strong-32-byte-hex-string"
     ```

   - **Replit**:
     Go to **Tools → Secrets** and add `ADMIN_USERNAME`, `ADMIN_PASSWORD`, and `SECRET_KEY`.

2. **Start AIShield**:
   ```bash
   python app.py
   ```
   On first startup, AIShield automatically provisions the administrator account in SQLite (`aishield.db`) using cryptographic password hashing (`werkzeug.security`).

3. **Log In to Dashboard**:
   - Navigate to `http://127.0.0.1:8080/login`
   - Click **Continue with Google** (if Google OAuth is configured below), **Sign Up** for a standard user account, or enter your `ADMIN_USERNAME` and `ADMIN_PASSWORD`.
   - Once authenticated, you will be redirected to the secure operations dashboard.

### Google OAuth 2.0 Setup ("Continue with Google")

1. Open [Google Cloud Console](https://console.cloud.google.com/apis/credentials), create/select a project, and configure the **OAuth consent screen**.
2. Click **Create Credentials → OAuth client ID** and choose **Web application**.
3. Under **Authorized redirect URIs**, add:
   - `http://127.0.0.1:8080/auth/google/callback`
   - `http://localhost:8080/auth/google/callback`
   - *(If hosted on Replit/domain, also add `https://<your-domain>/auth/google/callback`.)*
4. Copy the generated Client ID and Client Secret into your `.env` file (or Replit **Secrets**):
   ```env
   GOOGLE_CLIENT_ID=your-client-id.apps.googleusercontent.com
   GOOGLE_CLIENT_SECRET=your-client-secret
   ```
   *(Optional: set `ADMIN_EMAIL=you@gmail.com` if you want your Google account to automatically receive `admin` privileges.)*

---

## 🛡️ Security Architecture & Protections

- **Mandatory Authentication**: No unauthenticated user can view the dashboard or call any prediction/training APIs. Unauthenticated page requests redirect to `/login?next=...` (with local URL validation preventing open-redirect attacks). Unauthenticated API requests return `401 Unauthorized` JSON.
- **Role-Based Authorization**: Model retraining (`/api/train`) and clearing alert audit history (`/api/alerts/clear`) are restricted strictly to `admin` accounts (non-admin accounts receive `403 Forbidden`).
- **Cryptographic Password Storage**: Passwords are never stored in plain text. Hashed with Werkzeug using standard one-way derivation (`scrypt` / `pbkdf2:sha256`).
- **Login Rate Limiting**: Client IPs are locked out for 5 minutes after 5 failed authentication attempts within a 5-minute window. A uniform error message (`Invalid username or password`) is always returned to prevent username enumeration.
- **CSRF Defense**: Session-bound cryptographic CSRF tokens are enforced on all mutating HTTP requests (`POST`, `PUT`, `DELETE`). The token is embedded in forms and attached via `X-CSRFToken` in asynchronous `fetch()` calls.
- **Session Expiration**: Secure cookie flags (`HttpOnly=True`, `SameSite=Lax`) with an automated **30-minute inactivity timeout**.
- **Safe Public Health Check**: `/health` remains publicly accessible for uptime monitors and load balancers, returning only high-level status (`status` and `model_trained`) without exposing credentials or internal state.

---

## 🚀 Run on Replit

1. Create a new Replit and import/upload this project (or paste in the files).
2. Set `ADMIN_USERNAME` and `ADMIN_PASSWORD` under **Secrets**.
3. Click **Run**. `run.sh` installs `requirements.txt` and starts `app.py` on
   `0.0.0.0:$PORT` (mapped to port 8080 → 80 in `.replit`), so the webview opens
   automatically once it boots.
4. Log in at `/login` with your configured credentials.
5. If no model exists yet, click **⚡ Train Now** in the top bar (admin only) to train the hybrid ensemble directly from the browser.

---

## Quick Start (local / any host)

```bash
pip install -r requirements.txt

# 1. Train the hybrid ensemble (auto-generates a synthetic dataset if dataset/ is empty):
python train_model.py

# 2. Launch the web dashboard:
python app.py
# -> open http://127.0.0.1:8080/login

# 3. (Optional) Run the automated security and monitoring test suite:
python -m pytest tests/ -v
```

## Using the Dashboard

- **Single Record tab**: fill in the 41 traffic features (grouped into Basic Connection,
  Content, Time-based Traffic, and Host-based Traffic features), or click a **Load sample**
  chip (Normal / DoS / Probe / R2L / U2R) to auto-fill a realistic example, then hit
  **Analyze Traffic**. You'll see the final fused verdict, the supervised-vs-anomaly score
  breakdown, and each individual model's vote.
- **Batch (CSV Upload) tab**: upload a CSV with the same raw feature columns (a `label`
  column, if present, is ignored) to score many records at once.
- **Server Log Analyzer tab**: upload web server access logs (`.log`, `.txt`, `.csv`) from
  Nginx, Apache, or reverse proxies on your own servers. Detects live directory scanning,
  `.env`/`.git` probing, SQL injection patterns, and traffic bursts with defensive mitigation guidance.
- **Alert History & Feed tab**: persistent audit log of all detected intrusion attempts.
  Filter by severity (Critical, High, Medium, Low) or attack category (DoS, Probe, R2L, U2R),
  view visual distribution charts, and export incidents as JSON reports.
- **Website Traffic tab**: defensive HTTP/TLS/header analysis for public websites.

---

## API Endpoints

All endpoints except `/health` and `/login` require active session authentication.

| Method | Route | Auth / Role | Body / Param | Response |
|---|---|---|---|---|
| `GET`  | `/login` | Public | `?next=<url>` | HTML login page |
| `POST` | `/login` | Public (Rate-Limited) | Form: `username`, `password`, `csrf_token` | 302 Redirect to dashboard / next URL |
| `POST` | `/logout` | Authenticated | `csrf_token` | 302 Redirect to `/login` |
| `GET`  | `/` | Authenticated | — | HTML security dashboard |
| `GET`  | `/health` | Public | — | `{"status": "ok", "model_trained": true/false}` |
| `POST` | `/predict` | Authenticated | JSON: `{"duration": 0, "protocol_type": "tcp", ...}` | JSON verdict + scores |
| `POST` | `/predict_csv` | Authenticated | Multipart form: `file` = CSV | JSON summary + row-level predictions |
| `GET`  | `/sample/<kind>` | Authenticated | — (`kind` ∈ normal/dos/probe/r2l/u2r) | JSON sample record |
| `POST` | `/api/train` | **Admin Only** | JSON: `{"n_samples": 8000}` | Trains hybrid ensemble; returns hold-out metrics |
| `POST` | `/api/analyze-server-log`| Authenticated | Multipart form: `file` = Log file | JSON server log threat analytics |
| `GET`  | `/api/alerts` | Authenticated | `?limit=100&category=&severity=` | JSON persistent alert history |
| `POST` | `/api/alerts/clear` | **Admin Only** | `csrf_token` | JSON confirmation of alert purge |
| `POST` | `/api/website-analyze` | Authenticated | JSON: `{"url": "https://example.com"}` | Defensive HTTP/TLS/header analysis |

Example with `curl`:
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"duration": 0, "protocol_type": "tcp", "service": "private", "flag": "S0",
       "src_bytes": 0, "dst_bytes": 0, "count": 400, "srv_count": 400,
       "serror_rate": 0.95, "same_srv_rate": 0.99}'
```
(Any fields you omit default to `0` / the first category option — see `utils.NSL_KDD_COLUMNS`.)

## Detected Attack Categories

- **DoS/DDoS** — e.g. neptune, smurf, back, teardrop, land
- **Probe / Port Scanning** — e.g. satan, ipsweep, nmap, portsweep
- **R2L (Remote-to-Local) / Brute Force** — e.g. guess_passwd, ftp_write, warezclient
- **U2R (User-to-Root) / Privilege escalation / Botnet-style** — e.g. buffer_overflow, rootkit, perl

## Notes on `xgboost`

If `xgboost` isn't installed, `utils.py` automatically falls back to scikit-learn's
`GradientBoostingClassifier` so training never breaks — install `xgboost`
(already in `requirements.txt`) for the real, faster, higher-accuracy version.

## Production Notes

- `app.py` runs Flask's built-in dev server (`debug=True`) — fine for local testing, but for
  real deployment run it behind a WSGI server instead, e.g.:
  ```bash
  gunicorn -w 4 -b 0.0.0.0:8000 app:app
  ```
- Retraining is CLI-only by design (`train_model.py`) rather than a web route — training can
  take a while and shouldn't block a web request or be triggerable by an unauthenticated user.

## Extending AIShield

- **New model**: add a class with `.fit()` / `.predict_proba()` in `utils.py`, register it in
  `HybridEnsemble.supervised_models` and give it a weight in `CONFIG["hybrid_fusion"]["weights"]`.
- **New dataset**: add a loader function in `utils.py` following the existing
  `_load_nsl_kdd` / `_load_unsw_nb15` pattern — everything downstream is dataset-agnostic.
- **Real packet capture**: replace the CSV/manual-form input path with a live feature
  extractor (e.g. built on `scapy` or `CICFlowMeter`) that calls `predict.predict_single()`
  per flow — the ML pipeline itself needs no changes.


## Website Security Analyzer
The dashboard includes a **Website Traffic** tab. Enter a public domain or URL and AIShield queries Similarweb from the Flask backend for estimated monthly visits, page views, pages per visit, and average visit duration.

Set the API key as an environment variable (do not put it in HTML/JavaScript):
- Windows PowerShell: `$env:SIMILARWEB_API_KEY="YOUR_KEY"`
- Replit: add `SIMILARWEB_API_KEY` under Secrets

The free HTTP/TLS/security-header analysis provides estimated website traffic metrics; a URL alone cannot expose another site's private/live visitor logs.
