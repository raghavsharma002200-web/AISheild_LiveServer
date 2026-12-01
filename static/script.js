// ============================================================
// AIShield dashboard client logic
// ============================================================

function getCsrfToken() {
  const meta = document.querySelector('meta[name="csrf-token"]');
  return meta ? meta.getAttribute("content") : "";
}

const esc = (value) => String(value ?? "—").replace(/[&<>'"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;","\"":"&quot;"}[c]));

function handleAuthError(res) {
  if (res.status === 401) {
    alert("Your session has expired. Redirecting to login…");
    window.location.href = "/login?next=" + encodeURIComponent(window.location.pathname);
    return true;
  }
  return false;
}

// --- Tab switching ------------------------------------------------
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const panelId = `tab-${btn.dataset.tab}`;
    const panel = document.getElementById(panelId);
    if (panel) panel.classList.add("active");

    // Automatically fetch alerts when user clicks the alerts tab
    if (btn.dataset.tab === "alerts") {
      loadAlerts();
    }
  });
});

// --- Train Now button (lets the app be trained with no Shell access) ---
const trainBtn = document.getElementById("train-now-btn");
const trainBanner = document.getElementById("train-banner");

if (trainBtn) {
  trainBtn.addEventListener("click", async () => {
    trainBtn.disabled = true;
    trainBtn.textContent = "Training…";
    trainBanner.classList.remove("hidden", "error", "success");
    trainBanner.textContent = "Training the hybrid ensemble on a starter synthetic dataset — this takes roughly 15-30 seconds…";

    try {
      const res = await fetch("/api/train", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-CSRFToken": getCsrfToken(),
        },
        body: JSON.stringify({ n_samples: 8000 }),
      });
      if (handleAuthError(res)) return;
      const data = await res.json();

      if (!res.ok || data.error) {
        trainBanner.classList.add("error");
        trainBanner.textContent = data.error || "Training failed.";
        trainBtn.disabled = false;
        trainBtn.textContent = "⚡ Train Now";
        return;
      }

      trainBanner.classList.add("success");
      const m = data.metrics;
      trainBanner.textContent =
        `Model trained! Accuracy ${Math.round(m.accuracy * 100)}%, ` +
        `F1 ${Math.round(m.f1 * 100)}% on held-out data. Reloading…`;
      setTimeout(() => window.location.reload(), 1200);
    } catch (err) {
      console.error(err);
      trainBanner.classList.add("error");
      trainBanner.textContent = "Network error while training.";
      trainBtn.disabled = false;
      trainBtn.textContent = "⚡ Train Now";
    }
  });
}

// --- Single record: sample loading ---------------------------------
document.querySelectorAll(".chip[data-sample]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const kind = btn.dataset.sample;
    try {
      const res = await fetch(`/sample/${kind}`);
      if (handleAuthError(res)) return;
      const data = await res.json();
      if (data.error) {
        alert(data.error);
        return;
      }
      Object.entries(data).forEach(([field, value]) => {
        const el = document.getElementById(field);
        if (el) el.value = value;
      });
    } catch (err) {
      console.error(err);
      alert("Could not load sample record.");
    }
  });
});

// --- Single record: submit form -------------------------------------
const predictForm = document.getElementById("predict-form");
const resultEmpty = document.getElementById("result-empty");
const resultContent = document.getElementById("result-content");
const resultError = document.getElementById("result-error");

function pct(x) {
  return `${Math.round(x * 100)}%`;
}

function renderResult(data) {
  resultEmpty.classList.add("hidden");
  resultError.classList.add("hidden");
  resultContent.classList.remove("hidden");

  const badge = document.getElementById("verdict-badge");
  const isAttack = data.verdict === "ATTACK";
  badge.textContent = isAttack ? "🚨 ATTACK DETECTED" : "✅ NORMAL TRAFFIC";
  badge.className = "verdict-badge " + (isAttack ? "attack" : "normal");

  document.getElementById("final-score-fill").style.width = pct(data.final_score);
  document.getElementById("final-score-text").textContent = pct(data.final_score);
  document.getElementById("supervised-score-fill").style.width = pct(data.supervised_score);
  document.getElementById("supervised-score-text").textContent = pct(data.supervised_score);
  document.getElementById("anomaly-score-fill").style.width = pct(data.anomaly_score);
  document.getElementById("anomaly-score-text").textContent = pct(data.anomaly_score);

  const modelNames = ["random_forest", "xgboost", "svm", "neural_network"];
  const tbody = document.getElementById("votes-body");
  tbody.innerHTML = "";
  modelNames.forEach((name) => {
    const score = data[`${name}_score`];
    const vote = data[`${name}_vote`];
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${name.replace("_", " ")}</td>
      <td>${pct(score)}</td>
      <td class="${vote === "ATTACK" ? "attack" : "normal"}">${vote}</td>
    `;
    tbody.appendChild(tr);
  });
}

if (predictForm) {
  predictForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const formData = new FormData(predictForm);
    const payload = {};
    formData.forEach((value, key) => { payload[key] = value; });

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-CSRFToken": getCsrfToken(),
        },
        body: JSON.stringify(payload),
      });
      if (handleAuthError(res)) return;
      const data = await res.json();
      if (!res.ok || data.error) {
        resultEmpty.classList.add("hidden");
        resultContent.classList.add("hidden");
        resultError.classList.remove("hidden");
        resultError.textContent = data.error || "Prediction failed.";
        return;
      }
      renderResult(data);
    } catch (err) {
      console.error(err);
      resultError.classList.remove("hidden");
      resultError.textContent = "Network error while contacting AIShield.";
    }
  });
}

// --- Batch CSV upload -------------------------------------------------
const csvForm = document.getElementById("csv-form");
const batchSummary = document.getElementById("batch-summary");
const batchTableBody = document.querySelector("#batch-table tbody");
const batchTruncatedNote = document.getElementById("batch-truncated-note");
const batchError = document.getElementById("batch-error");

if (csvForm) {
  csvForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("csv-file");
    if (!fileInput.files.length) return;

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    batchError.classList.add("hidden");
    batchSummary.classList.add("hidden");
    batchTruncatedNote.classList.add("hidden");
    batchTableBody.innerHTML = "";

    try {
      const res = await fetch("/predict_csv", {
        method: "POST",
        headers: {
          "X-CSRFToken": getCsrfToken(),
        },
        body: formData,
      });
      if (handleAuthError(res)) return;
      const data = await res.json();
      if (!res.ok || data.error) {
        batchError.classList.remove("hidden");
        batchError.textContent = data.error || "Batch prediction failed.";
        return;
      }

      batchSummary.classList.remove("hidden");
      batchSummary.innerHTML = `
        <span>Total: <strong>${data.n_rows}</strong></span>
        <span class="n-attack">🚨 Attack: ${data.n_attack}</span>
        <span class="n-normal">✅ Normal: ${data.n_normal}</span>
      `;

      data.rows.forEach((row, i) => {
        const tr = document.createElement("tr");
        const isAttack = row.verdict === "ATTACK";
        tr.innerHTML = `
          <td>${i + 1}</td>
          <td class="${isAttack ? "attack" : "normal"}">${row.verdict}</td>
          <td>${pct(row.final_score)}</td>
          <td>${pct(row.supervised_score)}</td>
          <td>${pct(row.anomaly_score)}</td>
        `;
        batchTableBody.appendChild(tr);
      });

      if (data.truncated) {
        batchTruncatedNote.classList.remove("hidden");
        batchTruncatedNote.textContent =
          `Showing first 200 of ${data.n_rows} rows.`;
      }
    } catch (err) {
      console.error(err);
      batchError.classList.remove("hidden");
      batchError.textContent = "Network error while uploading CSV.";
    }
  });
}


// --- Website Security Analyzer -------------------------------------
const websiteForm = document.getElementById("website-form");
if (websiteForm) {
  websiteForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("website-url");
    const btn = document.getElementById("website-analyze-btn");
    const error = document.getElementById("website-error");
    const result = document.getElementById("website-result");
    error.classList.add("hidden");
    result.classList.add("hidden");
    btn.disabled = true;
    btn.textContent = "Analyzing…";

    const esc = (value) => String(value ?? "—").replace(/[&<>'"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;","\"":"&quot;"}[c]));
    const fmtMs = (n) => n == null ? "—" : `${Number(n).toFixed(0)} ms`;

    try {
      const res = await fetch("/api/website-analyze", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-CSRFToken": getCsrfToken(),
        },
        body: JSON.stringify({ url: input.value })
      });
      if (handleAuthError(res)) return;
      const data = await res.json();
      if (!res.ok || data.error) {
        error.classList.remove("hidden");
        error.textContent = data.error || "Website analysis failed.";
        return;
      }

      document.getElementById("website-domain").textContent = data.domain;
      document.getElementById("website-reachability").textContent = data.reachable ? "● ONLINE" : "● UNREACHABLE";
      document.getElementById("website-reachability").className = "analysis-pill " + (data.reachable ? "good" : "bad");
      document.getElementById("website-status-code").textContent = `HTTP ${data.status_code}`;
      document.getElementById("website-https").textContent = data.security.https ? "HTTPS ENABLED" : "HTTP ONLY";
      document.getElementById("website-https").className = "analysis-pill " + (data.security.https ? "good" : "warn");

      document.getElementById("metric-response-time").textContent = fmtMs(data.response_time_ms);
      document.getElementById("metric-status").textContent = `${data.status_code} ${data.status_text || ""}`.trim();
      document.getElementById("metric-header-coverage").textContent = `${data.security.header_coverage.present}/${data.security.header_coverage.total}`;
      document.getElementById("metric-redirects").textContent = String((data.redirects || []).length);

      const tls = data.tls || {};
      document.getElementById("detail-tls-version").textContent = tls.valid ? (tls.tls_version || "—") : "Not available";
      document.getElementById("detail-cipher").textContent = tls.valid ? (tls.cipher || "—") : "—";
      document.getElementById("detail-tls-expiry").textContent = tls.expires ? new Date(tls.expires).toLocaleDateString() : "—";
      document.getElementById("detail-tls-days").textContent = tls.days_until_expiry == null ? "—" : `${tls.days_until_expiry} days`;
      document.getElementById("detail-final-url").textContent = data.final_url || "—";
      document.getElementById("detail-ips").textContent = (data.ip_addresses || []).join(", ") || "—";
      document.getElementById("detail-content-type").textContent = data.content_type || "—";
      document.getElementById("detail-server").textContent = data.server || "Not disclosed";

      const headerList = document.getElementById("security-header-list");
      headerList.innerHTML = (data.security.headers || []).map(item => `
        <div class="security-check ${item.present ? "present" : "missing"}">
          <span>${item.present ? "✓" : "!"}</span><strong>${esc(item.name)}</strong>
          <em>${item.present ? "Observed" : "Not observed"}</em>
        </div>`).join("");

      const cookieList = document.getElementById("cookie-list");
      const cookies = data.security.cookies || [];
      cookieList.innerHTML = cookies.length ? cookies.map(c => `
        <div class="cookie-row"><strong>${esc(c.name)}</strong><span>Secure: ${c.secure ? "✓" : "✗"}</span><span>HttpOnly: ${c.http_only ? "✓" : "✗"}</span><span>SameSite: ${c.same_site ? "✓" : "✗"}</span></div>`).join("") : `<div class="hint">No Set-Cookie headers were observed in the final response.</div>`;

      document.getElementById("website-observations").innerHTML = (data.observations || []).map(x => `<li>${esc(x)}</li>`).join("");
      document.getElementById("website-note").textContent = data.note || "";
      result.classList.remove("hidden");
    } catch (err) {
      console.error(err);
      error.classList.remove("hidden");
      error.textContent = "Network error while contacting AIShield.";
    } finally {
      btn.disabled = false;
      btn.textContent = "Analyze Website";
    }
  });
}


// ============================================================
// Server Traffic Log Analyzer
// ============================================================
const logForm = document.getElementById("log-form");
const logResults = document.getElementById("log-results");
const logError = document.getElementById("log-error");
const logAnalyzeBtn = document.getElementById("log-analyze-btn");

if (logForm) {
  logForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("log-file");
    if (!fileInput.files.length) return;

    logError.classList.add("hidden");
    logResults.classList.add("hidden");
    logAnalyzeBtn.disabled = true;
    logAnalyzeBtn.textContent = "Ingesting & Analyzing Log…";

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    try {
      const res = await fetch("/api/analyze-server-log", {
        method: "POST",
        headers: { "X-CSRFToken": getCsrfToken() },
        body: formData,
      });

      if (handleAuthError(res)) return;
      const data = await res.json();

      if (!res.ok || data.error) {
        logError.classList.remove("hidden");
        logError.textContent = data.error || "Log analysis failed.";
        return;
      }

      // Populate Metric Cards
      document.getElementById("log-metric-lines").textContent = data.total_lines.toLocaleString();
      document.getElementById("log-metric-requests").textContent = data.parsed_requests.toLocaleString();
      document.getElementById("log-metric-ips").textContent = data.unique_ips.toLocaleString();
      document.getElementById("log-metric-threats").textContent = data.threat_ips_count.toLocaleString();

      // Populate Recommendations
      const recList = document.getElementById("log-recommendations");
      recList.innerHTML = (data.recommendations || []).map(r => `<li>${esc(r)}</li>`).join("");

      // Populate Top Threat IPs Table
      const ipsTbody = document.querySelector("#log-ips-table tbody");
      ipsTbody.innerHTML = "";
      (data.ip_threat_summary || []).forEach(item => {
        const tr = document.createElement("tr");
        const sevClass = item.threat_level.toLowerCase();
        tr.innerHTML = `
          <td><strong>${esc(item.ip)}</strong></td>
          <td>${item.requests}</td>
          <td>${item.errors_4xx}</td>
          <td><span class="badge-severity badge-${sevClass}">${item.threat_level}</span></td>
          <td>${item.reasons.length ? item.reasons.map(r => `<span class="chip" style="font-size: 11px; padding: 2px 6px;">${esc(r)}</span>`).join(" ") : "Normal baseline traffic"}</td>
        `;
        ipsTbody.appendChild(tr);
      });

      // Populate Detected Incidents Table
      const incTbody = document.querySelector("#log-incidents-table tbody");
      incTbody.innerHTML = "";
      if (data.incidents && data.incidents.length) {
        data.incidents.forEach(inc => {
          const tr = document.createElement("tr");
          const sevClass = (inc.severity || "medium").toLowerCase();
          tr.innerHTML = `
            <td>#${inc.line_number}</td>
            <td style="color: var(--muted); font-size: 11px;">${esc(inc.timestamp)}</td>
            <td><code>${esc(inc.ip)}</code></td>
            <td style="max-width: 260px; overflow-wrap: anywhere;"><strong>${esc(inc.method)}</strong> ${esc(inc.path)}</td>
            <td>${inc.status}</td>
            <td><span class="chip ${inc.attack_category.toLowerCase()}">${inc.attack_category.toUpperCase()}</span></td>
            <td><span class="badge-severity badge-${sevClass}">${inc.severity}</span></td>
            <td>${esc(inc.description)}</td>
          `;
          incTbody.appendChild(tr);
        });
      } else {
        incTbody.innerHTML = `<tr><td colspan="8" style="text-align: center; color: var(--muted); padding: 18px;">No critical intrusion signatures flagged in this log sample.</td></tr>`;
      }

      // Populate Top Paths Table
      const pathsTbody = document.querySelector("#log-paths-table tbody");
      pathsTbody.innerHTML = "";
      (data.top_paths || []).forEach(item => {
        const tr = document.createElement("tr");
        const statusStr = Object.entries(item.status_summary || {}).map(([s, c]) => `${s}: ${c}`).join(", ");
        tr.innerHTML = `
          <td><code>${esc(item.path)}</code></td>
          <td><strong>${item.count}</strong></td>
          <td style="color: var(--muted);">${statusStr || "—"}</td>
        `;
        pathsTbody.appendChild(tr);
      });

      logResults.classList.remove("hidden");

      // Refresh alert history in background
      loadAlerts();
    } catch (err) {
      console.error(err);
      logError.classList.remove("hidden");
      logError.textContent = "Network error while uploading server log.";
    } finally {
      logAnalyzeBtn.disabled = false;
      logAnalyzeBtn.textContent = "🚀 Ingest & Analyze Server Log";
    }
  });
}


// ============================================================
// Alert History & Threat Feed
// ============================================================
let activeSeverityFilter = "all";
let activeCategoryFilter = "all";
let cachedAlerts = [];

async function loadAlerts(category = activeCategoryFilter, severity = activeSeverityFilter) {
  const loading = document.getElementById("alerts-loading");
  const empty = document.getElementById("alerts-empty");
  const tbody = document.getElementById("alerts-tbody");
  if (!tbody) return;

  if (loading) loading.classList.remove("hidden");

  try {
    const params = new URLSearchParams({ limit: 100 });
    if (category && category !== "all") params.append("category", category);
    if (severity && severity !== "all") params.append("severity", severity);

    const res = await fetch(`/api/alerts?${params.toString()}`);
    if (handleAuthError(res)) return;
    const data = await res.json();

    cachedAlerts = data.alerts || [];

    // Update Telemetry Header
    if (data.stats) {
      const totalEl = document.getElementById("telemetry-total-alerts");
      const critEl = document.getElementById("telemetry-critical-alerts");
      if (totalEl) totalEl.textContent = Number(data.stats.total_alerts || 0).toLocaleString();
      if (critEl) {
        const critCount = data.stats.by_severity?.CRITICAL || 0;
        critEl.textContent = critCount;
        critEl.className = `telemetry-value ${critCount > 0 ? "bad" : "good"}`;
      }
      renderCategoryChart(data.stats.by_category || {}, data.stats.total_alerts || 0);
    }

    tbody.innerHTML = "";
    if (!cachedAlerts.length) {
      if (empty) empty.classList.remove("hidden");
    } else {
      if (empty) empty.classList.add("hidden");
      cachedAlerts.forEach(alert => {
        const tr = document.createElement("tr");
        const sevClass = (alert.severity || "medium").toLowerCase();
        const catClass = (alert.attack_category || "dos").toLowerCase();
        tr.innerHTML = `
          <td>#${alert.id}</td>
          <td style="color: var(--muted); font-size: 11px;">${esc(alert.timestamp)}</td>
          <td><span style="color: var(--muted);">${esc(alert.source)}</span></td>
          <td><code>${esc(alert.client_ip || "N/A")}</code></td>
          <td><span class="chip ${catClass}">${esc(alert.attack_category.toUpperCase())}</span></td>
          <td><span class="badge-severity badge-${sevClass}">${esc(alert.severity)}</span></td>
          <td><strong>${Math.round(alert.score * 100)}%</strong></td>
          <td style="color: #cbd5e1; font-size: 12px;">${esc(alert.details || "—")}</td>
        `;
        tbody.appendChild(tr);
      });
    }
  } catch (err) {
    console.error("Failed to load alerts:", err);
  } finally {
    if (loading) loading.classList.add("hidden");
  }
}

function renderCategoryChart(byCategory, total) {
  const container = document.getElementById("chart-bars");
  if (!container) return;

  const categories = Object.keys(byCategory);
  if (!categories.length || total === 0) {
    container.innerHTML = `<div class="hint">No attack patterns recorded yet to chart.</div>`;
    return;
  }

  container.innerHTML = categories.map(cat => {
    const count = byCategory[cat];
    const pctVal = Math.round((count / total) * 100);
    const catClass = cat.toLowerCase();
    return `
      <div class="chart-bar-row">
        <span class="category-name">${esc(cat)}</span>
        <div class="chart-bar-track">
          <div class="chart-bar-fill ${catClass}" style="width: ${pctVal}%"></div>
        </div>
        <span class="category-val">${count} (${pctVal}%)</span>
      </div>
    `;
  }).join("");
}

// Severity Filter Chips
document.querySelectorAll("button[data-filter-sev]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("button[data-filter-sev]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeSeverityFilter = btn.dataset.filterSev;
    loadAlerts(activeCategoryFilter, activeSeverityFilter);
  });
});

// Category Filter Chips
document.querySelectorAll("button[data-filter-cat]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("button[data-filter-cat]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeCategoryFilter = btn.dataset.filterCat;
    loadAlerts(activeCategoryFilter, activeSeverityFilter);
  });
});

// Export JSON button
const exportBtn = document.getElementById("export-alerts-btn");
if (exportBtn) {
  exportBtn.addEventListener("click", () => {
    if (!cachedAlerts.length) {
      alert("No alert records available to export.");
      return;
    }
    const blob = new Blob([JSON.stringify(cachedAlerts, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `aishield_security_incidents_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });
}

// Clear History button (Admin only)
const clearBtn = document.getElementById("clear-alerts-btn");
if (clearBtn) {
  clearBtn.addEventListener("click", async () => {
    if (!confirm("Are you sure you want to permanently clear all persistent security alerts?")) return;

    clearBtn.disabled = true;
    try {
      const res = await fetch("/api/alerts/clear", {
        method: "POST",
        headers: { "X-CSRFToken": getCsrfToken() },
      });
      if (handleAuthError(res)) return;
      const data = await res.json();
      if (!res.ok || data.error) {
        alert(data.error || "Failed to clear alerts.");
        return;
      }
      loadAlerts();
    } catch (err) {
      console.error(err);
      alert("Network error while clearing alerts.");
    } finally {
      clearBtn.disabled = false;
    }
  });
}

