// ============================================================
// AIShield dashboard client logic
// ============================================================

// --- Tab switching ------------------------------------------------
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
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
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ n_samples: 8000 }),
      });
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
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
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
      const res = await fetch("/predict_csv", { method: "POST", body: formData });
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
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: input.value })
      });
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
