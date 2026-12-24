const state = {
  models: [],
  lastGenerated: null,
  lastSourceData: null,
};

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  setTimeout(() => el.classList.add("hidden"), 3500);
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const ct = res.headers.get("content-type") || "";
  const data = ct.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof data === "object" ? JSON.stringify(data.detail || data) : data;
    throw new Error(detail);
  }
  return data;
}

// Tab switching
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

async function refreshModels() {
  try {
    const res = await api("/api/v1/models");
    state.models = res.models || [];
    renderModelsList();
    populateModelSelects();
  } catch (e) {
    toast("Failed to list models: " + e.message);
  }
}

function renderModelsList() {
  const container = document.getElementById("models-list");
  if (!state.models.length) {
    container.innerHTML = '<p class="muted">No models yet. Click <strong>Load Demo Model</strong> or create/learn one.</p>';
    return;
  }
  container.innerHTML = state.models
    .map(
      (m) => `
    <div class="model-item">
      <div>
        <strong>${m.model_id}</strong> <span class="muted">v${m.latest_revision} · ${m.mode} · digest ${m.model_digest}</span>
        <div class="muted">Entities: ${m.entities.join(", ")} ${m.privacy_profile ? "· privacy: " + m.privacy_profile : ""}</div>
      </div>
      <div class="row" style="margin-top:0">
        <button class="btn small" onclick="quickInspect('${m.model_id}')">Inspect</button>
        <button class="btn small secondary" onclick="deleteModel('${m.model_id}')">Delete</button>
      </div>
    </div>`
    )
    .join("");
}

function populateModelSelects() {
  const selects = ["inspect-model-select", "gen-model-select", "eval-model-select"];
  selects.forEach((id) => {
    const el = document.getElementById(id);
    const prev = el.value;
    el.innerHTML = state.models.map((m) => `<option value="${m.model_id}">${m.model_id} (v${m.latest_revision})</option>`).join("");
    if (prev && state.models.some((m) => m.model_id === prev)) el.value = prev;
  });
  updateGenEntities();
}

function updateGenEntities() {
  const mid = document.getElementById("gen-model-select").value;
  const m = state.models.find((x) => x.model_id === mid);
  const el = document.getElementById("gen-entity-select");
  el.innerHTML = m ? m.entities.map((e) => `<option value="${e}">${e}</option>`).join("") : "";
}
document.getElementById("gen-model-select").addEventListener("change", updateGenEntities);

window.quickInspect = async function (modelId) {
  document.getElementById("inspect-model-select").value = modelId;
  document.querySelector('.tab[data-tab="inspect"]').click();
  await inspectModel(modelId);
};

window.deleteModel = async function (modelId) {
  try {
    await api(`/api/v1/models/${modelId}`, { method: "DELETE" });
    toast(`Deleted ${modelId}`);
    await refreshModels();
  } catch (e) {
    toast("Delete failed: " + e.message);
  }
};

document.getElementById("btn-refresh-models").addEventListener("click", refreshModels);

document.getElementById("btn-demo").addEventListener("click", async () => {
  try {
    const res = await api("/api/v1/demo/bootstrap", { method: "POST" });
    state.lastSourceData = res.sample_source_data;
    toast("Loaded demo model 'employee_management' + sample source dataset");
    await refreshModels();
  } catch (e) {
    toast("Demo load failed: " + e.message);
  }
});

const STARTER_TOML = `version = "1.0"
model_id = "custom_users"
description = "Minimal designed model with Gaussian Copula and constraints"

[entities.users]
count = 50
constraints = ["age >= 18", "spend >= 0"]

[entities.users.fields.id]
type = "integer"
primary_key = true

[entities.users.fields.full_name]
type = "string"
generator = "full_name"
pii = true

[entities.users.fields.email]
type = "string"
generator = "email"
pii = true

[entities.users.fields.tier]
type = "categorical"

[entities.users.fields.tier.distribution]
kind = "categorical"
categories = ["Free", "Pro", "Enterprise"]
probabilities = [0.5, 0.35, 0.15]

[entities.users.fields.age]
type = "integer"
min = 18
max = 70

[entities.users.fields.age.distribution]
kind = "normal"
mean = 34
std = 9
min = 18
max = 70

[entities.users.fields.spend]
type = "float"
min = 0
max = 5000
decimals = 2

[entities.users.fields.spend.distribution]
kind = "exponential"
rate = 0.004
loc = 10
min = 0
max = 5000

[[entities.users.dependencies]]
type = "gaussian_copula"
fields = ["age", "spend"]
correlation_matrix = [[1.0, 0.55], [0.55, 1.0]]
`;

document.getElementById("btn-load-template").addEventListener("click", () => {
  document.getElementById("design-text").value = STARTER_TOML;
});

document.getElementById("btn-design-save").addEventListener("click", async () => {
  const text = document.getElementById("design-text").value.trim();
  if (!text) return toast("Paste TOML or JSON first");
  const body = text.startsWith("{") ? { json_text: text } : { toml_text: text };
  try {
    const res = await api("/api/v1/models/design", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    toast(`Saved ${res.model.model_id} v${res.model.revision}`);
    await refreshModels();
  } catch (e) {
    toast("Design error: " + e.message);
  }
});

document.getElementById("btn-import-model").addEventListener("click", async () => {
  const content = document.getElementById("design-text").value.trim();
  if (!content) return toast("Paste exported .caligo.toml or .caligo.json content first");
  try {
    const res = await api("/api/v1/models/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content }),
    });
    toast(`Imported ${res.model.model_id} v${res.model.revision}`);
    await refreshModels();
  } catch (e) {
    toast("Import error: " + e.message);
  }
});

// Learn tab
document.getElementById("btn-learn-sample").addEventListener("click", async () => {
  try {
    const res = await api("/api/v1/demo/bootstrap", { method: "POST" });
    state.lastSourceData = res.sample_source_data;
    document.getElementById("learn-format").value = "json";
    document.getElementById("learn-data").value = JSON.stringify(res.sample_source_data, null, 2);
    toast("Filled sample multi-table source dataset (departments + employees)");
  } catch (e) {
    toast("Failed: " + e.message);
  }
});

document.getElementById("btn-learn-run").addEventListener("click", async () => {
  const model_id = document.getElementById("learn-model-id").value.trim();
  const entity_name = document.getElementById("learn-entity").value.trim();
  const format = document.getElementById("learn-format").value;
  const privacy_profile = document.getElementById("learn-profile").value;
  const raw = document.getElementById("learn-data").value.trim();
  if (!raw) return toast("Paste CSV or JSON data first");

  const payload = { model_id, entity_name, format, privacy_profile };
  if (format === "csv") {
    payload.csv_text = raw;
  } else {
    try {
      payload.data = JSON.parse(raw);
      state.lastSourceData = Array.isArray(payload.data) ? { [entity_name]: payload.data } : payload.data;
    } catch (e) {
      return toast("Invalid JSON: " + e.message);
    }
  }
  try {
    const res = await api("/api/v1/models/learn", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const out = document.getElementById("learn-output");
    out.textContent = JSON.stringify(res, null, 2);
    out.classList.remove("hidden");
    toast(`Learned ${res.model.model_id} v${res.model.revision} (${res.model.metadata.fit_summary.fit_time_ms} ms)`);
    await refreshModels();
  } catch (e) {
    toast("Learn failed: " + e.message);
  }
});

// Inspector tab
async function inspectModel(modelId) {
  if (!modelId) return;
  try {
    const res = await api(`/api/v1/models/${modelId}`);
    const m = res.model;
    const audit = res.audit;
    let html = `<p><strong>${m.model_id}</strong> v${m.revision} · Mode: <code>${m.metadata.mode}</code> · Digest: <code>${m.model_digest}</code> · Sanitizer: <span class="pill ${audit.passed ? "PASS" : "FAIL"}">${audit.passed ? "PASS" : "FAIL"}</span></p>`;

    for (const [ename, ent] of Object.entries(m.entities)) {
      html += `<h3>Entity: ${ename} (default count: ${ent.count})</h3>`;
      html += `<table><thead><tr><th>Field</th><th>Type</th><th>Distribution / Generator / Ref</th><th>Flags</th></tr></thead><tbody>`;
      for (const [fname, fs] of Object.entries(ent.fields)) {
        let specStr = fs.generator ? `generator: ${fs.generator}` : fs.reference ? `ref: ${fs.reference}` : fs.distribution ? fs.distribution.kind : fs.type;
        if (fs.distribution && fs.distribution.kind === "histogram") {
          specStr += ` (${fs.distribution.probabilities.length} bins)`;
        }
        const flags = [fs.primary_key ? "PK" : "", fs.pii ? "PII" : "", fs.nullable ? `null:${fs.null_rate}` : ""].filter(Boolean).join(", ");
        html += `<tr><td><code>${fname}</code></td><td>${fs.type}</td><td>${specStr}</td><td>${flags}</td></tr>`;
      }
      html += `</tbody></table>`;

      if (ent.dependencies && ent.dependencies.length) {
        html += `<h3>Relationships (${ent.dependencies.length})</h3>`;
        for (const dep of ent.dependencies) {
          if (dep.type === "gaussian_copula") {
            html += `<p class="muted">Gaussian Copula: ${dep.fields.join(", ")}</p><table class="heatmap"><thead><tr><th></th>${dep.fields.map((f) => `<th>${f}</th>`).join("")}</tr></thead><tbody>`;
            dep.correlation_matrix.forEach((row, i) => {
              html += `<tr><th>${dep.fields[i]}</th>${row.map((v) => {
                const alpha = Math.min(0.85, Math.abs(v) * 0.7);
                const bg = v >= 0 ? `rgba(37,99,235,${alpha})` : `rgba(220,38,38,${alpha})`;
                return `<td style="background:${bg};color:${alpha > 0.4 ? "#fff" : "#111"}">${v.toFixed(2)}</td>`;
              }).join("")}</tr>`;
            });
            html += `</tbody></table>`;
          } else if (dep.type === "cpt") {
            html += `<p class="muted">CPT (Discrete-on-Discrete): <code>${dep.parents.join(",")} &rarr; ${dep.target}</code></p><pre class="code-out">${JSON.stringify(dep.table, null, 2)}</pre>`;
          } else if (dep.type === "conditional_distribution") {
            html += `<p class="muted">Conditional Distribution (Mixed): <code>${dep.parent} &rarr; ${dep.target}</code> (${Object.keys(dep.distributions).join(", ")})</p>`;
          }
        }
      }
      if (ent.constraints && ent.constraints.length) {
        html += `<p class="muted">Hard Constraints: <code>${ent.constraints.join(" ; ")}</code></p>`;
      }
    }
    document.getElementById("inspect-body").innerHTML = html;
  } catch (e) {
    toast("Inspect failed: " + e.message);
  }
}

document.getElementById("btn-inspect-load").addEventListener("click", () => {
  inspectModel(document.getElementById("inspect-model-select").value);
});

async function exportModel(fmt) {
  const mid = document.getElementById("inspect-model-select").value;
  if (!mid) return;
  try {
    const text = await api(`/api/v1/models/${mid}/export?format=${fmt}`);
    const blob = new Blob([text], { type: fmt === "json" ? "application/json" : "application/toml" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${mid}.caligo.${fmt}`;
    a.click();
    toast(`Exported ${mid}.caligo.${fmt}`);
  } catch (e) {
    toast("Export failed: " + e.message);
  }
}

document.getElementById("btn-export-toml").addEventListener("click", () => exportModel("toml"));
document.getElementById("btn-export-json").addEventListener("click", () => exportModel("json"));

// Generate tab
document.getElementById("btn-gen-run").addEventListener("click", async () => {
  const mid = document.getElementById("gen-model-select").value;
  const ent = document.getElementById("gen-entity-select").value;
  const size = document.getElementById("gen-size").value;
  const seed = document.getElementById("gen-seed").value;
  const conds = document.getElementById("gen-conditions").value.trim();
  if (!mid || !ent) return toast("Select a model and entity first");

  const qs = new URLSearchParams({ size, seed });
  if (conds) {
    conds.split("&").forEach((pair) => {
      const [k, v] = pair.split("=");
      if (k && v !== undefined) qs.set(k.trim(), v.trim());
    });
  }
  const url = `/entities/${encodeURIComponent(mid + ":" + ent)}/generate?${qs.toString()}`;
  try {
    const res = await api(url);
    state.lastGenerated = res;
    document.getElementById("gen-meta").textContent = `GET ${url} — returned ${res.size} records (seed=${res.seed})`;
    document.getElementById("gen-output").textContent = JSON.stringify(res.records, null, 2);
  } catch (e) {
    toast("Generate failed: " + e.message);
  }
});

document.getElementById("btn-gen-download").addEventListener("click", () => {
  if (!state.lastGenerated) return toast("Generate records first");
  const blob = new Blob([JSON.stringify(state.lastGenerated, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "caligo_synthetic.json";
  a.click();
});

document.getElementById("btn-rec-fetch").addEventListener("click", async () => {
  const mid = document.getElementById("gen-model-select").value;
  const ent = document.getElementById("gen-entity-select").value;
  const rid = document.getElementById("rec-id").value;
  const seed = document.getElementById("rec-seed").value;
  if (!mid || !ent) return toast("Select a model and entity first");
  try {
    const res = await api(`/api/v1/models/${mid}/entities/${ent}/record/${rid}?seed=${seed}`);
    document.getElementById("rec-output").textContent = JSON.stringify(res, null, 2);
  } catch (e) {
    toast("Record fetch failed: " + e.message);
  }
});

// Evaluation tab
async function runEval(withSource) {
  const mid = document.getElementById("eval-model-select").value;
  const seed = Number(document.getElementById("eval-seed").value || 42);
  if (!mid) return toast("Select a model first");
  const body = { seed };
  if (withSource) {
    if (!state.lastSourceData) {
      const demo = await api("/api/v1/demo/bootstrap", { method: "POST" });
      state.lastSourceData = demo.sample_source_data;
    }
    body.source_data = state.lastSourceData;
  }
  try {
    const res = await api(`/api/v1/models/${mid}/evaluate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const s = res.summary;
    document.getElementById("eval-summary").innerHTML = `
      <p>
        Mode: <code>${res.mode}</code> ·
        Overall: <span class="pill ${s.overall_status}">${s.overall_status}</span> ·
        Pass: <strong>${s.passed}</strong> · Fail: <strong>${s.failed}</strong> · Not Tested: <strong>${s.not_tested}</strong>
        ${s.throughput_rps ? ` · Throughput: <strong>${s.throughput_rps} rec/s</strong>` : ""}
      </p>`;
    document.getElementById("eval-cards").innerHTML = res.cards
      .map(
        (c) => `
      <div class="eval-card">
        <div class="card-head" style="margin-bottom:4px">
          <strong>${c.metric}</strong>
          <span class="pill ${c.status}">${c.status}</span>
        </div>
        <div class="muted">Value: <strong>${c.value !== null ? c.value : "—"}</strong> · Threshold: <code>${c.threshold}</code></div>
        <p style="font-size:12px;margin:6px 0">${c.interpretation}</p>
        <details style="font-size:12px">
          <summary style="cursor:pointer;color:var(--primary)">Explainability Card (Formula &amp; Limitations)</summary>
          <p><strong>Formula:</strong> <code>${c.formula}</code></p>
          <p><strong>Limitations:</strong> ${c.limitations}</p>
        </details>
      </div>`
      )
      .join("");
  } catch (e) {
    toast("Evaluation failed: " + e.message);
  }
}

document.getElementById("btn-eval-offline").addEventListener("click", () => runEval(false));
document.getElementById("btn-eval-source").addEventListener("click", () => runEval(true));

refreshModels();
