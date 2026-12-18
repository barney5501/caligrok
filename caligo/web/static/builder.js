// Caligo schema builder (Tab 1): design a model from scratch with independent
// field definitions and relationships, then preview / save it as .caligo.toml.
// Zero dependencies; uses the shared helpers (api, toast, refreshModels) from app.js.

const GENERATORS = [
  "full_name", "first_name", "last_name", "email", "phone", "street_address",
  "city", "department_name", "skill", "code", "uuid",
];

const builder = { fields: [], corr: [], cpt: [], cond: [] };
let nextId = 1;
const uid = () => nextId++;

const esc = (v) =>
  String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const numOrNull = (v) => (v === "" || v === null || v === undefined || Number.isNaN(Number(v)) ? null : Number(v));
const splitList = (s) => String(s || "").split(",").map((x) => x.trim()).filter(Boolean);

function isNumeric(f) {
  return (f.type === "integer" || f.type === "float") && !f.pk;
}
function fieldById(id) {
  return builder.fields.find((f) => f.id === id);
}
function categoriesOf(f) {
  return f ? splitList(f.categories) : [];
}

// ---------------------------------------------------------------- fields

function newField(props = {}) {
  return {
    id: uid(), name: "", type: "float", dist: "normal", pk: false, pii: false,
    mean: "", std: "", min: "", max: "", rate: "", loc: "0",
    categories: "", probabilities: "", pTrue: "0.5", generator: "code",
    ...props,
  };
}

function paramInput(f, key, label, step = "any") {
  return `<label>${label}<input type="number" step="${step}" data-k="${key}" value="${esc(f[key])}" /></label>`;
}

function fieldParamsHtml(f) {
  if (f.pk) return '<span class="muted">Sequential primary key: 1, 2, 3, …</span>';
  if (f.type === "integer" || f.type === "float") {
    const distSel = `<label>Distribution<select data-k="dist">
      ${["normal", "uniform", "exponential"].map((d) => `<option value="${d}" ${f.dist === d ? "selected" : ""}>${d}</option>`).join("")}
    </select></label>`;
    if (f.dist === "uniform") return distSel + paramInput(f, "min", "Low (min)") + paramInput(f, "max", "High (max)");
    if (f.dist === "exponential")
      return distSel + paramInput(f, "rate", "Rate (λ)") + paramInput(f, "loc", "Location") + paramInput(f, "min", "Min (optional)") + paramInput(f, "max", "Max (optional)");
    return distSel + paramInput(f, "mean", "Mean") + paramInput(f, "std", "Std") + paramInput(f, "min", "Min (optional)") + paramInput(f, "max", "Max (optional)");
  }
  if (f.type === "categorical") {
    return `<label class="wide">Categories (comma-separated)<input data-k="categories" value="${esc(f.categories)}" placeholder="Junior, Mid, Senior" /></label>
      <label class="wide">Probabilities (optional, comma-separated)<input data-k="probabilities" value="${esc(f.probabilities)}" placeholder="0.3, 0.4, 0.3" /></label>`;
  }
  if (f.type === "boolean") return paramInput(f, "pTrue", "P(true)");
  return `<label>Semantic generator<select data-k="generator">
    ${GENERATORS.map((g) => `<option value="${g}" ${f.generator === g ? "selected" : ""}>${g}</option>`).join("")}
  </select></label>`;
}

function renderFields() {
  const box = document.getElementById("b-fields");
  if (!builder.fields.length) {
    box.innerHTML = '<p class="muted">No fields yet. Click <strong>+ Add Field</strong>.</p>';
    return;
  }
  box.innerHTML = builder.fields
    .map(
      (f) => `
    <div class="field-row" data-id="${f.id}">
      <div class="field-head">
        <label>Name<input data-k="name" value="${esc(f.name)}" placeholder="age" /></label>
        <label>Type<select data-k="type">
          ${["integer", "float", "categorical", "boolean", "string"].map((t) => `<option value="${t}" ${f.type === t ? "selected" : ""}>${t}</option>`).join("")}
        </select></label>
        <label class="check"><input type="checkbox" data-k="pk" ${f.pk ? "checked" : ""} /> Primary key</label>
        <label class="check"><input type="checkbox" data-k="pii" ${f.pii ? "checked" : ""} /> PII</label>
        <button class="btn small danger" data-remove="field">Remove</button>
      </div>
      <div class="field-params">${fieldParamsHtml(f)}</div>
    </div>`
    )
    .join("");
}

function optionsHtml(fields, selected) {
  return fields.map((f) => `<option value="${f.id}" ${f.id === selected ? "selected" : ""}>${esc(f.name || "(unnamed)")}</option>`).join("");
}

// ---------------------------------------------------------- correlations

function renderCorr() {
  const numeric = builder.fields.filter(isNumeric);
  const box = document.getElementById("b-corr");
  box.innerHTML = builder.corr
    .map(
      (c) => `
    <div class="rel-row" data-id="${c.id}">
      <label>Field A<select data-k="a">${optionsHtml(numeric, c.a)}</select></label>
      <label>Field B<select data-k="b">${optionsHtml(numeric, c.b)}</select></label>
      <label>Correlation (−1…1)<input type="number" step="0.05" min="-1" max="1" data-k="r" value="${esc(c.r)}" /></label>
      <button class="btn small danger" data-remove="corr">Remove</button>
    </div>`
    )
    .join("");
  renderCorrMatrix();
}

function correlationMatrix() {
  // Combine pairwise correlations into one matrix over all participating fields.
  const ids = [];
  builder.corr.forEach((c) => [c.a, c.b].forEach((id) => { if (!ids.includes(id)) ids.push(id); }));
  const n = ids.length;
  const m = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  builder.corr.forEach((c) => {
    const i = ids.indexOf(c.a), j = ids.indexOf(c.b);
    if (i !== j) { m[i][j] = Number(c.r); m[j][i] = Number(c.r); }
  });
  return { ids, m };
}

function renderCorrMatrix() {
  const el = document.getElementById("b-corr-matrix");
  const { ids, m } = correlationMatrix();
  if (ids.length < 2) { el.innerHTML = ""; return; }
  const names = ids.map((id) => esc(fieldById(id)?.name || "?"));
  let html = '<table class="heatmap"><thead><tr><th></th>' + names.map((n) => `<th>${n}</th>`).join("") + "</tr></thead><tbody>";
  m.forEach((row, i) => {
    html += `<tr><th>${names[i]}</th>` + row.map((v) => {
      const alpha = Math.min(0.85, Math.abs(v) * 0.7);
      const bg = v >= 0 ? `rgba(37,99,235,${alpha})` : `rgba(220,38,38,${alpha})`;
      return `<td style="background:${bg};color:${alpha > 0.4 ? "#fff" : "#111"}">${Number(v).toFixed(2)}</td>`;
    }).join("") + "</tr>";
  });
  el.innerHTML = html + "</tbody></table>";
}

// ------------------------------------------------------------------ CPT

function renderCpt() {
  const cats = builder.fields.filter((f) => f.type === "categorical");
  document.getElementById("b-cpt").innerHTML = builder.cpt
    .map((rel) => {
      const parent = fieldById(rel.parent), child = fieldById(rel.child);
      const rows = categoriesOf(parent), cols = categoriesOf(child);
      let grid = "";
      if (rows.length && cols.length) {
        grid = '<table class="heatmap grid-edit"><thead><tr><th>' + esc(parent.name) + " \\ " + esc(child.name) + "</th>" +
          cols.map((c) => `<th>${esc(c)}</th>`).join("") + "<th>Row → probabilities</th></tr></thead><tbody>";
        rows.forEach((r, i) => {
          const w = cols.map((_, j) => Number(rel.weights[i]?.[j] ?? 1));
          const sum = w.reduce((a, b) => a + Math.max(0, b), 0);
          grid += `<tr><th>${esc(r)}</th>` + w.map((v, j) => {
            const p = sum > 0 ? Math.max(0, v) / sum : 0;
            return `<td style="background:rgba(124,58,237,${Math.min(0.85, p)})"><input type="number" min="0" step="1" data-i="${i}" data-j="${j}" value="${esc(v)}" /></td>`;
          }).join("") + `<td class="muted">${w.map((v) => (sum > 0 ? Math.max(0, v) / sum : 0).toFixed(2)).join(" · ")}</td></tr>`;
        });
        grid += "</tbody></table>";
      } else {
        grid = '<p class="muted">Define categories on both fields to edit the grid.</p>';
      }
      return `
      <div class="rel-card" data-id="${rel.id}">
        <div class="rel-row">
          <label>Parent (given)<select data-k="parent">${optionsHtml(cats, rel.parent)}</select></label>
          <label>Child (depends on parent)<select data-k="child">${optionsHtml(cats, rel.child)}</select></label>
          <button class="btn small danger" data-remove="cpt">Remove</button>
        </div>
        ${grid}
      </div>`;
    })
    .join("");
}

function syncCptWeights(rel) {
  const rows = categoriesOf(fieldById(rel.parent)), cols = categoriesOf(fieldById(rel.child));
  rel.weights = rows.map((_, i) => cols.map((_, j) => rel.weights[i]?.[j] ?? 1));
}

// ---------------------------------------------- conditional distribution

function renderCond() {
  const cats = builder.fields.filter((f) => f.type === "categorical");
  const numeric = builder.fields.filter(isNumeric);
  document.getElementById("b-cond").innerHTML = builder.cond
    .map((rel) => {
      const rows = categoriesOf(fieldById(rel.parent));
      const body = rows.length
        ? '<table class="grid-edit"><thead><tr><th>' + esc(fieldById(rel.parent)?.name || "") + '</th><th>Mean</th><th>Std</th></tr></thead><tbody>' +
          rows.map((r, i) => `<tr><th>${esc(r)}</th>
            <td><input type="number" step="any" data-i="${i}" data-k="mean" value="${esc(rel.params[i]?.mean ?? "")}" /></td>
            <td><input type="number" step="any" min="0" data-i="${i}" data-k="std" value="${esc(rel.params[i]?.std ?? "")}" /></td></tr>`).join("") +
          "</tbody></table>"
        : '<p class="muted">Define categories on the parent field to edit per-category parameters.</p>';
      return `
      <div class="rel-card" data-id="${rel.id}">
        <div class="rel-row">
          <label>Categorical parent<select data-k="parent">${optionsHtml(cats, rel.parent)}</select></label>
          <label>Continuous target<select data-k="target">${optionsHtml(numeric, rel.target)}</select></label>
          <button class="btn small danger" data-remove="cond">Remove</button>
        </div>
        ${body}
      </div>`;
    })
    .join("");
}

function syncCondParams(rel) {
  const rows = categoriesOf(fieldById(rel.parent));
  rel.params = rows.map((_, i) => rel.params[i] ?? { mean: "", std: "" });
}

function renderAll() {
  renderFields();
  renderCorr();
  renderCpt();
  renderCond();
}

// --------------------------------------------------------- build model

function buildModelFromBuilder() {
  const errors = [];
  const modelId = document.getElementById("b-model-id").value.trim();
  const entityName = document.getElementById("b-entity").value.trim();
  const count = Number(document.getElementById("b-count").value || 100);
  if (!/^[A-Za-z0-9_-]+$/.test(modelId)) errors.push("Model ID must use letters, digits, '_' or '-'.");
  if (!entityName) errors.push("Entity name is required.");
  if (!builder.fields.length) errors.push("Add at least one field.");

  const fields = {};
  const names = new Set();
  for (const f of builder.fields) {
    const name = f.name.trim();
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) { errors.push(`Invalid field name '${name}'.`); continue; }
    if (names.has(name)) { errors.push(`Duplicate field name '${name}'.`); continue; }
    names.add(name);
    const spec = { type: f.type, primary_key: !!f.pk, pii: !!f.pii };
    if (!f.pk) {
      if (f.type === "integer" || f.type === "float") {
        const d = { kind: f.dist };
        const min = numOrNull(f.min), max = numOrNull(f.max);
        if (f.dist === "normal") {
          d.mean = numOrNull(f.mean); d.std = numOrNull(f.std);
          if (d.mean === null || d.std === null || d.std < 0) errors.push(`'${name}': normal needs mean and std ≥ 0.`);
        } else if (f.dist === "uniform") {
          d.min = min; d.max = max;
          if (min === null || max === null || max < min) errors.push(`'${name}': uniform needs low ≤ high.`);
        } else {
          d.rate = numOrNull(f.rate); d.loc = numOrNull(f.loc) ?? 0;
          if (d.rate === null || d.rate <= 0) errors.push(`'${name}': exponential needs rate > 0.`);
        }
        if (min !== null && max !== null && max < min) errors.push(`'${name}': min must be ≤ max.`);
        if (min !== null) { d.min = min; spec.min = min; }
        if (max !== null) { d.max = max; spec.max = max; }
        if (f.type === "integer") spec.decimals = 0; else spec.decimals = 2;
        spec.distribution = d;
      } else if (f.type === "categorical") {
        const cats = splitList(f.categories);
        if (cats.length < 1) errors.push(`'${name}': add at least one category.`);
        let probs = splitList(f.probabilities).map(Number);
        if (!probs.length) probs = cats.map(() => 1 / Math.max(cats.length, 1));
        if (probs.length !== cats.length || probs.some((p) => !(p >= 0))) errors.push(`'${name}': probabilities must be non-negative and match the categories.`);
        const s = probs.reduce((a, b) => a + b, 0);
        spec.distribution = { kind: "categorical", categories: cats, probabilities: s > 0 ? probs.map((p) => p / s) : probs };
      } else if (f.type === "boolean") {
        const p = numOrNull(f.pTrue);
        if (p === null || p < 0 || p > 1) errors.push(`'${name}': P(true) must be between 0 and 1.`);
        spec.distribution = { kind: "boolean", p_true: p };
      } else {
        spec.generator = f.generator;
      }
    }
    fields[name] = spec;
  }

  const dependencies = [];
  const nameOf = (id) => fieldById(id)?.name.trim();

  // Continuous-continuous: one Gaussian Copula over all correlated fields.
  for (const c of builder.corr) {
    const r = Number(c.r);
    if (c.a === c.b) errors.push("A correlation needs two different fields.");
    if (!Number.isFinite(r) || r < -1 || r > 1) errors.push(`Correlation between '${nameOf(c.a)}' and '${nameOf(c.b)}' must be in [−1, 1].`);
    if (!isNumeric(fieldById(c.a) || {}) || !isNumeric(fieldById(c.b) || {})) errors.push("Correlations require numeric (integer/float) fields.");
  }
  if (builder.corr.length) {
    const { ids, m } = correlationMatrix();
    dependencies.push({ type: "gaussian_copula", fields: ids.map(nameOf), correlation_matrix: m });
  }

  // Categorical-categorical: affinity weights normalized per parent row -> CPT.
  const cptTargets = new Set();
  for (const rel of builder.cpt) {
    const parent = fieldById(rel.parent), child = fieldById(rel.child);
    if (!parent || !child || parent.id === child.id) { errors.push("Affinity grid needs two different categorical fields."); continue; }
    if (cptTargets.has(child.id)) errors.push(`'${child.name}' is the child of more than one affinity grid.`);
    cptTargets.add(child.id);
    syncCptWeights(rel);
    const table = {};
    categoriesOf(parent).forEach((r, i) => {
      const w = rel.weights[i].map((v) => Math.max(0, Number(v) || 0));
      const s = w.reduce((a, b) => a + b, 0);
      if (s <= 0) errors.push(`Affinity row '${r}' (${parent.name} → ${child.name}) must have a positive total weight.`);
      table[r] = {};
      categoriesOf(child).forEach((c, j) => { table[r][c] = s > 0 ? w[j] / s : 0; });
    });
    dependencies.push({ type: "cpt", parents: [parent.name.trim()], target: child.name.trim(), table });
  }

  // Categorical -> continuous: per-category normal distributions.
  for (const rel of builder.cond) {
    const parent = fieldById(rel.parent), target = fieldById(rel.target);
    if (!parent || !target) { errors.push("Conditional distribution needs a categorical parent and a continuous target."); continue; }
    syncCondParams(rel);
    const distributions = {};
    categoriesOf(parent).forEach((r, i) => {
      const mean = numOrNull(rel.params[i].mean), std = numOrNull(rel.params[i].std);
      if (mean === null || std === null || std < 0) errors.push(`Conditional '${parent.name}=${r} → ${target.name}': mean and std ≥ 0 required.`);
      const d = { kind: "normal", mean, std };
      if (target.min !== "") d.min = numOrNull(target.min);
      if (target.max !== "") d.max = numOrNull(target.max);
      distributions[r] = d;
    });
    dependencies.push({ type: "conditional_distribution", parent: parent.name.trim(), target: target.name.trim(), distributions });
  }

  const constraints = document.getElementById("b-constraints").value.split("\n").map((s) => s.trim()).filter(Boolean);

  const model = {
    version: "1.0",
    model_id: modelId,
    description: document.getElementById("b-description").value.trim(),
    entities: { [entityName]: { count, fields, dependencies, constraints } },
    metadata: { mode: "design" },
  };
  return { model, errors };
}

function showBuilderErrors(errors) {
  const el = document.getElementById("b-errors");
  if (!errors.length) { el.classList.add("hidden"); el.innerHTML = ""; return; }
  el.innerHTML = "<strong>Please fix:</strong><ul>" + errors.map((e) => `<li>${esc(e)}</li>`).join("") + "</ul>";
  el.classList.remove("hidden");
}

async function builderPreviewOrSave(save) {
  const { model, errors } = buildModelFromBuilder();
  showBuilderErrors(errors);
  if (errors.length) return;
  try {
    if (save) {
      const res = await api("/api/v1/models/design", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model }),
      });
      toast(`Saved ${res.model.model_id} v${res.model.revision} (digest ${res.model.model_digest})`);
      await refreshModels();
    }
    const toml = await api("/api/v1/models/preview", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model }),
    });
    const pre = document.getElementById("b-preview");
    pre.textContent = toml;
    pre.classList.remove("hidden");
  } catch (e) {
    showBuilderErrors([e.message]);
  }
}

// ------------------------------------------------------------- example

function loadBuilderExample() {
  builder.fields = []; builder.corr = []; builder.cpt = []; builder.cond = [];
  const add = (p) => { const f = newField(p); builder.fields.push(f); return f; };
  add({ name: "id", type: "integer", pk: true });
  add({ name: "full_name", type: "string", generator: "full_name", pii: true });
  add({ name: "email", type: "string", generator: "email", pii: true });
  const dept = add({ name: "department", type: "categorical", categories: "Frontend, Backend, Data" });
  const lang = add({ name: "language", type: "categorical", categories: "Python, TypeScript, Go" });
  const sen = add({ name: "seniority", type: "categorical", categories: "Junior, Mid, Senior", probabilities: "0.3, 0.4, 0.3" });
  const age = add({ name: "age", type: "integer", dist: "normal", mean: "35", std: "8", min: "21", max: "65" });
  const salary = add({ name: "salary", type: "float", dist: "normal", mean: "26000", std: "7500", min: "8000", max: "65000" });
  builder.corr.push({ id: uid(), a: age.id, b: salary.id, r: 0.6 });
  builder.cpt.push({ id: uid(), parent: dept.id, child: lang.id, weights: [[1, 10, 1], [5, 4, 8], [10, 1, 2]] });
  builder.cond.push({ id: uid(), parent: sen.id, target: salary.id, params: [
    { mean: "17500", std: "3200" }, { mean: "26500", std: "4500" }, { mean: "38500", std: "6000" },
  ] });
  document.getElementById("b-model-id").value = "designed_employees";
  document.getElementById("b-entity").value = "employees";
  document.getElementById("b-constraints").value = "age >= 21\nsalary > 0";
  renderAll();
}

// -------------------------------------------------------------- events

document.getElementById("btn-b-add-field").addEventListener("click", () => {
  builder.fields.push(newField());
  renderAll();
});
document.getElementById("btn-b-add-corr").addEventListener("click", () => {
  const numeric = builder.fields.filter(isNumeric);
  if (numeric.length < 2) return toast("Add at least two numeric fields first");
  builder.corr.push({ id: uid(), a: numeric[0].id, b: numeric[1].id, r: 0.5 });
  renderCorr();
});
document.getElementById("btn-b-add-cpt").addEventListener("click", () => {
  const cats = builder.fields.filter((f) => f.type === "categorical");
  if (cats.length < 2) return toast("Add at least two categorical fields first");
  const rel = { id: uid(), parent: cats[0].id, child: cats[1].id, weights: [] };
  syncCptWeights(rel);
  builder.cpt.push(rel);
  renderCpt();
});
document.getElementById("btn-b-add-cond").addEventListener("click", () => {
  const cats = builder.fields.filter((f) => f.type === "categorical");
  const numeric = builder.fields.filter(isNumeric);
  if (!cats.length || !numeric.length) return toast("Add a categorical field and a numeric field first");
  const rel = { id: uid(), parent: cats[0].id, target: numeric[0].id, params: [] };
  syncCondParams(rel);
  builder.cond.push(rel);
  renderCond();
});

document.getElementById("b-fields").addEventListener("input", (ev) => {
  const row = ev.target.closest(".field-row");
  const f = fieldById(Number(row?.dataset.id));
  const k = ev.target.dataset.k;
  if (!f || !k) return;
  f[k] = ev.target.type === "checkbox" ? ev.target.checked : ev.target.value;
  if (k === "type" || k === "dist" || k === "pk") renderAll();
  else if (k === "name" || k === "categories") { renderCorr(); renderCpt(); renderCond(); }
});
document.getElementById("b-fields").addEventListener("change", (ev) => {
  if (ev.target.tagName === "SELECT") ev.target.dispatchEvent(new Event("input", { bubbles: true }));
});
document.getElementById("b-fields").addEventListener("click", (ev) => {
  if (ev.target.dataset.remove !== "field") return;
  const id = Number(ev.target.closest(".field-row").dataset.id);
  builder.fields = builder.fields.filter((f) => f.id !== id);
  builder.corr = builder.corr.filter((c) => c.a !== id && c.b !== id);
  builder.cpt = builder.cpt.filter((c) => c.parent !== id && c.child !== id);
  builder.cond = builder.cond.filter((c) => c.parent !== id && c.target !== id);
  renderAll();
});

function bindRelContainer(containerId, listName, rerender) {
  const box = document.getElementById(containerId);
  const handler = (ev) => {
    const host = ev.target.closest("[data-id]");
    if (!host) return;
    const rel = builder[listName].find((r) => r.id === Number(host.dataset.id));
    if (!rel) return;
    if (ev.type === "click" && ev.target.dataset.remove === listName) {
      builder[listName] = builder[listName].filter((r) => r !== rel);
      rerender();
      return;
    }
    const k = ev.target.dataset.k;
    if (k) {
      rel[k] = ["a", "b", "parent", "child", "target"].includes(k) ? Number(ev.target.value) : ev.target.value;
      if (listName === "cpt") syncCptWeights(rel);
      if (listName === "cond") syncCondParams(rel);
      // Re-render only when the participating fields change; re-rendering while
      // typing a correlation value would steal focus from the input.
      if (k === "r") renderCorrMatrix();
      else rerender();
    } else if (ev.target.dataset.i !== undefined && listName === "cpt" && ev.type === "input") {
      rel.weights[Number(ev.target.dataset.i)][Number(ev.target.dataset.j)] = ev.target.value;
    } else if (ev.target.dataset.i !== undefined && listName === "cond") {
      rel.params[Number(ev.target.dataset.i)][k ?? ev.target.dataset.k] = ev.target.value;
    }
  };
  box.addEventListener("input", handler);
  box.addEventListener("change", (ev) => {
    handler(ev);
    if (listName === "cpt") renderCpt();
  });
  box.addEventListener("click", handler);
}
bindRelContainer("b-corr", "corr", renderCorr);
bindRelContainer("b-cpt", "cpt", renderCpt);
bindRelContainer("b-cond", "cond", renderCond);

document.getElementById("btn-b-preview").addEventListener("click", () => builderPreviewOrSave(false));
document.getElementById("btn-b-save").addEventListener("click", () => builderPreviewOrSave(true));
document.getElementById("btn-builder-example").addEventListener("click", loadBuilderExample);

loadBuilderExample();
