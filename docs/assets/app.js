import { FacetEngine, CUT, COLOR, CLARITY } from "./model.js";
import { initAssistant } from "./assistant.js";

const $ = (s, r = document) => r.querySelector(s);
const usd = (n) => "$" + Math.round(n).toLocaleString("en-US");
const usd0 = (n) => Math.round(n).toLocaleString("en-US");

const state = {
  carat: 0.9, cut: "Ideal", color: "G", clarity: "VS1", depth: 61.5, table: 57,
};
let engine, meta, stones, residStd, baseline;

async function boot() {
  const [treeRes, metaRes, dataRes] = await Promise.all([
    fetch("data/model.trees.json").then((r) => r.json()),
    fetch("data/model.meta.json").then((r) => r.json()),
    fetch("data/diamonds.sample.json").then((r) => r.json()),
  ]);
  engine = new FacetEngine(treeRes);
  meta = metaRes;
  stones = dataRes.stones;
  residStd = meta.log_resid_std || 0.09;
  baseline = {
    carat: 0.7, cut: "Very Good", color: "G", clarity: "SI1",
    depth: 61.5, table: 57,
  };

  initTheme();
  renderMetrics();
  buildControls();
  bindControls();
  renderValuation();
  initDeals();
  initSearch();
  renderModelSection();
  initAssistant({ engine, meta, stones, residStd, baseline });
}

/* ---------- theme ---------- */
function initTheme() {
  const root = document.documentElement;
  const saved = (() => { try { return localStorage.getItem("facet-theme"); } catch { return null; } })();
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  root.setAttribute("data-theme", saved || (prefersDark ? "dark" : "light"));
  $("#theme").addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("facet-theme", next); } catch {}
  });
}

/* ---------- metrics / hero ---------- */
function renderMetrics() {
  const p = meta.metrics.primary;
  $("#m-r2").textContent = p.r2.toFixed(3);
  $("#m-mape").textContent = p.mape.toFixed(1) + "%";
  $("#m-mae").textContent = usd(p.mae);
  $("#chip-r2").textContent = "R² " + p.r2.toFixed(3);
  $("#n-total").textContent = (meta.n_total || 53000).toLocaleString("en-US");
}

/* ---------- controls ---------- */
function segButtons(id, options, selected) {
  const wrap = $("#" + id);
  wrap.innerHTML = "";
  options.forEach((opt) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = opt; b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", opt === selected ? "true" : "false");
    b.addEventListener("click", () => {
      state[id] = opt;
      [...wrap.children].forEach((c) => c.setAttribute("aria-checked", c === b ? "true" : "false"));
      renderValuation();
    });
    wrap.appendChild(b);
  });
}
function buildControls() {
  segButtons("cut", [...CUT].reverse(), state.cut);
  segButtons("color", [...COLOR].reverse(), state.color);
  segButtons("clarity", [...CLARITY].reverse(), state.clarity);
}
function bindControls() {
  const bind = (id, fmt) => {
    const el = $("#" + id);
    el.addEventListener("input", () => {
      state[id] = +el.value;
      $("#v-" + id).textContent = fmt(state[id]);
      renderValuation();
    });
    $("#v-" + id).textContent = fmt(state[id]);
  };
  bind("carat", (v) => v.toFixed(2));
  bind("depth", (v) => v.toFixed(1));
  bind("table", (v) => v.toFixed(0));
  $("#find-similar").addEventListener("click", () => {
    const res = similarStones(state, 8);
    renderCards(res, "#results");
    $("#parsed").innerHTML = `Stones similar to your <b>${state.carat.toFixed(2)} ct ${state.cut}</b> appraisal`;
    $("#q").value = "";
    document.querySelector("#discover").scrollIntoView({ behavior: "smooth" });
  });
}

/* ---------- valuation + explanation ---------- */
function renderValuation() {
  const v = engine.valuation(state, residStd);
  $("#price").textContent = usd0(v.price);
  $("#range").textContent = `${usd(v.low)} – ${usd(v.high)}`;

  const ex = engine.explain(state, baseline);
  const max = Math.max(...ex.contributions.map((c) => Math.abs(c.impact)), 1);
  const list = $("#drivers"); list.innerHTML = "";
  ex.contributions.forEach((c) => {
    const pos = c.impact >= 0;
    const pct = (Math.abs(c.impact) / max) * 50;
    const li = document.createElement("li");
    li.className = "driver";
    li.innerHTML = `
      <span class="driver-name">${c.feature}</span>
      <span class="driver-track"><span class="driver-fill ${pos ? "pos" : "neg"}" style="width:${pct}%"></span></span>
      <span class="driver-val ${pos ? "pos" : "neg"}">${pos ? "+" : "−"}${usd(Math.abs(c.impact))}</span>`;
    list.appendChild(li);
  });
}

/* ---------- deals ---------- */
function initDeals() {
  const cutSel = $("#d-cut");
  [...CUT].reverse().forEach((c) => {
    const o = document.createElement("option"); o.value = c; o.textContent = c; cutSel.appendChild(o);
  });
  ["#d-maxprice", "#d-mincarat", "#d-cut"].forEach((id) =>
    $(id).addEventListener("change", renderDeals));
  renderDeals();
}
function renderDeals() {
  const maxPrice = +$("#d-maxprice").value;
  const minCarat = +$("#d-mincarat").value;
  const cut = $("#d-cut").value;
  const rows = stones
    .filter((s) => s.price <= maxPrice && s.carat >= minCarat && (!cut || s.cut === cut) && s.ratio >= 0.5)
    .sort((a, b) => a.ratio - b.ratio)
    .slice(0, 12);
  const body = $("#deals-body"); body.innerHTML = "";
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="8" class="empty">Nothing matches these filters yet. Widen the budget or carat to see more.</td></tr>`;
    return;
  }
  rows.forEach((s) => {
    const tr = document.createElement("tr");
    const saving = s.predicted - s.price;
    tr.innerHTML = `
      <td class="cell-carat" data-label="Carat">${s.carat.toFixed(2)} ct</td>
      <td data-label="Cut">${s.cut}</td>
      <td data-label="Colour">${s.color}</td>
      <td data-label="Clarity">${s.clarity}</td>
      <td class="num" data-label="Listed">${usd(s.price)}</td>
      <td class="num" data-label="Modelled">${usd(s.predicted)}</td>
      <td class="num" data-label="Saving"><span class="badge ${saving > 0 ? "good" : "warn"}">${saving > 0 ? "+" : ""}${usd(saving)}</span></td>
      <td class="num" data-label="Value index">${s.ratio.toFixed(2)}</td>`;
    body.appendChild(tr);
  });
}

/* ---------- search ---------- */
function initSearch() {
  $("#search").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("#q").value.trim();
    if (!q) return;
    const parsed = parseQuery(q);
    const res = runSearch(parsed).slice(0, 12);
    renderCards(res, "#results");
    $("#parsed").innerHTML = describe(parsed, res.length);
  });
}
const CUT_WORDS = { ideal: "Ideal", premium: "Premium", "very good": "Very Good", good: "Good", fair: "Fair" };
function num(t) {
  t = t.replace(/,/g, "").trim();
  return t.endsWith("k") ? Math.round(parseFloat(t) * 1000) : Math.round(parseFloat(t));
}
function parseQuery(q) {
  const s = q.toLowerCase(); const out = {};
  const rng = s.match(/between\s+\$?([\d,\.k]+)\s+and\s+\$?([\d,\.k]+)/);
  if (rng) { out.minPrice = num(rng[1]); out.maxPrice = num(rng[2]); }
  else {
    const mx = s.match(/(under|below|less than|up to|max)\s+\$?([\d,\.k]+)/);
    if (mx) out.maxPrice = num(mx[2]);
    const mn = s.match(/(over|above|more than|min)\s+\$?([\d,\.k]+)/);
    if (mn) out.minPrice = num(mn[2]);
  }
  const car = s.match(/([\d\.]+)\s*(?:ct|carat)/);
  if (car) { const c = parseFloat(car[1]); out.minCarat = +(c - 0.1).toFixed(2); out.maxCarat = +(c + 0.1).toFixed(2); }
  for (const [w, v] of Object.entries(CUT_WORDS)) if (s.includes(w)) { out.cut = v; break; }
  const col = s.match(/\bcolou?r\s+([d-j])\b/) || s.match(/\b([d-j])\s+colou?r\b/);
  if (col) out.color = col[1].toUpperCase();
  for (const cl of ["IF", "VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "I1"]) if (s.includes(cl.toLowerCase())) { out.clarity = cl; break; }
  if (/deal|value|bargain|cheap|under-?priced/.test(s)) out.deals = true;
  return out;
}
function runSearch(p) {
  let r = stones.filter((s) =>
    (p.maxPrice == null || s.price <= p.maxPrice) &&
    (p.minPrice == null || s.price >= p.minPrice) &&
    (p.minCarat == null || s.carat >= p.minCarat) &&
    (p.maxCarat == null || s.carat <= p.maxCarat) &&
    (!p.cut || s.cut === p.cut) && (!p.color || s.color === p.color) &&
    (!p.clarity || s.clarity === p.clarity) && (!p.deals || s.ratio >= 0.5));
  r = p.deals ? r.sort((a, b) => a.ratio - b.ratio) : r.sort((a, b) => b.carat - a.carat);
  return r;
}
function describe(p, n) {
  const bits = [];
  if (p.cut) bits.push(`<b>${p.cut}</b> cut`);
  if (p.color) bits.push(`colour <b>${p.color}</b>`);
  if (p.clarity) bits.push(`<b>${p.clarity}</b>`);
  if (p.minCarat) bits.push(`~<b>${((p.minCarat + p.maxCarat) / 2).toFixed(1)} ct</b>`);
  if (p.maxPrice) bits.push(`under <b>${usd(p.maxPrice)}</b>`);
  if (p.minPrice) bits.push(`over <b>${usd(p.minPrice)}</b>`);
  if (p.deals) bits.push(`sorted by <b>best value</b>`);
  return `${n} match${n === 1 ? "" : "es"} · ${bits.length ? "understood: " + bits.join(", ") : "showing largest stones"}`;
}

/* ---------- similar (client-side nearest neighbour over sample) ---------- */
function similarStones(d, k) {
  const q = [d.carat, CUT.indexOf(d.cut), COLOR.indexOf(d.color), CLARITY.indexOf(d.clarity)];
  const scale = [0.7, 1.2, 1.9, 1.8];
  return [...stones]
    .map((s) => {
      const v = [s.carat, CUT.indexOf(s.cut), COLOR.indexOf(s.color), CLARITY.indexOf(s.clarity)];
      let dist = 0; for (let i = 0; i < 4; i++) dist += ((v[i] - q[i]) / scale[i]) ** 2;
      return { s, dist };
    })
    .sort((a, b) => a.dist - b.dist).slice(0, k).map((o) => o.s);
}

/* ---------- card rendering ---------- */
function renderCards(rows, sel) {
  const wrap = $(sel); wrap.innerHTML = "";
  if (!rows.length) { wrap.innerHTML = `<p style="color:var(--ink-faint)">No stones match that yet. Try a wider budget or fewer filters.</p>`; return; }
  rows.forEach((s) => {
    const saving = s.predicted - s.price;
    const card = document.createElement("article");
    card.className = "stone-card";
    card.innerHTML = `
      <span class="stone-carat">${s.carat.toFixed(2)}<span style="font-size:.5em"> ct</span></span>
      <span class="stone-spec">${s.cut} · ${s.color} · ${s.clarity}</span>
      <span class="stone-price">${usd(s.price)}</span>
      <span class="stone-foot"><span>Model ${usd(s.predicted)}</span>
        <span class="badge ${saving > 0 ? "good" : "warn"}">${saving > 0 ? "+" : ""}${usd(saving)}</span></span>`;
    wrap.appendChild(card);
  });
}

/* ---------- model section ---------- */
function renderModelSection() {
  const p = meta.metrics.primary, b = meta.metrics.baseline;
  $("#s-algo").textContent = p.algorithm;
  $("#s-r2").textContent = p.r2.toFixed(4);
  $("#s-mape").textContent = p.mape.toFixed(2) + "%";
  $("#s-base").textContent = `R² ${b.r2.toFixed(3)} → ${p.r2.toFixed(3)}`;
  // Real mean absolute SHAP contribution per feature, straight from the shipped artifact.
  const imp = meta.shap_global && Object.keys(meta.shap_global).length ? meta.shap_global : meta.importance;
  const entries = Object.entries(imp).sort((a, c) => c[1] - a[1]);
  const max = Math.max(...entries.map((e) => e[1]), 0);
  const list = $("#importance"); list.innerHTML = "";
  entries.forEach(([name, val]) => {
    const pct = max > 0 ? (val / max) * 100 : 0;
    const li = document.createElement("li"); li.className = "bar";
    li.innerHTML = `<span class="bar-name">${name}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${pct.toFixed(2)}%"></span></span>
      <span class="bar-val" title="Mean |SHAP| on log price">${val.toFixed(3)}</span>`;
    list.appendChild(li);
  });
}

boot().catch((e) => {
  console.error(e);
  document.querySelector("#price").textContent = "—";
});
