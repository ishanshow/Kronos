/* ============================================================
   Kronos · Nifty Intelligence — dashboard frontend
   ============================================================ */
const S = {
  data: null,
  view: "overview",
  horizon: "1m",
  theme: "dark",
  signalCat: "All",
  newsFilter: "All",
  newsQuery: "",
  newsLimit: 20,
  eventHorizon: "21",
  backtestHorizon: "all",
  backtestPeriod: "eval",
  backtestShowAll: false,
  macroSeries: "vix",
  activeHorizon: "5",
  rendered: {},
  drawerMode: null,
  syncStatus: null,
  currentJob: null,
  pollTimer: null,
  lastHandledJob: null,
  lastHandledError: null,
};
const CHART_FNS = {};
let chartHoverBound = null;
const SOURCE_LABELS = {
  nifty: "Nifty 50 daily prices",
  sectors: "Sector indices",
  macro: "Macro / cross-asset",
  breadth: "Breadth & constituents",
  options: "Options / F&O bhavcopy",
  participant: "Participant-wise OI",
  flows: "FPI / FII-DII flows",
  news: "News headlines & sentiment",
  llmnews: "LLM news sentiment (OpenCode Go)",
  stocks: "Nifty 50 constituents (OHLCV & weights)",
  alt: "Phase-3 alt data (global/ETF/F&O/options)",
  stockfc: "Stock-level Kronos forecasts (live)",
  stockagg: "Stock aggregation features",
  forecast21: "V2 21d forecast",
  forecast30: "V2 30d forecast",
  forecast63: "63d forecast base path",
};

/* ---------------- basic helpers ---------------- */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, m => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
const nf = (v, d = 2) => (v === null || v === undefined || !isFinite(v)) ? "—" :
  Number(v).toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
const fnum = (v, d = 2) => (v === null || v === undefined || !isFinite(v)) ? "—" : Number(v).toFixed(d);
const pf = (v, d = 2, signed = false) => {
  if (v === null || v === undefined || !isFinite(v)) return "—";
  const s = signed && v > 0 ? "+" : "";
  return `${s}${Number(v).toFixed(d)}%`;
};
const pfU = (v, d = 2, signed = true) => pf(v === null || v === undefined ? v : v * 100, d, signed);
const pct01 = (v, d = 1) => (v === null || v === undefined || !isFinite(v)) ? "—" : `${(v * 100).toFixed(d)}%`;
const fmtInt = (v) => (v === null || v === undefined || !isFinite(v)) ? "—" : Number(v).toLocaleString("en-IN", { maximumFractionDigits: 0 });

function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
function fmtPrice(v, d = 0) { return v === null || v === undefined || !isFinite(v) ? "—" : nf(v, d); }
function fmtDateShort(str) {
  const d = new Date(str + "T00:00:00");
  if (isNaN(d)) {
    const m = String(str || "").match(/^(\d{4})-(\d{2})-(\d{2})/);
    if (m) return `${m[3]}/${m[2]}/${m[1].slice(2)}`;
    return str;
  }
  return `${String(d.getDate()).padStart(2, "0")}/${String(d.getMonth() + 1).padStart(2, "0")}/${String(d.getFullYear()).slice(2)}`;
}
function fmtDMY(value, withTime = false) {
  if (value === null || value === undefined || value === "") return "—";
  const str = String(value).trim();
  if (/^\d{2}\/\d{2}\/\d{4}/.test(str)) return str;
  const m = str.match(/^(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}:\d{2})(?::\d{2})?)?/);
  if (!m) return str;
  const date = `${m[3]}/${m[2]}/${m[1]}`;
  return withTime && m[4] ? `${date} ${m[4]}` : date;
}
function fmtDMYDateTime(value) {
  if (value === null || value === undefined || value === "") return "—";
  const str = String(value).trim();
  if (/^\d{2}\/\d{2}\/\d{4}/.test(str)) return str;
  const m = str.match(/^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}:\d{2})(?::\d{2})?/);
  if (!m) return fmtDMY(str);
  return `${m[3]}/${m[2]}/${m[1]} ${m[4]}`;
}
function trendClass(v) { return v > 0.05 ? "good" : v < -0.05 ? "bad" : "muted"; }
function fmtFactorValue(v, fmt = "num", signed = false) {
  if (v === null || v === undefined || !isFinite(v)) return "—";
  if (fmt === "pct") return pf(Number(v) * 100, 2, signed);
  if (fmt === "pct_ann") return pf(Number(v) * 252 * 100, 2, signed);
  if (fmt === "pp") return `${signed && v > 0 ? "+" : ""}${fnum(v, 2)} pp`;
  if (fmt === "crore") return `${signed && v > 0 ? "+" : ""}${nf(v, 0)} Cr`;
  const a = Math.abs(v);
  return fnum(v, a !== 0 && a < 0.1 ? 4 : (a < 10 ? 3 : 2));
}
function stateTone(state) {
  const s = String(state || "").toLowerCase();
  if (/(heavy buying|above|strong|rising|positive|bullish|net long|premium|outperform|high fear|oversold)/.test(s)) return "green";
  if (/(heavy selling|below|weak|falling|negative|bearish|net short|discount|underperform|complacent|overbought)/.test(s)) return "red";
  if (/(neutral|normal|mixed|flat)/.test(s)) return "blue";
  return "amber";
}
function infoBtn(id) { return `<button class="info-btn" data-detail="${esc(id)}" title="Details">i</button>`; }
function detailCard(label, value, sub, detailId, extraClass = "", attrs = "") {
  const info = detailId ? infoBtn(detailId) : "";
  return `<div class="metric-card ${extraClass}" ${detailId ? `data-detail="${esc(detailId)}"` : ""} ${attrs}>
    <div class="metric-label"><span>${esc(label)}</span>${info ? `<span class="detail-arrow">›</span>` : ""}</div>
    <div class="metric-value">${value}</div>
    ${sub ? `<div class="metric-sub">${sub}</div>` : ""}
  </div>`;
}
function statBox(k, v, s = "") { return `<div class="stat-box"><div class="k">${esc(k)}</div><div class="v">${v}</div>${s ? `<div class="s">${s}</div>` : ""}</div>`; }
function note(text, cls = "") { return `<div class="note ${cls}">${text}</div>`; }
function codeBlock(text) { return `<pre class="mono small" style="white-space:pre-wrap;background:var(--surface-2);border:1px solid var(--border);padding:12px;border-radius:12px;overflow:auto;color:var(--text-2)">${esc(text)}</pre>`; }

/* ---------------- canvas chart engine ---------------- */
function palette() {
  const light = document.documentElement.getAttribute("data-theme") === "light";
  return light ? {
    text: "#0e1729", faint: "#64748b", muted: "#52627a", grid: "rgba(15,23,42,.085)",
    accent: "#0d9488", accent2: "#2563eb", blue: "#2563eb", green: "#059669", red: "#e11d48",
    amber: "#b45309", violet: "#7c3aed", surface: "#ffffff",
    band: "rgba(13,148,136,.14)", band2: "rgba(37,99,235,.10)", hist: "#1d4ed8"
  } : {
    text: "#eef4ff", faint: "#6f81a0", muted: "#94a6c4", grid: "rgba(148,163,184,.11)",
    accent: "#4fd1c5", accent2: "#60a5fa", blue: "#60a5fa", green: "#34d399", red: "#fb7185",
    amber: "#fbbf24", violet: "#a78bfa", surface: "#0f1a2e",
    band: "rgba(79,209,197,.15)", band2: "rgba(96,165,250,.11)", hist: "#c7d7f5"
  };
}
function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(rect.width || canvas.parentElement.clientWidth || 300, 120);
  const h = Math.max(rect.height || 280, 100);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
function rr(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}
function showTip(html, x, y) {
  const tip = $("#chartTooltip");
  tip.innerHTML = html;
  tip.classList.add("show");
  const rect = tip.getBoundingClientRect();
  const left = Math.min(window.innerWidth - rect.width - 12, Math.max(8, x + 14));
  const top = Math.min(window.innerHeight - rect.height - 12, Math.max(8, y - rect.height - 10));
  tip.style.left = left + "px";
  tip.style.top = top + "px";
}
function hideTip() { $("#chartTooltip").classList.remove("show"); }
function bindHover(canvas) {
  if (canvas._hoverBound) return;
  canvas._hoverBound = true;
  canvas.addEventListener("mousemove", (e) => {
    if (!canvas._hover) return;
    const r = canvas.getBoundingClientRect();
    const html = canvas._hover(e.clientX - r.left, e.clientY - r.top);
    if (html) showTip(html, e.clientX, e.clientY); else hideTip();
  });
  canvas.addEventListener("mouseleave", hideTip);
}
function mountCharts(root) {
  $$("canvas[data-chart]", root).forEach(canvas => {
    const fn = CHART_FNS[canvas.dataset.chart];
    if (!fn) return;
    fn(canvas);
    bindHover(canvas);
  });
}
let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    const el = $(`#view-${S.view}`);
    if (el) mountCharts(el);
  }, 140);
});

function drawAxes(ctx, w, h, pad, minV, maxV, nTicks, fmtY, labels, xAt, yAt) {
  const P = palette();
  ctx.font = "11px Inter, system-ui, sans-serif";
  ctx.textBaseline = "middle";
  ctx.strokeStyle = P.grid;
  ctx.lineWidth = 1;
  for (let i = 0; i <= nTicks; i++) {
    const v = minV + (maxV - minV) * i / nTicks;
    const y = yAt(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillStyle = P.muted; ctx.textAlign = "right";
    ctx.fillText(fmtY(v), pad.l - 8, y);
  }
}
function drawXLabels(ctx, w, h, pad, labels, xAt, count = 6) {
  const P = palette();
  ctx.font = "11px Inter, system-ui, sans-serif";
  ctx.fillStyle = P.muted; ctx.textAlign = "center"; ctx.textBaseline = "top";
  const n = labels.length;
  if (!n) return;
  const step = Math.max(1, Math.ceil(n / count));
  const shown = new Set();
  for (let i = 0; i < n; i += step) shown.add(i);
  shown.add(n - 1);
  const sorted = Array.from(shown).sort((a, b) => a - b);
  let lastX = -999;
  for (const i of sorted) {
    const x = xAt(i);
    if (x - lastX < 52) continue;
    ctx.fillText(labels[i], x, h - pad.b + 9);
    lastX = x;
  }
}

/* ---- fan chart (history + probabilistic forecast path bands) ---- */
function drawFanChart(canvas, hist, paths, opts = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  const P = palette();
  const pad = { l: 62, r: 18, t: 20, b: 30 };
  const H = hist.length, F = paths.length;
  if (!H || !F) return;
  const labels = hist.map(d => d.date).concat(paths.map(d => d.date));
  const xAt = (i) => pad.l + (w - pad.l - pad.r) * (i / Math.max(labels.length - 1, 1));
  let minV = Infinity, maxV = -Infinity;
  hist.forEach(d => { if (d.close != null) { minV = Math.min(minV, d.close); maxV = Math.max(maxV, d.close); } });
  paths.forEach(d => {
    ["p05", "p95", "central"].forEach(k => { if (d[k] != null) { minV = Math.min(minV, d[k]); maxV = Math.max(maxV, d[k]); } });
  });
  const span = Math.max(maxV - minV, 1e-6);
  minV -= span * 0.06; maxV += span * 0.06;
  const yAt = (v) => pad.t + (h - pad.t - pad.b) * (1 - (v - minV) / (maxV - minV));
  ctx.fillStyle = hexA(P.accent, 0.035);
  // forecast shading
  ctx.fillStyle = P.band2;
  ctx.globalAlpha = 0.35;
  ctx.fillRect(xAt(H - 1), pad.t, w - pad.r - xAt(H - 1), h - pad.t - pad.b);
  ctx.globalAlpha = 1;
  drawAxes(ctx, w, h, pad, minV, maxV, 5, (v) => fmtPrice(v, 0), labels, xAt, yAt);
  drawXLabels(ctx, w, h, pad, labels.map((d, i) => i >= H ? fmtDateShort(d) : fmtDateShort(d)), xAt, 7);

  const xsHist = hist.map((d, i) => xAt(i));
  const xsF = paths.map((d, j) => xAt(H - 1 + j + 1));
  // bands
  const drawBand = (loKey, hiKey, color, alpha) => {
    ctx.beginPath();
    paths.forEach((d, j) => { ctx.lineTo(xsF[j], yAt(d[hiKey])); });
    for (let j = paths.length - 1; j >= 0; j--) ctx.lineTo(xsF[j], yAt(paths[j][loKey]));
    ctx.closePath();
    ctx.fillStyle = color; ctx.globalAlpha = alpha; ctx.fill(); ctx.globalAlpha = 1;
  };
  drawBand("p05", "p95", P.band2, 0.55);
  drawBand("p10", "p90", P.accent, 0.16);
  drawBand("p25", "p75", P.accent, 0.20);

  // history line
  ctx.beginPath();
  hist.forEach((d, i) => { const y = yAt(d.close); if (i === 0) ctx.moveTo(xsHist[i], y); else ctx.lineTo(xsHist[i], y); });
  ctx.strokeStyle = P.hist; ctx.lineWidth = 1.8; ctx.lineJoin = "round"; ctx.stroke();

  // median(p50) dashed
  ctx.beginPath();
  paths.forEach((d, j) => { const y = yAt(d.p50); if (j === 0) ctx.moveTo(xsF[j], y); else ctx.lineTo(xsF[j], y); });
  ctx.strokeStyle = P.accent2; ctx.lineWidth = 1.1; ctx.setLineDash([4, 4]); ctx.stroke(); ctx.setLineDash([]);
  // central solid
  ctx.beginPath();
  ctx.moveTo(xsHist[H - 1], yAt(hist[H - 1].close));
  paths.forEach((d, j) => ctx.lineTo(xsF[j], yAt(d.central)));
  ctx.strokeStyle = P.accent; ctx.lineWidth = 2.4; ctx.shadowColor = hexA(P.accent, 0.45); ctx.shadowBlur = 8; ctx.stroke(); ctx.shadowBlur = 0;

  // origin line
  const xO = xAt(H - 1);
  ctx.strokeStyle = P.faint; ctx.setLineDash([2, 4]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(xO, pad.t); ctx.lineTo(xO, h - pad.b); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = P.muted; ctx.font = "10px Inter, sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "top";
  ctx.fillText("MODEL →", Math.min(xO + 8, w - 78), pad.t + 2);

  // end marker
  const end = paths[F - 1];
  const xe = xsF[F - 1], ye = yAt(end.central);
  ctx.beginPath(); ctx.arc(xe, ye, 4.2, 0, Math.PI * 2); ctx.fillStyle = P.accent; ctx.fill();
  ctx.strokeStyle = P.surface; ctx.lineWidth = 2; ctx.stroke();

  canvas._hover = (mx, my) => {
    if (mx < pad.l - 8 || mx > w - pad.r + 8 || my < pad.t || my > h - pad.b) return null;
    const i = Math.round(clamp((mx - pad.l) / (w - pad.l - pad.r) * (labels.length - 1), 0, labels.length - 1));
    if (i <= H - 1) {
      const d = hist[i];
      return `<strong>${fmtDMY(d.date)}</strong><br>Close: <b>${fmtPrice(d.close, 1)}</b>`;
    }
    const j = i - H;
    if (j < 0 || j >= F) return null;
    const d = paths[j];
    const ret = (d.central / hist[H - 1].close - 1) * 100;
    return `<strong>${fmtDMY(d.date)}</strong> · forecast<br>
      Central: <b>${fmtPrice(d.central, 0)}</b> (${pf(ret, 2, true)})<br>
      10–90%: ${fmtPrice(d.p10, 0)} – ${fmtPrice(d.p90, 0)}<br>
      25–75%: ${fmtPrice(d.p25, 0)} – ${fmtPrice(d.p75, 0)}<br>
      Median: ${fmtPrice(d.p50, 0)}`;
  };
}
function hexA(hex, a) {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map(c => c + c).join("") : h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

/* ---- simple multi-line chart ---- */
function drawSimpleLines(canvas, cfg) {
  const { ctx, w, h } = setupCanvas(canvas);
  const P = palette();
  const pad = { l: 52, r: 16, t: 14, b: 26 };
  const labels = cfg.labels || [];
  const series = (cfg.series || []).filter(s => s.values && s.values.length);
  if (!labels.length || !series.length) {
    ctx.fillStyle = P.muted; ctx.font = "12px Inter, sans-serif"; ctx.textAlign = "center";
    ctx.fillText("No data", w / 2, h / 2); canvas._hover = null; return;
  }
  let minV = Infinity, maxV = -Infinity;
  series.forEach(s => s.values.forEach(v => { if (v != null && isFinite(v)) { minV = Math.min(minV, v); maxV = Math.max(maxV, v); } }));
  if (!isFinite(minV)) { minV = 0; maxV = 1; }
  if (cfg.zeroLine) { minV = Math.min(minV, 0); maxV = Math.max(maxV, 0); }
  const padV = Math.max((maxV - minV) * 0.09, 1e-6);
  minV -= padV; maxV += padV;
  const xAt = (i) => pad.l + (w - pad.l - pad.r) * (i / Math.max(labels.length - 1, 1));
  const yAt = (v) => pad.t + (h - pad.t - pad.b) * (1 - (v - minV) / (maxV - minV));
  drawAxes(ctx, w, h, pad, minV, maxV, 4, cfg.fmtY || ((v) => nf(v, 1)), labels, xAt, yAt);
  drawXLabels(ctx, w, h, pad, labels.map(d => fmtDateShort(d)), xAt, 5);
  if (minV < 0 && maxV > 0) {
    ctx.strokeStyle = P.faint; ctx.lineWidth = 1; ctx.setLineDash([3, 4]);
    ctx.beginPath(); ctx.moveTo(pad.l, yAt(0)); ctx.lineTo(w - pad.r, yAt(0)); ctx.stroke(); ctx.setLineDash([]);
  }
  series.forEach(s => {
    ctx.beginPath(); let started = false;
    s.values.forEach((v, i) => {
      if (v == null || !isFinite(v)) return;
      const x = xAt(i), y = yAt(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = s.color || P.accent; ctx.lineWidth = s.width || 2;
    if (s.dashed) ctx.setLineDash([4, 4]);
    ctx.stroke(); ctx.setLineDash([]);
  });
  canvas._hover = (mx, my) => {
    if (mx < pad.l - 6 || mx > w - pad.r + 6 || my < pad.t || my > h - pad.b) return null;
    const i = Math.round(clamp((mx - pad.l) / (w - pad.l - pad.r) * (labels.length - 1), 0, labels.length - 1));
    const lbl = /^\d{4}-\d{2}-\d{2}/.test(String(labels[i])) ? fmtDMY(labels[i]) : labels[i];
    let html = `<strong>${esc(lbl)}</strong>`;
    series.forEach(s => {
      const v = s.values[i];
      if (v != null && isFinite(v)) html += `<br><span style="color:${s.color || P.accent}">●</span> ${esc(s.name)}: <b>${(cfg.fmtTip || cfg.fmtY || ((x) => nf(x, 2)))(v)}</b>`;
    });
    return html;
  };
}

/* ---- return distribution ---- */
function drawDistribution(canvas, dist, qret) {
  const { ctx, w, h } = setupCanvas(canvas);
  const P = palette();
  const pad = { l: 48, r: 16, t: 18, b: 28 };
  if (!dist || !dist.length) return;
  let minX = Infinity, maxX = -Infinity, maxP = 0;
  dist.forEach(d => { minX = Math.min(minX, d.mid); maxX = Math.max(maxX, d.mid); maxP = Math.max(maxP, d.prob); });
  const xAt = (v) => pad.l + (w - pad.l - pad.r) * ((v - minX) / Math.max(maxX - minX, 1e-6));
  const yAt = (v) => pad.t + (h - pad.t - pad.b) * (1 - v / Math.max(maxP, 1e-6));
  drawAxes(ctx, w, h, pad, 0, maxP, 3, (v) => (v * 100).toFixed(1) + "%", dist.map(d => d.mid + "%"), (v) => xAt(v), yAt);
  ctx.strokeStyle = P.grid; ctx.beginPath(); ctx.moveTo(pad.l, yAt(0)); ctx.lineTo(w - pad.r, yAt(0)); ctx.stroke();
  // bars
  const bw = Math.max(2, (w - pad.l - pad.r) / dist.length - 1);
  dist.forEach((d, i) => {
    const x = xAt(d.mid) - bw / 2;
    const y = yAt(d.prob);
    const grd = ctx.createLinearGradient(0, y, 0, yAt(0));
    grd.addColorStop(0, d.mid >= 0 ? hexA(P.green, .85) : hexA(P.red, .85));
    grd.addColorStop(1, d.mid >= 0 ? hexA(P.green, .25) : hexA(P.red, .25));
    ctx.fillStyle = grd;
    rr(ctx, x, y, bw, Math.max(1, yAt(0) - y), 2); ctx.fill();
  });
  // zero line
  if (minX < 0 && maxX > 0) {
    const x0 = xAt(0);
    ctx.strokeStyle = P.muted; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x0, pad.t); ctx.lineTo(x0, h - pad.b); ctx.stroke(); ctx.setLineDash([]);
  }
  // quantile markers
  const marks = [
    { key: "p10", label: "P10", color: P.red },
    { key: "p50", label: "Median", color: P.accent },
    { key: "p90", label: "P90", color: P.green },
  ];
  marks.forEach(m => {
    const val = qret[m.key];
    if (val == null) return;
    const x = xAt(val);
    ctx.strokeStyle = m.color; ctx.lineWidth = 1.3; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(x, pad.t + 5, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = m.color; ctx.fill();
  });
  // x labels
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const v = minX + (maxX - minX) * i / ticks;
    ctx.fillStyle = P.muted; ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText(v.toFixed(0) + "%", xAt(v), h - pad.b + 8);
  }
  canvas._hover = (mx, my) => {
    if (mx < pad.l - 4 || mx > w - pad.r + 4 || my < pad.t || my > h - pad.b) return null;
    const val = minX + (mx - pad.l) / (w - pad.l - pad.r) * (maxX - minX);
    let best = dist[0], bd = Infinity;
    for (const d of dist) { const dd = Math.abs(d.mid - val); if (dd < bd) { bd = dd; best = d; } }
    return `<strong>Return ≈ ${best.mid.toFixed(1)}%</strong><br>Probability mass: <b>${(best.prob * 100).toFixed(1)}%</b>`;
  };
}

/* ---- option chain OI bars ---- */
function drawOptionOI(canvas, chain, spot, walls) {
  const { ctx, w, h } = setupCanvas(canvas);
  const P = palette();
  if (!chain || !chain.length) {
    ctx.fillStyle = P.muted; ctx.font = "12px Inter"; ctx.textAlign = "center";
    ctx.fillText("Option chain data unavailable", w / 2, h / 2); canvas._hover = null; return;
  }
  const lo = spot * 0.925, hi = spot * 1.075;
  const rows = chain.filter(r => r.strike >= lo && r.strike <= hi);
  const pad = { l: 56, r: 14, t: 46, b: 48 };
  let maxOI = 0;
  rows.forEach(r => { maxOI = Math.max(maxOI, r.call_oi || 0, r.put_oi || 0); });
  if (maxOI <= 0) maxOI = 1;
  const xAt = (i) => pad.l + (w - pad.l - pad.r) * ((i + 0.5) / rows.length);
  const yAt = (v) => pad.t + (h - pad.t - pad.b) * (1 - v / maxOI);
  drawAxes(ctx, w, h, pad, 0, maxOI, 4, (v) => v >= 1e6 ? (v / 1e6).toFixed(1) + "M" : (v / 1e3).toFixed(0) + "K", [], xAt, yAt);
  const step = Math.max(1, Math.ceil(rows.length / 8));
  ctx.font = "10px Inter"; ctx.textBaseline = "top"; ctx.textAlign = "center";
  rows.forEach((r, i) => {
    if (i % step !== 0 && i !== rows.length - 1) return;
    ctx.fillStyle = P.muted;
    ctx.fillText(fmtInt(r.strike), xAt(i), h - pad.b + 8);
  });
  const bw = Math.max(2, (w - pad.l - pad.r) / rows.length * 0.36);
  rows.forEach((r, i) => {
    const x = xAt(i);
    const yc = yAt(r.call_oi || 0), yp = yAt(r.put_oi || 0);
    ctx.fillStyle = hexA(P.blue, 0.78);
    rr(ctx, x - bw - 1, yc, bw, Math.max(1, yAt(0) - yc), 2); ctx.fill();
    ctx.fillStyle = hexA(P.red, 0.74);
    rr(ctx, x + 1, yp, bw, Math.max(1, yAt(0) - yp), 2); ctx.fill();
  });
  // vertical reference lines
  const refs = [
    { val: spot, label: "Spot", color: P.text, fn: (r) => r.strike >= spot },
    walls && walls.max_pain ? { val: walls.max_pain, label: "Max pain", color: P.amber, fn: (r) => r.strike >= walls.max_pain } : null,
    walls && walls.call_wall ? { val: walls.call_wall, label: "Call wall", color: P.blue, fn: (r) => r.strike >= walls.call_wall } : null,
    walls && walls.put_wall ? { val: walls.put_wall, label: "Put wall", color: P.red, fn: (r) => r.strike >= walls.put_wall } : null,
  ].filter(Boolean).sort((a, b) => a.val - b.val);
  let lastLabelX = -999, row = 0;
  refs.forEach(rf => {
    let idx = rows.findIndex(rf.fn);
    if (idx < 0) idx = rows.length - 1;
    const x = xAt(idx);
    ctx.strokeStyle = rf.color; ctx.globalAlpha = 0.65; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    if (Math.abs(x - lastLabelX) < 110) row = (row + 1) % 3; else row = 0;
    const ly = pad.t - 5 - row * 13;
    ctx.fillStyle = rf.color; ctx.font = "10px Inter"; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText(`${rf.label} ${fmtInt(rf.val)}`, clamp(x, pad.l + 44, w - pad.r - 44), ly);
    lastLabelX = x;
  });
  canvas._hover = (mx, my) => {
    if (mx < pad.l || mx > w - pad.r || my < pad.t || my > h - pad.b) return null;
    const i = Math.round((mx - pad.l) / (w - pad.l - pad.r) * rows.length - 0.5);
    if (i < 0 || i >= rows.length) return null;
    const r = rows[i];
    return `<strong>Strike ${fmtInt(r.strike)}</strong><br>
      <span style="color:${P.blue}">●</span> Call OI: <b>${fmtInt(r.call_oi)}</b> (Δ ${fmtInt(r.call_chg_oi)})<br>
      <span style="color:${P.red}">●</span> Put OI: <b>${fmtInt(r.put_oi)}</b> (Δ ${fmtInt(r.put_chg_oi)})<br>
      Call px ${fnum(r.call_price, 1)} · Put px ${fnum(r.put_price, 1)}`;
  };
}

/* ---- calibration scatter ---- */
function drawCalibration(canvas, cal) {
  const { ctx, w, h } = setupCanvas(canvas);
  const P = palette();
  const bins = cal.calibration_bins || [];
  const pad = { l: 48, r: 16, t: 16, b: 28 };
  if (!bins.length) return;
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  bins.forEach(b => {
    minX = Math.min(minX, b.predicted_prob_up); maxX = Math.max(maxX, b.predicted_prob_up);
    minY = Math.min(minY, b.actual_up_rate); maxY = Math.max(maxY, b.actual_up_rate);
  });
  minX = Math.min(minX, 0.3) - 0.04; maxX = Math.max(maxX, 0.8) + 0.04;
  minY = Math.max(0, minY - 0.12); maxY = Math.min(1, maxY + 0.12);
  const xAt = (v) => pad.l + (w - pad.l - pad.r) * ((v - minX) / (maxX - minX));
  const yAt = (v) => pad.t + (h - pad.t - pad.b) * (1 - (v - minY) / (maxY - minY));
  drawAxes(ctx, w, h, pad, minY, maxY, 4, (v) => (v * 100).toFixed(0) + "%", [], xAt, yAt);
  ctx.fillStyle = P.muted; ctx.font = "10.5px Inter"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let i = 0; i <= 4; i++) {
    const v = minX + (maxX - minX) * i / 4;
    ctx.fillText((v * 100).toFixed(0) + "%", xAt(v), h - pad.b + 8);
  }
  ctx.fillStyle = P.faint; ctx.font = "10px Inter"; ctx.textAlign = "center";
  ctx.fillText("Predicted P(up)", (pad.l + w - pad.r) / 2, h - 11);
  // diagonal
  const d0 = Math.max(minX, minY), d1 = Math.min(maxX, maxY);
  ctx.strokeStyle = P.faint; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(xAt(d0), yAt(d0)); ctx.lineTo(xAt(d1), yAt(d1)); ctx.stroke(); ctx.setLineDash([]);
  // points
  bins.forEach(b => {
    const x = xAt(b.predicted_prob_up), y = yAt(b.actual_up_rate);
    const r = 4 + Math.sqrt(b.n) * 1.8;
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = hexA(P.accent, 0.75); ctx.fill();
    ctx.strokeStyle = P.surface; ctx.lineWidth = 2; ctx.stroke();
  });
  canvas._hover = (mx, my) => {
    let best = null, bd = Infinity;
    bins.forEach(b => {
      const dx = xAt(b.predicted_prob_up) - mx, dy = yAt(b.actual_up_rate) - my;
      const d = Math.hypot(dx, dy);
      if (d < bd) { bd = d; best = b; }
    });
    if (!best || bd > 40) return null;
    return `<strong>Predicted ${(best.predicted_prob_up * 100).toFixed(1)}%</strong><br>
      Actual up rate: <b>${(best.actual_up_rate * 100).toFixed(1)}%</b><br>n = ${best.n}`;
  };
}

/* ---- case study chart ---- */
function drawCaseChart(canvas, c) {
  const { ctx, w, h } = setupCanvas(canvas);
  const P = palette();
  const series = c.series || [];
  if (!series.length) return;
  const pad = { l: 58, r: 16, t: 16, b: 28 };
  const labels = series.map(d => d.date);
  const xAt = (i) => pad.l + (w - pad.l - pad.r) * (i / Math.max(labels.length - 1, 1));
  let minV = Infinity, maxV = -Infinity;
  series.forEach(d => {
    ["raw", "gated", "hedge", "resid_all_new", "actual", "band_p10", "band_p90"].forEach(k => {
      if (d[k] != null && isFinite(d[k])) { minV = Math.min(minV, d[k]); maxV = Math.max(maxV, d[k]); }
    });
  });
  const sp = maxV - minV; minV -= sp * 0.05; maxV += sp * 0.05;
  const yAt = (v) => pad.t + (h - pad.t - pad.b) * (1 - (v - minV) / (maxV - minV));
  drawAxes(ctx, w, h, pad, minV, maxV, 4, (v) => fmtPrice(v, 0), labels, xAt, yAt);
  drawXLabels(ctx, w, h, pad, labels.map(fmtDateShort), xAt, 6);
  // band
  ctx.beginPath();
  series.forEach((d, i) => { if (d.band_p90 != null) ctx.lineTo(xAt(i), yAt(d.band_p90)); });
  for (let i = series.length - 1; i >= 0; i--) { if (series[i].band_p10 != null) ctx.lineTo(xAt(i), yAt(series[i].band_p10)); }
  ctx.closePath(); ctx.fillStyle = P.band; ctx.fill();
  const lines = [
    { key: "raw", color: P.muted, width: 1.3, dash: [4, 4], label: "Raw Kronos" },
    { key: "gated", color: P.red, width: 1.6, label: "Gated 10/90" },
    { key: "hedge", color: P.accent, width: 2.1, label: "V2 hedge" },
    { key: "resid_all_new", color: P.violet, width: 1.5, label: "V2 resid-all-new" },
    { key: "actual", color: P.text, width: 2.2, label: "Actual" },
  ];
  lines.forEach(ln => {
    ctx.beginPath(); let started = false;
    series.forEach((d, i) => {
      const v = d[ln.key]; if (v == null || !isFinite(v)) return;
      if (!started) { ctx.moveTo(xAt(i), yAt(v)); started = true; } else ctx.lineTo(xAt(i), yAt(v));
    });
    if (!started) return;
    ctx.strokeStyle = ln.color; ctx.lineWidth = ln.width;
    if (ln.dash) ctx.setLineDash(ln.dash);
    ctx.stroke(); ctx.setLineDash([]);
    if (ln.key === "actual") {
      series.forEach((d, i) => {
        if (d.actual == null) return;
        ctx.beginPath(); ctx.arc(xAt(i), yAt(d.actual), 2.8, 0, Math.PI * 2);
        ctx.fillStyle = P.text; ctx.fill();
      });
    }
  });
  canvas._hover = (mx, my) => {
    if (mx < pad.l - 4 || mx > w - pad.r + 4 || my < pad.t || my > h - pad.b) return null;
    const i = Math.round(clamp((mx - pad.l) / (w - pad.l - pad.r) * (labels.length - 1), 0, labels.length - 1));
    const d = series[i];
    let html = `<strong>${fmtDMY(d.date)}</strong>`;
    if (d.actual != null) html += `<br>Actual: <b>${fmtPrice(d.actual, 1)}</b>`;
    html += `<br><span style="color:${P.accent}">●</span> V2 hedge: ${fmtPrice(d.hedge, 1)}`;
    html += `<br><span style="color:${P.red}">●</span> Gated: ${fmtPrice(d.gated, 1)}`;
    html += `<br><span style="color:${P.muted}">●</span> Raw: ${fmtPrice(d.raw, 1)}`;
    if (d.band_p10 != null) html += `<br>Band: ${fmtPrice(d.band_p10, 0)}–${fmtPrice(d.band_p90, 0)}`;
    return html;
  };
}

/* ---------------- theme & nav ---------------- */
function setTheme(theme) {
  S.theme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  try { localStorage.setItem("kronos-theme", theme); } catch (e) {}
  const icon = $("#themeIcon");
  if (icon) icon.innerHTML = theme === "dark"
    ? '<path d="M12 3a9 9 0 109 9c0-.46-.04-.92-.1-1.36A6.5 6.5 0 0112 3z" fill="currentColor"/>'
    : '<path d="M12 7a5 5 0 100 10 5 5 0 000-10zm0-5h1v3h-2V2zm0 17h1v3h-2v-3zM2 11h3v2H2v-2zm17 0h3v2h-3v-2zM4.93 4.93l1.41-1.41 2.12 2.12-1.41 1.41-2.12-2.12zm10.61 10.61l1.41-1.41 2.12 2.12-1.41 1.41-2.12-2.12zM4.93 19.07l2.12-2.12 1.41 1.41-2.12 2.12-1.41-1.41zm10.61-10.61l2.12-2.12 1.41 1.41-2.12 2.12-1.41-1.41z" fill="currentColor"/>';
  // redraw visible charts with new palette
  const el = $(`#view-${S.view}`);
  if (el) mountCharts(el);
}
const PAGE_TITLES = {
  overview: "Overview", forecast: "Probabilistic outlook", signals: "Signals & evidence",
  derivatives: "Options & F&O", constituents: "Constituents & stocks",
  breadth: "Breadth & macro", news: "News & events",
  backtest: "Backtest & calibration", methodology: "Methodology & data",
};
function switchView(view) {
  if (!PAGE_TITLES[view]) view = "overview";
  S.view = view;
  if (location.hash !== "#" + view) history.replaceState(null, "", "#" + view);
  $$(".nav-item").forEach(b => b.classList.toggle("active", b.dataset.view === view));
  $$(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + view));
  $("#pageTitle").textContent = PAGE_TITLES[view] || view;
  $("#sidebar").classList.remove("open");
  if (!S.rendered[view]) { renderView(view); S.rendered[view] = true; }
  const el = $("#view-" + view);
  if (el) requestAnimationFrame(() => mountCharts(el));
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ---------------- drawer / details ---------------- */
function openDrawer(eyebrow, title, html, mode = "detail") {
  S.drawerMode = mode;
  $("#drawerEyebrow").textContent = eyebrow || "Details";
  $("#drawerTitle").textContent = title || "";
  $("#drawerBody").innerHTML = html;
  $("#drawer").classList.add("open");
  $("#drawer").setAttribute("aria-hidden", "false");
  $("#drawerBackdrop").classList.add("open");
}
function closeDrawer() {
  S.drawerMode = null;
  $("#drawer").classList.remove("open");
  $("#drawer").setAttribute("aria-hidden", "true");
  $("#drawerBackdrop").classList.remove("open");
  if (!(S.currentJob && S.currentJob.status === "running")) stopSyncPolling();
}
function detailHTML(d) {
  const blocks = [];
  if (d.definition) blocks.push(`<div class="detail-block"><div class="detail-label">What it is</div><div class="detail-text">${esc(d.definition)}</div></div>`);
  if (d.interpretation) blocks.push(`<div class="detail-block"><div class="detail-label">How to read it</div><div class="detail-text">${esc(d.interpretation)}</div></div>`);
  if (d.how) blocks.push(`<div class="detail-block"><div class="detail-label">Calculation</div><div class="detail-text">${esc(d.how)}</div></div>`);
  if (d.source) blocks.push(`<div class="detail-block"><div class="detail-label">Source</div><div class="detail-text">${esc(d.source)}</div></div>`);
  if (d.caveat) blocks.push(`<div class="detail-block"><div class="detail-label">Caveats</div><div class="detail-text">${esc(d.caveat)}</div></div>`);
  return blocks.join("");
}
function openDetail(key, el) {
  const d = S.data.details[key];
  if (d) {
    openDrawer("Metric / concept", d.title, detailHTML(d));
    return;
  }
  if (el) {
    const title = el.dataset.title || "Detail";
    const text = el.dataset.text || "";
    openDrawer("Detail", title, `<div class="detail-block"><div class="detail-text">${esc(text || "No additional definition available.")}</div></div>`);
  }
}
function sigVal(sig) {
  if (sig.live_value == null) return "—";
  if (sig.format === "pct") return (sig.live_value * 100).toFixed(2) + "%";
  return Number(sig.live_value).toFixed(sig.id === "rsi14" ? 2 : (Math.abs(sig.live_value) < 0.2 ? 3 : 2));
}
function stateStats(sig, hKey) {
  const h = sig.horizons && sig.horizons[hKey];
  if (!h) return null;
  return (h.states && (h.states[sig.live_state] || Object.values(h.states)[0])) || null;
}
function openSignalDetail(id) {
  const s = S.data.signals.find(x => x.id === id);
  if (!s) return;
  let html = `<div class="detail-block"><div class="detail-live"><span class="detail-live-val">${esc(sigVal(s))}</span>
    <span class="pill ${stateTone(s.live_state)}">${esc(s.live_state || "—")}</span></div>
    <div class="detail-text" style="margin-top:8px">${esc(s.description)}</div></div>`;
  html += `<div class="detail-block"><div class="detail-label">How to use it</div><div class="detail-text">${esc(s.how_to_use)}</div></div>`;
  ["5", "21", "63"].forEach(h => {
    const hh = s.horizons && s.horizons[h];
    if (!hh) return;
    const label = h === "5" ? "5 trading days" : h === "21" ? "1 month (21 days)" : "3 months (63 days)";
    let rows = "";
    const pushRow = (name, st) => {
      if (!st) return;
      const hl = name === s.live_state ? "highlight" : "";
      rows += `<tr class="${hl}"><td>${esc(name)}</td><td class="num">${st.n}</td><td class="num">${pf(st.mean_pct, 2, true)}</td>
        <td class="num">${pf(st.median_pct, 2, true)}</td><td class="num">${fnum(st.prob_up, 1)}%</td>
        <td class="num">${pf(st.p10_pct, 1, true)}</td><td class="num">${pf(st.p90_pct, 1, true)}</td></tr>`;
    };
    if (hh.baseline) pushRow("Baseline (all)", hh.baseline);
    Object.entries(hh.states || {}).forEach(([nm, st]) => pushRow(nm, st));
    html += `<div><div class="detail-label" style="margin:8px 0 6px">Historical forward returns · ${label}</div>
      <div class="table-wrap"><table class="data-table"><thead><tr><th>State</th><th class="num">n</th><th class="num">Mean</th>
      <th class="num">Median</th><th class="num">P(up)</th><th class="num">P10</th><th class="num">P90</th></tr></thead>
      <tbody>${rows}</tbody></table></div></div>`;
  });
  html += `<div class="detail-block"><div class="detail-label">Source</div><div class="detail-text">${esc(s.source)}</div></div>`;
  html += `<div class="detail-block"><div class="detail-label">Caveats</div><div class="detail-text">Descriptive conditional statistics, not causal proof. Samples overlap and some states have small n; use as evidence, not a trading rule.</div></div>`;
  openDrawer("Signal evidence", s.name, html);
}
function openGlossary() {
  const entries = Object.entries(S.data.details).sort((a, b) => a[1].title.localeCompare(b[1].title));
  const html = `<div class="note">Click any topic to open its full definition, source and caveats.</div>
    <div class="kv-grid">${entries.map(([k, d]) => `<div class="kv clickable" data-detail="${esc(k)}"><div class="k">${esc(d.title)}</div><div class="v" style="font-size:12px;font-weight:500">${esc((d.definition || "").slice(0, 90))}…</div></div>`).join("")}</div>`;
  openDrawer("Knowledge base", "All metrics, data & methodology", html);
}

/* ---------------- sync / refresh center ---------------- */
function jobLogHTML(lines) {
  return (lines || []).map(line => {
    let cls = "";
    if (/^(ERROR|Traceback)/.test(line)) cls = "err";
    else if (/^WARN/.test(line)) cls = "warn";
    else if (/^(\[ok\]|DONE|Refetch completed)/.test(line)) cls = "ok";
    return `<span class="${cls}">${esc(line)}</span>`;
  }).join("\n");
}
function renderSyncContent() {
  const body = $("#syncBody");
  if (!body) return;
  const st = S.syncStatus || {};
  const meta = st.data_meta || S.data.meta || {};
  const job = S.currentJob;
  const running = !!(job && job.status === "running");
  const disabled = running ? "disabled" : "";
  const statusPill = running
    ? `<span class="pill blue">Running</span>`
    : job && job.status === "success" ? `<span class="pill green">Completed</span>`
      : job && job.status === "error" ? `<span class="pill red">Failed</span>` : "";
  let jobHTML = "";
  if (job) {
    const pct = clamp(Number(job.progress) || 0, 0, 100);
    const modeLabel = job.mode === "refetch"
      ? "Refetch live data + forecasts"
      : job.mode === "source"
        ? `Refresh source: ${SOURCE_LABELS[job.source] || job.source}`
        : "Rebuild from cache";
    jobHTML = `
      <div class="detail-block">
        <div class="sync-action-top" style="margin-bottom:6px"><span>${esc(modeLabel)} ${statusPill}</span>
          <span class="small muted">${job.duration_s != null ? fnum(job.duration_s, 1) + "s" : ""}</span></div>
        <div class="progress-track"><div class="progress-fill ${job.status === "error" ? "error" : ""}" style="width:${pct}%"></div></div>
        <div class="progress-meta"><span>${esc(job.step_label || job.status)}</span><span>${pct.toFixed(0)}% · step ${job.step_index || 0}/${job.total_steps || 1}</span></div>
        <div class="small muted" style="margin-top:6px">Started ${esc(job.started_at || "—")}${job.finished_at ? " · Finished " + esc(job.finished_at) : ""}</div>
        ${job.error ? `<div class="note amber" style="margin-top:8px">${esc(job.error)}</div>` : ""}
        ${job.logs && job.logs.length ? `<div style="margin-top:10px"><div class="detail-label">Job log</div><pre class="job-log" id="jobLog">${jobLogHTML(job.logs)}</pre></div>` : ""}
      </div>`;
  } else {
    jobHTML = `<div class="note">No sync job has run in this server session yet. Use <b>Reload</b>, <b>Rebuild from cache</b>, or <b>Refetch live data</b> above.</div>`;
  }
  const sources = st.sources || [];
  const statusPillMap = { fresh: "green", aging: "amber", stale: "red", missing: "red" };
  const sourceRows = sources.map(s => {
    const stCls = s.status || (!s.exists ? "missing" : s.latest ? "fresh" : "stale");
    const daysTxt = s.days_ago != null ? `${s.days_ago} d` : "—";
    const title = s.latest_display
      ? `Calendar days ago: ${s.days_ago} · Business days ago: ${s.business_days_ago} · Behind Nifty: ${s.lag_business_days || 0} business day(s)`
      : "No data cached";
    const rowCls = stCls === "stale" || stCls === "missing" ? "stale-row" : "";
    const label = s.status_label || stCls;
    return `<tr class="${rowCls}">
      <td><span class="fresh-dot ${esc(stCls)}"></span>${esc(s.name)}${s.note ? ` <span class="muted tiny">(${esc(s.note)})</span>` : ""}</td>
      <td class="num">${esc(s.latest_display || "—")}</td>
      <td class="num"><span class="age-badge ${esc(stCls)}" title="${esc(title)}">${esc(daysTxt)}</span></td>
      <td class="num">${esc(s.updated_display || "—")}</td>
      <td><span class="pill ${statusPillMap[stCls] || "blue"}">${esc(s.status_label || label)}</span></td>
      <td><button class="btn ghost small source-refresh-btn" data-sync-source="${esc(s.id)}" ${disabled} title="Refresh ${esc(s.name)} only, then rebuild the dashboard">↻ Refresh</button></td>
    </tr>`;
  }).join("");
  body.innerHTML = `
    <div class="detail-block">
      <div class="detail-label">Current snapshot</div>
      <div class="kv-grid">
        <div class="kv"><div class="k">Origin date</div><div class="v">${fmtDMY(meta.origin_date || S.data.market.origin_date)}</div></div>
        <div class="kv"><div class="k">Last close</div><div class="v">${fmtPrice(S.data.market.last_close, 0)}</div></div>
        <div class="kv"><div class="k">Generated at</div><div class="v">${fmtDMYDateTime(meta.generated_at || "—")}</div></div>
        <div class="kv"><div class="k">Probability mixture</div><div class="v">${(meta.model_weight != null ? meta.model_weight * 100 : 25).toFixed(0)}% model / ${(meta.model_weight != null ? (1 - meta.model_weight) * 100 : 75).toFixed(0)}% climatology</div></div>
      </div>
    </div>

    <div>
      <div class="sync-section-title">Refresh & refetch actions</div>
      <div class="sync-actions">
        <button class="sync-action" data-sync-action="reload" ${disabled}>
          <div class="sync-action-top"><span>Reload dashboard snapshot</span><span class="pill blue">Instant</span></div>
          <div class="sync-action-desc">Refetch the current <code>data.json</code> from the server. No rebuild, no network download.</div>
        </button>
        <button class="sync-action" data-sync-action="rebuild" ${disabled}>
          <div class="sync-action-top"><span>Rebuild dashboard from local caches</span><span class="pill blue">~5–15s</span></div>
          <div class="sync-action-desc">Re-runs the dashboard dataset builder (probabilistic engine, tables, freshness) from existing local data and cached forecast files. No network or Kronos inference.</div>
        </button>
        <button class="sync-action primary" data-sync-action="refetch" ${disabled}>
          <div class="sync-action-top"><span>Refetch live data + rerun forecasts</span><span class="pill amber">1–3 min</span></div>
          <div class="sync-action-desc">Downloads latest Nifty/sector/macro prices, constituent OHLCV &amp; weights, NSE option/futures bhavcopy, participant OI, FPI/FII-DII flows, Phase-3 alt data and live RSS news; LLM-scores new headlines via OpenCode Go; reruns stock-level (50 constituents) and 21d / 30d / 63d Kronos forecasts; rebuilds the dashboard. Needs internet + GPU/CPU inference time (~2–4 min).</div>
        </button>
      </div>
    </div>

    ${jobHTML}

    <div>
      <div class="sync-section-title" style="display:flex;justify-content:space-between;align-items:center">
        <span>Data source freshness</span>
        <button class="btn ghost small" data-sync-refresh>↻ Refresh status</button>
      </div>
      <div class="age-legend">
        <span class="age-badge fresh">Fresh ≤1 day</span>
        <span class="age-badge aging">Aging 2–3 days</span>
        <span class="age-badge stale">Stale ≥4 days / behind Nifty</span>
      </div>
      <div class="table-wrap"><table class="data-table compact sync-source-table">
        <thead><tr><th>Source</th><th class="num">Latest data</th><th class="num">Days ago</th><th class="num">Cache updated</th><th>State</th><th>Action</th></tr></thead>
        <tbody>${sourceRows || `<tr><td colspan="6">No source status available</td></tr>`}</tbody>
      </table></div>
      <div class="small muted" style="margin-top:8px">Dates shown as <b>DD/MM/YYYY</b> · Server time: ${esc(st.server_time || "—")}<br>
      Each row has its own <b>Refresh</b> button — refresh one source independently, then the dashboard rebuilds automatically. Forecast rows are separate sources. After Nifty updates to a new session, refresh forecast sources too. <b>News</b> also LLM-scores new live headlines; <b>LLM news sentiment</b> rescores any pending headlines.<br>
      Days ago = calendar days from today to latest cached data date; colour also accounts for weekends and lag behind the latest Nifty data date. Data are EOD/cached, not live intraday prices.</div>
    </div>`;
  const logEl = $("#jobLog");
  if (logEl) logEl.scrollTop = logEl.scrollHeight;
}
function updateJobTopbar(job) {
  const pill = $("#syncState"), btn = $("#refreshBtn");
  const running = !!(job && job.status === "running");
  if (running) {
    pill.classList.remove("hidden");
    const label = job.mode === "source" ? `Refreshing ${job.source || "source"}` : job.mode === "refetch" ? "Refetching" : "Rebuilding";
    $("#syncStateText").textContent = `${label} ${Math.round(job.progress || 0)}%`;
    btn.classList.add("spinning");
  } else {
    pill.classList.add("hidden");
    btn.classList.remove("spinning");
  }
}
function applyJob(job) {
  const prev = S.currentJob;
  S.currentJob = job || null;
  updateJobTopbar(job);
  if (!job) return;
  if (job.status === "running") {
    if (!S.pollTimer) startSyncPolling();
    return;
  }
  const key = `${job.id}:${job.finished_at}`;
  if (job.status === "success" && S.lastHandledJob !== key) {
    S.lastHandledJob = key;
    if (prev && prev.id === job.id && prev.status === "running") {
      onJobSuccess(job);
    }
  } else if (job.status === "error" && S.lastHandledError !== job.id) {
    S.lastHandledError = job.id;
    if (prev && prev.id === job.id && prev.status === "running") {
      showToast("Sync failed: " + (job.error || "check the job log"));
    }
  }
}
async function onJobSuccess(job) {
  const msg = job.mode === "refetch"
    ? "Refetch complete — live data & forecasts updated"
    : job.mode === "source"
      ? `Refreshed ${SOURCE_LABELS[job.source] || job.source} — dashboard updated`
      : "Dashboard rebuilt from cache";
  showToast(msg);
  try { await loadData(); } catch (e) { showToast("Reload after job failed: " + e.message); }
  await refreshSyncView();
}
async function refreshSyncView() {
  try {
    const r = await fetch("/api/status?ts=" + Date.now(), { cache: "no-store" });
    const st = await r.json();
    S.syncStatus = st;
    applyJob(st.job);
    if (st.running && !S.pollTimer) startSyncPolling();
    if (S.drawerMode === "sync") renderSyncContent();
  } catch (e) { /* keep old status */ }
}
function startSyncPolling() {
  if (S.pollTimer) return;
  const tick = async () => {
    try {
      const r = await fetch("/api/jobs/current?ts=" + Date.now(), { cache: "no-store" });
      const data = await r.json();
      applyJob(data.job);
      if (S.drawerMode === "sync") renderSyncContent();
      if (!data.running && S.drawerMode !== "sync") stopSyncPolling();
    } catch (e) { /* ignore transient */ }
  };
  S.pollTimer = setInterval(tick, 1000);
  tick();
}
function stopSyncPolling() {
  if (S.pollTimer) { clearInterval(S.pollTimer); S.pollTimer = null; }
}
async function triggerSourceRefresh(source) {
  const label = SOURCE_LABELS[source] || source;
  try {
    const r = await fetch("/api/jobs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "source", source }),
    });
    const payload = await r.json();
    if (!r.ok) {
      if (payload.job) applyJob(payload.job);
      showToast(payload.error || `Could not start refresh for ${label}`);
      await refreshSyncView();
      return;
    }
    applyJob(payload);
    showToast(`Refreshing ${label}…`);
    startSyncPolling();
    if (S.drawerMode === "sync") renderSyncContent();
  } catch (e) { showToast("Failed to start source refresh: " + e.message); }
}
async function triggerSyncAction(mode) {
  if (mode === "reload") {
    try {
      await loadData();
      showToast("Dashboard reloaded from snapshot");
      await refreshSyncView();
    } catch (e) { showToast("Reload failed: " + e.message); }
    return;
  }
  try {
    const r = await fetch("/api/jobs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    });
    const payload = await r.json();
    if (!r.ok) {
      if (payload.job) applyJob(payload.job);
      showToast(payload.error || `Could not start ${mode}`);
      await refreshSyncView();
      return;
    }
    applyJob(payload);
    showToast(mode === "refetch" ? "Refetch started — downloading data & rerunning forecasts…" : "Rebuild started…");
    startSyncPolling();
    if (S.drawerMode === "sync") renderSyncContent();
  } catch (e) { showToast("Failed to start job: " + e.message); }
}
function openSyncDrawer() {
  openDrawer("Data & sync", "Refresh center", `<div id="syncBody"><div class="note">Loading data status…</div></div>`, "sync");
  refreshSyncView();
  startSyncPolling();
}

/* ---------------- view renderers ---------------- */
function horizonSegmented() {
  const keys = ["5d", "1m", "dec_end", "jan_end", "3m"];
  return `<div class="segmented" id="horizonSeg">${keys.map(k => {
    const h = S.data.horizons[k];
    if (!h) return "";
    return `<button data-horizon="${k}" class="${S.horizon === k ? "active" : ""}">${esc(h.short_label || k)}</button>`;
  }).join("")}</div>`;
}
function gaugeHTML(pct, label, color) {
  return `<div class="gauge" style="--pct:${clamp(pct, 0, 100)};--gcolor:${color}">
    <div class="gauge-inner"><div class="gauge-value">${pct.toFixed(0)}%</div><div class="gauge-label">${esc(label)}</div></div></div>`;
}
function signalCardHTML(sig) {
  const st1 = stateStats(sig, "21"), st3 = stateStats(sig, "63");
  const st = st1 || st3 || {};
  return `<article class="signal-card" data-signal="${esc(sig.id)}">
    <div class="signal-top">
      <div><div class="signal-name">${esc(sig.name)}</div><div class="signal-cat">${esc(sig.category)}</div></div>
      <span class="pill ${stateTone(sig.live_state)}">${esc(sig.live_state || "—")}</span>
    </div>
    <div class="signal-live"><div class="signal-live-val">${esc(sigVal(sig))}</div><span class="muted small">live reading</span></div>
    <div class="signal-stats-row">
      <div class="signal-mini"><div class="h">1M P(up) · state</div><div class="v">${st.prob_up != null ? fnum(st.prob_up, 1) + "%" : "—"}</div></div>
      <div class="signal-mini"><div class="h">1M avg</div><div class="v ${st.mean_pct > 0 ? "good" : st.mean_pct < 0 ? "bad" : ""}">${pf(st.mean_pct, 2, true)}</div></div>
      <div class="signal-mini"><div class="h">3M avg</div><div class="v ${st3 && st3.mean_pct > 0 ? "good" : st3 && st3.mean_pct < 0 ? "bad" : ""}">${st3 ? pf(st3.mean_pct, 2, true) : "—"}</div></div>
    </div>
    <div class="signal-foot"><span>${st.n ? `n=${st.n} historical obs` : "live only"}</span><span>State tables →</span></div>
  </article>`;
}

/* ---- Overview ---- */
function renderOverview() {
  const D = S.data, h = D.horizons[S.horizon], m = D.market;
  const pUp = h.prob_up * 100;
  const gColor = pUp >= 55 ? "var(--green)" : pUp <= 45 ? "var(--red)" : "var(--amber)";
  const q = h.quantiles_price, qr = h.quantiles_return_pct;
  const cal1 = D.backtest.calibration.hedge_1m, cal3 = D.backtest.calibration.ens_resid_63;
  const ev = D.backtest.summary;
  const getRow = (v, hz, per = "eval") => ev.find(r => r.variant === v && r.horizon === hz && r.period === per) || {};
  const gated1 = getRow("gated", 21), hedge1 = getRow("hedge_1m", 21);
  const gated3 = getRow("gated", 63), ens3 = getRow("ens_resid", 63), ridge3 = getRow("ridge_opt_brd", 63);
  const opt = D.options.metrics, optd = D.options.metrics_detail;
  const bm = D.breadth_macro;
  const lastHist = bm.history[bm.history.length - 1] || {};
  const b50 = (bm.breadth_cards.find(c => c.id === "breadth_50") || {}).value;
  const previewSignals = D.signals.filter(s => ["trend_200", "vix_pct", "breadth_50", "opt_pcr", "fii_fut", "fpi_flow"].includes(s.id));
  const newsPreview = (D.news.latest || []).slice(0, 3);
  const html = `
  <div class="stack">
    <div class="grid grid-overview">
      <section class="card hero-card">
        <div class="hero-top">
          <div class="hero-horizon">
            <div class="hero-label">Probabilistic outlook · ${esc(h.label)}</div>
            <div class="selector-row">${horizonSegmented()}<span class="pill blue">${fmtDMY(h.end_date)}</span></div>
          </div>
          <div class="card-actions">${infoBtn("forecast_engine")}</div>
        </div>
        <div class="hero-main">
          <div class="gauge-wrap">
            ${gaugeHTML(pUp, "P(up)", gColor)}
            <div class="small muted">Probability of positive return</div>
          </div>
          <div class="hero-target">
            <div class="hero-target-big">
              <div class="hero-price">${fmtPrice(h.median_end, 0)}</div>
              <div class="hero-return ${h.expected_return_pct >= 0 ? "good" : "bad"}">${pf(h.expected_return_pct, 2, true)}</div>
            </div>
            <div class="small muted">Probability-mix median target · model central path ${fmtPrice(h.central_end, 0)} (${pf(h.central_return_pct, 2, true)})</div>
            <div class="hero-meta">
              <div class="mini-stat"><div class="mini-stat-label">10–90% range</div><div class="mini-stat-value">${fmtPrice(q.p10, 0)} – ${fmtPrice(q.p90, 0)}</div><div class="small muted">${pf(qr.p10, 1, true)} to ${pf(qr.p90, 1, true)}</div></div>
              <div class="mini-stat"><div class="mini-stat-label">Expected move</div><div class="mini-stat-value">±${fnum(h.expected_abs_move_pct, 1)}%</div><div class="small muted">vol ${fnum(h.expected_vol_pct, 1)}%</div></div>
              <div class="mini-stat"><div class="mini-stat-label">Tail risk</div><div class="mini-stat-value">${pct01(h.tails.move_gt_5pct, 1)}</div><div class="small muted">P(move &gt; 5%)</div></div>
            </div>
          </div>
        </div>
        <div class="scenario-row">
          ${h.scenarios.map((sc, i) => `<div class="scenario" data-detail="scenario_base">
            <div class="scenario-top"><span class="scenario-name">${esc(sc.name)}</span><span class="scenario-prob" style="color:${sc.color === "red" ? "var(--red)" : sc.color === "green" ? "var(--green)" : "var(--accent)"}">${pct01(sc.prob, 0)}</span></div>
            <div class="scenario-target">${fmtPrice(sc.target, 0)} <span class="muted">(${pf(sc.return_pct, 1, true)})</span></div>
            <div class="scenario-range">${esc(sc.range)}</div>
          </div>`).join("")}
        </div>
        <div style="margin-top:12px">${note("Distribution = 25% V2 model residuals + 75% historical Nifty base rates. The median is pulled toward Nifty's long-run positive drift while the model central path is near flat; treat probabilities as conservative base-rate risk estimates rather than high-conviction alpha.", "")}</div>
      </section>

      <div class="stack">
        <section class="card">
          <div class="card-head"><div><h3 class="card-title">Market pulse</h3><div class="card-sub">Origin ${fmtDMY(m.origin_date)} · ${esc(m.regime)} regime · trend ${pf(m.trend_dist_pct, 1, true)} vs 200-DMA</div></div>${infoBtn("regime_trend")}</div>
          <div class="metric-grid">
            ${detailCard("Nifty 50", fmtPrice(m.last_close, 0), `${pf(m.change_pct, 2, true)} · ${fmtPrice(m.change_pts, 0)} pts`, null)}
            ${detailCard("RSI (14)", fnum(m.rsi14, 1), m.rsi14 > 70 ? "Overbought" : m.rsi14 < 30 ? "Oversold" : "Neutral zone", "signal_rsi14")}
            ${detailCard("India VIX", fnum(m.vix, 2), `${fnum(m.vix_pct, 0)}th percentile`, "signal_vix_pct")}
            ${detailCard("Breadth >50-DMA", pf(b50, 1), `${m.gainers_breadth_pct}% advancing today`, "signal_breadth_50")}
            ${detailCard("Option PCR", fnum(opt.pcr_oi_near, 2), `near expiry ${esc(D.options.near_expiry || "—")}`, "opt_pcr")}
            ${detailCard("IV skew", pf(opt.iv_skew, 2, true), `ATM IV ${pf(opt.atm_iv, 1)}`, "opt_iv_skew")}
            ${detailCard("FII futures net", fnum(optd.fii_fut_net_ratio, 2), "net long/short ratio", "participant_oi")}
            ${detailCard("FPI 21d flow z", fnum(lastHist.fpi_flow_z, 2), `21d net ${fmtInt(bm.snapshot.fpi_net_21d)} Cr`, "fpi_flows")}
          </div>
        </section>
        <section class="card">
          <div class="card-head"><div><h3 class="card-title">Reliability snapshot</h3><div class="card-sub">Walk-forward 2018–2026 · honest skill vs baselines</div></div>${infoBtn("metric_brier")}</div>
          <div class="stat-strip">
            ${statBox("1M median MAPE", pf(hedge1.median_mape, 2), `flat ${pf(getRow("flat", 21).median_mape, 2)} · gated ${pf(gated1.median_mape, 2)}`)}
            ${statBox("3M median MAPE", pf(ens3.median_mape, 2), `flat ${pf(getRow("flat", 63).median_mape, 2)} · gated ${pf(gated3.median_mape, 2)}`)}
            ${statBox("1M direction", pf(hedge1.end_dir, 1), `±2% hit ${pf(hedge1.hit_2, 1)}`)}
            ${statBox("Probability skill", `${(cal1.brier_skill_score * 100).toFixed(1)}% / ${(cal3.brier_skill_score * 100).toFixed(1)}%`, "Brier skill vs climatology (1M / 3M)")}
          </div>
          <div style="margin-top:10px">${note("The model's edge over a flat/random-walk baseline is <b>modest</b>; probability skill is near zero. Use the <b>range and scenario probabilities</b> as the main output, not the point target.", "amber")}</div>
        </section>
      </div>
    </div>

    <section class="card">
      <div class="card-head">
        <div><h3 class="card-title">Nifty path &amp; forecast fan</h3><div class="card-sub">History (last 80 sessions) + ${esc(h.short_label)} probability bands: 10–90% (outer), 25–75% (inner), median dashed, model central solid. Source: ${esc(h.model_note)}</div></div>
        <div class="card-actions">${infoBtn("expected_range")}</div>
      </div>
      <div class="chart-wrap h-360"><canvas data-chart="overviewFan"></canvas></div>
      <div class="chart-legend">
        <span class="legend-item"><span class="legend-dot" style="background:var(--hist,#c7d7f5)"></span>Actual close</span>
        <span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>Model central path</span>
        <span class="legend-item"><span class="legend-dot" style="background:var(--accent-2)"></span>Distribution median (p50)</span>
        <span class="legend-item"><span class="legend-dot" style="background:rgba(79,209,197,.25)"></span>25–75% / 10–90% range</span>
      </div>
    </section>

    <div class="section-row"><div><h3 class="section-title">Signal evidence — live state</h3><div class="section-sub">Conditional historical forward returns for the current reading of each signal; click any card for full state tables.</div></div><button class="btn ghost small" data-goto="signals">All signals →</button></div>
    <div class="signal-grid">${previewSignals.map(signalCardHTML).join("")}</div>

    <div class="grid grid-2">
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Latest headlines</h3><div class="card-sub">${D.news.summary.recent_count || 0} recent headlines · mean sentiment ${fnum(D.news.summary.recent_mean_sentiment, 2)} · latest ${fmtDMY(D.news.summary.latest_date)}</div></div><button class="btn ghost small" data-goto="news">News &amp; events →</button></div>
        <div class="news-list">${newsPreview.map(n => `<div class="news-item" style="grid-template-columns:56px 1fr">
          <div class="news-sent ${n.sent_norm > 0.05 ? "pos" : n.sent_norm < -0.05 ? "neg" : "neu"}">${n.sent_norm > 0 ? "+" : ""}${fnum(n.sent_norm, 2)}</div>
          <div><div class="news-title">${esc(n.title)}</div><div class="news-meta"><span>${fmtDMY(n.date)}</span><span>·</span><span>${esc(n.source)}</span></div></div></div>`).join("") || note("No headlines available.")}</div>
      </section>
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Options &amp; positioning snapshot</h3><div class="card-sub">Nearest expiry ${esc(D.options.near_expiry || "—")} · ${fnum(opt.near_days, 0)} days</div></div><button class="btn ghost small" data-goto="derivatives">Derivatives →</button></div>
        <div class="metric-grid">
          ${detailCard("Put-call ratio", fnum(opt.pcr_oi_near, 2), opt.pcr_oi_near > 1.2 ? "Put-heavy / fear" : opt.pcr_oi_near < 0.8 ? "Call-heavy" : "Balanced", "opt_pcr")}
          ${detailCard("ATM IV", pf(opt.atm_iv, 1), `term ${pf(opt.iv_term, 2, true)}`, "opt_atm_iv")}
          ${detailCard("Max pain", fmtPrice(D.options.max_pain_strike, 0), `spot ${fmtPrice(D.options.spot, 0)}`, "opt_max_pain")}
          ${detailCard("Futures basis", pf(opt.fut_basis_ann, 1, true), "annualised", "fut_basis")}
        </div>
        <div style="margin-top:10px" class="status-line"><span class="pill blue">Call wall ${fmtPrice(D.options.walls?.call_wall, 0)}</span><span class="pill red">Put wall ${fmtPrice(D.options.walls?.put_wall, 0)}</span><span class="pill amber">Max pain ${fmtPrice(D.options.max_pain_strike, 0)}</span></div>
      </section>
    </div>
  </div>`;
  const container = $("#view-overview");
  container.innerHTML = html;
  CHART_FNS.overviewFan = (canvas) => drawFanChart(canvas, S.data.price_history.slice(-80), S.data.horizons[S.horizon].paths);
  return container;
}

/* ---- Forecast view ---- */
function renderForecast() {
  const D = S.data, h = D.horizons[S.horizon];
  const qKeys = ["p05", "p10", "p25", "p50", "p75", "p90", "p95"];
  const qLabels = { p05: "5th", p10: "10th", p25: "25th", p50: "Median", p75: "75th", p90: "90th", p95: "95th" };
  const html = `
  <div class="stack">
    <div class="card">
      <div class="hero-top">
        <div class="hero-horizon"><div class="hero-label">Horizon & distribution</div>${horizonSegmented()}</div>
        <div class="card-actions">${infoBtn("forecast_engine")}</div>
      </div>
      <div class="small muted" style="margin-top:8px">${esc(h.label)} · origin ${fmtDMY(h.origin_date)} at ${fmtPrice(h.origin_close, 0)} → end ${fmtDMY(h.end_date)} · ${esc(h.model_note)}</div>
    </div>
    <div class="grid grid-2">
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Terminal return distribution</h3><div class="card-sub">${esc(h.short_label)} · ${h.horizon_days} trading sessions · mixture: ${(h.model_weight * 100).toFixed(0)}% model / ${(100 - h.model_weight * 100).toFixed(0)}% climatology</div></div>${infoBtn("forecast_engine")}</div>
        <div class="chart-wrap h-280"><canvas data-chart="distChart"></canvas></div>
        <div class="chart-legend">
          <span class="legend-item"><span class="legend-dot" style="background:var(--green)"></span>Positive returns</span>
          <span class="legend-item"><span class="legend-dot" style="background:var(--red)"></span>Negative returns</span>
          <span class="legend-item" style="color:var(--red)">P10 ${pf(h.quantiles_return_pct.p10, 1, true)}</span>
          <span class="legend-item" style="color:var(--accent)">Median ${pf(h.quantiles_return_pct.p50, 1, true)}</span>
          <span class="legend-item" style="color:var(--green)">P90 ${pf(h.quantiles_return_pct.p90, 1, true)}</span>
        </div>
      </section>
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Probabilities, targets & tails</h3><div class="card-sub">Threshold ±${fnum(h.threshold_pct, 1)}% scales with sqrt(horizon)</div></div></div>
        <div class="metric-grid">
          ${detailCard("P(up)", pct01(h.prob_up, 1), "Probability of positive return", "prob_up")}
          ${detailCard("Median target", fmtPrice(h.median_end, 0), `${pf(h.expected_return_pct, 2, true)} vs origin`, null)}
          ${detailCard("Model central path", fmtPrice(h.central_end, 0), `${pf(h.central_return_pct, 2, true)}`, null)}
          ${detailCard("10–90% range", `${fmtPrice(h.quantiles_price.p10, 0)}–${fmtPrice(h.quantiles_price.p90, 0)}`, `${pf(h.quantiles_return_pct.p10, 1, true)} to ${pf(h.quantiles_return_pct.p90, 1, true)}`, "expected_range")}
          ${detailCard("Expected |move|", `${fnum(h.expected_abs_move_pct, 1)}%`, `expected vol ${fnum(h.expected_vol_pct, 1)}%`, null)}
          ${detailCard("P(|move| > 5%)", pct01(h.tails.move_gt_5pct, 1), `P(|move| > 2%) ${pct01(h.tails.move_gt_2pct, 1)}`, null)}
        </div>
        <div class="form" style="margin-top:10px"></div>
        <div class="scenario-row">${h.scenarios.map(sc => `<div class="scenario" data-detail="scenario_base">
          <div class="scenario-top"><span class="scenario-name">${esc(sc.name)}</span><span class="scenario-prob" style="color:${sc.color === "red" ? "var(--red)" : sc.color === "green" ? "var(--green)" : "var(--accent)"}">${pct01(sc.prob, 0)}</span></div>
          <div class="scenario-target">${fmtPrice(sc.target, 0)} <span class="muted">(${pf(sc.return_pct, 1, true)})</span></div>
          <div class="scenario-range">${esc(sc.range)}</div></div>`).join("")}</div>
      </section>
    </div>
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Quantile forecast fan chart</h3><div class="card-sub">Full horizon path with probability quantiles; hover for point-in-time values.</div></div>${infoBtn("expected_range")}</div>
      <div class="chart-wrap h-360"><canvas data-chart="forecastFan"></canvas></div>
      <div class="chart-legend"><span class="legend-item"><span class="legend-dot" style="background:var(--hist,#c7d7f5)"></span>History</span><span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>Model central</span><span class="legend-item"><span class="legend-dot" style="background:var(--accent-2)"></span>p50</span><span class="legend-item"><span class="legend-dot" style="background:rgba(79,209,197,.25)"></span>50% / 80% / 90% intervals</span></div>
    </section>
    <div class="grid grid-2">
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Quantile table</h3><div class="card-sub">Terminal price and return by quantile</div></div></div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th>Quantile</th><th class="num">Price</th><th class="num">Return vs origin</th></tr></thead><tbody>
          ${qKeys.map(k => `<tr><td>${qLabels[k]}</td><td class="num">${fmtPrice(h.quantiles_price[k], 1)}</td><td class="num ${h.quantiles_return_pct[k] >= 0 ? "good" : "bad"}">${pf(h.quantiles_return_pct[k], 2, true)}</td></tr>`).join("")}
        </tbody></table></div>
      </section>
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Interpretation</h3><div class="card-sub">How to use this view</div></div></div>
        <div class="stack" style="gap:10px">
          <div class="detail-block"><div class="detail-label">Base case</div><div class="detail-text">Median outcome <b>${fmtPrice(h.median_end, 0)}</b> (${pf(h.expected_return_pct, 2, true)}), with a 10–90% range of <b>${fmtPrice(h.quantiles_price.p10, 0)}–${fmtPrice(h.quantiles_price.p90, 0)}</b>. Anything inside that range is statistically ordinary.</div></div>
          <div class="detail-block"><div class="detail-label">How probabilities are built</div><div class="detail-text">25% weight on the V2 model residual distribution around the central path + 75% weight on unconditional historical ${h.horizon_days}-day returns. This conservative mixture anchors probabilities to long-run base rates rather than overconfident model outputs.</div></div>
          <div class="detail-block"><div class="detail-label">Reliability</div><div class="detail-text">Probability calibration and pinball skill vs random-walk climatology are shown in Backtest &amp; calibration. Treat probabilities as near-baseline risk estimates, not high-conviction alpha.</div></div>
        </div>
      </section>
    </div>
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Full path table</h3><div class="card-sub">Click to inspect every forecast date and quantile</div></div></div>
      <details class="collapsible"><summary>Show ${h.paths.length} forecast path rows</summary><div class="collapsible-body">
        <div class="table-wrap" style="max-height:360px;overflow:auto"><table class="data-table"><thead><tr><th>Date</th><th class="num">Central</th><th class="num">p05</th><th class="num">p10</th><th class="num">p25</th><th class="num">p50</th><th class="num">p75</th><th class="num">p90</th><th class="num">p95</th></tr></thead><tbody>
          ${h.paths.map(p => `<tr><td>${fmtDMY(p.date)}</td><td class="num"><b>${fmtPrice(p.central, 0)}</b></td>${["p05","p10","p25","p50","p75","p90","p95"].map(k => `<td class="num">${fmtPrice(p[k], 0)}</td>`).join("")}</tr>`).join("")}
        </tbody></table></div>
      </div></details>
    </section>
  </div>`;
  const c = $("#view-forecast");
  c.innerHTML = html;
  CHART_FNS.distChart = (canvas) => drawDistribution(canvas, h.distribution, h.quantiles_return_pct);
  CHART_FNS.forecastFan = (canvas) => drawFanChart(canvas, D.price_history.slice(-60), h.paths);
  return c;
}

/* ---- Signals view ---- */
function renderSignals() {
  const D = S.data;
  const cats = ["All", ...Array.from(new Set(D.signals.map(s => s.category)))];
  const list = S.signalCat === "All" ? D.signals : D.signals.filter(s => s.category === S.signalCat);
  const strategies = D.backtest.strategies || [];
  const ic = D.backtest.feature_ic || [];
  const html = `
  <div class="stack">
    <div class="card">
      <div class="card-head"><div><h3 class="card-title">Signals &amp; conditional evidence</h3><div class="card-sub">Live reading + how markets historically behaved in the same state. Click any card for full state tables and caveats.</div></div>${infoBtn("forecast_engine")}</div>
      <div class="chip-row">${cats.map(c => `<button class="chip ${S.signalCat === c ? "active" : ""}" data-sigcat="${esc(c)}">${esc(c)}</button>`).join("")}</div>
    </div>
    <div class="signal-grid" id="signalGrid">${list.map(signalCardHTML).join("")}</div>
    <div class="note amber">Signals are <b>descriptive conditional evidence</b>, not causal rules or guaranteed edges. Samples overlap and some states have small n. The winning edge is combining multiple conditions with risk management and checking calibration.</div>

    <div class="section-row"><div><h3 class="section-title">What actually works — systematic evidence</h3><div class="section-sub">Long/flat rules on Nifty daily data, 5bp switch costs, no leverage. Buy &amp; hold is the benchmark.</div></div>${infoBtn("metric_brier")}</div>
    <section class="card">
      <div class="table-wrap"><table class="data-table">
        <thead><tr><th>Period</th><th>Strategy</th><th class="num">CAGR</th><th class="num">Vol</th><th class="num">Sharpe</th><th class="num">Max DD</th><th class="num">Active</th></tr></thead>
        <tbody>${strategies.map(r => `<tr><td>${esc(r.period)}</td><td>${esc(r.strategy)}</td><td class="num">${pf(r.CAGR_pct, 2)}</td><td class="num">${pf(r.Vol_pct, 1)}</td><td class="num">${fnum(r.Sharpe, 2)}</td><td class="num bad">${pf(r.MaxDD_pct, 1)}</td><td class="num">${pf(r.Active_pct, 0)}</td></tr>`).join("")}</tbody>
      </table></div>
      ${note("Trend-following cut max drawdown from ~60% to ~24% over 2007–2026 but gave up CAGR; in 2018–2026 buy &amp; hold had the higher Sharpe. This is exactly why horizon, costs and drawdown matter more than MAPE.", "")}
    </section>

    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Statistical drivers — feature information coefficients</h3><div class="card-sub">Walk-forward eval 2018–2026 forward-return rank IC; top 30 by absolute value. Rank IC near 0.2 = weak but real statistical signal.</div></div></div>
      <details class="collapsible"><summary>Show feature IC table</summary><div class="collapsible-body">
        <div class="table-wrap"><table class="data-table"><thead><tr><th>Feature</th><th>Group</th><th class="num">n</th><th class="num">Pearson IC</th><th class="num">Rank IC</th></tr></thead><tbody>
        ${ic.map(r => `<tr><td class="mono">${esc(r.feature)}</td><td>${esc(r.group)}</td><td class="num">${r.n}</td><td class="num">${fnum(r.pearson_ic, 3)}</td><td class="num ${r.rank_ic > 0 ? "good" : "bad"}">${fnum(r.rank_ic, 3)}</td></tr>`).join("")}
        </tbody></table></div>
      </div></details>
    </section>
  </div>`;
  const c = $("#view-signals");
  c.innerHTML = html;
  return c;
}

/* ---- Derivatives view ---- */
function renderDerivatives() {
  const D = S.data, o = D.options, m = o.metrics, pd = o.metrics_detail;
  const partRows = o.participant_table || [];
  const partBars = [
    { label: "FII futures", val: pd.fii_fut_net_ratio, cls: pd.fii_fut_net_ratio >= 0 ? "green" : "red" },
    { label: "DII futures", val: pd.dii_fut_net_ratio, cls: pd.dii_fut_net_ratio >= 0 ? "green" : "red" },
    { label: "Pro futures", val: pd.pro_fut_net_ratio, cls: pd.pro_fut_net_ratio >= 0 ? "green" : "red" },
    { label: "Client futures", val: pd.client_fut_net_ratio, cls: pd.client_fut_net_ratio >= 0 ? "green" : "red" },
    { label: "FII options", val: pd.fii_opt_bullish_ratio, cls: pd.fii_opt_bullish_ratio >= 0 ? "green" : "red" },
  ];
  const barRows = partBars.map(b => {
    const v = b.val == null ? 0 : b.val;
    const width = Math.min(100, Math.abs(v) * 100);
    return `<div class="bar-row"><div>${esc(b.label)}</div><div class="bar-track"><div class="bar-fill ${b.cls}" style="width:${width}%"></div></div><div class="num" style="text-align:right">${fnum(v, 2)}</div></div>`;
  }).join("");
  const html = `
  <div class="stack">
    <div class="card">
      <div class="card-head"><div><h3 class="card-title">Options &amp; F&amp;O positioning</h3><div class="card-sub">NSE bhavcopy &amp; participant-wise OI · nearest expiry ${esc(o.near_expiry || "—")} (${fnum(m.near_days, 0)}d) · next ${esc(o.next_expiry || "—")}</div></div>${infoBtn("opt_pcr")}</div>
      <div class="metric-grid">
        ${detailCard("Put-call ratio (OI)", fnum(m.pcr_oi_near, 2), `volume PCR ${fnum(m.pcr_vol_near, 2)} · all ${fnum(m.pcr_oi_all, 2)}`, "opt_pcr")}
        ${detailCard("ATM implied vol", pf(m.atm_iv, 1), `call ${pf(m.atm_iv_ce, 1)} · put ${pf(m.atm_iv_pe, 1)}`, "opt_atm_iv")}
        ${detailCard("Put-call IV skew", pf(m.iv_skew, 2, true), `term structure ${pf(m.iv_term, 2, true)}`, "opt_iv_skew")}
        ${detailCard("ATM straddle", pf(m.atm_straddle_pct, 2), "expected expiry move %", "opt_iv_term")}
        ${detailCard("Max pain", fmtPrice(o.max_pain_strike, 0), `gap ${pf(m.max_pain_gap, 2, true)} vs spot`, "opt_max_pain")}
        ${detailCard("Call / put walls", `${fmtPrice(o.walls?.call_wall, 0)} / ${fmtPrice(o.walls?.put_wall, 0)}`, `dist ${pf(m.call_wall_dist, 1, true)} / ${pf(m.put_wall_dist, 1, true)}`, "opt_walls")}
        ${detailCard("Futures basis", pf(m.fut_basis_ann, 1, true), `annualised · OI Δ ${pf(m.fut_oi_chg_pct, 1, true)}`, "fut_basis")}
        ${detailCard("FII futures net", fnum(pd.fii_fut_net_ratio, 2), `FII options ${fnum(pd.fii_opt_bullish_ratio, 2)}`, "participant_oi")}
      </div>
    </div>

    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Option chain open interest by strike</h3><div class="card-sub">Nearby strikes around spot ${fmtPrice(o.spot, 0)} · hover any strike for OI, OI change and option prices</div></div><div class="card-actions"><span class="pill blue">Call wall ${fmtPrice(o.walls?.call_wall, 0)}</span><span class="pill red">Put wall ${fmtPrice(o.walls?.put_wall, 0)}</span><span class="pill amber">Max pain ${fmtPrice(o.max_pain_strike, 0)}</span>${infoBtn("opt_walls")}</div></div>
      <div class="chart-wrap h-320"><canvas data-chart="optOI"></canvas></div>
      <div class="chart-legend"><span class="legend-item"><span class="legend-dot" style="background:var(--blue)"></span>Call OI</span><span class="legend-item"><span class="legend-dot" style="background:var(--red)"></span>Put OI</span><span class="legend-item">Lines: spot / max pain / call wall / put wall</span></div>
    </section>

    <div class="participant-grid">
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Participant-wise open interest</h3><div class="card-sub">Contracts by participant type (NSE EOD)</div></div>${infoBtn("participant_oi")}</div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th>Client</th><th class="num">Fut long</th><th class="num">Fut short</th><th class="num">Call long</th><th class="num">Put long</th><th class="num">Call short</th><th class="num">Put short</th></tr></thead><tbody>
          ${partRows.map(r => `<tr><td><b>${esc(r.client_type)}</b></td><td class="num">${fmtInt(r.future_index_long)}</td><td class="num">${fmtInt(r.future_index_short)}</td><td class="num">${fmtInt(r.option_index_call_long)}</td><td class="num">${fmtInt(r.option_index_put_long)}</td><td class="num">${fmtInt(r.option_index_call_short)}</td><td class="num">${fmtInt(r.option_index_put_short)}</td></tr>`).join("") || `<tr><td colspan="7">Participant OI not available</td></tr>`}
        </tbody></table></div>
      </section>
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Net positioning ratios</h3><div class="card-sub">Long-short imbalance (options: bullish option ratio)</div></div>${infoBtn("participant_oi")}</div>
        <div class="bar-list">${barRows}</div>
        <div class="subtle-divider" style="margin:14px 0"></div>
        <div class="kv-grid">
          <div class="kv"><div class="k">FII futures 21d change</div><div class="v">${fnum(pd.fii_fut_chg21, 3)}</div></div>
          <div class="kv"><div class="k">FII options 21d change</div><div class="v">${fnum(pd.fii_opt_bullish_chg21, 3)}</div></div>
          <div class="kv"><div class="k">Futures OI</div><div class="v">${fmtInt(o.futures?.open_interest)}</div></div>
          <div class="kv"><div class="k">Futures OI Δ</div><div class="v">${fmtInt(o.futures?.chg_oi)}</div></div>
        </div>
      </section>
    </div>

    <div class="grid grid-3">
      <section class="card"><div class="card-head"><div><h3 class="card-title">PCR history</h3><div class="card-sub">Nearest-expiry put/call OI ratio</div></div>${infoBtn("opt_pcr")}</div><div class="chart-wrap h-180"><canvas data-chart="optPcrHist"></canvas></div></section>
      <section class="card"><div class="card-head"><div><h3 class="card-title">IV &amp; skew history</h3><div class="card-sub">ATM IV and put-call skew (%)</div></div>${infoBtn("opt_iv_skew")}</div><div class="chart-wrap h-180"><canvas data-chart="optIvHist"></canvas></div></section>
      <section class="card"><div class="card-head"><div><h3 class="card-title">Futures basis history</h3><div class="card-sub">Annualised nearest-futures basis</div></div>${infoBtn("fut_basis")}</div><div class="chart-wrap h-180"><canvas data-chart="optBasisHist"></canvas></div></section>
    </div>
  </div>`;
  const c = $("#view-derivatives");
  c.innerHTML = html;
  CHART_FNS.optOI = (canvas) => drawOptionOI(canvas, S.data.options.chain, S.data.options.spot, S.data.options.walls);
  const hist = S.data.options.history || [];
  CHART_FNS.optPcrHist = (canvas) => drawSimpleLines(canvas, {
    labels: hist.map(d => d.date),
    series: [{ name: "PCR OI", values: hist.map(d => d.pcr), color: palette().accent, width: 2 }],
    fmtY: (v) => v.toFixed(2), fmtTip: (v) => v.toFixed(3),
  });
  CHART_FNS.optIvHist = (canvas) => drawSimpleLines(canvas, {
    labels: hist.map(d => d.date),
    series: [
      { name: "ATM IV %", values: hist.map(d => d.atm_iv), color: palette().amber },
      { name: "IV skew %", values: hist.map(d => d.iv_skew), color: palette().violet },
    ],
    fmtY: (v) => v.toFixed(1) + "%", fmtTip: (v) => v.toFixed(2) + "%",
  });
  CHART_FNS.optBasisHist = (canvas) => drawSimpleLines(canvas, {
    labels: hist.map(d => d.date),
    series: [{ name: "Basis %", values: hist.map(d => d.basis), color: palette().blue }],
    fmtY: (v) => v.toFixed(1) + "%", fmtTip: (v) => v.toFixed(2) + "%", zeroLine: true,
  });
  return c;
}

/* ---- Constituents & stocks view ---- */
const STOCK_GROUPS = { fin: "Financials", it: "IT", energy: "Energy & Power", consumer: "Consumer", other: "Other / Auto" };
function constituentStocksMerged() {
  const C = S.data.constituents || {};
  const bySym = new Map();
  Object.values(C.horizons || {}).forEach(h => {
    (h.stocks || []).forEach(st => {
      const m = bySym.get(st.symbol) || {
        symbol: st.symbol, name: st.name, industry: st.industry, group: st.group,
        weight_pct: st.weight_pct, origin_close: st.origin_close,
      };
      m[`pred_${h.horizon}`] = st.pred_ret_pct;
      m[`contrib_${h.horizon}`] = st.contribution_pct;
      m[`target_${h.horizon}`] = st.pred_end;
      bySym.set(st.symbol, m);
    });
  });
  return Array.from(bySym.values()).sort((a, b) => b.weight_pct - a.weight_pct);
}
function openConstituentDetail(symbol) {
  const C = S.data.constituents || {};
  const st = constituentStocksMerged().find(x => x.symbol === symbol);
  if (!st) return;
  const rows = Object.values(C.horizons || {}).map(h => `<tr><td>${h.horizon}d</td><td class="num">${fmtPrice(st[`target_${h.horizon}`], 1)}</td>
    <td class="num ${st[`pred_${h.horizon}`] >= 0 ? "good" : "bad"}">${pf(st[`pred_${h.horizon}`], 2, true)}</td>
    <td class="num">${pf(st[`contrib_${h.horizon}`], 3, true)}</td></tr>`).join("");
  const html = `<div class="detail-block"><div class="detail-live">
      <span class="detail-live-val">${fmtPrice(st.origin_close, 1)}</span>
      <span class="pill blue">${fnum(st.weight_pct, 2)}% index weight</span>
      <span class="pill blue">${esc(STOCK_GROUPS[st.group] || st.group)}</span>
    </div><div class="detail-text" style="margin-top:8px">${esc(st.name || st.symbol)} (${esc(st.symbol)}) · ${esc(st.industry || "—")}</div></div>
    <div class="detail-block"><div class="detail-label">Kronos stock forecast</div>
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Horizon</th><th class="num">Pred. end</th><th class="num">Pred. return</th><th class="num">Index contribution</th></tr></thead><tbody>${rows}</tbody></table></div>
    </div>
    <div class="detail-block"><div class="detail-label">Caveats</div><div class="detail-text">Single-sample batched Kronos-base path with the same 256-bar context as the Nifty model. Stock-level forecasts carry large idiosyncratic error; the index contribution is only a cross-check and attribution signal, not a standalone trade recommendation. Contribution = weight × predicted return; weights use point-in-time free-float approximation.</div></div>`;
  openDrawer("Constituent forecast", `${st.symbol} · ${st.name || ""}`, html);
}
function aggregateCard(h) {
  if (!h) return "";
  const rows = constituentStocksMerged();
  const wsum = h.coverage != null ? h.coverage * 100 : rows.reduce((a, r) => a + (r.weight_pct || 0), 0);
  return `<section class="card">
    <div class="card-head"><div><h3 class="card-title">${h.horizon === 21 ? "1-month (21 sessions)" : "3-month (63 sessions)"} stock aggregation</h3>
      <div class="card-sub">${h.n_names} constituents · ${fnum(wsum, 1)}% free-float weight covered · point-in-time membership</div></div></div>
    <div class="metric-grid">
      ${detailCard("Weighted predicted return", pf(h.pred_ret_w_pct, 2, true), `equal-weight ${pf(h.pred_ret_eq_pct, 2, true)} · spread ${pf(h.spread_pct, 2, true)}`)}
      ${detailCard("Covariance-aware range", `${pf(h.p10_pct, 1, true)} to ${pf(h.p90_pct, 1, true)}`, `10–90% aggregate range · median ${pf(h.median_return_pct, 2, true)}`)}
      ${detailCard("Predicted breadth", pf(h.breadth_pct, 1), `weighted ${pf(h.breadth_w_pct, 1)} above zero`)}
      ${detailCard("Cross-sectional dispersion", pf(h.dispersion_pct, 2), `top-5 weight contribution ${pf(h.top5_contrib_pct, 2, true)}`)}
      ${detailCard("Ex-ante index vol", pf(h.daily_vol_ann_pct, 1), `annualised · ${h.horizon}d σ ${pf(h.horizon_sigma_pct, 2)}`)}
      ${detailCard("Average predicted return", pf(rows.reduce((a, r) => a + (r[`pred_${h.horizon}`] || 0), 0) / Math.max(rows.length, 1), 2, true), "simple average across constituents")}
    </div>
  </section>`;
}
function renderConstituents() {
  const c = $("#view-constituents");
  const C = S.data.constituents;
  if (!C || !C.horizons || !Object.keys(C.horizons).length) {
    c.innerHTML = `<div class="stack"><section class="card"><div class="card-head"><div><h3 class="card-title">Constituents &amp; stocks</h3><div class="card-sub">Stock-level Kronos forecasts are not built yet</div></div></div>
      ${note("No live constituent forecast snapshot was found. Refresh the <b>Stock-level Kronos forecasts (live)</b> source in the Refresh center, or run <code>python -m nifty_improve.stock_forecasts --mode live</code> then rebuild the dashboard.")}</section></div>`;
    return c;
  }
  const hs = Object.values(C.horizons).sort((a, b) => a.horizon - b.horizon);
  const h21 = C.horizons["21"], h63 = C.horizons["63"];
  const stocks = constituentStocksMerged();
  const maxAbs = Math.max(0.001, ...stocks.map(s => Math.abs((h21 && s.contrib_21) || 0)));
  const groupRows = Object.keys(STOCK_GROUPS).map(g => {
    const v21 = h21 ? (h21.sector_contrib[g] || 0) : null;
    const v63 = h63 ? (h63.sector_contrib[g] || 0) : null;
    const w = h21 ? (h21.stocks || []).filter(s => s.group === g).reduce((a, s) => a + s.weight_pct, 0) : null;
    return `<tr><td>${esc(STOCK_GROUPS[g])}</td><td class="num">${w != null ? fnum(w, 1) + "%" : "—"}</td>
      <td class="num ${(v21 || 0) >= 0 ? "good" : "bad"}">${pf(v21, 2, true)}</td>
      <td class="num ${(v63 || 0) >= 0 ? "good" : "bad"}">${pf(v63, 2, true)}</td></tr>`;
  }).join("");
  const stockRows = stocks.map((s, i) => {
    const c21 = s.contrib_21, c63 = s.contrib_63;
    const pct = c21 == null ? 0 : clamp(Math.abs(c21) / maxAbs * 100, 4, 100);
    return `<tr class="clickable-row" data-constock="${esc(s.symbol)}">
      <td class="num muted">${i + 1}</td>
      <td><b>${esc(s.symbol)}</b><div class="muted tiny">${esc(s.name || "")}</div></td>
      <td class="muted small">${esc(s.industry || "—")}</td>
      <td class="num">${fnum(s.weight_pct, 2)}%</td>
      <td class="num">${fmtPrice(s.origin_close, 1)}</td>
      <td class="num ${(s.pred_21 || 0) >= 0 ? "good" : "bad"}">${pf(s.pred_21, 2, true)}</td>
      <td class="num">${s.contrib_21 == null ? "—" : `<div class="contrib-cell"><span class="${c21 >= 0 ? "good" : "bad"}">${pf(c21, 3, true)}</span><span class="contrib-track"><span class="contrib-fill ${c21 >= 0 ? "pos" : "neg"}" style="width:${pct}%"></span></span></div>`}</td>
      <td class="num ${(s.pred_63 || 0) >= 0 ? "good" : "bad"}">${pf(s.pred_63, 2, true)}</td>
      <td class="num ${(s.contrib_63 || 0) >= 0 ? "good" : "bad"}">${pf(s.contrib_63, 3, true)}</td>
    </tr>`;
  }).join("");
  c.innerHTML = `
  <div class="stack">
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Stock-level Kronos aggregation</h3>
        <div class="card-sub">Origin ${fmtDMY(C.origin_date)} · each Nifty 50 stock forecast individually, then weighted by free-float weight, predicted breadth, dispersion and sector contribution</div></div></div>
      ${note("Every constituent is forecast independently with batched Kronos-base (256-bar context) and aggregated using point-in-time Nifty 50 membership and free-float weights. The aggregate is a cross-check and attribution layer — raw Kronos paths carry a persistent bearish bias (raw Nifty 1m end bias −3.6% in walk-forward), and the V3 retest showed stock aggregation did not reliably beat the V2 headline model, so the headline probabilities still use the V2 central path and the conservative 25% model / 75% climatology mixture.")}
    </section>
    <div class="grid grid-2">${aggregateCard(h21)}${aggregateCard(h63)}</div>
    <div class="grid grid-constituents">
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Sector contribution bridge</h3><div class="card-sub">Weight × predicted return contribution to the index, by industry group</div></div></div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th>Group</th><th class="num">Weight</th><th class="num">1M contribution</th><th class="num">3M contribution</th></tr></thead><tbody>${groupRows}</tbody></table></div>
      </section>
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">How to read this page</h3><div class="card-sub">Diagnostics, not a deterministic index target</div></div></div>
        <ul class="method-list">
          <li><b>Weighted predicted return</b> — free-float weighted average of the 50 stock forecasts; closest to the index's predicted move.</li>
          <li><b>Equal-weight vs weighted</b> — a positive spread means heavyweights are forecast to lead; negative means broad participation is forecast.</li>
          <li><b>Predicted breadth</b> — share of constituents with positive predicted return; confirms whether the index call is broad or narrow.</li>
          <li><b>Dispersion and range</b> — cross-sectional dispersion plus covariance-aware aggregate uncertainty, not independent-stock noise.</li>
          <li><b>Consistency</b> — after refreshing Nifty prices or any forecast source, refresh <b>Stock-level Kronos forecasts</b> as well so all origins align.</li>
          <li><b>Validation result</b> — V3 stock aggregation did not beat the V2 headline model out-of-sample (best new 1M stock variant 1.82% vs 1.80% median MAPE; 3M 2.91% vs 2.84%; Brier differences negligible). See Backtest &amp; calibration for the full table.</li>
        </ul>
      </section>
    </div>
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Constituent forecasts</h3>
        <div class="card-sub">${stocks.length} stocks · sorted by index weight · click any row for details and caveats</div></div>
        <input class="select-input" id="constSearch" placeholder="Filter symbol / industry…" style="max-width:220px" />
      </div>
      <div class="table-wrap"><table class="data-table constituent-table" id="constTable">
        <thead><tr><th class="num">#</th><th>Stock</th><th>Industry</th><th class="num">Weight</th><th class="num">Last</th>
          <th class="num">1M pred.</th><th class="num">1M contrib.</th><th class="num">3M pred.</th><th class="num">3M contrib.</th></tr></thead>
        <tbody>${stockRows}</tbody>
      </table></div>
      <div class="small muted" style="margin-top:8px">Predicted returns are Kronos single-sample log-return approximations converted to %. Contribution = index weight × predicted return. Historical validation panel covered the top 15 free-float names (~66% of index weight) at every origin; the live page forecasts all 50 current constituents.</div>
    </section>
  </div>`;
  const search = $("#constSearch", c);
  if (search) {
    search.addEventListener("input", () => {
      const q = search.value.trim().toLowerCase();
      $$("#constTable tbody tr", c).forEach(tr => {
        tr.style.display = !q || tr.textContent.toLowerCase().includes(q) ? "" : "none";
      });
    });
  }
  return c;
}

/* ---- Breadth & Macro view ---- */
function renderBreadth() {
  const D = S.data, bm = D.breadth_macro;
  const bc = bm.breadth_cards.map(c => {
    const infoMap = { breadth_50: "breadth_above_50", breadth_adv: "breadth_adv_dec", midcap_rs21: "breadth_above_50", breadth_200: "breadth_above_50", breadth_20: "breadth_above_50", breadth_thrust: "breadth_above_50", breadth_disp: "breadth_above_50" };
    return detailCard(c.label, pf(c.value, 1), c.id === "midcap_rs21" ? "vs Nifty 50 · 21d" : c.id === "breadth_disp" ? "cross-sectional σ" : (c.threshold_good != null ? `strong >${c.threshold_good}% · weak <${c.threshold_bad}%` : ""), infoMap[c.id] || "breadth_above_50");
  }).join("");
  const macroCards = bm.macro_cards.map(m => detailCard(m.label, fnum(m.value, 2), `${pf(m.chg_1d_pct, 2, true)} 1d · ${pf(m.chg_21d_pct, 2, true)} 21d`, null, "", `data-title="${esc(m.label)}" data-text="${esc("Daily close from Yahoo Finance; latest " + m.value + " (" + m.unit + "). Change over 1d and 21d in percent (US10Y uses percentage-point change).")}"`)).join("");
  const html = `
  <div class="stack">
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Market breadth — Nifty 50 constituents</h3><div class="card-sub">49 constituents + Midcap 50 proxy · current membership (minor survivorship bias)</div></div>${infoBtn("breadth_above_50")}</div>
      <div class="metric-grid">${bc}</div>
    </section>
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Breadth history</h3><div class="card-sub">% of Nifty 50 stocks above 50-DMA and 200-DMA, plus % advancing</div></div>${infoBtn("breadth_adv_dec")}</div>
      <div class="chart-wrap h-260"><canvas data-chart="breadthHist"></canvas></div>
      <div class="chart-legend"><span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>% above 50-DMA</span><span class="legend-item"><span class="legend-dot" style="background:var(--accent-2)"></span>% above 200-DMA</span><span class="legend-item"><span class="legend-dot" style="background:var(--amber)"></span>% advancing</span></div>
    </section>
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Macro &amp; global cross-asset</h3><div class="card-sub">Daily closes; US series are lagged one trading day in models</div></div></div>
      <div class="metric-grid">${macroCards}</div>
    </section>
    <div class="grid grid-2">
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Macro history</h3><div class="card-sub">Select a series to inspect the last 180 sessions</div></div>
          <select id="macroSelect" class="select-input">
            <option value="vix">India VIX</option><option value="spx">S&P 500</option><option value="nasdaq">Nasdaq</option>
            <option value="usdinr">USD/INR</option><option value="crude">Crude oil</option><option value="gold">Gold</option>
            <option value="us10y">US 10Y yield</option><option value="dxy">Dollar index</option>
          </select>
        </div>
        <div class="chart-wrap h-240"><canvas data-chart="macroHist"></canvas></div>
      </section>
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Sector relative strength</h3><div class="card-sub">Returns vs Nifty 50; sorted by 21-day relative strength</div></div>${infoBtn("sector_rotation")}</div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th>Sector</th><th class="num">Last</th><th class="num">1D</th><th class="num">21D</th><th class="num">63D</th><th class="num">RS 21D</th><th class="num">RS 63D</th></tr></thead><tbody>
          ${bm.sectors.map(s => `<tr><td>${esc(s.name)}</td><td class="num">${fmtPrice(s.last, 0)}</td><td class="num">${pf(s.ret_1d_pct, 2, true)}</td><td class="num">${pf(s.ret_21d_pct, 2, true)}</td><td class="num">${pf(s.ret_63d_pct, 2, true)}</td><td class="num ${s.rs_21d_pct >= 0 ? "good" : "bad"}">${pf(s.rs_21d_pct, 2, true)}</td><td class="num ${s.rs_63d_pct >= 0 ? "good" : "bad"}">${pf(s.rs_63d_pct, 2, true)}</td></tr>`).join("")}
        </tbody></table></div>
      </section>
    </div>
  </div>`;
  const c = $("#view-breadth");
  c.innerHTML = html;
  const hist = S.data.breadth_macro.history || [];
  CHART_FNS.breadthHist = (canvas) => drawSimpleLines(canvas, {
    labels: hist.map(d => d.date),
    series: [
      { name: "% above 50-DMA", values: hist.map(d => d.breadth_above_50), color: palette().accent },
      { name: "% above 200-DMA", values: hist.map(d => d.breadth_above_200), color: palette().accent2 },
      { name: "% advancing", values: hist.map(d => d.breadth_adv), color: palette().amber, width: 1.3 },
    ],
    fmtY: (v) => v.toFixed(0) + "%", fmtTip: (v) => v.toFixed(1) + "%",
  });
  CHART_FNS.macroHist = (canvas) => {
    const key = S.macroSeries;
    const vals = hist.map(d => d[key]);
    const labelMap = { vix: "India VIX", spx: "S&P 500", nasdaq: "Nasdaq", usdinr: "USD/INR", crude: "Crude", gold: "Gold", us10y: "US 10Y", dxy: "DXY" };
    drawSimpleLines(canvas, {
      labels: hist.map(d => d.date),
      series: [{ name: labelMap[key] || key, values: vals, color: palette().accent, width: 2.2 }],
      fmtY: (v) => v >= 1000 ? nf(v, 0) : nf(v, 2), fmtTip: (v) => nf(v, 2),
    });
  };
  const sel = $("#macroSelect", c);
  if (sel) { sel.value = S.macroSeries; sel.addEventListener("change", () => { S.macroSeries = sel.value; mountCharts(c); }); }
  return c;
}

/* ---- News & Events view ---- */
function newsFiltered() {
  let list = S.data.news.latest || [];
  if (S.newsFilter !== "All") {
    const f = S.newsFilter.toLowerCase();
    list = list.filter(n => {
      if (f === "positive") return n.sent_norm > 0.05;
      if (f === "negative") return n.sent_norm < -0.05;
      return (n.events || []).some(e => e.toLowerCase().includes(f));
    });
  }
  if (S.newsQuery.trim()) {
    const q = S.newsQuery.trim().toLowerCase();
    list = list.filter(n => (n.title + " " + n.source).toLowerCase().includes(q));
  }
  return list;
}
function renderNewsList() {
  const list = newsFiltered();
  const el = $("#newsList");
  if (!el) return;
  const shown = list.slice(0, S.newsLimit);
  el.innerHTML = shown.map(n => `<div class="news-item">
    <div class="news-sent ${n.sent_norm > 0.05 ? "pos" : n.sent_norm < -0.05 ? "neg" : "neu"}">${n.sent_norm > 0 ? "+" : ""}${fnum(n.sent_norm, 2)}</div>
    <div>
      ${n.link ? `<a class="news-title" href="${esc(n.link)}" target="_blank" rel="noopener">${esc(n.title)}</a>` : `<div class="news-title">${esc(n.title)}</div>`}
      <div class="news-meta"><span>${fmtDMY(n.date)}</span><span>·</span><span>${esc(n.source)}</span>${(n.events || []).map(e => `<span class="news-tag">${esc(e.replace("ev_", "").replace(/_/g, " "))}</span>`).join("")}${(n.llm_sent !== null && n.llm_sent !== undefined && isFinite(n.llm_sent)) ? `<span class="news-tag" title="LLM score / confidence">LLM ${n.llm_sent > 0 ? "+" : ""}${fnum(n.llm_sent, 2)} · c${fnum(n.llm_conf, 2)}</span>` : ""}</div>
    </div>
    <span class="pill ${n.sent_norm > 0.05 ? "green" : n.sent_norm < -0.05 ? "red" : "blue"}">${n.sent_norm > 0.05 ? "Positive" : n.sent_norm < -0.05 ? "Negative" : "Neutral"}</span>
  </div>`).join("") || note("No headlines match this filter.");
  const more = $("#newsMore");
  if (more) more.innerHTML = list.length > S.newsLimit ? `<button class="btn ghost small" data-news-more>Show ${Math.min(20, list.length - S.newsLimit)} more (${list.length - shown.length} remaining)</button>` : `<span class="muted small">${list.length} headlines shown</span>`;
}
function renderNews() {
  const D = S.data, n = D.news, sum = n.summary || {};
  const sc = n.score_quality || {};
  const events = Array.from(new Set((n.latest || []).flatMap(x => x.events || []))).slice(0, 8);
  const chips = ["All", "Positive", "Negative", ...events];
  const evRows = (h) => (n.event_study || []).filter(r => String(r.horizon) === h && r.event.startsWith("ev_")).sort((a, b) => (b.diff_vs_baseline_pct || 0) - (a.diff_vs_baseline_pct || 0));
  const eventLabel = (e) => e.replace("ev_", "").replace(/_/g, " ");
  const activeH = S.activeHorizon || "5";
  const activeRows = (n.active_live || []).filter(r => r.rank_ic && r.rank_ic[activeH] != null)
    .sort((a, b) => Math.abs(b.rank_ic[activeH]) - Math.abs(a.rank_ic[activeH])).slice(0, 18);
  const activeTable = activeRows.map(r => {
    const ic = r.rank_ic[activeH], sp = (r.high_low_pct || {})[activeH];
    return `<tr>
      <td><b>${esc(r.label)}</b><div class="muted tiny">${esc(r.group)}</div></td>
      <td class="num">${fmtFactorValue(r.value, r.format)}</td>
      <td class="num ${(r.chg_1d || 0) >= 0 ? "good" : "bad"}">${fmtFactorValue(r.chg_1d, r.format, true)}</td>
      <td class="num ${(r.chg_5d || 0) >= 0 ? "good" : "bad"}">${fmtFactorValue(r.chg_5d, r.format, true)}</td>
      <td class="num"><b>${fnum(ic, 3)}</b></td>
      <td class="num ${(sp || 0) >= 0 ? "good" : "bad"}">${sp != null ? pf(sp, 2, true) : "—"}</td>
      <td><span class="pill ${ic < 0 ? "amber" : "blue"}">${ic < 0 ? "Contrarian / fade" : "Momentum / follow"}</span></td>
    </tr>`;
  }).join("");
  const fi = n.factor_impact || [];
  const impactFeatures = [
    ["news_sent_3d", "Lexicon", "sentiment 3d"],
    ["news_sent_5d", "Lexicon", "sentiment 5d"],
    ["news_count_rel", "Lexicon", "volume vs 21d avg"],
    ["llm_sent_5d", "LLM", "sentiment 5d"],
    ["llm_sent_21d", "LLM", "sentiment 21d"],
    ["llm_rel_count", "LLM", "relevant-headline count"],
  ];
  const impactRows = impactFeatures.map(([f, src, label]) => {
    const rows = fi.filter(r => r.feature === f);
    const get = (h) => rows.find(r => r.horizon === h) || {};
    const ics = [1, 5, 21, 63].map(h => `<td class="num ${(get(h).rank_ic || 0) >= 0 ? "good" : "bad"}">${get(h).rank_ic != null ? fnum(get(h).rank_ic, 3) : "—"}</td>`).join("");
    return `<tr><td><span class="pill ${src === "LLM" ? "blue" : "amber"}">${src}</span></td><td>${esc(label)}</td>${ics}<td class="num">${get(63).high_low_pct != null ? pf(get(63).high_low_pct, 2, true) : "—"}</td></tr>`;
  }).join("");
  const stratNames = { llm_sent_5d: "LLM sentiment 5d", llm_sent_21d: "LLM sentiment 21d", llm_rel_count: "LLM relevant count", news_sent_5d: "Lexicon sentiment 5d", news_count_rel: "Lexicon volume" };
  const stratRows = (n.strategy_summary || []).filter(r => r.horizon === 21 && stratNames[r.feature]).map(r =>
    `<tr><td>${esc(stratNames[r.feature])}</td><td class="num">${r.n_periods}</td><td class="num ${r.total_net_ret_pct >= 0 ? "good" : "bad"}">${pf(r.total_net_ret_pct, 1, true)}</td><td class="num">${fnum(r.ann_sharpe, 2)}</td><td class="num">${fnum(r.t_stat, 2)}</td><td class="num">${pf(r.win_rate_pct, 1)}</td></tr>`).join("");
  const ab = (n.model_ablation || []).filter(r => ["ens_resid", "ens_lex", "ens_llm", "ens_both"].includes(r.variant));
  const abRows = ab.map(r => `<tr><td><b>${esc(r.variant)}</b></td><td class="num">${r.horizon === 21 ? "1M" : "3M"}</td><td class="num">${pf(r.median_mape, 2)}</td><td class="num">${pf(r.end_dir, 1)}</td><td class="num">${pf(r.hit_2, 1)}</td><td class="num">${pf(r.beat_naive, 1)}</td></tr>`).join("");
  const st = (n.short_term || []).filter(r => r.horizon === 5 && ["base", "base_lex", "base_llm", "base_active", "base_both"].includes(r.variant));
  const stRows = st.map(r => `<tr><td><b>${esc(r.variant)}</b></td><td class="num">${pf(r.mae_pct, 3)}</td><td class="num">${pf(r.naive_mae_pct, 3)}</td><td class="num">${pf(r.beat_naive_pct, 1)}</td><td class="num">${pf(r.direction_acc_pct, 1)}</td><td class="num">${fnum(r.pred_actual_corr, 3)}</td><td class="num ${r.ls_mean_pct >= 0 ? "good" : "bad"}">${pf(r.ls_mean_pct, 3, true)}</td></tr>`).join("");
  const latestLLM = (n.llm_daily || []).slice(-1)[0] || {};
  const llm5 = latestLLM.llm_sent_5d, llm21 = latestLLM.llm_sent_21d;
  const llmState = llm21 == null ? "—" : llm21 > 0.025 ? "Positive → contrarian fade zone" : llm21 < -0.025 ? "Negative → contrarian buy zone" : "Neutral";
  const html = `
  <div class="stack">
    <div class="grid grid-3">
      <section class="card"><div class="card-head"><div><h3 class="card-title">News sentiment — lexicon + LLM</h3><div class="card-sub">${fmtInt(sum.total_headlines)} headlines · ${fmtInt(sum.llm_scored || 0)} LLM-scored · 2012–2026 archive + live</div></div>${infoBtn("news_llm")}</div>
        <div class="hero-main" style="grid-template-columns:130px 1fr;margin-top:6px">
          ${gaugeHTML(clamp(((sum.recent_mean_sentiment || 0) + 1) * 50, 0, 100), "Lexicon index", (sum.recent_mean_sentiment || 0) >= 0 ? "var(--green)" : "var(--red)")}
          <div class="stat-strip" style="grid-template-columns:1fr">
            ${statBox("Lexicon recent mean", fnum(sum.recent_mean_sentiment, 3), `${sum.recent_count || 0} headlines · latest ${fmtDMY(sum.latest_date)}`)}
            ${statBox("LLM recent mean", fnum(sum.llm_recent_mean_sentiment, 3), `conf ${fnum(sum.llm_recent_mean_conf, 2)} · ${sum.llm_recent_relevant_count || 0}/${sum.llm_recent_count || 0} relevant`)}
            ${statBox("LLM 21d / 5d signal", `${fnum(llm21, 3)} / ${fnum(llm5, 3)}`, llmState)}
          </div>
        </div>
      </section>
      <section class="card" style="grid-column:span 2"><div class="card-head"><div><h3 class="card-title">Daily sentiment trend</h3><div class="card-sub">Lexicon vs LLM daily/5-day smoothed sentiment (lagged one trading day in models)</div></div></div>
        <div class="chart-wrap h-220"><canvas data-chart="newsSent"></canvas></div>
        <div class="chart-legend"><span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>Lexicon 5d</span><span class="legend-item"><span class="legend-dot" style="background:var(--violet)"></span>Lexicon daily</span><span class="legend-item"><span class="legend-dot" style="background:var(--amber)"></span>LLM 5d</span><span class="legend-item"><span class="legend-dot" style="background:var(--blue)"></span>LLM daily</span></div>
      </section>
    </div>

    <section class="card">
      <div class="card-head"><div><h3 class="card-title">News → forward Nifty return impact</h3><div class="card-sub">Walk-forward eval 2018–2026 · Spearman rank IC by horizon; news features lagged 1 trading day · strict retroactive cutoff</div></div>${infoBtn("news_llm")}</div>
      <div class="grid grid-2">
        <div class="table-wrap"><table class="data-table compact"><thead><tr><th>Source</th><th>Feature</th><th class="num">1D IC</th><th class="num">5D IC</th><th class="num">21D IC</th><th class="num">63D IC</th><th class="num">63D high−low</th></tr></thead><tbody>${impactRows || `<tr><td colspan="7">No impact data</td></tr>`}</tbody></table></div>
        <div>
          <div class="detail-label" style="margin-bottom:6px">Causal contrarian strategy — 21D rebalance, rolling terciles, 5bp costs</div>
          <div class="table-wrap"><table class="data-table compact"><thead><tr><th>Signal</th><th class="num">Periods</th><th class="num">Net total</th><th class="num">Sharpe</th><th class="num">t-stat</th><th class="num">Win</th></tr></thead><tbody>${stratRows || `<tr><td colspan="6">No strategy data</td></tr>`}</tbody></table></div>
          <div class="small muted" style="margin-top:8px">LLM agreement with lexicon: ${fnum((sc.all || {}).corr_with_lexicon, 2)} · LLM relevant share (confidence ≥0.25): ${fnum((sc.all || {}).relevant_share_pct, 1)}% · cutoff audit ${n.cutoff_audit && n.cutoff_audit.audit_passed ? '<span class="pill green">passed</span>' : '<span class="pill amber">n/a</span>'}. LLM 21D edge is modest (t≈1.0) — treat as an experimental overlay, not headline alpha.</div>
        </div>
      </div>
    </section>

    <div class="grid grid-2">
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Causal model ablation — did news improve forecasts?</h3><div class="card-sub">Same 223 V2 origins and causal 5D daily ridge models; strict prior-ended training</div></div></div>
        <div class="detail-label" style="margin-bottom:5px">V2 residual-stack ensembles (eval)</div>
        <div class="table-wrap"><table class="data-table compact"><thead><tr><th>Variant</th><th class="num">H</th><th class="num">Median MAPE</th><th class="num">Direction</th><th class="num">±2% hit</th><th class="num">Beat naive</th></tr></thead><tbody>${abRows || `<tr><td colspan="6">No ablation data</td></tr>`}</tbody></table></div>
        <div class="detail-label" style="margin:10px 0 5px">5D daily causal ridge (eval)</div>
        <div class="table-wrap"><table class="data-table compact"><thead><tr><th>Variant</th><th class="num">MAE</th><th class="num">Naive MAE</th><th class="num">Beat naive</th><th class="num">Direction</th><th class="num">Corr</th><th class="num">L/S mean</th></tr></thead><tbody>${stRows || `<tr><td colspan="7">No short-term data</td></tr>`}</tbody></table></div>
        <div style="margin-top:8px">${note("No news variant reliably beats the V2 headline model or the naive random-walk baseline: V2 central forecast and probability mixture remain unchanged. LLM sentiment is used for live news analysis, relevance scoring and the experimental contrarian overlay.", "")}</div>
      </section>
      <section class="card">
        <div class="card-head"><div><h3 class="card-title">Event study — news event days</h3><div class="card-sub">Forward Nifty return after event-tagged headlines vs baseline</div></div>
          <select id="eventHorizon" class="select-input"><option value="5">5 days</option><option value="21" selected>21 days</option><option value="63">63 days</option></select>
        </div>
        <div id="eventTable" class="table-wrap"></div>
        ${note("Event samples overlap and some events are rare; treat differences as historical context, not causal trading signals.")}
        <div class="card-head" style="margin-top:12px"><div><h3 class="card-title">Event tag frequency</h3><div class="card-sub">How often event tags appear in the latest headline sample</div></div></div>
        <div class="bar-list">${(n.event_counts || []).map(e => `<div class="bar-row"><div>${esc(eventLabel(e.event))}</div><div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, e.count / Math.max(1, Math.max(...n.event_counts.map(x => x.count))) * 100)}%"></div></div><div class="num" style="text-align:right">${e.count}</div></div>`).join("")}</div>
      </section>
    </div>

    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Active factor impulse monitor</h3><div class="card-sub">Live readings at origin (news lagged 1 trading day) + historical 2018–2026 rank IC and high−low tercile forward return spread at selected horizon</div></div>${infoBtn("active_factors")}</div>
      <div class="toolbar">
        <div class="toolbar-left chip-row">${["1", "5", "21", "63"].map(h => `<button class="chip ${activeH === h ? "active" : ""}" data-active-h="${h}">${h === "1" ? "1D" : h === "5" ? "5D" : h === "21" ? "1M" : "3M"}</button>`).join("")}</div>
        <div class="toolbar-right small muted">Top 18 by |rank IC| · negative IC = contrarian/fade</div>
      </div>
      <div class="table-wrap"><table class="data-table compact"><thead><tr><th>Factor</th><th class="num">Reading</th><th class="num">Δ 1D</th><th class="num">Δ 5D</th><th class="num">Rank IC (${activeH === "1" ? "1D" : activeH === "5" ? "5D" : activeH === "21" ? "1M" : "3M"})</th><th class="num">High−low spread</th><th>Historical tilt</th></tr></thead><tbody>${activeTable || `<tr><td colspan="7">No active factor data</td></tr>`}</tbody></table></div>
      <div class="small muted" style="margin-top:8px">Fast factors (US yields, Asia, DII flows, breadth, options) dominate 1D/5D; slower mean-reversion/positioning factors and news sentiment matter more at 21D/63D. Values are model-input features at the latest origin; use as context, not a mechanical rule.</div>
    </section>

    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Latest headlines</h3><div class="card-sub">Lexicon score on the left; LLM score & confidence tag in metadata · click any headline to open the source article</div></div></div>
      <div class="toolbar">
        <div class="toolbar-left chip-row">${chips.map(c => `<button class="chip ${S.newsFilter === c ? "active" : ""}" data-news-filter="${esc(c)}">${esc(c === "All" ? "All" : c.replace("ev_", "").replace(/_/g, " "))}</button>`).join("")}</div>
        <div class="toolbar-right"><input id="newsSearch" class="search-input" placeholder="Search headlines or source…" value="${esc(S.newsQuery)}" /></div>
      </div>
      <div id="newsList" class="news-list"></div>
      <div id="newsMore" style="margin-top:10px;text-align:center"></div>
    </section>
  </div>`;
  const c = $("#view-news");
  c.innerHTML = html;
  const drawEventTable = () => {
    const el = $("#eventTable", c);
    if (!el) return;
    const rows = evRows(S.eventHorizon);
    el.innerHTML = `<table class="data-table compact"><thead><tr><th>Event</th><th class="num">Days</th><th class="num">Mean fwd</th><th class="num">% positive</th><th class="num">Baseline</th><th class="num">Difference</th></tr></thead><tbody>
      ${rows.map(r => `<tr><td>${esc(eventLabel(r.event))}</td><td class="num">${r.n_days}</td><td class="num ${r.mean_fwd_ret_pct >= 0 ? "good" : "bad"}">${pf(r.mean_fwd_ret_pct, 2, true)}</td><td class="num">${fnum(r.pct_positive, 1)}%</td><td class="num">${pf(r.baseline_mean_pct, 2, true)}</td><td class="num ${r.diff_vs_baseline_pct >= 0 ? "good" : "bad"}">${pf(r.diff_vs_baseline_pct, 2, true)}</td></tr>`).join("") || `<tr><td colspan="6">No event study data</td></tr>`}
      </tbody></table>`;
  };
  drawEventTable();
  const sel = $("#eventHorizon", c);
  if (sel) sel.addEventListener("change", () => { S.eventHorizon = sel.value; drawEventTable(); });
  const search = $("#newsSearch", c);
  if (search) search.addEventListener("input", () => { S.newsQuery = search.value; S.newsLimit = 20; renderNewsList(); });
  renderNewsList();
  CHART_FNS.newsSent = (canvas) => drawSimpleLines(canvas, {
    labels: (n.daily || []).map(d => d.date),
    series: [
      { name: "Lexicon 5d", values: (n.daily || []).map(d => d.news_sent_5d), color: palette().accent },
      { name: "Lexicon daily", values: (n.daily || []).map(d => d.news_sent), color: palette().violet, width: 1.2 },
      { name: "LLM 5d", values: (n.daily || []).map(d => d.llm_sent_5d), color: palette().amber, width: 1.8 },
      { name: "LLM daily", values: (n.daily || []).map(d => d.llm_sent), color: palette().blue, width: 1.0 },
    ],
    fmtY: (v) => v.toFixed(2), fmtTip: (v) => v.toFixed(3), zeroLine: true,
  });
  return c;
}

/* ---- Backtest & calibration view ---- */
function renderBacktestTable() {
  const D = S.data;
  const ev = D.backtest.summary || [];
  let rows = ev.slice();
  if (S.backtestHorizon !== "all") rows = rows.filter(r => String(r.horizon) === S.backtestHorizon);
  if (S.backtestPeriod !== "all") rows = rows.filter(r => r.period === S.backtestPeriod);
  const keyVariants = ["raw", "flat", "drift", "gated", "hedge_1m", "resid_all_new_d0.25",
    "resid_brd_d1", "ens_resid", "resid_opt_brd_part_d0.5", "ridge_opt_brd", "ens_resid_ridge"];
  if (!S.backtestShowAll) rows = rows.filter(r => keyVariants.includes(r.variant));
  rows.sort((a, b) => (a.horizon - b.horizon) || (a.period.localeCompare(b.period)) || (a.median_mape - b.median_mape));
  const isRec = (r) => (r.horizon === 21 ? ["hedge_1m", "resid_all_new_d0.25"].includes(r.variant)
    : ["ens_resid", "ridge_opt_brd", "resid_brd_d1"].includes(r.variant));
  const el = $("#btTable");
  if (!el) return;
  el.innerHTML = `<table class="data-table"><thead><tr>
    <th>Variant</th><th class="num">H</th><th>Period</th><th class="num">n</th><th class="num">Median MAPE</th>
    <th class="num">Mean MAPE</th><th class="num">Direction</th><th class="num">±2% hit</th><th class="num">Beat naive</th>
    <th class="num">Bias</th><th class="num">Win vs raw</th></tr></thead><tbody>
    ${rows.map(r => `<tr class="${isRec(r) ? "highlight" : ""}">
      <td><b>${esc(r.variant)}</b>${isRec(r) ? ' <span class="pill green">recommended</span>' : ''}</td>
      <td class="num">${r.horizon === 21 ? "1M" : "3M"}</td><td>${esc(r.period)}</td><td class="num">${r.n}</td>
      <td class="num"><b>${pf(r.median_mape, 2)}</b></td><td class="num">${pf(r.mean_mape, 2)}</td>
      <td class="num">${pf(r.end_dir, 1)}</td><td class="num">${pf(r.hit_2, 1)}</td>
      <td class="num">${pf(r.beat_naive, 1)}</td><td class="num">${pf(r.bias_end, 2, true)}</td>
      <td class="num">${r.win_vs_raw != null ? pf(r.win_vs_raw, 1) : "—"}</td></tr>`).join("")}
  </tbody></table>`;
}
function renderBacktest() {
  const D = S.data, bt = D.backtest, cal1 = bt.calibration.hedge_1m, cal3 = bt.calibration.ens_resid_63;
  const band = bt.band_coverage || [];
  const calCard = (title, cal, id, noteText) => `
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">${esc(title)}</h3><div class="card-sub">Walk-forward eval · n=${cal.n} · ${esc(cal.variant)} horizon ${cal.horizon}d</div></div>${infoBtn("metric_brier")}</div>
      <div class="stat-strip" style="margin-bottom:10px">
        ${statBox("Brier score", fnum(cal.brier, 4), `climatology ${fnum(cal.brier_climatology, 4)}`)}
        ${statBox("Brier skill", pf(cal.brier_skill_score * 100, 2, true), "vs base-rate climatology")}
        ${statBox("80% interval cover", pf(cal.coverage_80, 1), `50% cover ${pf(cal.coverage_50, 1)}`)}
        ${statBox("Pinball skill", pf(cal.pinball_skill_vs_climatology * 100, 2, true), `model ${fnum(cal.pinball_model, 4)}`)}
        ${statBox("Directional acc", pf(cal.directional_accuracy, 1), `ECE ${fnum(cal.ece, 3)}`)}
      </div>
      <div class="chart-wrap h-220"><canvas data-chart="${id}"></canvas></div>
      <div class="chart-legend"><span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>Calibration bins (size ∝ n)</span><span class="legend-item">Dashed line: perfect calibration</span></div>
      ${note(noteText, "amber")}
    </section>`;
  const caseCard = (c, id) => `<section class="card">
    <div class="card-head"><div><h3 class="card-title">${esc(c.title)}</h3><div class="card-sub">${esc(c.description)}</div></div></div>
    <div class="chart-wrap h-240"><canvas data-chart="${id}"></canvas></div>
    <div class="chart-legend"><span class="legend-item"><span class="legend-dot" style="background:var(--hist,#c7d7f5)"></span>Actual</span><span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>V2 hedge</span><span class="legend-item"><span class="legend-dot" style="background:var(--red)"></span>Gated 10/90</span><span class="legend-item"><span class="legend-dot" style="background:var(--muted)"></span>Raw Kronos</span><span class="legend-item"><span class="legend-dot" style="background:var(--violet)"></span>Resid-all-new</span></div>
    <div class="table-wrap" style="margin-top:10px"><table class="data-table"><thead><tr><th>Variant</th><th class="num">MAPE</th><th class="num">End err</th><th class="num">Dir</th><th class="num">±2%</th><th class="num">Band vol</th></tr></thead><tbody>
      ${(c.metrics || []).filter(m => ["raw", "gated", "drift", "flat", "hedge_1m", "resid_all_new_d0.25"].includes(m.variant)).map(m => `<tr class="${["hedge_1m", "resid_all_new_d0.25"].includes(m.variant) ? "highlight" : ""}"><td><b>${esc(m.variant)}</b></td><td class="num">${pf(m.mape, 2)}</td><td class="num">${pf(m.end_err_pct, 2, true)}</td><td class="num">${m.end_dir_hit ? "Yes" : "No"}</td><td class="num">${m.hit_2pct ? "Yes" : "No"}</td><td class="num">${pf(m.band_vol_cover, 1)}</td></tr>`).join("")}
    </tbody></table></div>
  </section>`;
  const strategies = bt.strategies || [];
  const coef = bt.residual_coefficients || [];
  const ft = bt.finetune || [];
  const v3 = bt.v3_summary || [], v3p = bt.v3_prob || [];
  const v3Selected = ["gated", "hedge_1m", "ens_resid", "resid_all_new_d0.25",
    "resid_stock_d0.5", "resid_cbreadth_d0.5", "resid_alt_all_d0.25", "resid_v3_all_d0.25",
    "ens_v3", "ens_v3_broad", "bma_v3"];
  const v3ProbMap = new Map(v3p.filter(r => r.period === "eval").map(r => [`${r.horizon}|${r.variant}`, r]));
  const v3Rows = v3.filter(r => r.period === "eval" && v3Selected.includes(r.variant))
    .sort((a, b) => (a.horizon - b.horizon) || (a.median_mape - b.median_mape));
  const v3Card = v3Rows.length ? `
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">V3 experiment — stock aggregation &amp; Phase-3 data</h3>
        <div class="card-sub">Same 223 causal walk-forward origins. Stock-level Kronos forecasts (point-in-time weighted), global rates/risk, ETFs, stock F&amp;O breadth, option tails, news uncertainty and constituent breadth. BMA blends experts by prior ended-forecast error.</div></div></div>
      <div class="table-wrap"><table class="data-table"><thead><tr>
        <th>Variant</th><th class="num">H</th><th class="num">n</th><th class="num">Median MAPE</th><th class="num">Direction</th>
        <th class="num">±2% hit</th><th class="num">Beat naive</th><th class="num">Brier</th><th class="num">Pinball</th><th class="num">80% cover</th>
      </tr></thead><tbody>
        ${v3Rows.map(r => {
          const p = v3ProbMap.get(`${r.horizon}|${r.variant}`) || {};
          const isV3 = ["resid_stock_d0.5", "resid_cbreadth_d0.5", "resid_alt_all_d0.25", "resid_v3_all_d0.25", "ens_v3", "ens_v3_broad", "bma_v3"].includes(r.variant);
          return `<tr class="${r.variant === "bma_v3" ? "highlight" : ""}">
            <td><b>${esc(r.variant)}</b>${isV3 ? ' <span class="pill blue">v3</span>' : ""}</td>
            <td class="num">${r.horizon === 21 ? "1M" : "3M"}</td><td class="num">${r.n}</td>
            <td class="num"><b>${pf(r.median_mape, 2)}</b></td><td class="num">${pf(r.end_dir, 1)}</td>
            <td class="num">${pf(r.hit_2, 1)}</td><td class="num">${pf(r.beat_naive, 1)}</td>
            <td class="num">${p.brier != null ? fnum(p.brier, 3) : "—"}</td>
            <td class="num">${p.pinball != null ? fnum(p.pinball, 2) : "—"}</td>
            <td class="num">${p.cover_80 != null ? pf(p.cover_80, 1) : "—"}</td></tr>`;
        }).join("")}
      </tbody></table></div>
      ${note("V3 blocks are kept only where they improve out-of-sample probabilistic and path metrics; otherwise the V2 model remains the live central forecast. The table is shown in full so negative or mixed evidence is visible.", "")}
    </section>` : "";
  const html = `
  <div class="stack">
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Model performance — walk-forward results</h3><div class="card-sub">223 daily origins (2018–2026 eval: 73 1M, 36 3M; dev before 2018). Losses trained strictly on forecasts with end_date ≤ origin.</div></div>${infoBtn("metric_median_mape")}</div>
      <div class="toolbar">
        <div class="toolbar-left">
          <select id="btHorizon" class="select-input"><option value="all">All horizons</option><option value="21">1 month (21d)</option><option value="63">3 months (63d)</option></select>
          <select id="btPeriod" class="select-input"><option value="eval">Evaluation 2018–2026</option><option value="dev">Development</option><option value="all">All periods</option></select>
          <label class="small muted" style="display:flex;align-items:center;gap:6px"><input type="checkbox" id="btAll" /> Show all variants</label>
        </div>
        <div class="toolbar-right small muted">Recommended highlighted in teal</div>
      </div>
      <div id="btTable" class="table-wrap"></div>
      ${note("Key result: 1M adaptive hedge median MAPE 1.80% vs 1.88% gated (flat 1.86%); 3M residual ensemble 2.86% vs 3.42% gated and raw 5.04%. Edge over flat/random-walk is modest — use ranges and scenarios.", "amber")}
    </section>
    ${v3Card}

    <div class="section-row"><div><h3 class="section-title">Probability calibration</h3><div class="section-sub">Is P(up) actually informative? Brier skill near zero means barely better than base rates — shown openly.</div></div></div>
    <div class="grid grid-2">
      ${calCard("1-month probability calibration", cal1, "calib21", "Brier skill is ~0.2% — essentially no directional alpha beyond base rates. The 80% interval covers ~86% of outcomes.")}
      ${calCard("3-month probability calibration", cal3, "calib63", "Brier skill ~1.4% and 80% coverage ~84%; direction 69% on n=32 but small sample. Still modest evidence.")}
    </div>
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Conditional band coverage (10–90% intervals)</h3><div class="card-sub">Global vs volatility-scaled vs regime-conditioned prior residuals</div></div>${infoBtn("metric_coverage")}</div>
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Period</th><th class="num">H</th><th class="num">n</th><th class="num">Global path</th><th class="num">Global end</th><th class="num">Global width</th><th class="num">Vol path</th><th class="num">Vol end</th><th class="num">Vol width</th><th class="num">Regime path</th><th class="num">Regime end</th><th class="num">Regime width</th></tr></thead><tbody>
        ${band.map(r => `<tr><td>${esc(r.period)}</td><td class="num">${r.horizon === 21 ? "1M" : "3M"}</td><td class="num">${r.n}</td><td class="num">${pf(r.global_path, 1)}</td><td class="num">${pf(r.global_end, 1)}</td><td class="num">${pf(r.global_width, 1)}</td><td class="num">${pf(r.vol_path, 1)}</td><td class="num">${pf(r.vol_end, 1)}</td><td class="num">${pf(r.vol_width, 1)}</td><td class="num">${pf(r.regime_path, 1)}</td><td class="num">${pf(r.regime_end, 1)}</td><td class="num">${pf(r.regime_width, 1)}</td></tr>`).join("")}
      </tbody></table></div>
    </section>

    <div class="section-row"><div><h3 class="section-title">Case studies — what works and what breaks</h3><div class="section-sub">November was a regime-break failure; December tracked actuals closely through 18 Dec.</div></div></div>
    <div class="grid grid-2">${(bt.cases || []).map((c, i) => caseCard(c, i === 0 ? "caseNov" : "caseDec")).join("")}</div>

    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Systematic strategy evidence</h3><div class="card-sub">Long/flat rules, 5bp switch costs, no leverage</div></div></div>
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Period</th><th>Strategy</th><th class="num">CAGR</th><th class="num">Vol</th><th class="num">Sharpe</th><th class="num">MaxDD</th><th class="num">Active</th></tr></thead><tbody>
        ${strategies.map(r => `<tr><td>${esc(r.period)}</td><td>${esc(r.strategy)}</td><td class="num">${pf(r.CAGR_pct, 2)}</td><td class="num">${pf(r.Vol_pct, 1)}</td><td class="num">${fnum(r.Sharpe, 2)}</td><td class="num bad">${pf(r.MaxDD_pct, 1)}</td><td class="num">${pf(r.Active_pct, 0)}</td></tr>`).join("")}
      </tbody></table></div>
    </section>

    <details class="collapsible"><summary>Top residual-model feature coefficients (in-sample, standardized)</summary><div class="collapsible-body">
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Feature</th><th class="num">Coefficient</th></tr></thead><tbody>
        ${coef.slice(0, 25).map(r => `<tr><td class="mono">${esc(r.feature)}</td><td class="num">${fnum(r.coef, 4)}</td></tr>`).join("")}
      </tbody></table></div>
    </div></details>

    ${ft.length ? `<details class="collapsible"><summary>Fine-tuning experiment — Kronos-base on Nifty daily</summary><div class="collapsible-body">
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Variant</th><th class="num">H</th><th class="num">Median MAPE</th><th class="num">Direction</th><th class="num">±2% hit</th><th class="num">Bias</th></tr></thead><tbody>
        ${ft.map(r => `<tr><td>${esc(r.variant)}</td><td class="num">${r.horizon === 21 ? "1M" : "3M"}</td><td class="num">${pf(r.median_mape, 2)}</td><td class="num">${pf(r.end_dir, 1)}</td><td class="num">${pf(r.hit_2, 1)}</td><td class="num">${pf(r.bias_end, 2, true)}</td></tr>`).join("")}
      </tbody></table></div>
      ${note("Fine-tuning reduced raw 1M MAPE from 4.32% to 2.52% but hurt direction and did not beat the gated overlay. It is not used as the central model.")}
    </div></details>` : ""}
  </div>`;
  const c = $("#view-backtest");
  c.innerHTML = html;
  const hSel = $("#btHorizon", c), pSel = $("#btPeriod", c), aChk = $("#btAll", c);
  if (hSel) { hSel.value = S.backtestHorizon; hSel.addEventListener("change", () => { S.backtestHorizon = hSel.value; renderBacktestTable(); }); }
  if (pSel) { pSel.value = S.backtestPeriod; pSel.addEventListener("change", () => { S.backtestPeriod = pSel.value; renderBacktestTable(); }); }
  if (aChk) { aChk.checked = S.backtestShowAll; aChk.addEventListener("change", () => { S.backtestShowAll = aChk.checked; renderBacktestTable(); }); }
  renderBacktestTable();
  CHART_FNS.calib21 = (canvas) => drawCalibration(canvas, cal1);
  CHART_FNS.calib63 = (canvas) => drawCalibration(canvas, cal3);
  if (bt.cases && bt.cases[0]) CHART_FNS.caseNov = (canvas) => drawCaseChart(canvas, bt.cases[0]);
  if (bt.cases && bt.cases[1]) CHART_FNS.caseDec = (canvas) => drawCaseChart(canvas, bt.cases[1]);
  return c;
}

/* ---- Methodology & data view ---- */
function renderMethodology() {
  const D = S.data, m = D.methodology;
  const details = Object.entries(D.details).sort((a, b) => a[1].title.localeCompare(b[1].title));
  const html = `
  <div class="stack">
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">${esc(m.title)}</h3><div class="card-sub">Transparent methodology, data sources and known limitations</div></div></div>
      <p class="detail-text">${esc(m.summary)}</p>
      <div class="note amber" style="margin-top:10px">${esc(D.meta.disclaimer)}</div>
    </section>
    <div class="stack">
      ${m.sections.map(s => `<details class="collapsible" ${s.heading === "What the evidence shows" ? "open" : ""}><summary>${esc(s.heading)}</summary><div class="collapsible-body"><div class="detail-text">${esc(s.body)}</div></div></details>`).join("")}
    </div>
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Data sources &amp; coverage</h3><div class="card-sub">Everything in the dashboard is cached locally; rebuild with <code>python nifty_v2_prepare.py</code> + <code>python -m nifty_dashboard.build_data</code></div></div></div>
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Dataset</th><th>Source / vendor</th><th>Cadence</th><th>Latest</th><th>Coverage / notes</th><th>Used for</th></tr></thead><tbody>
        ${D.data_sources.map(s => `<tr><td><b>${esc(s.name)}</b></td><td class="wrap">${esc(s.vendor)}</td><td>${esc(s.cadence)}</td><td>${fmtDMY(s.latest)}</td><td class="wrap">${esc(s.coverage)}</td><td class="wrap">${esc(s.used_for)}</td></tr>`).join("")}
      </tbody></table></div>
    </section>
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Reproducibility &amp; commands</h3><div class="card-sub">Run from the repository root with the project virtual environment</div></div></div>
      ${codeBlock(`# 1. Build / refresh V2 data (prices, breadth, options bhavcopy, participant OI, flows)\npython nifty_v2_prepare.py\n\n# 2. V3 data: constituents, Phase-3 alt data, stock aggregation (and optional batched stock Kronos)\npython nifty_v3_prepare.py\npython nifty_v3_prepare.py --stock-history --stock-cases --stock-live\n\n# 3. LLM news sentiment scoring (OpenCode Go) and news/active-factor backtest\npython -m nifty_improve.llm_sentiment --mode score\npython nifty_news_backtest.py\n\n# 4. Re-run walk-forward retests and case validation\npython nifty_v2_backtest.py\npython nifty_v2_case_validation.py\npython nifty_v3_backtest.py\n\n# 5. Rebuild dashboard dataset\npython -m nifty_dashboard.build_data\n\n# 6. Launch the dashboard\npython run_dashboard.py --port 5055`)}
    </section>
    <section class="card">
      <div class="card-head"><div><h3 class="card-title">Glossary — all metrics, signals &amp; data</h3><div class="card-sub">Click any topic to open a detailed explanation with source and caveats</div></div></div>
      <div class="kv-grid">${details.map(([k, d]) => `<div class="kv clickable" data-detail="${esc(k)}"><div class="k">${esc(d.title)}</div><div class="v" style="font-size:12px;font-weight:500;color:var(--muted)">${esc((d.definition || "").slice(0, 100))}…</div></div>`).join("")}</div>
    </section>
  </div>`;
  const c = $("#view-methodology");
  c.innerHTML = html;
  return c;
}

function renderView(view) {
  if (view === "overview") return renderOverview();
  if (view === "forecast") return renderForecast();
  if (view === "signals") return renderSignals();
  if (view === "derivatives") return renderDerivatives();
  if (view === "constituents") return renderConstituents();
  if (view === "breadth") return renderBreadth();
  if (view === "news") return renderNews();
  if (view === "backtest") return renderBacktest();
  if (view === "methodology") return renderMethodology();
}
function rerenderActiveView() {
  S.rendered[S.view] = true;
  renderView(S.view);
  const el = $(`#view-${S.view}`);
  if (el) requestAnimationFrame(() => mountCharts(el));
}

/* ---------------- top level ---------------- */
function renderTopbar() {
  const D = S.data, m = D.market;
  $("#topClose").textContent = fmtPrice(m.last_close, 0);
  const chg = $("#topChange");
  chg.textContent = `${pf(m.change_pct, 2, true)} (${pf(m.change_pts, 0, true).replace("%", " pts")})`;
  chg.className = "ticker-chg " + (m.change_pct >= 0 ? "up" : "down");
  const reg = $("#topRegime");
  reg.textContent = `${m.regime.toUpperCase()} · ${pf(m.trend_dist_pct, 1, true)} vs 200DMA`;
  reg.className = "regime-pill " + m.regime;
  $("#sideOrigin").textContent = `${fmtDMY(m.origin_date)} · ${fmtPrice(m.last_close, 0)}`;
  $("#sideUpdated").textContent = `Updated ${fmtDMYDateTime(D.meta.generated_at)}`;
  $("#footStamp").textContent = fmtDMYDateTime(D.meta.generated_at);
}
function showToast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2400);
}

async function loadData(showLoader = false) {
  const res = await fetch("/api/data?ts=" + Date.now());
  if (!res.ok) throw new Error("HTTP " + res.status);
  S.data = await res.json();
  S.rendered = {};
  renderTopbar();
  // reset all view containers
  ["overview", "forecast", "signals", "derivatives", "constituents", "breadth", "news", "backtest", "methodology"].forEach(v => { const el = $("#view-" + v); if (el) el.innerHTML = ""; });
  switchView(S.view);
}

function bindEvents() {
  // nav
  $("#nav").addEventListener("click", e => {
    const btn = e.target.closest(".nav-item"); if (!btn) return;
    switchView(btn.dataset.view);
  });
  $("#menuBtn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
  $("#themeToggle").addEventListener("click", () => setTheme(S.theme === "dark" ? "light" : "dark"));
  $("#detailsBtn").addEventListener("click", openGlossary);
  $("#refreshBtn").addEventListener("click", openSyncDrawer);
  $("#drawerClose").addEventListener("click", closeDrawer);
  $("#drawerBackdrop").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", e => { if (e.key === "Escape") closeDrawer(); });

  // delegated clicks
  document.addEventListener("click", e => {
    const t = e.target;
    // info button first
    const info = t.closest("[data-detail]");
    const sig = t.closest("[data-signal]");
    const goto = t.closest("[data-goto]");
    const hz = t.closest("[data-horizon]");
    const chip = t.closest("[data-sigcat]");
    const nfBtn = t.closest("[data-news-filter]");
    const more = t.closest("[data-news-more]");
    const syncAction = t.closest("[data-sync-action]");
    const syncSource = t.closest("[data-sync-source]");
    const syncRefresh = t.closest("[data-sync-refresh]");
    const constock = t.closest("[data-constock]");
    const activeH = t.closest("[data-active-h]");
    if (activeH) { S.activeHorizon = activeH.dataset.activeH; renderView("news"); return; }
    if (constock) { openConstituentDetail(constock.dataset.constock); return; }
    if (syncSource) { triggerSourceRefresh(syncSource.dataset.syncSource); return; }
    if (syncAction) { triggerSyncAction(syncAction.dataset.syncAction); return; }
    if (syncRefresh) { refreshSyncView(); showToast("Status refreshed"); return; }
    if (goto) { switchView(goto.dataset.goto); return; }
    if (hz) { S.horizon = hz.dataset.horizon; rerenderActiveView(); return; }
    if (chip) { S.signalCat = chip.dataset.sigcat; renderView("signals"); requestAnimationFrame(() => mountCharts($("#view-signals"))); return; }
    if (nfBtn) { S.newsFilter = nfBtn.dataset.newsFilter; S.newsLimit = 20; renderView("news"); requestAnimationFrame(() => mountCharts($("#view-news"))); return; }
    if (more) { S.newsLimit += 20; renderNewsList(); return; }
    if (sig) { openSignalDetail(sig.dataset.signal); return; }
    if (info) { openDetail(info.dataset.detail, info); return; }
  });
  // close detail drawer links inside drawer
  $("#drawerBody").addEventListener("click", e => {
    const d = e.target.closest("[data-detail]");
    if (d) openDetail(d.dataset.detail, d);
  });
}

async function init() {
  const saved = localStorage.getItem("kronos-theme");
  const prefersLight = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
  setTheme(saved || (prefersLight ? "light" : "dark"));
  const initialView = (location.hash || "").replace("#", "");
  if (PAGE_TITLES[initialView]) S.view = initialView;
  bindEvents();
  window.addEventListener("hashchange", () => {
    const v = (location.hash || "").replace("#", "");
    if (PAGE_TITLES[v] && v !== S.view) switchView(v);
  });
  try {
    await loadData(true);
    $("#loading").classList.add("hidden");
    $("#app").style.visibility = "visible";
    // detect a background job already running (or last completed job) from the server
    try {
      const r = await fetch("/api/jobs/current?ts=" + Date.now(), { cache: "no-store" });
      const data = await r.json();
      if (data.job && data.job.status !== "running") {
        S.lastHandledJob = `${data.job.id}:${data.job.finished_at}`;
        S.lastHandledError = data.job.id;
      }
      applyJob(data.job);
      if (data.running) startSyncPolling();
    } catch (e) { /* ignore */ }
  } catch (err) {
    $("#loading").classList.add("hidden");
    $("#errorScreen").classList.remove("hidden");
    $("#errorText").textContent = String(err && err.message ? err.message : err);
  }
}
document.addEventListener("DOMContentLoaded", init);
