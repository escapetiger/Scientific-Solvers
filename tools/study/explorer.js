"use strict";

const byId = id => document.getElementById(id);
const study = JSON.parse(byId("observations").textContent);
const names = {
  classical: "Classical", neural: "Neural", corrected: "Global correction",
  hybrid: "Hybrid", no_partition: "No partition", no_gate: "No direct gate",
  no_correction: "Skip correction", cold_correction: "Cold correction", no_fallback: "No recovery"
};
const families = {poisson: "Poisson", heat: "Heat", transport: "Transport"};
const profiles = {id: "ID", ood_parameter: "Parameter", ood_condition: "Condition", ood_geometry: "Geometry"};
const tones = {classical: "#384b66", neural: "#be5931", corrected: "#4877cb", hybrid: "#007a69"};
const metrics = {
  error: ["Mean error (percentage points)", 100],
  pass: ["Pass rate (percentage points)", 100],
  warm_median_ms: ["Median warm latency (ms)", 1],
  warm_mean_seconds: ["Mean warm latency (ms)", 1000],
  direct: ["Direct acceptance (percentage points)", 100],
  corrected: ["Correction (percentage points)", 100],
  fallback: ["Fallback (percentage points)", 100],
  sweeps: ["Mean sweeps", 1],
  subsolves: ["Mean local solves", 1],
  correction_steps: ["Correction steps", 1],
  fallback_steps: ["Recovery steps", 1],
  partition_steps: ["Partition steps", 1]
};
const shifts = {
  poisson: ["training ranges", "low or high conductivity", "nonzero boundary", "rectangular domain"],
  heat: ["training ranges", "higher diffusivity", "shifted initial and ambient temperature", "rectangular domain"],
  transport: ["both velocity signs", "higher speed magnitude", "third harmonic", "longer period"]
};
const state = {family: "poisson", profile: "id", queries: 1000};
const text = (id, value) => { byId(id).textContent = value; };
const format = (v, digits = 2) => v == null ? "—" : v.toLocaleString("en-US", {maximumFractionDigits: digits, minimumFractionDigits: digits});
const percent = (v, digits = 2) => v == null ? "—" : format(100 * v, digits) + "%";
const interval = (v, f) => v == null ? "—" : f(v[0]) + " to " + f(v[1]);
const ratio = r => r.denominator ? r.count + "/" + r.denominator : "—";
const label = (name, route) => '<span aria-hidden="true" class="swatch" style="--c:' + tones[route] + '"></span>' + name;
const html = (id, value) => { byId(id).innerHTML = value; };
const row = (key, values) => '<tr><th scope="row">' + key + '</th>' + values.map(v => '<td>' + v + '</td>').join('') + '</tr>';
const tag = (value, warning) => '<span class="pill' + (warning ? ' warn' : '') + '">' + value + '</span>';
const measured = r => r.family === state.family && r.profile === state.profile;
const primary = () => study.cells.filter(measured);
const growth = k => k === 1 ? "query" : "queries";

function select(key, options) {
  const panel = byId(key);
  for (const [value, title] of Object.entries(options)) {
    if (!study.cells.some(r => r[key] === value)) continue;
    const button = document.createElement("button");
    button.textContent = title;
    button.dataset.value = value;
    button.type = "button";
    button.addEventListener("click", () => { state[key] = value; render(); });
    panel.append(button);
  }
}

function signed(v) {
  if (v == null) return "—";
  if (v === 0) return "0";
  const x = Math.abs(v);
  return (v > 0 ? "+" : "−") + (x < 0.0001 ? x.toExponential(2) : format(x, x < 0.01 ? 5 : 3));
}

function showEffects() {
  const key = byId("metric").value;
  const scale = metrics[key][1];
  html("effects", study.contrasts.filter(measured).map(r => {
    const d = r[key];
    const direction = r.directions[key];
    const title = names[r.left] + " − " + names[r.right];
    const sign = d.value == null ? null : d.value * scale;
    return row(title, [d.n, signed(sign), interval(d.interval, n => signed(n * scale)),
      tag(direction, ["inconclusive", "insufficient"].includes(direction))]);
  }).join(""));
}

function showCosts() {
  const count = state.queries;
  const records = primary();
  const values = records.map(r => {
    const cost = r.lifecycle;
    return cost.costs == null ? null : cost.first_total_seconds + (count - 1) * cost.warm_seconds;
  });
  const slowest = Math.max(...values.filter(v => v != null));
  byId("volume").setAttribute("aria-valuetext", count + " " + growth(count));
  html("cost-bars", records.map((r, i) => {
    const pct = values[i] == null ? 0 : values[i] * 100 / slowest;
    const width = Math.min(100, pct);
    const color = tones[r.method];
    const passed = r.pass.count === r.n;
    const note = passed ? "" : ' <span class="warn">Missed target</span>';
    return '<div class="mini"><span>' + names[r.method] + note + '</span><b>' +
      (values[i] == null ? "—" : format(values[i]) + ' s') +
      '</b></div><div class="track" aria-hidden="true"><i style="--c:' + color + ';width:' + width + '%"></i></div>';
  }).join(""));
  html("charges", records.map(r => {
    const c = r.lifecycle;
    const fees = Object.values(c.charges).reduce((a,b) => a+b, 0);
    const breakEven = r.method === "classical" ? "Baseline" :
      c.crossing == null ? "—" : format(c.crossing, 0) + (c.both_meet_all ? "" : " *");
    return row(names[r.method], [format(fees),breakEven]);
  }).join("") + '<tr><td colspan="3">* Arithmetic crossover with a quality difference.</td></tr>');
  const eligible = values.map((v, i) => [v,records[i]]).filter(([v,r]) => v != null && r.pass.count === r.n);
  eligible.sort(([a],[b]) => a-b);
  text("cost-note", !eligible.length ? "No route has complete passing and timing evidence." :
    "At " + format(count,0) + " " + growth(count) + ", " + names[eligible[0][1].method] +
    " has the lowest projected time among routes that passed every group here.");
}

function render() {
  for (const k of ["family", "profile"]) {
    for (const b of byId(k).querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.value === state[k]));
  }
  const records = primary();
  const hybrid = records.find(r => r.method === "hybrid");
  const baseline = records.find(r => r.method === "classical");
  const at = Object.keys(profiles).indexOf(state.profile);
  const target = at === 0 ? 0.05 : 0.10;
  const score = state.family === "poisson" ? "Steady relative L² error" : "Maximum post-initial relative L² error";
  text("context", families[state.family] + " · " + shifts[state.family][at] + " · " + hybrid.n +
    " paired " + (hybrid.n === 1 ? "group" : "groups") + " · " + score + " ≤ " + percent(target,0));
  html("cards", [
    ["Hybrid passes",ratio(hybrid.pass),"Target " + percent(target,0) + " or less"],
    ["Worst hybrid error",percent(hybrid.worst,3),hybrid.error_mean.n + " measurable"],
    ["Warm hybrid time",format(hybrid.warm_median_ms.value) + " ms","Median per query"],
    ["Direct accepts",ratio(hybrid.direct),hybrid.corrections + " corrections · " + hybrid.fallbacks + " fallbacks"]
  ].map(([key,v,caption]) => '<div class="card"><dt>' + key + '</dt><dd>' + v + '</dd><small>' + caption + '</small></div>').join(""));
  html("results",records.map(r => row(label(names[r.method],r.method),[
    '<span class="' + (r.pass.count === r.n ? 'rate' : 'warn') + '">' + ratio(r.pass) + '</span>',
    interval(r.pass.wilson,x => percent(x,1)),percent(r.error_median.value,3),percent(r.worst,3),
    format(r.cold_median_ms.value,1),format(r.warm_median_ms.value),format(r.warm_p95_ms.value)
  ])).join(""));
  html("uncertainty",records.map(r => row(names[r.method],[
    format(r.first_use_median_ms.value == null ? null : r.first_use_median_ms.value/1000),
    percent(r.error_mean.value,3),interval(r.error_mean.interval,x => percent(x,3)),
    interval(r.warm_median_ms.interval,x => format(x)),format(r.peak_bytes/1048576,1)
  ])).join(""));
  const diff = study.contrasts.find(r => measured(r) && r.left === "hybrid" && r.right === "classical");
  const baseMs = baseline.warm_median_ms.value;
  const ms = hybrid.warm_median_ms.value;
  const comparison = baseMs && ms ? "Hybrid median latency is " + format(ms/baseMs) + "× the classical median. " : "";
  text("trade-off",comparison + "The median paired difference is " + signed(diff.warm_median_ms.value) + " ms (" + diff.directions.warm_median_ms + ").");
  const events = [
    ["Direct acceptance",hybrid.direct.count,hybrid.n],
    ["Correction attempted",hybrid.corrections,hybrid.n],
    ["Fallback attempted",hybrid.fallbacks,hybrid.n],
    ["Accepted at runtime",hybrid.accepted,hybrid.n],
    ["False among accepted",hybrid.false_per_accepted.count,hybrid.accepted],
    ["False among direct",hybrid.false_per_direct.count,hybrid.direct.count],
    ["Unverified",hybrid.unverified,hybrid.n]
  ];
  html("policy",events.map(([event,n,d]) => row(event,[d ? n + "/" + d : "—",percent(d ? n/d : null,1)])).join(""));
  text("policy-note","Actions can overlap within one query. A dash indicates no estimate. Accepted fields missing offline verification total " + hybrid.accepted_missing + ".");
  const times = Object.entries(hybrid.stage_mean_seconds).sort((a,b) => b[1]-a[1]);
  const total = times.reduce((a,[,v]) => a+v,0);
  html("stages",times.map(([name,v]) => row(name.replaceAll("_"," "),[format(v*1000,3),percent(v/total,1)])).join(""));
  const stress = new Map();
  for (const r of study.interventions.filter(r => r.family === state.family)) {
    const id = [r.method,r.intervention,r.execution,r.validation].join("/");
    const group = stress.get(id) || {...r,n:0,problems:0};
    group.n += 1;
    group.problems += r.issues.length;
    stress.set(id,group);
  }
  html("stress",[...stress.values()].map(r => row(r.intervention,[
    names[r.method],r.execution,r.validation,r.n,tag(r.problems,r.problems !== 0)
  ])).join(""));
  showCosts();
  showEffects();
}

for (const [metric,[title]] of Object.entries(metrics)) byId("metric").add(new Option(title,metric));
byId("metric").addEventListener("change",showEffects);
byId("queries").addEventListener("input",event => {
  const q = Number(event.target.value);
  if (!Number.isInteger(q) || q < 1 || q > 1000000) return;
  state.queries = q;
  byId("volume").value = Math.log10(q);
  showCosts();
});
byId("queries").addEventListener("change",event => {event.target.value = state.queries;});
byId("volume").addEventListener("input",event => {
  state.queries = Math.round(10 ** Number(event.target.value));
  byId("queries").value = state.queries;
  showCosts();
});
for (let i=0;i<28;i++) {
  const path = document.createElementNS("http://www.w3.org/2000/svg","path");
  const y = 16 + i * 11;
  path.setAttribute("d","M-30 " + y + " C140 " + (y+100) + " 174 " + (y-215+i*4) +
    " 300 " + (y-58) + " S445 " + (y+18-i*5) + " 615 " + (y-46));
  byId("ripple").append(path);
}
select("family",families);
select("profile",profiles);
text("scope",study.scope === "pilot" ? "Pilot check" : "Development study");
text("trace","Freeze SHA256 " + study.freeze_sha256 + " · Summary SHA256 " + study.summary_sha256);
byId("trace").style.overflowWrap = "anywhere";
render();
