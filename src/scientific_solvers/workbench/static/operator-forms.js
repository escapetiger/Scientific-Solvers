import { escapeText as safe, icon, label, namedOption, parameter, exposed } from "./controls.js";

import { schemeEditor } from "./composition.js";
import { seriesName } from "./methods.js";
export const isDataset = (source) => ["local", "library"].includes(source);
export const sourcesFor = (catalog, source) => (source === "library" ? catalog.generated : catalog.datasets);
export const templates = {
  fourier: ["fourier", "fourier", "fourier"],
  graph: ["graph", "graph", "graph", "graph"],
  branch: ["pointwise", "branch", "pointwise"],
  mixed: ["fourier", "graph", "pointwise", "fourier"],
};
export const blockNames = {
  fourier: "Fourier",
  graph: "Graph",
  branch: "Branch × trunk",
  pointwise: "Pointwise",
};
export const activations = { silu: "SiLU", tanh: "Tanh", relu: "ReLU", gelu: "GELU", linear: "Linear" };
export const metricNames = {
  relative_l2: "Relative L²",
  rmse: "RMSE",
  mae: "MAE",
  max_abs: "Max |error|",
  mean_bias: "Mean bias",
  integral_error: "Integral error",
  gradient_rmse: "Gradient RMSE",
};
export const ops = {
  train: "Training",
  generate: "Dataset generation",
  validate: "Validation",
  infer: "Inference",
  finalize: "Final test",
};
export const sourceNames = {
  pdebench: "PDEBench · training file",
  cg: "Continuous FEM · default",
  scheme: "Generated · Scheme",
  library: "Generated datasets",
  translation: "Exact · Periodic translation",
  local: "Local dataset",
};
export const objectives = {
  mse: "Mean squared error",
  mae: "Mean absolute error",
  huber: "Huber loss",
  relative: "Relative L²",
};
export const families = { fourier: "Fourier", graph: "Graph", branch: "Branch × trunk", mixed: "Mixed" };
export const short = (id) => id?.slice(0, 10) ?? "—";
export const count = (n) => (n == null ? "—" : n.toLocaleString("en-US"));
export const selected = (a, b) => (a === b ? " selected" : "");
const disabled = (value) => (value ? " disabled" : "");
export const btn = (key, text, style = "secondary", symbol = "", attrs = "") =>
  `<button class="${style}" data-op="${key}" ${attrs}>${symbol ? icon(symbol) : ""}${text}</button>`;
export const link = (url, text, style = "link") =>
  `<a class="${style}" href="${safe(url)}" download>${icon("download")}${text}</a>`;
export const menu = (items, current) =>
  Object.entries(items)
    .map(([k, v]) => `<option value="${safe(k)}"${selected(k, String(current))}>${safe(v)}</option>`)
    .join("");
const dictionary = (items) => Object.fromEntries(items.map((item) => [item, label(item)]));
export const select = (path, text, items, value, attrs = "") =>
  `<label class="op-input"><span>${safe(text)}</span><select data-bind="${path}" ${attrs}>${menu(items, value)}</select></label>`;
export const input = (
  path,
  text,
  value,
  min,
  max,
  step = "any",
  attrs = "",
) => `<label class="op-input"><span>${safe(text)}</span>
<input data-bind="${path}" type="number" value="${safe(value ?? "")}" ${min != null ? `min="${min}"` : ""} ${max != null ? `max="${max}"` : ""} step="${step}" ${attrs}></label>`;
export const nameInput = (value, caption = "Experiment name") =>
  `<label class="op-input"><span>${caption}</span><input data-bind="name" type="text" maxlength="80" required value="${safe(value)}"></label>`;
export const card = (title, content, action = "", cls = "") =>
  `<section class="op-card ${cls}">${title ? `<div class="op-row op-card-title"><h2>${title}</h2>${action}</div>` : ""}${content}</section>`;
export const pairs = (entries) =>
  `<dl class="op-pairs">${entries.map(([k, v, literal]) => `<div><dt>${safe(k)}</dt><dd${literal ? ' translate="no"' : ""}>${safe(v)}</dd></div>`).join("")}</dl>`;
export const stats = (entries) =>
  `<div class="op-stats">${entries.map(([k, v]) => `<div><small>${safe(k)}</small><strong>${safe(v)}</strong></div>`).join("")}</div>`;
const ARCH_ICONS = {
  fourier:
    '<path d="M2 15c7 0 6-11 13-11s6 11 13 11 6-11 13-11"/><path opacity=".5" d="M2 12c4 0 4 9 9 9s4-9 9-9 4 9 9 9 4-9 9-9"/>',
  graph:
    '<path d="m7 10 12-6 16 6-12 10L7 10m12-6 4 16M7 10h28"/><g fill="white"><circle cx="7" cy="10" r="2.6"/><circle cx="19" cy="4" r="2.6"/><circle cx="35" cy="10" r="2.6"/><circle cx="23" cy="20" r="2.6"/></g>',
  branch:
    '<rect x="3" y="2" width="13" height="7" rx="2"/><rect x="3" y="15" width="13" height="7" rx="2"/><path d="M16 5.5h5l6 6.5-6 6.5h-5M27 12h11"/><circle cx="37" cy="12" r="3" fill="white"/>',
  mixed:
    '<path d="M2 12h7l7-8h10l7 8-7 8H16l-7-8m7-8 10 16m0-16L16 20m17-8h7"/><circle cx="9" cy="12" r="2.5" fill="white"/><circle cx="33" cy="12" r="2.5" fill="white"/>',
};
function template(key) {
  return `<svg class="op-glyph" viewBox="0 0 43 24" aria-hidden="true">${ARCH_ICONS[key]}</svg>`;
}
export function makeStack(key = "fourier", width = 16, radius = 4, rank = 16) {
  const blocks = templates[key].map((kind) => ({
    kind,
    activation: kind === "branch" ? "tanh" : "silu",
    skip: 0.5,
  }));
  return { blocks, width, radius: key === "graph" ? 0 : radius, rank: key === "branch" ? rank : 0 };
}
export function blockKinds(a) {
  return [...new Set(a.blocks.map((b) => b.kind))];
}
export function architecture(plan, db) {
  const a = plan.architecture,
    p = plan.problem,
    fixed = !!plan.target;
  const active = Object.keys(templates).find(
    (key) => templates[key].join() === a.blocks.map((b) => b.kind).join(),
  );
  const preset = Object.entries(families)
    .map(
      ([k, name]) =>
        `<button data-template="${k}" aria-pressed="${active === k}">${template(k)}<b>${name}</b><small>${{ fourier: "Global modes", graph: "Mesh neighbors", branch: "Low-rank basis", mixed: "Global + local" }[k]}</small></button>`,
    )
    .join("");
  const rows = a.blocks
    .map(({ kind, activation, skip }, i) => {
      const root = `architecture.blocks.${i}`;
      const move = (key, title, off) =>
        btn(
          "block-" + key,
          "",
          "plain",
          key,
          `data-row="${i}" aria-label="${title} block ${i + 1}" title="${title}" ${disabled(off)}`,
        );
      return `<div class="op-block" data-kind="${kind}"><b>${i + 1}</b>
      ${select(root + ".kind", "Block", blockNames, kind, `aria-label="Block ${i + 1} type"`)}
      ${select(root + ".activation", "Activation", activations, activation, `aria-label="Block ${i + 1} activation"`)}
      ${input(root + ".skip", "Skip", skip, 0, 1, 0.05, `aria-label="Block ${i + 1} skip weight"`)}
      <div class="op-edits">${move("up", "Move up", !i)}${move("down", "Move down", i === a.blocks.length - 1)}${move("copy", "Duplicate", a.blocks.length >= 12)}${move("close", "Remove", a.blocks.length === 1)}</div></div>`;
    })
    .join("");
  const kinds = blockKinds(a);
  return `<div class="op-layout"><div class="op-stack">${fixed ? `<div class="op-band">${icon("lock")}<span>The architecture is fixed for fine-tuning.</span>${btn("detach", "Train from scratch", "link")}</div>` : ""}
 <fieldset class="op-group" ${disabled(fixed)}>
 ${card("Starting architecture", `<div class="op-templates">${preset}</div>`, `<small>${active ? "Editable template" : "Custom stack"}</small>`)}
 ${card(
   `Operator blocks <span class="op-count">${a.blocks.length} / 12</span>`,
   `<div class="op-block op-head"><span></span><span>Transformation</span><span>Activation</span><span title="Weight of the residual connection">Skip weight</span><span></span></div>
 <div class="op-rows">${rows}</div>
 <div class="op-block-append"><select id="opAddKind" aria-label="New block type">${menu(blockNames, "pointwise")}</select>${btn("add", "Add block", "secondary", "plus", disabled(a.blocks.length >= 12))}</div>
 <p class="hint">Each block adds a local linear map, applies its activation and adds the weighted input. Skip weight 0 removes that connection.</p>
 <div class="op-fields op-rule">${input("architecture.width", "Hidden width", a.width, 2, 128, 1)}
 ${kinds.some((k) => ["fourier", "branch"].includes(k)) ? input("architecture.radius", "Frequency radius", a.radius, 1, [128, 20, 8][p.bounds.length - 1], 1) : ""}
 ${kinds.includes("branch") ? input("architecture.rank", "Branch rank", a.rank, 1, 256, 1) : ""}</div>`,
   btn("resetStack", "Reset", "link"),
 )}
 </fieldset></div>
 <aside class="op-side">${card(
   "Operator map",
   `<div class="op-fields single">${select("problem.family", "Equation family", Object.fromEntries(db.equations.map((eq) => [eq.id, eq.name])), p.family, disabled(fixed))}</div>
 <div id="opSummary"></div>
 <div id="opCheck" role="status"></div>
 ${btn("setup", "Training setup " + icon("right"), "primary op-wide", "", "data-check disabled")}`,
   `<span class="op-tag">${p.bounds.length}D</span>`,
 )}
 <p class="op-footnote">Already have weights? ${btn("library", "Open a fitted model", "link")} to predict, validate or fine-tune.</p></aside></div>`;
}
export function schematic(plan, summary) {
  const a = plan.architecture;
  const fields = summary.fields.join(", ");
  const row = (name, desc, kind = "") =>
    `<div class="op-node" data-kind="${kind}"><b>${safe(name)}</b><small>${safe(desc)}</small></div>`;
  const nodes = [];
  for (const b of a.blocks) {
    const last = nodes.at(-1);
    if (last && JSON.stringify(last.block) === JSON.stringify(b)) last.count++;
    else nodes.push({ block: b, count: 1 });
  }
  return `<div class="op-flow">
 ${row("Input lift", `${summary.input_channels} → ${a.width} channels`)}
 ${nodes.map(({ block: b, count: n }) => row(blockNames[b.kind] + (n > 1 ? " × " + n : ""), `${activations[b.activation]} · skip ${b.skip}`, b.kind)).join("")}
 ${row("Readout", `${summary.ticks} × ${summary.output_channels} outputs`)}
 </div>
 ${stats([
   ["Parameters", count(summary.parameters)],
   ["Active modes", summary.modes || "—"],
 ])}
 <p class="hint">${safe(fields)} · ${summary.vertices} training vertices. ${plan.problem.end ? "The input supplies the initial frame." : "Steady field."}</p>`;
}

export function physicsSummary(p, db) {
  const eq = db.byId.get(p.family);
  return pairs([
    ["Equation", eq.name],
    ["Interval", p.end ? `0 – ${p.end}` : "Steady"],
    ["Profile", label(p.profile)],
    ["Boundary", label(p.boundary)],
    ["Domain", p.bounds.map((x) => "[" + x.join(", ") + "]").join(" × ")],
  ]);
}
function physics(plan, db) {
  const p = plan.problem,
    eq = db.byId.get(p.family);
  if (plan.target || isDataset(plan.data.source)) return card("Fixed physics", physicsSummary(p, db), "");
  if (plan.data.source === "pdebench")
    return card(
      "File physics",
      physicsSummary(p, db) + (p.end ? input("problem.end", "Observation horizon", p.end, 0) : ""),
    );
  const choices = { "": "Equation defaults", ...Object.fromEntries(eq.files.map((f) => [f.name, f.name])) };
  return card(
    "Physics",
    `<div class="op-fields">
 ${select("problem.family", "Equation family", Object.fromEntries(db.equations.map((eq) => [eq.id, eq.name])), p.family)}
 ${select("problem.preset", "Parameter preset", choices, p.preset || "")}
 ${select("problem.profile", "Input profile", dictionary(eq.profiles), p.profile)}
 ${select("problem.boundary", "Boundary", dictionary(eq.boundaries), p.boundary)}
 ${p.end ? input("problem.end", "End time", p.end, 0) : ""}
 </div><details class="op-details"><summary>Domain and physical parameters</summary>
 <div class="op-fields">${p.bounds.map(([lo, hi], i) => input(`problem.bounds.${i}.0`, "xyz"[i] + " minimum", lo) + input(`problem.bounds.${i}.1`, "xyz"[i] + " maximum", hi)).join("")}
 ${exposed(p)
   .map((k) => input("problem.parameters." + k, parameter(k, p), p.parameters[k]))
   .join("")}</div></details>
 <p class="hint">A preset provides physical settings. Generated examples are independent simulations.</p>`,
  );
}
export function trainingFiles(db, p) {
  return db.byId
    .get(p.family)
    .files.filter((f) => f.available && f.split === "train" && (!p.preset || f.name === p.preset));
}
export function sourceControls(plan, catalog, db) {
  const src = plan.data,
    grid = src.grid,
    p = plan.problem,
    train = plan.operation === "train",
    infer = plan.operation === "infer",
    final = plan.operation === "finalize";
  const local = isDataset(src.source),
    shifted = final || (plan.distribution && plan.distribution !== "id");
  const choices = { scheme: sourceNames.scheme, ...(src.source === "cg" ? { cg: sourceNames.cg } : {}) };
  const hdf = src.source === "pdebench",
    files = trainingFiles(db, p);
  if (files.length || hdf) choices.pdebench = sourceNames.pdebench;
  if (p.family === "advection" && p.boundary === "periodic") choices.translation = sourceNames.translation;
  if (catalog.datasets.length || src.source === "local") choices.local = sourceNames.local;
  if ((catalog.generated.length && !final) || src.source === "library") choices.library = sourceNames.library;
  const dataSets = sourcesFor(catalog, src.source);
  const dataset = dataSets.find((d) => d.name === src.dataset);
  const teacher = dataset?.teacher?.scheme;
  const sources = local
    ? dataSets.map((d) => [d.name, label(d.problem.family)])
    : (train && !plan.target ? trainingFiles(db, { family: p.family }) : files).map((f) => [f.name, ""]);
  if ((local || hdf) && src.dataset && !sources.some(([name]) => name === src.dataset))
    sources.unshift([src.dataset, "Unavailable"]);
  const note = hdf
    ? "Whole trajectories keep fixed roles. File fields are sampled on the mesh and interpolated in time. Shifted inputs use new continuous FEM references."
    : local
      ? dataset
        ? Object.entries(dataset.splits)
            .map(([k, n]) => `${label(k)} · ${n}`)
            .join(" / ")
        : "Select an available dataset."
      : src.source === "scheme"
        ? "Use the configured scheme for each realization. DG traces are averaged at shared vertices with volume weights."
        : src.source === "translation"
          ? "The reference translates the periodic piecewise-linear input at the specified speed."
          : "A continuous finite element solve produces each reference trajectory.";
  return `${
    infer
      ? ""
      : `<div class="op-fields single">
 ${select("data.source", train ? "Supervision" : "Reference source", choices, src.source)}
 ${hdf || local ? `<label class="op-input"><span>${hdf ? "Training archive" : "Local dataset"}</span><select data-bind="data.dataset">${sources.map(([name, description]) => namedOption(name, name, description, name === src.dataset)).join("")}</select></label>` : ""}
 </div><p class="hint">${safe(note)}${local && teacher ? " · " + safe(seriesName(teacher.method, teacher.options.degree)) + " · seed " + safe(dataset.teacher.seed) : ""}${local && dataset?.shift && shifted ? " · " + safe(dataset.shift) : ""}</p>`
  }
 <div class="op-fields">
 ${train ? input("samples", "Training pairs", plan.samples, 2, 1024, 1) + input("validation", "Validation pairs", plan.validation, 1, 256, 1) : infer ? "" : input("samples", "Samples per distribution", plan.samples, 1, 128, 1)}
 ${!local && (!infer || !["file", "arrays"].includes(plan.query?.kind)) ? input("data.seed", infer ? "Query seed" : final ? "Test stream seed" : "Dataset seed", src.seed, 0, 4294967295, 1) : ""}
 ${!local && shifted ? input("shift", "OOD multiplier", plan.shift, 1.05, 4) : ""}
 ${select("data.grid.kind", "Mesh", dictionary(["structured", "unstructured"]), grid.kind, disabled(local))}
 ${input("data.grid.resolution", "Intervals per axis", grid.resolution, 2, [2048, 64, 12][p.bounds.length - 1], 1, disabled(local))}
 ${grid.kind === "unstructured" ? input("data.grid.grid_seed", "Mesh seed", grid.grid_seed, 0, 4294967295, 1, disabled(local)) : ""}
 ${p.end ? input("data.grid.frames", "Saved frames", grid.frames, 2, 65, 1, disabled(local || (train && plan.target))) : ""}
 ${["cg", "scheme"].includes(src.source) && p.end ? input("data.dt", "Maximum time step", src.dt, 0, null, "any", 'placeholder="Automatic"') : ""}</div>
 ${
   !infer && src.source === "scheme"
     ? `<div class="op-teacher">${schemeEditor(p, grid, db.byId.get(p.family), src.scheme, "teacher")}
 ${train ? `<div class="op-band"><span>Train directly or keep these trajectories for repeated experiments.</span>${btn("generate", "Generate dataset", "secondary", "layers")}</div>` : ""}</div>`
     : ""
 }
 ${!local && shifted ? '<p id="opShift" class="hint"></p>' : ""}
 ${train ? '<p class="hint">The validation split selects weights. Independent checks stay separate until evaluation.</p>' : ""}`;
}
export function estimate(plan, s) {
  return `${stats([
    ["Trainable", count(s.trainable)],
    ["Updates", count(s.updates)],
    ["Pairs", count(s.samples)],
    ["Est. arrays", s.memory_mib + " MiB"],
  ])}
 <p class="hint">${count(s.vertices)} vertices · ${count(s.cells)} elements. Estimates exclude the runtime and reference solver.</p>`;
}
export function setup(plan, db, catalog, device, source) {
  const t = plan.training;
  return `<div class="op-layout op-equal"><div class="op-stack">
 ${card("Experiment", nameInput(plan.name) + (plan.target ? `<div class="op-band">${icon("layers")}<span>Start from <b translate="no">${safe(source)}</b>. A new optimizer will be created.</span>${btn("detach", "Detach", "link")}</div>` : ""))}
 ${physics(plan, db)}
 ${card("Training data", sourceControls(plan, catalog, db), btn("dataHelp", "Dataset guide", "link"))}
 </div><div class="op-stack">
 ${card(
   "Optimization",
   `<div class="op-fields">
 ${select("training.optimizer", "Optimizer", { adamw: "AdamW", adam: "Adam", sgd: "SGD · momentum 0.9" }, t.optimizer)}
 ${select("training.objective", "Objective", objectives, t.objective)}
 ${select("training.schedule", "Learning rate schedule", { cosine: "Cosine", constant: "Constant", step: "Step decay" }, t.schedule)}
 ${input("training.rate", "Learning rate", t.rate, 1e-8, 1)}
 ${input("training.epochs", "Epochs", t.epochs, 1, 10000, 1)}
 ${input("training.batch", "Batch size", t.batch, 1, 1024, 1)}
 ${select("training.update", "Training mode", plan.target ? { all: "Fine-tune all weights", head: "Readout only" } : { all: "Train from scratch" }, t.update)}
 ${input("training.patience", "Early stopping patience", t.patience, 0, 10000, 1)}
 </div><p class="hint">Patience counts epochs without lower validation loss. Use 0 to disable.</p>
 <details class="op-details"><summary>Regularization and initialization</summary><div class="op-fields">
 ${input("training.decay", "Weight decay", t.decay, 0, 1)}
 ${input("training.clip", "Gradient norm limit", t.clip, 0, 10000)}
 ${input("training.seed", "Training seed", t.seed, 0, 4294967295, 1)}
 </div></details>`,
 )}
 ${card(
   "Compute",
   `<div class="op-fields">${select("training.device", "Device", { cpu: "CPU", cuda: "CUDA" }, t.device)}
 <div class="op-input"><span>Precision</span><b class="op-static">Float32 · NumPy export</b></div></div>
 <p class="hint" id="opDevice">${safe(device || "Check the local PyTorch installation and GPU availability.")}</p>
 <div id="opSummary" class="op-rule"></div><div id="opCheck" role="status"></div>
 <div class="op-actions">${btn("architecture", "Architecture", "secondary", "back")}${btn("train", "Review training " + icon("right"), "primary", "", "data-check disabled")}</div>`,
   btn("probe", "Check device", "link"),
 )}
 </div></div>`;
}
function queryControls(plan, db) {
  const q = plan.query,
    p = plan.problem;
  const files = db.byId.get(p.family).files.filter((f) => f.available && (!p.preset || p.preset === f.name));
  const inputs = {
    problem: "Equation input",
    generated: "Generated sample",
    shifted: "Shifted sample",
    arrays: "Input arrays · JSON",
  };
  if (files.length) inputs.file = "PDEBench file · initial data";
  return `<div class="op-fields">
 ${select("query.kind", "Input", inputs, q.kind)}
 ${q.kind === "shifted" ? input("query.shift", "Shift multiplier", q.shift, 1.05, 4) : ""}
 ${q.kind === "file" ? select("query.preset", "Local PDEBench file", Object.fromEntries(files.map((f) => [f.name, f.name])), q.preset) + input("query.sample", "Sample index", q.sample, 0, 2147483647, 1) + (p.family === "darcy" ? "" : select("query.project", "Input transfer", { false: "Point sampling", true: "Lumped projection" }, q.project)) : ""}
 ${q.kind === "arrays" ? `<div class="op-input"><span>Local query</span>${btn("inputFile", "Read JSON", "secondary", "file")}</div>` : ""}
 </div>
 ${
   q.kind === "arrays"
     ? `<div class="op-files">${btn("inputExample", "Input template", "link", "download")}${btn("meshFile", "Mesh JSON", "link", "download")}</div>
 <p class="hint">Edit the template with ${p.family === "darcy" ? "permeability per cell" : (p.family === "ns_incom" ? "state and force" : "state") + " arrays in vertex order"}. Mesh indices start at zero. ${q.values ? "Input arrays loaded." : ""}</p>`
     : ""
 }
 <p class="hint">Only inputs are read. No solver reference is required.</p>`;
}
function targets(plan, db) {
  const target = plan.criterion;
  const partitions =
    plan.operation === "finalize" || plan.distribution === "both" ? ["id", "ood"] : [plan.distribution];
  const fields = db.byId.get(plan.problem.family).fields;
  const choices = Object.fromEntries(plan.metrics.map((k) => [k, metricNames[k]]));
  return `<div class="op-rule"><label class="op-inline"><input type="checkbox" id="opLimits" ${target ? "checked" : ""} ${!plan.metrics.length ? "disabled" : ""}> Set error limits</label>
 ${
   target
     ? `<div class="op-fields">${select("criterion.field", "Field", Object.fromEntries(fields.map((k) => [k, k])), target.field)}
 ${select("criterion.metric", "Metric", choices, target.metric)}
 ${partitions.map((k) => input("criterion.limits." + k, k.toUpperCase() + " maximum", target.limits[k], 0, null, "any", 'placeholder="Optional"')).join("")}</div>
 <p class="hint">Limits apply to pooled values. ${target.metric === "relative_l2" ? "Use fractions, e.g. 0.1 for 10%." : target.metric === "mean_bias" ? "Mean bias uses the absolute magnitude." : ""} Leave a set blank to skip its limit.</p>`
     : ""
 }</div>`;
}
export function diagnostics(plan, catalog, db) {
  const infer = plan.operation === "infer",
    final = plan.operation === "finalize";
  return `${final ? nameInput(plan.name, "Model name") : ""}
 ${
   infer
     ? queryControls(plan, db)
     : final
       ? '<p class="hint">Final ID and OOD partitions are reserved for this locked model.</p>'
       : select(
           "distribution",
           "Development partitions",
           { both: "ID + OOD", id: "In distribution", ood: "Out of distribution" },
           plan.distribution,
         )
 }
 ${sourceControls(plan, catalog, db)}
 ${infer ? "" : `<fieldset class="op-group op-rule"><legend>Diagnostics per field</legend><div class="op-checks">${catalog.metrics.map((k) => `<label><input type="checkbox" data-metric="${k}" ${plan.metrics.includes(k) ? "checked" : ""}>${metricNames[k]}</label>`).join("")}</div></fieldset>${targets(plan, db)}`}
 <div id="opSummary"></div><div id="opCheck" role="status"></div>
 ${btn("submit", final ? "Lock, test & save" : infer ? "Run inference" : "Run validation", "primary op-wide", final ? "lock" : "play", "data-check disabled")}`;
}
