import { escapeText as safe, icon, label, modelName } from "./controls.js";
import { number } from "./plot.js";
import {
  btn,
  link,
  menu,
  count,
  short,
  stats,
  pairs,
  card,
  activations,
  blockNames,
  objectives,
  sourceNames,
  ops,
} from "./operator-forms.js";

export const live = (run) => ["queued", "running"].includes(run?.status);
export const resumable = (run) =>
  !!run && !run.cleaned && ["paused", "cancelled", "failed", "interrupted"].includes(run.status);
export const address = (run) => "/api/operators/runs/" + run.id;
export const duration = (seconds) =>
  seconds < 60 ? seconds.toFixed(1) + " s" : Math.floor(seconds / 60) + "m " + Math.round(seconds % 60) + "s";
export const status = (run) =>
  `<span class="op-tag" data-status="${run.status}">${run.cleaned ? "Cleaned" : label(run.status)}</span>`;
export function exportsFor(run) {
  if (!run || live(run)) return "";
  const base = address(run);
  return `<div class="op-files">
 ${link(base + "/results.zip", "Experiment ZIP")}
 ${run.operation === "train" || run.status === "success" ? link(base + "/metrics.csv", "Metrics CSV") : ""}
 ${run.operation === "train" && run.epoch != null && !run.cleaned ? link(base + "/best.npz", "Best weights") + link(base + "/latest.npz", "Last weights") : ""}
 ${run.operation !== "generate" && !run.cleaned && !(run.operation === "finalize" && !run.saved) ? btn("cleanup", "Clean up", "link", "", `data-id="${run.id}"`) : ""}
 </div>`;
}
function modelHeading(model) {
  const name = modelName(model);
  return name ? `<b translate="no">${safe(name)}</b>` : `<b>${safe(label(model.problem.family))}</b>`;
}
export function modelBlock(model, db) {
  const a = model.architecture,
    p = model.problem;
  return `<div class="op-model"><div class="op-row">${modelHeading(model)}<code>${short(model.fingerprint || model.target.model)}</code></div>
  <p>${safe(db.byId.get(p.family).name)} · ${a.blocks.length} blocks · ${count(model.parameters)} parameters</p>
  <div class="op-chips">${a.blocks.map((b) => `<span data-kind="${b.kind}" title="${activations[b.activation]} · skip ${b.skip}">${blockNames[b.kind]}</span>`).join("")}</div>
  ${
    model.target.trial
      ? `<label class="op-input"><span>Checkpoint</span><select id="opCheckpoint">${menu({ best: "Best validation · epoch " + model.best, latest: "Latest · epoch " + model.latest }, model.target.checkpoint)}</select></label>`
      : `<small>${count(model.samples)} training pairs · ${model.frames} frames · ${model.saved ? "Saved version" : model.imported ? "Imported weights" : "Default model"}</small>
 ${model.imported ? '<p class="hint">Training history is unavailable. Verify split independence before evaluation.</p>' : ""}`
  }
  </div>`;
}
export function progress(run) {
  if (!run) return "";
  const fraction = run.fraction ?? 0,
    train = run.operation === "train";
  const values = [];
  if (run.prepared != null && fraction <= 0.25) values.push(`${run.prepared} / ${run.preparing} pairs`);
  else if (train && run.current_epoch != null)
    values.push(
      `Epoch ${run.current_epoch} of ${run.request.training.epochs}`,
      run.batch && live(run) ? `Batch ${run.batch} / ${run.batches}` : null,
    );
  else if (run.completed) values.push(`${run.completed} / ${run.summary.samples} trajectories`);
  values.push(duration(run.seconds));
  if (live(run) && fraction > 0.3 && fraction < 0.98 && run.epoch >= 2)
    values.push("~" + duration((run.seconds * (1 - fraction)) / fraction) + " left");
  return `<div class="op-progress"><div class="op-row"><b>${safe(run.phase)}</b><span>${Math.floor(100 * fraction)}%</span></div>
 <progress max="1" value="${fraction}"></progress>
 <small>${values.filter(Boolean).join(" · ")}</small>
 ${run.error ? `<p class="op-error">${safe(run.error)}</p>` : ""}</div>`;
}
export function controls(run) {
  if (live(run))
    return `<div class="op-buttons">${run.operation === "train" ? btn("pause", "Pause", "secondary", "pause") : ""}${btn("cancel", "Stop", "stop", "stop")}</div>`;
  if (resumable(run))
    return btn(
      "resume",
      run.operation === "train" ? "Resume training" : "Retry run",
      "secondary",
      "play",
      `data-id="${run.id}"`,
    );
  return "";
}
export function trainNumbers(run) {
  return stats([
    ["Training loss", number(run?.history.at(-1)?.training)],
    ["Validation loss", number(run?.last_loss)],
    ["Best validation", number(run?.best_loss)],
    ["Best epoch", run?.best_epoch ?? "—"],
  ]);
}
export function trainingView(plan, db, summary, run, origin, parent, mode, log) {
  const t = plan.training,
    p = plan.problem,
    a = plan.architecture;
  const trained = run && run.epoch >= 1 && !run.cleaned && !live(run);
  const detail = `<div class="op-card-title op-row"><h2>Learning curves</h2>
 <div class="op-inline"><select id="opChartMode" aria-label="Training chart">${menu({ loss: "Loss", gradient: "Gradient norm", rate: "Learning rate" }, mode)}</select><label><input type="checkbox" id="opLog" ${log ? "checked" : ""}> Log</label></div></div>
 <div id="opLossNumbers">${trainNumbers(run)}</div>
 <div id="opLearning" class="op-chart-frame"><div class="op-chart-empty">${icon("activity")}${run ? "Waiting for the first validation pass…" : "Training and validation curves will appear here."}</div></div>
 <p class="hint">${objectives[t.objective]} on normalized fields. Epoch 0 records the starting weights.${parent ? " The dashed line shows the parent trial on the same validation inputs." : ""}</p>
 ${run?.epoch > 0 && !live(run) ? `<p class="op-band">${run.best_epoch === 0 ? "Validation did not improve on the starting weights. The best checkpoint is epoch 0." : `Best validation loss fell from ${number(run.history[0].validation)} to ${number(run.best_loss)} at epoch ${run.best_epoch}.`}</p>` : ""}
 ${run ? `<div id="opProgress">${progress(run)}</div>` : ""}
 ${
   run && run.history.length && !live(run)
     ? `<details class="op-details"><summary>Epoch history · ${run.history.length} records</summary><div class="op-scroll op-log"><table>
 <thead><tr><th>Epoch</th><th>Training</th><th>Validation</th><th>Rate</th><th>Peak norm</th><th>Updates</th></tr></thead><tbody>
 ${run.history
   .slice()
   .reverse()
   .map(
     (r) =>
       `<tr ${r.epoch === run.best_epoch ? 'class="op-best"' : ""}><td>${r.epoch}</td><td>${number(r.training)}</td><td>${number(r.validation)}</td><td>${number(r.rate)}</td><td>${number(r.gradient)}</td><td>${r.updates}</td></tr>`,
   )
   .join("")}
 </tbody></table></div></details>`
     : ""
 }
 ${exportsFor(run)}`;
  const current = run?.parent?.name || origin || "New weights";
  const info = `<div class="op-model"><b translate="no">${safe(plan.name)}</b><p>${safe(db.byId.get(p.family).name)} · ${p.bounds.length}D</p></div>
 ${pairs([
   ["Start", current, !!(run?.parent?.name || origin)],
   ["Network", a.blocks.length + " blocks · width " + a.width],
   ["Source", sourceNames[plan.data.source]],
   ["Train / validation", plan.samples + " / " + plan.validation],
   ["Epochs / batch", t.epochs + " / " + t.batch],
   ["Optimizer", labelOptimizer(t.optimizer) + " · " + t.rate],
   ["Schedule", label(t.schedule)],
   ["Device", run?.device || t.device.toUpperCase()],
   ["Trainable", count(summary?.trainable)],
   ["Max updates", count(summary?.updates)],
 ])}
 ${
   !run
     ? `<div id="opCheck"></div>${btn("submit", "Start training", "primary op-wide", "play", "data-check disabled")}${btn("setup", "Change settings", "link op-center", "back")}`
     : `
 ${controls(run)}
 ${trained ? btn("evaluate", "Evaluate model " + icon("right"), "primary op-wide") : ""}
 ${!live(run) ? btn("edit", "Edit settings", "link op-center", "back") : ""}
 ${run.cleaned ? '<p class="hint">Temporary weights removed. Use the library to open a saved version.</p>' : ""}`
 }`;
  return `<div class="op-layout">${card("", detail)}<aside class="op-side">${card("Training run", info, run ? status(run) : '<span class="op-tag">Ready</span>')}</aside></div>`;
}
const labelOptimizer = (k) => ({ adam: "Adam", adamw: "AdamW", sgd: "SGD" })[k];

function limits(report, metricNames) {
  const goal = report.criterion;
  if (!goal) return "";
  const names = { met: "Within limit", exceeded: "Above limit", undefined: "Undefined" };
  return `<div id="opGoal" class="op-goal"><h3>${safe(goal.field)} · ${metricNames[goal.metric]}${goal.metric === "mean_bias" ? " magnitude" : ""}</h3>
 ${Object.entries(goal.partitions)
   .map(
     ([key, row]) =>
       `<div class="op-row"><b>${key.toUpperCase()}</b><span>${number(row.value == null ? null : Math.abs(row.value))} · Max ${number(row.limit)}</span><span class="op-tag" data-goal="${row.status}">${names[row.status]}</span></div>`,
   )
   .join("")}
 <p class="hint">${report.independent ? "Locked assessment. These results stay outside training and checkpoint selection." : "These checks guide the next trial. They do not change checkpoint selection."}</p></div>`;
}
function reportRows(run, metricNames) {
  const report = run.report,
    entries = Object.entries(report.distributions),
    keys = report.metrics;
  const fields = Object.keys(entries[0][1].overall);
  return `<div class="op-scroll"><table class="op-errors"><thead><tr><th>Partition</th><th>Field</th>${keys.map((k) => `<th>${metricNames[k]}</th>`).join("")}</tr></thead>
 <tbody>${entries
   .map(([part, info]) =>
     fields
       .map(
         (
           name,
         ) => `<tr><td><span class="op-tag ${part.endsWith("ood") ? "op-ood" : ""}">${part.endsWith("ood") ? "OOD" : "ID"} · ${info.count}</span></td><td>${safe(name)}</td>
 ${keys.map((k) => `<td>${number(info.overall[name][k])}</td>`).join("")}</tr>`,
       )
       .join(""),
   )
   .join("")}</tbody></table></div>
 <p class="hint">${report.excludes_initial ? "The supplied initial frame is excluded. " : ""}Errors use physical units. Relative L² is undefined for a zero reference.</p>
 <p class="hint">${safe(entries.map(([k, v]) => (k.endsWith("ood") ? "OOD" : "ID") + " · " + sourceNames[v.reference ?? report.reference]).join(" / "))}${entries.some(([k]) => k.endsWith("ood")) ? " · " + safe(report.shift) + (report.factor ? " by " + report.factor : "") : ""}${report.setup_seconds != null ? " · Mesh setup " + number(report.setup_seconds * 1000) + " ms" : ""} · Prediction only ${number((entries.reduce((s, [, v]) => s + v.prediction_seconds, 0) * 1000) / run.summary.samples)} ms / sample</p>`;
}
function compareSelector(run, history) {
  if (!run.cohort || run.operation !== "validate") return "";
  const choices = history.filter(
    (r) => r.operation === "validate" && r.status === "success" && r.cohort === run.cohort && r.id !== run.id,
  );
  if (!choices.length)
    return '<p class="hint">Run another model on these same development inputs and references to compare results here.</p>';
  const options = choices
    .map(
      (v) =>
        `<option translate="no" value="${safe(v.id)}">${safe(v.name)} · ${safe(short(v.parent.fingerprint))} · ${safe(short(v.id))}</option>`,
    )
    .join("");
  return `<div class="op-rule"><label class="op-input"><span>Compare on identical trajectories</span><select id="opCompare"><option value="">Choose another evaluation</option>${options}</select></label>
  <div id="opDifferences" aria-live="polite"></div></div>`;
}
export function comparison(current, prior, metricNames) {
  if (!prior) return "";
  const common = current.report.metrics.filter((k) => prior.report.metrics.includes(k));
  if (!common.length)
    return '<p class="hint">There are no shared diagnostics. Choose an evaluation with matching metrics.</p>';
  const rows = [];
  for (const [part, info] of Object.entries(current.report.distributions)) {
    for (const [field, values] of Object.entries(info.overall)) {
      for (const metric of common) {
        const a = values[metric],
          b = prior.report.distributions[part].overall[field][metric];
        const delta = Number.isFinite(a) && Number.isFinite(b) ? a - b : null;
        rows.push(
          `<tr><td>${part.toUpperCase()}</td><td>${safe(field)}</td><td>${metricNames[metric]}</td><td>${number(a)}</td><td>${number(b)}</td><td>${delta > 0 ? "+" : ""}${number(delta)}</td></tr>`,
        );
      }
    }
  }
  return `<p class="hint">Current ${short(current.parent.fingerprint)} minus baseline ${short(prior.parent.fingerprint)}. Negative changes indicate lower error, except for signed mean bias.</p>
 <div class="op-scroll op-log"><table><thead><tr><th>Set</th><th>Field</th><th>Metric</th><th>Current</th><th>Baseline</th><th>Change</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}
export function assessment(run, metricNames, history = []) {
  if (!run) return "";
  if (run.status !== "success")
    return card(
      ops[run.operation],
      `<div id="opProgress">${progress(run)}</div>${controls(run)}${exportsFor(run)}`,
      status(run),
    );
  const report = run.report;
  if (run.operation === "infer")
    return card(
      "Prediction",
      `<p>Prediction took ${number(1000 * report.prediction_seconds)} ms. No reference was read.</p>
 <div class="op-scroll"><table><thead><tr><th>Field</th><th>Minimum</th><th>Maximum</th><th>Final integral</th></tr></thead><tbody>
 ${Object.entries(report.fields)
   .map(
     ([k, v]) =>
       `<tr><td>${safe(k)}</td><td>${number(v.minimum)}</td><td>${number(v.maximum)}</td><td>${number(v.final_integral)}</td></tr>`,
   )
   .join("")}
 </tbody></table></div>${exportsFor(run)}`,
      status(run),
    );
  const entries = Object.entries(report.distributions),
    keys = report.metrics;
  const fields = Object.keys(entries[0][1].overall);
  const chart =
    entries[0][1].by_time.length > 1
      ? `<div class="op-rule">
 <div class="op-row"><h3>Error over time</h3><div class="op-inline">
 <select aria-label="Diagnostic field" id="opDiagnosticField">${menu(Object.fromEntries(fields.map((k) => [k, k])), fields[0])}</select>
 <select aria-label="Diagnostic quantity" id="opDiagnostic">${menu(Object.fromEntries(keys.map((k) => [k, metricNames[k]])), keys[0])}</select>
 </div></div><div id="opTrend" class="op-chart-frame"></div></div>`
      : "";
  return card(
    report.independent ? "Final evaluation" : "Development results",
    `${report.lineage_known === false ? '<p class="op-band">Earlier training data are unknown. Verify that the assessment inputs were held out.</p>' : ""}${limits(report, metricNames)}${reportRows(run, metricNames)}${compareSelector(run, history)}${chart}
 <details class="op-details"><summary>Per-sample diagnostics</summary><div class="op-scroll op-log"><table><thead><tr><th>Sample</th><th>Field</th>${keys.map((k) => `<th>${metricNames[k]}</th>`).join("")}</tr></thead><tbody>
 ${entries.map(([part, v]) => v.by_sample.map((row, i) => fields.map((f) => `<tr><td>${part.endsWith("ood") ? "OOD" : "ID"} · ${i + 1}</td><td>${safe(f)}</td>${keys.map((k) => `<td>${number(row[f][k])}</td>`).join("")}</tr>`).join("")).join("")).join("")}
 </tbody></table></div></details>${exportsFor(run)}`,
    `<span class="op-tag">${report.independent ? "Locked" : "Development"}</span>`,
  );
}
export function predictions(run) {
  if (!run || run.status !== "success" || run.operation === "finalize") return "";
  if (run.cleaned)
    return card(
      "Fields removed",
      "<p>The numerical report is still available. Run a new assessment to generate fields.</p>",
    );
  const picker =
    run.operation === "infer"
      ? ""
      : `<select id="opSample" aria-label="Validation trajectory">${Object.entries(run.report.distributions)
          .map(([part, v]) =>
            v.by_sample
              .map(
                (_, i) => `<option value="${v.offset + i}">${part.toUpperCase()} · Sample ${i + 1}</option>`,
              )
              .join(""),
          )
          .join("")}</select>`;
  return card(
    "Field inspection",
    '<div id="opPrediction" class="op-prediction"><div class="loading">Reading prediction…</div></div>',
    picker,
    "op-fields-view",
  );
}
export function finalCard(run) {
  const fp = run.fingerprint;
  return card(
    "Saved model",
    `<div class="op-success">${icon("check")}<span>Saved locally as <b translate="no">${safe(run.name)}</b></span></div>
 <p class="hint">Locked weights · ${safe(run.parent.checkpoint ?? "model")}${run.parent.epoch != null ? ", epoch " + run.parent.epoch : ""}</p>
 <code class="op-id">${safe(fp)}</code>
 <p>Locked ID and OOD diagnostics are recorded for this version. Accuracy depends on the application.</p>
 <div class="op-files">${link("/api/operators/models/" + fp + ".npz", "Model NPZ")}${link("/api/operators/models/" + fp + ".json", "Model card")}</div>
 ${btn("compose", "Use in Orchestrators", "secondary op-wide", "routes")}
 ${btn("apply", "Evaluate in Benchmarks " + icon("right"), "primary op-wide")}
 <div class="op-actions">${btn("inference", "Run inference", "link")}${btn("new", "New experiment", "link", "plus")}</div>
 ${run.parent.trial ? `<div class="op-rule"><h3>Training files</h3><p class="hint">Review space used by checkpoints. Saved weights and diagnostics are retained.</p>${btn("cleanup", "Review cleanup", "secondary", "", `data-id="${run.parent.trial}"`)}</div>` : ""}`,
    `<span class="op-tag" data-status="success">Verified file</span>`,
  );
}
export function historyItems(rows, db) {
  return (
    rows
      .map(
        (r) => `<article class="op-item">
 <button data-run="${r.id}"><div><b translate="no">${safe(r.name)}</b><span>${ops[r.operation]} · ${safe(db.byId.get(r.family).name)} · ${short(r.id)}</span>
 <small>${new Date(r.created).toLocaleString("en")}${r.best_loss != null ? " · Best " + number(r.best_loss) : ""}${r.parent?.trial ? " · From " + short(r.parent.trial) : ""}</small></div>${status(r)}</button>
 <div class="op-item-actions">${!live(r) ? link(address(r) + "/results.zip", "ZIP") : ""}
 ${r.operation !== "generate" && !live(r) && !r.cleaned && !(r.operation === "finalize" && !r.saved) ? btn("cleanup", "Clean up", "link", "", `data-id="${r.id}"`) : ""}</div>
 </article>`,
      )
      .join("") || '<p class="empty">No matching experiments.</p>'
  );
}
export function libraryItems(entries, db) {
  return (
    entries
      .map(
        (m) => `<article class="op-item"><button data-model="${m.target.model}" data-saved="${m.saved}">
 <div>${modelHeading(m)}<span>${safe(db.byId.get(m.problem.family).name)} · ${safe(label(m.problem.profile))} · ${m.problem.end ? "t = " + number(m.problem.end) : "Steady"}</span>
 <small>${m.architecture.blocks.length} blocks · ${count(m.parameters)} parameters · ${short(m.target.model)}</small>
 <small>${safe(
   Object.entries(m.problem.parameters)
     .map(([k, v]) => k + " " + number(v))
     .join(" · "),
 )}</small></div>
 <span class="op-tag">${m.saved ? "Saved" : m.imported ? "Imported" : "Default"}</span>${icon("right")}</button></article>`,
      )
      .join("") ||
    '<p class="empty">No matching models. Start with a new architecture or clear the filters.</p>'
  );
}
