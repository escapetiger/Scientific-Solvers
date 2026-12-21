import { describe, originalText, setMarkup, setText } from "./language.js";
// One frozen question for all participants. File observations are explicit, post-run reads.
import {
  escapeText as safe,
  byId as $,
  hasReference,
  icon,
  options,
  stats,
  switcher,
  saveFile,
} from "./controls.js";
import { modes, participant, seriesName } from "./methods.js";
import { number } from "./plot.js";
import { caseChart } from "./caseplot.js";
import { observeCases, observationCSV } from "./observations.js";

export const referenceNames = { analytic: "Analytic solution", cg: "Common CG · P1", none: "No reference" };
const metrics = { relative_l2: "Relative L²", l2: "Absolute L²" };
const kinds = {
  analytic: "Analytic case",
  basic: "Basic model",
  generated: "Generated input",
  preset_generated: "Preset · generated input",
  modified: "Modified preset · generated",
  file: "File input",
  modified_file: "Modified preset · file input",
};
export const kindName = (id) => kinds[id] || "";
export const preferred = (eq) =>
  eq.files.find((v) => Object.entries(v.parameters).every(([k, n]) => eq.defaults.parameters[k] === n))
    ?.name ||
  eq.files[0]?.name ||
  "";

export function casePanel(study, eq) {
  if (eq.basic) return "";
  const local = new Set(eq.files.filter((f) => f.available).map((f) => f.name));
  return `<section class="case-panel"><div class="row"><h3>${safe(eq.name)}</h3><span class="micro">${local.size} of ${eq.files.length} local</span></div>
  ${eq.files.length > 10 ? `<input type="search" id="caseFilter" aria-label="Search case files" placeholder="Find a preset by filename"><p class="hint" id="fileHits" aria-live="polite" hidden></p>` : ""}
  <label>Case preset<select id="casePreset">${options(["", ...eq.files.map((item) => item.name)], study.problem.preset || "", (v) => (v ? v + (local.has(v) ? " · Local" : "") : "Family defaults"))}</select></label>
  <p class="hint">A preset sets the physical parameters. Select local HDF5 inputs in Protocol to evaluate a stored realization.</p></section>`;
}
export function bindCaseFilter(changePreset) {
  const menu = $("casePreset"),
    box = $("caseFilter");
  if (!menu) return;
  menu.onchange = () => changePreset(menu.value);
  if (!box) return;
  const rows = [...menu.options].slice(1);
  let found = [];
  box.oninput = () => {
    const text = box.value.toLowerCase().trim();
    found = rows.filter((item) => {
      const hit = item.textContent.toLowerCase().includes(text);
      item.hidden = !hit;
      return hit;
    });
    $("fileHits").hidden = !text;
    setText(
      $("fileHits"),
      found.length +
        " of " +
        rows.length +
        (found.length === 1 ? " · Enter to select " + originalText(found[0]) : ""),
    );
  };
  box.onkeydown = (e) => {
    if (e.key === "Enter" && !e.isComposing) {
      if (found.length === 1) changePreset(found[0].value);
      else menu.focus();
    }
  };
}
export function protocol(study, eq) {
  const cfg = study.benchmark;
  const source = study.sample != null || study.samples;
  const values = study.samples || study.seeds;
  const valid = hasReference(eq, study.problem);
  const choices = Object.keys(referenceNames).filter((k) =>
    k === "analytic" ? valid || cfg.reference === "analytic" : k !== "cg" || eq.fem.cg,
  );
  const reference = cfg.reference;
  return `<section class="section protocol"><div class="row"><h3>Evaluation</h3><span id="caseKind" class="micro"></span></div>
 <div class="fields">
 <label>Reference<select data-test-setting="reference">${options(choices, reference, (k) => referenceNames[k])}</select></label>
 ${
   reference === "none"
     ? ""
     : `<label>Score<select data-test-setting="metric">${options(Object.keys(metrics), cfg.metric, (k) => metrics[k])}</select></label>
 <label>Field<select data-test-setting="component">${options(["", ...eq.fields], cfg.component || "", (k) => k || "Worst field")}</select></label>
 <label>Target (optional)<input type="number" data-test-setting="limit" step="any" min="0" value="${cfg.limit ?? ""}" placeholder="No target"></label>`
 }
 </div>
 <p class="hint">${reference === "none" ? "Record fields and timings without automatic scores." : reference === "analytic" ? "Integrate each final field against its analytic solution." : "Measure final-field agreement with one P1 CG solve on the common mesh. A zero gap with this baseline does not prove accuracy."} ${source ? "You can compare file observations separately after the run." : ""}</p>
 </section>
 ${
   !eq.basic && !study.sweep
     ? `<section class="section"><div class="row"><h3>Realizations</h3>${switcher("manyInputs", !!values, source ? "Multiple samples" : "Multiple seeds")}</div>
 ${values ? `<label>${source ? "Sample indices" : "Input seeds"}, separated by commas<input id="inputList" value="${safe(values.join(", "))}"></label><p class="hint">Use 2 to 24 distinct numbers. Preview shows the first. ${source ? "All samples use the selected file." : "Deterministic profiles can produce identical fields."}</p>` : ""}</section>`
     : ""
 }`;
}

export function bindProtocol(study, change, error) {
  const cfg = study.benchmark;
  for (const node of document.querySelectorAll("[data-test-setting]"))
    node.onchange = () => {
      const k = node.dataset.testSetting;
      if (node.value === "") delete cfg[k];
      else cfg[k] = k === "limit" ? +node.value : node.value;
      if (cfg.reference === "none") {
        delete cfg.limit;
        delete cfg.component;
      }
      change(k === "reference");
    };
  if ($("manyInputs"))
    $("manyInputs").onchange = (e) => {
      const source = study.sample != null || study.samples;
      if (e.target.checked) {
        const n = source ? study.sample : study.problem.seed;
        study[source ? "samples" : "seeds"] = [n, n === 4294967295 ? n - 1 : n + 1];
        if (source) delete study.sample;
      } else {
        if (source) study.sample = study.samples[0];
        else study.problem.seed = study.seeds[0];
        delete study.samples;
        delete study.seeds;
      }
      change();
    };
  if ($("inputList"))
    $("inputList").onchange = (e) => {
      const values = e.target.value.split(",").map((s) => s.trim());
      if (values.some((s) => !/^\d+$/.test(s) || !Number.isSafeInteger(+s)))
        return error(Error("Enter comma-separated nonnegative integers."));
      study[study.samples ? "samples" : "seeds"] = values.map(Number);
      change(false);
    };
}
export function protocolSummary(study) {
  const cfg = study.benchmark;
  return cfg
    ? `<h3>Benchmark protocol</h3>${stats([
        ["Reference", referenceNames[cfg.reference]],
        ...(cfg.reference === "none"
          ? []
          : [
              ["Final frame", metrics[cfg.metric]],
              ["Field", cfg.component || "Worst field"],
              ["Target", cfg.limit ?? "None"],
            ]),
      ])}`
    : "";
}

const row = (cells, fingerprint) =>
  `<tr>${cells.map((v, i) => `<td>${safe(v)}${i === 0 && fingerprint ? ` <code>${safe(fingerprint.slice(0, 8))}</code>` : ""}</td>`).join("")}</tr>`;
const table = (headers, rows) =>
  `<div class="matrix" tabindex="0" role="region" aria-label="${safe(headers.join(", "))}"><table><thead><tr>${headers.map((v) => `<th scope="col">${safe(v)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>`;
const seconds = (value) =>
  value == null ? "—" : value < 0.01 ? (value * 1000).toFixed(2) + " ms" : value.toFixed(3) + " s";

function commonScores(job, totals) {
  const count = totals[0]?.[1]?.matched?.count;
  if (count == null || totals.length < 2 || job.benchmark.reference === "none" || count === job.total)
    return "";
  const title = `${count}/${job.total} cases have scores for every participant.`;
  if (!count) return `<p class="hint needed">${title} No matched comparison is available.</p>`;
  const shared = table(
    ["Participant", "Mean", "Worst", "Within target", "Solve time"],
    totals
      .map(([key, entry]) => {
        const stats = entry.matched;
        return row([
          modes[key],
          number(stats.mean),
          number(stats.worst),
          stats.within == null ? "—" : stats.within + "/" + count,
          seconds(stats.seconds),
        ]);
      })
      .join(""),
  );
  return `<h3>Matched cases</h3><p class="hint">${title} These values use the same cases for each participant.</p>${shared}`;
}

export function scoreboard(job, caseIndex) {
  const ref = job.benchmark;
  if (!ref) return "";
  const details = job.case_details[caseIndex],
    baseline = job.baselines[caseIndex];
  const current = job.results.filter((r) => r.case === caseIndex);
  const failures = job.failures.filter((r) => r.case === caseIndex);
  const byMethod = job.methods
    .map((key) => {
      const result = current.find((r) => r.method === key),
        score = result?.score,
        trace = result?.diagnostics;
      const status = failures.some((f) => f.method === key)
        ? "Failed"
        : !result
          ? "Unfinished"
          : score?.value == null
            ? ref.reference === "none"
              ? "Completed"
              : "Unscored"
            : score.within == null
              ? "Measured"
              : score.within
                ? "Within target"
                : "Above target";
      const fp = trace?.route_operator || trace?.operator;
      return row(
        [
          modes[key],
          result ? seriesName(trace?.route_method || participant(key), trace?.degree) : "—",
          score?.field || "—",
          number(score?.value),
          seconds(result?.seconds),
          status,
        ],
        fp,
      );
    })
    .join("");
  const fields = current
    .flatMap((r) =>
      Object.entries(r.score?.fields || {}).map(([key, v]) =>
        row([modes[r.method], key, number(v.l2), number(v.relative_l2), number(v.reference_l2)]),
      ),
    )
    .join("");
  const files = job.results.filter((r) => r.observation_input);
  const totals = job.totals ? job.methods.map((k) => [k, job.totals[k]]) : [];
  const routes = totals.filter(([, v]) => v.routing);
  const decisions =
    routes.length && job.total > 1
      ? `<details class="routing-summary"><summary>Routing across all cases</summary>
  ${table(
    ["Participant", "Operator returned", "Scheme returned", "Prediction failed", "Undefined gap"],
    routes
      .map(([key, entry]) => {
        const usage = entry.routing;
        return row([modes[key], usage.operator, usage.scheme, usage.prediction_failures, usage.undefined]);
      })
      .join(""),
  )}
    <p class="hint">Counts use completed decisions. Scheme returns include recoveries after a numerical prediction failure or an undefined relative gap.</p></details>`
      : "";
  const summaries =
    job.total > 1 && job.totals
      ? `<details class="cohorts" open><summary>All ${job.total} cases</summary>
 ${table(
   ["Participant", "Completed", "Failed", "Scored", "Mean", "Worst", "Within target", "Solve time"],
   totals
     .map(([k, v]) =>
       row([
         modes[k],
         v.completed + "/" + v.attempts,
         v.failed,
         v.scored + "/" + v.attempts,
         number(v.mean),
         number(v.worst),
         v.within == null ? "—" : v.within + "/" + v.scored,
         seconds(v.seconds),
       ]),
     )
     .join(""),
 )}
 <p class="hint">Mean and worst use the cases scored for each participant. Solve time covers all completed runs.</p>
 ${commonScores(job, totals)}</details>`
      : "";
  return `<section class="card scoreboard" id="scoreboard">
 <div class="row"><div><div class="overline">${kindName(details.kind)} · ${details.sample == null ? "Seed " + details.seed : "Sample " + details.sample}</div>
 <h2>${ref.reference === "cg" ? "Agreement with CG · P1" : ref.reference === "analytic" ? "Analytic error" : "Execution summary"}</h2></div>
 <div class="buttons">${current.length ? `<button class="secondary" id="jumpFields">${icon("down")}View fields</button>` : ""}<a class="secondary" id="scoreCSV" href="/api/jobs/${job.id}/scores.csv" download>${icon("download")}Scores CSV</a></div></div>
 ${ref.reference === "none" ? "" : `<p class="hint">Final frame · ${metrics[ref.metric]} · ${safe(ref.component || "Worst field")}${ref.limit != null ? " · target ≤ " + number(ref.limit) : ""}${baseline ? " · shared control " + seconds(baseline.seconds) : ""}${ref.reference === "cg" ? ". Agreement measures differences from the baseline, not accuracy." : ""}</p>`}
 ${table(["Participant", "Returned", "Field", "Score", "Solve time", "Status"], byMethod)}
 ${failures.map((r) => `<p class="hint needed">${safe(modes[r.method])} · ${safe(r.error)}</p>`).join("")}
 ${baseline?.error ? `<p class="hint needed">Control unavailable · ${safe(baseline.error)}</p>` : ""}
 ${current
   .filter((r) => r.score?.error)
   .map((r) => `<p class="hint needed">${modes[r.method]} · ${safe(r.score.error)}</p>`)
   .join("")}
 ${fields ? `<details><summary>Per-field measurements</summary>${table(["Participant", "Field", "L²", "Relative L²", "Reference norm"], fields)}<p class="hint">Relative scores are unavailable for a reference norm at or below 10⁻¹².</p></details>` : ""}
 ${caseChart(job)}
 ${summaries}
 ${decisions}
 ${
   files.length
     ? `<details><summary>Compare with a PDEBench file</summary>
 <form id="observeGroup" class="observation-tools"><label>Observation frame<input type="number" step="1" min="0" placeholder="Last"></label>
 <div class="buttons">
 <button class="secondary" type="submit" ${current.some((r) => r.observation_input) ? "" : "disabled"}>Compare participants</button>
 ${job.total > 1 ? '<button id="observeAll" class="secondary" type="submit">Compare all cases</button>' : ""}
 <button id="stopObservation" class="link" type="button" hidden>Stop reading</button></div></form>
 <div id="groupObservations" aria-live="polite"></div><p class="hint">Read the chosen frame from the local file after solving. These measurements leave the scores and decisions unchanged.</p></details>`
     : ""
 }
 </section>`;
}

function labelTables(root) {
  for (const grid of root.querySelectorAll("table")) {
    const headings = Array.from(grid.querySelectorAll("th"), (h) => originalText(h));
    for (const tr of grid.tBodies[0].rows)
      Array.from(tr.cells).forEach((cell, i) => describe(cell, "data-heading", headings[i]));
  }
}

function observationReport(output, report) {
  const { cases, matched, summary, observations } = report;
  const batch = cases.length > 1;
  const rows = observations.flatMap((r) => {
    const title = batch ? `${modes[r.participant]} · sample ${r.sample}` : modes[r.participant];
    return r.error
      ? [row([title, "Unavailable", "—", "—", "—", "—"])]
      : Object.entries(r.archive_errors).map(([field, e]) =>
          row([
            title,
            field,
            number(r.time),
            number(e.rmse),
            number(e.relative_l2),
            number(r.errors[field]?.l2),
          ]),
        );
  });
  const measurements = table(
    ["Participant", "Field", "Time", "File RMSE", "Relative RMSE", "Mesh L²"],
    rows.join(""),
  );
  setMarkup(
    output,
    (batch
      ? `<p class="hint"><b>${matched.length}/${cases.length} matched cases.</b> Each matched case has file measurements for every participant. Mean and worst use only these cases, weighted equally.</p>
    ${summary.length ? table(["Participant", "Field", "Mean file RMSE", "Worst file RMSE"], summary.map((r) => row([modes[r.participant], r.field, number(r.mean_rmse), number(r.worst_rmse)])).join("")) : ""}
    <details><summary>Measurements by case</summary>${measurements}</details>`
      : measurements) +
      observations
        .filter((r) => r.error)
        .map(
          (r) =>
            `<p class="hint needed">Sample ${r.sample} · ${safe(modes[r.participant])} · ${safe(r.error)}</p>`,
        )
        .join("") +
      '<div class="buttons"><button class="link" id="groupExport">Save observations JSON</button><button class="link" id="groupCSV">Save observations CSV</button></div>',
  );
  labelTables(output);
  $("groupExport").onclick = () =>
    saveFile("observations.json", JSON.stringify(report, null, 2), "application/json");
  $("groupCSV").onclick = () => saveFile("observations.csv", observationCSV(report), "text/csv");
}

export function bindObservations(job, index, request) {
  const panel = $("scoreboard");
  if (!panel) return;
  labelTables(panel);
  const form = $("observeGroup");
  if (!form) return;
  const output = $("groupObservations");
  form.oninput = () => output.replaceChildren();
  form.onsubmit = async (event) => {
    event.preventDefault();
    if (form.hasAttribute("aria-busy")) return;
    const q = form.querySelector("input").value;
    const indices = event.submitter?.id === "observeAll" ? job.case_details.map((_, i) => i) : [index];
    const controls = [...form.querySelectorAll("input, button[type=submit]:enabled")];
    const stop = form.querySelector("#stopObservation");
    const controller = new AbortController();
    const progress = (i, total) => {
      if (!output.isConnected) controller.abort();
      else setText(output, `Reading observations · case ${i + 1} of ${total}…`);
    };
    form.setAttribute("aria-busy", "true");
    controls.forEach((control) => (control.disabled = true));
    stop.hidden = false;
    stop.onclick = () => controller.abort();
    try {
      const report = await observeCases(
        job,
        indices,
        q === "" ? -1 : +q,
        request,
        controller.signal,
        progress,
      );
      if (output.isConnected) observationReport(output, report);
    } catch (error) {
      setText(output, controller.signal.aborted ? "Reading stopped." : error.message);
    } finally {
      controls.forEach((control) => (control.disabled = false));
      form.removeAttribute("aria-busy");
      stop.hidden = true;
    }
  };
}
