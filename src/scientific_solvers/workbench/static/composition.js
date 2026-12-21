import { setMarkup, setText } from "./language.js";
// The same editor configures a data source and the classical branch of a strategy.
import {
  escapeText as safe,
  finiteElementControls,
  icon,
  options,
  stats,
  label,
  modelName,
  namedOption,
} from "./controls.js";
import {
  group,
  enabled,
  modes,
  strategies,
  participant,
  fieldKey,
  pinModel,
  isGate,
  isOperator,
  chosen,
  setFormulation,
  seriesName,
} from "./methods.js";
import { number } from "./plot.js";

function schemeSetup(problem, mesh, eq, scheme) {
  const method = scheme.method;
  return { method, problem, mesh, fem: { [method]: { ...eq.fem[method]?.defaults, ...scheme.options } } };
}
export function schemeEditor(problem, mesh, eq, scheme, key) {
  const part = schemeSetup(problem, mesh, eq, scheme);
  const family = group(eq, scheme.method);
  const groups = Object.keys(eq.groups).filter((id) => eq.fem[id] && enabled(part, id));
  return `<div class="scheme-editor" data-scheme-editor="${key}">
  <div class="fields">
   <label>Scheme<select data-scheme-group>${options(groups, family, (id) => modes[id])}</select></label>
   <label>Saved scheme<select data-scheme-list disabled><option value="Checking library…">Checking library…</option></select></label>
  </div>
  ${finiteElementControls(part, eq).replaceAll('name="fem.', 'data-setting="fem.')}
 </div>`;
}
export function bindSchemes(root, { problem, mesh, eq, request, get, change, error }) {
  const editors = [...root.querySelectorAll("[data-scheme-editor]")];
  if (!editors.length) return;
  for (const editor of editors) {
    const key = editor.dataset.schemeEditor;
    editor.onchange = (e) => {
      e.stopPropagation();
      try {
        const t = e.target,
          current = get(key);
        if (t.hasAttribute("data-scheme-group")) {
          const method = t.value;
          change(key, { method, options: { ...eq.fem[method].defaults } });
        } else if (t.dataset.setting) {
          const field = t.dataset.setting.split(".").at(-1);
          const part = schemeSetup(problem, mesh, eq, current);
          if (field === "formulation") {
            setFormulation(part, eq, current.method, t.value);
          } else {
            let value = t.value;
            if (!["solver", "assembly", "integrator", "scheme"].includes(field)) {
              if (!value || !Number.isFinite(+value)) throw Error("Enter a finite value.");
              value = +value;
            }
            const values = part.fem[current.method];
            values[field] = value;
            if (field === "assembly" && value === "partial" && values.solver === "direct")
              values.solver = "cg";
          }
          change(key, { method: part.method, options: part.fem[part.method] });
        }
      } catch (e) {
        error(e);
      }
    };
  }
  request("library")
    .then((data) => {
      if (!root.isConnected) return;
      const items = data.items.filter(
        (row) => row.scheme && eq.fem[row.scheme.method] && enabled({ mesh }, row.scheme.method),
      );
      for (const editor of editors) {
        if (!editor.isConnected) continue;
        const list = editor.querySelector("[data-scheme-list]");
        setMarkup(
          list,
          `<option value="">${items.length ? "Choose a saved scheme" : "No matching schemes"}</option>` +
            items
              .map((item, i) =>
                namedOption(i, item.name, seriesName(item.method, item.scheme.options.degree)),
              )
              .join(""),
        );
        list.disabled = !items.length;
        list.onchange = () => {
          if (list.value !== "")
            change(editor.dataset.schemeEditor, structuredClone(items[+list.value].scheme));
        };
      }
    })
    .catch(error);
}

const descriptions = {
  input_gate: [
    "Input gate",
    "Measure the input before solving. Skip the classical solve for inputs inside a chosen limit.",
    "Input RMS",
    "Operator or scheme",
  ],
  agreement_gate: [
    "Agreement gate",
    "Compute both fields. Return the scheme when the relative gap is too large or undefined.",
    "Two solves",
    "Check agreement",
  ],
  noem: [
    "Regional NOEM",
    "Use a learned element operator in selected cells and continuous finite elements on the rest.",
    "Select cells",
    "Assemble and recover",
  ],
};
export function strategyCards(study) {
  return `<div class="strategy-list" role="group" aria-label="Strategies">${strategies
    .map((key, i) => {
      const [title, hint, first, last] = descriptions[key];
      const selected = chosen(study).includes(key);
      return `<button data-strategy="${key}" aria-pressed="${selected}"><span class="strategy-icon">${icon(["routes", "compare", "elements"][i])}</span>
   <span><b>${title}</b><small>${hint}</small><span class="route-inline">${first}${icon("right")}${last}</span></span>
   <i class="radio"></i></button>`;
    })
    .join("")}</div>`;
}

function modelControls(study, key) {
  const pin = fieldKey(study, key);
  return `<div class="component-model">
   <label>Field operator<select data-model-for="${key}" ${study.sweep ? "disabled" : ""}><option value="${pin || ""}">${pin ? "Pinned · " + safe(pin.slice(0, 12)) : "Match local weights"}</option></select></label>
   <div class="hint" data-status-for="${key}" role="status">Checking physics and horizon…</div>
   <button class="link" data-fit="${key}">${icon("network")}${pin ? "Open model" : "Train in Operators"}${icon("right")}</button>
 </div>`;
}
export function components(study, eq) {
  return chosen(study)
    .map((key) => {
      if (key === "noem" && study.workspace === "orchestrators")
        return `<section class="section components"><h3>Regional NOEM</h3><p>Reconstruct element interiors with a local neural operator.</p>
    <div class="nodes"><span>Coarse CG mesh</span>${icon("right")}<span>Neural elements</span>${icon("right")}<span>Global field</span></div>
    <p class="hint">The solver fits its local element operator independently of field models. Draw the region on the mesh in the next step. All cells are selected initially.</p></section>`;
      if (isOperator(key))
        return `<section class="section components"><h3>${modes[key]}</h3>${modelControls(study, key)}</section>`;
      if (!isGate(key)) return "";
      const route = study.routes[key],
        input = participant(key) === "input_gate";
      return `<section class="section components" data-route="${key}">
   <h3>${modes[key]}</h3>
   <div class="nodes"><span>${input ? "Input" : "Both fields"}</span>${icon("right")}<span>${input ? "Feature RMS" : "Relative L²"}</span>${icon("right")}<span>Choose field</span></div>
   <div class="fields">
    <label>${input ? "Maximum input RMS" : "Maximum relative gap"}<input type="number" min="0" step="any" data-policy="limit" value="${safe(route.limit)}" required></label>
    <label>If prediction fails<select data-policy="on_error">${options(["stop", "scheme"], route.on_error || "stop", (v) => (v === "stop" ? "Stop and report" : "Return scheme"))}</select></label>
    ${input ? "" : `<label>Compare<select data-policy="component">${options(["", ...eq.fields], route.component || "", (v) => v || "Worst field")}</select></label>`}
   </div>
   <p class="hint">${input ? "Use the operator at or below this standardized input RMS. Otherwise run the scheme only." : "Use the operator at or below this space-time L² gap relative to the scheme. A near-zero denominator selects the scheme."} The limit is a user setting, not an accuracy guarantee. Numerical prediction failures follow the chosen rule.</p>
   ${modelControls(study, key)}
   <h4>Classical component</h4>
   ${schemeEditor(study.problem, study.mesh, eq, route.scheme, key)}
  </section>`;
    })
    .join("");
}
export async function updateModels(study, preview, request, signal) {
  const selects = [...document.querySelectorAll("#solverMain [data-model-for]")];
  if (!selects.length) return;
  const catalog = await request("operators", undefined, signal);
  if (signal.aborted) return;
  const compatible = catalog.models.filter((item) => item.target.physics === preview.physics);
  for (const node of selects) {
    if (!node.isConnected) continue;
    const key = node.dataset.modelFor,
      records = preview.operators[key];
    if (!records) continue;
    const missing = records.filter((v) => !v).length;
    const pinned = fieldKey(study, key);
    const selectedModel = pinned && compatible.find((m) => m.target.model === pinned);
    const unavailable = pinned && !selectedModel;
    setMarkup(
      node,
      (unavailable
        ? `<option disabled selected value="${safe(pinned)}">Unavailable · ${safe(pinned.slice(0, 12))}</option>`
        : "") +
        `<option value="">${study.sweep ? "Match each parameter set" : "Use default for this physics"}</option>` +
        compatible
          .map((m) => {
            const name = modelName(m);
            const summary = [
              ...(name ? [] : [label(m.problem.family)]),
              m.target.model.slice(0, 12),
              m.samples.toLocaleString("en") + " pairs",
            ];
            return namedOption(m.target.model, name, summary.join(" · "), pinned === m.target.model);
          })
          .join(""),
    );
    const state = node.closest(".component-model").querySelector("[data-status-for]");
    setText(
      state,
      unavailable
        ? "The pinned model is unavailable for these physics. Select compatible weights or use the default."
        : missing
          ? `${missing} of ${records.length} matching models missing. ${study.sweep ? "Train weights for each parameter set or use a fixed problem." : "Select compatible weights or train a new model."}`
          : selectedModel
            ? `${selectedModel.architecture.blocks.length} blocks · ${selectedModel.parameters.toLocaleString("en")} parameters · physics matched`
            : records.length > 1
              ? `All ${records.length} queries have matching models.`
              : `${records[0].fingerprint.slice(0, 12)} · ${records[0].samples.toLocaleString("en")} training pairs · physics matched`,
    );
    if (preview.duplicates?.includes(key))
      setText(state, "Duplicate participant. Select different weights or change the rule.");
    state.classList.toggle("needed", missing > 0 || preview.duplicates?.includes(key));
  }
}

export function bindComponents(root, study, eq, { request, train, change, error }) {
  bindSchemes(root, {
    problem: study.problem,
    mesh: study.mesh,
    eq,
    request,
    get: (key) => study.routes[key].scheme,
    change: (key, item) => {
      study.routes[key].scheme = item;
      change();
    },
    error,
  });
  for (const node of root.querySelectorAll("[data-model-for]"))
    node.onchange = () => {
      const key = node.dataset.modelFor;
      pinModel(study, key, node.value);
      change();
    };
  for (const node of root.querySelectorAll("[data-fit]"))
    node.onclick = () => train(node.dataset.fit).catch(error);
  for (const node of root.querySelectorAll("[data-policy]"))
    node.onchange = () => {
      const route = study.routes[node.closest("[data-route]").dataset.route],
        k = node.dataset.policy;
      if (k === "limit") route[k] = node.value === "" ? null : +node.value;
      else if (!node.value) delete route[k];
      else route[k] = node.value;
      change(false);
    };
}
const reasons = {
  within_limit: "Within limit",
  above_limit: "Above limit",
  prediction_failed: "Prediction failed",
  undefined_ratio: "Near-zero reference",
};
const cost = (v) => (v ? (v * 1000).toLocaleString("en", { maximumFractionDigits: 3 }) + " ms" : "Skipped");
export function decision(row) {
  const d = row.diagnostics;
  if (row.method === "noem") {
    return `<article class="decision"><div class="row"><h3>Regional NOEM</h3><b>${d.neural_elements} neural elements</b></div>
     ${stats([
       ["Element operator", d.operator?.slice(0, 12) || "—"],
       ["Retained DOFs", d.retained_dofs],
       ["Local assemblies", d.element_assemblies],
       ["Interior residual", number(d.interior_defect)],
     ])}</article>`;
  }
  if (!d.route_strategy) return "";
  return `<article class="decision"><div class="row"><h3>${modes[row.method]}</h3><b>Returned ${safe(seriesName(d.route_method, d.degree))}</b></div>
 ${stats([
   ["Reason", reasons[d.route_reason] || label(d.route_reason)],
   [
     participant(row.method) === "input_gate" ? "Input RMS" : "Relative gap",
     d.route_score == null ? "Unavailable" : number(d.route_score),
   ],
   ["Limit", number(d.route_limit)],
   ...(d.route_field ? [["Controlling field", d.route_field]] : []),
   ["Operator", d.route_operator.slice(0, 12)],
   ["Scheme", seriesName(d.route_scheme, d.route_degree)],
   ["Decision checks", cost(d.route_check_seconds)],
   ["Prediction", cost(d.route_predict_seconds)],
   ["Classical solve", cost(d.route_scheme_seconds)],
   ...(d.route_error ? [["Prediction error", d.route_error]] : []),
 ])}
 <p class="hint">The route uses query inputs and component outputs. This decision does not validate solution accuracy.</p></article>`;
}
export function ruleSummary(study) {
  return Object.entries(study.routes || {})
    .map(
      ([key, route]) =>
        `<h3>${modes[key]}</h3>${stats([
          ["Rule", (participant(key) === "input_gate" ? "Input RMS" : "Relative L²") + " ≤ " + route.limit],
          ["At or below", "Use operator"],
          ["Above", seriesName(route.scheme.method, route.scheme.options.degree)],
          ["Numerical error", route.on_error === "scheme" ? "Use scheme" : "Stop"],
          ["Model", route.operator?.slice(0, 12) || "Match physics"],
        ])}`,
    )
    .join("");
}
