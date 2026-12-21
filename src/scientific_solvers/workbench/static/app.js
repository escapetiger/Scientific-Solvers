import { describe, insertMarkup, installLanguages, originalText, setMarkup, setText } from "./language.js";
import { searchable } from "./messages.js";
import {
  byId as $,
  readJSON,
  icon,
  escapeText as safe,
  registerLibrary,
  saveFile,
  hasReference,
  label,
  exposed,
  options,
  methods,
  physics,
  algorithm,
  summary,
  stats,
} from "./controls.js";
import {
  modes,
  gates,
  participant,
  fieldKey,
  pinModel,
  isGate,
  isOperator,
  chosen,
  includes,
  methodNames,
  group,
  available,
  configureMethods,
  addOrder,
  assignDegrees,
  setFormulation,
} from "./methods.js";
import { convergenceView } from "./convergence.js";
import { compareView } from "./compare.js";
import { number } from "./plot.js";
import { viewPanel, viewer, readings, checkField } from "./viewer.js";

import {
  names,
  workflows,
  workspaces,
  scopeOf,
  fromURL,
  scopedEquation,
  selectWorkspace,
  defaultProtocol,
  recipeDialog,
  equationSelector,
  handoffs,
  libraryLink,
  sharedScheme,
} from "./workspaces.js";
import {
  components,
  strategyCards,
  updateModels,
  bindComponents,
  decision,
  ruleSummary,
} from "./composition.js";
import { bindCasePlot } from "./caseplot.js";
import {
  casePanel,
  bindCaseFilter,
  preferred,
  protocol,
  bindProtocol,
  protocolSummary,
  scoreboard,
  bindObservations,
  kindName,
} from "./benchmarks.js";

installLanguages();

let space = "schemes",
  steps = workflows.schemes.steps,
  recipes,
  bridge;
const editorDrafts = new Map();
let db,
  study,
  step = 0,
  filter = 0,
  search = "",
  view,
  caseObserver,
  preview,
  serial = 0,
  tune = false,
  ok = false;
let active = null,
  heartbeat,
  currentJob,
  caseIndex = 0,
  picking = false,
  detailSlot = null,
  chartState = {},
  controller,
  selected,
  brush = "paint",
  resultSerial = 0;
// Keep one in-memory setup per library. Switching tabs should be reversible
// even while comparing several degrees or editing a parameter sweep.
const drafts = new Map();
function rememberDraft() {
  if (!study) return;
  const snapshot = { step, picking, study, filter, search, currentJob, caseIndex, detailSlot, chartState };
  drafts.set(space + ":" + !!equation().basic, snapshot);
  editorDrafts.set(space, snapshot);
}
function restore(snapshot) {
  ({ study, step, filter, search, picking, currentJob, caseIndex, detailSlot, chartState } = snapshot);
  preview = selected = null;
}
const equation = () => scopedEquation(db.byId.get(study.problem.family), space);
const files = () => (space === "benchmarks" ? equation().files : []);
const locked = () => active !== null;
const fmt = (t) => (t < 60 ? `${t.toFixed(2)} s` : `${Math.floor(t / 60)}m ${(t % 60).toFixed(1)}s`);
function message(text = "") {
  setText($("notice"), text);
  $("notice").hidden = !text;
}
function failure(e) {
  if (e.name === "AbortError") return;
  message(e.message || "Unable to reach the local solver.");
}
async function request(path, data, signal) {
  const uploading = path === "operators/import" && data instanceof File;
  const opts =
    data === undefined
      ? { signal }
      : {
          method: "POST",
          body: uploading ? data : JSON.stringify(data),
          signal,
          headers: {
            "X-Workbench": "1",
            "Content-Type": uploading ? "application/octet-stream" : "application/json",
          },
        };
  // A local interface change can interrupt a read even on loopback.
  // Never replay a job, a cancellation or an explicit observation.
  const read =
    data === undefined ||
    ["preview", "setup", "paired", "operators/preview", "operators/template"].includes(path);
  for (let attempt = 0; ; attempt++) {
    let response, payload;
    try {
      response = await fetch("/api/" + path, opts);
      payload = await response.json();
    } catch (error) {
      if (!(error instanceof TypeError) || signal?.aborted || (response && !response.ok)) throw error;
      if (!read || attempt) {
        if (["jobs", "train", "compare", "operators/runs"].includes(path) && !read)
          throw Error("The connection was interrupted. Check Runs before submitting again.");
        throw Error("The local connection was interrupted. Check the solver and try again.");
      }
      await new Promise((resolve) => setTimeout(resolve, 150));
      signal?.throwIfAborted();
      continue;
    }
    if (!response.ok)
      throw Object.assign(Error(payload.error || "Request failed."), {
        edit: payload.edit,
        draft: payload.draft,
      });
    return payload;
  }
}
function download(name, object) {
  saveFile(
    name,
    JSON.stringify(object, null, object.points || object.mesh?.points ? 0 : 2),
    "application/json",
  );
}
function intervals(eq, preset) {
  return Array(eq.dimension).fill(db.byFilename.get(preset)?.resolution ?? eq.resolution);
}
function choose(id, preset = "") {
  const eq = scopedEquation(db.byId.get(id), space);
  const p = structuredClone(eq.defaults);
  if (preset) {
    const f = db.byFilename.get(preset);
    if (!f || f.family !== id) throw Error("Unknown file preset.");
    p.preset = f.name;
    Object.assign(p.parameters, f.parameters);
    p.profile = f.profile;
    p.boundary = f.boundary;
    if (f.interval) p.bounds = p.bounds.map(() => [...f.interval]);
    if (f.end != null) p.end = f.end;
  }
  study = {
    format: db.format,
    workspace: space,
    ...(space === "benchmarks" ? { benchmark: defaultProtocol(eq, p) } : {}),
    problem: p,
    method: eq.methods[0],
    mesh: {
      kind: "structured",
      resolution: intervals(eq, preset),
      seed: 0,
    },
    frames: p.end ? 11 : 1,
  };
  configureMethods(study, eq);
  picking = false;
  invalidate();
  preview = null;
  selected = null;
}
const needsAnother = () => step === 2 && picking && !study.methods;
const emptyRegion = () => includes(study, "noem") && study.elements?.length === 0;
const missingModels = () =>
  !!preview?.duplicates?.length ||
  Object.values(preview?.operators || {}).some((items) => items.some((item) => !item));
function navigation() {
  const blockForward = (!ok && !tune) || needsAnother();
  const blockRun = !ok || emptyRegion() || missingModels();
  setMarkup(
    $("steps"),
    steps
      .map(
        (s, i) =>
          `<button data-step="${i}" ${i === step ? 'aria-current="step"' : ""} ${(i > step && (blockForward || (i === 4 && blockRun))) || (i === 5 && !currentJob) || locked() ? "disabled" : ""}><span>${i < step ? icon("check") : i + 1}</span>${s}</button>`,
      )
      .join(""),
  );
  document.querySelectorAll("[data-step]").forEach((b) => (b.onclick = () => go(+b.dataset.step)));
}
function go(next, scroll = true) {
  if (locked()) return;
  if (next === 2) picking = !!study.methods;
  step = next;
  render();
  if (scroll) window.scrollTo({ top: 0, behavior: "instant" });
}
function invalidate() {
  currentJob = null;
  caseIndex = 0;
  detailSlot = null;
  chartState = {};
}
function setButtons() {
  const next = $("next");
  if (next) {
    const missing = missingModels();
    next.disabled =
      locked() || (!ok && !(tune && step < 3)) || needsAnother() || (step >= 3 && (emptyRegion() || missing));
    if (step === 4 && missing) message("Select or train a matching model in Operators.");
  }
  if ($("prevStep")) $("prevStep").disabled = locked();
  if ($("meshExport")) $("meshExport").disabled = locked() || !ok;
  if ($("checkInput"))
    $("checkInput").disabled = locked() || !ok || $("checkInput").hasAttribute("aria-busy");
  $("saveConfig").disabled = needsAnother() || emptyRegion() || (tune && step !== 5);
  $("loadConfig").disabled = locked();
  for (const button of document.querySelectorAll("#stage [data-send], #stage [data-recipe=save]"))
    button.disabled =
      locked() || !ok || emptyRegion() || (button.dataset.recipe === "save" && missingModels());
  for (const key of workspaces) $(key).disabled = locked();
  navigation();
}
function equations() {
  const basic = !!equation().basic;
  return `<div class="choices catalogue-tabs" role="group" aria-label="Equation library">
   <button id="basicsTab" aria-pressed="${basic}">${space === "benchmarks" ? "Analytic cases" : "Basics"}</button>
   <button id="benchTab" aria-pressed="${!basic}">${space === "benchmarks" ? "PDEBench" : "Applications"}</button>
 </div>
 ${space === "benchmarks" ? casePanel(study, equation()) : ""}
 <div class="filterrow"><div id="filters">${[0, 1, 2, 3].map((d) => `<button data-d="${d}" aria-pressed="${filter === d}">${d ? d + "D" : "All"}</button>`).join("")}</div>
 <input id="search" aria-label="Search equations" type="search" value="${safe(search)}" placeholder="Find equation"></div>
 <div class="${basic ? "basic-catalogue" : "equations"}" id="equations"></div>`;
}
function basicModels(list) {
  const groups = new Map();
  for (const eq of list) {
    if (!groups.has(eq.model)) groups.set(eq.model, []);
    groups.get(eq.model).push(eq);
  }
  return [...groups.values()]
    .map((items) => {
      const eq = items[0],
        active = items.some((q) => q.id === study.problem.family),
        preferred = items.find((q) => q.dimension === equation().dimension) ?? eq;
      return `<div class="basic-model ${active ? "current" : ""}" role="group" aria-label="${safe(eq.name)}">
     <button class="model-name" data-model="${preferred.id}" aria-label="Select ${safe(eq.name)} ${preferred.dimension}D"><b>${safe(eq.name)}</b><small translate="no">${safe(preferred.expression)}</small></button>
     <div class="axes">${items.map((q) => `<button data-eq="${q.id}" aria-label="${safe(q.name)} ${q.dimension}D" aria-pressed="${q.id === study.problem.family}">${q.dimension}D</button>`).join("")}</div>
   </div>`;
    })
    .join("");
}
function benchmarkModels(list) {
  return list
    .map((eq) => {
      const count = eq.files.length;
      return `<button data-eq="${eq.id}" aria-pressed="${eq.id === study.problem.family}">
   <span class="card-title">${safe(eq.name)}</span><span class="meta"><span class="dimension">${eq.dimension}D</span><span class="dot">·</span><span>${space === "benchmarks" ? count + " preset" + (count === 1 ? "" : "s") : eq.defaults.end ? "Transient" : "Steady"}</span></span><span class="check">${icon("check")}</span></button>`;
    })
    .join("");
}
function showEquations() {
  const basic = !!equation().basic;
  const terms = search.trim().toLowerCase().split(/\s+/);
  const list = (basic ? db.basics : db.equations).filter((eq) => {
    const text = [searchable(eq), eq.id, eq.description, eq.expression, eq.dimension + "D"]
      .join(" ")
      .toLowerCase();
    return (!filter || eq.dimension === filter) && terms.every((term) => text.includes(term));
  });
  setMarkup(
    $("equations"),
    (basic ? basicModels(list) : benchmarkModels(list)) || '<div class="empty">No matching equation.</div>',
  );
  $("equations")
    .querySelectorAll("[data-eq],[data-model]")
    .forEach((b) => {
      b.onclick = () => {
        const id = b.dataset.eq ?? b.dataset.model;
        if (study.problem.family !== id) {
          choose(id, space === "benchmarks" && !basic ? preferred(db.byId.get(id)) : "");
          render();
        }
        document.querySelector(`[data-eq="${id}"]`)?.focus({ preventScroll: true });
      };
    });
}
function previewPanel(eq) {
  const p = study.problem;
  const heading =
    step === 3 && includes(study, "noem")
      ? "Element layout"
      : p.family === "darcy"
        ? "Material field"
        : eq.basic && !p.end
          ? "Source field"
          : "Initial field";
  return `<aside class="card preview">
 <div class="row plot-title"><h3>${heading}</h3><span class="micro" id="meshTitle"></span></div>
 ${viewPanel(eq.dimension)}
 <div class="plot-caption">
 <div class="row"><h2>${eq.name}</h2><span class="dimension">${eq.dimension}D</span></div>
 <div class="formula" translate="no">${safe(eq.expression)}</div>
 <p class="subtitle">${safe(eq.description)} · ${p.end ? "Transient" : "Steady"}</p>
 <div id="previewStatus" class="facts-small"></div>
 </div>
 <div class="nextbar">${step ? `<button class="secondary" id="prevStep">${icon("back")}Back</button>` : ""}<button id="next" class="primary" disabled>${step === 4 ? icon("play") + (space !== "schemes" ? workflows[space].run : study.convergence ? "Run convergence study" : study.methods ? "Run comparison" : study.sweep ? "Run sweep" : "Run simulation") : "Continue to " + steps[step + 1].toLowerCase() + icon("right")}</button></div>
 </aside>`;
}
function runPanel() {
  return `<div class="stack"><div><div id="review">${summary(study, preview?.mesh)}</div>${ruleSummary(study)}${protocolSummary(study)}<p id="timeEstimate" class="hint" hidden></p></div></div>`;
}
function clearView() {
  caseObserver?.disconnect();
  caseObserver = null;
  controller?.abort();
  view?.dispose();
  view = null;
  serial++;
  resultSerial++;
}
function render() {
  clearView();
  $("steps").hidden = $("saveConfig").hidden = false;
  ok = tune = false;
  message();
  const eq = equation();
  if (step === 5 && currentJob) {
    showResult().catch(failure);
    return;
  }
  const { titles, intros } = workflows[space];
  const composition = space === "orchestrators",
    test = space === "benchmarks";
  const form = [
    () => (composition ? strategyCards(study) : equations()),
    () =>
      (composition ? equationSelector(study, db) : "") +
      physics(study, eq, files()) +
      (test ? protocol(study, eq) : ""),
    () => (composition ? components(study, eq) : methods(study, picking, eq)),
    () =>
      algorithm(study, eq) +
      (test ? components(study, eq) : "") +
      (composition ? ruleSummary(study) : "") +
      handoffs(study, eq),
    runPanel,
  ][step]();
  const intro =
    space === "schemes" && step === 2 && picking
      ? "Compare up to four methods or orders on the same input and mesh."
      : intros[step];
  const title =
    space === "schemes" && step === 2 && picking
      ? "Compare methods"
      : space === "schemes" && step === 4 && study.methods
        ? "Run comparison"
        : titles[step];
  const showLibrary = (step === 0 && !test) || (step === 2 && !composition);
  setMarkup(
    $("stage"),
    `<div class="workspace">
 <div class="setup"><div class="row step-title"><h1>${title}</h1>${showLibrary ? libraryLink(space) : ""}</div><p class="intro">${intro}</p><div id="activity"></div><div id="controls">${form}</div></div>
 ${previewPanel(eq)}</div>`,
  );
  $("next").onclick = () => (step === 4 ? start("jobs") : go(step + 1));
  if (step) $("prevStep").onclick = () => go(step - 1);
  if (step === 0 && !composition) {
    const chooseList = (basic) => {
      if (basic === !!eq.basic) return;
      rememberDraft();
      if (drafts.has(space + ":" + basic)) {
        restore(drafts.get(space + ":" + basic));
        step = 0;
      } else {
        search = "";
        filter = 0;
        choose(basic ? "advection_2d" : db.equations[0].id, !basic && test ? preferred(db.equations[0]) : "");
      }
      render();
      $(basic ? "basicsTab" : "benchTab").focus({ preventScroll: true });
    };
    bindCaseFilter(changePreset);
    $("benchTab").onclick = () => chooseList(false);
    $("basicsTab").onclick = () => chooseList(true);
    showEquations();
    $("search").onkeydown = (e) => {
      if (e.isComposing || e.key !== "Enter") return;
      const matches = document.querySelectorAll("[data-eq]");
      if (matches.length === 1) matches[0].click();
      else $("equations").querySelector("[data-model], [data-eq]")?.focus({ preventScroll: true });
    };
    $("search").oninput = (e) => {
      search = e.target.value;
      showEquations();
    };
    document.querySelectorAll("[data-d]").forEach(
      (b) =>
        (b.onclick = () => {
          filter = Number(b.dataset.d);
          document.querySelectorAll("[data-d]").forEach((btn) => btn.setAttribute("aria-pressed", btn === b));
          showEquations();
        }),
    );
  }
  bindSettings();
  bindWorkspace();
  refresh();
  setButtons();
}
function updateSelection() {
  study.elements = [...selected].sort((a, b) => a - b);
  setText(
    $("selection"),
    `${selected.size} of ${preview.mesh.cells.length} cells · ${selected.size * 2} interior values per component reconstructed`,
  );
  invalidate();
  setButtons();
}
async function refresh() {
  const ticket = ++serial;
  if ($("transferResult")) $("transferResult").replaceChildren();
  controller?.abort();
  controller = new AbortController();
  ok = tune = false;
  setButtons();
  message();
  try {
    const requestStudy = structuredClone(study);
    if (requestStudy.elements?.length === 0) delete requestStudy.elements;
    const data = await request("preview", requestStudy, controller.signal);
    if (ticket !== serial) return;
    preview = data;
    const editing = step === 3 && includes(study, "noem");
    selected = editing ? new Set(study.elements ?? data.mesh.cells.map((c, i) => i)) : null;
    if (editing) updateSelection();
    if ($("review")) {
      setMarkup($("review"), summary(study, data.mesh));
      const estimates = Object.entries(data.steps_by_method).filter(([, n]) => n != null);
      const note = $("timeEstimate");
      note.hidden = !estimates.length;
      if (estimates.length) {
        const heavy = estimates.some(([, n]) => n > 50000);
        const counts = estimates.map(([m, n]) => `${modes[m]} ${n.toLocaleString("en")}`).join(" · ");
        setText(
          note,
          `Estimated steps${study.convergence?.degrees ? " at the highest degree" : study.convergence ? " on the finest mesh" : data.cases > 1 ? " for the first case" : ""} · ${counts}. ${heavy ? "The local solver allows 50,000 per solve. Use a coarser mesh, shorter duration or a larger maximum time step." : equation().basic ? "Steps align with the saved frames." : "The count can change as the field evolves."}`,
        );
        note.classList.toggle("heavy", heavy);
      }
    }
    if ($("gridLevels") && data.levels) {
      const base = study.mesh.resolution;
      const axes = Array.isArray(base) ? base : study.problem.bounds.map(() => base);
      setText(
        $("gridLevels"),
        data.levels.map((_, i) => axes.map((n) => n * 2 ** i).join(" × ")).join(" → "),
      );
    }
    if ($("adaptiveHistory") && data.refinements)
      setMarkup($("adaptiveHistory"), "<span>Cells</span> · " + safe(data.refinements.join(" → ")));
    setText(
      $("meshTitle"),
      `${data.mesh.points.length.toLocaleString("en")} vertices · ${data.mesh.cells.length.toLocaleString("en")} cells`,
    );
    setText(
      $("previewStatus"),
      [
        label(study.problem.boundary),
        label(data.mesh.kind) + " mesh",
        study.methods
          ? study.methods.length +
            " runs" +
            (data.cases > 1
              ? " × " +
                data.cases +
                (study.convergence?.degrees ? " degrees" : study.convergence ? " meshes" : " cases")
              : "")
          : data.cases === 1
            ? "Single run"
            : data.cases + " runs",
      ].join("    /    "),
    );
    if ($("caseKind")) setText($("caseKind"), kindName(data.kind));
    if (step >= 3 && data.duplicates?.length)
      message(
        "Each participant needs a distinct model or policy. Change its settings or remove the duplicate.",
      );
    updateModels(study, data, request, controller.signal).catch((e) => {
      if (ticket === serial) failure(e);
    });
    view?.dispose();
    view = viewer(data, { selected, brush: () => brush, changed: updateSelection });
    ok = true;
    setButtons();
  } catch (e) {
    if (ticket === serial) {
      tune = e.edit === "solver";
      failure(e);
      if ($("adaptiveHistory")) setText($("adaptiveHistory"), "");
      setText($("meshTitle"), "Preview unavailable");
      setButtons();
    }
  }
}

function unpinModels(value) {
  delete value.operator;
  delete value.versions;
  for (const route of Object.values(value.routes || {})) delete route.operator;
}
function changePreset(filename) {
  const prior = study;
  choose(prior.problem.family, filename);
  study.fem = structuredClone(prior.fem);
  study.routes = structuredClone(prior.routes);
  unpinModels(study);
  configureMethods(study, equation(), chosen(prior));
  if (prior.benchmark) study.benchmark = prior.benchmark;
  picking = !!study.methods;
  if (prior.dt != null) study.dt = prior.dt;
  study.frames = prior.frames;
  if (!prior.mesh.points) {
    const { resolution, kind, seed } = prior.mesh;
    const counts = Array.isArray(resolution) ? resolution : [resolution];
    const automatic = intervals(equation(), prior.problem.preset);
    if (kind !== "structured" || seed || counts.some((n, i) => n !== automatic[i])) study.mesh = prior.mesh;
  }
  render();
}
function changed(rebuild = true) {
  invalidate();
  if (rebuild) render();
  else refresh();
}
function invalid(error) {
  controller?.abort();
  ++serial;
  ok = tune = false;
  failure(error);
  invalidate();
  setButtons();
}
function bindWorkspace() {
  const eq = equation();
  if ($("queryEquation"))
    $("queryEquation").onchange = (e) => {
      const key = study.method;
      choose(e.target.value);
      if (key) configureMethods(study, equation(), [key]);
      render();
    };
  for (const node of document.querySelectorAll("[data-strategy]"))
    node.onclick = () => {
      if (study.method === node.dataset.strategy) return;
      const oldRoute = study.routes?.[study.method];
      configureMethods(study, eq, [node.dataset.strategy]);
      if (oldRoute && gates.includes(study.method)) {
        const route = study.routes[study.method];
        route.scheme = oldRoute.scheme;
        route.on_error = oldRoute.on_error;
        if (oldRoute.operator) route.operator = oldRoute.operator;
      }
      changed();
      document.querySelector(`[data-strategy="${node.dataset.strategy}"]`)?.focus({ preventScroll: true });
    };
  bindComponents($("controls"), study, eq, {
    request,
    train: launchTraining,
    change: changed,
    error: invalid,
  });
  if (study.benchmark) bindProtocol(study, changed, invalid);
  bindHandoffs();
}
function bindHandoffs() {
  for (const node of document.querySelectorAll("#stage [data-recipe]"))
    node.onclick = () => {
      if (node.dataset.recipe === "save") recipes.save();
      else recipes.list().catch(failure);
    };
  for (const node of document.querySelectorAll("#stage [data-send]"))
    node.onclick = () => handoff(node.dataset.send).catch(failure);
}
async function launchTraining(key) {
  const current = structuredClone(study);
  current.teacher = isOperator(key)
    ? sharedScheme(study, Object.keys(study.fem || {})[0])
    : current.routes[key].scheme;
  current.operator = fieldKey(study, key);
  bridge = { workspace: space, key, setup: structuredClone(study), physics: preview?.physics };
  await openOperators(current);
}
async function handoff(target) {
  if (locked()) return;
  if (target === "application") return usePair("schemes");
  if (target === "operators") {
    const current = structuredClone(study);
    current.teacher = sharedScheme(study);
    current.generate = true;
    bridge = null;
    return openOperators(current);
  }
  let next = structuredClone(study);
  if (target === "benchmarks") {
    next.workspace = target;
    next.benchmark = defaultProtocol(equation(), next.problem);
  } else {
    next = {
      format: db.format,
      workspace: target,
      problem: next.problem,
      mesh: next.mesh,
      frames: next.frames,
      dt: next.dt,
      method: "input_gate",
      routes: { input_gate: { scheme: sharedScheme(study), limit: 2, on_error: "stop" } },
    };
  }
  const checked = await request("setup", next);
  if (!locked()) openSetup(checked, target === "benchmarks" ? 1 : 2);
}
function bindSettings() {
  const p = study.problem;
  const finder = $("fileSearch");
  if (finder) {
    const menu = document.querySelector("[name=preset]");
    const entries = Array.from(menu.options).slice(1);
    const matches = () => {
      const query = finder.value.trim().toLowerCase();
      let count = 0;
      for (const entry of entries) {
        entry.hidden = !entry.textContent.toLowerCase().includes(query);
        if (!entry.hidden) count++;
      }
      setText($("matches"), query ? `${count} of ${entries.length}` : "");
    };
    finder.oninput = matches;
    finder.onkeydown = (e) => {
      if (e.isComposing || e.key !== "Enter") return;
      const hits = entries.filter((o) => !o.hidden);
      if (hits.length === 1) {
        menu.value = hits[0].value;
        menu.dispatchEvent(new Event("change", { bubbles: true }));
      } else if (hits.length > 0) menu.focus();
    };
  }
  function changeMethods(list, multi, focus) {
    if (!list.length || list.length > 4) return;
    picking = multi;
    configureMethods(study, equation(), list);
    invalidate();
    render();
    document.querySelector(focus)?.focus({ preventScroll: true });
  }
  if ($("singleMethod")) {
    const eq = equation();
    $("singleMethod").onclick = () => {
      if (picking) changeMethods([chosen(study)[0]], false, "#singleMethod");
    };
    $("compareMethods").onclick = () => {
      if (picking) return;
      const first = study.method;
      const choices = available(study, eq).filter((m) => m !== group(eq, first));
      const partner = group(eq, first) === "cg" && choices.includes("dg") ? "dg" : choices[0];
      if (partner) changeMethods([first, partner], true, "#compareMethods");
      else {
        addOrder(study, eq, first);
        changeMethods(chosen(study), true, "#compareMethods");
      }
    };
    if ($("selectAll"))
      $("selectAll").onclick = () => {
        const choices = eq.basic || space === "schemes" ? available(study, eq).slice(0, 4) : db.methods;
        const selected = chosen(study);
        changeMethods(
          choices.map((k) => selected.find((id) => group(eq, id) === k) ?? k),
          true,
          "#selectAll",
        );
      };
    document.querySelectorAll("[data-method]").forEach((b) => {
      b.onclick = () => {
        const k = b.dataset.method,
          list = chosen(study);
        const active = list.some((id) => group(eq, id) === k);
        if (!picking && active) return;
        const next = picking ? (active ? list.filter((id) => group(eq, id) !== k) : [...list, k]) : [k];
        changeMethods(next, picking, `[data-method="${k}"]`);
      };
    });
    for (const node of document.querySelectorAll("[data-add-version]"))
      node.onclick = () => {
        const key = node.dataset.addVersion;
        const list = chosen(study);
        if (list.length >= 4) return;
        const copy = [2, 3, 4].map((i) => participant(key) + "~" + i).find((id) => !list.includes(id));
        if (isGate(key)) study.routes[copy] = structuredClone(study.routes[key]);
        changeMethods([...list, copy], true, "#compareMethods");
      };
    document.querySelectorAll("[data-add-order]").forEach((b) => {
      b.onclick = () => {
        addOrder(study, eq, b.dataset.addOrder);
        changeMethods(chosen(study), true, "#compareMethods");
      };
    });
    document.querySelectorAll("[data-remove]").forEach((b) => {
      b.onclick = () =>
        changeMethods(
          chosen(study).filter((id) => id !== b.dataset.remove),
          true,
          "#compareMethods",
        );
    });
  }
  document.querySelectorAll("[data-mesh]").forEach(
    (b) =>
      (b.onclick = () => {
        study.mesh.kind = b.dataset.mesh;
        delete study.elements;
        invalidate();
        render();
      }),
  );
  document.querySelectorAll("[data-brush]").forEach(
    (b) =>
      (b.onclick = () => {
        brush = b.dataset.brush;
        document.querySelectorAll("[data-brush]").forEach((c) => c.setAttribute("aria-pressed", b === c));
      }),
  );
  brush = "paint";
  document.querySelectorAll("[data-layout]").forEach(
    (b) =>
      (b.onclick = () => {
        if (!selected) return;
        const cells = preview.mesh.cells,
          points = preview.mesh.points;
        const center = (p.bounds[0][0] + p.bounds[0][1]) / 2;
        for (let i = 0; i < cells.length; i++) {
          const value =
            b.dataset.layout === "All" ||
            (b.dataset.layout === "Left half" &&
              cells[i].reduce((s, k) => s + points[k][0], 0) < cells[i].length * center) ||
            (b.dataset.layout === "Invert" && !selected.has(i));
          if (value) selected.add(i);
          else selected.delete(i);
        }
        updateSelection();
        view.schedule();
      }),
  );
  if ($("meshImport")) $("meshImport").onclick = () => $("meshFile").click();
  if ($("checkInput")) $("checkInput").onclick = checkTransfer;
  if ($("meshExport"))
    $("meshExport").onclick = () => {
      const { kind, points, cells } = preview.mesh;
      download(study.problem.family + "-mesh.json", { kind, points, cells });
    };
  if ($("resetMesh"))
    $("resetMesh").onclick = () => {
      study.mesh = {
        kind: "structured",
        resolution: intervals(equation(), p.preset),
        seed: 0,
      };
      delete study.elements;
      invalidate();
      render();
    };
  if ($("sweep"))
    $("sweep").onchange = (e) => {
      if (e.target.checked) {
        if (chosen(study).some((k) => k !== "neural" && isOperator(k))) {
          e.target.checked = false;
          message("Remove additional operator versions before sweeping physical parameters.");
          return;
        }
        const key = exposed(p, study.sample != null ? equation().input_parameters : [])[0],
          v = p.parameters[key];
        const values =
          v > 0 ? [Number((v * 0.9).toPrecision(6)), v, Number((v * 1.1).toPrecision(6))] : [v, v + 0.1];
        unpinModels(study);
        if (study.samples) study.sample = study.samples[0];
        delete study.seeds;
        delete study.samples;
        study.sweep = { parameter: key, values };
        delete study.convergence;
      } else delete study.sweep;
      invalidate();
      render();
    };
  if ($("localData"))
    $("localData").onchange = (e) => {
      if (e.target.checked) {
        delete study.seeds;
        study.sample = 0;
        if (study.sweep && equation().input_parameters.includes(study.sweep.parameter)) delete study.sweep;
      } else {
        delete study.sample;
        delete study.samples;
        delete study.project_input;
      }
      invalidate();
      render();
    };
  if ($("convergence"))
    $("convergence").onchange = (e) => {
      if (!e.target.checked) delete study.convergence;
      else if (study.mesh.points) assignDegrees(study, equation());
      else study.convergence = 2;
      invalidate();
      render();
    };
  for (const button of document.querySelectorAll("[data-refine],[data-degree]")) {
    button.onclick = () => {
      if (button.dataset.refine) {
        if (button.getAttribute("aria-pressed") === "true") return;
        if (button.dataset.refine === "mesh") study.convergence = 2;
        else assignDegrees(study, equation());
      } else {
        const p = +button.dataset.degree;
        const values = study.convergence.degrees;
        const degrees = values.includes(p)
          ? values.filter((x) => x !== p)
          : [...values, p].sort((a, b) => a - b);
        assignDegrees(study, equation(), degrees);
      }
      invalidate();
      render();
      const selector = button.dataset.refine
        ? `[data-refine="${button.dataset.refine}"]`
        : `[data-degree="${button.dataset.degree}"]`;
      document.querySelector(selector)?.focus({ preventScroll: true });
    };
  }
  if ($("adaptive"))
    $("adaptive").onchange = (e) => {
      if (e.target.checked) study.adapt = { levels: 1, fraction: 0.5 };
      else delete study.adapt;
      invalidate();
      render();
    };
  if ($("projectInput"))
    $("projectInput").onchange = (e) => {
      study.project_input = e.target.checked;
      invalidate();
      render();
    };
  $("controls").onchange = (e) => {
    const t = e.target,
      k = t.name;
    if (!k) return;
    if (["profile", "boundary", "end", "bounds", "parameters"].includes(k.split(".")[0])) unpinModels(study);
    if ($("transferResult")) {
      ++serial;
      controller?.abort();
      $("transferResult").replaceChildren();
    }
    invalidate();
    if (k === "convergence") {
      study.convergence = Number(t.value);
      render();
      return;
    }
    if (k === "preset") return changePreset(t.value);
    if (k === "profile" || k === "boundary") {
      p[k] = t.value;
      if (k === "profile") {
        delete study.sweep;
        if (!hasReference(equation(), p)) delete study.convergence;
      }
      render();
      return;
    }
    if (k.startsWith("adapt.")) {
      if (!t.value || !Number.isFinite(Number(t.value))) {
        ok = false;
        message("Enter a finite marking fraction.");
        setButtons();
        return;
      }
      study.adapt[k.split(".")[1]] = Number(t.value);
      refresh();
      return;
    }
    if (k.startsWith("fem.")) {
      const [, method, field] = k.split(".");
      const position = chosen(study).indexOf(method);
      if (field === "formulation") {
        setFormulation(study, equation(), method, t.value);
        render();
        document
          .querySelector(`[name="fem.${chosen(study)[position]}.formulation"]`)
          ?.focus({ preventScroll: true });
        return;
      }
      const text = ["solver", "assembly", "integrator", "scheme"].includes(field);
      const value = text ? t.value : t.value === "" ? NaN : Number(t.value);
      if (!text && !Number.isFinite(value)) {
        ok = false;
        message("Enter a finite value.");
        setButtons();
        return;
      }
      study.fem[method][field] = value;
      if (field === "assembly" && value === "partial" && study.fem[method].solver === "direct")
        study.fem[method].solver = "cg";
      if (["degree", "enrichment", "assembly", "integrator", "scheme"].includes(field)) {
        configureMethods(study, equation());
        render();
        document
          .querySelector(`[name="fem.${chosen(study)[position]}.${field}"]`)
          ?.focus({ preventScroll: true });
      } else refresh();
      return;
    }
    if (k === "vary") {
      const v = p.parameters[t.value];
      study.sweep = { parameter: t.value, values: [v, Number((v ? v * 1.1 : 0.1).toPrecision(7))] };
      render();
      return;
    }
    if (k === "values") {
      const values = t.value.split(",").map((s) => (s.trim() ? Number(s) : NaN));
      if (!values.every(Number.isFinite)) {
        ok = false;
        message("Enter finite values separated by commas.");
        setButtons();
        return;
      }
      study.sweep.values = values;
    } else if (k === "dt" && t.value === "") delete study.dt;
    else {
      const val = t.valueAsNumber;
      if (!Number.isFinite(val)) {
        ok = false;
        message("Enter a finite number.");
        setButtons();
        return;
      }
      const [a, b, c] = k.split(".");
      if (a === "bounds") p.bounds[+b][+c] = val;
      else if (a === "parameters") {
        p.parameters[b] = val;
        if ($("referenceNote")) {
          const valid = hasReference(equation(), p);
          if (!valid) delete study.convergence;
          setText(
            $("referenceNote"),
            valid
              ? "Analytic solution available. Configure a convergence study in the mesh settings."
              : "Analytic comparison is unavailable with these parameters.",
          );
        }
      } else if (a === "resolution") {
        if (!Array.isArray(study.mesh.resolution))
          study.mesh.resolution = p.bounds.map(() => study.mesh.resolution);
        study.mesh.resolution[+b] = val;
        delete study.elements;
      } else if (a === "meshSeed") {
        study.mesh.seed = val;
        delete study.elements;
      } else if (["frames", "dt", "sample"].includes(k)) study[k] = val;
      else p[k] = val;
    }
    refresh();
  };
}
function busyState() {
  $("controls").inert = locked();
  $("engine").classList.toggle("running", locked());
  setText($("engine").lastElementChild, locked() ? "Working" : "Local engine");
  setButtons();
}
async function start(operation) {
  if (locked() || !ok) return;
  active = "pending";
  busyState();
  message();
  try {
    const status = await request(operation, study);
    active = status.id;
    progress(status);
    $("activity").scrollIntoView({ block: "nearest", behavior: "instant" });
    poll();
  } catch (e) {
    active = null;
    failure(e);
    busyState();
  }
}
function progress(job) {
  const training = job.operation === "train";
  const done = training ? job.models.length : job.results.length;
  const unit = training ? "Samples" : "Steps";
  const multi = !training && job.methods?.length > 1;
  const work = multi
    ? job.methods
        .map((m) => {
          const rec = job.method_progress?.[m];
          return `<div class="method-work"><b>${modes[m]}</b><span>${safe(rec?.phase ?? "Waiting")}${rec?.steps ? " · " + rec.steps.toLocaleString("en") + " steps" : ""}</span><progress aria-label="${modes[m]}" value="${rec?.fraction ?? 0}" max="1"></progress></div>`;
        })
        .join("")
    : "";
  const allow = job.status === "running";
  const partial = done && !training && job.status !== "success" && !allow && job.status !== "stopping";
  const pct = Math.min(100, Math.max(0, job.fraction * 100));
  // Keep the Stop button mounted during polling for pointer and keyboard focus.
  if ($("activity").dataset.job !== job.id) {
    $("activity").dataset.job = job.id;
    setMarkup(
      $("activity"),
      `<div class="job-status">
      <div class="row"><h3 id="jobPhase" role="status"></h3><span id="jobPercent"></span></div>
      <progress id="jobPercentBar" aria-label="Overall progress" max="100"></progress>
      <div class="row micro"><span id="jobCase"></span><span id="jobTime"></span></div>
      <div id="jobMethods"></div>
      <div class="row"><span id="jobCount" aria-live="polite"></span><button class="stop" id="stop">${icon("stop")}Stop</button></div>
    </div>`,
    );
  }
  if (originalText($("jobPhase")) !== job.phase) setText($("jobPhase"), job.phase);
  $("jobPercent").textContent = pct.toFixed(1) + "%";
  $("jobPercentBar").value = pct;
  setText($("jobCase"), `Case ${job.case + 1} of ${job.total}${multi ? "" : " · " + unit + " " + job.steps}`);
  $("jobTime").textContent = fmt(job.seconds);
  setMarkup($("jobMethods"), work);
  const count = `${done} of ${job.total_runs ?? job.total} completed`;
  if (originalText($("jobCount")) !== count) setText($("jobCount"), count);
  if (!allow) $("stop")?.remove();
  if (partial && !$("partial"))
    insertMarkup($("jobCount"), "afterend", '<button class="link" id="partial">View results</button>');
  if ($("partial"))
    $("partial").onclick = () => {
      openResults(job);
    };
  if ($("stop"))
    $("stop").onclick = async () => {
      try {
        $("stop").disabled = true;
        await request("jobs/" + job.id + "/cancel", {});
      } catch (e) {
        if ($("stop")) $("stop").disabled = false;
        failure(e);
      }
    };
}
async function poll() {
  if (!active) return;
  const key = active;
  try {
    const job = await request("jobs/" + key);
    if (active !== key) return;
    progress(job);
    if (["running", "stopping"].includes(job.status)) {
      heartbeat = setTimeout(poll, 230);
      return;
    }
    active = null;
    busyState();
    await countRuns();
    if (
      job.status === "success" ||
      (job.status === "failed" && ((job.request.methods && job.results.length) || job.benchmark))
    ) {
      if (job.operation === "train") {
        render();
        return;
      }
      openResults(job);
      return;
    }
    if (job.status === "failed") message(failureText(job));
    if (job.status === "cancelled") message("Run cancelled. Completed cases are available in Runs.");
  } catch (e) {
    if (active === key) {
      failure(e);
      heartbeat = setTimeout(poll, 1600);
    }
  }
}
function errorTable(fields, reference) {
  return Object.entries(fields)
    .map(
      ([field, v]) =>
        `<h4>${label(field)}</h4>${stats([
          v.rmse == null ? ["Absolute difference", number(v.l2)] : ["RMSE", number(v.rmse)],
          v.rmse == null
            ? [reference + " norm", number(v.reference_l2)]
            : [reference + " RMS", number(v.reference_rms)],
          ["Relative difference", v.relative_l2 == null ? "Zero reference" : number(v.relative_l2)],
        ])}`,
    )
    .join("");
}

async function checkTransfer() {
  const button = $("checkInput"),
    output = $("transferResult");
  const ticket = serial;
  button.setAttribute("aria-busy", "true");
  button.disabled = true;
  setText(output, "Sampling the mesh on the input grid…");
  try {
    const setup = structuredClone(study);
    if (setup.elements?.length === 0) delete setup.elements;
    const report = await request("transfer", setup, controller.signal);
    if (ticket !== serial) return;
    setMarkup(
      output,
      `<p class="hint">Input grid ${report.archive_grid.join(" × ")} · sample ${report.input_sample}. A small transfer difference does not establish solution accuracy.</p>
    ${errorTable(report.errors, "Input")}`,
    );
  } catch (e) {
    if (ticket === serial) setText(output, e.message || "Unable to check the file input.");
  } finally {
    button.removeAttribute("aria-busy");
    if (button.isConnected) setButtons();
  }
}

function observationForm(route, preset, index) {
  const form = $("readObservation");
  if (!form) return;
  const output = $("observed"),
    field = $("observeFrame"),
    button = $("observe");
  form.onsubmit = async (e) => {
    e.preventDefault();
    button.disabled = true;
    field.disabled = true;
    setText(output, "Reading the selected observation…");
    try {
      const report = await request(route + "/observation", {
        frame: field.value === "" ? -1 : Number(field.value),
      });
      if (!output.isConnected) return;
      const views = report.solution_frames;
      const match =
        views.length === 1
          ? `Saved frame ${views[0]}`
          : `Interpolated between saved frames ${views[0]} and ${views[1]}`;
      setMarkup(
        output,
        `<p class="hint">File frame ${report.frame} at t = ${number(report.time)}. ${match}. Archive grid ${report.archive_grid.join(" × ")}.</p>
      <p class="hint">Each file point has equal weight. Shared DG traces are averaged.</p>
      ${errorTable(report.archive_errors, "Observed")}
      <details>
        <summary>Compare on the solver mesh</summary>
        <p class="hint">Spatial L² norms use observations interpolated to mesh vertices. DG traces stay separate.</p>
        ${errorTable(report.errors, "Observed")}
      </details>
      <button class="secondary" id="saveObservation">${icon("download")}Save comparison</button>`,
      );
      $("saveObservation").onclick = () =>
        download("observation-" + (index + 1) + ".json", { preset, ...report });
    } catch (error) {
      setText(output, error.message);
    } finally {
      button.disabled = false;
      field.disabled = false;
    }
  };
}

function fieldCard(d) {
  return `<div class="card">
  ${viewPanel(d, true)}
  <div class="observation"><div class="row"><h3 id="valueHeading">Values</h3><span id="range" class="micro"></span></div><div id="table"></div></div>
  </div>`;
}

function savedField(data) {
  const eq = checkField(data, db);
  clearView();
  message();
  $("steps").hidden = $("saveConfig").hidden = true;
  const info = [
    ...(gates.includes(data.diagnostics?.route_strategy)
      ? [["Strategy", modes[data.diagnostics.route_strategy]]]
      : []),
    ["Method", modes[data.method]],
    ["Mesh", label(data.mesh.kind)],
    ["Vertices", data.mesh.points.length],
    ["Cells", data.mesh.cells.length],
    ["Saved frames", data.times.length],
    ["Final time", number(data.times.at(-1))],
  ];
  if (data.subdivisions)
    info.push(["Polynomial degree", data.diagnostics.degree], ["Display subdivisions", data.subdivisions]);
  if (data.probe?.nodes) info.push(["Interpolation", "Gauss–Lobatto"]);
  if (Number.isInteger(data.diagnostics?.input_sample)) {
    info.push(["File sample", data.diagnostics.input_sample]);
    const transfer = data.diagnostics.input_transfer;
    info.push([
      "Input transfer",
      transfer === "lumped_p1"
        ? "Lumped P1"
        : transfer === "cell_nearest"
          ? "Nearest cell value"
          : "Point interpolation",
    ]);
  }
  setMarkup(
    $("stage"),
    `<div class="results-head row"><div>
    <div class="overline">Saved field · ${eq.dimension}D</div><h1>${eq.name}</h1>
   </div><button class="secondary" id="returnToStudy">${icon("back")}Back to setup</button></div>
   <div class="results">${fieldCard(eq.dimension)}
   <aside class="card report"><h2>Field details</h2>${stats(info)}
    ${data.problem.preset ? `<p class="hint filename">${safe(data.problem.preset)}</p>` : ""}
    <p class="hint">Read-only result. Your current setup and run history are unchanged.</p></aside></div>`,
  );
  $("returnToStudy").onclick = () => go(step);
  inspect(data);
  window.scrollTo({ top: 0, behavior: "instant" });
}

function failureText(job) {
  const failures = (job.failures || []).map((r) => `Case ${r.case + 1} · ${modes[r.method]} — ${r.error}`);
  return [
    job.status === "cancelled"
      ? "Run cancelled. Only saved results are available."
      : job.error || "The solver stopped.",
    ...failures.slice(0, 4),
    failures.length > 4
      ? job.benchmark
        ? "See Scores CSV for all cases."
        : "See the ZIP summary for all cases."
      : "",
  ].join(" ");
}

function openResults(job) {
  currentJob = job;
  // A run may have bound an automatic choice to an exact local checkpoint.
  if (job.request.workspace && !job.request.sweep) {
    for (const key of chosen(job.request)) {
      if (!isGate(key) && !isOperator(key)) continue;
      const pin = fieldKey(job.request, key);
      if (pin) pinModel(study, key, pin);
    }
  }
  caseIndex = (job.request.convergence ? job.results.at(-1) : job.results[0])?.case ?? 0;
  detailSlot = null;
  chartState = {};
  go(5);
}

function casePicker(job) {
  if (job.request.convergence && job.results.length) {
    const rows = [...new Map(job.results.map((r) => [r.case, r])).values()];
    if (job.request.convergence.degrees)
      return `<label class="inline">Degree<select id="resultIndex">${rows.map((r) => `<option value="${r.case}" ${r.case === caseIndex ? "selected" : ""}>${r.diagnostics.degree}</option>`).join("")}</select></label>`;
    return `<label class="inline">Mesh<select id="resultIndex">${rows.map((r) => `<option value="${r.case}" ${r.case === caseIndex ? "selected" : ""}>Level ${r.case + 1} · h = ${number(r.h)}</option>`).join("")}</select></label>`;
  }
  const sweep =
    job.request.sweep ??
    (job.request.samples
      ? { parameter: "sample", values: job.request.samples }
      : job.request.seeds
        ? { parameter: "seed", values: job.request.seeds }
        : null);
  if (!sweep) return "";
  const available = new Set(job.results.map((r) => r.case ?? r.completed));
  return `<label class="inline">Case <select id="resultIndex">${sweep.values.map((v, i) => `<option value="${i}" ${i === caseIndex ? "selected" : ""} ${job.benchmark || available.has(i) ? "" : "disabled"}>${i + 1} · ${label(sweep.parameter)} = ${number(v)}${available.has(i) ? "" : " (unavailable)"}</option>`).join("")}</select></label>`;
}

async function usePair(target) {
  const eq = equation();
  const source = structuredClone(study);
  if (source.convergence?.degrees && currentJob) {
    // Apply the order the user is currently inspecting.
    for (const entry of Object.values(source.fem)) entry.degree = source.convergence.degrees[caseIndex];
    delete source.convergence;
  }
  const ticket = serial;
  const next = await request("paired", source);
  if (ticket !== serial || locked() || !$("operatorMain").hidden) return;
  rememberDraft();
  openSetup({ ...next, workspace: target }, 1);
  const note = document.createElement("p");
  note.className = "pair-note";
  const origin = eq.basic ? "Basics" : source.workspace === "benchmarks" ? "Benchmarks" : "Applications";
  setText(
    note,
    `Copied ${methodNames(chosen(study))} and the base mesh from ${origin}. Review the new physics before running.`,
  );
  $("activity").append(note);
}
function pairAction() {
  const eq = equation();
  if (
    !eq.paired ||
    study.mesh.points ||
    currentJob?.status !== "success" ||
    chosen(study).some((id) => !study.fem?.[id])
  )
    return;
  const target = db.byId.get(eq.paired);
  const title = eq.basic ? "Apply to PDEBench" : "Check in Basics";
  const button = document.createElement("button");
  button.id = "paired";
  button.className = "link";
  setMarkup(button, title + icon("right"));
  describe(
    button,
    "title",
    "Use these methods and the base grid with " + target.name + " · " + target.dimension + "D",
  );
  button.onclick = async () => {
    button.disabled = true;
    try {
      await usePair(eq.basic ? "benchmarks" : "schemes");
    } catch (error) {
      if (button.isConnected) failure(error);
    } finally {
      button.disabled = false;
    }
  };
  const heading = document.querySelector(".results-head h1");
  const row = document.createElement("div");
  row.className = "paired-title";
  heading.replaceWith(row);
  row.append(heading, button);
}

function bindResultHeader() {
  $("edit").onclick = () => go(1);
  pairAction();
  const records = currentJob.results.filter((r) => (r.case ?? r.completed) === caseIndex);
  const traces = records
    .filter((r) => detailSlot == null || r.completed === detailSlot)
    .map(decision)
    .join("");
  const head = document.querySelector(".results-head");
  const tracePanel = traces
    ? currentJob.benchmark
      ? `<details class="card decision-panel"><summary>Routing decisions and cost</summary><div class="decisions">${traces}</div></details>`
      : `<div class="card decisions">${traces}</div>`
    : "";
  insertMarkup(head, "afterend", scoreboard(currentJob, caseIndex) + tracePanel);
  if ($("jumpFields"))
    $("jumpFields").onclick = () => {
      const chart = $("methodResults") || document.querySelector("#stage .results");
      chart.tabIndex = -1;
      chart.focus({ preventScroll: true });
      chart.scrollIntoView({ block: "start" });
    };
  bindObservations(currentJob, caseIndex, request);
  caseObserver = bindCasePlot(currentJob, caseIndex, chartState);
  insertMarkup($("stage"), "beforeend", handoffs(study, equation()));
  bindHandoffs();
  if (currentJob?.request.convergence && currentJob.results.length) {
    const block = document.createElement("section");
    block.className = "card convergence-results";
    document.querySelector(".results-head").after(block);
    convergenceView(block, currentJob, caseIndex, chartState, (index) => {
      caseIndex = index;
      detailSlot = null;
      render();
    });
  }
  if ($("resultIndex"))
    $("resultIndex").onchange = (e) => {
      caseIndex = Number(e.target.value);
      detailSlot = null;
      render();
    };
  if ($("backToChart"))
    $("backToChart").onclick = () => {
      detailSlot = null;
      go(5);
    };
}

async function showResult() {
  const ticket = ++resultSerial,
    job = currentJob,
    records = job.results.filter((r) => (r.case ?? r.completed) === caseIndex);
  ok = true;
  setButtons();
  if (job.status !== "success") message(failureText(job));
  setMarkup($("stage"), '<div class="loading">Loading solved field…</div>');
  controller = new AbortController();
  const pick = casePicker(job);
  const total = job.total_runs ?? job.total;
  const batch =
    job.results.length && (total > 1 || job.benchmark)
      ? `<a class="secondary" href="/api/jobs/${job.id}/results.zip" download="${job.family}-results.zip" id="saveBatch">${icon("download")}${job.request.methods || job.benchmark ? "Download ZIP" : `Download ${job.results.length} of ${total} cases`}</a>`
      : "";
  if (!records.length && job.benchmark) {
    setMarkup(
      $("stage"),
      `<div class="results-head row compare-head"><div>
      <div class="overline">Benchmark · No completed field for this case</div><h1>${safe(equation().name)}</h1>
      </div><div class="buttons">${pick}${batch}<button class="secondary" id="edit">${icon("sliders")}Edit setup</button></div></div>`,
    );
    bindResultHeader();
    return;
  }
  if (records.length > 1 && detailSlot === null) {
    const route = `jobs/${job.id}/cases/${caseIndex}/comparison`;
    const meta = await request(route + "?reference=1", undefined, controller.signal);
    if (ticket !== resultSerial) return;
    const eq = equation();
    setMarkup(
      $("stage"),
      `<div class="results-head row compare-head"><div>
      <div class="overline">Method comparison · ${eq.dimension}D</div><h1>${eq.name}</h1>
      </div><div class="buttons">${pick}${batch}<button class="secondary" id="edit">${icon("sliders")}Edit setup</button></div></div>
      <div id="methodResults"></div>`,
    );
    bindResultHeader();
    view = compareView({
      root: $("methodResults"),
      meta,
      records,
      state: chartState,
      caseIndex,
      job,
      title: eq.name,
      load: (frame, component, signal) =>
        request(`${route}/${frame}/${component}${meta.reference ? "?reference=1" : ""}`, undefined, signal),
      inspect: (index) => {
        detailSlot = index;
        go(5);
      },
    });
    return;
  }
  const rec = records.find((r) => r.completed === detailSlot) ?? records[0],
    index = rec.completed,
    statsData = rec.diagnostics;
  const route = "jobs/" + job.id + "/results/" + index;
  const data = await request(route + ".json?reference=1", undefined, controller.signal);
  if (ticket !== resultSerial) return;
  const details = [
    ["Method", modes[rec.method]],
    ["Run time", fmt(rec.seconds)],
    ["Mesh", label(data.mesh.kind || study.mesh.kind || "unstructured")],
    ["Cells", data.mesh.cells.length],
    ["Spatial DOFs", statsData.spatial_dofs],
    ["Saved frames", data.times.length],
  ];
  if (statsData.degree != null) {
    details[3] = [
      statsData.boxes ? (equation().dimension === 2 ? "Quadrilaterals" : "Hexahedra") : "Solver cells",
      statsData.boxes ?? statsData.cells,
    ];
    details.push(["Polynomial degree", statsData.degree]);
    if (statsData.interpolation) details.push(["Interpolation", statsData.interpolation]);
    if (statsData.scheme) details.push(["Nonlinear scheme", label(statsData.scheme)]);
    if (rec.refinements) details.push(["Adaptive cells", rec.refinements.join(" → ")]);
    if (statsData.assembly)
      details.push([
        "Assembly",
        label(statsData.assembly) + (statsData.assembly === "partial" ? " · Jacobi" : ""),
      ]);
    if (statsData.solver) {
      details.push(
        ["Linear solver", statsData.solver.toUpperCase()],
        ["Global system", statsData.retained_dofs + " unknowns"],
        ["Linear residual", number(statsData.residual)],
      );
      if (statsData.linear_iterations > 1) details.push(["Iterations", statsData.linear_iterations]);
    }
    if (statsData.time_integrator) details.push(["Time integration", statsData.time_integrator]);
    if (statsData.flux_dofs) details.push(["Flux DOFs", statsData.flux_dofs]);
    if (statsData.trace_dofs) details.push(["Trace DOFs", statsData.trace_dofs]);
    if ("test_residual" in statsData) details.push(["DPG residual", number(statsData.test_residual)]);
  }
  if (statsData.basis) details.push(["Evolution basis", statsData.basis]);
  if ("balance_drift" in statsData) details.push(["Conservation drift", number(statsData.balance_drift)]);
  if (statsData.steps)
    details.push(["Time steps", statsData.steps], ["Shortest step", number(statsData.min_dt)]);
  if (data.method === "noem")
    details.push(
      ["Retained DOFs", statsData.retained_dofs],
      ["Interior residual", number(statsData.interior_defect)],
    );
  if (data.method === "neural")
    details.push(
      ["Training samples", statsData.samples],
      ["Blocks", statsData.layers],
      ["Model", statsData.operator?.slice(0, 12) || "—"],
    );
  if ("limited_stages" in statsData) details.push(["Positivity corrections", statsData.limited_stages]);
  if (statsData.unfiltered_stages) details.push(["Unfiltered bounds used", statsData.unfiltered_stages]);
  if ("weak_divergence" in statsData)
    details.push(["Divergence residual", number(statsData.weak_divergence)]);
  const compare = rec.comparison
    ? `<h3>CG comparison</h3><p class="hint">L² norms over the mesh and saved times. For a near-zero control, use the absolute difference.</p>${errorTable(rec.comparison, "CG")}`
    : job.operation === "compare"
      ? `<h3>CG comparison unavailable</h3><p class="hint">${safe(rec.comparison_error || "The control solve did not finish.")} The forward solution is available.</p>`
      : "";
  const analytic = rec.analytic
    ? `<h3>Analytic solution</h3><p class="hint">Spatial L² errors by quadrature at ${data.times.length > 1 ? "t = " + number(data.times.at(-1)) : "steady state"}. A zero reference has no relative error.</p>${errorTable(rec.analytic, "Analytic")}`
    : rec.analytic_error
      ? `<p class="hint">Analytic comparison unavailable. ${safe(rec.analytic_error)}</p>`
      : "";
  let observation = "";
  if (job.request.sample != null) {
    details.push(["File sample", job.request.sample]);
    if (job.request.problem.end)
      details.push(["Input transfer", job.request.project_input ? "Lumped P1" : "Point interpolation"]);
    observation = `<h3>PDEBench observation</h3>`;
    observation += rec.observation_input
      ? `<p class="hint">Read one stored field after solving. Leave the frame index blank for the last field. A coarse mesh can miss fine-scale flow. Check refinement before using the values.</p>
         <form class="observation-tools" id="readObservation">
           <label>Frame index<input type="number" step="1" min="0" placeholder="Last" id="observeFrame"></label>
           <button class="secondary" type="submit" id="observe">Compare</button>
         </form>
         <div id="observed" aria-live="polite"></div>`
      : `<p class="hint">Use the published physical conditions to compare this result with the file.</p>`;
  }
  setMarkup(
    $("stage"),
    `<div class="results-head row"><div><div class="overline">${modes[rec.method]} · ${equation().dimension}D</div><h1>${equation().name}</h1></div>
 <div class="buttons">${records.length > 1 ? `<button class="secondary" id="backToChart">${icon("back")}Comparison</button>` : ""}${pick}<button class="secondary" id="edit">${icon("sliders")}Edit setup</button></div></div>
 <div class="results">${fieldCard(equation().dimension)}<aside class="card report">
 <div class="row"><h2>Run summary</h2><span class="complete">${icon("check")}Complete</span></div>
 <div class="hint">${rec.analytic ? "Analytic errors below · no acceptance threshold" : "Accuracy unverified"}</div>
 ${stats(details)}${analytic}${compare}${observation}
 <h3>Save results</h3>
 <div class="exports">${["npz", "csv", "json", "vtu"].map((kind, j) => `<a class="secondary" data-format="${kind}" href="/api/${route}.${kind}${kind === "json" && data.reference ? "?reference=1" : ""}" download="${data.problem.family}-${rec.method}-${caseIndex + 1}.${kind}">${icon("download")}${["NPZ", "CSV", "JSON", "VTU"][j]}</a>`).join("")}</div>
 <p class="hint">${data.subdivisions ? `NPZ retains the native finite element coefficients. The plot, JSON, CSV and final VTU use display samples with ${data.subdivisions} interval${data.subdivisions === 1 ? "" : "s"} per solver edge. Zoom resamples the native field. Open a JSON file to inspect it offline.` : "Use Open to view a saved JSON field. NPZ includes all frames for Python. VTU exports the final frame."}</p>
 ${batch ? batch + '<p class="hint">The ZIP includes each completed NPZ, the setup and the run summary.</p>' : ""}
 </aside></div>`,
  );
  observationForm(route, job.request.problem.preset, index);
  bindResultHeader();
  inspect(data, job.request.methods ? chartState : null);
}

function inspect(data, state = null) {
  let start = 0,
    previous;
  function onFrame(frame, component, g, source) {
    if (source !== previous) start = 0;
    previous = source;
    setText(
      $("valueHeading"),
      source.mode === "error" ? "Signed error" : source.mode === "analytic" ? "Analytic values" : "Values",
    );
    setText($("range"), `Sampled min ${number(g.min)}   /   max ${number(g.max)}`);
    function table() {
      setMarkup($("table"), readings(source, frame, component, start));
      $("prev").onclick = () => {
        start = Math.max(0, start - 12);
        table();
      };
      $("more").onclick = () => {
        start += 12;
        table();
      };
    }
    table();
  }
  view = viewer(data, { frame: state?.frame ?? data.times.length - 1, onFrame, state });
}

async function countRuns() {
  const jobs = await request("jobs");
  $("runCount").textContent = jobs.length || "";
  return jobs;
}
async function history() {
  const items = await countRuns();
  setMarkup(
    $("records"),
    items
      .map((job) => {
        const name = db.byId.get(job.family)?.name;
        const group = job.operation !== "train" && job.methods?.length > 1;
        const caption =
          job.operation === "train"
            ? modes.neural
            : group
              ? job.methods.length + " methods"
              : modes[job.method];
        return `<button data-id="${job.id}" class="history-entry">
   <span><b>${name} · ${caption}</b><small>${names[scopeOf(job)]} · ${new Date(job.created).toLocaleString("en")} · ${job.total} case${job.total === 1 ? "" : "s"} · ${job.operation === "train" ? "Training" : group ? "Comparison" : "Simulation"}</small>${group ? `<small>${methodNames(job.methods)}</small>` : ""}</span>
   <span>${label(job.status)} ${icon("right")}</span></button>`;
      })
      .join("") || '<p class="empty">No local runs yet.</p>',
  );
  document.querySelectorAll("[data-id]").forEach(
    (b) =>
      (b.onclick = async () => {
        try {
          if (locked()) {
            if (b.dataset.id === active) $("runs").close();
            return;
          }
          const job = await request("jobs/" + b.dataset.id);
          $("runs").close();
          openJob(job);
        } catch (e) {
          failure(e);
        }
      }),
  );
  $("runs").showModal();
}
function openJob(job) {
  adopt(job.request);
  if (["running", "stopping"].includes(job.status)) {
    active = job.id;
    step = job.operation === "train" ? 3 : 4;
    render();
    busyState();
    poll();
  } else if (job.results.length || (job.status === "failed" && job.benchmark)) {
    openResults(job);
  } else {
    go(job.operation === "train" ? 3 : 4);
    progress(job);
    if (job.error) message(failureText(job));
  }
}
async function load(input, mesh) {
  const file = input.files[0];
  input.value = "";
  if (!file) return;
  if (file.size > 64000000) throw Error("Choose a field JSON file up to 64 MB.");
  const value = await readJSON(file);
  if (locked()) return;
  if (
    !mesh &&
    ["scientific-solvers/field/1", "scientific-solvers/field/2", "scientific-solvers/field/3"].includes(
      value?.format,
    )
  )
    return savedField(value);
  if (file.size > 4000000) throw Error("Setup and mesh files must be at most 4 MB.");
  if (!mesh && value?.format === "scientific-solvers/operator-plan/1") return openOperators(null, value);
  if (mesh && (!value?.points || !value.cells)) throw Error("Use a mesh JSON file with points and cells.");
  const next = mesh
    ? { ...study, mesh: value, elements: undefined, adapt: undefined, convergence: undefined }
    : value;
  if (
    !next?.problem ||
    !next.mesh ||
    (!next.method && !next.methods) ||
    !next.frames ||
    next.format !== db.format
  )
    throw Error("Open a saved Scientific Solvers setup or result JSON.");
  const ticket = serial;
  try {
    const checked = await request("setup", next);
    if (!locked() && ticket === serial) openSetup(checked, mesh ? 3 : 1);
  } catch (error) {
    if (locked() || ticket !== serial) return;
    if (error.edit !== "solver" || !error.draft) throw error;
    openSetup(error.draft, 3);
  }
}
let laboratory,
  navigationSerial = 0;
function enter(scope) {
  ++navigationSerial;
  bridge = null;
  if (scope !== space) rememberDraft();
  laboratory?.hide();
  space = scope;
  steps = workflows[scope].steps;
  selectWorkspace(scope);
}
function adopt(setup) {
  enter(scopeOf(setup));
  study = structuredClone(setup);
  study.workspace = space;
  if (space === "benchmarks" && !study.benchmark)
    study.benchmark = defaultProtocol(equation(), study.problem);
  configureMethods(study, equation());
  filter = 0;
  search = "";
  picking = !!study.methods;
  preview = selected = null;
  invalidate();
}
function openSetup(setup, n = 1) {
  adopt(setup);
  go(n);
}
async function navigate(scope) {
  ++navigationSerial;
  if (locked()) {
    selectWorkspace(space, "replace");
    return;
  }
  if (scope === "operators") return openOperators();
  const same = space === scope && $("operatorMain").hidden;
  if (same && study) return go(0);
  enter(scope);
  if (editorDrafts.has(scope)) restore(editorDrafts.get(scope));
  else {
    step = filter = 0;
    search = "";
    choose(
      scope === "schemes" ? "advection_2d" : "advection",
      scope === "benchmarks" ? preferred(db.byId.get("advection")) : "",
    );
  }
  render();
}
async function useOperator(model, grid, seed, query, destination = "benchmarks", teacher) {
  if (locked()) throw Error("Wait for the active simulation to finish.");
  const pin = model.target.model;
  let next, stage;
  if (bridge?.workspace === destination && bridge.physics === model.target.physics) {
    next = structuredClone(bridge.setup);
    if (next.sweep)
      throw Error("A single model cannot be pinned across a parameter sweep. Use a fixed problem.");
    pinModel(next, bridge.key, pin);
    stage = destination === "benchmarks" ? 3 : 2;
  } else {
    const problem = { ...structuredClone(model.problem), seed: seed ?? model.problem.seed };
    const mesh = {
      kind: grid.kind,
      seed: grid.grid_seed,
      resolution: problem.bounds.map(() => grid.resolution),
    };
    const base = { problem, mesh, frames: grid.frames, workspace: destination };
    if (destination === "benchmarks") {
      const file = query?.kind === "file";
      if (file) problem.preset = query.preset;
      next = {
        ...base,
        method: "neural",
        operator: pin,
        benchmark: defaultProtocol(db.byId.get(problem.family), problem),
        ...(file ? { sample: query.sample, project_input: query.project } : {}),
      };
      stage = 2;
    } else {
      problem.preset = null;
      next = {
        ...base,
        method: "input_gate",
        ...(teacher?.dt != null ? { dt: teacher.dt } : {}),
        routes: {
          input_gate: { operator: pin, limit: 2, ...(teacher?.scheme ? { scheme: teacher.scheme } : {}) },
        },
      };
      stage = 2;
    }
  }
  const checked = await request("setup", next);
  if (locked()) return;
  bridge = null;
  openSetup(checked, stage);
}
async function openOperators(current = null, plan = null) {
  if (locked()) return;
  if (!current && plan) bridge = null;
  if (!laboratory) {
    const ticket = ++navigationSerial;
    const { createOperators } = await import("./operators.js");
    if (locked() || ticket !== navigationSerial) return;
    laboratory ??= createOperators({ db, request, download, apply: useOperator });
  }
  if ($("operatorMain").hidden) {
    rememberDraft();
    clearView();
    selectWorkspace("operators");
  }
  await laboratory.show(current, plan);
}
async function init() {
  db = await request("catalog");
  registerLibrary(db);
  recipes = recipeDialog({
    request,
    context: () => ({ study, eq: equation() }),
    open: (setup) => openSetup(setup, 2),
    apply: (next) => openSetup(next, 2),
  });
  $("engine").classList.add("ready");
  setText($("engine").lastElementChild, "Local engine");
  for (const key of workspaces) $(key).onclick = () => navigate(key).catch(failure);
  window.addEventListener("hashchange", () => navigate(fromURL()).catch(failure));
  $("saveConfig").onclick = () => download(study.problem.family + "-setup.json", study);
  $("loadConfig").onclick = () => $("configFile").click();
  $("configFile").onchange = (e) => load(e.target, false).catch(failure);
  $("meshFile").onchange = (e) => load(e.target, true).catch(failure);
  $("history").onclick = () => ($("operatorMain").hidden ? history().catch(failure) : laboratory.history());
  $("closeRuns").onclick = () => $("runs").close();
  const jobs = await countRuns();
  const pending = jobs.find((j) => ["running", "stopping"].includes(j.status));
  if (pending) {
    openJob(await request("jobs/" + pending.id));
    return;
  }
  await navigate(fromURL());
}
init().catch(failure);
