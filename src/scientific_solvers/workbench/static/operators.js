import { setMarkup, setText } from "./language.js";
import { searchable } from "./messages.js";
import { byId as $, icon, readJSON, escapeText as safe } from "./controls.js";
import { number } from "./plot.js";
import { bindSchemes } from "./composition.js";
import {
  trainingFiles,
  isDataset,
  sourcesFor,
  makeStack,
  blockKinds,
  metricNames,
  ops,
  short,
  menu,
  btn,
  card,
  stats,
  architecture,
  schematic,
  setup,
  estimate,
  diagnostics,
  physicsSummary,
} from "./operator-forms.js";
import {
  live,
  progress,
  controls,
  exportsFor,
  trainNumbers,
  trainingView,
  assessment,
  comparison,
  predictions,
  modelBlock,
  finalCard,
  historyItems,
  libraryItems,
} from "./operator-results.js";
import { learning, deviations, prediction } from "./operator-plots.js";

const steps = ["Architecture", "Training setup", "Train", "Evaluate", "Finalize"];
const titles = [
  "Build an operator",
  "Configure training",
  "Train the operator",
  "Evaluate the model",
  "Finalize a model",
];
const intros = [
  "Choose a starting architecture, then arrange the blocks that mix information across the mesh.",
  "Prepare independent trajectories and choose how the model learns.",
  "Review the run, follow optimization and select a checkpoint.",
  "Predict a field or compare it with reference data before the next training round.",
  "Freeze the weights and test protocol, then save a version to the local model library.",
];
const copy = structuredClone;
const API = "operators";
const runURL = (id) => API + "/runs/" + id;
const defaultData = (problem, eq, frames) => ({
  ...(problem.family === "advection" && problem.boundary === "periodic"
    ? { source: "translation" }
    : { source: "scheme", scheme: { method: "cg", options: { ...eq.fem.cg.defaults } } }),
  grid: {
    resolution: eq.resolution,
    frames: frames ?? (problem.end ? 6 : 1),
    kind: "structured",
    grid_seed: 0,
  },
  seed: 811,
  dt: null,
});
const nameFor = (p, db) => db.byId.get(p.family).name + " · Trial";
function presetProblem(eq, file) {
  const p = copy(eq.defaults);
  if (!file) return p;
  p.preset = file.name;
  Object.assign(p.parameters, file.parameters);
  p.profile = file.profile;
  p.boundary = file.boundary;
  if (file.interval) p.bounds = p.bounds.map(() => [...file.interval]);
  if (file.end != null) p.end = file.end;
  return p;
}
function trialModel(run, checkpoint = "best") {
  const fingerprint = checkpoint === "best" ? run.fingerprint : run.latest;
  return {
    name: run.name,
    problem: run.request.problem,
    architecture: run.request.architecture,
    target: { trial: run.id, checkpoint, fingerprint },
    best: run.best_epoch,
    latest: run.epoch,
    fingerprint,
    parameters: run.summary.parameters,
    samples: run.request.samples,
    frames: run.request.data.grid.frames,
  };
}

export function createOperators({ db, request, download, apply }) {
  let stage = 0,
    generated = null,
    generationDraft = null,
    draft,
    trial,
    model,
    check,
    result,
    protocol,
    final,
    origin = "",
    device = "",
    catalog,
    history = [];
  let active = null,
    parent = null,
    submitted = false,
    visible = false,
    loaded = false;
  let version = 0,
    previewSeq = 0,
    lastPlan,
    delay,
    pollTimer,
    resize,
    disposeField,
    fieldSeq = 0;
  let chartMode = "loss",
    log = false,
    summary,
    baseline;
  const assessmentPlans = new Map();
  const trialKey = (origin) => origin?.trial || origin?.model || origin?.fingerprint;
  const root = $("operatorMain"),
    container = $("opStage"),
    dialog = $("opDialog");
  function notice(text = "") {
    setText($("opNotice"), text);
    $("opNotice").hidden = !text;
  }
  function fail(error) {
    if (error.name === "AbortError") return;
    notice(error.message || "Unable to reach the local worker.");
    if (visible) $("opNotice").scrollIntoView({ block: "nearest" });
  }
  function safeCall(fn) {
    return (...args) => {
      try {
        return Promise.resolve(fn(...args)).catch(fail);
      } catch (error) {
        fail(error);
      }
    };
  }
  function newPlan(p = copy(db.byId.get("advection").defaults)) {
    const eq = db.byId.get(p.family);
    return {
      format: catalog.format,
      operation: "train",
      name: nameFor(p, db),
      problem: p,
      architecture: makeStack("fourier", 16, [5, 3, 2][eq.dimension - 1]),
      data: defaultData(p, eq),
      samples: eq.dimension === 1 ? 24 : 8,
      validation: eq.dimension === 1 ? 6 : 2,
      training: {
        optimizer: "adamw",
        objective: "mse",
        rate: 0.003,
        decay: 0.0001,
        clip: 1,
        schedule: "cosine",
        epochs: 40,
        batch: 8,
        patience: 10,
        device: "cpu",
        seed: 1702,
        update: "all",
      },
    };
  }
  function reset(plan = newPlan()) {
    draft = plan;
    generated = null;
    trial = model = check = result = protocol = final = parent = summary = null;
    origin = "";
    chartMode = "loss";
    log = false;
  }
  function defaultCheck(operation) {
    const p = copy(model.problem),
      eq = db.byId.get(p.family),
      infer = operation === "infer",
      locked = operation === "finalize";
    const reference = locked && check?.operation === "validate" ? check : null;
    let data = copy(reference?.data ?? (trial?.request.data || defaultData(p, eq, model.frames)));
    if (locked && data.source === "library") {
      // Managed datasets hold development data only. Carry the teacher,
      // never its old trajectories, into the editable final test protocol.
      const dataset = catalog.generated.find((d) => d.name === data.dataset && d.digest === data.digest);
      if (dataset?.teacher) data = copy(dataset.teacher);
    }
    if (!reference && !trial && model.grid) data.grid = copy(model.grid);
    const base = {
      format: catalog.format,
      operation,
      target: copy(model.target),
      problem: p,
      name: (model.name + " · " + (locked ? "Final" : ops[operation])).slice(0, 80),
    };
    if (infer) return { ...base, data: { grid: data.grid, seed: p.seed }, query: { kind: "problem" } };
    const previous = assessmentPlans.get(trialKey(model.target));
    if (!locked && previous) return { ...copy(previous), ...base };
    const parts =
      isDataset(data.source) && sourcesFor(catalog, data.source).find((d) => d.name === data.dataset)?.splits;
    // Keep the selected source. Missing final partitions require an explicit choice.
    const distribution = parts?.id && !parts?.ood ? "id" : parts?.ood && !parts?.id ? "ood" : "both";
    const count = reference?.samples ?? 4;
    const n = parts
      ? Math.min(
          count,
          parts[locked ? "final_id" : "id"] ?? count,
          parts[locked ? "final_ood" : "ood"] ?? count,
        )
      : count;
    return {
      ...base,
      data,
      samples: n,
      metrics: copy(reference?.metrics ?? ["relative_l2", "rmse", "mae", "max_abs"]),
      ...(reference?.criterion ? { criterion: copy(reference.criterion) } : {}),
      ...(!isDataset(data.source) ? { shift: reference?.shift ?? 1.6 } : {}),
      ...(!locked ? { distribution } : {}),
    };
  }
  function startCheck(operation = "validate") {
    check = defaultCheck(operation);
    result = protocol = null;
  }
  function plan() {
    return stage === 4 ? protocol : stage === 3 ? check : draft;
  }
  function shown() {
    return stage === 4 ? final : stage === 3 ? result : stage === 2 ? trial : null;
  }
  function enabledModel() {
    return model && !model.unavailable;
  }
  function goto(i, top = true) {
    if (active || submitted) return;
    if (i === 3 && !check && enabledModel()) startCheck();
    if (i === 4 && !protocol && enabledModel()) protocol = defaultCheck("finalize");
    stage = i;
    render();
    if (top) window.scrollTo({ top: 0, behavior: "instant" });
  }
  function nav() {
    setMarkup(
      $("opSteps"),
      steps
        .map((name, i) => {
          const off =
            submitted ||
            !!active ||
            (i === 2 && !trial && stage === 0) ||
            (i > 2 && !enabledModel() && !(i === 3 && result) && !(i === 4 && final)) ||
            (i === 4 && model?.saved && !final);
          const complete =
            i < stage &&
            (i < 2 || (i === 2 && trial?.status === "success") || (i === 3 && result?.status === "success"));
          return `<button data-stage="${i}" ${off ? "disabled" : ""} ${stage === i ? 'aria-current="step"' : ""}><span>${complete ? icon("check") : i + 1}</span>${name}</button>`;
        })
        .join(""),
    );
  }
  function intro() {
    return `<div class="op-header"><div><h1>${titles[stage]}</h1><p>${intros[stage]}</p></div><div class="op-buttons">
   ${btn("new", "New", "secondary", "plus", active ? "disabled" : "")}
   ${btn("library", `Model library <span class="op-count">${catalog.models.length}</span>`, "secondary", "layers", active ? "disabled" : "")}
   </div></div>`;
  }
  function summaryOf(current) {
    const s = current.summary;
    const selectedPlan = current.request;
    const holder = $("opSummary");
    if (holder)
      setMarkup(
        holder,
        stage === 0
          ? schematic(selectedPlan, s)
          : stage === 1
            ? estimate(selectedPlan, s)
            : `<p class="hint">${s.samples} ${s.samples === 1 ? "trajectory" : "trajectories"} · ${s.vertices} vertices · ${selectedPlan.data.grid.frames} frames</p>`,
      );
    if ($("opShift"))
      setText($("opShift"), `OOD shift · ${s.shift} by ${selectedPlan.shift}. Physics stays fixed.`);
    if (stage < 3) summary = s;
  }
  function validate(delayMs = 100) {
    const token = ++previewSeq;
    clearTimeout(delay);
    lastPlan = null;
    $("savePlan").disabled = true;
    const submit = container.querySelector("[data-check]");
    if (!submit || active || submitted || !plan()) return;
    submit.disabled = true;
    const line = $("opCheck");
    if (line) setText(line, "");
    const payload = copy(plan());
    delay = setTimeout(async () => {
      try {
        const info = await request(API + "/preview", payload);
        if (token !== previewSeq) return;
        lastPlan = info.request;
        summaryOf(info);
        const warning =
          stage === 2 && !catalog.training ? "Training requires the optional PyTorch package." : null;
        if (line) setText(line, warning || "");
        submit.disabled = !!warning;
        $("savePlan").disabled = false;
      } catch (e) {
        if (token !== previewSeq) return;
        if ($("opSummary")) $("opSummary").replaceChildren();
        if (line) setText(line, e.message);
      }
    }, delayMs);
  }
  function dispose() {
    version++;
    previewSeq++;
    fieldSeq++;
    baseline = null;
    resize?.disconnect();
    resize = null;
    disposeField?.();
    disposeField = null;
    clearTimeout(delay);
  }
  function drawLoss() {
    const div = $("opLearning");
    if (!visible || stage !== 2 || !div || !trial?.history?.length || !div.clientWidth) return;
    const prior = parent?.validation_key && parent.validation_key === trial.validation_key ? parent : null;
    learning(div, trial, chartMode, log, prior);
  }
  function drawTrend() {
    const node = $("opTrend"),
      report = shown()?.report;
    if (node?.clientWidth && report)
      deviations(node, report, $("opDiagnosticField").value, $("opDiagnostic").value, baseline?.report);
  }
  async function compare(key) {
    const current = shown(),
      captured = version,
      body = $("opDifferences");
    setText(body, key ? "Loading baseline…" : "");
    baseline = null;
    drawTrend();
    if (!key) return;
    const previous = await request(runURL(key));
    if (captured !== version || $("opCompare")?.value !== key) return;
    if (
      previous.operation !== "validate" ||
      previous.status !== "success" ||
      !current?.cohort ||
      previous.cohort !== current.cohort
    )
      throw Error("Choose a matching development evaluation.");
    baseline = previous;
    setMarkup(body, comparison(current, previous, metricNames));
    drawTrend();
  }
  async function fieldView(index = 0) {
    disposeField?.();
    disposeField = null;
    const key = ++fieldSeq,
      here = $("opPrediction"),
      path = runURL(result.id) + "/fields/" + index;
    setMarkup(here, '<div class="loading">Reading field…</div>');
    try {
      const data = await request(path + ".json");
      if (key === fieldSeq && visible) disposeField = prediction(here, data, "/api/" + path);
    } catch (e) {
      if (key === fieldSeq) setText(here, e.message);
    }
  }

  function evaluatePage() {
    const locked = stage === 4,
      run = shown(),
      infer = check?.operation === "infer";
    if (locked && final?.saved)
      return `<div class="op-layout"><div class="op-stack">${assessment(final, metricNames)}</div><aside class="op-side">${finalCard(final)}</aside></div>`;
    if (model?.unavailable)
      return `<div class="op-stack"><p class="op-band">This report is preserved. Its original training files were removed.</p>${assessment(run, metricNames, history)}${predictions(run)}</div>`;
    const cfg = `<fieldset class="op-group" ${live(run) || (locked && run) ? "disabled" : ""}>
    ${locked ? "" : `<div class="choices"><button data-op="validation" aria-pressed="${!infer}">Validation</button><button data-op="inference" aria-pressed="${infer}">Inference only</button></div>`}
    ${diagnostics(plan(), catalog, db)}
  </fieldset>`;
    const action = locked
      ? btn("evaluate", "Back to evaluation", "link", "back")
      : `<div class="op-actions">${btn("tune", "Fine-tune weights", "secondary", "sliders")}
    ${btn("compose", "Use in Orchestrators", "secondary", "routes")}
    ${btn("apply", "Evaluate in Benchmarks", "secondary", "scores")}
    ${!model.saved ? btn("finish", "Finalize " + icon("right"), "primary") : ""}</div>
    ${model.target.trial ? '<p class="hint">Reusing this checkpoint keeps a separate local copy of the weights. It does not run final tests.</p>' : ""}
    ${infer && !["problem", "file"].includes(check.query.kind) ? '<p class="hint">Other workspaces open these weights with the equation input. The custom query stays here.</p>' : ""}`;
    const modelView = card(
      locked ? "Candidate" : "Model",
      modelBlock(model, db) +
        (locked
          ? `<div class="op-band">${icon("lock")}<span>This locks one candidate and one final ID/OOD test protocol. Generated tests use fresh queries. Check the reference scheme before locking.</span></div>`
          : "") +
        (active ? "" : action),
      model.target.trial ? btn("train", "Training history", "link") : btn("library", "Change model", "link"),
    );
    const empty = card(
      locked ? "Independent test" : infer ? "Unlabeled prediction" : "Development checks",
      (locked
        ? "<p>Check that you are ready to save this version. Only the locked candidate can use these final trajectories. The library retains the model, its training record and the test report.</p>"
        : infer
          ? "<p>Run the selected model on one input. Inspect values, play the trajectory and export the prediction.</p>"
          : "<p>Compare predictions to references using fresh development samples. Return to training setup to refine a copy of these weights.</p>") +
        `<div class="op-rule">${physicsSummary(model.problem, db)}</div>`,
    );
    return `<div class="op-layout op-evaluation"><aside class="op-side">
  ${card(locked ? "Final protocol" : "Assessment", cfg, btn("dataHelp", "Dataset guide", "link"))}</aside>
  <div class="op-stack">${modelView}${run ? assessment(run, metricNames, history) : empty}</div></div>${predictions(run)}`;
  }
  function render() {
    dispose();
    notice();
    nav();
    const current = shown();
    const body =
      stage === 0
        ? architecture(draft, db)
        : stage === 1
          ? setup(draft, db, catalog, device, origin)
          : stage === 2
            ? trainingView(
                draft,
                db,
                summary,
                trial,
                origin,
                parent?.validation_key && parent.validation_key === trial?.validation_key ? parent : null,
                chartMode,
                log,
              )
            : evaluatePage();
    setMarkup(container, intro() + (stage === 1 && generated ? datasetReport(generated) : "") + body);
    const planNow = plan();
    if (planNow?.data?.source === "scheme") {
      bindSchemes(container, {
        problem: planNow.problem,
        mesh: planNow.data.grid,
        eq: db.byId.get(planNow.problem.family),
        request,
        get: () => planNow.data.scheme,
        change: (key, scheme) => {
          edited();
          planNow.data.scheme = scheme;
          render();
        },
        error: fail,
      });
    }
    if (stage === 2 && $("opLearning")) {
      resize = new ResizeObserver(drawLoss);
      resize.observe($("opLearning"));
      drawLoss();
    }
    if ($("opTrend")) {
      resize = new ResizeObserver(drawTrend);
      resize.observe($("opTrend"));
      drawTrend();
    }
    if ($("opPrediction")) fieldView();
    if (active) {
      for (const el of container.querySelectorAll("button,select,input"))
        if (!el.matches('[data-op="pause"],[data-op="cancel"],#opChartMode,#opLog,.op-cursor input'))
          el.disabled = true;
    }
    $("openPlan").disabled = !!active;
    if (current?.request && (stage === 2 || stage === 4 || active || model?.unavailable)) {
      lastPlan = current.request;
      $("savePlan").disabled = false;
    } else validate(0);
  }
  function changeFamily(id, file) {
    const eq = db.byId.get(id),
      p = presetProblem(eq, file);
    const useName = draft.name === nameFor(draft.problem, db);
    const old = draft.data.grid,
      updated = newPlan(p);
    const previous = draft.problem.family === id;
    draft.problem = p;
    if (useName) draft.name = updated.name;
    draft.data = updated.data;
    if (file?.resolution) draft.data.grid.resolution = file.resolution;
    if (!previous) {
      draft.samples = updated.samples;
      draft.validation = updated.validation;
      if (draft.architecture.radius) draft.architecture.radius = updated.architecture.radius;
    } else if (!file) draft.data.grid = old;
  }
  function setupSource(current, key) {
    const src = current.data;
    if (key !== "scheme") delete src.scheme;
    if (key === "pdebench") {
      const files = trainingFiles(db, current.problem);
      const file = db.byFilename.get(src.dataset) ?? files[0];
      if (!file) return;
      src.dataset = file.name;
      src.source = "pdebench";
      src.dt = null;
      delete src.digest;
      if (current.operation === "train" && !current.target)
        current.problem = presetProblem(db.byId.get(file.family), file);
      if (current.operation === "finalize" || (current.distribution && current.distribution !== "id"))
        current.shift ??= 1.6;
    } else if (isDataset(key)) {
      const dataSets = sourcesFor(catalog, key);
      const d =
        dataSets.find((d) => d.name === src.dataset) ??
        dataSets.find((d) => d.problem.family === current.problem.family) ??
        dataSets[0];
      if (!d) return;
      src.grid = copy(d.grid);
      src.source = key;
      src.dataset = d.name;
      src.digest = d.digest;
      src.dt = null;
      if (current.operation === "train") {
        if (!current.target) current.problem = copy(d.problem);
        current.samples = Math.min(current.samples, d.splits.train ?? current.samples);
        current.validation = Math.min(current.validation, d.splits.validation ?? current.validation);
      } else {
        delete current.shift;
        const keys =
          current.operation === "finalize"
            ? ["final_id", "final_ood"]
            : current.distribution === "both"
              ? ["id", "ood"]
              : [current.distribution];
        current.samples = Math.min(current.samples, ...keys.map((k) => d.splits[k] ?? current.samples));
      }
    } else {
      src.source = key;
      if (key === "scheme")
        src.scheme ??= {
          method: "cg",
          options: { ...db.byId.get(current.problem.family).fem.cg.defaults },
        };
      src.dt = null;
      delete src.dataset;
      delete src.digest;
      if (current.operation === "finalize" || (current.distribution && current.distribution !== "id"))
        current.shift ??= 1.6;
    }
  }
  function normalizeStack() {
    const a = draft.architecture,
      k = blockKinds(a);
    a.radius = k.some((kind) => ["fourier", "branch"].includes(kind))
      ? a.radius || (draft.problem.bounds.length === 1 && 5) || 2
      : 0;
    a.rank = k.includes("branch") ? a.rank || 16 : 0;
  }
  function edited() {
    if (stage <= 1) {
      if (generated && draft.data.digest !== generated.report?.digest) generated = null;
      trial = model = parent = check = result = protocol = final = null;
    } else if (stage === 3) {
      result = null;
      protocol = null;
      final = null;
    }
    nav();
  }
  function change(target) {
    if (active || submitted) return;
    const path = target.dataset.bind,
      current = plan();
    if (!path || !current) return;
    const parts = path.split("."),
      key = parts.pop();
    const holder = parts.reduce((v, k) => v[k], current);
    const value =
      target.type === "number"
        ? target.value === "" && path === "data.dt"
          ? null
          : target.valueAsNumber
        : target.value;
    if (Object.is(holder[key], value)) return;
    let refresh = !!shown() || (!!trial && stage <= 1);
    edited();
    if (path === "problem.family") {
      changeFamily(value);
      render();
      return;
    }
    if (path.startsWith("criterion.limits.") && target.value === "") delete holder[key];
    else holder[key] = path === "query.project" ? value === "true" : value;
    if (path === "criterion.metric") refresh = true;
    if (path === "problem.preset") changeFamily(current.problem.family, db.byFilename.get(value));
    if (path === "data.source" || path === "data.dataset") setupSource(current, current.data.source);
    if (path === "distribution") {
      if (current.criterion && value !== "both")
        delete current.criterion.limits[value === "id" ? "ood" : "id"];
      if (isDataset(current.data.source)) {
        if (sourcesFor(catalog, current.data.source).some((d) => d.name === current.data.dataset))
          setupSource(current, current.data.source);
      } else if (value === "id") delete current.shift;
      else current.shift ??= 1.6;
    }
    if (path === "query.kind") {
      current.query = { kind: value };
      if (value === "shifted") current.query.shift = 1.6;
      if (value === "file")
        Object.assign(current.query, {
          preset: db.byId
            .get(current.problem.family)
            .files.find((f) => f.available && (!current.problem.preset || current.problem.preset === f.name))
            .name,
          sample: 0,
          project: false,
        });
    }
    if (path.startsWith("architecture.blocks.")) {
      normalizeStack();
      if (key === "kind") refresh = true;
    }
    if (
      [
        "data.source",
        "data.dataset",
        "problem.preset",
        "problem.profile",
        "problem.boundary",
        "distribution",
        "data.grid.kind",
        "query.kind",
      ].includes(path)
    )
      refresh = true;
    if (refresh) {
      render();
      if (target.type === "number" || target.type === "text") {
        const control = container.querySelector('[data-bind="' + path + '"]');
        control?.focus({ preventScroll: true });
        if (target.type === "text") control?.setSelectionRange(target.selectionStart, target.selectionEnd);
      }
    } else validate();
  }
  function motion(key, row) {
    const a = draft.architecture,
      blocks = a.blocks;
    if (draft.target || active) return;
    if (key === "add") blocks.push({ kind: $("opAddKind").value, activation: "silu", skip: 0.5 });
    if (key === "block-copy") blocks.splice(row + 1, 0, copy(blocks[row]));
    if (key === "block-close") blocks.splice(row, 1);
    if (key === "block-up" || key === "block-down") {
      const to = row + (key === "block-up" ? -1 : 1);
      [blocks[to], blocks[row]] = [blocks[row], blocks[to]];
    }
    normalizeStack();
    edited();
    render();
  }

  async function catalogAndHistory() {
    [catalog, history] = await Promise.all([request(API), request(API + "/runs")]);
  }
  async function fromTarget(target, fp) {
    if (target.trial) {
      try {
        const run = await request(runURL(target.trial));
        if (!run.cleaned && run.epoch != null) {
          const pick = trialModel(run, target.checkpoint);
          if (!fp || pick.fingerprint === fp) return { model: pick, run };
        }
      } catch (e) {
        if (!fp) throw e;
      }
    }
    return { model: catalog.models.find((m) => m.target.model === (fp || target.model)), run: null };
  }
  function useSaved(m) {
    const fresh = newPlan(copy(m.problem));
    fresh.architecture = copy(m.architecture);
    if (m.grid) fresh.data.grid = copy(m.grid);
    fresh.data.grid.frames = m.frames;
    fresh.target = copy(m.target);
    fresh.name = (m.name + " · Fine-tune").slice(0, 80);
    fresh.training.rate = 0.0005;
    reset(fresh);
    origin = m.name;
    model = m;
  }
  async function openModel(m) {
    if (!m) throw Error("This model is no longer available.");
    useSaved(m);
    startCheck("infer");
    goto(3);
  }
  async function loadPlan(raw) {
    const value = await request(API + "/preview", raw);
    const current = value.request;
    if (current.operation === "generate") {
      reset({
        ...newPlan(current.problem),
        data: current.data,
        samples: current.samples,
        validation: current.validation,
      });
      goto(1);
      generateDialog(current);
      return;
    }
    if (current.operation === "train") {
      reset(current);
      summary = value.summary;
      origin = value.parent?.name || short(value.parent?.fingerprint);
      if (!value.parent) origin = "";
      goto(1);
      return;
    }
    const source = await fromTarget(current.target, value.parent.fingerprint);
    if (!source.model) throw Error("The referenced model is unavailable.");
    useSaved(source.model);
    if (source.run) {
      trial = source.run;
      draft = copy(trial.request);
      summary = trial.summary;
    }
    if (current.operation === "finalize") {
      protocol = current;
      goto(4);
    } else {
      check = current;
      goto(3);
    }
  }
  async function openRun(run, scroll = true) {
    clearTimeout(pollTimer);
    const wasActive = active === run.id;
    active = live(run) ? run.id : null;
    if (run.operation === "validate" && run.status === "success")
      assessmentPlans.set(trialKey(run.parent), copy(run.request));
    if (run.operation === "generate") {
      await showDataset(run);
    } else if (run.operation === "train") {
      const prior = assessmentPlans.get(trialKey(run.parent));
      if (prior && !assessmentPlans.has(run.id)) assessmentPlans.set(run.id, copy(prior));
      const oldParent = parent;
      draft = copy(run.request);
      trial = run;
      summary = run.summary;
      origin = run.parent?.name || run.parent?.fingerprint?.slice(0, 10) || "";
      parent = null;
      model = check = result = protocol = final = null;
      if (run.parent?.trial) {
        parent =
          oldParent?.id === run.parent.trial
            ? oldParent
            : await request(runURL(run.parent.trial)).catch(() => null);
      }
      if (!active && run.epoch >= 1 && !run.cleaned) {
        model = trialModel(run);
        startCheck();
      }
      stage = 2;
    } else {
      if (run.saved) await catalogAndHistory();
      const source = run.saved
        ? { model: catalog.models.find((m) => m.target.model === run.fingerprint && m.saved) }
        : await fromTarget(run.request.target, run.parent?.fingerprint);
      if (source.model) {
        useSaved(source.model);
        if (source.run) {
          trial = source.run;
          draft = copy(trial.request);
          summary = trial.summary;
          parent = trial.parent?.trial ? await request(runURL(trial.parent.trial)).catch(() => null) : null;
        }
      } else {
        reset();
        model = { unavailable: true };
      }
      if (run.operation === "finalize") {
        stage = 4;
        protocol = copy(run.request);
        final = run;
        if (run.saved) startCheck("infer");
        protocol = copy(run.request);
      } else {
        stage = 3;
        check = copy(run.request);
        result = run;
      }
    }
    if (wasActive && !active && !run.saved) history = await request(API + "/runs");
    if (visible) {
      render();
      if (scroll) window.scrollTo({ top: 0, behavior: "instant" });
    }
    if (active) queuePoll();
  }
  function queuePoll(ms = 280) {
    clearTimeout(pollTimer);
    if (active) pollTimer = setTimeout(safeCall(poll), ms);
  }
  async function poll() {
    const key = active;
    if (!key) return;
    let run;
    try {
      run = await request(runURL(key));
    } catch (e) {
      if (active === key) {
        queuePoll(1200);
        notice("Connection interrupted. Reconnecting to the running experiment…");
      }
      return;
    }
    if (active !== key) return;
    if (!live(run)) {
      await openRun(run, false);
      return;
    }
    notice();
    if (run.operation === "generate") generated = run;
    else if (run.operation === "train") trial = run;
    else if (run.operation === "finalize") final = run;
    else result = run;
    if (visible) {
      if ($("opProgress")) setMarkup($("opProgress"), progress(run));
      if (trial === run && $("opLossNumbers")) {
        setMarkup($("opLossNumbers"), trainNumbers(run));
        drawLoss();
      }
    }
    queuePoll();
  }
  function datasetReport(run) {
    const ready = run.status === "success" && draft.data.digest === run.report?.digest;
    return card(
      `Dataset · <b translate="no">${safe(run.request.dataset)}</b>`,
      `<div id="opProgress">${progress(run)}</div>${controls(run)}
     ${ready ? `<p class="hint">Training data selected below · ${safe(run.report.digest.slice(0, 12))}. The generated dataset stays in the local library and includes development partitions only.</p>` : ""}
     ${exportsFor(run)}`,
      "",
      "generation",
    );
  }
  async function showDataset(run) {
    const previous = generationDraft?.id === run.id ? generationDraft.draft : null;
    const spec = run.request;
    const next = previous ? copy(previous) : newPlan(copy(spec.problem));
    next.samples = spec.samples;
    next.validation = spec.validation;
    next.data = copy(spec.data);
    if (run.status === "success") {
      await catalogAndHistory();
      const row = catalog.generated.find(
        (item) => item.name === spec.dataset && item.digest === run.report.digest,
      );
      if (row) {
        next.data.dataset = row.name;
        setupSource(next, "library");
      }
    }
    reset(next);
    if (previous) origin = generationDraft.origin;
    generated = run;
    if (!active) generationDraft = null;
    stage = 1;
  }
  function generateDialog(spec = null) {
    const name = spec?.dataset ?? draft.problem.family.replaceAll("_", "-") + "-" + Date.now().toString(36);
    const parts = spec?.development ?? Math.min(4, draft.validation);
    dialogPage(
      "Generate a dataset",
      `<p>Generate ${draft.samples} training pairs and ${draft.validation} validation pairs with the current scheme. Save whole trajectories for reuse with any architecture.</p>
      <div class="op-fields">
      <label class="op-input">Dataset name<input id="generationName" type="text" maxlength="64" value="${safe(name)}" required></label>
      <label class="op-input">Development pairs per distribution<input type="number" id="generationSize" min="0" max="128" step="1" value="${parts}"></label>
      <label class="op-input">OOD multiplier<input type="number" id="generationShift" min="1.05" max="4" step=".05" value="${spec?.shift ?? 1.6}"></label></div>
      <p class="hint">Use 0 for training and validation only. Final test data stays separate. Existing datasets are never replaced.</p>
      <p id="generationError" role="alert" class="op-error"></p>
      <div class="op-actions">${btn("closeDialog", "Back", "secondary")}${btn("saveData", "Generate and use", "primary", "play")}</div>`,
    );
    $("generationName").select();
  }
  async function generate(button) {
    const development = $("generationSize").valueAsNumber;
    const payload = {
      operation: "generate",
      problem: draft.problem,
      data: draft.data,
      samples: draft.samples,
      validation: draft.validation,
      dataset: $("generationName").value.trim(),
      development,
      ...(development ? { shift: $("generationShift").valueAsNumber } : {}),
    };
    button.disabled = true;
    try {
      const checked = await request(API + "/preview", payload);
      if (!dialog.open) return;
      generationDraft = { draft: copy(draft), origin };
      dialog.close();
      await submit(null, checked.request);
    } catch (e) {
      if (!dialog.open) throw e;
      setText($("generationError"), e.message);
    } finally {
      button.disabled = false;
    }
  }
  async function submit(resume = null, current = lastPlan) {
    if (submitted || active || (!resume && !current)) return;
    submitted = true;
    previewSeq++;
    nav();
    notice();
    for (const b of container.querySelectorAll("button,input,select")) b.disabled = true;
    $("openPlan").disabled = true;
    try {
      const started = resume
        ? await request(runURL(resume) + "/resume", {})
        : await request(API + "/runs", current);
      active = started.id;
      if (current?.operation === "generate" && generationDraft) generationDraft.id = started.id;
      const full = await request(runURL(started.id));
      submitted = false;
      await openRun(full);
    } catch (e) {
      submitted = false;
      if (active) queuePoll();
      render();
      throw e;
    }
  }
  function refine() {
    if (!enabledModel()) return;
    const m = model;
    const base = trial ? copy(trial.request) : newPlan(copy(m.problem));
    base.name = (m.name.replace(/ · Fine-tune$/, "") + " · Fine-tune").slice(0, 80);
    base.target = copy(m.target);
    base.architecture = copy(m.architecture);
    if (!trial && m.grid) base.data.grid = copy(m.grid);
    base.data.grid.frames = m.frames;
    base.training.rate = Math.max(1e-8, Number((base.training.rate / 4).toPrecision(4)));
    base.training.update = "all";
    reset(base);
    origin = m.name + (m.target.trial ? ` · ${m.target.checkpoint} checkpoint` : "");
    goto(1);
  }
  function dialogPage(title, body) {
    setMarkup(
      dialog,
      `<div class="op-row"><h2 id="opDialogTitle">${safe(title)}</h2>${btn("closeDialog", "", "plain", "close", 'aria-label="Close dialog"')}</div>${body}`,
    );
    if (!dialog.open) dialog.showModal();
  }
  function listing(models) {
    dialogPage(
      models ? "Model library" : "Operator experiments",
      `<p>${models ? "Open a model for inference, evaluation or fine-tuning." : "Reopen training, predictions and test reports from local storage."}</p>
   ${
     models
       ? `<div class="op-row">
   ${btn("import", "Import weights", "secondary", "file")}
   <small id="opImportNote" role="status">Scientific Solvers NPZ · up to 48 MiB · stored locally</small>
   <input type="file" id="opWeights" hidden accept=".npz"></div>`
       : ""
   }
   <div class="op-search"><input type="search" id="opSearch" aria-label="Search" placeholder="Search by name, equation or ID">
   <select id="opFilter" aria-label="Filter entries">${menu(models ? { all: "All models", saved: "Saved versions", default: "Default models", imported: "Imported weights" } : { all: "All operations", ...ops }, "all")}</select>
   <select id="opFamily" aria-label="Filter by equation">${menu({ all: "All equations", ...Object.fromEntries(db.equations.map((q) => [q.id, q.name])) }, "all")}</select></div>
   <div id="opFound" class="hint"></div>
   <div id="opItems"></div>${models && catalog.invalid ? `<p class="op-error">${catalog.invalid} unreadable model files were skipped.</p>` : ""}`,
    );
    function search() {
      const text = $("opSearch").value.toLowerCase().trim(),
        filter = $("opFilter").value,
        family = $("opFamily").value;
      const rows = (models ? catalog.models : history).filter((row) => {
        const id = models ? row.problem.family : row.family;
        const tag = models ? (row.saved ? "saved" : row.imported ? "imported" : "default") : row.operation;
        const key = [
          id,
          row.id,
          row.name,
          row.target?.model,
          searchable(db.byId.get(id)),
          row.problem?.profile,
          JSON.stringify(row.problem?.parameters),
        ]
          .join(" ")
          .toLowerCase();
        return (
          (family === "all" || id === family) && (filter === "all" || tag === filter) && key.includes(text)
        );
      });
      setText($("opFound"), rows.length + (rows.length === 1 ? " match" : " matches"));
      setMarkup($("opItems"), models ? libraryItems(rows, db) : historyItems(rows, db));
    }
    $("opSearch").oninput = $("opFilter").onchange = $("opFamily").onchange = search;
    search();
    $("opSearch").focus();
  }
  async function cleanup(key) {
    const data = await request(runURL(key) + "/cleanup", { apply: false });
    const record = await request(runURL(key));
    dialogPage(
      "Review cleanup",
      `<p translate="no">${safe(record.name)} · ${short(key)}</p>
   ${stats([
     ["Temporary files", data.files],
     ["Space to reclaim", number(data.bytes / 1024 ** 2) + " MiB"],
   ])}
   <p>${record.operation === "train" ? "This removes the temporary best and latest weights and optimizer state. You will no longer be able to resume or fine-tune from this trial." : "This removes temporary model copies and any stored prediction and reference fields for this run."}</p>
   <p>Saved model versions, metrics, plans, original datasets and all other runs stay available.</p>
   ${record.request.query?.kind === "arrays" ? "<p>Custom input values stay in the saved query plan.</p>" : ""}
   <div class="op-actions">${btn("closeDialog", "Keep files")}${btn("remove", "Remove temporary files", "stop", "", `data-id="${key}" ${data.files ? "" : "disabled"}`)}</div>`,
    );
  }

  function guide() {
    dialogPage(
      "Dataset guide",
      `<h3>Generated examples</h3><p>Select Generated · Scheme to configure finite element references. Generate a reusable dataset or solve on demand while training. Periodic advection also supports exact translation of a piecewise-linear field. Physics stays fixed across the dataset. Realizations change.</p>
  <h3>PDEBench training archives</h3><p>Only available files marked as training can supply labels. Each consecutive group of ten trajectories uses positions 0–4 for training, 5 for validation, 6–7 for ID and shifted development checks, and 8–9 for independent tests. ID references come from the file. Shifted inputs use fresh FEM solves.</p>
  <h3>Local trajectories</h3><p data-passage>Create a dataset with <code>scientific_solvers.lab.write_dataset</code> below the server’s <code>--data-dir</code>. Assign each complete trajectory to exactly one partition. Only declared local datasets appear here.</p>
  <p data-passage><b>train</b> and <b>validation</b> supply fitting and checkpoint selection. <b>id</b> and <b>ood</b> support repeated development checks. <b>final_id</b> and <b>final_ood</b> are reserved for a locked candidate.</p>
  <h3>Input only</h3><p data-passage>Inference accepts a PDEBench initial sample or an input JSON containing <code>state</code> indexed by vertex and channel. Include <code>force</code> for incompressible flow. Darcy uses only <code>permeability</code> indexed by cell.</p>
  <div class="op-actions">${btn("closeDialog", "Done", "primary")}</div>`,
    );
  }
  async function action(button) {
    const { stage: jump, template, op: key, row, id, run, model: fp, saved } = button.dataset;
    if (key === "closeDialog") {
      dialog.close();
      return;
    }
    if (!active && !submitted && key === "generate") return generateDialog();
    if (!active && !submitted && key === "saveData") return generate(button);
    if (key === "dataHelp") {
      guide();
      return;
    }
    if (active || submitted) {
      if (["pause", "cancel"].includes(key) && active) {
        button.disabled = true;
        try {
          await request(runURL(active) + "/" + key, {});
          queuePoll(80);
        } catch (e) {
          button.disabled = false;
          throw e;
        }
      } else if (run) {
        dialog.close();
        notice("Wait for the active experiment or stop it before opening another.");
      }
      return;
    }
    if (jump != null) return goto(+jump);
    if (template) {
      draft.architecture = makeStack(
        template,
        draft.architecture.width,
        draft.architecture.radius || 3,
        draft.architecture.rank || 16,
      );
      edited();
      render();
      return;
    }
    if (key === "add" || key?.startsWith("block-")) return motion(key, +row);
    if (fp) {
      dialog.close();
      return openModel(catalog.models.find((m) => m.target.model === fp && String(m.saved) === saved));
    }
    if (run) {
      dialog.close();
      return openRun(await request(runURL(run)));
    }
    switch (key) {
      case "new":
        reset();
        goto(0);
        break;
      case "resetStack":
        draft.architecture = newPlan(draft.problem).architecture;
        edited();
        render();
        break;
      case "architecture":
        goto(0);
        break;
      case "setup":
        goto(1);
        break;
      case "train":
        goto(2);
        break;
      case "evaluate":
        goto(3);
        break;
      case "finish":
        goto(4);
        break;
      case "submit":
        await submit();
        break;
      case "resume":
        await submit(id);
        break;
      case "edit": {
        const prior = draft;
        const source = origin;
        reset(prior);
        origin = source;
        goto(1);
        break;
      }
      case "tune":
        refine();
        break;
      case "detach":
        delete draft.target;
        draft.training.update = "all";
        origin = "";
        edited();
        render();
        break;
      case "validation":
      case "inference": {
        const next = key === "validation" ? "validate" : "infer";
        if (next !== check?.operation || stage !== 3) startCheck(next);
        goto(3);
        break;
      }
      case "library":
        await catalogAndHistory();
        listing(true);
        break;
      case "import":
        $("opWeights").click();
        break;
      case "inputFile":
        $("opInputFile").click();
        break;
      case "inputExample":
      case "meshFile": {
        const field = key === "inputExample" ? "inputs" : "mesh";
        button.disabled = true;
        try {
          const data = await request(API + "/template", { ...check, query: { kind: "problem" } });
          download("operator-" + field + ".json", data[field]);
        } finally {
          button.disabled = false;
        }
        break;
      }
      case "probe":
        button.disabled = true;
        setText($("opDevice"), "Checking PyTorch and CUDA…");
        try {
          const info = await request(API + "/device", {});
          device = "PyTorch " + info.version + " · " + (info.cuda ? info.device : "CPU only");
          if ($("opDevice")) setText($("opDevice"), device);
        } finally {
          button.disabled = false;
        }
        break;
      case "compose":
      case "apply": {
        const cfg = stage === 4 ? protocol : check;
        button.disabled = true;
        try {
          const pinned = model.target.trial ? await request(API + "/reuse", { target: model.target }) : model;
          // Retain the training scheme when composing directly from a trial.
          // Development or test reference choices never configure routing.
          const training = model.target.trial && trial?.id === model.target.trial ? trial : null;
          const teacher =
            training?.request.data.source === "scheme" ? training.request.data : training?.summary.teacher;
          await apply(
            pinned,
            cfg.data.grid,
            cfg.operation === "infer" ? cfg.data.seed : model.problem.seed,
            cfg.query,
            key === "compose" ? "orchestrators" : "benchmarks",
            teacher,
          );
        } finally {
          button.disabled = false;
        }
        break;
      }
      case "cleanup":
        await cleanup(id);
        break;
      case "remove": {
        button.disabled = true;
        const removed = await request(runURL(id) + "/cleanup", { apply: true });
        dialog.close();
        if (shown()?.id === id) await openRun(await request(runURL(id)), false);
        else if (model?.target?.trial === id || draft.target?.trial === id) {
          reset();
          goto(0);
        }
        notice(`Removed ${removed.files} temporary files. Saved models and reports were retained.`);
        break;
      }
    }
  }
  root.onclick = safeCall(async (e) => {
    const target = e.target.closest("[data-op],[data-stage],[data-template],[data-run],[data-model]");
    if (!target || target.disabled) return;
    e.preventDefault();
    try {
      await action(target);
    } catch (error) {
      if (dialog.open) dialog.close();
      throw error;
    }
  });
  root.oninput = (e) => {
    const t = e.target;
    if (t.dataset.bind && ["text", "number"].includes(t.type)) change(t);
  };
  root.onchange = safeCall(async (e) => {
    const t = e.target;
    if (t.dataset.bind && (t.tagName === "SELECT" || ["number", "text"].includes(t.type))) change(t);
    if (t.id === "opLimits") {
      edited();
      const cfg = plan();
      if (t.checked)
        cfg.criterion = {
          field: db.byId.get(cfg.problem.family).fields[0],
          metric: cfg.metrics[0],
          limits: {},
        };
      else delete cfg.criterion;
      render();
    }
    if (t.dataset.metric) {
      edited();
      const cfg = plan();
      cfg.metrics = [...container.querySelectorAll("[data-metric]:checked")].map(
        (item) => item.dataset.metric,
      );
      if (!cfg.metrics.includes(cfg.criterion?.metric)) delete cfg.criterion;
      render();
    }
    if (t.id === "opCheckpoint") {
      model = trialModel(trial, t.value);
      final = null;
      startCheck(check?.operation);
      if (stage === 4) protocol = defaultCheck("finalize");
      render();
    }
    if (t.id === "opCompare") await compare(t.value);
    if (t.id === "opWeights") await importWeights(t);
    if (t.id === "opSample") fieldView(+t.value);
    if (t.id === "opChartMode") {
      chartMode = t.value;
      drawLoss();
    }
    if (t.id === "opLog") {
      log = t.checked;
      drawLoss();
    }
    if (["opDiagnostic", "opDiagnosticField"].includes(t.id)) drawTrend();
  });
  async function importWeights(input) {
    const file = input.files[0],
      note = $("opImportNote"),
      trigger = dialog.querySelector('[data-op="import"]');
    input.value = "";
    if (!file || active || submitted) return;
    if (!file.size || file.size > 48 * 1024 * 1024 || !file.name.toLowerCase().endsWith(".npz")) {
      setText(note, "Choose a Scientific Solvers NPZ up to 48 MiB.");
      return;
    }
    setText(note, "Checking model structure and fingerprint…");
    trigger.disabled = true;
    try {
      const item = await request(API + "/import", file);
      await catalogAndHistory();
      if (dialog.open && input.isConnected && !active && !submitted) {
        dialog.close();
        await openModel(item);
      }
    } catch (e) {
      setText(note, e.message);
    } finally {
      trigger.disabled = false;
    }
  }
  async function readFile(input) {
    const file = input.files[0];
    input.value = "";
    if (!file || active) return;
    if (file.size > 3900000) throw Error("Choose a JSON file smaller than 3.9 MB.");
    const value = await readJSON(file);
    if (input.id === "opInputFile") {
      if (check?.query?.kind === "arrays") {
        check.query.values = value;
        edited();
        render();
      }
    } else await loadPlan(value);
  }
  $("opInputFile").onchange = safeCall((e) => readFile(e.target));
  $("opPlanFile").onchange = safeCall((e) => readFile(e.target));
  $("openPlan").onclick = () => $("opPlanFile").click();
  $("savePlan").onclick = () => {
    if (lastPlan) download("operator-" + lastPlan.operation + ".json", lastPlan);
  };
  let opening = 0;
  async function show(study, external) {
    const ticket = ++opening;
    visible = true;
    dispose();
    lastPlan = null;
    $("savePlan").disabled = $("openPlan").disabled = true;
    $("opSteps").replaceChildren();
    setMarkup(container, '<div class="loading" role="status">Opening Operators…</div>');
    try {
      const values = await Promise.all([request(API), request(API + "/runs")]);
      if (ticket !== opening) return;
      [catalog, history] = values;
      const pending = history.find(live);
      if (pending || active) {
        const run = await request(runURL(pending?.id || active));
        if (ticket !== opening) return;
        await openRun(run);
        loaded = true;
        return;
      }
      if (!loaded) {
        reset();
        loaded = true;
      }
      if (external) return await loadPlan(external);
      const changes = [];
      if (study) {
        const pinned = study.operator && catalog.models.find((m) => m.target.model === study.operator);
        if (pinned) return await openModel(pinned);
        if (study.operator)
          changes.push("The pinned weights are unavailable. This is a new, untrained plan.");
        const fresh = newPlan(study.problem),
          source = study.mesh;
        const n = Array.isArray(source.resolution) ? source.resolution : [source.resolution];
        if (!source.points && n.every((v) => v === n[0]) && n[0] <= [2048, 64, 12][n.length - 1]) {
          fresh.data.grid = {
            resolution: n[0],
            kind: source.kind,
            grid_seed: source.seed ?? 0,
            frames: Math.min(study.frames, 65),
          };
          if (study.frames > 65) changes.push(`The operator grid uses 65 frames instead of ${study.frames}.`);
        } else {
          const grid = fresh.data.grid;
          changes.push(
            `Operator datasets require a generated mesh with equal intervals per axis. Review the new ${grid.kind} grid (${grid.resolution} intervals per axis, ${grid.frames} frames).`,
          );
        }
        if (study.sample != null || study.samples)
          changes.push(
            "File observations stay in Benchmarks. This training plan uses fresh generated inputs.",
          );
        if (study.teacher) {
          fresh.data.source = "scheme";
          fresh.data.scheme = copy(study.teacher);
          fresh.data.dt = study.dt ?? null;
        }
        reset(fresh);
        stage = study.generate ? 1 : 0;
      }
      render();
      if (changes.length) notice(changes.join(" "));
    } catch (e) {
      if (ticket !== opening) return;
      if (draft) render();
      else container.replaceChildren();
      fail(e);
    }
  }
  function hide() {
    ++opening;
    visible = false;
    dispose();
    if (dialog.open) dialog.close();
  }
  return {
    show,
    hide,
    history: safeCall(async () => {
      history = await request(API + "/runs");
      listing(false);
    }),
  };
}
