// Creates one private dataset, named recipes and two small operators on a disposable server.
window.testWorkspaces = async function* ({
  inChinese,
  hasChinese,
  caption,
  source,
  toggleDisplay,
  el,
  assert,
  wait,
  click,
  change,
  ready,
  next,
  stage,
  openFile,
  captured,
  downloadFile,
  two,
  layout,
}) {
  const uid = Date.now().toString(36);
  const tab = async (key) => {
    click("#" + key);
    await wait(() => el("#" + key + "[aria-current=page]") && location.hash === "#" + key);
  };
  const at = async (n) =>
    wait(() => el(`[data-step="${n}"][aria-current]`) && el("#solverMain:not([hidden])"));
  const act = async (name) => {
    const sel = `#opStage [data-op="${name}"]:enabled`;
    await wait(() => el(sel), 48000);
    click(sel);
    await two();
  };
  const bind = (key, value) => change(`#opStage [data-bind="${key}"]`, value);
  const recipe = async (name) => {
    click("[data-recipe=save]");
    await wait(() => el("#saveRecipe input"));
    change("#saveRecipe input", name);
    click("#saveRecipe button");
    await wait(() => el("#savedDone"));
    click("#savedDone");
    await two();
    const catalog = await (await fetch("/api/library")).json();
    const item = catalog.items.find((r) => r.name === name);
    assert(item, "Saved recipe");
    return item;
  };
  const cellLabel = (node) => {
    const copy = node.cloneNode(true);
    for (const id of copy.querySelectorAll("code")) id.remove();
    return copy.textContent.trim();
  };
  const choices = () => [...document.querySelectorAll("[data-workspace]")].map(cellLabel);
  await ready();
  assert(
    choices().join() === ["Schemes", "Operators", "Orchestrators", "Benchmarks"].map(caption).join(),
    "Workspace tabs",
  );
  assert(location.hash === "#schemes", "Default route");
  yield* layout("schemes");
  click("[data-eq=advection_1d]");
  await ready();
  await stage(3);
  click("[data-send=application]");
  await wait(() => el(".pair-note"));
  await ready();
  const paired = await captured("#saveConfig");
  assert(
    paired.workspace === "schemes" && paired.problem.family === "advection",
    "Basic scheme to variable-input application",
  );
  await stage(0);
  click("#benchTab");
  await ready();
  assert(cellLabel(el("#benchTab")) === caption("Applications"), "Applications catalogue");
  click("[data-eq=advection]");
  await next();
  assert(!el("[name=preset]"), "PDEBench file settings stay in Benchmarks");
  change("[name=end]", 0.25);
  await next();
  assert(!el("[data-method=noem]") && !el("[data-method=neural]"), "Classical methods only");
  click("[data-method=dg]");
  await next();
  change('[name="fem.dg.degree"]', 2);
  await ready();
  change('[name="resolution.0"]', 16);
  await ready();
  change('[name="frames"]', 5);
  await ready();
  const dg = await recipe("DG teacher " + uid);
  const saved = await captured("#saveConfig");
  assert(dg.scheme.options.degree === 2, "Stored degree");
  yield* layout("reuse");
  click("[data-send=operators]");
  await wait(() => el("[data-op=generate]") && el("#savePlan:enabled"));
  assert(el('[data-bind="data.source"]').value === "scheme", "Direct scheme transfer");
  assert(el('[data-setting="fem.dg.degree"]').value === "2", "Teacher order");
  bind("samples", 8);
  bind("validation", 2);
  bind("training.epochs", 3);
  bind("training.batch", 4);
  await wait(() => el("#savePlan:enabled"));
  yield* layout("teacher");
  await act("generate");
  change("#generationName", "workspace-" + uid);
  change("#generationSize", 2);
  click("[data-op=saveData]");
  await wait(() => el("#opStage .generation") && el('[data-bind="data.source"]')?.value === "library", 48000);
  const generated = el("#opStage .generation a");
  assert(generated && (await fetch(generated.href)).ok, "Dataset archive");
  assert(el('[data-bind="data.dataset"]').value === "workspace-" + uid, "Select generated dataset");
  yield* layout("generated");
  await act("train");
  await act("submit");
  await act("evaluate");
  await wait(() => el("#opStage [data-op=compose]:enabled") && el("#savePlan:enabled"));
  const candidate = (await captured("#savePlan")).target;
  assert(candidate.trial && candidate.fingerprint, "Versioned checkpoint");
  await act("compose");
  await at(2);
  await ready();
  await wait(() => el("[data-model-for=input_gate]")?.value === candidate.fingerprint);
  assert(location.hash === "#orchestrators", "Trial to strategy");
  const fromTrial = await captured("#saveConfig");
  assert(
    fromTrial.routes.input_gate.scheme.method === "dg" &&
      fromTrial.routes.input_gate.scheme.options.degree === 2,
    "Reuse the selected numerical teacher",
  );
  const list = el("[data-scheme-list]");
  await wait(() => [...list.options].some((o) => o.textContent.includes(uid)));
  const recipeOption = [...list.options].find((o) => o.textContent.includes(uid));
  const recipeLabel = recipeOption.textContent;
  assert(hasChinese(recipeLabel) === inChinese, "Localized method after the literal recipe name");
  toggleDisplay();
  assert(
    hasChinese(recipeOption.textContent) !== inChinese && recipeOption.textContent.includes(uid),
    "Recipe name survives switching",
  );
  toggleDisplay();
  assert(recipeOption.textContent === recipeLabel, "Recover the method caption");
  change("[data-scheme-list]", recipeOption.value);
  await ready();
  change("[data-policy=limit]", 0);
  await ready();
  const composed = await captured("#saveConfig");
  click("[data-fit=input_gate]");
  await wait(() => el("#opStage [data-op=inference][aria-pressed=true]") && el("#savePlan:enabled"));
  assert(
    (await captured("#savePlan")).target.model === candidate.fingerprint,
    "Open the pinned operator from a strategy",
  );
  await act("compose");
  await at(2);
  await ready();
  assert(
    JSON.stringify(await captured("#saveConfig")) === JSON.stringify(composed),
    "Return from Operators with the same components",
  );
  yield* layout("input-gate");
  await next();
  const strategy = await recipe("Gate " + uid);
  assert(
    strategy.route.operator === candidate.fingerprint && strategy.route.scheme.options.degree === 2,
    "Pinned composition",
  );
  await next();
  click("#next");
  await wait(() => el(".decision") && el(".results .view.ready"));
  assert(
    el(".decision").textContent.includes(caption("Returned DG")) &&
      el(".decision").textContent.includes(caption("Above limit")),
    "Scheme branch",
  );
  yield* layout("decision");

  await tab("schemes");
  await at(3);
  await ready();
  assert(JSON.stringify(await captured("#saveConfig")) === JSON.stringify(saved), "Preserve scheme draft");
  await tab("orchestrators");
  await at(5);
  await wait(() => el(".decision"));
  await stage(0);
  click("[data-strategy=agreement_gate]");
  await next();
  assert(el("#queryEquation").value === "advection", "Strategy query");
  await next();
  assert(
    (await captured("#saveConfig")).routes.agreement_gate.operator === candidate.fingerprint,
    "Preserve components between gates",
  );
  change("[data-policy=limit]", 1e6);
  await ready();
  await stage(4);
  click("#next");
  await wait(() => el(".decision") && el(".results .view.ready"));
  assert(
    el(".decision").textContent.includes(caption("Returned Neural operator")) &&
      el(".decision").textContent.includes(caption("Within limit")),
    "Prediction branch",
  );
  click("[data-send=benchmarks]");
  await at(1);
  await ready();
  assert(location.hash === "#benchmarks" && el("#manyInputs"), "Benchmark protocol");
  click("#manyInputs");
  await ready();
  change("#inputList", "11, 19");
  await ready();
  change("[data-test-setting=metric]", "l2");
  await ready();
  change("[data-test-setting=limit]", 0.25);
  await next();
  for (const row of [strategy, dg]) {
    click("[data-recipe=open]");
    const choice = `#recipes [data-use="${row.id}"]`;
    await wait(() => el(choice));
    click(choice);
    await wait(() => !el("#recipes[open]"));
    await ready();
  }
  click("[data-method=noem]");
  await ready();
  assert(el("[data-method=cg]").disabled, "Four participants per run");
  yield* layout("participants");
  await next();
  click("[data-layout='Left half']");
  const match = await captured("#saveConfig");
  assert(match.elements.length === 8 && match.seeds.join() === "11,19", "Region on shared case");
  await next();
  click("#next");
  await wait(() => el("#scoreboard") && el("#saveFigure:enabled"));
  assert(el("#scoreboard .cohorts").innerText.includes("2/2"), "Coverage");
  const labels = (selector) => [...document.querySelectorAll(selector)].map((r) => cellLabel(r.cells[0]));
  assert(
    labels("#scoreboard > .matrix tbody tr").join() === labels("#scoreboard .cohorts tbody tr").join(),
    "Consistent participant order",
  );
  assert(el("#scoreboard tbody").innerText.includes(caption("Agreement gate")), "Composed participant");
  const scores = await (await fetch(el("#scoreCSV").href)).text();
  assert(scores.trim().split("\n").length === 9, "Eight scores");
  el("#scoreboard .routing-summary").open = true;
  const usage = [...document.querySelectorAll(".routing-summary tbody tr")];
  assert(
    usage.length === 2 && usage[0].cells[1].innerText === "2" && usage[1].cells[2].innerText === "2",
    "Route counts",
  );
  assert(
    scores.includes("route_scheme_seconds") &&
      scores.includes("above_limit") &&
      scores.includes("within_limit"),
    "Trace export",
  );
  yield* layout("scores");
  const series = async () => {
    const blob = await downloadFile("#saveCasePlot");
    const contents = await blob.text();
    const svg = new DOMParser().parseFromString(contents, "image/svg+xml");
    assert(
      blob.type.startsWith("image/svg+xml") &&
        !svg.querySelector("parsererror") &&
        !contents.includes("NaN") &&
        !contents.includes("Infinity"),
      "Valid standalone SVG",
    );
    assert(
      svg.querySelectorAll("g").length === 2 &&
        contents.includes(caption("Seed 11")) &&
        contents.includes(caption("Seed 19")),
      "Chart includes all cases",
    );
    return contents;
  };
  const plot = await series();
  assert(
    plot.includes(caption("Absolute L² gap from CG · P1")) && hasChinese(plot) === inChinese,
    "Score plot",
  );
  const currentCase = el("#resultIndex").value;
  toggleDisplay();
  assert(hasChinese(await series()) !== inChinese, "Case SVG language");
  toggleDisplay();
  const chartReading = el("#caseReading");
  assert(
    el("#resultIndex").value === currentCase &&
      chartReading.textContent === el("[data-case-group][aria-pressed=true]").getAttribute("aria-label"),
    "Keep the selected case and a single reading",
  );
  assert(
    el("#casePlot text").textContent ===
      [caption("Absolute L² gap from CG · P1"), caption("Target ≤ 0.25")].join(" · "),
    "Visible case title",
  );
  assert(hasChinese(el("#casePlot").textContent) === inChinese, "Visible labels follow export");
  el(".case-chart").scrollIntoView({ block: "start" });
  await two();
  yield { shot: "by-case" };
  click("#caseLog");
  await two();
  assert(
    (await series()).includes(caption("Log scale")) && el("#caseLog[aria-pressed=true]"),
    "Logarithmic case chart",
  );
  yield { shot: "log-by-case" };
  click("#caseLog");
  change("#caseMetric", "time");
  await two();
  assert((await series()).includes(caption("Participant solve time · seconds")), "Solve time plot");
  const group = el('[data-case-group="1"]');
  group.focus();
  group.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
  await wait(
    () =>
      el("#saveFigure:enabled") &&
      el("#scoreboard")?.innerText.includes(caption("Seed 19")) &&
      el("#casePlot [aria-pressed=true]")?.dataset.caseGroup === "1",
  );
  assert(
    el("#caseMetric").value === "time" && el("#resultIndex").value === "1",
    "Persist plot choice across cases",
  );
  el('[data-case-group="0"]').dispatchEvent(new MouseEvent("click"));
  await wait(() => el("#saveFigure:enabled") && el("#resultIndex")?.value === "0");
  change("#caseMetric", "score");
  click("#jumpFields");
  await two();
  assert(document.activeElement === el("#methodResults"), "Jump to field comparison");
  change("#resultIndex", 1);
  await wait(() => el("#saveFigure:enabled") && el("#scoreboard").innerText.includes(caption("Seed 19")));
  await stage(2);
  click("[data-method=noem]");
  await ready();
  click("[data-add-version=input_gate]");
  await ready();
  click("#next");
  await wait(() => source(el('[data-status-for="input_gate~2"]')).includes("Duplicate"));
  assert(el("#next").disabled, "Prevent duplicate strategies");
  change('[data-route="input_gate~2"] [data-policy=limit]', 1000);
  await ready();
  await next();
  click("#next");
  await wait(() => el("#scoreboard") && el("#saveFigure:enabled"));
  assert(
    el("#scoreboard").textContent.includes(caption("Input gate · 2")) &&
      el("#scoreboard").textContent.includes(caption("Neural operator")),
    "Distinct variants",
  );
  yield* layout("variants");
  await tab("orchestrators");
  await wait(() => el(".decision"));
  await stage(0);
  click("[data-strategy=noem]");
  await ready();
  await stage(3);
  click("[data-layout='Left half']");
  await next();
  click("#next");
  await wait(() => el(".decision") && el(".results .view.ready"));
  assert(source(el(".decision")).includes("8 neural elements"), "NOEM composition");
  click("#history");
  await wait(() => el("#records [data-id]"));
  const report = [...document.querySelectorAll("#records [data-id]")].find((node) =>
    node.innerText.includes(caption("Benchmarks")),
  );
  assert(report, "Contextual history");
  report.click();
  await wait(() => el("#scoreboard") && el("#saveFigure:enabled"));
  assert(location.hash === "#benchmarks", "Historical module");
  openFile(saved);
  await at(1);
  await ready();
  assert(
    location.hash === "#schemes" && el("[name=end]").value === "0.25",
    "Saved setup reopens in its own workspace",
  );
  location.hash = "#benchmarks";
  await wait(() => el("#scoreboard") && el("#saveFigure:enabled"));
  window.history.back();
  await at(1);
  await ready();
  assert(location.hash === "#schemes", "Back restores the draft");
  await tab("benchmarks");
  await stage(0);
  yield* layout("catalogue");
  click("#basicsTab");
  await ready();
  click("[data-eq=poisson_1d]");
  await next();
  assert(el("[data-test-setting=reference]").value === "analytic", "Analytic benchmark");
  await stage(4);
  click("#next");
  await wait(() => el("#scoreboard") && el(".results .view.ready"));
  assert(el("#scoreboard").textContent.includes(caption("Analytic error")), "Closed form");
  openFile({ ...saved, workspace: "benchmarks", dt: 1e-11, benchmark: { reference: "none" } });
  await at(1);
  await ready();
  await stage(4);
  click("#next");
  await wait(() => el("#scoreboard") && source(el("#notice")).includes("failed"));
  assert(
    el("#scoreboard").innerText.includes(caption("Failed")) && !el("#jumpFields") && !el("#saveBatch"),
    "All participants failed",
  );
  assert((await (await fetch(el("#scoreCSV").href)).text()).includes(",failed,"), "Unscored CSV");
  yield* layout("failed");
  // A strategy can request a new trial and retain its mesh and classical branch.
  openFile(composed);
  await at(1);
  await next();
  await wait(() => el("[data-model-for=input_gate]")?.value === candidate.fingerprint);
  change("[data-model-for=input_gate]", "");
  await wait(() => el("[data-fit=input_gate]")?.textContent.includes(caption("Train in Operators")));
  click("[data-fit=input_gate]");
  await act("setup");
  await wait(() => el('[data-bind="data.source"]'));
  assert(
    el('[data-bind="data.source"]').value === "scheme" && el('[data-setting="fem.dg.degree"]').value === "2",
    "Strategy to teacher",
  );
  bind("samples", 8);
  bind("validation", 2);
  bind("training.seed", 1703);
  bind("training.epochs", 3);
  bind("training.batch", 4);
  await act("train");
  await act("submit");
  await act("evaluate");
  await wait(() => el("#opStage [data-op=compose]:enabled") && el("#savePlan:enabled"));
  const other = (await captured("#savePlan")).target;
  assert(
    other.trial && other.fingerprint && other.fingerprint !== candidate.fingerprint,
    "Distinct checkpoints",
  );
  await act("compose");
  await at(2);
  await ready();
  await wait(() => el("[data-model-for=input_gate]")?.value === other.fingerprint);
  const revised = await captured("#saveConfig");
  const expected = structuredClone(composed);
  expected.routes.input_gate.operator = other.fingerprint;
  assert(JSON.stringify(revised) === JSON.stringify(expected), "Only the selected component changed");
  openFile({
    ...saved,
    workspace: "benchmarks",
    method: "neural",
    operator: candidate.fingerprint,
    fem: undefined,
    benchmark: { reference: "cg" },
  });
  await at(1);
  await next();
  click("#compareMethods");
  await wait(() => el("[data-add-version=neural]"));
  click("[data-add-version=neural]");
  await ready();
  click("#next");
  await at(3);
  const second = '[data-model-for="neural~2"]';
  await wait(() => el(second + ' option[value="' + other.fingerprint + '"]'));
  change(second, other.fingerprint);
  await ready();
  assert(el("[data-model-for=neural]").value === candidate.fingerprint, "Original pin preserved");
  const versions = await captured("#saveConfig");
  assert(versions.versions["neural~2"] === other.fingerprint, "Round trip distinct operator pins");
  yield* layout("versions");
  await next();
  click("#next");
  await wait(() => el("#scoreboard") && el("#saveFigure:enabled"));
  const data = await (await fetch(el("#scoreCSV").href)).text();
  assert(
    data.includes(other.fingerprint) && data.includes(candidate.fingerprint),
    "Both versions in score CSV",
  );
  yield* layout("versions-scored");
  openFile({
    format: saved.format,
    workspace: "benchmarks",
    method: "cg",
    frames: 5,
    problem: { family: "3d_cfd", preset: "BlastWave.hdf5", seed: 910501 },
    mesh: { kind: "structured", resolution: 3 },
  });
  await at(3);
  await wait(() => source(el("#notice")).includes("four intervals"));
  assert(el('[data-step="4"]').disabled, "Block unresolved initial fields");
  for (const d of [0, 1, 2]) change(`[name="resolution.${d}"]`, 4);
  await ready();
  assert(el('[data-step="4"]:enabled'), "Correct the mesh in place");
  yield* layout("repaired");
  return {
    meshSupport: true,
    plots: true,
    failed: true,
    dataset: true,
    trial: true,
    strategies: 3,
    variants: true,
    checkpoints: 2,
    benchmarks: 5,
    participants: 4,
    library: true,
    drafts: true,
    back: true,
  };
};
void 0;
