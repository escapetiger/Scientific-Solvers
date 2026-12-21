// Use a disposable models directory. The test creates experiments and saves one model.
window.testOperatorMode = async function* ({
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
  openFile,
  captured,
  two,
  layout,
}) {
  await ready();
  click("#operators");
  const enabled = (key) => wait(() => el('#opStage [data-op="' + key + '"]:enabled'), 48000);
  const act = async (key) => {
    await enabled(key);
    click('#opStage [data-op="' + key + '"]');
    await two();
  };
  const bind = (key, v) => change('[data-bind="' + key + '"]', v);
  const waitField = async () => {
    await wait(() => el("#opPrediction canvas")?.width > 50);
    await two();
  };
  const savedPlan = async () => {
    await wait(() => el("#savePlan:enabled"));
    return captured("#savePlan");
  };
  const at = async (sel) => {
    el(sel).scrollIntoView({ block: "center" });
    await two();
  };
  const readyFor = async (op) => {
    await wait(() => el("#opStage [data-op=submit]:enabled")?.textContent.includes(caption(op)));
  };
  const r = Date.now().toString().slice(-6);
  await enabled("setup");
  yield* layout("builder");
  await act("library");
  await wait(() => el("#opItems"));
  yield* layout("library");
  click("#opDialog [data-op=closeDialog]");
  await two();
  bind("architecture.width", 0);
  await wait(() => el("#opCheck").textContent);
  assert(el("[data-op=setup]").disabled, "Invalid architecture rejected");
  bind("architecture.width", 16);
  await enabled("setup");
  click("[data-template=branch]");
  await two();
  click("[data-op=block-copy][data-row='1']");
  click("[data-op=block-up][data-row='2']");
  click("[data-op=block-close][data-row='0']");
  change("#opAddKind", "fourier");
  click("[data-op=add]");
  bind("architecture.blocks.0.activation", "relu");
  bind("architecture.blocks.1.skip", 0.25);
  await enabled("setup");
  const pre = await savedPlan();
  assert(
    pre.architecture.blocks.length === 4 &&
      pre.architecture.blocks[0].activation === "relu" &&
      pre.architecture.blocks[1].skip === 0.25,
    "Assemble custom network",
  );
  yield* layout("assembled");
  openFile(pre, "#opPlanFile");
  await enabled("train");
  assert((await savedPlan()).architecture.blocks[1].skip === 0.25, "Plan round-trip");
  yield* layout("setup");
  bind("name", "Browser test " + r);
  bind("training.epochs", 48);
  bind("training.patience", 0);
  bind("training.seed", Number(r));
  bind("training.batch", 2);
  bind("data.grid.resolution", 24);
  bind("data.grid.kind", "unstructured");
  bind("data.grid.grid_seed", 4);
  await act("train");
  yield* layout("review-training");
  await act("submit");
  await enabled("pause");
  await wait(() => el("#opLearning svg") && el("#opLossNumbers").innerText.indexOf("—") < 0, 45000);
  const during = el("#opLearning svg");
  toggleDisplay();
  assert(
    hasChinese(el("#opLearning").textContent) !== inChinese && el("#opLearning svg") === during,
    "Switch during training",
  );
  toggleDisplay();
  assert(
    hasChinese(el("#opLearning").textContent) === inChinese && el("#opLearning svg") === during,
    "Keep active learning curve",
  );
  yield { shot: "live" };
  await act("pause");
  await enabled("resume");
  yield { shot: "paused" };
  await act("resume");
  await enabled("evaluate");
  assert(el("#opLossNumbers").innerText.indexOf("—") < 0, "Resumed run");
  change("#opChartMode", "gradient");
  await two();
  assert(el("#opLearning svg"), "Gradients");
  change("#opChartMode", "loss");
  click("#opLog");
  await two();
  yield* layout("trained");
  await act("evaluate");
  yield* layout("validate");
  bind("distribution", "ood");
  bind("samples", 2);
  bind("shift", 1.8);
  click("[data-metric=gradient_rmse]");
  click("#opLimits");
  await wait(() => el("#opCheck").innerText);
  bind("criterion.limits.ood", 0);
  await readyFor("validation");
  await act("submit");
  await waitField();
  assert(el(".op-errors").textContent.includes(caption("Gradient RMSE")), "Diagnostic choice");
  assert(el("#opGoal [data-goal=exceeded]"), "Development limit");
  assert(el("#opSample").options.length === 2, "2 OOD samples");
  yield* layout("results");
  await at("#opPrediction");
  yield { shot: "prediction" };
  click("#opZoomIn");
  await two();
  toggleDisplay();
  assert(el("#opZoomLevel").value === "200%", "Field zoom");
  toggleDisplay();
  assert(el("#opZoomLevel").value === "200%", "Preserve prediction zoom after switching back");
  const before = el("#opPrediction canvas").toDataURL();
  change("#opFrame", 2, "input");
  await two();
  assert(before !== el("#opPrediction canvas").toDataURL(), "Frame changed");
  click("#opValues summary");
  await two();
  assert(el("#opTable tbody").rows.length === 12, "Vertex table");
  change("#opSample", 1);
  await waitField();
  const validation = await savedPlan();
  assert(validation.distribution === "ood" && validation.shift === 1.8, "Shift settings");
  const parent = validation.target.trial;
  change("#opCheckpoint", "latest");
  await two();
  await act("tune");
  bind("training.update", "head");
  bind("training.epochs", 5);
  bind("training.optimizer", "sgd");
  const child = await savedPlan();
  assert(
    child.target.trial === parent && child.target.checkpoint === "latest" && child.training.update === "head",
    "Child settings",
  );
  await act("train");
  await act("submit");
  await enabled("evaluate");
  assert(el("#opLearning").textContent.includes(caption("Parent validation")), "Aligned parent validation");
  yield { shot: "tuning" };
  await act("evaluate");
  const recheck = await savedPlan();
  assert(
    recheck.criterion.limits.ood === 0 &&
      recheck.distribution === "ood" &&
      recheck.samples === 2 &&
      recheck.shift === 1.8,
    "Reused evaluation settings",
  );
  await act("submit");
  await waitField();
  assert(el("#opCompare")?.options.length > 1, "Matching development cohort");
  change("#opCompare", el("#opCompare").options[1].value);
  await wait(() => el("#opDifferences tbody tr"));
  assert(
    el("#opTrend .op-legend").textContent.includes(caption("Baseline OOD")),
    "Aligned development comparison",
  );
  yield* layout("matched");
  await act("finish");
  yield* layout("finalize");
  const chosenName = "Advection · " + r;
  bind("name", chosenName);
  bind("samples", 2);
  await readyFor("save");
  await act("submit");
  await enabled("apply");
  assert(el(".op-success").innerText.includes(r), "Named model");
  assert(el("#opGoal [data-goal=exceeded]"), "Stored the locked result independently of success");
  yield* layout("saved");
  const fp = el(".op-id").textContent;
  click(".op-rule [data-op=cleanup]");
  await wait(() => el("#opDialog[open]"));
  click("#opDialog [data-op=remove]");
  await wait(() => !el("#opDialog[open]"));
  assert(el(".op-success") && source(el("#opNotice")).includes("retained"), "Clean training");
  await act("apply");
  await wait(() => el("#benchmarks[aria-current]") && el("[data-step='2'][aria-current]"));
  await ready();
  click("#next");
  await ready();
  await wait(() => source(el("[data-status-for=neural]")).includes("physics matched"));
  const selected = el("[data-model-for=neural]").selectedOptions[0];
  assert(selected.value === fp && selected.textContent.includes(fp.slice(0, 12)), "Applied version");
  const identity = selected.textContent;
  assert(
    identity.startsWith(chosenName + " · ") && hasChinese(identity) === inChinese,
    "Literal model name and localized sample count",
  );
  toggleDisplay();
  assert(
    selected.selected &&
      selected.value === fp &&
      selected.textContent.startsWith(chosenName + " · ") &&
      hasChinese(selected.textContent) !== inChinese,
    "Preserve exact model and selection on a language change",
  );
  toggleDisplay();
  assert(selected.textContent === identity, "A single localized version label");
  assert(source(el("[data-status-for=neural]")).includes("4 blocks"), "Applied architecture");
  const solverPlan = await captured("#saveConfig");
  assert(solverPlan.operator === fp, "Setup pins model");
  yield { shot: "applied" };
  click("#next");
  await ready();
  click("#next");
  await wait(() => el("#stage .results-head"), 35000);
  yield { shot: "solver" };
  click("#operators");
  await two();
  await act("library");
  await wait(() => el("#opFilter"));
  change("#opFilter", "saved");
  change("#opSearch", r, "input");
  click('[data-model="' + fp + '"]');
  await readyFor("inference");
  await act("submit");
  await waitField();
  assert(!el("#opTrend"), "No labels used in inference");
  yield* layout("infer");
  bind("query.kind", "arrays");
  await wait(() => el("#opCheck").innerText);
  const template = async (key) => {
    const original = URL.createObjectURL,
      anchor = HTMLAnchorElement.prototype.click;
    let file;
    try {
      URL.createObjectURL = (blob) => {
        file = blob;
        return original.call(URL, blob);
      };
      HTMLAnchorElement.prototype.click = () => {};
      await act(key);
      await wait(() => file);
      return JSON.parse(await file.text());
    } finally {
      URL.createObjectURL = original;
      HTMLAnchorElement.prototype.click = anchor;
    }
  };
  const mesh = await template("meshFile"),
    samples = await template("inputExample");
  assert(mesh.points.length === 25 && samples.state.length === 25, "Model retains its evaluation grid");
  samples.state = samples.state.map(() => [0.25]);
  openFile(samples, "#opInputFile");
  await readyFor("inference");
  await act("submit");
  await waitField();
  assert(!el("#opSample"), "Custom input has no labels");
  click("#history");
  await wait(() => el("#opItems"));
  yield* layout("history");
  click("#opDialog [data-op=closeDialog]");
  await two();
  for (const family of ["darcy", "3d_cfd"]) {
    await act("new");
    await enabled("setup");
    bind("problem.family", family);
    click("[data-template=mixed]");
    await act("setup");
    bind("samples", 4);
    bind("validation", 1);
    bind("data.grid.resolution", 4);
    bind("training.epochs", 1);
    if (family === "3d_cfd") {
      bind("data.grid.frames", 3);
      bind("problem.end", 0.01);
    }
    await act("train");
    await act("submit");
    await enabled("evaluate");
    await act("evaluate");
    bind("distribution", "id");
    bind("samples", 1);
    await act("submit");
    await waitField();
    assert(
      document.querySelectorAll("#opPrediction canvas").length === 3,
      "Prediction, reference, signed error",
    );
    if (family === "darcy") assert(!el("#opPlay"), "Steady field");
    else {
      assert(el("#opComponent").options.length === 5, "Field components");
      change("#opAxis", 0, "input");
      change("#opSlice", 20, "input");
      change("#opComponent", 2, "input");
      await two();
      click("#opZoomIn");
      await two();
      assert(el("#opZoomLevel").value === "200%", "Slice zoom");
    }
    yield* layout("evaluation-" + family);
  }
  const again = (await savedPlan()).target;
  await act("train");
  const weights = await (await fetch(el('a[href$="/best.npz"]').href)).blob();
  await act("library");
  await wait(() => el("#opWeights"));
  const selectModel = (blob) => {
    const transfer = new DataTransfer();
    transfer.items.add(new File([blob], "weights.npz"));
    el("#opWeights").files = transfer.files;
    el("#opWeights").dispatchEvent(new Event("change", { bubbles: true }));
  };
  selectModel(new Blob(["invalid"]));
  await wait(() => source(el("#opImportNote")).includes("intact"));
  selectModel(weights);
  await readyFor("inference");
  assert((await savedPlan()).target.model === again.fingerprint, "Loaded portable weights");
  assert(source(el(".op-model")).includes("Imported"), "Training provenance is unknown");
  await act("submit");
  await waitField();
  assert(el("#opAxis") && !el("#opTrend"), "Imported weights can predict");
  return {
    fp,
    compare: true,
    pause: true,
    resume: true,
    custom: true,
    solver: true,
    library: true,
    imported: true,
  };
};
void 0;
