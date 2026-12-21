// Runs in a disposable profile after the driver has tested restricted and persisted preferences.
window.testLanguage = async function* ({
  el,
  assert,
  wait,
  click,
  change,
  ready,
  next,
  stage,
  captured,
  two,
  layout,
}) {
  const all = (selector) => [...document.querySelectorAll(selector)];
  const han = (text) => /\p{Script=Han}/u.test(text);
  const { chinese } = await import("/messages.js");
  const { messages } = await import("/zh-Hans.js");
  const navbar = ["Schemes", "Operators", "Orchestrators", "Benchmarks"];
  const display = (mode) => {
    click(`[data-language=${mode}]`);
    const zh = mode === "zh";
    const root = document.documentElement;
    assert(root.dataset.display === mode && root.lang === (zh ? "zh-Hans" : "en"), "Page language");
    assert(
      all("[data-language][aria-pressed=true]").length === 1 &&
        el(`[data-language=${mode}][aria-pressed=true]`),
      "Selected display",
    );
    assert(all("[data-language]").length === 2, "Two single-language choices");
    assert(el("[data-language=zh]").textContent.trim() === messages.Chinese, "Native Chinese label");
    assert(el("[data-language=en]").textContent.trim() === "EN", "English label");
    assert(han(document.title) === zh, "Tab title");
    for (const [i, node] of all(".topnav button").entries()) {
      const expected = zh ? messages[navbar[i]] : navbar[i];
      assert(node.textContent.trim() === expected, "Exact workspace name " + navbar[i]);
      if (node.matches("[aria-current]"))
        assert(document.title === "Scientific Solvers · " + expected, "Only one workspace title");
    }
    for (const node of all(".language button")) {
      assert(
        han(node.title) === zh && node.title === node.getAttribute("aria-label"),
        "Localized accessible name",
      );
    }
  };
  const roundTrip = async (button) => {
    const before = await captured(button);
    display("en");
    const en = await captured(button);
    display("zh");
    const after = await captured(button);
    assert(
      [en, after].every((x) => JSON.stringify(x) === JSON.stringify(before)),
      "Serialized plan changed",
    );
    return before;
  };

  await ready();
  assert(el("[data-language=en][aria-pressed=true]"), "Stored English display");
  display("zh");
  const catalog = await (await fetch("/api/catalog")).json();
  const records = [...catalog.basics, ...catalog.equations, ...Object.values(catalog.fem_methods)];
  for (const { name, description } of records) {
    assert(han(chinese(name)) && han(chinese(description)), "Missing scientific label for " + name);
  }
  for (const [source, target] of Object.entries(messages)) {
    assert(chinese(source) === target && han(target), "Invalid terminology entry " + source);
  }
  for (const text of ["frozen-model-16", "a-pressure.npz", "1.20e-6", "constructor", "toString", "__proto__"])
    assert(!chinese(text), "Preserve literal value " + text);
  assert(
    han(el("#search").placeholder) && han(el("#history").getAttribute("aria-label")),
    "Accessible labels",
  );
  assert(
    all(".model-name b").every((b) => han(b.textContent)),
    "Basic equation names",
  );
  assert(
    all(".model-name small").every((b) => !han(b.textContent)),
    "Preserve formulas",
  );
  const wave = messages["Wave equation"];
  const search = el("#search");
  const query = "3D " + wave;
  change("#search", query, "input");
  const key = (isComposing) =>
    search.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", isComposing }));
  key(true);
  assert(!el("[data-eq=wave_3d][aria-pressed=true]"), "Ignore composition confirmation");
  key(false);
  await ready();
  assert(el("[data-eq=wave_3d][aria-pressed=true]") && all("[data-eq]").length === 1, "Chinese search");
  const input = el("#search");
  input.focus();
  const nodeCount = () => document.querySelector(".topnav").innerHTML.length;
  const initial = nodeCount();
  let network = 0;
  const fetchOriginal = window.fetch;
  window.fetch = (...args) => {
    network++;
    return fetchOriginal(...args);
  };
  try {
    for (let i = 0; i < 6; i++) {
      display("en");
      assert(!han(input.placeholder), "Restore English placeholder");
      display("zh");
      assert(nodeCount() === initial, "Stable mark-up across repeated switches");
    }
    assert(!network, "Switching caused a server request");
  } finally {
    window.fetch = fetchOriginal;
  }
  assert(el(".model-name b").textContent === wave, "Chinese-only equation");
  display("en");
  assert(
    input.value === query && el(".model-name b").textContent === "Wave equation",
    "English-only equation and saved Chinese query",
  );
  change("#search", "3D Wave", "input");
  display("zh");
  assert(el(".model-name b").textContent === wave, "English search in Chinese");
  change("#search", query, "input");
  const files = new DataTransfer();
  files.items.add(new File(["{invalid"], "broken.json", { type: "application/json" }));
  el("#configFile").files = files.files;
  el("#configFile").dispatchEvent(new Event("change", { bubbles: true }));
  const failure = "Invalid JSON in the selected file. Check the syntax and try again.";
  await wait(() => el("#notice").textContent === messages[failure]);
  display("en");
  assert(el("#notice").textContent === failure, "Live error in English");
  display("zh");
  assert(el("#notice").textContent === messages[failure], "Live error in Chinese");
  assert(
    input.value === query && document.activeElement === input && han(input.placeholder),
    "Preserve edit and focus",
  );
  change("#search", "", "input");
  click("[data-eq=advection_1d]");
  await next();
  change("[name=end]", 0.125);
  await ready();
  const data = el("[name=profile]");
  const options = [...data.options].map((o) => [o.textContent, o.value]);
  const selected = data.value;
  display("en");
  assert(
    data.value === selected &&
      [...data.options].every((o, i) => {
        const [label, value] = options[i];
        return o.value === value && !han(o.label) && (chinese(o.label) || o.label) === label;
      }),
    "Single-language option labels with stable values",
  );
  display("zh");
  assert(
    [...data.options].some((o) => han(o.label)),
    "Translated choices",
  );
  const setup = await roundTrip("#saveConfig");
  assert(setup.problem.end === 0.125 && data === el("[name=profile]"), "Preserve physical setup");
  assert(
    JSON.stringify(options) === JSON.stringify([...data.options].map((o) => [o.textContent, o.value])),
    "Option values",
  );
  yield* layout("zh-physics");
  await stage(2);
  click("[data-method=dg]");
  await next();
  change('[name="fem.dg.degree"]', 3);
  await ready();
  assert((await roundTrip("#saveConfig")).fem.dg.degree === 3, "Preserve discretization");
  await stage(4);
  await two();
  assert(han(el("#review").innerText), "Review translation");

  click("#operators");
  const ok = (what) => wait(() => el(`#opStage [data-op="${what}"]:enabled`));
  await ok("setup");
  assert(han(el("[data-op=block-copy]").title), "Icon tooltip");
  assert(han(el("#opAddKind").getAttribute("aria-label")), "Operator composer");
  const width = '[data-bind="architecture.width"]';
  change(width, 0);
  await wait(() => el("#opCheck").textContent && el("[data-op=setup]").disabled);
  assert(han(el("#opCheck").textContent), "Localized validation");
  display("en");
  assert(!han(el("#opCheck").textContent) && el(width).value === "0", "Invalid draft preserved");
  display("zh");
  change(width, 16);
  await ok("setup");
  click("[data-op=setup]");
  await ok("train");
  change('[data-bind="name"]', "Pressure");
  await ok("train");
  const plan = await roundTrip("#savePlan");
  assert(plan.name === "Pressure", "User name remains literal");
  click("[data-op=dataHelp]");
  await wait(() => el("#opDialog[open] [data-passage]"));
  const guide = all("#opDialog [data-passage]");
  const terms = () =>
    guide.map((p) =>
      [...p.children]
        .map((c) => c.textContent)
        .sort()
        .join("|"),
    );
  const retained = terms();
  display("en");
  const paragraphs = guide.map((p) => p.textContent);
  assert(guide.length === 3 && paragraphs.every((t) => !han(t)), "Guide in English");
  assert(
    terms().every((t, i) => t === retained[i] && t.length > 0),
    "Guide code and metadata",
  );
  display("zh");
  assert(
    guide.every((p, i) => p.textContent === messages[paragraphs[i]]),
    "Localized guide only",
  );
  yield* layout("zh-guide");
  click("#opDialog [data-op=closeDialog]");
  await ok("train");
  click("[data-op=train]");
  await wait(() => el("#opStage [data-op=submit]:enabled"));
  const name = all("#opStage [translate=no]").find((n) => n.textContent === "Pressure");
  assert(name && name.textContent === "Pressure", "Model names matching a term stay literal");
  await roundTrip("#savePlan");
  click("#schemes");
  await ready();
  assert((await captured("#saveConfig")).fem.dg.degree === 3, "Independent drafts");
  return {
    records: records.length,
    terms: Object.keys(messages).length,
    preferences: true,
    singleLanguage: true,
    search: true,
    drafts: true,
  };
};
