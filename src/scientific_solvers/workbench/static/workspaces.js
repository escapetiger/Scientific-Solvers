import { describe, setMarkup, setPageTitle, setText } from "./language.js";
// Workspace navigation is independent of the numerical registry and the study format.
import { byId as $, escapeText as safe, icon, hasReference } from "./controls.js";
import { chosen, formulation, modes, strategies } from "./methods.js";

export const workspaces = ["schemes", "operators", "orchestrators", "benchmarks"];
export const names = {
  schemes: "Schemes",
  operators: "Operators",
  orchestrators: "Orchestrators",
  benchmarks: "Benchmarks",
};
export const workflows = {
  schemes: {
    steps: ["Equation", "Physics", "Method", "Solver setup", "Run", "Results"],
    titles: [
      "Choose an equation",
      "Configure the physics",
      "Choose a scheme",
      "Set up the solver",
      "Run simulation",
      "Inspect the solution",
    ],
    intros: [
      "Build a finite element solver on a basic model or an application equation.",
      "Set the domain, physical parameters and input fields.",
      "Run one formulation or compare several on the same input.",
      "Configure the mesh, finite element spaces and numerical settings.",
      "Review the setup and follow the calculation.",
    ],
    run: "Run simulation",
  },
  orchestrators: {
    steps: ["Strategy", "Problem", "Components", "Mesh", "Run", "Decision"],
    titles: [
      "Choose a strategy",
      "Define the query",
      "Connect the components",
      "Set the mesh and time grid",
      "Run the strategy",
      "Inspect the decision",
    ],
    intros: [
      "Combine finite element schemes and neural operators. Select how the solution is assembled or chosen.",
      "Choose an equation and the inputs available at prediction time.",
      "Configure the methods and the rule that combines them.",
      "All components share one query and saved timeline.",
      "Review the decision rule and run the components.",
    ],
    run: "Run strategy",
  },
  benchmarks: {
    steps: ["Case", "Protocol", "Participants", "Setup", "Run", "Scores"],
    titles: [
      "Choose a benchmark",
      "Set the evaluation protocol",
      "Choose participants",
      "Configure the comparison",
      "Run benchmark",
      "Benchmark results",
    ],
    intros: [
      "Select a PDEBench case or verify a scheme against an analytic solution.",
      "Fix the inputs, reference and score before running any participant.",
      "Use schemes, fitted operators and orchestrators on the same query.",
      "Set the common mesh, time grid and participant settings.",
      "All participants receive the same inputs. Scoring follows each completed case.",
    ],
    run: "Run benchmark",
  },
};

export function scopeOf(setup) {
  if (setup.workspace) return setup.workspace;
  if (setup.problem?.preset || setup.benchmark || setup.samples || setup.seeds) return "benchmarks";
  const list = chosen(setup);
  if (list.every((key) => strategies.includes(key))) return "orchestrators";
  return list.some((key) => key === "neural" || strategies.includes(key)) ? "benchmarks" : "schemes";
}
export function scopedEquation(eq, space) {
  return { ...eq, methods: eq.workspaces[space] };
}
export function defaultProtocol(eq, p) {
  return { reference: hasReference(eq, p) ? "analytic" : eq.fem.cg ? "cg" : "none", metric: "relative_l2" };
}
export function selectWorkspace(space, mode = "push") {
  const op = space === "operators";
  $("solverMain").hidden = op;
  $("operatorMain").hidden = !op;
  document.body.classList.toggle("using-operators", op);
  document.body.dataset.space = space;
  for (const key of workspaces) {
    if (key === space) $(key).setAttribute("aria-current", "page");
    else $(key).removeAttribute("aria-current");
  }
  $("savePlan").hidden = $("openPlan").hidden = !op;
  describe($("history"), "title", op ? "Operator experiments" : "Simulation runs");
  setPageTitle(names[space]);
  if (location.hash !== "#" + space) window.history[mode + "State"](null, "", "#" + space);
  window.scrollTo({ top: 0, behavior: "instant" });
}
export const fromURL = () =>
  workspaces.includes(location.hash.slice(1)) ? location.hash.slice(1) : "schemes";

export function equationSelector(study, db) {
  return `<div class="query-equation"><label>Equation<select id="queryEquation">${db.equations.map((eq) => `<option value="${eq.id}" ${eq.id === study.problem.family ? "selected" : ""}>${safe(eq.name)} · ${eq.dimension}D</option>`).join("")}</select></label></div>`;
}
export function handoffs(study, eq) {
  const scope = study.workspace;
  if (scope === "benchmarks") return "";
  const solo = chosen(study).length === 1;
  const composer = scope === "orchestrators";
  const supported = solo && !eq.basic && !study.sweep && !study.convergence && !composer;
  return `<div class="handoffs"><div class="micro">Reuse this ${composer ? "strategy" : solo ? "scheme" : "comparison"}</div><div class="buttons">
 ${solo && !study.sweep && !study.convergence ? `<button class="secondary" data-recipe="save">${icon("layers")}Save to library</button>` : ""}
 ${eq.basic && eq.paired && !study.mesh.points ? `<button class="secondary" data-send="application">${icon("right")}Use in Applications</button>` : ""}
 ${supported ? `<button class="secondary" data-send="operators">${icon("network")}Generate data</button><button class="secondary" data-send="orchestrators">${icon("routes")}Use in Orchestrators</button>` : ""}
 <button class="secondary" data-send="benchmarks">${icon("scores")}Evaluate in Benchmarks</button></div>
 ${eq.basic ? '<p class="hint">For operator training, choose a variable-input equation under Applications.</p>' : ""}</div>`;
}

export function sharedScheme(study, key = chosen(study)[0]) {
  const entry = study.fem?.[key];
  if (!entry) return null;
  return { method: formulation(key), options: structuredClone(entry) };
}
export function libraryLink(space) {
  return `<button class="link library-open" data-recipe="open">${icon("layers")}${space === "benchmarks" ? "Add from library" : space === "orchestrators" ? "Saved strategies" : "Saved schemes"}</button>`;
}
export function recipeDialog({ request, context, open, apply }) {
  const dialog = $("recipes");
  let ticket = 0;
  function layout(title, body) {
    setMarkup(
      dialog,
      `<div class="row"><h2 id="recipesTitle">${title}</h2><button type="button" id="closeRecipes" class="plain" aria-label="Close library">${icon("close")}</button></div><p id="recipeError" class="notice" role="alert" hidden></p><div id="recipeBody">${body}</div>`,
    );
    $("closeRecipes").onclick = () => dialog.close();
    if (!dialog.open) dialog.showModal();
  }
  function safeCall(fn) {
    return async (e) => {
      e.preventDefault();
      const node = e.currentTarget;
      node.disabled = true;
      try {
        await fn(e);
      } catch (error) {
        if (dialog.open) {
          setText($("recipeError"), error.message);
          $("recipeError").hidden = false;
        }
      } finally {
        node.disabled = false;
      }
    };
  }
  async function list() {
    const { study } = context(),
      scope = study.workspace;
    const stamp = ++ticket;
    layout("Method library", '<p class="hint">Checking local recipes…</p>');
    const data = await request("library");
    if (!dialog.open || stamp !== ticket) return;
    const items = data.items.filter((i) => scope === "benchmarks" || scope === i.workspace);
    layout(
      scope === "benchmarks"
        ? "Add a participant"
        : scope === "schemes"
          ? "Saved schemes"
          : "Saved strategies",
      `<p class="hint">${scope === "benchmarks" ? "Keep this benchmark’s physics and mesh. Adding a matching participant updates its settings." : "Open a complete setup, including the original physics and grid."}</p>
       ${data.invalid ? `<p class="hint">${data.invalid} unavailable recipes skipped.</p>` : ""}
       <div class="recipe-list">${
         items
           .map(
             (row) => `<article><div><strong translate="no">${safe(row.name)}</strong>
       <small>${safe(row.family)} · ${safe(modes[row.method])}${row.scheme ? ` · degree ${row.scheme.options.degree}` : row.route ? ` · model ${safe(row.route.operator.slice(0, 10))}` : row.selected ? ` · ${row.selected} cells` : " · all cells"}</small></div>
       <div class="buttons"><button class="link" data-forget="${row.id}">Remove</button><button class="secondary" data-use="${row.id}">${scope === "benchmarks" ? "Add" : "Open"}</button></div></article>`,
           )
           .join("") ||
         '<p class="empty">Save a single method or strategy from its setup or results page.</p>'
       }</div>`,
    );
    for (const node of dialog.querySelectorAll("[data-use]"))
      node.onclick = safeCall(async () => {
        const route = "library/" + node.dataset.use;
        const next =
          scope === "benchmarks" ? await request(route + "/apply", study) : (await request(route)).setup;
        if (!dialog.open || stamp !== ticket) return;
        if (scope === "benchmarks") apply(next);
        else open(next);
        dialog.close();
      });
    for (const node of dialog.querySelectorAll("[data-forget]"))
      node.onclick = safeCall(async () => {
        if (!node.dataset.confirm) {
          setText(node, "Confirm removal");
          node.dataset.confirm = "yes";
          return;
        }
        await request("library/" + node.dataset.forget + "/remove", {});
        if (dialog.open && stamp === ticket) await list();
      });
  }
  function save() {
    const { study, eq } = context();
    const name = eq.name + " · " + modes[study.method];
    layout(
      "Save to library",
      `<form id="saveRecipe"><p class="hint">Keep this named setup on this machine. Strategy recipes pin the operator version. Saving here leaves all existing models and results intact.</p>
     <label>Recipe name<input type="text" maxlength="72" value="${safe(name)}" required></label>
     <div class="buttons"><button class="primary" type="submit">Save recipe</button></div></form>`,
    );
    $("saveRecipe").onsubmit = safeCall(async () => {
      if ($("saveRecipe").getAttribute("aria-busy")) return;
      $("saveRecipe").setAttribute("aria-busy", "true");
      try {
        const item = await request("library", {
          name: $("saveRecipe").querySelector("input").value.trim(),
          setup: study,
        });
        if (!dialog.open) return;
        layout(
          "Recipe saved",
          `<p><b translate="no">${safe(item.name)}</b> is available in ${names[study.workspace]} and Benchmarks.</p><button id="savedDone" class="primary">Done</button>`,
        );
        $("savedDone").onclick = () => dialog.close();
        $("savedDone").focus();
      } finally {
        $("saveRecipe")?.removeAttribute("aria-busy");
      }
    });
    $("saveRecipe").querySelector("input").select();
  }
  return { list, save };
}
