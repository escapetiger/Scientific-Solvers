import { number } from "./plot.js";
import {
  modes,
  isGate,
  isOperator,
  descriptions,
  chosen,
  includes,
  methodNames,
  formulation,
  group,
  enabled,
  available,
  needsGrid,
  configureCatalogue,
  degreesFor,
  fitsDegrees,
  commonDegrees,
  variantName,
} from "./methods.js";
export const byId = (id) => document.getElementById(id);
// Only names chosen by a user are literal. A generated family label can follow the page language.
export const modelName = (model) =>
  model.target.model &&
  !model.saved &&
  model.name === model.problem.family + " · " + model.target.model.slice(0, 8)
    ? null
    : model.name;
export const escapeText = (t) =>
  String(t).replace(
    /[&<>"']/g,
    (v) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[v],
  );
// A native option renders plain text. Separate the literal name from the localized description.
export function namedOption(value, name, description, selected) {
  const prefix = name ? name + (description ? " · " : "") : "";
  return `<option value="${escapeText(value)}" data-literal-prefix="${prefix.length}"${selected ? " selected" : ""}>${escapeText(prefix + description)}</option>`;
}
export const icon = (k) => `<svg aria-hidden="true" class="icon"><use href="icons.svg#${k}"/></svg>`;
export async function readJSON(file) {
  const text = await file.text();
  try {
    return JSON.parse(text);
  } catch (cause) {
    throw new Error("Invalid JSON in the selected file. Check the syntax and try again.", { cause });
  }
}

export function saveFile(name, content, type) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([content], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
const names = {
  du: "Diffusion of u",
  dv: "Diffusion of v",
  k: "Reaction offset",
  low: "Low permeability",
  high: "High permeability",
  boundary_value: "Boundary pressure",
  nu: "Viscosity ν",
  cole_hopf: "Cole–Hopf wave",
  mean: "Mean velocity",
  contrast: "Contrast (−1 to 1, exclusive)",
  graph: "Graph stabilization",
  taylor: "Explicit Taylor",
  midpoint: "Implicit midpoint",
  radau: "Radau IIA · high order",
  crank_nicolson: "Crank–Nicolson",
  newmark: "Newmark",
  galerkin: "Smooth Galerkin",
  rho: "Reaction rate ρ",
  phase: "Phase (turns)",
  eta: "Shear viscosity η",
  zeta: "Bulk viscosity ζ",
  gamma: "Heat capacity ratio γ",
  ratio: "Density ratio",
  mach: "Mach number",
  gravity: "Gravity g",
  radius: "Dam radius",
  inner: "Inner height",
  outer: "Outer height",
  k_f: "Freundlich coefficient",
  n_f: "Freundlich exponent",
  density: "Density",
  inlet: "Inlet concentration",
  concentration: "Initial concentration",
  speed: "Velocity scale",
  force: "Force scale",
  no_slip: "No slip",
  sorption: "Inlet and Robin outlet",
  insulated: "Zero normal flux",
  shear: "Periodic x, open y",
  dirichlet: "Fixed pressure",
  orszag_tang: "Orszag–Tang vortex",
  kelvin_helmholtz: "Kelvin–Helmholtz instability",
  quadrants: "Four-quadrant shock",
  radial: "Radial dam break",
  waves: "Random sine series",
  positive: "Positive sine series",
  constant: "Random constant",
  sine: "Sine wave",
  binary: "Binary material",
  layers: "Layered material",
  vx: "Velocity x",
  vy: "Velocity y",
  vz: "Velocity z",
  eigenmode: "Eigenmode",
  manufactured: "Manufactured solution",
  fx: "Force x",
  fy: "Force y",
  fz: "Force z",
  ux: "Displacement x",
  uy: "Displacement y",
  uz: "Displacement z",
  ex: "Electric field x",
  ey: "Electric field y",
  ez: "Electric field z",
  qx: "Flux x",
  qy: "Flux y",
  qz: "Flux z",
  fixed_value: "Fixed value",
  indicator: "DPG residual per cell",
  zero_value: "Zero boundary value",
  second_mode: "Second sine mode",
  clamped: "Clamped",
  zero_tangent: "Zero tangential field",
  zero_normal: "Zero normal flux",
  lame_lambda: "Lamé parameter λ",
  shear_modulus: "Shear modulus μ",
  mass_weight: "Mass coefficient β",
  curl_weight: "Curl coefficient α",
  div_weight: "Divergence coefficient α",
  source: "Source amplitude",
  u: "u",
  v: "v",
};
export const label = (k) => names[k] || k.replaceAll("_", " ").replace(/^./, (x) => x.toUpperCase());
export function parameter(k, p) {
  if (p.profile === "manufactured" && /^f[xyz]$/.test(k)) return "Displacement scale " + k[1];
  if (k === "speed" && p.family.startsWith("wave_")) return "Wave speed c";
  if (k === "amplitude" && /^(wave_|heat_)/.test(p.family)) return "Initial amplitude";
  if (k === "phase" && (p.family.startsWith("advection_") || p.family === "burgers_1d"))
    return "Phase (radians)";
  if (k === "source" && /^(wave_|heat_)/.test(p.family)) return "Constant source";
  if (k === "boundary_value" && p.family.startsWith("poisson_")) return "Boundary value";
  if (k === "density") return "Solid density";
  if (k === "beta") return p.family === "darcy" ? "Source β" : "Advection speed β";
  if (k === "nu" && p.family === "1d_reacdiff") return "Diffusion ν";
  if (k === "nu" && p.family === "burgers") return "Viscosity ν (term ν/π)";
  if (k === "concentration" && p.profile === "constant") return "Mean concentration";
  return label(k);
}
export function registerLibrary(db) {
  // Retain both source collections and index their entries once for lookups.
  db.byId = new Map([...db.basics, ...db.equations].map((eq) => [eq.id, eq]));
  db.byFilename = new Map(db.presets.map((file) => [file.name, file]));
  for (const eq of db.byId.values()) {
    eq.basic = eq.collection === "basics";
    eq.files = [];
  }
  for (const file of db.presets) db.byId.get(file.family).files.push(file);
  configureCatalogue(db);
}

export const options = (list, value, formatter = label) =>
  list
    .map(
      (k) =>
        `<option value="${escapeText(k)}" ${k === value ? "selected" : ""}>${escapeText(formatter(k))}</option>`,
    )
    .join("");
const input = (title, name, value, attrs = "") =>
  `<label>${escapeText(title)}<input type="number" step="any" name="${name}" value="${escapeText(value)}" ${attrs}></label>`;
const select = (title, name, markup) =>
  `<label>${escapeText(title)}<select name="${name}">${markup}</select></label>`;
const section = (name, body, aside = "") =>
  `<section class="section"><div class="row"><h3>${name}</h3>${aside}</div>${body}</section>`;
export const switcher = (id, checked, text) =>
  `<label class="toggle"><input id="${id}" type="checkbox" ${checked ? "checked" : ""}><span></span>${text}</label>`;
export const stats = (items) =>
  `<dl class="facts">${items.map(([name, value]) => `<div><dt>${escapeText(name)}</dt><dd>${escapeText(value)}</dd></div>`).join("")}</dl>`;
function orderControl(study, eq, key, compact = false) {
  if (study.convergence?.degrees) {
    const degrees = study.convergence.degrees;
    return compact
      ? `<span class="micro">${degrees.length} degrees</span>`
      : `<label>Degrees<output class="degree-range">${degrees.join(", ")}</output></label>`;
  }
  const id = formulation(key);
  const family = group(eq, key);
  const degree = study.fem[key].degree;
  const degrees = degreesFor(study, eq, id, key);
  const name = "fem." + key + ".degree";
  const title = compact ? "Degree" : "Polynomial degree";
  return `<label>${title}<select aria-label="${modes[family]} polynomial degree" name="${name}" ${degrees.length === 1 ? "disabled" : ""}>${options(degrees, degree, String)}</select></label>`;
}

function orderRows(study, eq) {
  const selected = chosen(study);
  return `<div class="order-list" aria-label="Selected runs">
 ${selected
   .map((key) => {
     const id = formulation(key);
     const meta = eq.fem[id];
     const add =
       !study.convergence?.degrees && meta && degreesFor(study, eq, id).length && selected.length < 4;
     return `<div class="order-row">
   <b>${modes[id]}</b>
   ${meta ? orderControl(study, eq, key, true) : ""}
   ${add ? `<button class="link" data-add-order="${key}" aria-label="Add order for ${modes[id]}">+ Add order</button>` : ""}
   ${
     study.workspace === "benchmarks" &&
     selected.length < 4 &&
     (isGate(key) || (isOperator(key) && !study.sweep))
       ? `<button class="link" data-add-version="${key}">+ Add ${isOperator(key) ? "version" : "variant"}</button>`
       : ""
   }
   <button class="plain" data-remove="${key}" aria-label="Remove ${modes[key]}" ${selected.length === 1 ? "disabled" : ""}>${icon("close")}</button>
   </div>`;
   })
   .join("")}</div>`;
}

export function methods(study, multiple, eq) {
  const selected = chosen(study);
  const allowed = available(study, eq);
  const marker = multiple ? `<i class="method-check">${icon("check")}</i>` : '<i class="radio"></i>';
  const cards = eq.methods
    .map((k) => {
      const active = selected.some((id) => group(eq, id) === k);
      const count = eq.groups[k].length;
      const blocked = !active && (!allowed.includes(k) || (multiple && selected.length === 4));
      const hint =
        active || allowed.includes(k)
          ? descriptions[k]
          : !fitsDegrees(study, eq, k)
            ? "Adjust the selected degree range in the mesh settings."
            : "Requires a structured mesh.";
      const info = count > 1 ? `<em>${count} formulations</em>` : "";
      return `<button data-method="${k}" aria-pressed="${active}" ${blocked ? "disabled" : ""} ${multiple && active && selected.every((id) => group(eq, id) === k) ? "aria-disabled='true'" : ""}>
   <span><b>${modes[k]}</b><small>${hint}</small>${info}</span>${marker}</button>`;
    })
    .join("");
  const compare = `<div class="row method-count"><span aria-live="polite">${selected.length < 2 ? "Choose another method or order" : selected.length + " of 4 runs"}</span>
 ${allowed.length >= 2 ? `<button class="link" id="selectAll">${eq.basic || study.workspace === "schemes" ? (allowed.length <= 4 ? "Select all" : "Choose first four") : "Select standard four"}</button>` : ""}</div>${orderRows(study, eq)}`;
  return `<div class="choices method-choice" role="group" aria-label="Run mode">
  <button id="singleMethod" aria-pressed="${!multiple}">Single method</button>
  <button id="compareMethods" ${!multiple && study.convergence?.degrees && allowed.every((k) => k === group(eq, selected[0])) ? "disabled" : ""} aria-pressed="${multiple}">${icon("compare")}Compare methods</button>
 </div>
 ${multiple ? compare : ""}
 <div class="methods method-grid" role="group" aria-label="Available methods">${cards}</div>`;
}

const solverNames = {
  direct: "Sparse direct",
  cg: "Conjugate gradient",
  gmres: "GMRES",
  minres: "MINRES",
  bicgstab: "BiCGSTAB",
};
function timeName(p, f) {
  if (f.integrator === "radau" || f.scheme === "galerkin")
    return "Radau IIA " + (2 * Math.floor((f.degree + 3) / 2) - 1);
  if (f.integrator === "taylor") return "Taylor " + 4 * (Math.floor(f.degree / 4) + 1);
  if (f.integrator === "midpoint") return "Implicit midpoint";
  if (f.scheme === "graph") return "Graph IMEX";
  if (p.family.startsWith("wave_")) return "Newmark";
  if (p.family.startsWith("heat_")) return "Crank–Nicolson";
  return "";
}

function methodNote(eq, p, k, f, meta) {
  if (f.assembly === "partial") return "Apply the operator at quadrature points with Jacobi preconditioning.";
  if (["mixed", "hybrid", "q_mixed"].includes(k))
    return `RT flux of degree ${f.degree} with discontinuous pressure of degree ${f.degree - 1}.`;
  if (k === "dpg") return `Broken test functions have degree ${f.degree + f.enrichment}.`;
  if (k === "condensed") return `Degree ${meta.min} or higher provides interior unknowns for elimination.`;
  if (!p.end) return descriptions[k];
  if (f.scheme === "galerkin")
    return (
      timeName(p, f) +
      " integrates the full mass matrix and quadratic flux. Use smooth periodic data. For steep fronts choose graph stabilization."
    );
  if (f.scheme === "graph")
    return "Graph stabilization with implicit diffusion. The positive lumped mass and artificial viscosity can reduce convergence order.";
  if (f.integrator === "radau")
    return timeName(p, f) + " integrates all stages implicitly. The order follows the polynomial degree.";
  if (eq.model === "wave") return "Newmark average acceleration advances displacement and velocity.";
  if (eq.model === "heat") return "Crank–Nicolson advances the temperature field.";
  if (eq.transport)
    return f.integrator === "midpoint"
      ? "Second-order implicit midpoint steps align with the saved frames."
      : timeName(p, f) + " follows the spatial degree. Stability can shorten the step.";
  return "Bernstein polynomials use positive lumped mass. Limiters and input resolution can reduce the observed convergence order.";
}
export function finiteElementControls(study, eq) {
  return chosen(study)
    .filter((id) => eq.fem[formulation(id)])
    .map((id) => {
      const k = formulation(id),
        family = group(eq, k);
      const f = study.fem[id],
        meta = eq.fem[k],
        prefix = "fem." + id + ".";
      const variants = eq.groups[family];
      const variant =
        variants.length > 1
          ? `<label>Formulation<select name="${prefix}formulation">${variants
              .map((v) => {
                const disabled = !enabled(study, v) || !degreesFor(study, eq, v, id).length;
                const reason = !enabled(study, v)
                  ? "structured mesh"
                  : !fitsDegrees(study, eq, v)
                    ? "degree range"
                    : "already selected";
                return `<option value="${v}" ${disabled ? "disabled" : ""} ${k === v ? "selected" : ""}>${variantName(eq, v)}${disabled ? " (" + reason + ")" : ""}</option>`;
              })
              .join("")}</select></label>`
          : "";
      const solvers = Object.keys(solverNames).filter(
        (s) =>
          !(f.assembly === "partial" && s === "direct") &&
          !(["mixed", "q_mixed"].includes(k) && s === "cg") &&
          !(["iipg", "nipg"].includes(k) && ["cg", "minres"].includes(s)),
      );
      const note =
        (study.convergence?.degrees ? "At the first degree · " : "") +
        methodNote(eq, study.problem, k, f, meta);
      return section(
        modes[id.includes("@") ? id : family],
        `<div class="fields">
    ${variant}
    ${orderControl(study, eq, id)}
    ${
      f.integrator
        ? select(
            "Time integration",
            prefix + "integrator",
            options(
              eq.transport
                ? ["taylor", "midpoint"]
                : [eq.model === "wave" ? "newmark" : "crank_nicolson", "radau"],
              f.integrator,
            ),
          )
        : ""
    }
    ${
      f.scheme
        ? select(
            "Nonlinear scheme",
            prefix + "scheme",
            options(["graph"], f.scheme) +
              (study.problem.boundary === "periodic" || f.scheme === "galerkin"
                ? options(["galerkin"], f.scheme)
                : '<option disabled value="Smooth Galerkin (periodic only)">Smooth Galerkin (periodic only)</option>'),
          )
        : ""
    }
    ${
      f.assembly
        ? select(
            "Operator assembly",
            prefix + "assembly",
            options(["full", "partial"], f.assembly, (s) =>
              s === "full" ? "Full · sparse matrix" : "Partial · quadrature",
            ),
          )
        : ""
    }
    ${
      f.solver
        ? select(
            "Linear solver",
            prefix + "solver",
            options(solvers, f.solver, (s) => solverNames[s]),
          )
        : ""
    }
    ${f.penalty != null ? input("Penalty multiplier", prefix + "penalty", f.penalty, 'min="0"') : ""}
    ${
      f.enrichment
        ? select(
            "Test enrichment",
            prefix + "enrichment",
            options(
              [1, 2, 3].filter((v) => v >= meta.defaults.enrichment),
              f.enrichment,
              (v) => "+" + v,
            ),
          )
        : ""
    }
    </div><div class="hint">${note}${eq.dimension === 1 && f.degree >= 7 ? " High-order line elements use Gauss–Lobatto nodes." : ""}</div>`,
      );
    })
    .join("");
}
export function exposed(p, fixed = []) {
  return Object.keys(p.parameters).filter((k) => {
    if (fixed.includes(k)) return false;
    if (k === "speed") return p.profile !== "uniform";
    if (k === "mach") return ["random", "turbulence", "uniform", "kelvin_helmholtz"].includes(p.profile);
    if (k === "ratio") return p.profile === "kelvin_helmholtz";
    if (k === "low") return p.profile !== "uniform";
    if (k === "phase") return p.profile !== "uniform";
    if (k === "inner" || k === "radius") return p.profile === "radial";
    if (k === "force") return p.profile === "random";
    return true;
  });
}
export function hasReference(eq, p) {
  const required = eq.references[p.profile];
  return required && Object.entries(required).every(([k, v]) => p.parameters[k] === v);
}
function referenceHint(eq) {
  return (
    Object.entries(eq.references)
      .map(
        ([name, params]) =>
          label(name) +
          Object.entries(params)
            .map(([k, v]) => " with " + label(k).toLowerCase() + " = " + v)
            .join(""),
      )
      .join(" or ") + "."
  );
}
export function physics(study, eq, presets) {
  const p = study.problem,
    d = eq.dimension,
    linked = study.sample != null || !!study.samples;
  const file = presets.find((v) => v.name === p.preset);
  const files =
    `<option value="">Family defaults</option>` +
    presets
      .map(
        (v) =>
          `<option value="${v.name}" ${p.preset === v.name ? "selected" : ""}>${v.name}${v.available ? " · Local" : ""}</option>`,
      )
      .join("");
  const finder =
    presets.length > 10
      ? `<div class="preset-search"><input type="search" id="fileSearch" aria-label="Filter PDEBench files" placeholder="Filter ${presets.length} files by name"><span id="matches" aria-live="polite"></span></div>`
      : "";
  const transfer =
    linked && p.end
      ? `<div class="section">
    ${switcher("projectInput", !!study.project_input, "Project initial fields onto the mesh")}
    <div class="hint">Use a lumped P1 average for fine file data. This reduces aliasing and smooths sharp features. Leave off for point interpolation.</div>
  </div>`
      : "";
  const source = `${finder}${select("PDEBench preset", "preset", files)}
 <div class="hint">${file ? `${file.split === "unspecified" ? "Published" : "Published " + file.split} preset. ` : ""}${file?.available ? "This HDF5 file is available locally." : "Generated inputs. A preset selects physics without loading targets."}</div>
 ${file?.available ? `<div class="source">${switcher("localData", linked, "Use local HDF5 inputs")}${linked && !study.samples ? input("Sample number", "sample", study.sample, 'min="0"') : ""}</div>${transfer}` : ""}`;
  const domain = p.bounds
    .map(
      ([a, b], i) =>
        `<div class="axis"><b>${"xyz"[i]}</b>${input("Lower", "bounds." + i + ".0", a)}${input("Upper", "bounds." + i + ".1", b)}</div>`,
    )
    .join("");
  const props = exposed(p, linked ? eq.input_parameters : []);
  const optionsList = props.map((k) => input(parameter(k, p), "parameters." + k, p.parameters[k])).join("");
  const sweep = study.sweep;
  const variation = sweep
    ? `<div class="fields">
 ${select(
   "Parameter",
   "vary",
   options(props, sweep.parameter, (k) => parameter(k, p)),
 )}
 <label>Values, separated by commas<input type="text" name="values" value="${escapeText(sweep.values.join(", "))}"></label></div>
 <div class="hint">Use the same mesh and seed for each value. Up to 24 runs.</div>`
    : "";
  return `<div class="stack">${presets.length ? source : ""}
 ${section(
   "Domain and conditions",
   domain +
     `<div class="fields">
 ${select("Boundary", "boundary", options(eq.boundaries, p.boundary))}
 ${
   linked
     ? `<label>Input field<input disabled value="HDF5 sample ${study.samples?.[0] ?? study.sample}"></label>`
     : select(
         eq.basic && !p.end ? "Source profile" : p.family === "darcy" ? "Permeability" : "Initial field",
         "profile",
         options(eq.profiles, p.profile, (k) => (eq.basic && k === "waves" ? "Traveling waves" : label(k))),
       )
 }
 ${p.end ? input("End time", "end", p.end) : ""}${!linked && !eq.basic && !study.seeds ? input("Realization seed", "seed", p.seed, 'min="0"') : ""}</div>`,
 )}
 ${section("Physical parameters", `<div class="fields">${optionsList}</div>`)}
 ${eq.basic ? `<p id="referenceNote" class="hint">${hasReference(eq, p) ? "Analytic solution available. Configure a convergence study in the mesh settings." : "For analytic errors, choose " + referenceHint(eq)}</p>` : ""}
 ${section("Parameter sweep", variation, switcher("sweep", !!sweep, sweep ? "On" : "Off"))}</div>`;
}
function convergenceControls(study, eq, counts) {
  if (!eq.basic || study.sweep || study.adapt) return "";
  const title = "Convergence study";
  if (!hasReference(eq, study.problem))
    return section(
      title,
      `<div class="hint">Choose a profile with an analytic solution in Physics. ${referenceHint(eq)}</div>`,
    );
  const plan = study.convergence;
  const degrees = plan?.degrees;
  const choices = commonDegrees(study, eq);
  const custom = !!study.mesh.points;
  const requirement =
    "To raise the degree, choose each formulation once and use methods with at least two degrees in common.";
  if (custom && !choices.length) return section(title, `<div class="hint">${requirement}</div>`);
  let html = switcher("convergence", !!plan, "Measure error against the analytic solution");
  if (!plan) return section(title, html);
  if (!custom && choices.length) {
    html += `<div class="choices refinement" role="group" aria-label="Refinement">
      <button data-refine="mesh" aria-pressed="${!degrees}">Refine mesh</button>
      <button data-refine="degree" aria-pressed="${!!degrees}">Raise degree</button></div>`;
  }
  if (degrees) {
    html += `<div class="degree-choices" role="group" aria-label="Polynomial degrees">${choices
      .map((p) => {
        const selected = degrees.includes(p);
        const blocked = selected ? degrees.length <= 2 : degrees.length >= 8;
        return `<button data-degree="${p}" aria-label="Degree ${p}" aria-pressed="${selected}" ${blocked ? "disabled" : ""}>${p}</button>`;
      })
      .join(
        "",
      )}</div><div class="hint">Choose two to eight degrees. Each method uses the selected degrees on the same mesh. Compare final L² error and degrees of freedom.${custom ? " The imported mesh stays fixed." : ""}</div>`;
  } else {
    html += `<div class="fields">
    ${select("Mesh levels", "convergence", options([2, 3, 4], plan, String))}
    <label>Intervals per axis<output id="gridLevels">${counts.join(" × ")}</output></label></div>
    <div class="hint">Double the intervals on every axis. Measure the final L² error and observed order. ${!choices.length ? requirement : ""}</div>`;
  }
  if (study.problem.end) html += '<div class="hint">Time integration also contributes to the error.</div>';
  return section(title, html);
}
export function algorithm(study, eq) {
  const m = study.mesh,
    custom = !!m.points,
    n = Array.isArray(m.resolution) ? m.resolution : Array(eq.dimension).fill(m.resolution);
  const grid = custom
    ? `<div class="file-note">${icon("file")} Imported mesh · ${m.points.length} vertices <button class="link" id="resetMesh">Remove</button></div>`
    : `<div class="choices">${["structured", "unstructured"].map((v) => `<button data-mesh="${v}" aria-pressed="${m.kind === v}" ${v === "unstructured" && chosen(study).some(needsGrid) ? "disabled title='This selection requires a structured grid'" : ""}>${icon(v === "structured" ? "grid" : "elements")}${label(v)}</button>`).join("")}</div>
 <div class="fields">${n.map((a, i) => input("Intervals in " + "xyz"[i], "resolution." + i, a, 'min="2"')).join("")}
 ${m.kind === "unstructured" ? input("Mesh seed", "meshSeed", m.seed || 0, 'min="0"') : ""}</div>`;
  const verification = convergenceControls(study, eq, n);
  const adaptive =
    !study.convergence && eq.id.startsWith("poisson_") && !chosen(study).some(needsGrid)
      ? section(
          "Adaptive mesh refinement",
          `${switcher("adaptive", !!study.adapt, "Refine by the Poisson residual")}
      ${
        study.adapt
          ? `<div class="fields">
        ${select("Refinement levels", "adapt.levels", options([1, 2, 3], study.adapt.levels, String))}
        ${input("Marking fraction", "adapt.fraction", study.adapt.fraction, 'min="0" max="1"')}
        </div><div class="hint">A linear H¹ pilot marks cells by their share of the squared residual. All methods and cases use the refined mesh from the first case.</div>
        <div id="adaptiveHistory" class="hint"></div>`
          : ""
      }`,
        )
      : "";
  const transient = !!study.problem.end,
    neur = includes(study, "neural");
  const solver = transient
    ? section(
        "Time integration",
        `<div class="fields">${input("Saved frames", "frames", study.frames, 'min="2" max="201"')}
 ${!chosen(study).every(isOperator) ? input("Maximum time step", "dt", study.dt ?? "", 'placeholder="Automatic"') : ""}</div>
 <div class="hint">${neur ? (study.methods ? "All methods save the same times. The maximum step applies to FEM and NOEM. The neural operator interpolates its fitted time grid." : "Frames interpolate the trained time grid.") : "Steps shorten as needed for stability and saved times."}</div>`,
      )
    : "";
  const check =
    study.sample == null && !study.samples
      ? ""
      : section(
          "Input transfer",
          `<div class="hint">Compare the mesh representation with the original input grid before solving. Only input data will be read.${study.sweep ? " Uses the first case." : ""}</div>
    <div id="transferResult" aria-live="polite"></div>`,
          '<button class="link" id="checkInput" disabled>Check transfer</button>',
        );
  const regions = includes(study, "noem")
    ? section(
        "Neural elements",
        `<div class="hint">Draw on the mesh to select coarse cells. Purple cells use NOEM. Blue cells use continuous FEM.</div>
 <div class="choices">${["paint", "erase"].map((v) => `<button data-brush="${v}" aria-pressed="${v === "paint"}">${label(v)}</button>`).join("")}</div>
 <div class="buttons">${["All", "Left half", "Invert", "Clear"].map((k) => `<button data-layout="${k}" class="secondary">${k}</button>`).join("")}</div><div id="selection" class="hint" aria-live="polite"></div>`,
      )
    : "";
  return `<div class="stack">${section("Mesh", grid, `<div class="buttons"><button class="link" id="meshImport">Import JSON</button><button class="link" id="meshExport" disabled>Save mesh</button></div>`)}${chosen(study).some(needsGrid) ? '<p class="hint mesh-note">Tensor elements and spline patches use the structured grid. All plots share a simplicial sampling mesh.</p>' : ""}${verification}${adaptive}${check}${regions}${finiteElementControls(study, eq)}${solver}</div>`;
}
export function summary(study, mesh) {
  const p = study.problem,
    m = study.mesh;
  const rows = [
    [study.methods ? "Methods" : "Method", methodNames(chosen(study))],
    [study.adapt ? "Initial mesh" : "Mesh", label(m.kind || "unstructured")],
    ...(study.operator ? [["Pinned model", study.operator.slice(0, 12)]] : []),
    ["Domain", p.bounds.map(([a, b]) => `[${a}, ${b}]`).join(" × ")],
    ["Boundary", label(p.boundary)],
    [
      "Source",
      study.samples
        ? `HDF5 samples ${study.samples.join(", ")}`
        : study.seeds
          ? `Seeds ${study.seeds.join(", ")}`
          : study.sample == null
            ? label(p.profile)
            : "HDF5 sample " + study.sample,
    ],
    ["Saved frames", study.frames],
  ];
  const sequence = study.convergence?.degrees;
  for (const [k, v] of Object.entries(study.fem ?? {})) {
    const method = [
      sequence ? "Degrees " + sequence.join(", ") : "Degree " + v.degree,
      v.assembly ? label(v.assembly) + " assembly" : "",
      v.solver
        ? solverNames[v.solver]
        : sequence && (v.integrator === "taylor" || v.integrator === "radau" || v.scheme === "galerkin")
          ? (v.integrator === "taylor" ? "Taylor" : "Radau IIA") + " by degree"
          : timeName(p, v),
      v.scheme === "galerkin" ? label(v.scheme) : "",
      v.penalty != null ? "Penalty " + v.penalty : "",
      v.enrichment ? "Enrichment +" + v.enrichment : "",
    ];
    rows.push([modes[k], method.filter(Boolean).join(" · ")]);
  }
  if (study.dt != null) rows.push(["Maximum FEM step", number(study.dt)]);
  if (sequence) {
    rows.push(["Convergence study", sequence.length + " degrees · fixed mesh"]);
  } else if (study.convergence) {
    const base = Array.isArray(m.resolution) ? m.resolution : Array(p.bounds.length).fill(m.resolution);
    rows.push(
      ["Convergence study", study.convergence + " mesh levels"],
      ["Finest intervals", base.map((n) => n * 2 ** (study.convergence - 1)).join(" × ")],
    );
  }
  if (study.methods || study.convergence)
    rows.push([
      "Simulations",
      chosen(study).length * (sequence?.length ?? study.convergence ?? study.sweep?.values.length ?? 1),
    ]);
  if ((study.sample != null || study.samples) && p.end)
    rows.push(["Input transfer", study.project_input ? "Lumped P1" : "Point interpolation"]);
  if (study.adapt)
    rows.push(["Adaptive refinement", `Up to ${study.adapt.levels} · fraction ${study.adapt.fraction}`]);
  if (mesh) rows.push([study.adapt ? "Shared mesh cells" : "Coarse cells", mesh.cells.length]);
  if (includes(study, "noem"))
    rows.push(["Neural elements", study.elements?.length ?? mesh?.cells.length ?? "All"]);
  if (study.sweep)
    rows.push(
      ["Sweep", parameter(study.sweep.parameter, p)],
      ["Values", study.sweep.values.map(number).join(", ")],
    );
  return stats(rows);
}
