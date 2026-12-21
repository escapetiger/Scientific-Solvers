// A study can run multiple polynomial orders of one formulation. The solver
// receives a method and degree separately. Only comparisons use the @ tag.
export const gates = ["input_gate", "agreement_gate"];
export const strategies = [...gates, "noem"];
export const participant = (id) => id.split("~")[0];
export const isOperator = (id) => participant(id) === "neural";
export const isGate = (id) => gates.includes(participant(id));
export const fieldKey = (study, key) =>
  isGate(key) ? study.routes[key].operator : key === "neural" ? study.operator : study.versions?.[key];
export function pinModel(study, key, value) {
  if (key === "neural" || isGate(key)) {
    const target = isGate(key) ? study.routes[key] : study;
    if (value) target.operator = value;
    else delete target.operator;
  } else {
    if (value) (study.versions ??= {})[key] = value;
    else if (study.versions) delete study.versions[key];
  }
}
export const chosen = (study) => study.methods ?? [study.method];
export const includes = (study, method) => chosen(study).includes(method);
const aliases = new Map([
  ["h1", "cg"],
  ["upwind", "dg"],
  ["sipg", "dg"],
]);
export function formulation(id) {
  const raw = id.split("@")[0];
  return aliases.get(raw) ?? raw;
}
export function group(eq, id) {
  const value = formulation(id);
  return eq.groupOf.get(participant(value));
}
const gridMethods = new Set();
export const needsGrid = (id) => gridMethods.has(formulation(id));
export const modes = Object.assign(Object.create(null), {
  analytic: "Analytic solution",
  input_gate: "Input gate",
  agreement_gate: "Agreement gate",
  neural: "Neural operator",
  noem: "NOEM",
  h1: "Continuous FEM",
  upwind: "Upwind DG",
  sipg: "Symmetric IP",
});
for (const name of ["neural", ...gates])
  for (const n of [2, 3, 4]) modes[name + "~" + n] = modes[name] + " · " + n;
export const descriptions = {
  input_gate: "Choose an operator or a scheme from the current input.",
  agreement_gate: "Run both components and check their agreement.",
  neural: "Predict all frames with a fitted neural operator.",
  noem: "Replace the interiors of selected elements with a learned operator.",
};
export const methodNames = (list) => list.map((k) => modes[k]).join(" · ");

export function seriesName(id, degree) {
  if (degree == null || strategies.includes(participant(id)) || isOperator(id)) return modes[id];
  const base = formulation(id);
  const title = base === "cg" ? "CG" : base === "dg" ? "DG" : modes[base];
  const prefix = base.startsWith("q_") ? "Q" : base === "iga" ? "p = " : "P";
  return title + " · " + prefix + degree;
}

export function configureCatalogue(db) {
  gridMethods.clear();
  for (const [k, m] of Object.entries(db.fem_methods)) {
    if (m.requires_grid) gridMethods.add(k);
    modes[k] = m.name;
    descriptions[k] = m.description;
  }
  for (const eq of db.byId.values()) {
    eq.groupOf = new Map();
    for (const key of eq.workspaces.orchestrators) eq.groups[key] ??= [key];
    for (const [family, variants] of Object.entries(eq.groups)) {
      for (const id of variants) {
        eq.groupOf.set(id, family);
        if (!eq.fem[id]) continue;
        const { min, max } = eq.fem[id];
        for (let p = min; p <= max; p++) modes[id + "@" + p] = seriesName(id, p);
      }
    }
  }
}

export function enabled(study, id) {
  const k = formulation(id);
  return !needsGrid(k) || (!study.adapt && study.mesh.kind === "structured");
}

export function fitsDegrees(study, eq, id) {
  const values = study.convergence?.degrees;
  if (!values) return true;
  const meta = eq.fem[formulation(id)];
  return meta && meta.min <= values[0] && values.at(-1) <= meta.max;
}

export const available = (study, eq) =>
  eq.methods.filter((k) => enabled(study, k) && fitsDegrees(study, eq, k));

// Use the intersection of valid degrees. Every series in a degree study
// represents a different formulation evaluated on the same polynomial spaces.
export function commonDegrees(study, eq) {
  const ids = chosen(study).map(formulation);
  if (!eq.basic || new Set(ids).size < ids.length) return [];
  const min = Math.max(...ids.map((k) => eq.fem[k].min));
  const max = Math.min(...ids.map((k) => eq.fem[k].max));
  return max > min ? Array.from({ length: max - min + 1 }, (_, i) => min + i) : [];
}

export function assignDegrees(study, eq, degrees) {
  if (!degrees) {
    const choices = commonDegrees(study, eq);
    if (!choices.length) return;
    const count = [6, 4, 3][eq.dimension - 1];
    degrees = choices.filter((p) => p > 0).slice(0, count);
  }
  study.convergence = { degrees };
  for (const f of Object.values(study.fem)) f.degree = degrees[0];
}

// Preserve all settings when a series changes its name. Migrate earlier
// formulation IDs here so that reading a past run leaves the run untouched.
export function configureMethods(study, eq, list = chosen(study)) {
  for (const base of ["neural", ...gates]) {
    if (!list.includes(base) && list.some((id) => participant(id) === base)) {
      const promote = list.find((id) => participant(id) === base);
      if (isOperator(promote)) pinModel(study, base, fieldKey(study, promote));
      else study.routes[base] = study.routes[promote];
      list = list.map((id) => (id === promote ? base : id));
    }
  }
  const runs = list.map((key) => {
    const id = formulation(key);
    const meta = eq.fem[id];
    if (!meta) return { id };
    const prior = study.fem?.[key];
    const options = { ...meta.defaults, ...prior };
    if (study.convergence?.degrees) options.degree = study.convergence.degrees[0];
    if (!prior && aliases.has(key) && !study.convergence?.degrees) options.degree = 2;
    if (key.includes("@") && !prior) options.degree = Number(key.split("@")[1]);
    if (
      eq.transport &&
      ["h1", "upwind", "central", "supg"].includes(key) &&
      !prior?.integrator &&
      !eq.basic
    )
      options.integrator = "midpoint";
    return { id, options };
  });
  const values = {};
  const keys = runs.map(({ id, options }) => {
    const key = runs.filter((r) => r.id === id).length > 1 ? id + "@" + options.degree : id;
    if (options) values[key] = options;
    return key;
  });
  if (new Set(keys).size !== keys.length)
    throw Error("Choose a different formulation or degree for each run.");
  if (keys.length === 1) {
    study.method = keys[0];
    delete study.methods;
  } else {
    study.methods = keys;
    delete study.method;
  }
  if (Object.keys(values).length) study.fem = values;
  else delete study.fem;
  const routes = keys.filter(isGate);
  if (routes.length)
    study.routes = Object.fromEntries(
      routes.map((key) => [
        key,
        study.routes?.[key] ?? {
          limit: participant(key) === "input_gate" ? 2 : 0.1,
          scheme: { method: "cg", options: { ...eq.fem.cg.defaults } },
          on_error: "stop",
        },
      ]),
    );
  else delete study.routes;
  if (!keys.includes("noem")) delete study.elements;
  if (!keys.includes("neural")) delete study.operator;
  for (const key of Object.keys(study.versions || {})) if (!keys.includes(key)) delete study.versions[key];
  if (!Object.keys(study.versions || {}).length) delete study.versions;
  if (keys.every(isOperator)) delete study.dt;
}

export function degreesFor(study, eq, id, except) {
  const meta = eq.fem[id];
  if (!meta) return [];
  if (study.convergence?.degrees) {
    if (!fitsDegrees(study, eq, id) || chosen(study).some((k) => k !== except && formulation(k) === id))
      return [];
    return study.convergence.degrees;
  }
  const used = new Set(
    chosen(study)
      .filter((k) => k !== except && formulation(k) === id)
      .map((k) => study.fem[k].degree),
  );
  return Array.from({ length: meta.max - meta.min + 1 }, (_, i) => meta.min + i).filter(
    (p) => !used.has(p),
  );
}

export function addOrder(study, eq, key) {
  const id = formulation(key);
  const degrees = degreesFor(study, eq, id);
  if (!degrees.length || chosen(study).length >= 4) return;
  const from = study.fem[key];
  const degree = degrees.find((p) => p > from.degree) ?? degrees[0];
  const extra = id + "@" + degree;
  study.fem[extra] = { ...from, degree };
  const next = [...chosen(study)];
  next.splice(next.indexOf(key) + 1, 0, extra);
  configureMethods(study, eq, next);
}

export function setFormulation(study, eq, key, id) {
  const meta = eq.fem[id],
    previous = study.fem[key];
  const degrees = degreesFor(study, eq, id, key);
  const degree = degrees.includes(previous.degree)
    ? previous.degree
    : (degrees.find((p) => p >= meta.defaults.degree) ?? degrees[0]);
  const options = { ...meta.defaults, degree };
  if (options.integrator) options.integrator = previous.integrator;
  if (options.penalty && previous.penalty) options.penalty = previous.penalty;
  const slot = id + "@" + degree;
  study.fem[slot] = options;
  configureMethods(
    study,
    eq,
    chosen(study).map((k) => (k === key ? slot : k)),
  );
}

export function variantName(eq, k) {
  const box = k.startsWith("q_");
  const cell = box ? "Tensor" : "Simplex";
  if (eq.transport) {
    if (["cg", "q_h1"].includes(k)) return cell + " · Galerkin";
    if (["dg", "q_dg"].includes(k)) return cell + " · Upwind";
    if (["central", "q_central"].includes(k)) return cell + " · Central";
    if (["supg", "q_supg"].includes(k)) return cell + " · SUPG";
  }
  if (k === "dg" || k === "q_dg") return cell + " · Symmetric IP";
  if (k === "cg" || k === "q_h1") return cell + " · Lagrange";
  if (k === "iipg" || k === "nipg") return cell + " · " + modes[k];
  if (k === "condensed") return "Simplex · Static condensation";
  return modes[k];
}

const palette = {
  cg: { color: "#2352cd", dash: [] },
  dg: { color: "#c75209", dash: [11, 4] },
  neural: { color: "#087e70", dash: [3, 3] },
  noem: { color: "#873fb8", dash: [12, 3, 2, 3] },
  input_gate: { color: "#ae295c", dash: [8, 3] },
  agreement_gate: { color: "#006886", dash: [2, 3, 8, 3] },
};
export function seriesStyles(ids) {
  const available = Object.keys(palette).filter((k) => !ids.includes(k));
  return Object.fromEntries(ids.map((k) => [k, palette[k] ?? palette[available.shift()]]));
}
