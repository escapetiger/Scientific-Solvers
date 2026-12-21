// Stream exported fields with controls from check_examples.py --probes.
// The time grid, site coordinates, layer and side are fixed by the producer.
import { createInterface } from "node:readline";
import assert from "node:assert/strict";
import { registerLibrary } from "../src/scientific_solvers/workbench/static/controls.js";
import { checkField } from "../src/scientific_solvers/workbench/static/viewer.js";
import { nativeValue, exactValue } from "../src/scientific_solvers/workbench/static/plot.js";

let db, mode;
const expected = new Set();
let fields = 0,
  probes = 0,
  maxDefect = 0;
function compare(actual, expected, context) {
  const defect = Math.abs(actual - expected) / (1 + Math.abs(expected));
  assert(defect <= 1e-8, context + " produced " + actual + " instead of " + expected);
  maxDefect = Math.max(defect, maxDefect);
  probes++;
}
function value(graph, layer, hit, i) {
  const { cell, frame, weights } = hit;
  if (layer.probe) return nativeValue(layer.probe, layer.probe.samples[frame], hit, graph.subdivisions, i);
  if (layer.sampling === "cell") return layer.values[frame][cell][i];
  return weights.reduce((sum, w, k) => {
    const id = layer.sampling === "dg" ? cell * weights.length + k : graph.mesh.cells[cell][k];
    return sum + w * layer.values[frame][id][i];
  }, 0);
}
for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  if (!line.trim()) continue;
  const row = JSON.parse(line);
  if (!db) {
    db = row.catalog;
    mode = row.mode;
    registerLibrary(db);
    assert.equal(db.byId.size, db.basics.length + db.equations.length);
    for (const eq of db.byId.values()) {
      for (const [id, form] of Object.entries(eq.fem)) {
        if (mode === "partial" && !form.defaults.assembly) continue;
        for (const kind of db.meshes) {
          if (kind === "unstructured" && db.fem_methods[id].requires_grid) continue;
          expected.add([eq.id, kind, id].join("/"));
        }
      }
    }
    continue;
  }
  const { graph, checks } = row;
  const key = [graph.problem.family, graph.mesh.kind, graph.method].join("/");
  assert(expected.delete(key), "Unexpected or repeated " + key);
  checkField(graph, db);
  assert.equal(checks.length, graph.times.length === 1 ? 5 : 10, key);
  for (const hit of checks) {
    hit.solution.forEach((v, i) => compare(value(graph, graph, hit, i), v, key));
    hit.auxiliary.forEach((v, i) => compare(value(graph, graph.auxiliary, hit, i), v, key + "/auxiliary"));
    assert.equal(!!hit.reference, !!graph.reference, key);
    hit.reference?.forEach((v, i) =>
      compare(exactValue(graph.reference[hit.frame][i], hit.coordinates), v, key + "/reference"),
    );
  }
  fields++;
}
assert(fields > 0 && expected.size === 0, "Missing graphs " + [...expected]);
console.log(JSON.stringify({ mode, fields, probes, maxDefect }));
