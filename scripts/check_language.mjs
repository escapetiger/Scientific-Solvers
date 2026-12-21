// Check the scientific terminology and variable messages without a DOM.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { chinese, searchable } from "../src/scientific_solvers/workbench/static/messages.js";
import { messages } from "../src/scientific_solvers/workbench/static/zh-Hans.js";
import { phrases, withCaption, withTerm } from "../src/scientific_solvers/workbench/static/zh-formats.js";

const catalog = JSON.parse(readFileSync(0, "utf8"));
const han = /\p{Script=Han}/u;
const glossary = Object.entries(messages);
for (const [source, target] of glossary) {
  assert(source && !han.test(source), source);
  assert.match(target, han, source);
  assert.equal(chinese(source), target);
  assert.equal(chinese(source + " / " + target), "", "Leave previously translated text intact for " + source);
}
const rules = [...phrases, ...withCaption, ...withTerm];
assert.equal(new Set(rules.map(([regex]) => regex.toString())).size, rules.length);
for (const [regex, target] of rules) {
  assert(regex.source.startsWith("^") && regex.source.endsWith("$"));
  assert(!regex.global && !regex.sticky);
  assert(han.test(target) || target.includes("$1"), target);
}
for (const raw of ["u", "P2", "5.00e-5", "model-3.hdf5", "constructor", "toString", "__proto__"])
  assert.equal(chinese(raw), "");
for (const [message, values] of [
  ["Case 17 of 24", ["17", "24"]],
  ["1 of 274 · Enter to select ns_incom_inhom_2d_512-273.h5", ["1", "274", "ns_incom_inhom_2d_512-273.h5"]],
  ["Epoch 9 of 22 · Batch 3 / 7 · ~4.5 s left", ["9", "22", "3", "7", "4.5"]],
  ["The adaptive preview allows 2093 cells.", ["2093"]],
  ["Choose width from 2 to 128.", ["2", "128"]],
  ["Expected an initial field of shape (43, 2).", ["43", "2"]],
  [
    "This archive provides 8 validation trajectories. Reduce the requested count or choose another dataset.",
    ["8"],
  ],
  ["Transport needs 25000000000 steps. Increase the step budget or coarsen the mesh.", ["25000000000"]],
  ["Mass, momentum and energy · Transient", []],
  ["Epoch 2 · Training — · Validation 0.123", ["2", "0.123"]],
  ["This model or test pool is already locked. Open final run 112abef5.", ["112abef5"]],
  ["Relative L² gap from CG · P1", ["L²"]],
  ["Linear advection 3D", ["3"]],
  ["Volume must be positive.", []],
]) {
  const value = chinese(message);
  assert.match(value, han, message);
  for (const literal of values) assert(value.includes(literal), message + " lost " + literal);
}
assert(!chinese("1 of 274 · Enter to select sample.h5").includes("Enter to select"));
for (const [message, literal] of [
  ["archive.hdf5 · Local", "archive.hdf5"],
  ["Level 11 · h = 0.00034", "0.00034"],
  ["3 · Beta = 2.457", "2.457"],
  ["Best validation · epoch 62", "62"],
]) {
  const value = chinese(message);
  assert.match(value, han);
  assert.equal(value.split(literal).length, 2);
}
const entries = [...catalog.basics, ...catalog.equations, ...Object.values(catalog.fem_methods)];
for (const item of entries) {
  for (const key of ["name", "description"]) assert.match(chinese(item[key]), han, item[key]);
  const search = searchable(item);
  assert(search.includes(item.name) && search.includes(chinese(item.name)));
}
console.log(
  "Verified",
  glossary.length,
  "messages,",
  rules.length,
  "templates and",
  entries.length,
  "catalogue entries.",
);
