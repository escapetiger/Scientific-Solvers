// The catalogue contains authored labels and templates, never HTML. Unknown input is literal.
import { messages } from "./zh-Hans.js";
import { phrases, withCaption, withTerm } from "./zh-formats.js";

const exact = (text) => (Object.hasOwn(messages, text) ? messages[text] : "");
const term = (text) => exact(text) || exact(text.charAt(0).toUpperCase() + text.slice(1));
const fill = (display, groups, translate) =>
  display.replace(/\$(\d)/g, (_, n) => translate(groups[n]) || groups[n]);

function format(text) {
  const fixed = term(text);
  if (fixed) return fixed;
  if (!/[a-z]{2}/i.test(text)) return "";
  for (const [pattern, display] of phrases) {
    const groups = text.match(pattern);
    if (groups) return fill(display, groups, term);
  }
  for (const [pattern, display] of withTerm) {
    const groups = text.match(pattern);
    if (groups && (term(groups[1]) || /^[PQ]\d+$/.test(groups[1]))) return fill(display, groups, term);
  }
  return "";
}

// Resolve complete captions before considering smaller parts. This keeps a label
// such as "Mass, momentum and energy" or "Batch 4 / 12" together in a longer status.
const separators = [/( · )/, /( — (?=[a-z]))/i, /( \/ )/, /(, (?=[a-z]))/i];

function caption(text, level = 0, nested = false) {
  const fixed = format(text);
  if (fixed) return fixed;
  if (!nested) {
    for (const [pattern, display] of withCaption) {
      const groups = text.match(pattern);
      if (groups) return fill(display, groups, (value) => caption(value, 0, true));
    }
  }
  for (let i = level; i < separators.length; i++) {
    const parts = text.split(separators[i]);
    if (parts.length === 1) continue;
    const values = parts.map((part, j) => (j % 2 ? "" : caption(part, i + 1, nested)));
    if (values.some(Boolean)) return values.map((value, j) => value || parts[j]).join("");
  }
  return "";
}

export function chinese(text) {
  if (
    !/[a-z]/i.test(text) ||
    text.length > 2048 ||
    /\p{Script=Han}/u.test(text) ||
    (/\.(?:hdf5|h5|npz)$/i.test(text) && !text.includes(" · "))
  )
    return "";
  const message = text.trim().replace(/\s+/g, " ");
  const fixed = exact(message);
  if (fixed) return fixed;
  const sentences = message.split(/(?<=\.) (?=[A-Z])/);
  if (sentences.length === 1) return caption(message);
  // A view can append progress or a warning to a multi-sentence instruction.
  const lines = [];
  let translated = false;
  for (let i = 0; i < sentences.length; ) {
    let end = Math.min(i + 5, sentences.length);
    while (end > i + 1 && !exact(sentences.slice(i, end).join(" "))) end--;
    const group = sentences.slice(i, end).join(" ");
    const display = caption(group);
    if (display) translated = true;
    lines.push(display || group);
    i = end;
  }
  return translated ? lines.join(" ") : "";
}

export function searchable(equation) {
  return [equation.name, chinese(equation.name), chinese(equation.description)].join(" ");
}
