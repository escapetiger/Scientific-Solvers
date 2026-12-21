// Localize authored text in place. Form values, focus, jobs and plotted data belong to the views.
import { chinese } from "./messages.js";

const preference = "scientific-solvers.display";
const attributes = ["aria-label", "title", "placeholder", "data-heading"];
const labels = attributes.map((key) => "[" + key + "]").join(",");
const textSources = new WeakMap();
const attributeSources = new WeakMap();
const passages = new WeakMap();
const redraw = new WeakMap();
let language = "zh";
let workspace = "Schemes";

// Only charts whose legend geometry depends on text widths need a redraw.
export function onDisplayChange(element, draw) {
  element.dataset.displayChart = "";
  redraw.set(element, draw);
}

export function inlineLabel(english) {
  return language === "zh" ? chinese(english) || english : english;
}

export function describe(element, key, english) {
  const value = inlineLabel(english);
  if (value !== english) {
    if (!attributeSources.has(element)) attributeSources.set(element, new Map());
    attributeSources.get(element).set(key, english);
  } else attributeSources.get(element)?.delete(key);
  element.setAttribute(key, value);
}

export function originalAttribute(element, key) {
  return attributeSources.get(element)?.get(key) ?? element.getAttribute(key);
}

// Source captions are needed for live progress comparisons, plot tools and mobile table headings.
export function originalText(element) {
  return Array.from(element.childNodes, (node) =>
    node.nodeType === Node.TEXT_NODE ? (textSources.get(node) ?? node.data) : originalText(node),
  ).join("");
}

function localizeText(node) {
  if (language === "en") {
    const source = textSources.get(node);
    if (source !== undefined) {
      node.data = source;
      textSources.delete(node);
    }
    return;
  }
  const text = node.data;
  if (!/[a-z]/i.test(text)) return;
  const parent = node.parentElement;
  if (!parent || parent.closest("code,pre,textarea,noscript,[data-passage],[translate=no]")) return;
  if (parent instanceof SVGElement && !parent.matches("title,text")) return;
  const offset = Number(parent.dataset.literalPrefix || 0);
  const source = text.slice(offset);
  const replacement = chinese(source);
  if (!replacement) return;
  textSources.set(node, text);
  const start = text.length - source.trimStart().length;
  node.data = text.slice(0, start) + replacement + source.slice(source.trimEnd().length);
}

// A dataset instruction is one sentence even when code or partition names interrupt it.
// Preserve the original nodes and reapply emphasis to literal identifiers in Chinese word order.
function localizePassage(block) {
  if (language === "en") {
    if (passages.has(block)) block.replaceChildren(...passages.get(block));
    passages.delete(block);
    return;
  }
  const translation = chinese(block.textContent);
  if (!translation) return;
  const terms = new Map(Array.from(block.children, (child) => [child.textContent, child]));
  passages.set(block, [...block.childNodes]);
  block.replaceChildren(
    ...translation.split(/([\w.-]+)/).map((token) => terms.get(token)?.cloneNode(true) ?? token),
  );
}

function localize(root) {
  for (const block of root.querySelectorAll("[data-passage]")) localizePassage(block);
  const iterator = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let node = iterator.nextNode(); node; node = iterator.nextNode()) localizeText(node);
  for (const node of root.querySelectorAll(labels)) {
    if (node.closest('[translate="no"]')) continue;
    for (const key of attributes)
      if (node.hasAttribute(key)) describe(node, key, originalAttribute(node, key));
  }
}

export function setMarkup(element, html) {
  element.innerHTML = html;
  if (language === "zh") localize(element);
}

export function insertMarkup(element, position, html) {
  const fragment = document.createElement("template");
  fragment.innerHTML = html;
  if (language === "zh") localize(fragment.content);
  if (position === "afterend") element.after(fragment.content);
  else element.append(fragment.content);
}

export function setText(element, value) {
  element.textContent = value;
  if (language === "zh" && element.firstChild) localizeText(element.firstChild);
}

export function setPageTitle(name) {
  workspace = name;
  document.title = "Scientific Solvers · " + inlineLabel(name);
}

export function installLanguages() {
  const choices = document.querySelectorAll("[data-language]");
  document.querySelector("[data-language=zh] span").textContent = chinese("Chinese");
  function change(choice) {
    // The former paired mode, a missing preference and unknown values all start in Chinese.
    language = choice === "en" ? "en" : "zh";
    document.documentElement.lang = language === "zh" ? "zh-Hans" : "en";
    document.documentElement.dataset.display = language;
    for (const button of choices) {
      const label = button.dataset.language === "zh" ? "Use Simplified Chinese" : "Use English";
      button.title = inlineLabel(label);
      button.setAttribute("aria-label", button.title);
      button.setAttribute("aria-pressed", button.dataset.language === language);
    }
    localize(document.body);
    for (const panel of document.querySelectorAll("[data-display-chart]")) redraw.get(panel)?.();
    setPageTitle(workspace);
  }
  let saved;
  try {
    saved = localStorage.getItem(preference);
  } catch {
    // Local preferences can be unavailable in a privacy-restricted browser.
  }
  change(saved);
  for (const button of choices) {
    button.onclick = () => {
      if (button.dataset.language === language) return;
      change(button.dataset.language);
      try {
        localStorage.setItem(preference, language);
      } catch {
        // The current tab still has the selected display.
      }
    };
  }
}
