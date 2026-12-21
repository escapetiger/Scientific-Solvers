import { originalText, setText } from "./language.js";
// The center is a fraction of the full plot, measured from its top left.
// It survives layout changes and can be shared by plots of different sizes.
const maxScale = 64;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const fullView = () => ({ x: 0.5, y: 0.5, k: 1, fitY: true });

export function interval([a, b], view = fullView(), vertical = false) {
  if (view.k === 1) return [a, b];
  const center = vertical ? 1 - view.y : view.x;
  const u = center - 0.5 / view.k;
  return [a + Math.max(0, u) * (b - a), a + Math.min(1, u + 1 / view.k) * (b - a)];
}

export function zoomBar(linked = false, curve = false, prefix = "zoom") {
  return `<div class="zoom-bar" role="group" aria-label="Plot zoom">
    <span id="zoomHelp">${linked ? "Linked views · " : ""}Scroll or pinch to zoom · Drag to pan</span>
    <div class="zoom-buttons">
    <button id="zoomOut" aria-label="Zoom out" title="Zoom out (−)" disabled>−</button>
    <output id="zoomLevel" aria-label="Zoom level">100%</output>
    <button id="zoomIn" aria-label="Zoom in" title="Zoom in (+)">+</button>
    ${curve ? '<button id="zoomFit" aria-label="Fit vertical axis to visible curves" aria-pressed="true" title="Fit the Y axis to the visible curves">Fit Y</button>' : ""}
    <button id="zoomArea" aria-label="Zoom to area" aria-pressed="false" title="Zoom to area (Shift + drag)">
    <svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="2.5" y="2.5" width="12" height="12" rx="1.5" stroke-dasharray="2 3"/><circle cx="11" cy="11" r="4.25"/><path d="m14 14 4 4M9 11h4m-2 -2v4"/></svg></button>
    <button id="zoomReset" aria-label="Reset zoom" title="Show the full domain (0 or double-click)" disabled>
    <svg aria-hidden="true" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M2 6V2h4m4 0h4v4m0 4v4h-4m-4 0H2v-4"/></svg>Reset</button>
    </div></div>`.replaceAll('id="zoom', 'id="' + prefix);
}

function position(canvas, event) {
  const box = canvas.getBoundingClientRect();
  return [
    ((event.clientX - box.left) * canvas.clientWidth) / box.width,
    ((event.clientY - box.top) * canvas.clientHeight) / box.height,
  ];
}

export function navigatorFor(root, view, schedule, prefix = "zoom") {
  const buttons = root.querySelector(".zoom-bar");
  const button = (id) => buttons.querySelector("#" + prefix + id);
  const seen = new WeakSet();
  const help = buttons.querySelector("#" + prefix + "Help");
  const hint = originalText(help);
  let area = false;
  function selectArea(value) {
    area = value;
    button("Area").setAttribute("aria-pressed", value);
    root.classList.toggle("zoom-area", value);
    setText(help, value ? "Drag a box on the plot · Esc to cancel" : hint);
  }
  button("Area").onclick = () => selectArea(!area);
  button("Area").onkeydown = (event) => {
    if (event.key === "Escape") selectArea(false);
  };
  const fit = button("Fit");
  if (fit)
    fit.onclick = () => {
      view.fitY = !view.fitY;
      update();
      schedule();
    };
  function update() {
    if (fit) fit.setAttribute("aria-pressed", view.fitY);
    button("Level").value = Math.round(view.k * 100) + "%";
    button("In").disabled = button("Area").disabled = view.k === maxScale;
    if (area && view.k === maxScale) selectArea(false);
    button("Out").disabled = button("Reset").disabled = view.k === 1;
    root.classList.toggle("zoomed", view.k > 1);
  }
  function change(scale, x = 0, y = 0, dx = 0, dy = 0) {
    // x, y are offsets from the center in viewport units. Fix the physical
    // point below the cursor during a wheel step or moving pinch gesture.
    const k = clamp(scale, 1, maxScale),
      edge = 0.5 / k;
    const shifted = (u, a, du) => clamp(u + (a - du) / view.k - a / k, edge, 1 - edge);
    if (k === 1) view.fitY = true;
    Object.assign(view, { x: shifted(view.x, x, dx), y: shifted(view.y, y, dy), k });
    update();
    schedule();
  }
  button("In").onclick = () => change(view.k * 2);
  button("Out").onclick = () => change(view.k / 2);
  button("Reset").onclick = () => {
    selectArea(false);
    change(1);
  };
  update();

  function attach(canvas, plot, { hover, pin, leave }) {
    if (seen.has(canvas)) return;
    seen.add(canvas);
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-describedby", prefix + "Help");
    canvas.setAttribute("aria-keyshortcuts", "+ - 0 ArrowLeft ArrowRight ArrowUp ArrowDown");
    const at = (point, scale, dx = 0, dy = 0) => {
      const { left, top, width, height } = plot().box;
      const x = clamp((point[0] - left) / width, 0, 1) - 0.5;
      const y = clamp((point[1] - top) / height, 0, 1) - 0.5;
      change(scale, x, y, dx / width, dy / height);
    };
    // Positions use CSS pixels, matching the canvas viewport at any DPR.
    let start, selection;
    function areaBox(point) {
      const { left, top, width, height } = plot().box;
      const x = clamp(point[0], left, left + width),
        y = clamp(point[1], top, top + height);
      return {
        x: Math.min(start[0], x),
        y: Math.min(start[1], y),
        w: Math.abs(start[0] - x),
        h: Math.abs(start[1] - y),
      };
    }
    function finishArea(point) {
      const rect = point && areaBox(point);
      selection?.remove();
      selection = start = null;
      if (!rect || rect.w < 5 || rect.h < 5) return;
      const { left, top, width, height } = plot().box;
      const factor = Math.min(width / rect.w, height / rect.h);
      selectArea(false);
      if (fit && view.k === 1) view.fitY = false;
      change(
        view.k * factor,
        0,
        0,
        0.5 - (rect.x + rect.w / 2 - left) / width,
        0.5 - (rect.y + rect.h / 2 - top) / height,
      );
    }
    canvas.onwheel = (event) => {
      if (start || !plot() || !event.deltaY) return;
      const point = position(canvas, event);
      if (!plot().inside(...point)) return;
      const units = [1, 16, canvas.clientHeight][event.deltaMode] || 1;
      const scale = clamp(view.k * 2 ** clamp((-event.deltaY * units) / 350, -1, 1), 1, maxScale);
      if (view.k === scale && !event.ctrlKey) return;
      event.preventDefault();
      at(point, scale);
    };
    canvas.onkeydown = (event) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.key === "Escape" && (start || area)) {
        finishArea(null);
        selectArea(false);
        moved = true;
        event.preventDefault();
        return;
      }
      if (start) return;
      const action = {
        "=": [view.k * 2],
        "+": [view.k * 2],
        "-": [view.k / 2],
        0: [1],
        Home: [1],
        ArrowLeft: [view.k, 0, 0, 0.15, 0],
        ArrowRight: [view.k, 0, 0, -0.15, 0],
        ArrowUp: [view.k, 0, 0, 0, 0.15],
        ArrowDown: [view.k, 0, 0, 0, -0.15],
      }[event.key];
      if (!Array.isArray(action) || (view.k === 1 && event.key.startsWith("Arrow"))) return;
      event.preventDefault();
      change(...action);
    };
    canvas.ondblclick = () => {
      selectArea(false);
      change(1);
    };

    const points = new Map();
    let moved = false;
    function gesture() {
      const [a, b] = points.values();
      return b
        ? [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1]))]
        : [...a, 1];
    }
    canvas.onpointerdown = (event) => {
      if (event.button !== 0 || !plot() || points.size >= 2) return;
      const point = position(canvas, event);
      if (event.isTrusted) canvas.setPointerCapture(event.pointerId);
      points.set(event.pointerId, point);
      moved = points.size > 1;
      if (start && moved) finishArea(null);
      if (!moved && (area || event.shiftKey) && view.k < maxScale && plot().inside(...point)) {
        start = point;
        selection = document.createElement("i");
        selection.className = "zoom-selection";
        selection.setAttribute("aria-hidden", "true");
        canvas.parentElement.append(selection);
      }
    };
    canvas.onpointermove = (event) => {
      const pos = position(canvas, event);
      if (!points.has(event.pointerId)) {
        if (!points.size) hover(...pos);
        return;
      }
      if (start) {
        moved = true;
        const { x, y, w, h } = areaBox(pos);
        Object.assign(selection.style, {
          left: x + "px",
          top: y + "px",
          width: w + "px",
          height: h + "px",
        });
        return;
      }
      const [x, y, span] = gesture();
      if (!moved && Math.hypot(x - pos[0], y - pos[1]) < 4) return;
      moved = true;
      points.set(event.pointerId, pos);
      if (view.k === 1 && points.size === 1) return;
      canvas.classList.add("panning");
      const [a, b, now] = gesture();
      at([a, b], (view.k * now) / span, a - x, b - y);
    };
    canvas.onpointerup =
      canvas.onpointercancel =
      canvas.onlostpointercapture =
        (event) => {
          if (!points.delete(event.pointerId)) return;
          if (!points.size) {
            canvas.classList.remove("panning");
            if (start) {
              finishArea(event.type === "pointerup" ? position(canvas, event) : null);
              return;
            }
            if (!moved && event.type === "pointerup") pin(...position(canvas, event));
          }
        };
    canvas.onpointerleave = () => {
      if (!points.size) leave();
    };
  }
  return { attach, update };
}
