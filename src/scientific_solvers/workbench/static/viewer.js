import { describe, setMarkup, setText } from "./language.js";
import { formulation } from "./methods.js";
import { byId, icon, label, options } from "./controls.js";
import { paint, number, parentCell, nativeValue, exactValue, traceAt, diverging } from "./plot.js";
import { fullView, navigatorFor, zoomBar } from "./zoom.js";
const palette = `<div class="legend"><span id="lo"></span><i></i><span id="hi"></span></div>`;
export function viewPanel(d, inspect = false) {
  return `<div class="view">
 ${inspect ? '<div class="choices field-mode" aria-label="Solution view" role="group" hidden><button data-field-mode="solution">Solution</button><button data-field-mode="analytic">Analytic</button><button data-field-mode="error">Error</button></div>' : ""}
 <div class="viewtop"><select id="component" aria-label="Field component"></select><div class="view-actions">
 ${d > 1 ? `<button id="surface" class="plain" title="Toggle surface and planar views" aria-label="Toggle surface view">${icon("cube")}</button>` : ""}
 <button id="wire" class="plain" title="Show or hide mesh" aria-label="Show mesh">${icon("grid")}</button>
 <button id="image" class="plain" title="Export image" aria-label="Export image">${icon("image")}</button>
 </div></div>
 <div class="canvas-wrap"><canvas id="field" role="img" aria-label="Physical field over the simulation mesh"></canvas><i class="cross" hidden></i><div class="plot-wait">Loading mesh…</div></div>
 ${d > 1 ? palette : ""}
 ${inspect ? zoomBar(false, d === 1) : ""}
 <div id="assignment" class="legend" hidden><span>Continuous FEM</span><span>NOEM</span></div>
 ${d === 3 ? `<div class="slider"><select id="axis" aria-label="Section normal">${options(["x", "y", "z"], "z", (a) => a + " cut")}</select><input id="position" type="range" min="0" max="1000" value="500" aria-label="Slice position"><output id="sliceValue"></output></div>` : ""}
 <div id="probe"><span>Move over the field to inspect a value.</span></div>
 ${inspect ? `<div class="slider" id="movie" hidden><button id="play" class="plain" aria-label="Play or pause frames">${icon("play")}</button><input id="frame" aria-label="Saved frame" type="range" min="0"><output id="time"></output></div>` : ""}
 </div>`;
}

export function viewer(
  data,
  {
    frame = 0,
    state = null,
    selected = null,
    changed = null,
    brush = () => "paint",
    onFrame = null,
    surface = null,
  } = {},
) {
  // A mixed flux or local error indicator can use different trace sampling.
  const primary = data;
  const auxiliary = primary.auxiliary && {
    ...primary.auxiliary,
    mesh: primary.mesh,
    times: primary.times,
    subdivisions: primary.subdivisions,
  };
  const names = [...primary.fields, ...(auxiliary?.fields ?? [])];
  const canvas = byId("field");
  const marker = canvas.nextElementSibling;
  const views = state ?? {};
  views.zoom ??= fullView();
  views.surfaceZoom ??= fullView();
  canvas.closest(".view").classList.add("ready");
  const d = data.mesh.bounds.length;
  const control = {
    component: state?.component ?? 0,
    axis: state?.axis ?? 2,
    position: state?.position ?? 0.5,
    mesh: d > 1 && data.mesh.cells.length < 1800,
    surface: surface ?? (d === 2 && !selected && !state),
    zoom: fullView(),
    selected,
  };
  let current,
    plot,
    dragging = false,
    locked = false,
    timer,
    raf,
    probe;
  const series = !!data.times;
  const root = canvas.closest(".view");
  const navigation =
    series && root.querySelector(".zoom-bar") ? navigatorFor(root, control.zoom, schedule) : null;
  const component = byId("component");
  setMarkup(
    component,
    selected ? '<option value="Cell assignment">Cell assignment</option>' : options(names, names[control.component], label),
  );
  component.disabled = !!selected || names.length === 1;
  describe(component, "aria-label", selected ? "Cell assignment" : "Field component");
  describe(
    canvas,
    "aria-label",
    selected ? "Edit the neural element region" : "Physical field over the simulation mesh",
  );
  byId("assignment").hidden = !selected;
  setText(
    byId("probe"),
    selected ? "Draw on the mesh to edit the region." : "Move over the field to inspect a value.",
  );
  let activeSamples, lastComponent;
  let mode = "solution",
    derived;
  const panel = root.querySelector(".field-mode");
  function modeControls() {
    if (!panel) return;
    panel.hidden = !data.reference;
    for (const button of panel.children) {
      button.setAttribute("aria-pressed", button.dataset.fieldMode === mode);
      button.onclick = () => {
        mode = button.dataset.fieldMode;
        modeControls();
        schedule();
      };
    }
  }
  modeControls();
  function referenceView() {
    const c = control.component;
    if (derived?.frame === frame && derived?.mode === mode && derived?.component === c) return derived;
    const formula = data.reference[frame][c];
    const { mesh } = data;
    const broken = data.sampling === "dg",
      error = mode === "error";
    const ids = broken ? mesh.cells.flat() : null;
    const exact = mesh.points.map((x) => exactValue(formula, x));
    const values = data.values[frame].map((row, i) => {
      const v = exact[broken ? ids[i] : i];
      const result = row.slice();
      result[c] = error ? row[c] - v : v;
      return result;
    });
    const trace =
      error && !data.probe
        ? mesh.cells.flatMap((cell, i) =>
            cell.map((node, j) => data.values[frame][broken ? i * (d + 1) + j : node][c]),
          )
        : null;
    const sample = (hit) => {
      const v = exactValue(formula, hit.coordinates);
      if (!error) return v;
      const value = data.probe
        ? nativeValue(data.probe, data.probe.samples[frame], hit, data.subdivisions, c)
        : traceAt(mesh, trace, hit);
      return value - v;
    };
    // A nodally exact P1 field can have a nonzero interior error.
    let lo = Infinity,
      hi = -Infinity;
    function include(v) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    for (const row of values) include(row[c]);
    const stride = Math.max(1, Math.floor(mesh.cells.length / 4000));
    for (let i = 0; i < mesh.cells.length; i += stride) {
      const ids = mesh.cells[i];
      const coordinates = mesh.points[ids[0]].map(
        (_, k) => ids.reduce((sum, id) => sum + mesh.points[id][k], 0) / ids.length,
      );
      include(sample({ cell: i, coordinates, weights: [0.5, 0.5] }));
    }
    const peak = Math.max(Math.abs(lo), Math.abs(hi));
    const history = [];
    history[frame] = values;
    derived = {
      frame,
      mode,
      component: c,
      sample,
      range: error && d > 1 ? [-peak, peak] : [lo, hi],
      extent: { min: lo, max: hi },
      data: { mesh, values: history, sampling: data.sampling, fields: data.fields, mode },
    };
    return derived;
  }
  function redraw() {
    current = series ? { mesh: data.mesh, values: data.values[frame], sampling: data.sampling } : data;
    Object.assign(control.surface ? views.surfaceZoom : views.zoom, control.zoom);
    control.sample = data.probe
      ? (hit) => nativeValue(data.probe, data.probe.samples[frame], hit, data.subdivisions, control.component)
      : null;
    const samples = data.probe?.samples[frame];
    if (samples !== activeSamples || control.component !== lastComponent) {
      // Include interior nodes even if a large history limits display refinement.
      activeSamples = samples;
      lastComponent = control.component;
      let lo = Infinity,
        hi = -Infinity;
      for (const row of samples ?? [])
        for (const point of row) {
          const value = point[control.component];
          lo = Math.min(lo, value);
          hi = Math.max(hi, value);
        }
      control.interior = samples ? [lo, hi] : null;
    }
    const layer = data.reference && mode !== "solution" ? referenceView() : null;
    control.colors = layer && mode === "error" ? diverging : null;
    control.range = layer?.range;
    if (layer) {
      control.sample = layer.sample;
      current.values = layer.data.values[frame];
      control.interior = null;
      activeSamples = null;
    }
    root.classList.toggle("error-map", !!layer && mode === "error");
    plot = paint(canvas, current, control);
    if (d > 1) {
      byId("lo").textContent = number(plot.min);
      byId("hi").textContent = number(plot.max);
      byId("surface").setAttribute("aria-pressed", control.surface);
      byId("surface").disabled = !!selected;
      byId("wire").disabled = !!selected;
      byId("wire").setAttribute("aria-pressed", control.mesh || !!selected);
      canvas.closest(".view").querySelector(".legend").hidden = !!selected;
    }
    if (d === 3) byId("sliceValue").value = number(plot.cut);
    if (series && byId("movie")) {
      byId("movie").hidden = data.times.length === 1;
      byId("time").value = "t = " + number(data.times[frame]);
      byId("frame").max = data.times.length - 1;
      byId("frame").value = frame;
      if (state)
        Object.assign(state, {
          frame,
          component: data === primary ? control.component : state.component,
          axis: control.axis,
          position: control.position,
        });
      onFrame?.(frame, control.component, layer?.extent ?? plot, layer?.data ?? data);
    }
    if (probe && !control.sample) {
      // Evaluate a pinned point on its original cell even for a DG jump
      // or a new surface projection. Time changes the value, not the probe.
      const face = plot.faces.find((f) => f.id === probe.cell);
      if (face) {
        const ids = d === 1 ? [0, 1] : [0, probe.triangle, probe.triangle + 1];
        probe.value = ids.reduce((v, j, k) => v + probe.weights[k] * face.p[j].at(-1), 0);
      }
    }
    present(probe);
  }
  function schedule() {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(redraw);
  }
  function present(hit) {
    marker.hidden = true;
    if (navigation && hit) {
      const [x, y] = plot.project(hit.coordinates, control.sample ? control.sample(hit) : hit.value);
      if (plot.inside(x, y)) {
        marker.style.left = x + "px";
        marker.style.top = y + "px";
        marker.hidden = false;
      }
    }
    const el = byId("probe");
    let text = selected ? "Draw on the field to edit the region." : "Move over the field to inspect a value.";
    if (hit) {
      const value = control.sample ? control.sample(hit) : hit.value;
      const point = hit.coordinates.map((s, i) => "xyz"[i] + " " + number(s)).join("   ");
      const parent = parentCell(hit, data.subdivisions);
      const element = data.mesh.elements?.[parent] ?? parent;
      text = `${locked ? "Pinned · " : ""}Cell ${element}   ·   ${point}   ·   ${selected ? (selected.has(hit.cell) ? "NOEM" : "CG") : label(data.fields[control.component]) + " " + number(value)}`;
      if (data.reference) {
        const exact = exactValue(data.reference[frame][control.component], hit.coordinates);
        if (mode === "solution")
          text += `   ·   Analytic ${number(exact)}   ·   Error ${number(value - exact)}`;
        else text += mode === "error" ? "   ·   Solution − analytic" : "   ·   Analytic solution";
      }
    }
    setText(el, text);
    return hit;
  }
  function move(e) {
    if (!dragging && locked) return;
    const box = canvas.getBoundingClientRect();
    const pos = [
      ((e.clientX - box.left) * canvas.clientWidth) / box.width,
      ((e.clientY - box.top) * canvas.clientHeight) / box.height,
    ];
    const hit = plot?.pick(...pos);
    probe = hit;
    present(hit);
    if (hit && dragging && selected) {
      if (brush() === "erase") selected.delete(hit.cell);
      else selected.add(hit.cell);
      changed();
      schedule();
    }
  }
  canvas.classList.toggle("editing", !!selected);
  if (navigation) {
    Object.assign(control.zoom, control.surface ? views.surfaceZoom : views.zoom);
    navigation.update();
    navigation.attach(canvas, () => plot, {
      pin(x, y) {
        probe = plot.pick(x, y);
        locked = !!probe && !locked;
        present(probe);
      },
      hover(x, y) {
        if (!locked) present((probe = plot.pick(x, y)));
      },
      leave() {
        if (!locked) present((probe = null));
      },
    });
  } else {
    canvas.onpointermove = move;
    canvas.onpointerdown = (e) => {
      if (selected) {
        dragging = true;
        canvas.setPointerCapture(e.pointerId);
        move(e);
      } else {
        const previous = locked;
        locked = false;
        move(e);
        locked = !previous;
      }
    };
    canvas.onpointerup = canvas.onpointercancel = () => {
      dragging = false;
    };
    canvas.onpointerleave = () => {
      if (!locked && !dragging) {
        probe = null;
        present(null);
      }
    };
  }
  component.onchange = () => {
    const offset = component.selectedIndex - primary.fields.length;
    data = offset >= 0 ? auxiliary : primary;
    modeControls();
    control.component = offset >= 0 ? offset : component.selectedIndex;
    schedule();
  };
  if (d > 1)
    byId("surface").onclick = () => {
      control.surface = !control.surface;
      Object.assign(control.zoom, control.surface ? views.surfaceZoom : views.zoom);
      navigation?.update();
      schedule();
    };
  byId("wire").onclick = () => {
    control.mesh = !control.mesh;
    schedule();
  };
  byId("image").onclick = () => {
    const a = document.createElement("a");
    a.href = canvas.toDataURL();
    a.download = selected
      ? "cell-assignment.png"
      : `${data.fields[control.component]}-${frame}${mode === "solution" || !data.reference ? "" : "-" + mode}.png`;
    a.click();
  };
  if (d === 3) {
    byId("axis").selectedIndex = control.axis;
    byId("position").value = control.position * 1000;
    byId("axis").onchange = (e) => {
      control.axis = e.target.selectedIndex;
      probe = null;
      locked = false;
      schedule();
    };
    byId("position").oninput = (e) => {
      control.position = e.target.value / 1000;
      probe = null;
      locked = false;
      schedule();
    };
  }
  function pause() {
    clearInterval(timer);
    timer = null;
    if (byId("play")) byId("play").innerHTML = icon("play");
  }
  if (series && byId("frame")) {
    byId("frame").oninput = (e) => {
      pause();
      frame = Number(e.target.value);
      schedule();
    };
    byId("play").onclick = () => {
      if (timer) {
        pause();
        return;
      }
      if (frame === data.times.length - 1) frame = -1;
      byId("play").innerHTML = icon("pause");
      const tick = () => {
        frame++;
        schedule();
        if (frame === data.times.length - 1) pause();
      };
      timer = setInterval(tick, 220);
      tick();
    };
  }
  const observer = new ResizeObserver(schedule);
  observer.observe(canvas);
  redraw();
  return {
    schedule,
    dispose: () => {
      observer.disconnect();
      cancelAnimationFrame(raf);
      pause();
    },
  };
}

export function readings(data, frame, component, start) {
  const page = 12,
    values = data.values[frame],
    dg = data.sampling === "dg",
    d = data.mesh.bounds.length;
  const n = values.length,
    names = ["x", "y", "z"].slice(0, d);
  const indicator = data.sampling === "cell";
  const repeat = indicator ? data.subdivisions ** d : 1;
  const count = n / repeat;
  const rows = values
    .slice(start * repeat, (start + page) * repeat)
    .filter((_, i) => i % repeat === 0)
    .map((v, i) => {
      const j = i + start,
        cell = Math.floor(j / (d + 1)),
        local = j % (d + 1);
      if (indicator) return `<tr><td>${j}</td><td>${number(v[component])}</td></tr>`;
      const id = dg ? data.mesh.cells[cell][local] : j;
      const index = dg ? `<td>${cell} / ${local}</td>` : "";
      return `<tr><td>${id}</td>${index}${data.mesh.points[id].map((x) => `<td>${number(x)}</td>`).join("")}<td>${number(v[component])}</td></tr>`;
    })
    .join("");
  const columns = indicator
    ? "<th>Solver cell</th>"
    : `<th>Vertex</th>${dg ? "<th>Cell / local</th>" : ""}${names.map((k) => `<th>${k}</th>`).join("")}`;
  return `<div class="scroll"><table><thead><tr>${columns}<th>${label(data.fields[component])}</th></tr></thead><tbody>${rows}</tbody></table></div>
 <div class="row"><button id="prev" class="link" ${start === 0 ? "disabled" : ""}>Previous</button><small>${start + 1}–${Math.min(count, start + page)} of ${count}</small><button id="more" class="link" ${start + page >= count ? "disabled" : ""}>Next</button></div>`;
}

export function checkField(data, catalog) {
  // A downloaded JSON result is shown locally. Ignore its arbitrary metadata
  // and accept only the numeric arrays and known labels used by the viewer.
  const eq = catalog.byId.get(data.problem?.family);
  const { fields, method, mesh, times, values, sampling } = data;
  const list = (a, n) => Array.isArray(a) && a.length === n;
  const numbers = (a, n) => list(a, n) && a.every(Number.isFinite);
  const bounded = (a, n) => Array.isArray(a) && a.length && a.length <= n;
  const id = typeof method === "string" ? formulation(method) : "";
  const fem = eq && Object.hasOwn(eq.fem, id) ? eq.fem[id] : null;
  const lobatto = data.format === "scientific-solvers/field/3";
  const library = lobatto || data.format === "scientific-solvers/field/2";
  const vertexOnly = eq && !eq.basic && ["cg", "dg", "neural", "noem"].includes(method);
  const dg = library ? !["H1", "NURBS"].includes(fem?.family) : method === "dg";
  if (
    !eq ||
    (!library && data.format !== "scientific-solvers/field/1") ||
    (lobatto && (eq.dimension !== 1 || data.diagnostics?.degree < 2)) ||
    typeof method !== "string" ||
    method.includes("@") ||
    (library ? !fem : !vertexOnly || (data.diagnostics?.degree ?? 1) !== 1) ||
    (library &&
      (!Number.isInteger(data.diagnostics?.degree) ||
        data.diagnostics.degree < fem.min ||
        data.diagnostics.degree > (lobatto ? 2047 : fem.max) ||
        !Number.isInteger(data.subdivisions) ||
        ![1, 2, 4, 8, 16, 32].includes(data.subdivisions))) ||
    (!library && data.subdivisions != null) ||
    !catalog.meshes.includes(mesh?.kind) ||
    !list(fields, eq.fields.length) ||
    !eq.fields.every((name, i) => fields[i] === name) ||
    sampling !== (dg ? "dg" : "node") ||
    !bounded(times, 201) ||
    times[0] !== 0 ||
    !times.every((t, i) => Number.isFinite(t) && (!i || t > times[i - 1])) ||
    times.at(-1) !== data.problem.end
  )
    throw Error("Invalid saved field or time grid.");
  const { points, cells, bounds } = mesh;
  const d = eq.dimension;
  if (
    !list(bounds, d) ||
    !bounds.every((b) => numbers(b, 2) && b[1] > b[0] && Number.isFinite(b[1] - b[0])) ||
    !bounded(points, 50000) ||
    !bounded(cells, 80000) ||
    !points.every((p) => numbers(p, d) && p.every((x, j) => x >= bounds[j][0] && x <= bounds[j][1])) ||
    !cells.every(
      (c) =>
        list(c, d + 1) &&
        new Set(c).size === d + 1 &&
        c.every((i) => Number.isInteger(i) && i >= 0 && i < points.length),
    )
  )
    throw Error("Invalid mesh in the saved field.");
  const parentsCount = cells.length / (data.subdivisions ?? 1) ** d;
  const validIds = (ids, n, max) =>
    ids === undefined || (list(ids, n) && ids.every((id) => Number.isInteger(id) && id >= 0 && id < max));
  if (
    !Number.isInteger(parentsCount) ||
    !validIds(mesh.elements, parentsCount, parentsCount) ||
    !validIds(mesh.facets, cells.length, 1 << (d + 1))
  )
    throw Error("Invalid solver mesh in the saved field.");
  function checkValues(layer, size, expectedDegree) {
    const { fields, values } = layer;
    if (
      size * times.length * fields.length > 2000000 ||
      !list(values, times.length) ||
      !values.every((frame) => list(frame, size) && frame.every((v) => numbers(v, fields.length)))
    )
      throw Error("Invalid values in the saved field.");
    if (expectedDegree > 1 && layer.probe == null) throw Error("Missing polynomial data in the saved field.");
    if (layer.probe != null) {
      const { powers, degree, origins, gradients, samples, parents, nodes, weights } = layer.probe;
      if (lobatto) {
        if (
          !numbers(nodes, degree + 1) ||
          !numbers(weights, degree + 1) ||
          nodes[0] !== 0 ||
          nodes.at(-1) !== 1 ||
          !nodes.every((x, j) => !j || x > nodes[j - 1]) ||
          !weights.every((w, j) => Math.abs(w) > 0 && Math.abs(w) < 100 && (!j || w * weights[j - 1] < 0))
        )
          throw Error("Invalid Gauss–Lobatto interpolation data.");
      } else if (nodes !== undefined || weights !== undefined)
        throw Error("Unexpected line interpolation data.");
      if (
        !library ||
        parents !== undefined ||
        !Number.isInteger(degree) ||
        degree !== expectedDegree ||
        degree < 2 ||
        degree > (lobatto ? 2047 : 32) ||
        !bounded(powers, lobatto ? 2048 : 455) ||
        powers.length !==
          (d === 1
            ? degree + 1
            : d === 2
              ? ((degree + 1) * (degree + 2)) / 2
              : ((degree + 1) * (degree + 2) * (degree + 3)) / 6) ||
        parentsCount * powers.length * fields.length * times.length > 2000000 ||
        !powers.every(
          (a) =>
            list(a, d + 1) &&
            a.every((n) => Number.isInteger(n) && n >= 0) &&
            a.reduce((u, v) => u + v, 0) === degree,
        ) ||
        !list(origins, parentsCount) ||
        !origins.every((p) => numbers(p, d)) ||
        !list(gradients, parentsCount) ||
        !gradients.every((g) => list(g, d + 1) && g.every((p) => numbers(p, d))) ||
        !list(samples, times.length) ||
        !samples.every(
          (frame) =>
            list(frame, parentsCount) &&
            frame.every((c) => list(c, powers.length) && c.every((v) => numbers(v, fields.length))),
        )
      )
        throw Error("Invalid polynomial data in the saved field.");
    }
  }
  if (data.reference != null) {
    const validMode = (v) =>
      v &&
      (["uniform", "waves", "gaussian", "parabola", "sine"].includes(v.shape) ||
        (v.shape === "cole_hopf" &&
          eq.id === "burgers_1d" &&
          Number.isFinite(v.contrast) &&
          Math.abs(v.contrast) < 1)) &&
      Number.isFinite(v.scale) &&
      Number.isFinite(v.offset) &&
      numbers(v.frequency, d) &&
      numbers(v.origin, d) &&
      numbers(v.phase, d);
    if (
      !eq.basic ||
      !list(data.reference, times.length) ||
      !data.reference.every((frame) => list(frame, fields.length) && frame.every(validMode))
    )
      throw Error("Invalid reference profile in the saved result.");
  }
  const mixed = ["mixed", "hybrid", "q_mixed"].includes(method);
  const multiplier = catalog.fem_methods[id]?.requires_grid ? d : 1;
  const degree = library ? data.diagnostics.degree : 1;
  checkValues(data, dg ? cells.length * (d + 1) : points.length, (degree - Number(mixed)) * multiplier);
  if (data.auxiliary != null) {
    const aux = data.auxiliary;
    const names = mixed ? ["qx", "qy", "qz"].slice(0, d) : ["indicator"];
    if (
      !library ||
      (!mixed && method !== "dpg") ||
      times.length !== 1 ||
      aux.sampling !== (mixed ? "dg" : "cell") ||
      !list(aux.fields, names.length) ||
      !names.every((k, j) => k === aux.fields[j])
    )
      throw Error("Invalid auxiliary field in the saved result.");
    checkValues(aux, mixed ? cells.length * (d + 1) : cells.length, mixed ? degree * multiplier : 0);
  }
  return eq;
}
