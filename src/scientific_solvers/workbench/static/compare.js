import { describe, inlineLabel, setMarkup, setText } from "./language.js";
// Native scalar traces on a shared display mesh. No new solve or label read.
import { byId as $, escapeText as safe, icon, label, options, saveFile } from "./controls.js";
import { modes as methodLabels, seriesName, seriesStyles } from "./methods.js";
import { paint, number, palette, nativeValue, parentCell, diverging, traceAt, exactValue } from "./plot.js";

import { fullView, navigatorFor, zoomBar } from "./zoom.js";
let styles, modes;
const swatch = (m) =>
  `<svg aria-hidden="true" width="26" height="10"><path d="M0 5H26" stroke="${styles[m].color}" stroke-width="2.6" stroke-dasharray="${styles[m].dash.join(" ") || "none"}"/></svg>`;
const runtime = (s) => (s < 0.001 ? "< 1 ms" : s < 1 ? Math.round(s * 1000) + " ms" : s.toFixed(2) + " s");

function fieldRange(series, delta, interior) {
  let [lo, hi] = interior ?? [Infinity, -Infinity];
  for (const entry of series)
    for (const v of entry.values) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
  const span = Math.max(Math.abs(lo), Math.abs(hi));
  return delta ? [-span, span] : [lo, hi];
}

function seriesFor(payload, state, meta) {
  const { mesh, methods } = meta;
  if (state.baseline === "analytic" && !payload.exact) {
    const mode = meta.reference[payload.frame][meta.fields.indexOf(payload.field)];
    const nodes = mesh.points.map((x) => exactValue(mode, x));
    payload.exact = mesh.cells.flatMap((cell) => cell.map((i) => nodes[i]));
  }
  const ref = state.baseline === "analytic" ? payload.exact : payload.values[state.baseline];
  return methods
    .filter((m) => !state.delta || m !== state.baseline)
    .map((method) => {
      const v = payload.values[method];
      const values = state.delta ? v.map((x, i) => x - ref[i]) : v;
      return { method, values, ...styles[method] };
    });
}

function statsRows(payload, state, records) {
  const k = state.baseline,
    scale = k === "analytic" ? payload.reference_l2 : payload.l2[k];
  return records.map((r) => {
    const m = r.method,
      gap = k === "analytic" ? payload.errors[m] : payload.distances[m][k];
    return {
      method: m,
      degree: r.diagnostics.degree ?? null,
      steps: r.diagnostics.steps,
      seconds: r.seconds,
      dofs: r.diagnostics.spatial_dofs,
      norm: payload.l2[m],
      ...(payload.analytic
        ? { analytic_l2: payload.errors?.[m] ?? r.analytic?.[payload.field]?.l2 ?? null }
        : {}),
      gap,
      relative: scale ? gap / scale : null,
    };
  });
}

const metric = (name) => `data-metric="${name}" data-heading="${name}"`;

function table(payload, state, records) {
  const rows = statsRows(payload, state, records);
  const error = state.baseline === "analytic",
    column = payload.analytic && !error;
  return `<table aria-label="Method summary"><thead><tr><th>Method</th><th>Run time</th><th>Steps</th><th>Spatial DOFs</th><th>Field L²</th>${column ? "<th>L² error</th>" : ""}<th>${error ? "L² error" : "L² difference"}</th><th>${error ? "Relative error" : "Relative L²"}</th><th>Result</th></tr></thead><tbody>
  ${rows
    .map(
      (r) => `<tr><td><span class="series-name">${swatch(r.method)}${modes[r.method]}</span></td>
   <td ${metric("Run time")}>${safe(runtime(r.seconds))}</td><td ${metric("Steps")}>${r.steps ? r.steps.toLocaleString("en") : "—"}</td><td ${metric("Spatial DOFs")}>${r.dofs.toLocaleString("en")}</td>
   <td ${metric("Field L²")}>${number(r.norm)}</td>${column ? `<td ${metric("L² error")}>${number(r.analytic_l2)}</td>` : ""}${r.method === state.baseline ? '<td colspan="2"><span class="base-tag">Baseline</span></td>' : `<td ${metric(error ? "L² error" : "L² difference")}>${number(r.gap)}</td><td ${metric(error ? "Relative error" : "Relative L²")}>${number(r.relative)}</td>`}
   <td><button class="link inspect-method" data-inspect="${r.method}" aria-label="Inspect ${modes[r.method]}">Inspect ${icon("right")}</button></td></tr>`,
    )
    .join("")}</tbody></table>`;
}

function downloadTable(name, payload, state, records, caseIndex, { problem, sweep }) {
  const rows = statsRows(payload, state, records);
  const keys = Object.keys(rows[0]);
  const csv =
    [
      ["family", "case", "parameter", "parameter_value", "frame", "time", "field", "baseline", ...keys],
      ...rows.map((r) => [
        problem.family,
        caseIndex + 1,
        sweep?.parameter ?? "",
        sweep?.values[caseIndex] ?? "",
        payload.frame,
        payload.time,
        payload.field,
        state.baseline,
        ...keys.map((k) => r[k] ?? ""),
      ]),
    ]
      .map((row) => row.join(","))
      .join("\r\n") + "\r\n";
  saveFile(name + ".csv", csv, "text/csv;charset=utf-8");
}

function drawPanel(canvas, mesh, layers, config) {
  if (mesh.boxes?.methods.includes(layers[0].method)) mesh = { ...mesh, facets: mesh.boxes.facets };
  return paint(
    canvas,
    { mesh, sampling: "trace", values: layers[0].values },
    {
      ...config,
      series: mesh.bounds.length === 1 ? layers : null,
      sample: layers[0].sample,
      colors: config.delta ? diverging : palette,
    },
  );
}

function flatRange([lo, hi]) {
  return hi - lo <= 64 * Number.EPSILON * Math.max(Math.abs(hi), Math.abs(lo));
}
function midpoint(colors) {
  return `rgb(${colors[(colors.length - 1) / 2]})`;
}

function heatKey(ctx, x, y, width, config) {
  const scale = ctx.createLinearGradient(x, 0, x + width, 0);
  const colors = config.delta ? diverging : palette;
  colors.forEach((v, i) => scale.addColorStop(i / (colors.length - 1), `rgb(${v})`));
  ctx.fillStyle = flatRange(config.range) ? midpoint(colors) : scale;
  ctx.fillRect(x, y, width, 10);
  ctx.fillStyle = "#40536d";
  ctx.textAlign = "right";
  ctx.fillText(number(config.range[0]), x - 12, y + 11);
  ctx.textAlign = "left";
  ctx.fillText(number(config.range[1]), x + width + 12, y + 11);
}

// Draw the figure at a fixed size even when the workbench is on a phone.
function downloadFigure(name, title, subtitle, mesh, layers, config) {
  const line = mesh.bounds.length === 1;
  const cols = line || layers.length === 1 ? 1 : layers.length === 4 ? 2 : layers.length;
  const W = line ? 1000 : cols === 1 ? 720 : cols === 2 ? 1000 : 1140;
  const tile = W / cols,
    height = line ? 390 : Math.min(tile, 420);
  const rows = line ? 1 : Math.ceil(layers.length / cols);
  const output = document.createElement("canvas");
  output.width = W * 2;
  output.height = (106 + rows * (height + 50) + (line ? 8 : 60)) * 2;
  const ctx = output.getContext("2d");
  ctx.scale(2, 2);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, W, output.height / 2);
  ctx.fillStyle = "#17243c";
  ctx.font = "600 23px system-ui, sans-serif";
  ctx.fillText(inlineLabel(title), 25, 40, W - 50);
  ctx.font = "14px system-ui, sans-serif";
  ctx.fillStyle = "#40536d";
  ctx.fillText(inlineLabel(subtitle), 25, 70, W - 50);
  const groups = line ? [layers] : layers.map((v) => [v]);
  groups.forEach((list, k) => {
    const x = (k % cols) * tile + 14,
      y = 100 + Math.floor(k / cols) * (height + 50);
    ctx.font = "600 15px system-ui, sans-serif";
    ctx.textAlign = "left";
    list.forEach((item, j) => {
      const u = x + 15 + j * ((tile - 40) / list.length);
      ctx.beginPath();
      ctx.setLineDash(item.dash);
      ctx.lineWidth = 3;
      ctx.moveTo(u, y + 4);
      ctx.lineTo(u + 29, y + 4);
      ctx.strokeStyle = item.color;
      ctx.stroke();
      ctx.fillStyle = "#17243c";
      ctx.fillText(inlineLabel(modes[item.method]), u + 37, y + 9, (tile - 40) / list.length - 45);
    });
    const pane = document.createElement("canvas");
    drawPanel(pane, mesh, list, { ...config, width: tile - 28, height, ratio: 2 });
    ctx.drawImage(pane, x, y + 22, tile - 28, height);
  });
  if (!line) heatKey(ctx, W * 0.29, output.height / 2 - 45, W * 0.42, config);
  const a = document.createElement("a");
  a.download = name + ".png";
  a.href = output.toDataURL("image/png");
  a.click();
}

function controls(meta, state) {
  const d = meta.mesh.bounds.length;
  return `<div class="compare-tools">
    <div class="choices compare-mode" role="group" aria-label="Chart view">
     <button id="fieldsView">Fields</button><button id="deltaView">Differences</button>${meta.reference ? '<button id="errorView">Error</button>' : ""}
    </div>
    <label class="inline">Field<select id="component">${options(meta.fields, meta.fields[state.component], label)}</select></label>
    <label class="inline">Baseline<select id="baseline">${options(meta.reference ? [...meta.methods, "analytic"] : meta.methods, state.baseline, (k) => modes[k])}</select></label>
    <div class="buttons"><button class="plain" id="wire" title="Toggle the common mesh" aria-label="Show common mesh">${icon("grid")}</button>
    <button class="secondary" id="saveFigure" disabled>${icon("image")}Save figure</button></div>
  </div>
  ${
    d === 3
      ? `<div class="slider cut-controls"><select id="axis" aria-label="Section normal">${options(["x", "y", "z"], "xyz"[state.axis], (v) => v + " cut")}</select>
   <input id="position" aria-label="Slice position" type="range" min="0" max="1000" value="${state.position * 1000}"><output id="sliceValue"></output></div>`
      : ""
  }
  <div class="chart-context"><span id="viewLabel"></span><span id="plotStatus" role="status"></span>${zoomBar(d > 1, d === 1)}</div>
  <div id="charts"></div>
  ${d > 1 ? '<div class="legend compare-scale"><span id="lo"></span><i></i><span id="hi"></span></div>' : ""}
  <div class="compare-probe" id="probe"></div>
  ${
    meta.times.length > 1
      ? `<div class="slider" id="movie">
  <button class="plain" id="play" aria-label="Play or pause frames">${icon("play")}</button>
  <input id="frame" aria-label="Saved frame" type="range" min="0" max="${meta.times.length - 1}" value="${state.frame}"><output id="time"></output></div>`
      : ""
  }
  `;
}

function configureChart(meta, state, canvasList) {
  const d = meta.mesh.bounds.length;
  const charts = $("charts");
  charts.className = d === 1 ? "line-charts" : "field-charts";
  const active = meta.methods.filter((m) => !state.delta || m !== state.baseline);
  const groups = d === 1 ? [active] : active.map((m) => [m]);
  const signature = JSON.stringify(groups);
  if (charts.dataset.groups === signature) return;
  charts.dataset.groups = signature;
  charts.dataset.count = groups.length;
  setMarkup(
    charts,
    groups
      .map(
        (list) => `<div class="chart-tile">
   <div class="series-key">${list.map((k) => `<span class="series-name">${swatch(k)}${modes[k]}</span>`).join("")}</div>
   <div class="pane"><canvas role="img" aria-label="${list.map((k) => modes[k]).join(", ")}"></canvas><i class="cross" hidden></i></div></div>`,
      )
      .join(""),
  );
  canvasList.splice(0, canvasList.length, ...charts.querySelectorAll("canvas"));
}

export function compareView({ root, meta, records, state, caseIndex, job, title, load, inspect }) {
  const mesh = meta.mesh,
    d = mesh.bounds.length,
    count = meta.times.length;
  styles = seriesStyles(job.methods);
  modes = Object.create(methodLabels);
  for (const r of records) modes[r.method] = seriesName(r.method, r.diagnostics.degree);
  const { sweep, problem } = job.request;
  state.frame ??= count - 1;
  state.component ??= 0;
  state.axis ??= 2;
  state.position ??= 0.5;
  state.delta ??= false;
  state.mesh ??= false;
  state.zoom ??= fullView();
  if (!meta.methods.includes(state.baseline) && !(meta.reference && state.baseline === "analytic"))
    state.baseline = meta.methods.includes("cg") ? "cg" : meta.methods[0];
  const sweepLabel = sweep ? `${label(sweep.parameter)} = ${number(sweep.values[caseIndex])}` : "";
  setMarkup(
    root,
    `<div class="card comparison-card">${controls(meta, state)}</div>
  <div class="card scores"><div class="row"><h2>Method summary</h2>
  <button class="link" id="saveMetrics" disabled>${icon("download")}Save CSV</button></div>
  <div class="scroll" id="scores"></div>
  <p class="hint" id="meaning"></p>
  <p class="hint">${meta.methods.includes("noem") ? "NOEM adds private vertices. The chart uses the refined mesh for all fields. " : ""}${meta.methods.includes("dg") ? "DG traces are kept separate. " : ""}${meta.native ? `Plots start with ${meta.subdivisions} interval${meta.subdivisions === 1 ? "" : "s"} per edge. Zoom resamples polynomial fields. Broken traces stay separate. ` : ""}Run times overlap and depend on resource sharing. Inspect a result for the original mesh, field values and downloads.</p>
  </div>`,
  );
  const chart = $("charts"),
    status = $("plotStatus"),
    nodes = [],
    cache = new Map();
  let payload,
    layers,
    plots,
    config,
    raf,
    timer,
    controller,
    disposed = false,
    playing = false,
    probe,
    pinned = false;
  const navigation = navigatorFor(root, state.zoom, schedule);
  const keyName = () =>
    `${problem.family}-case-${caseIndex + 1}-${payload.field}-frame-${payload.frame}-${state.delta ? "delta-" + state.baseline : "comparison"}`;
  function showPoint() {
    const node = $("probe");
    const reset = () => {
      for (const canvas of nodes) canvas.nextElementSibling.hidden = true;
      setText(node, "Move over a plot to compare values. Click to pin.");
    };
    if (!probe || !plots) {
      reset();
      return;
    }
    // Keep a physical location when the layout, axis labels or slice change.
    const hit = plots[0].pick(...plots[0].project(probe));
    if (!hit) {
      reset();
      return;
    }
    nodes.forEach((canvas, i) => {
      const cursor = canvas.nextElementSibling;
      const [x, y] = plots[i].project(probe);
      cursor.hidden = false;
      cursor.style.left = x + "px";
      cursor.style.top = y + "px";
    });
    const coords = hit.coordinates.map((u, k) => "xyz"[k] + " = " + number(u)).join(", ");
    const values = layers.map((layer) => {
      const v = layer.sample ? layer.sample(hit) : traceAt(mesh, layer.values, hit);
      return `<span class="probe-value">${swatch(layer.method)}${modes[layer.method]} <b>${number(v)}</b></span>`;
    });
    if (meta.reference) {
      const mode = meta.reference[payload.frame][meta.fields.indexOf(payload.field)];
      values.push(
        `<span class="probe-value">Analytic <b>${number(exactValue(mode, hit.coordinates))}</b></span>`,
      );
    }
    const cell = parentCell(hit, meta.subdivisions);
    const location = mesh.boxes ? `sampling cell ${cell} · box ${mesh.boxes.elements[cell]}` : `cell ${cell}`;
    setMarkup(node, `<span>${pinned ? "Pinned · " : ""}${coords} · ${location}</span>${values.join("")}`);
  }
  function bindProbe(canvas) {
    const plot = () => plots[nodes.indexOf(canvas)];
    const read = (x, y) => {
      probe = plot().pick(x, y)?.coordinates;
      if (!probe) pinned = false;
      showPoint();
    };
    navigation.attach(canvas, plot, {
      hover(x, y) {
        if (!pinned) read(x, y);
      },
      pin(x, y) {
        pinned = !pinned;
        read(x, y);
      },
      leave() {
        if (!pinned) {
          probe = null;
          showPoint();
        }
      },
    });
  }
  function draw() {
    if (!payload || disposed) return;
    const error = state.baseline === "analytic";
    layers = seriesFor(payload, state, meta);
    if (meta.native) {
      const value = (m, hit) =>
        m === "analytic"
          ? exactValue(meta.reference[payload.frame][meta.fields.indexOf(payload.field)], hit.coordinates)
          : meta.probes?.[m]
            ? nativeValue(meta.probes[m], payload.samples[m], hit, meta.subdivisions)
            : traceAt(mesh, payload.values[m], hit);
      for (const row of layers)
        if (error || meta.probes?.[row.method] || (state.delta && meta.probes?.[state.baseline]))
          row.sample = (hit) => value(row.method, hit) - (state.delta ? value(state.baseline, hit) : 0);
    }
    const range = fieldRange(layers, state.delta, payload.ranges?.[state.delta ? state.baseline : "fields"]);
    config = {
      component: 0,
      axis: state.axis,
      position: state.position,
      range,
      mesh: state.mesh,
      zoom: state.zoom,
      delta: state.delta,
    };
    configureChart(meta, state, nodes);
    plots = nodes.map((canvas, i) => {
      bindProbe(canvas);
      const group = d === 1 ? layers : [layers[i]];
      describe(
        canvas,
        "aria-label",
        group.map((r) => modes[r.method]).join(", ") +
          " · " +
          label(payload.field) +
          (state.delta ? " minus " + modes[state.baseline] : ""),
      );
      return drawPanel(canvas, mesh, group, config);
    });
    if (d === 3) $("sliceValue").value = number(plots[0].cut);
    $("wire").setAttribute("aria-pressed", state.mesh);
    if (d > 1) {
      $("lo").textContent = number(range[0]);
      $("hi").textContent = number(range[1]);
      const scale = root.querySelector(".compare-scale");
      scale.classList.toggle("signed", state.delta);
      scale.classList.toggle("flat", flatRange(range));
      scale.style.setProperty("--mid", midpoint(state.delta ? diverging : palette));
    }
    $("fieldsView").setAttribute("aria-pressed", !state.delta);
    $("deltaView").setAttribute("aria-pressed", state.delta && !error);
    $("errorView")?.setAttribute("aria-pressed", error);
    $("baseline").value = state.baseline;
    const field = label(payload.field);
    const heading = state.delta
      ? `${field} · Method − ${modes[state.baseline]}`
      : `${field} · Shared ${d === 1 ? "axes" : "color scale"}`;
    setText($("viewLabel"), heading);
    if (count > 1) {
      if (payload.frame === state.frame) $("frame").value = payload.frame;
      $("time").value = "t = " + number(payload.time);
    }
    setMarkup($("scores"), table(payload, state, records));
    root
      .querySelectorAll("[data-inspect]")
      .forEach(
        (b) => (b.onclick = () => inspect(records.find((r) => r.method === b.dataset.inspect).completed)),
      );
    const scale = error ? payload.reference_l2 : payload.l2[state.baseline];
    setText(
      $("meaning"),
      `${records.length} methods · ${runtime(job.seconds)} total job time. Spatial L² differences ${meta.native ? "integrate the native fields over" : "use"} the full domain at ${count === 1 ? "steady state" : "t = " + number(payload.time)}. ${error ? "Signed errors show each method minus the analytic solution." : modes[state.baseline] + " is the selected baseline."} ${payload.analytic ? "L² error compares each method to the analytic solution by quadrature." : "Agreement does not establish accuracy."}${scale === 0 ? " Relative differences are undefined for a zero baseline." : ""}`,
    );
    const subtitle = [
      sweepLabel,
      count > 1 ? "t = " + number(payload.time) : "Steady state",
      d === 3 ? "xyz"[state.axis] + " = " + number(plots[0].cut) : "",
      state.delta ? "Method − " + modes[state.baseline] : "Fields",
      d > 1 ? "Shared color scale" : "",
      state.zoom.k > 1
        ? Math.round(state.zoom.k * 100) + (d === 1 && state.zoom.fitY ? "% x · Fit Y" : "% view")
        : "",
    ]
      .filter(Boolean)
      .join("   ·   ");
    $("saveFigure").onclick = () =>
      downloadFigure(keyName(), title + "  ·  " + field, subtitle, mesh, layers, config);
    $("saveMetrics").onclick = () =>
      downloadTable(keyName(), payload, state, records, caseIndex, job.request);
    showPoint();
    chart.dataset.frame = payload.frame;
    chart.dataset.field = payload.field;
  }
  function schedule() {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(draw);
  }
  function pause() {
    playing = false;
    clearTimeout(timer);
    if ($("play")) $("play").innerHTML = icon("play");
  }
  function busy(value) {
    chart.setAttribute("aria-busy", value);
    $("saveFigure").disabled = $("saveMetrics").disabled = value;
    setText(status, value ? "Loading frame…" : "");
  }
  async function display() {
    const { frame, component } = state,
      key = frame + "-" + component;
    controller?.abort();
    controller = new AbortController();
    const signal = controller.signal;
    if (!cache.has(key)) busy(true);
    try {
      const data = cache.get(key) ?? (await load(frame, component, signal));
      if (disposed || signal.aborted) return;
      if (data.frame !== frame || data.field !== meta.fields[component] || data.time !== meta.times[frame])
        throw Error("Inconsistent comparison frame.");
      cache.set(key, data);
      const size = meta.methods.length * mesh.cells.length * (d + 1);
      while (cache.size > 1 && cache.size * size > 2000000) cache.delete(cache.keys().next().value);
      payload = {
        ...data,
        analytic: !!data.errors || (data.frame === count - 1 && records.some((r) => r.analytic)),
      };
      draw();
      busy(false);
      if (playing) {
        if (frame === count - 1) pause();
        else
          timer = setTimeout(() => {
            state.frame++;
            display();
          }, 220);
      }
    } catch (e) {
      if (disposed || signal.aborted) return;
      pause();
      busy(true);
      setMarkup(status, 'Frame unavailable. <button class="link" id="retryFrame">Retry</button>');
      describe(status, "title", e.message);
      $("retryFrame").onclick = display;
    }
  }
  function setMode(delta, baseline) {
    state.delta = delta;
    if (state.baseline !== "analytic") state.methodBaseline = state.baseline;
    state.baseline =
      baseline ?? (meta.methods.includes(state.methodBaseline) ? state.methodBaseline : meta.methods[0]);
    draw();
  }
  $("fieldsView").onclick = () => setMode(false);
  $("deltaView").onclick = () => setMode(true);
  if ($("errorView")) $("errorView").onclick = () => setMode(true, "analytic");
  $("baseline").onchange = (e) => setMode(state.delta || e.target.value === "analytic", e.target.value);
  $("component").disabled = meta.fields.length === 1;
  $("component").onchange = (e) => {
    pause();
    state.component = e.target.selectedIndex;
    display();
  };
  $("wire").onclick = () => {
    state.mesh = !state.mesh;
    schedule();
  };
  if (d === 3) {
    $("axis").onchange = (e) => {
      state.axis = e.target.selectedIndex;
      probe = null;
      pinned = false;
      schedule();
    };
    $("position").oninput = (e) => {
      state.position = e.target.value / 1000;
      schedule();
    };
  }
  if (count > 1) {
    $("frame").oninput = (e) => {
      pause();
      state.frame = Number(e.target.value);
      display();
    };
    $("play").onclick = () => {
      if (playing) {
        pause();
        return;
      }
      playing = true;
      $("play").innerHTML = icon("pause");
      state.frame = (state.frame + 1) % count;
      display();
    };
  }
  const observer = new ResizeObserver(schedule);
  observer.observe(chart);
  display();
  return {
    dispose() {
      disposed = true;
      controller?.abort();
      observer.disconnect();
      cancelAnimationFrame(raf);
      cache.clear();
      pause();
    },
  };
}
