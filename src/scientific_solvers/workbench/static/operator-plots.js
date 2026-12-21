import { describe, setMarkup, setText } from "./language.js";
import { byId as $, escapeText as safe, icon } from "./controls.js";
import { palette, diverging, paint, traceAt, number } from "./plot.js";
import { zoomBar, navigatorFor, fullView } from "./zoom.js";
import { link, menu, metricNames } from "./operator-forms.js";

export const colors = ["#2452df", "#048275", "#9252b5", "#cb591b"];
export function chart(root, series, x, caption, { best, log = false, unit = "Epoch" } = {}) {
  // Draw in actual CSS pixels so text and hit targets work on a narrow panel.
  const W = Math.max(215, Math.round(root.clientWidth)),
    H = 238,
    L = 64,
    R = W - 15,
    T = 18,
    B = H - 34;
  const valid = series.flatMap((s) => s.values.filter(Number.isFinite));
  if (!valid.length) {
    setMarkup(root, '<div class="op-chart-empty">No values available yet</div>');
    return;
  }
  log = log && valid.every((v) => v > 0);
  const transform = (v) => (log ? Math.log10(v) : v);
  let lo = transform(Math.min(...valid)),
    hi = transform(Math.max(...valid));
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.08;
  lo -= pad;
  hi += pad;
  if (!log && valid.every((v) => v >= 0)) lo = Math.max(0, lo);
  const n = x.length,
    px = (i) => L + ((R - L) * i) / Math.max(1, n - 1),
    py = (v) => B - ((B - T) * (transform(v) - lo)) / (hi - lo);
  const labels = [];
  for (let i = 0; i <= 4; i++) {
    const v = lo + ((hi - lo) * i) / 4,
      y = B - ((B - T) * i) / 4;
    labels.push(
      `<path d="M${L} ${y}H${R}" stroke="#e0e7f0"/><text x="${L - 8}" y="${y + 4}" text-anchor="end">${number(log ? 10 ** v : Number(v.toPrecision(3)))}</text>`,
    );
  }
  const k = Math.min(W < 400 ? 3 : 6, n - 1);
  for (let j = 0; j <= k; j++) {
    const i = Math.round((j * (n - 1)) / (k || 1));
    labels.push(
      `<text x="${px(i)}" y="${B + 21}" text-anchor="${i === n - 1 && i ? "end" : "middle"}">${number(x[i])}</text>`,
    );
  }
  const lines = series
    .map(({ values, color, dashed }) => {
      let started = false;
      const path = values
        .map((v, i) => {
          if (!Number.isFinite(v)) {
            started = false;
            return "";
          }
          const code = started ? "L" : "M";
          started = true;
          return code + px(i).toFixed(2) + " " + py(v).toFixed(2);
        })
        .join(" ");
      const points = values
        .map((v, i) =>
          (n <= 24 || i === n - 1 || i === best) && Number.isFinite(v)
            ? `<circle cx="${px(i)}" cy="${py(v)}" r="${i === best ? 4 : 2.7}" fill="${color}" stroke="white" stroke-width="1.1"/>`
            : "",
        )
        .join("");
      return `<path d="${path}" fill="none" stroke="${color}" stroke-width="2.3" stroke-linejoin="round" ${dashed ? 'stroke-dasharray="5 4"' : ""}/>${points}`;
    })
    .join("");
  const marker = Number.isInteger(best)
    ? `<path d="M${px(best)} ${T}V${B}" stroke="#048275" stroke-dasharray="4 4"/>
 <text text-anchor="${best > n / 2 ? "end" : "start"}" x="${px(best)}" y="12" fill="#04756a">Best · ${best}</text>`
    : "";
  setMarkup(
    root,
    `<div class="op-legend">${series.map((s) => `<span><i data-color="${colors.indexOf(s.color)}"></i>${safe(s.name)}</span>`).join("")}<small>${unit} · ${log ? "Log" : "Linear"}</small></div>
 <svg class="op-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${safe(caption)}">
 ${labels.join("")}${marker}${lines}<path id="opCursor" stroke="#63738d" stroke-dasharray="2 3"/></svg>
 <div class="op-cursor"><input type="range" min="0" max="${n - 1}" value="${n - 1}" aria-label="Inspect ${unit.toLowerCase()}"><output></output></div>`,
  );
  const svg = root.querySelector("svg"),
    slider = root.querySelector("input");
  function inspect(i) {
    root.querySelector("#opCursor").setAttribute("d", `M${px(i)} ${T}V${B}`);
    slider.value = i;
    setText(
      root.querySelector("output"),
      [unit + " " + number(x[i]), ...series.map((s) => s.name + " " + number(s.values[i]))].join("  ·  "),
    );
  }
  slider.oninput = () => inspect(+slider.value);
  svg.onpointermove = svg.onpointerdown = (e) => {
    const pos = ((e.clientX - svg.getBoundingClientRect().left) * W) / svg.clientWidth;
    inspect(Math.min(n - 1, Math.max(0, Math.round(((pos - L) / (R - L)) * (n - 1)))));
  };
  inspect(n - 1);
}

export function learning(root, run, chartMode = "loss", log = false, parent = null) {
  const labels = {
    rate: "Learning rate",
    gradient: "Peak gradient norm",
    training: "Training",
    validation: "Validation",
  };
  const keys = chartMode === "loss" ? ["training", "validation"] : [chartMode];
  const series = keys.map((k, i) => ({
    name: labels[k],
    color: colors[i],
    values: run.history.map((r) => r[k]),
  }));
  if (parent && chartMode === "loss")
    series.push({
      name: "Parent validation",
      color: colors[2],
      values: parent.history.map((r) => r.validation),
      dashed: true,
    });
  const x = Array.from({ length: Math.max(...series.map((s) => s.values.length)) }, (_, i) => i);
  chart(root, series, x, "Training history", {
    best: chartMode === "loss" ? run.best_epoch : undefined,
    log,
  });
}

export function deviations(root, report, field, metric, prior = null) {
  const series = [];
  function lines(r, baseline) {
    for (const [name, v] of Object.entries(r.distributions)) {
      const ood = name.endsWith("ood");
      series.push({
        name: (baseline ? "Baseline " : "") + (ood ? "OOD" : "ID"),
        color: baseline ? colors[ood ? 2 : 1] : colors[ood ? 3 : 0],
        dashed: baseline,
        values: v.by_time.map((t) => t.fields[field][metric]),
      });
    }
  }
  lines(report, false);
  if (prior?.metrics.includes(metric)) lines(prior, true);
  chart(
    root,
    series,
    Object.values(report.distributions)[0].by_time.map((t) => t.time),
    metricNames[metric],
    { unit: "Time" },
  );
}

const gradient = (colors) =>
  `linear-gradient(to right,${colors.map((c) => `rgb(${c.join(",")})`).join(",")})`;
const map = (title, i) =>
  `<div class="op-map"><b>${title}</b><div><canvas aria-label="${title}" data-plot="${i}"></canvas></div><div class="op-extents"></div></div>`;
function extent(a) {
  let lo = Infinity,
    hi = -Infinity;
  for (const v of a) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  return [lo, hi];
}
export function prediction(root, data, url) {
  const { mesh, values, times, fields, truth } = data,
    d = mesh.bounds.length;
  const one = d === 1,
    overlay = one && truth;
  const display = overlay
    ? map("Prediction and reference", 0) + map("Signed error", 1)
    : map("Prediction", 0) + (truth ? map("Reference", 1) + map("Signed error", 2) : "");
  setMarkup(
    root,
    `<div class="op-row"><div class="op-inline"><select id="opComponent" aria-label="Field component">${fields.map((f, i) => `<option value="${i}">${safe(f)}</option>`).join("")}</select>
 ${d === 3 ? `<select id="opAxis" aria-label="Slice axis">${menu({ 0: "X slice", 1: "Y slice", 2: "Z slice" }, 2)}</select><input id="opSlice" type="range" min="0" max="100" value="50" aria-label="Slice position">` : ""}
 <label><input id="opMesh" type="checkbox"> Mesh</label></div>
 <div class="op-inline">${link(url + ".npz", "NPZ")}${link(url + ".csv", "CSV")}</div></div>
 ${overlay ? '<div class="op-legend"><span><i data-color="0"></i>Prediction</span><span><i data-color="1"></i>Reference</span></div>' : ""}
 <div class="op-maps">${display}</div>${zoomBar(!!truth, one, "opZoom")}
 <div id="opProbe" class="op-probe"></div>
 ${times.length > 1 ? `<div class="op-time"><button id="opPlay" class="plain" aria-label="Play frames">${icon("play")}</button><input id="opFrame" aria-label="Frame" type="range" min="0" max="${times.length - 1}" value="${times.length - 1}"><output id="opTime"></output></div>` : ""}
 <details class="op-details" id="opValues"><summary>Vertex values</summary><div class="op-inline"><label>First vertex <input type="number" value="0" step="1" min="0" max="${mesh.points.length - 1}" id="opIndex"></label><small>${mesh.points.length} vertices</small></div>
 <div id="opTable" class="op-scroll"></div></details>`,
  );
  const zoom = fullView(),
    canvases = [...root.querySelectorAll("canvas")];
  let plots = [],
    modes = [],
    timer,
    raf,
    pinned = false,
    hit = null;
  const nav = navigatorFor(root, zoom, schedule, "opZoom");
  function schedule() {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(draw);
  }
  function read() {
    const text = $("opProbe");
    if (!hit) {
      setText(text, "Move over a field for values. Click to pin a point.");
      return;
    }
    const vals = modes.map((v) => traceAt(mesh, v.traces, hit));
    setText(
      text,
      [
        pinned ? "Pinned" : null,
        "(" + hit.coordinates.map(number).join(", ") + ")",
        "Prediction " + number(vals[0]),
        ...(truth ? ["Reference " + number(vals[1]), "Error " + number(vals[2])] : []),
      ]
        .filter(Boolean)
        .join(" · "),
    );
  }
  function table() {
    if (!$("opValues").open) return;
    const start = Math.min(mesh.points.length - 1, Math.max(0, Math.trunc(+$("opIndex").value)));
    setMarkup(
      $("opTable"),
      `<table><thead><tr><th>Vertex</th><th>Coordinates</th><th>Prediction</th>${truth ? "<th>Reference</th><th>Error</th>" : ""}</tr></thead>
  <tbody>${mesh.points
    .slice(start, start + 12)
    .map(
      (point, i) =>
        `<tr><td>${i + start}</td><td>${point.map(number).join(", ")}</td>${modes.map((v) => `<td>${number(v.values[i + start])}</td>`).join("")}</tr>`,
    )
    .join("")}</tbody></table>`,
    );
  }
  function draw() {
    if (!root.isConnected || !canvases[0].clientWidth) return;
    const t = Number($("opFrame")?.value ?? 0),
      c = +$("opComponent").value;
    const p = values[t].map((row) => row[c]),
      r = truth?.[t].map((row) => row[c]);
    const series = r ? [p, r, p.map((v, i) => v - r[i])] : [p];
    const [lo, hi] = extent(r ? [...p, ...r] : p);
    modes = series.map((values, i) => {
      const [a, b] = extent(values),
        k = Math.max(Math.abs(a), Math.abs(b));
      return {
        values,
        traces: mesh.cells.flatMap((ids) => ids.map((v) => values[v])),
        range: i === 2 ? [-k, k] : [lo, hi],
      };
    });
    plots = canvases.map((canvas, i) => {
      const index = overlay && i === 1 ? 2 : i;
      const m = modes[index],
        range = m.range,
        delta = index === 2;
      const opts = {
        component: 0,
        axis: Number($("opAxis")?.value ?? 2),
        position: Number($("opSlice")?.value ?? 50) / 100,
        mesh: $("opMesh").checked,
        range,
        zoom,
        delta,
        colors: delta ? diverging : palette,
      };
      if (one)
        opts.series =
          overlay && !i
            ? [
                { values: m.traces, color: colors[0] },
                { values: modes[1].traces, color: colors[1], dash: [6, 3] },
              ]
            : [{ values: m.traces, color: delta ? colors[3] : colors[0] }];
      const rendered = paint(canvas, { mesh, values: m.values.map((v) => [v]), sampling: "node" }, opts);
      setMarkup(
        canvas.parentElement.nextElementSibling,
        one ? "" : `<span>${number(range[0])}</span><i></i><span>${number(range[1])}</span>`,
      );
      if (!one)
        canvas.parentElement.nextElementSibling.querySelector("i").style.background = gradient(opts.colors);
      return rendered;
    });
    if ($("opTime")) setText($("opTime"), `t = ${number(times[t])}  ·  ${t + 1}/${times.length}`);
    read();
    table();
  }
  canvases.forEach((canvas, i) => {
    const pick = (x, y) => {
      hit = plots[i]?.pick(x, y);
      if (!hit) pinned = false;
      read();
    };
    nav.attach(canvas, () => plots[i], {
      hover: (x, y) => {
        if (!pinned) pick(x, y);
      },
      pin: (x, y) => {
        pinned = !pinned;
        pick(x, y);
      },
      leave: () => {
        if (!pinned) {
          hit = null;
          read();
        }
      },
    });
  });
  for (const id of ["opFrame", "opComponent", "opMesh", "opSlice", "opAxis"]) {
    if ($(id))
      $(id).oninput = () => {
        if (id === "opAxis" || id === "opSlice") {
          hit = null;
          pinned = false;
        }
        schedule();
      };
  }
  $("opValues").ontoggle = table;
  $("opIndex").oninput = table;
  if ($("opPlay"))
    $("opPlay").onclick = () => {
      if (timer) {
        clearInterval(timer);
        timer = null;
      } else
        timer = setInterval(() => {
          $("opFrame").value = (+$("opFrame").value + 1) % times.length;
          schedule();
        }, 275);
      $("opPlay").innerHTML = icon(timer ? "pause" : "play");
      describe($("opPlay"), "aria-label", timer ? "Pause frames" : "Play frames");
    };
  const resize = new ResizeObserver(schedule);
  resize.observe(canvases[0]);
  draw();
  return () => {
    clearInterval(timer);
    cancelAnimationFrame(raf);
    resize.disconnect();
  };
}
