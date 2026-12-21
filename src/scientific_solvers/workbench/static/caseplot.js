import { inlineLabel, onDisplayChange, originalAttribute, setMarkup, setText } from "./language.js";
// Ordered groups keep independent queries discrete. Preserve missing scores and zeroes.
import { byId as $, escapeText as safe, icon, label, saveFile } from "./controls.js";
import { seriesName, seriesStyles } from "./methods.js";
import { number } from "./plot.js";

const caption = (job, elapsed) => {
  if (elapsed) return "Participant solve time · seconds";
  const protocol = job.benchmark;
  const metric = protocol.metric === "l2" ? "Absolute L²" : "Relative L²";
  return metric + (protocol.reference === "cg" ? " gap from CG · P1" : " analytic error");
};

function plot(job, index, elapsed, containerWidth, log, interactive = true) {
  const { methods, case_details: cases } = job;
  const rows = cases.map((c, i) => {
    const id = c.parameter
      ? label(c.parameter) + " = " + number(c.value)
      : c.sample == null
        ? "Seed " + c.seed
        : "Sample " + c.sample;
    const points = methods.map((key) => {
      const result = job.results.find((r) => r.method === key && r.case === i);
      return elapsed ? result?.seconds : result?.score?.value;
    });
    return { id, points };
  });
  const keys = methods.map((k) => {
    const row = job.results.find((r) => r.method === k);
    return seriesName(k, row?.diagnostics.degree);
  });
  const styles = seriesStyles(methods);
  const left = 76;
  // Measure the localized title and series names at the plot's font size.
  const ctx = document.createElement("canvas").getContext("2d");
  ctx.font = "600 12px system-ui, sans-serif";
  const measure = (text) => Math.ceil(ctx.measureText(text).width);
  const limit = elapsed ? null : job.benchmark.limit;
  const headings = [caption(job, elapsed)];
  if (log) headings.push("Log scale");
  if (limit != null) headings.push("Target ≤ " + number(limit));
  const title = headings.map(inlineLabel).join(" · ");
  const items = keys.map((name) => 35 + measure(inlineLabel(name)));
  const slotWidth = Math.max(90, ...rows.map((row) => measure(inlineLabel(row.id)) + 16));
  const width = Math.max(
    containerWidth,
    log ? 408 : 328,
    left + cases.length * slotWidth + 10,
    left + Math.max(...items),
    measure(title) + 30,
  );
  const pitch = (width - left - 10) / cases.length;
  const step = Math.min(28, (pitch - 16) / methods.length);
  const top = 36,
    bottom = 175;
  const values = rows.flatMap((row) => row.points).filter(Number.isFinite);
  const peak = Math.max(0, ...values);
  // Logarithmic bars start one decade below the smallest positive measurement.
  // Zeroes and missing entries are represented separately.
  const lo = log ? Math.floor(Math.log10(Math.min(...values.filter((v) => v > 0)))) - 1 : 0;
  const hi = log ? Math.ceil(Math.log10(peak)) : peak || 1;
  const position = (v) => bottom - (bottom - top) * ((v - lo) / (hi - lo));
  const y = (v) => position(log ? Math.log10(v) : v);
  const marks = log ? [lo] : [0, hi / 2, hi];
  if (log) {
    const step = Math.ceil((hi - lo) / 4);
    for (let power = lo + step; power < hi; power += step) marks.push(power);
    marks.push(hi);
  }
  const ticks = marks
    .map((v) => {
      const pos = position(v);
      return `<path d="M${left} ${pos}H${width - 10}" stroke="#dce4ef"/>
    <text x="${left - 9}" y="${pos + 4}" text-anchor="end">${log ? "1e" + v : number(v)}</text>`;
    })
    .join("");
  const columns = rows
    .map(({ id, points }, i) => {
      const x = left + i * pitch;
      const center = x + pitch / 2;
      const bars = points
        .map((v, j) => {
          const mid = center + step * (j - (methods.length - 1) / 2);
          const color = styles[methods[j]].color;
          if (!Number.isFinite(v))
            return `<path d="M${mid - 4} ${bottom - 10}l8 8m-8 0l8 -8" stroke="#65738b" stroke-width="2"/>`;
          if (v === 0) return `<circle cx="${mid}" cy="${bottom - 3}" r="3" fill="${color}"/>`;
          return `<rect x="${mid - step * 0.4}" y="${y(v)}" width="${step * 0.8}" height="${bottom - y(v)}" fill="${color}" rx="1"/>`;
        })
        .join("");
      const description = [
        id,
        ...points.map((v, j) => keys[j] + " " + (Number.isFinite(v) ? number(v) : "unavailable")),
      ].join(", ");
      return `<g ${interactive ? `data-case-group="${i}" role="button" tabindex="0" aria-pressed="${i === index}"` : ""} aria-label="${safe(interactive ? description : inlineLabel(description))}">
    <title>${safe(inlineLabel(description))}</title>
    <rect class="case-highlight" x="${x + 2}" y="26" width="${pitch - 4}" height="178" rx="6" fill="${i === index ? "#2452df" : "#ffffff"}" fill-opacity="${i === index ? 0.07 : 0}"/>
    ${bars}
    <text text-anchor="middle" x="${center}" y="196" fill="${i === index ? "#1744b7" : "#3e5572"}" font-weight="${i === index ? 650 : 400}">${safe(inlineLabel(id))}</text>
   </g>`;
    })
    .join("");
  let x = left,
    base = 224;
  const legend = keys
    .map((name, i) => {
      if (x > left && x + items[i] > width) {
        x = left;
        base += 21;
      }
      const dx = x;
      x += items[i];
      return `<rect x="${dx}" y="${base - 9}" width="10" height="10" rx="2" fill="${styles[methods[i]].color}"/><text x="${dx + 15}" y="${base}">${safe(inlineLabel(name))}</text>`;
    })
    .join("");
  const target =
    limit != null && (!log || limit > 0) && y(limit) >= top && y(limit) <= bottom
      ? `<path d="M${left} ${y(limit)}H${width - 10}" stroke="#734b00" stroke-width="1.5" stroke-dasharray="5 4" pointer-events="none"/>`
      : "";
  const height = base + 20;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" font-size="12" font-family="system-ui, sans-serif" fill="#3d516d" aria-label="${safe(title)}">
   <rect y="0" width="100%" height="100%" fill="white"/>
   <text x="12" y="17" font-weight="600">${safe(title)}</text>
   ${ticks}${columns}${target}${legend}
 </svg>`;
}

export function caseChart(job) {
  if (job.total < 2 || job.request.convergence || !job.results.length) return "";
  return `<section class="case-chart">
  <div class="row"><h3>Compare cases</h3><div class="buttons">
   <label class="inline">Show<select id="caseMetric">${job.benchmark.reference === "none" ? "" : '<option value="score">Score</option>'}<option value="time">Solve time</option></select></label>
   <button class="secondary" id="caseLog" aria-pressed="false">Log scale</button>
   <button class="secondary" id="saveCasePlot">${icon("download")}Save SVG</button></div>
  </div>
  <div class="case-plot" id="casePlot"></div>
  <div id="caseReading" class="hint" aria-live="polite"></div>
  <p class="hint">Select a group to inspect its fields. A dot marks zero and a cross marks an unavailable value. Solve times include concurrent work.</p>
 </section>`;
}

export function bindCasePlot(job, index, state) {
  const panel = $("casePlot");
  if (!panel) return;
  const selector = $("caseMetric");
  if (state.caseMetric) selector.value = state.caseMetric;
  const draw = () => {
    if (!panel.isConnected) return;
    const elapsed = selector.value === "time";
    const logButton = $("caseLog");
    logButton.disabled = !job.results.some((row) => (elapsed ? row.seconds : row.score?.value) > 0);
    const log = !!state.logCases && !logButton.disabled;
    logButton.setAttribute("aria-pressed", String(log));
    logButton.onclick = () => {
      state.logCases = !log;
      draw();
    };
    setMarkup(panel, plot(job, index, elapsed, panel.clientWidth, log));
    const reading = $("caseReading");
    const current = panel.querySelector('[aria-pressed="true"]');
    const read = (group) => setText(reading, originalAttribute(group, "aria-label"));
    read(current);
    for (const group of panel.querySelectorAll("[data-case-group]")) {
      group.onmouseenter = group.onfocus = () => read(group);
      group.onmouseleave = group.onblur = () => read(current);
      const select = () => {
        const menu = $("resultIndex");
        if (+menu.value === +group.dataset.caseGroup) return;
        state.focusGroup = group.matches(":focus-visible");
        menu.value = group.dataset.caseGroup;
        menu.dispatchEvent(new Event("change"));
      };
      group.onclick = select;
      group.onkeydown = (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          select();
        }
      };
    }
    if (state.focusGroup) {
      current.focus({ preventScroll: true });
      state.focusGroup = false;
    }
    const active = current.getBoundingClientRect(),
      box = panel.getBoundingClientRect();
    if (active.left < box.left || active.right > box.right)
      panel.scrollLeft += (active.left + active.right - box.left - box.right) / 2;
    $("saveCasePlot").onclick = () =>
      saveFile(
        job.family + "-" + selector.value + "-by-case.svg",
        plot(job, index, elapsed, 1000, log, false),
        "image/svg+xml;charset=utf-8",
      );
  };
  selector.onchange = () => {
    state.caseMetric = selector.value;
    draw();
  };
  let width = panel.clientWidth;
  const observer = new ResizeObserver(() => {
    if (width !== panel.clientWidth) {
      width = panel.clientWidth;
      draw();
    }
  });
  onDisplayChange(panel, draw);
  observer.observe(panel);
  draw();
  return observer;
}
