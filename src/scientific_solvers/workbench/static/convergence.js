import { inlineLabel, setMarkup, setText } from "./language.js";
// Final-frame errors are independent measurements from native quadrature.
// Mesh studies use log h. Degree studies use the actual integer degree.
import { escapeText as safe, icon, label, options, saveFile } from "./controls.js";
import { modes, seriesName, seriesStyles } from "./methods.js";
import { number } from "./plot.js";

const scientific = (x) => (x === 0 ? "0" : x.toExponential(2).replace("e+", "e"));

function plot(rows, ids, styles, field, current, byDegree) {
  const valid = rows.filter((r) => r.analytic?.[field].l2 > 0);
  if (!valid.length) return '<p class="hint">No positive errors to plot on a logarithmic scale.</p>';
  const levels = [...new Map(rows.map((r) => [r.case, r])).values()];
  const coordinate = (r) => (byDegree ? r.diagnostics.degree : -Math.log(r.h));
  const xValues = levels.map(coordinate);
  const x0 = Math.min(...xValues),
    x1 = Math.max(...xValues);
  const x = (r) => (x0 === x1 ? 280 : 84 + (396 * (coordinate(r) - x0)) / (x1 - x0));
  const yValues = valid.map((r) => Math.log10(r.analytic[field].l2));
  const high = Math.ceil(Math.max(...yValues)),
    low = Math.min(high - 1, Math.floor(Math.min(...yValues)));
  const y = (n) => 20 + (155 * (high - n)) / (high - low);
  const tick = Math.max(1, Math.ceil((high - low) / 4));
  const marks = [];
  for (let i = high; i >= low; i -= tick) {
    marks.push(
      `<path stroke="#dce4ef" d="M66 ${y(i)}H500"/><text x="56" y="${y(i) + 4}" text-anchor="end">1e${i}</text>`,
    );
  }
  let last = -Infinity;
  const ticks = levels.map((r, i) => {
    const selected = current === r.case;
    const label = byDegree ? r.diagnostics.degree : Number(r.h.toPrecision(3));
    const gap = byDegree ? 22 : 47;
    const next = levels.slice(i + 1).find((row) => row.case === current);
    const visible = selected || (x(r) - last >= gap && (!next || x(next) - x(r) >= gap));
    if (visible) last = x(r);
    return `<path stroke="${selected ? "#779cec" : "#dce4ef"}" stroke-dasharray="3 4" d="M${x(r)} 14V180"/>
    ${visible ? `<text x="${x(r)}" y="199" text-anchor="middle">${label}</text>` : ""}`;
  });
  const lines = ids
    .map((k) => {
      const series = valid.filter((r) => r.method === k);
      const coords = (r) => [x(r), y(Math.log10(r.analytic[field].l2))];
      const { color, dash } = styles[k];
      return `<polyline fill="none" stroke="${color}" stroke-width="2.6" stroke-dasharray="${dash.join(" ") || "none"}" points="${series.map((r) => coords(r).join(",")).join(" ")}"/>
   ${series.map((r) => `<circle cx="${coords(r)[0]}" cy="${coords(r)[1]}" r="4.3" stroke="white" fill="${color}" stroke-width="1.5"><title>${safe(seriesName(k, r.diagnostics.degree))} · h = ${number(r.h)} · ${r.diagnostics.spatial_dofs} DOFs · L² error ${scientific(r.analytic[field].l2)}</title></circle>`).join("")}`;
    })
    .join("");
  return `<svg role="img" aria-label="${byDegree ? "Final L² error on a log scale versus polynomial degree" : "Final L² error versus mesh diameter on logarithmic axes"}" viewBox="0 0 530 240">
 ${marks.join("")}${ticks.join("")}${lines}
 <text x="276" y="228" text-anchor="middle">${byDegree ? "Polynomial degree p · fixed mesh" : "Mesh diameter h · finer grids to the right"}</text>
 </svg>`;
}

// Export a standalone vector figure. Keep the plot geometry, data labels,
// colors and dash patterns identical to those used in the live comparison.
function savePlot(job, field, styles, graphic) {
  const { problem } = job.request;
  const rows = job.methods.map((id) => job.results.find((r) => r.method === id)).filter(Boolean);
  const name = label(problem.family.replace(/_(\d)d$/, " $1D"));
  const text = `${name} · ${label(field)} · ${problem.end ? "t = " + number(problem.end) : "steady state"}`;
  const caption = inlineLabel(text);
  const names = rows.map(({ method, diagnostics }) =>
    inlineLabel(job.request.convergence.degrees ? modes[method] : seriesName(method, diagnostics.degree)),
  );
  const spacing = 22;
  const height = 326 + spacing * Math.ceil(rows.length / 2);
  const legend = rows
    .map(({ method }, i) => {
      const { color, dash } = styles[method];
      return `<g transform="translate(${32 + 250 * (i % 2)} ${318 + spacing * Math.floor(i / 2)})">
      <path d="M0 0h26" fill="none" stroke="${color}" stroke-width="2.6" stroke-dasharray="${dash.join(" ") || "none"}"/>
      <text x="34" y="4">${safe(names[i])}</text></g>`;
    })
    .join("");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="${height * 2}" viewBox="0 0 530 ${height}" font-size="13" fill="#435675" font-family="Segoe UI, sans-serif">
  <title>${safe(inlineLabel("Convergence"))} · ${safe(caption)}</title><rect width="100%" height="100%" fill="white"/>
  <text x="28" y="26" font-size="18" font-weight="600" fill="#142743">${safe(inlineLabel("Convergence · L² error"))}</text>
  <text x="28" y="47">${safe(caption)}</text>
  <g transform="translate(0 56)">${graphic.innerHTML}</g>${legend}</svg>`;
  saveFile(`${problem.family}-${field}-convergence.svg`, svg, "image/svg+xml;charset=utf-8");
}

export function convergenceView(root, job, active, state, onLevel) {
  const byDegree = !!job.request.convergence.degrees;
  const rows = job.results,
    ids = job.methods,
    styles = seriesStyles(ids);
  const levels = [...new Map(rows.map((r) => [r.case, r])).values()];
  const fields = Object.keys(rows.find((r) => r.analytic)?.analytic ?? {});
  if (!fields.length) {
    setText(root, "Analytic errors are unavailable for the completed runs.");
    return;
  }
  state.errorField = fields.includes(state.errorField) ? state.errorField : fields[0];
  function show() {
    const field = state.errorField;
    const header = levels.map(
      (r) =>
        `<th class="${r.case === active ? "current" : ""}"><button data-level="${r.case}" aria-pressed="${r.case === active}">${byDegree ? "p = " + r.diagnostics.degree : `Level ${r.case + 1}<small>${r.diagnostics.cells.toLocaleString("en")} cells</small>`}</button></th>`,
    );
    const values = ids.map((id) => {
      const group = rows.filter((r) => r.method === id);
      if (!group.length) return "";
      const cells = levels.map((level) => {
        const r = group.find((row) => row.case === level.case);
        const error = r?.analytic?.[field].l2;
        const rate = r?.orders?.[field];
        if (error == null) return "<td>—</td>";
        return `<td class="${level.case === active ? "current" : ""}">${scientific(error)}<small>${byDegree ? r.diagnostics.spatial_dofs.toLocaleString("en") + " DOFs" : rate == null ? "—" : "Order " + rate.toFixed(2)}</small></td>`;
      });
      const degree = group[0].diagnostics.degree;
      return `<tr><th scope="row"><svg aria-hidden="true" width="13" height="10"><circle cx="5" cy="5" r="4" fill="${styles[id].color}"/></svg>${safe(modes[id])}${byDegree || id.includes("@") ? "" : `<small>Degree ${degree}</small>`}</th>${cells.join("")}</tr>`;
    });
    setMarkup(
      root,
      `<div class="row"><h2>Convergence · L² error</h2>${fields.length > 1 ? `<label class="inline">Component<select id="errorField">${options(fields, field)}</select></label>` : `<span class="micro">${safe(label(field))} · final field</span>`}<button class="link" id="saveRates">${icon("download")}Save SVG</button></div>
  <div class="rate-content"><div>${plot(rows, ids, styles, field, active, byDegree)}</div>
  <div class="scroll"><table aria-label="${byDegree ? "Errors and degrees of freedom" : "Observed convergence orders"}"><thead><tr><th>Method</th>${header.join("")}</tr></thead><tbody>${values.join("")}</tbody></table></div></div>
  <p class="hint">${byDegree ? `Select a degree to inspect its fields. The mesh stays fixed at ${levels[0].diagnostics.cells.toLocaleString("en")} cells. DOFs count spatial degrees of freedom.` : "Select a level to inspect its fields. Order uses the measured mesh diameters. A dash indicates missing or unresolved data."} ${job.request.problem.end ? "Time integration also affects the error. " : ""}The ZIP includes convergence.csv.</p>`,
    );
    const viewport = root.querySelector(".scroll");
    const current = root.querySelector("th.current");
    if (current && viewport.scrollWidth > viewport.clientWidth) {
      const right = current.getBoundingClientRect().right - viewport.getBoundingClientRect().right;
      if (right > 0) viewport.scrollLeft += right + 2;
    }
    const graphic = root.querySelector(".rate-content > div:first-child svg");
    const save = root.querySelector("#saveRates");
    save.disabled = !graphic;
    save.onclick = () => savePlot(job, field, styles, graphic);
    for (const button of root.querySelectorAll("[data-level]")) {
      button.onclick = () => {
        if (+button.dataset.level !== active) onLevel(+button.dataset.level);
      };
    }
    const select = root.querySelector("#errorField");
    if (select)
      select.onchange = () => {
        state.errorField = select.value;
        show();
        root.querySelector("#errorField").focus({ preventScroll: true });
      };
  }
  show();
}
