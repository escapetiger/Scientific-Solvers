// Render each trace on its own cell. Native fields also support local resampling.
import { fullView, interval } from "./zoom.js";

export const palette = [
  [40, 42, 121],
  [41, 75, 182],
  [32, 126, 207],
  [16, 171, 200],
  [34, 199, 164],
  [144, 219, 119],
  [250, 219, 86],
];
export function number(v) {
  if (v == null || !Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  if (Math.abs(v) < 0.0001 || Math.abs(v) >= 1e5) return v.toExponential(3);
  return String(Number(v.toPrecision(5)));
}
function tint(t, palette) {
  const scaled = Math.max(0, Math.min(1, t)) * (palette.length - 1);
  const j = Math.min(Math.floor(scaled), palette.length - 2);
  return palette[j].map((v, i) => Math.round(v + (scaled - j) * (palette[j + 1][i] - v)));
}
function poly(ctx, p, fill, stroke, width = 1) {
  ctx.beginPath();
  for (const [x, y] of p) ctx.lineTo(x, y);
  ctx.closePath();
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    ctx.stroke();
  }
}
function line(ctx, p, color, width = 1) {
  ctx.beginPath();
  for (const [x, y] of p) ctx.lineTo(x, y);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}
function caption(ctx, v, x, y, align = "center", color = "#607089", maxWidth = Infinity) {
  ctx.textAlign = align;
  ctx.fillStyle = color;
  ctx.fillText(v, x, y, Number.isFinite(maxWidth) ? maxWidth : 1e5);
}

function intersections(vertices, axis, at, axes) {
  const output = [];
  for (let i = 0; i < 4; i++)
    for (let j = i + 1; j < 4; j++) {
      const a = vertices[i],
        b = vertices[j];
      if (a[axis] <= at === b[axis] <= at) continue;
      const t = (at - a[axis]) / (b[axis] - a[axis]);
      const point = [...axes, 3].map((q) => a[q] + t * (b[q] - a[q]));
      // Bits identify the original simplex facets containing this point.
      point.planes = 15 & ~(t === 1 ? 0 : 1 << i) & ~(t === 0 ? 0 : 1 << j);
      if (!output.some(([x, y]) => x === point[0] && y === point[1])) output.push(point);
    }
  if (output.length < 3) return [];
  if (output.length === 4) {
    const u = output.reduce((s, p) => s + p[0], 0) / 4,
      v = output.reduce((s, p) => s + p[1], 0) / 4;
    output.sort((a, b) => Math.atan2(a[1] - v, a[0] - u) - Math.atan2(b[1] - v, b[0] - u));
  }
  return output;
}
export function geometry(data, component, axis = 2, position = 0.5) {
  const { mesh, values, sampling } = data;
  const { bounds, points, cells } = mesh,
    d = bounds.length;
  const axes = d === 3 ? [0, 1, 2].filter((k) => k !== axis) : d === 2 ? [0, 1] : [0];
  let cut = null;
  if (d === 3) {
    const [a, b] = bounds[axis];
    cut = a + (b - a) * Math.min(1 - 1e-10, position);
  }
  const faces = [];
  let min = Infinity,
    max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = sampling === "trace" ? values[i] : values[i][component];
    min = Math.min(min, v);
    max = Math.max(max, v);
  }
  cells.forEach((cell, i) => {
    const vertices = cell.map((node, j) => {
      const id =
        sampling === "dg" || sampling === "trace" ? i * (d + 1) + j : sampling === "cell" ? i : node;
      return [...points[node], sampling === "trace" ? values[id] : values[id][component]];
    });
    const p = d === 3 ? intersections(vertices, axis, cut, axes) : vertices;
    if (p.length) faces.push({ id: i, p, mask: mesh.facets?.[i] });
  });
  return { d, faces, min, max, cut, axes, bounds: axes.map((k) => bounds[k]) };
}

function local(face, x, y) {
  const p = face.screen;
  for (let j = 1; j + 1 < p.length; j++) {
    const a = p[0],
      b = p[j],
      c = p[j + 1];
    const det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
    if (Math.abs(det) < 1e-10) continue;
    const u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / det;
    const v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / det;
    if (u >= -1e-6 && v >= -1e-6 && u + v <= 1.000001) {
      const value = face.p[0].map((s, k) => s * u + face.p[j][k] * v + face.p[j + 1][k] * (1 - u - v));
      return {
        cell: face.id,
        coordinates: value.slice(0, -1),
        value: value.at(-1),
        triangle: j,
        weights: [u, v, 1 - u - v],
      };
    }
  }
  return null;
}

function ticks(low, high, intervals) {
  const scale = Math.max(Math.abs(low), Math.abs(high));
  const step = (high - low) / intervals;
  const digits = Math.max(3, Math.min(9, 2 + Math.ceil(Math.log10(scale / step))));
  return Array.from({ length: intervals + 1 }, (_, i) => {
    const value = low + i * step;
    // Suppress a roundoff residue at zero without hiding small physical axes.
    if (Math.abs(value) <= 8 * Number.EPSILON * scale) return "0";
    if (Math.abs(value) >= 1e5 || Math.abs(value) < 1e-4) return value.toExponential(digits - 1);
    return String(Number(value.toPrecision(digits)));
  });
}

function viewport(ctx, left, top, width, height) {
  const box = { left, top, width, height };
  const inside = (x, y) => x >= left && y >= top && x <= left + width && y <= top + height;
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, width, height);
  ctx.clip();
  return { box, inside };
}

// Clip each segment before sampling. Separate paths preserve both sides
// of a discontinuity. A polynomial is reevaluated as its projection grows.
function curves(g, a, b, width, options) {
  const paths = [];
  let low = Infinity,
    high = -Infinity;
  for (const entry of options.series ?? [{ sample: options.sample }]) {
    const segments = [];
    for (const { id, p } of g.faces) {
      const start = p[0][0],
        span = p[1][0] - start;
      const u = (a - start) / span,
        v = (b - start) / span;
      const first = Math.max(0, Math.min(u, v)),
        last = Math.min(1, Math.max(u, v));
      if (first >= last) continue;
      const left = entry.values ? entry.values[2 * id] : p[0][1];
      const right = entry.values ? entry.values[2 * id + 1] : p[1][1];
      const n = entry.sample
        ? Math.max(1, Math.ceil((width * 0.5 * Math.abs(span) * (last - first)) / (b - a)))
        : 1;
      const points = [];
      for (let j = 0; j <= n; j++) {
        const t = first + ((last - first) * j) / n;
        const x = start + span * t;
        const y = entry.sample
          ? entry.sample({ cell: id, coordinates: [x], weights: [1 - t, t] })
          : left + (right - left) * t;
        low = Math.min(low, y);
        high = Math.max(high, y);
        points.push([x, y]);
      }
      segments.push(points);
    }
    paths.push({ ...entry, segments });
  }
  if (options.delta) {
    high = Math.max(Math.abs(low), Math.abs(high));
    low = -high;
  }
  return { paths, low, high };
}

function trace(ctx, g, W, H, options) {
  const [a, b] = interval(g.bounds[0], options.zoom),
    range = g.max - g.min;
  const margin =
    range > 64 * Number.EPSILON * Math.max(Math.abs(g.max), Math.abs(g.min))
      ? range * 0.16
      : Math.abs(g.max) * 0.08 || 0.1;
  const full = [g.min - margin, g.max + margin];
  const { paths, low, high } = curves(g, a, b, W, options);
  let [lo, hi] = interval(full, options.zoom, true);
  if (options.zoom?.fitY && options.zoom.k > 1 && low <= high) {
    const padding = Math.max(
      (high - low) * 0.16,
      margin * 1e-5,
      Math.max(Math.abs(high), Math.abs(low)) * 1e-10,
    );
    lo = low - padding;
    hi = high + padding;
  }
  const width = (labels) => Math.max(...labels.map((v) => ctx.measureText(v).width));
  const vertical = ticks(lo, hi, 4);
  const horizontal = ticks(a, b, 4);
  // Gutters depend on the full domain. Zooming keeps the axis box stationary.
  const xticks = width(ticks(...g.bounds[0], 4));
  const leftEdge = Math.ceil(Math.max(58, width(ticks(...full, 4)) + 16, xticks * 0.5 + 8));
  const rightEdge = Math.ceil(Math.max(38, xticks * 0.5 + 17));
  const length = Math.max(1, W - leftEdge - rightEdge);
  const every = length / 4 >= width(horizontal) + 6 ? 1 : length / 2 >= width(horizontal) + 6 ? 2 : 4;
  const x = (u) => leftEdge + ((u - a) * length) / (b - a),
    y = (v) => H - 36 - ((v - lo) * (H - 61)) / (hi - lo);
  for (let i = 0; i <= 4; i++) {
    const v = lo + (i * (hi - lo)) / 4,
      u = a + (i * (b - a)) / 4;
    line(
      ctx,
      [
        [x(a), y(v)],
        [x(b), y(v)],
      ],
      "#dfe7ef",
    );
    line(
      ctx,
      [
        [x(u), 25],
        [x(u), H - 36],
      ],
      "#e6ebf4",
    );
    caption(ctx, vertical[i], leftEdge - 8, y(v) + 3, "right", undefined, leftEdge - 11);
    if (i % every === 0)
      caption(ctx, horizontal[i], x(u), H - 17, "center", undefined, (rightEdge - 12) * 2);
  }
  caption(ctx, "x", W - 6, H - 17, "right");
  const view = viewport(ctx, leftEdge, 25, length, H - 61);
  for (const { id, p, mask } of g.faces) {
    const segment = p.map(([u, v]) => [x(u), y(v)]);
    if (options.selected) {
      const left = Math.min(...segment.map((p) => p[0]));
      const right = Math.max(...segment.map((p) => p[0]));
      ctx.fillStyle = options.selected.has(id) ? "#7465fa42" : "#dce6f46b";
      ctx.fillRect(left, 25, right - left, H - 61);
      line(
        ctx,
        [
          [left, 25],
          [left, H - 36],
        ],
        "#c6cfe1",
        0.75,
      );
    }
    if (options.series) {
      if (options.mesh)
        for (let j = 0; j < 2; j++) {
          if (mask == null ? j === 1 : !(mask & (1 << (1 - j)))) continue;
          line(
            ctx,
            [
              [segment[j][0], 25],
              [segment[j][0], H - 36],
            ],
            "#cbd8e8",
            0.65,
          );
        }
      continue;
    }
    if (options.mesh || g.faces.length < 40) {
      ctx.fillStyle = "#2867dd";
      for (const [j, [u, v]] of segment.entries()) {
        if (mask != null && !(mask & (1 << (1 - j)))) continue;
        ctx.beginPath();
        ctx.arc(u, v, 2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  if (options.series) {
    ctx.save();
    if (options.delta) {
      ctx.setLineDash([4, 3]);
      line(
        ctx,
        [
          [x(a), y(0)],
          [x(b), y(0)],
        ],
        "#7a8a9e",
        1.3,
      );
    }
    ctx.restore();
  }
  for (const { segments, dash, color } of paths) {
    ctx.setLineDash(dash ?? []);
    for (const points of segments) {
      const linePoints = points.map(([u, v]) => [x(u), y(v)]);
      ctx.lineDashOffset = linePoints[0][0];
      line(ctx, linePoints, color ?? "#264ed5", options.series ? 2.4 : 2.5);
    }
  }
  ctx.restore();
  const pick = (px, py) => {
    if (!view.inside(px, py)) return null;
    const u = a + ((px - leftEdge) * (b - a)) / length;
    for (const { id, p } of g.faces) {
      const t = (u - p[0][0]) / (p[1][0] - p[0][0]);
      if (t >= 0 && t <= 1)
        return {
          cell: id,
          coordinates: [u],
          value: p[0][1] + t * (p[1][1] - p[0][1]),
          weights: [1 - t, t],
        };
    }
    return null;
  };
  return { ...view, pick, project: ([u], v) => [x(u), v === undefined ? H / 2 : y(v)] };
}

// Refine in screen space, only for the visible part of a polynomial field.
// Original display IDs continue to identify the side of every DG interface.
function sampleFaces(g, options, project, box) {
  if (!options.sample) return;
  const { left, top, width, height } = box;
  const faces = [];
  let budget = 6500;
  for (const { id, p, mask } of g.faces) {
    function vertex(x, y, planes) {
      const coordinates = [x, y];
      if (g.d === 3) coordinates.splice(options.axis, 0, g.cut);
      const point = [x, y, options.sample({ coordinates, cell: id })];
      point.planes = planes;
      return point;
    }
    const mid = (a, b) => vertex((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, a.planes & b.planes);
    function split(a, b, c, depth) {
      const xy = [project(a), project(b), project(c)];
      const l = Math.min(xy[0][0], xy[1][0], xy[2][0]);
      const r = Math.max(xy[0][0], xy[1][0], xy[2][0]);
      const t = Math.min(xy[0][1], xy[1][1], xy[2][1]);
      const u = Math.max(xy[0][1], xy[1][1], xy[2][1]);
      const visible = l <= left + width && r >= left && t <= top + height && u >= top;
      if (visible && depth < 9 && budget > 0 && Math.max(r - l, u - t) > 20) {
        budget--;
        const ab = mid(a, b),
          bc = mid(b, c),
          ca = mid(c, a);
        split(a, ab, ca, depth + 1);
        split(ab, b, bc, depth + 1);
        split(ca, bc, c, depth + 1);
        split(ab, bc, ca, depth + 1);
      } else if (visible || options.surface) {
        faces.push({ id, p: [a, b, c], mask: mask ?? (1 << (g.d + 1)) - 1 });
      }
    }
    // A cut usually intersects the interior of a tetrahedron edge.
    // Re-evaluate those vertices before subdividing the section.
    const corners =
      g.d === 3
        ? p.map((q) => vertex(q[0], q[1], q.planes))
        : p.map((q, i) => Object.assign(q, { planes: 7 & ~(1 << i) }));
    for (let i = 1; i + 1 < corners.length; i++) split(corners[0], corners[i], corners[i + 1], 0);
  }
  g.faces = faces;
}

export function paint(canvas, data, options) {
  const ctx = canvas.getContext("2d");
  const W = options.width ?? canvas.clientWidth,
    H = options.height ?? canvas.clientHeight,
    ratio = options.ratio ?? Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(W * ratio);
  canvas.height = Math.round(H * ratio);
  ctx.scale(ratio, ratio);
  ctx.font = "11px system-ui, sans-serif";
  ctx.lineJoin = "round";
  ctx.fillStyle = "#f8fafd";
  ctx.fillRect(0, 0, W, H);
  const g = geometry(data, options.component, options.axis, options.position);
  if (options.range) [g.min, g.max] = options.range;
  if (options.interior) {
    g.min = Math.min(g.min, options.interior[0]);
    g.max = Math.max(g.max, options.interior[1]);
  }
  const colors = options.colors ?? palette;
  const range = g.max - g.min;
  const z = (v) =>
    range > 64 * Number.EPSILON * Math.max(Math.abs(g.max), Math.abs(g.min)) ? (v - g.min) / range : 0.5;
  if (g.d === 1) return { ...g, ...trace(ctx, g, W, H, options) };
  const surface = options.surface;
  const zoom = options.zoom ?? fullView();
  const [a, b] = surface ? g.bounds[0] : interval(g.bounds[0], zoom),
    [c, d] = surface ? g.bounds[1] : interval(g.bounds[1], zoom, true);
  const sx = (x) => (x - a) / (b - a),
    sy = (y) => (y - c) / (d - c);
  const left = "xyz"[g.axes[0]],
    right = "xyz"[g.axes[1]];
  let project, view;
  if (surface) {
    view = viewport(ctx, 0, 0, W, H);
    const scale = zoom.k * Math.min((W - 60) / 1.44, (H - 55) / 1.05);
    const cx = W * (0.5 + (0.5 - zoom.x) * zoom.k),
      cy = H * (0.5 + (0.55 - zoom.y) * zoom.k);
    const ground = (u, v, h = 0) => [
      cx + scale * (0.78 * (u - 0.5) - 0.62 * (v - 0.5)),
      cy + scale * (0.27 * (u - 0.5) + 0.37 * (v - 0.5) - 0.39 * (h - 0.25)),
    ];
    project = ([x, y, v]) => ground(sx(x), sy(y), z(v));
    const base = [ground(0, 0), ground(1, 0), ground(1, 1), ground(0, 1)];
    ctx.save();
    ctx.shadowColor = "rgba(39,70,133,.18)";
    ctx.shadowOffsetY = 9;
    ctx.shadowBlur = 22;
    poly(ctx, base, "#e8eff9", "#cbd9ed");
    ctx.restore();
    for (let j = 0; j <= 5; j++) {
      line(ctx, [ground(j / 5, 0), ground(j / 5, 1)], "#d2ddeb");
      line(ctx, [ground(0, j / 5), ground(1, j / 5)], "#d2ddeb");
    }
    for (const [x, y, label] of [
      [0.5, 1, left],
      [1, 0.5, right],
    ]) {
      const at = ground(x, y);
      caption(ctx, label, at[0] + (x === 1 ? 10 : -12), at[1] + 18);
    }
    sampleFaces(g, options, project, view.box);
    const edges = new Map();
    for (const f of g.faces) {
      f.order = f.p.reduce((s, p) => s + 0.62 * sx(p[0]) + 0.78 * sy(p[1]), 0) / f.p.length;
      for (let i = 0; i < f.p.length; i++) {
        const v = f.p[i],
          w = f.p[(i + 1) % f.p.length];
        if ((v[0] === b && w[0] === b) || (v[1] === d && w[1] === d)) {
          edges.set([v[0], v[1], w[0], w[1]].join(), [v, w]);
        }
      }
    }
    for (const [v, w] of edges.values()) {
      const color = tint((z(v[2]) + z(w[2])) * 0.5, colors).map((a) => Math.round(a * 0.77));
      poly(
        ctx,
        [project(v), project(w), ground(sx(w[0]), sy(w[1])), ground(sx(v[0]), sy(v[1]))],
        `rgb(${color})`,
        "#47649b42",
        0.6,
      );
    }
    g.faces.sort((x, y) => x.order - y.order);
  } else {
    const scale = Math.min((W - 86) / (b - a), (H - 58) / (d - c));
    const x0 = (W - scale * (b - a)) / 2 + 11,
      y0 = (H + scale * (d - c)) / 2 - 4;
    project = ([x, y]) => [x0 + scale * (x - a), y0 - scale * (y - c)];
    const xtop = project([b, c])[0],
      ytop = project([a, d])[1];
    const horizontal = ticks(a, b, 4),
      vertical = ticks(c, d, 4);
    const widest = Math.max(...horizontal.map((v) => Math.min(45, ctx.measureText(v).width)));
    const everyX = xtop - x0 >= (widest + 5) * 4 ? 1 : xtop - x0 >= (widest + 5) * 2 ? 2 : 4;
    const everyY = y0 - ytop >= 60 ? 1 : y0 - ytop >= 30 ? 2 : 4;
    for (let j = 0; j <= 4; j++) {
      const x = a + ((b - a) * j) / 4,
        y = c + ((d - c) * j) / 4;
      if (j % everyX === 0)
        caption(ctx, horizontal[j], project([x, c])[0], y0 + 18, "center", undefined, 45);
      if (j % everyY === 0)
        caption(ctx, vertical[j], x0 - 8, project([a, y])[1] + 4, "right", undefined, 45);
    }
    caption(ctx, left, xtop + 12, y0 + 3);
    caption(ctx, right, x0 - 12, ytop - 10);
    view = viewport(ctx, x0, ytop, xtop - x0, y0 - ytop);
    sampleFaces(g, options, project, view.box);
  }
  // Draw flat mesh edges in one pass so the next face cannot erase a
  // segment. Keep depth ordering for surfaces and region editing.
  const wire = options.mesh && !surface && !options.selected ? new Path2D() : null;
  for (const face of g.faces) {
    const { id, p } = face;
    const t = p.reduce((s, v) => s + z(v[2]), 0) / p.length;
    let color = `rgb(${tint(t, colors)})`;
    if (options.selected) color = options.selected.has(id) ? "#7c69ea" : "#d1e4ff";
    face.screen = p.map(project);
    const { left, top, width, height } = view.box;
    if (
      face.screen.every(([x]) => x < left) ||
      face.screen.every(([x]) => x > left + width) ||
      face.screen.every(([, y]) => y < top) ||
      face.screen.every(([, y]) => y > top + height)
    )
      continue;
    let fill = color;
    if (!options.selected && (p.length === 3 || (!surface && p.length === 4)) && range > 0) {
      const [a, b, c] = face.screen;
      const vx = b[0] - a[0],
        vy = b[1] - a[1],
        wx = c[0] - a[0],
        wy = c[1] - a[1];
      const det = vx * wy - vy * wx;
      const q = z(p[0][2]),
        r = z(p[1][2]) - q,
        s = z(p[2][2]) - q;
      const gx = (wy * r - vy * s) / det,
        gy = (vx * s - wx * r) / det,
        mag = gx * gx + gy * gy;
      if (Number.isFinite(mag) && mag > 1e-11 / (zoom.k * zoom.k) && Math.abs(det) > 1e-5) {
        const x = a[0] - (q * gx) / mag,
          y = a[1] - (q * gy) / mag;
        const gradient = ctx.createLinearGradient(x, y, x + gx / mag, y + gy / mag);
        colors.forEach((col, i) => gradient.addColorStop(i / (colors.length - 1), `rgb(${col})`));
        fill = gradient;
      }
    }
    poly(ctx, face.screen, fill, fill, 1);
    if (options.mesh && (face.mask != null || wire) && !options.selected) {
      // Interior display diagonals and sample subdivisions are not solver edges.
      for (let j = 0; j < p.length; j++) {
        const next = (j + 1) % p.length;
        const planes = p[j].planes == null ? 1 << ((j + 2) % 3) : p[j].planes & p[next].planes;
        if (face.mask != null && !(face.mask & planes)) continue;
        if (wire) {
          wire.moveTo(...face.screen[j]);
          wire.lineTo(...face.screen[next]);
        } else line(ctx, [face.screen[j], face.screen[next]], "#10295666", 0.85);
      }
    } else if (options.mesh || options.selected)
      poly(
        ctx,
        face.screen,
        null,
        options.selected ? "#52658c8a" : "#1029564a",
        options.selected ? 0.95 : 0.65,
      );
  }
  if (wire) {
    ctx.lineWidth = 0.85;
    ctx.strokeStyle = "#10295666";
    ctx.stroke(wire);
  }
  ctx.restore();
  return {
    ...g,
    ...view,
    project: (coordinates, value = 0) => project([...g.axes.map((k) => coordinates[k]), value]),
    pick: (x, y) => {
      if (!view.inside(x, y)) return null;
      for (let i = g.faces.length - 1; i >= 0; i--) {
        const hit = local(g.faces[i], x, y);
        if (hit) {
          if (g.d === 3) hit.coordinates.splice(options.axis, 0, g.cut);
          return { ...hit, face: i };
        }
      }
      return null;
    },
  };
}

// Subdivision preserves parent order. Evaluate the original polynomial
// on that side, even when two display vertices occupy the same point.
export function parentCell(hit, subdivisions = 1) {
  return Math.floor(hit.cell / subdivisions ** hit.coordinates.length);
}
export function nativeValue(meta, samples, hit, subdivisions, component = null) {
  const parent = parentCell(hit, subdivisions);
  const cell = meta.parents?.[parent] ?? parent;
  const dx = hit.coordinates.map((x, j) => x - meta.origins[cell][j]);
  const lambda = meta.gradients[cell].map((grad, i) =>
    grad.reduce((s, v, j) => s + v * dx[j], i === 0 ? 1 : 0),
  );
  if (meta.nodes) {
    // The second barycentric formula uses exactly the archived nodal rule.
    let numerator = 0,
      denominator = 0;
    for (let i = 0; i < meta.nodes.length; i++) {
      const dx = lambda[1] - meta.nodes[i],
        row = samples[cell][i];
      const v = component === null ? row : row[component];
      if (Math.abs(dx) <= 2 * Number.EPSILON) return v;
      const term = meta.weights[i] / dx;
      numerator += term * v;
      denominator += term;
    }
    return numerator / denominator;
  }
  let value = 0;
  for (let i = 0; i < meta.powers.length; i++) {
    const powers = meta.powers[i];
    let basis = 1;
    for (let j = 0; j < powers.length; j++)
      for (let r = 0; r < powers[j]; r++) basis *= (meta.degree * lambda[j] - r) / (r + 1);
    const v = samples[cell][i];
    value += basis * (component === null ? v : v[component]);
  }
  return value;
}

export const diverging = [
  [32, 78, 163],
  [66, 133, 204],
  [150, 202, 234],
  [243, 246, 250],
  [250, 193, 142],
  [226, 106, 58],
  [175, 43, 33],
];

export function traceAt(mesh, values, hit) {
  const d = mesh.bounds.length;
  if (d === 1) {
    const j = 2 * hit.cell;
    return hit.weights[0] * values[j] + hit.weights[1] * values[j + 1];
  }
  // The vertices of a 3D cut can lie inside the cell. Interpolate
  // baseline values there using physical barycentric weights.
  const ids = mesh.cells[hit.cell];
  const coordinates = ids.map((id) => mesh.points[id]);
  const origin = coordinates[0];
  const p = hit.coordinates.map((v, k) => v - origin[k]);
  const edges = coordinates.slice(1).map((q) => q.map((v, k) => v - origin[k]));
  const det = (a, b, c) =>
    d === 2
      ? a[0] * b[1] - a[1] * b[0]
      : a[0] * (b[1] * c[2] - b[2] * c[1]) -
        a[1] * (b[0] * c[2] - b[2] * c[0]) +
        a[2] * (b[0] * c[1] - b[1] * c[0]);
  const total = det(...edges),
    start = (d + 1) * hit.cell;
  let v = values[start];
  for (let j = 0; j < d; j++) {
    const w = det(...edges.map((row, k) => (k === j ? p : row))) / total;
    v += w * (values[start + 1 + j] - values[start]);
  }
  return v;
}

// Numeric parameters come from the closed-form Basics solutions. The browser
// evaluates them at physical coordinates, including off-grid zoom probes.
export function exactValue(mode, x) {
  const theta = x.map((a, i) => (a - mode.origin[i]) * mode.frequency[i] + mode.phase[i]);
  let value;
  switch (mode.shape) {
    case "uniform":
      value = 1;
      break;
    case "waves":
      value = Math.cos(theta.reduce((v, t) => v + t, 0)) + 0.25 * Math.sin(2 * theta[0]);
      break;
    case "gaussian":
      value = Math.exp(-3 * theta.reduce((v, t) => v + (1 + Math.cos(t)), 0));
      break;
    case "cole_hopf":
      value = Math.sin(theta[0]) / (1 + mode.contrast * Math.cos(theta[0]));
      break;
    case "parabola":
      value = theta[0] * (1 - theta[0]);
      break;
    case "sine":
      value = theta.reduce((v, t) => v * Math.sin(t), 1);
      break;
    default:
      throw Error("Unknown reference profile.");
  }
  return mode.offset + mode.scale * value;
}
