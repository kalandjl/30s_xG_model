// pitch panel: pitch control as a shaded field with contour lines, players on top.
// each update from the server sets a target, and every animation frame eases the field and the dots towards it,
// so it flows instead of jumping 10 times a second.
//
// pitch control (simplified spearman): a player reaches a spot after distance / SPEED seconds, a team's time
// is a soft minimum over its players (two teammates near a spot hold it more firmly than one), and the gap
// between the two teams' times becomes a probability.
// light = left team gets there first, dark = right team, black = nobody seen nearby.

const PAD = 40;
const SCALE = 10; // canvas px per metre
const STEP = 0.75; // field resolution, metres
const GW = Math.round(105 / STEP) + 1;
const GH = Math.round(68 / STEP) + 1;
const SPEED = 5; // m/s
const SHARP = Math.PI / Math.sqrt(3) / 0.45; // arrival time uncertainty of 0.45 s
const SOFT = 0.25; // s, how much teammates add up
const SEEN_FULL = 14; // m from the nearest player: fully shown
const SEEN_NONE = 28; // m: not shown at all
const FIELD_EASE = 0.3; // s
const DOT_EASE = 0.12; // s
const LEVELS = [
  { p: 0.5, width: 2, alpha: 0.95 },
  { p: 0.25, width: 1, alpha: 0.3 },
  { p: 0.75, width: 1, alpha: 0.3 },
];

const target = { p: new Float32Array(GW * GH).fill(0.5), a: new Float32Array(GW * GH) };
const shown = { p: new Float32Array(GW * GH).fill(0.5), a: new Float32Array(GW * GH) };
const texture = document.createElement("canvas");
texture.width = GW;
texture.height = GH;
const pixels = texture.getContext("2d").createImageData(GW, GH);

let dots = []; // {role, team, x, y, tx, ty}
let live = false;
let mainView = true;

export function px(x, y) {
  return [(x + 52.5) * SCALE + PAD, (y + 34) * SCALE + PAD];
}

// ---------- model ----------

function teamTime(players, x, y) {
  // soft minimum of the arrival times
  let sum = 0;
  let nearest = Infinity;
  for (const [a, b] of players) {
    const d = Math.hypot(a - x, b - y);
    nearest = Math.min(nearest, d);
    sum += Math.exp(-d / SPEED / SOFT);
  }
  return { t: sum ? -SOFT * Math.log(sum) : Infinity, nearest };
}

function smoothstep(a, b, v) {
  const t = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

function setTarget(objects) {
  const left = objects.filter((o) => o.team === "left").map((o) => o.pitch);
  const right = objects.filter((o) => o.team === "right").map((o) => o.pitch);
  for (let j = 0; j < GH; j++) {
    const y = j * STEP - 34;
    for (let i = 0; i < GW; i++) {
      const x = i * STEP - 52.5;
      const L = teamTime(left, x, y);
      const R = teamTime(right, x, y);
      const k = j * GW + i;
      const near = Math.min(L.nearest, R.nearest);
      target.a[k] = 1 - smoothstep(SEEN_FULL, SEEN_NONE, near);
      if (!isFinite(L.t) && !isFinite(R.t)) continue;
      const gap = Math.max(-5, Math.min(5, R.t - L.t)); // a missing team counts as 5 s away
      target.p[k] = 1 / (1 + Math.exp(-gap * SHARP));
    }
  }
}

function setDots(objects) {
  // no player ids, so each new dot starts from the closest old dot of the same kind (if it's close) and glides
  const free = [...dots];
  dots = objects.map((o) => {
    const [tx, ty] = o.pitch;
    let best = -1;
    let bestDist = 6; // metres
    free.forEach((d, i) => {
      if (!d || d.role !== o.role || d.team !== o.team) return;
      const dist = Math.hypot(d.x - tx, d.y - ty);
      if (dist < bestDist) {
        best = i;
        bestDist = dist;
      }
    });
    const dot = { role: o.role, team: o.team, x: tx, y: ty, tx, ty };
    if (best >= 0) {
      dot.x = free[best].x;
      dot.y = free[best].y;
      free[best] = null;
    }
    return dot;
  });
}

export function territory() {
  // left team's share of the space we can see (null if we can't see any)
  let own = 0;
  let seen = 0;
  for (let k = 0; k < GW * GH; k++) {
    own += target.p[k] * target.a[k];
    seen += target.a[k];
  }
  return seen ? own / seen : null;
}

export function updatePitch(m) {
  mainView = m.main_view;
  if (!m.objects.length) {
    live = false; // replay, cutaway or no pitch: keep the last picture up
    return;
  }
  live = true;
  setTarget(m.objects);
  setDots(m.objects);
}

// ---------- drawing ----------

function drawLines(ctx) {
  ctx.strokeStyle = "rgba(255,255,255,0.28)";
  ctx.lineWidth = 1.5;
  const rect = (x1, y1, x2, y2) => {
    const [a, b] = px(x1, y1);
    const [c, d] = px(x2, y2);
    ctx.strokeRect(a, b, c - a, d - b);
  };
  rect(-52.5, -34, 52.5, 34);
  rect(-52.5, -20.16, -36, 20.16);
  rect(36, -20.16, 52.5, 20.16);
  rect(-52.5, -9.16, -47, 9.16);
  rect(47, -9.16, 52.5, 9.16);
  rect(-54.5, -3.66, -52.5, 3.66);
  rect(52.5, -3.66, 54.5, 3.66);
  ctx.beginPath();
  ctx.moveTo(...px(0, -34));
  ctx.lineTo(...px(0, 34));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(...px(0, 0), 9.15 * SCALE, 0, 2 * Math.PI);
  ctx.stroke();
}

function drawField(ctx) {
  const d = pixels.data;
  for (let k = 0; k < GW * GH; k++) {
    // right team ~ #262626, contested ~ #6b6b6b, left team ~ #b0b0b0, faded to black where unseen
    const v = (38 + 138 * shown.p[k]) * shown.a[k];
    d[k * 4] = d[k * 4 + 1] = d[k * 4 + 2] = v;
    d[k * 4 + 3] = 255;
  }
  texture.getContext("2d").putImageData(pixels, 0, 0);
  // texel centres sit on the grid points, the clip trims the half texel that hangs over the touchlines
  const [x0, y0] = px(-52.5, -34);
  const [x1, y1] = px(52.5, 34);
  ctx.save();
  ctx.beginPath();
  ctx.rect(x0, y0, x1 - x0, y1 - y0);
  ctx.clip();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  const half = (STEP * SCALE) / 2;
  ctx.drawImage(texture, x0 - half, y0 - half, GW * STEP * SCALE, GH * STEP * SCALE);
  ctx.restore();
}

function drawContours(ctx) {
  // marching squares on the eased field, only where it's shown
  const at = (i, j) => shown.p[j * GW + i];
  const seen = (i, j) => shown.a[j * GW + i];
  const point = (i, j) => px(i * STEP - 52.5, j * STEP - 34);
  ctx.lineCap = "round";
  for (const level of LEVELS) {
    const paths = Array.from({ length: 5 }, () => new Path2D()); // bucketed by how visible they are
    for (let j = 0; j < GH - 1; j++) {
      for (let i = 0; i < GW - 1; i++) {
        const vis = Math.min(seen(i, j), seen(i + 1, j), seen(i + 1, j + 1), seen(i, j + 1));
        if (vis < 0.05) continue;
        const c = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
        const corners = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]];
        const hits = [];
        for (let e = 0; e < 4; e++) {
          const a = c[e] - level.p;
          const b = c[(e + 1) % 4] - level.p;
          if ((a < 0) !== (b < 0)) {
            const t = a / (a - b);
            const [ai, aj] = corners[e];
            const [bi, bj] = corners[(e + 1) % 4];
            hits.push({ e, at: point(ai + (bi - ai) * t, aj + (bj - aj) * t) });
          }
        }
        if (hits.length < 2) continue;
        let pairs = [[hits[0], hits[1]]];
        if (hits.length === 4) {
          // saddle: if the centre is on the same side as the top left corner, those two join up
          const centre = (c[0] + c[1] + c[2] + c[3]) / 4;
          const joined = centre < level.p === c[0] < level.p;
          if (joined) pairs = [[hits[0], hits[1]], [hits[2], hits[3]]];
          else pairs = [[hits[3], hits[0]], [hits[1], hits[2]]];
        }
        const path = paths[Math.min(4, Math.floor(vis * 5))];
        for (const [a, b] of pairs) {
          path.moveTo(...a.at);
          path.lineTo(...b.at);
        }
      }
    }
    ctx.lineWidth = level.width;
    paths.forEach((path, n) => {
      ctx.strokeStyle = `rgba(255,255,255,${(level.alpha * (n + 0.5)) / 5})`;
      ctx.stroke(path);
    });
  }
}

function drawDots(ctx) {
  ctx.globalAlpha = live ? 1 : 0.45;
  for (const o of dots) {
    const [x, y] = px(o.x, o.y);
    ctx.beginPath();
    if (o.role === "ball") {
      ctx.arc(x, y, 6, 0, 2 * Math.PI);
      ctx.fillStyle = "#fff";
      ctx.fill();
      ctx.strokeStyle = "#000";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x, y, 11, 0, 2 * Math.PI);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      continue;
    }
    ctx.arc(x, y, o.role === "goalkeeper" ? 12 : 10, 0, 2 * Math.PI);
    if (o.role === "referee") {
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "#8f8f8f";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.setLineDash([]);
    } else if (o.team === "right") {
      // right team: hollow ring
      ctx.fillStyle = "#000";
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = o.role === "goalkeeper" ? 6 : 4;
      ctx.stroke();
    } else {
      // left team: solid white (grey if the team is unknown)
      ctx.fillStyle = o.team === "left" ? "#fff" : "#555";
      ctx.fill();
      ctx.strokeStyle = "#000";
      ctx.lineWidth = o.role === "goalkeeper" ? 4 : 2;
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

function draw(ctx) {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  drawField(ctx);
  drawContours(ctx);
  drawLines(ctx);
  drawDots(ctx);
  if (!live) {
    ctx.font = "500 15px ui-monospace, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.fillStyle = "#8f8f8f";
    ctx.fillText(mainView ? "NO PITCH FOUND · LAST VIEW" : "REPLAY · LAST VIEW", ctx.canvas.width - PAD, PAD - 14);
  }
}

export function startPitch(canvas) {
  const ctx = canvas.getContext("2d");
  let last = performance.now();
  const frame = (now) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    const kf = 1 - Math.exp(-dt / FIELD_EASE);
    for (let k = 0; k < GW * GH; k++) {
      shown.p[k] += (target.p[k] - shown.p[k]) * kf;
      shown.a[k] += (target.a[k] - shown.a[k]) * kf;
    }
    const kd = 1 - Math.exp(-dt / DOT_EASE);
    for (const o of dots) {
      o.x += (o.tx - o.x) * kd;
      o.y += (o.ty - o.y) * kd;
    }
    draw(ctx);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
