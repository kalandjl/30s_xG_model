import "./style.css";
import { startPitch, territory, updatePitch } from "./pitch.js";

const W = 1920; // the server sends boxes in 1920x1080 coords
const BOX_COLOUR = { left: "#fff", right: "#000" }; // anyone without a team is grey
const $ = (id) => document.getElementById(id);

// ---------- controls ----------

$("source").onchange = () => {
  const file = $("source").value === "file";
  $("path").hidden = !file;
  $("crop").hidden = file;
};

$("start").onclick = async () => {
  let body = { source: "screen", crop: $("crop").value.trim() || null };
  if ($("source").value === "file") body = { source: $("path").value.trim(), crop: null };
  await fetch("/api/start", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  refreshStatus();
};

$("stop").onclick = async () => {
  await fetch("/api/stop", { method: "POST" });
  refreshStatus();
};

for (const side of ["left", "right"]) {
  const input = $(`name-${side}`);
  input.value = localStorage.getItem(`name-${side}`) || input.value;
  input.oninput = () => localStorage.setItem(`name-${side}`, input.value);
}

$("swap").onclick = () => {
  const [a, b] = [$("name-left").value, $("name-right").value];
  $("name-left").value = b;
  $("name-right").value = a;
  localStorage.setItem("name-left", b);
  localStorage.setItem("name-right", a);
};

async function refreshStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    $("status").textContent = s.running ? "recording" : "stopped";
    $("status").className = `pill ${s.running ? "on" : ""}`;
    $("error").hidden = !s.error;
    $("error").textContent = s.error || "";
  } catch {
    $("status").textContent = "server offline";
    $("status").className = "pill bad";
  }
}
refreshStatus();
setInterval(refreshStatus, 2000);

// ---------- live updates ----------

function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onmessage = (e) => render(JSON.parse(e.data));
  ws.onclose = () => setTimeout(connect, 1000);
}
connect();
startPitch($("pitch"));

function render(m) {
  drawFrame(m);
  updatePitch(m);
  if (m.chart) drawChart(m.chart);

  for (const side of ["left", "right"]) {
    $(`xg-${side}`).textContent = m.xg[side].toFixed(2);
    $(`total-${side}`).textContent = m.totals[side].toFixed(2);
  }
  const share = territory();
  if (share !== null) {
    $("territory-bar").style.width = `${share * 100}%`;
    $("territory-left").textContent = `${Math.round(share * 100)}%`;
    $("territory-right").textContent = `${Math.round((1 - share) * 100)}%`;
  }
  setPill($("view"), m.main_view, "main camera", "replay / cutaway");
  setPill($("camera"), m.camera, "pitch found", "no pitch");
  $("timing").textContent = `${m.fps.toFixed(1)} fps`;
  const mins = Math.floor(m.t / 60);
  $("clock").textContent = `${mins}:${String(Math.floor(m.t % 60)).padStart(2, "0")} into recording`;
}

function setPill(el, ok, yes, no) {
  el.textContent = ok ? yes : no;
  el.className = `pill ${ok ? "on" : "bad"}`;
}

// ---------- broadcast frame + boxes ----------

const frameImage = new Image();

function drawFrame(m) {
  const canvas = $("frame");
  const ctx = canvas.getContext("2d");
  frameImage.onload = () => {
    ctx.drawImage(frameImage, 0, 0, canvas.width, canvas.height);
    const s = canvas.width / W;
    // left team white, right team black with a white edge, referees dashed grey, ball circled
    for (const o of m.objects) {
      const [x1, y1, x2, y2] = o.box.map((v) => v * s);
      if (o.role === "ball") {
        ctx.beginPath();
        ctx.arc((x1 + x2) / 2, (y1 + y2) / 2, Math.max(6, (x2 - x1) / 2 + 3), 0, 2 * Math.PI);
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.stroke();
        continue;
      }
      const box = (colour, width) => {
        ctx.strokeStyle = colour;
        ctx.lineWidth = width;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      };
      ctx.setLineDash(o.role === "referee" ? [4, 3] : []);
      if (o.team === "right") box("#fff", 4); // white edge so black boxes show on dark kits
      box(BOX_COLOUR[o.team] || "#8f8f8f", 2);
      ctx.setLineDash([]);
    }
  };
  frameImage.src = m.frame;
}

// ---------- chart ----------

function drawChart(points) {
  const ctx = $("chart").getContext("2d");
  const { width: w, height: h } = ctx.canvas;
  ctx.clearRect(0, 0, w, h);
  if (!points.length) return;

  const top = Math.max(0.1, ...points.map((p) => Math.max(p.left, p.right))) * 1.1;
  const last = points[points.length - 1].t;
  const span = Math.min(600, Math.max(60, last - points[0].t));
  const x = (t) => ((t - (last - span)) / span) * (w - 50) + 45;
  const y = (v) => h - 20 - (v / top) * (h - 30);

  ctx.strokeStyle = "#262626";
  ctx.fillStyle = "#8f8f8f";
  ctx.font = "11px ui-monospace, Menlo, monospace";
  ctx.lineWidth = 1;
  for (const v of [0, top / 2, top]) {
    ctx.beginPath();
    ctx.moveTo(45, y(v));
    ctx.lineTo(w, y(v));
    ctx.stroke();
    ctx.fillText(v.toFixed(2), 4, y(v) + 4);
  }

  ctx.lineWidth = 2;
  for (const side of ["left", "right"]) {
    ctx.strokeStyle = side === "left" ? "#fff" : "#8f8f8f";
    ctx.setLineDash(side === "left" ? [] : [6, 4]);
    ctx.beginPath();
    for (const p of points) ctx.lineTo(x(p.t), y(p[side])); // the first lineTo just starts the line
    ctx.stroke();
  }
  ctx.setLineDash([]);
}
