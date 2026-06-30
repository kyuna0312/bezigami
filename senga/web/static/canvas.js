// Senga collaborative canvas: replay AI strokes, draw/erase human strokes,
// export. One stroke list holds both sources (the shared-canvas thesis).
const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");

let strokes = [];      // {id, source, points:[[x,y]], width, color:[r,g,b,a]}
let revealed = Infinity; // how many strokes are visible (for replay scrub)
let drawing = null;    // in-progress human stroke

const hexToRgba = (hex) => {
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, 1];
};
const rgbaToCss = (c) =>
  `rgba(${Math.round(c[0]*255)},${Math.round(c[1]*255)},${Math.round(c[2]*255)},${c[3]})`;

function strokePath(s) {
  const p = new Path2D();
  const pts = s.points;
  if (!pts.length) return p;
  p.moveTo(pts[0][0], pts[0][1]);
  if (s.source === "ai" && pts.length === 4) {
    p.bezierCurveTo(pts[1][0], pts[1][1], pts[2][0], pts[2][1], pts[3][0], pts[3][1]);
  } else {
    for (let i = 1; i < pts.length; i++) p.lineTo(pts[i][0], pts[i][1]);
  }
  return p;
}

function render() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const limit = Math.min(revealed, strokes.length);
  for (let i = 0; i < limit; i++) {
    const s = strokes[i];
    ctx.strokeStyle = rgbaToCss(s.color);
    ctx.lineWidth = s.width;
    ctx.stroke(strokePath(s));
  }
  if (drawing) {
    ctx.strokeStyle = rgbaToCss(drawing.color);
    ctx.lineWidth = drawing.width;
    ctx.stroke(strokePath(drawing));
  }
}

function setCanvasSize(n) {
  canvas.width = n; canvas.height = n;
  $("scrub").max = strokes.length;
  render();
}

// --- server: request a drawing -------------------------------------------
$("draw").onclick = async () => {
  const file = $("image").files[0];
  if (!file) { alert("pick an image first"); return; }
  const fd = new FormData();
  fd.append("image", file);
  fd.append("strokes", $("strokes").value);
  fd.append("iters", $("iters").value);
  fd.append("canvas", $("canvas-size").value);
  fd.append("backend", $("backend").value);
  fd.append("anilines_mode", "basic");

  $("status").textContent = "starting…";
  const r = await fetch("/draw", { method: "POST", body: fd });
  if (!r.ok) { $("status").textContent = "error: " + (await r.text()); return; }
  const { job_id } = await r.json();
  subscribe(job_id);
};

// --- server: subscribe to a job's stream (shared by Draw + Generate) -----
function subscribe(job_id) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/${job_id}`);
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "status") {
      $("status").textContent = m.stage === "generating" ? "generating image…" : m.stage;
    } else if (m.type === "progress") {
      $("status").textContent = `optimizing… step ${m.step} loss ${m.loss.toFixed(4)}`;
    } else if (m.type === "strokes") {
      setCanvasSize(m.canvas);
      strokes = m.strokes;
      revealed = 0;                 // start hidden, then play
      $("scrub").max = strokes.length;
      $("status").textContent = `done — ${strokes.length} AI strokes`;
      playReplay();
    } else if (m.type === "error") {
      $("status").textContent = "error: " + m.message;
    }
  };
}

// --- server: generate from a text prompt (Mode B) ------------------------
$("generate").onclick = async () => {
  const prompt = $("prompt").value.trim();
  if (!prompt) { alert("type a prompt first"); return; }
  const fd = new FormData();
  fd.append("prompt", prompt);
  fd.append("strokes", $("strokes").value);
  fd.append("iters", $("iters").value);
  fd.append("canvas", $("canvas-size").value);
  fd.append("backend", $("backend").value);
  fd.append("anilines_mode", "basic");
  fd.append("t2i_backend", $("t2i-backend").value);
  fd.append("seed", "0");

  $("status").textContent = "starting…";
  const r = await fetch("/draw_text", { method: "POST", body: fd });
  if (!r.ok) { $("status").textContent = "error: " + (await r.text()); return; }
  const { job_id } = await r.json();
  subscribe(job_id);
};

// --- replay --------------------------------------------------------------
function playReplay() {
  revealed = 0;
  const tick = () => {
    revealed = Math.min(revealed + 2, strokes.length);
    $("scrub").value = revealed;
    render();
    if (revealed < strokes.length) requestAnimationFrame(tick);
  };
  tick();
}
$("play").onclick = playReplay;
$("scrub").oninput = (e) => { revealed = +e.target.value; render(); };

// --- human drawing -------------------------------------------------------
const tool = () => document.querySelector('input[name=tool]:checked').value;
const pos = (e) => {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * canvas.width / r.width,
          (e.clientY - r.top) * canvas.height / r.height];
};

canvas.addEventListener("pointerdown", (e) => {
  revealed = Infinity;             // editing shows everything
  if (tool() === "erase") { eraseAt(pos(e)); return; }
  drawing = { id: -1, source: "human", points: [pos(e)],
              width: +$("width").value, color: hexToRgba($("color").value) };
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", (e) => {
  if (tool() === "erase" && e.buttons) { eraseAt(pos(e)); return; }
  if (!drawing) return;
  drawing.points.push(pos(e));
  render();
});
canvas.addEventListener("pointerup", () => {
  if (drawing && drawing.points.length > 1) {
    drawing.id = strokes.length;
    strokes.push(drawing);
    $("scrub").max = strokes.length;
  }
  drawing = null;
  render();
});

function eraseAt([x, y]) {
  // remove the topmost stroke whose path is near the cursor
  for (let i = strokes.length - 1; i >= 0; i--) {
    ctx.lineWidth = Math.max(strokes[i].width + 6, 8);
    if (ctx.isPointInStroke(strokePath(strokes[i]), x, y)) {
      strokes.splice(i, 1);
      $("scrub").max = strokes.length;
      render();
      return;
    }
  }
}

$("undo").onclick = () => {
  for (let i = strokes.length - 1; i >= 0; i--) {
    if (strokes[i].source === "human") { strokes.splice(i, 1); break; }
  }
  $("scrub").max = strokes.length;
  render();
};

// --- export --------------------------------------------------------------
$("export-png").onclick = () => {
  revealed = Infinity; render();
  const a = document.createElement("a");
  a.download = "senga.png";
  a.href = canvas.toDataURL("image/png");
  a.click();
};

$("export-svg").onclick = () => {
  const n = canvas.width;
  const paths = strokes.map((s) => {
    const pts = s.points;
    let d = `M ${pts[0][0]} ${pts[0][1]}`;
    if (s.source === "ai" && pts.length === 4) {
      d += ` C ${pts[1][0]} ${pts[1][1]} ${pts[2][0]} ${pts[2][1]} ${pts[3][0]} ${pts[3][1]}`;
    } else {
      for (let i = 1; i < pts.length; i++) d += ` L ${pts[i][0]} ${pts[i][1]}`;
    }
    const col = rgbaToCss(s.color);
    return `<path d="${d}" fill="none" stroke="${col}" stroke-width="${s.width}" stroke-linecap="round"/>`;
  }).join("\n");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${n}" height="${n}" viewBox="0 0 ${n} ${n}">\n<rect width="${n}" height="${n}" fill="white"/>\n${paths}\n</svg>`;
  const a = document.createElement("a");
  a.download = "senga.svg";
  a.href = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  a.click();
};

render();
