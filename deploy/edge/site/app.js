/**
 * Recycling Vision — front-end.
 *
 * The browser never talks to SageMaker directly: it POSTs to the API Gateway
 * route created by deploy/edge/deploy_edge.py, which forwards to a Lambda that
 * holds the (scoped) AWS credentials. No AWS key exists in this file.
 *
 * Images are downscaled here before upload, so a 4 MB phone photo becomes
 * ~200 KB: faster round-trip and comfortably under the 5 MB request limit.
 */

const cfg = window.APP_CONFIG || {};
const DETECT_URL = cfg.detectUrl || "";
const HEALTH_URL = cfg.healthUrl || "";
const MAX_SIDE = 1280;
const JPEG_QUALITY = 0.85;

const CLASS_COLORS = {
  paper: "#ffd166",
  plastic: "#48e0a0",
  glass: "#4aa8ff",
  metal: "#ff8c5a",
};

const el = (id) => document.getElementById(id);
const dropzone = el("dropzone");
const fileInput = el("file");
const detectBtn = el("detect");
const clearBtn = el("clear");
const canvas = el("canvas");
const ctx = canvas.getContext("2d");
const stage = document.querySelector(".stage");
const statusBox = el("status");
const statusText = el("status-text");
const modelVersion = el("model-version");
const metrics = el("metrics");
const table = el("table");
const tbody = el("tbody");
const emptyMsg = el("empty");

let currentImage = null; // HTMLImageElement of the downscaled photo

/* ------------------------------------------------------------------ status */

function setStatus(kind, text) {
  statusBox.className = `status status--${kind}`;
  statusText.textContent = text;
}

async function checkHealth() {
  if (!HEALTH_URL) {
    setStatus("error", "config.js is missing — run deploy_edge.py");
    return;
  }
  try {
    const res = await fetch(HEALTH_URL, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    setStatus("ok", `Service online — endpoint ${data.endpoint} (${data.region})`);
    el("backend-info").textContent =
      `endpoint: ${data.endpoint} · region: ${data.region} · api: ${new URL(DETECT_URL).host}`;
  } catch (err) {
    setStatus("error", `Service unavailable: ${err.message}`);
  }
}

/* ------------------------------------------------------------- image input */

function downscale(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("could not read the file"));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error("not a valid image"));
      img.onload = () => {
        const scale = Math.min(1, MAX_SIDE / Math.max(img.width, img.height));
        canvas.width = Math.round(img.width * scale);
        canvas.height = Math.round(img.height * scale);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

        const scaled = new Image();
        scaled.onload = () => resolve(scaled);
        scaled.onerror = () => reject(new Error("could not downscale the image"));
        scaled.src = canvas.toDataURL("image/jpeg", JPEG_QUALITY);
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

async function handleFile(file) {
  if (!file) return;
  try {
    setStatus("loading", "Preparing image…");
    currentImage = await downscale(file);
    stage.classList.add("has-image");
    metrics.hidden = true;
    table.hidden = true;
    emptyMsg.hidden = true;
    detectBtn.disabled = false;
    clearBtn.disabled = false;
    setStatus("idle", `Ready — ${canvas.width}×${canvas.height} px (resized in browser)`);
  } catch (err) {
    setStatus("error", `Could not read the image: ${err.message}`);
  }
}

/* ----------------------------------------------------------------- detect */

function drawBoxes(detections) {
  // redraw the downscaled photo, then overlay the boxes
  ctx.drawImage(currentImage, 0, 0, canvas.width, canvas.height);
  const fontPx = Math.max(13, Math.round(canvas.width / 42));
  const lineW = Math.max(2, Math.round(canvas.width / 320));
  ctx.font = `600 ${fontPx}px ui-monospace, Menlo, Consolas, monospace`;
  ctx.textBaseline = "top";

  detections.forEach((det) => {
    const [x1, y1, x2, y2] = det.box;
    const color = CLASS_COLORS[det.class] || "#48e0a0";

    ctx.strokeStyle = color;
    ctx.lineWidth = lineW;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const label = `${det.class} ${det.score.toFixed(2)}`;
    const pad = fontPx * 0.35;
    const w = ctx.measureText(label).width + pad * 2;
    const h = fontPx + pad * 2;
    const ly = Math.max(0, y1 - h);
    ctx.fillStyle = color;
    ctx.fillRect(x1, ly, w, h);
    ctx.fillStyle = "#04231a";
    ctx.fillText(label, x1 + pad, ly + pad);
  });
}

function renderTable(detections) {
  tbody.innerHTML = "";
  detections.forEach((det, i) => {
    const color = CLASS_COLORS[det.class] || "#48e0a0";
    const tr = document.createElement("tr");
    tr.innerHTML =
      `<td>${i + 1}</td>` +
      `<td><span class="swatch" style="background:${color}"></span>${det.class}</td>` +
      `<td>${det.score.toFixed(3)}</td>` +
      `<td>${det.box.join(", ")}</td>`;
    tbody.appendChild(tr);
  });
}

async function detect() {
  if (!currentImage) return;
  detectBtn.disabled = true;
  setStatus("loading", "Detecting… (the first call wakes the endpoint up)");
  try {
    const base64 = canvas.toDataURL("image/jpeg", JPEG_QUALITY).split(",", 2)[1];
    const res = await fetch(DETECT_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64: base64 }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    const detections = data.detections || [];
    drawBoxes(detections);
    el("m-total").textContent = Math.round(data.total_ms || 0);
    el("m-endpoint").textContent = Math.round(data.endpoint_ms || 0);
    el("m-count").textContent = detections.length;
    el("model-version").textContent = "model: " + (data.model_version || "unknown");
    metrics.hidden = false;

    if (detections.length) {
      renderTable(detections);
      table.hidden = false;
      emptyMsg.hidden = true;
      setStatus("ok", `Detected ${detections.length} object(s) in ${Math.round(data.total_ms)} ms`);
    } else {
      table.hidden = true;
      emptyMsg.hidden = false;
      setStatus("ok", `No waste detected (${Math.round(data.total_ms)} ms)`);
    }
  } catch (err) {
    setStatus("error", `Detection failed: ${err.message}`);
  } finally {
    detectBtn.disabled = false;
  }
}

function clearAll() {
  currentImage = null;
  fileInput.value = "";
  canvas.width = 640;
  canvas.height = 420;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  stage.classList.remove("has-image");
  detectBtn.disabled = true;
  clearBtn.disabled = true;
  metrics.hidden = true;
  table.hidden = true;
  emptyMsg.hidden = true;
  setStatus("idle", "Ready for a new photo");
}

/* ----------------------------------------------------------------- events */

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("is-over");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-over"));
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("is-over");
  const file = event.dataTransfer && event.dataTransfer.files[0];
  if (file) handleFile(file);
});
fileInput.addEventListener("change", (event) => handleFile(event.target.files[0]));
detectBtn.addEventListener("click", detect);
clearBtn.addEventListener("click", clearAll);

checkHealth();
