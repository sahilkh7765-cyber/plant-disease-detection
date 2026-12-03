// In-browser inference with onnxruntime-web.
// Preprocessing mirrors the PyTorch eval transform: resize short side to 256, center-crop 224, ImageNet normalise.

const RESIZE = 256;
const SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const NEG_CLASS = "Not_a_leaf"; // 39th class, see src/config.py
const LOW_CONF = 0.7; // same threshold as the Python app
// bump when the model changes, so browsers don't keep using a cached old model.onnx
const MODEL_VERSION = "39cls-v1";

let session = null;
let classNames = [];

const $ = (id) => document.getElementById(id);

function pretty(name) {
  // "Tomato___Early_blight" -> "Tomato - Early blight"
  if (name === NEG_CLASS) return "Not a leaf / unsupported";
  const [plant, disease = ""] = name.split("___");
  return `${plant.replaceAll("_", " ")} - ${disease.replaceAll("_", " ")}`.trim();
}

function toTensor(img) {
  // crop region in source pixels that matches Resize(256) + CenterCrop(224)
  const scale = RESIZE / Math.min(img.naturalWidth, img.naturalHeight);
  const crop = SIZE / scale;
  const sx = (img.naturalWidth - crop) / 2;
  const sy = (img.naturalHeight - crop) / 2;

  const canvas = document.createElement("canvas");
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, sx, sy, crop, crop, 0, 0, SIZE, SIZE);
  const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;

  // RGBA (HWC, 0-255) -> normalised float32 NCHW
  const n = SIZE * SIZE;
  const data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      data[c * n + i] = (rgba[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  }
  return new ort.Tensor("float32", data, [1, 3, SIZE, SIZE]);
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

async function classify(img) {
  const output = await session.run({ input: toTensor(img) });
  const probs = softmax(Array.from(output.logits.data));
  return probs
    .map((p, i) => ({ name: classNames[i], p }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 3);
}

function warningFor(top) {
  if (top[0].name === NEG_CLASS) return "This doesn't look like one of the 38 supported leaf classes.";
  if (top[0].p < LOW_CONF) return "Low confidence: this may not be a supported leaf or crop.";
  return "";
}

function showResults(top) {
  const warning = warningFor(top);
  $("results").innerHTML = (warning ? `<p class="warning">⚠️ ${warning}</p>` : "") + top
    .map(({ name, p }) => `
      <div class="row">
        <div class="name"><span>${pretty(name)}</span><strong>${(p * 100).toFixed(1)}%</strong></div>
        <div class="bar"><span style="width:${(p * 100).toFixed(1)}%"></span></div>
      </div>`)
    .join("");
}

function showPreview(src) {
  $("preview").src = src;
  $("preview").hidden = false;
  $("placeholder").hidden = true;
}

function setStatus(text) {
  $("results").innerHTML = `<p id="status">${text}</p>`;
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not read that image."));
    img.src = src;
  });
}

async function handleSource(src) {
  if (!session) return;
  try {
    const img = await loadImage(src);
    showPreview(src);
    setStatus("Analysing…");
    showResults(await classify(img));
  } catch (err) {
    setStatus(err.message);
  }
}

function handleFile(file) {
  if (file && file.type.startsWith("image/")) handleSource(URL.createObjectURL(file));
}

function setupUI() {
  $("file").addEventListener("change", (e) => handleFile(e.target.files[0]));
  const drop = $("drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    handleFile(e.dataTransfer.files[0]);
  });
  for (const ex of $("examples").querySelectorAll("img")) {
    ex.addEventListener("click", () => handleSource(ex.src));
  }
}

// ?test=<image url> runs one prediction and writes JSON to the page (used for headless testing)
async function runTestMode(src) {
  const img = await loadImage(src);
  showPreview(src);
  const top = await classify(img);
  $("test-output").textContent = JSON.stringify(top); // stays hidden, read via --dump-dom
  showResults(top);
}

async function init() {
  setupUI();
  try {
    classNames = await (await fetch(`class_names.json?v=${MODEL_VERSION}`)).json();
    session = await ort.InferenceSession.create(`model.onnx?v=${MODEL_VERSION}`, { executionProviders: ["wasm"] });
    setStatus("Model ready. Upload a leaf image or click an example.");
    const test = new URLSearchParams(location.search).get("test");
    if (test) await runTestMode(test);
  } catch (err) {
    setStatus(`Failed to load the model: ${err.message}`);
    $("test-output").textContent = `ERROR: ${err.message}`;
  }
}

init();
