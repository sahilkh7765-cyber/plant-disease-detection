// In-browser inference with onnxruntime-web, three models (A: 38 classes, B: 39 with "Not a leaf",
// C: 38 classes, field-tuned experiment).
// Preprocessing mirrors the PyTorch eval transform: resize short side to 256, center-crop 224, ImageNet normalise.

const RESIZE = 256;
const SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const NEG_CLASS = "Not_a_leaf"; // 39th class, see src/config.py
const LOW_CONF = 0.7; // same threshold as the Python app
// bump when a model changes, so browsers don't keep using a cached old .onnx file
const MODEL_VERSION = "3models-v1";

const MODELS = {
  A: { label: "Model A: 38 classes", onnx: "model_38.onnx", classes: "class_names_38.json" },
  B: { label: "Model B: 39 classes (rejects non-leaves)", onnx: "model_39.onnx", classes: "class_names_39.json" },
  // C has the same 38 labels as A, so it shares A's class list
  C: { label: "Model C: 38 classes, field-tuned experiment", onnx: "model_38_field.onnx", classes: "class_names_38.json" },
};
const loaded = {}; // key -> Promise<{ session, classNames }>, loaded lazily on first use
let currentSrc = null;

const $ = (id) => document.getElementById(id);

function pretty(name) {
  // "Tomato___Early_blight" -> "Tomato - Early blight"
  if (name === NEG_CLASS) return "Not a leaf / unsupported";
  const [plant, disease = ""] = name.split("___");
  return `${plant.replaceAll("_", " ")} - ${disease.replaceAll("_", " ")}`.trim();
}

function loadModel(key) {
  if (!loaded[key]) {
    const m = MODELS[key];
    loaded[key] = (async () => {
      const classNames = await (await fetch(`${m.classes}?v=${MODEL_VERSION}`)).json();
      const session = await ort.InferenceSession.create(`${m.onnx}?v=${MODEL_VERSION}`, { executionProviders: ["wasm"] });
      return { session, classNames };
    })();
    loaded[key].catch(() => delete loaded[key]); // allow a retry after a failed download
  }
  return loaded[key];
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

async function classify(key, img) {
  const { session, classNames } = await loadModel(key);
  const output = await session.run({ input: toTensor(img) });
  const probs = softmax(Array.from(output.logits.data));
  return probs
    .map((p, i) => ({ name: classNames[i], p }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 3);
}

function warningFor(top) {
  if (top[0].name === NEG_CLASS) return "Not a leaf / unsupported: this doesn't look like one of the 38 supported leaf classes.";
  if (top[0].p < LOW_CONF) return "Low confidence: this may not be a supported leaf or crop.";
  return "";
}

function resultsHTML(top) {
  const warning = warningFor(top);
  return (warning ? `<p class="warning">⚠️ ${warning}</p>` : "") + top
    .map(({ name, p }) => `
      <div class="row">
        <div class="name"><span>${pretty(name)}</span><strong>${(p * 100).toFixed(1)}%</strong></div>
        <div class="bar"><span style="width:${(p * 100).toFixed(1)}%"></span></div>
      </div>`)
    .join("");
}

function selectedKeys() {
  const mode = document.querySelector('input[name="mode"]:checked').value;
  return mode === "all" ? Object.keys(MODELS) : [mode];
}

// show one results card per selected model
function layoutPanels(keys) {
  for (const key of Object.keys(MODELS)) $(`panel-${key}`).hidden = !keys.includes(key);
  $("results-grid").dataset.count = keys.length; // CSS lays out 1 or 3 columns
}

function setStatus(keys, text) {
  for (const key of keys) $(`results-${key}`).innerHTML = `<p class="status">${text}</p>`;
}

function showPreview(src) {
  $("preview").src = src;
  $("preview").hidden = false;
  $("placeholder").hidden = true;
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not read that image."));
    img.src = src;
  });
}

async function analyse(src) {
  const keys = selectedKeys();
  layoutPanels(keys);
  if (!src) return {};
  const out = {};
  try {
    const img = await loadImage(src);
    showPreview(src);
    setStatus(keys, "Analysing…");
    for (const key of keys) {
      out[key] = await classify(key, img);
      $(`results-${key}`).innerHTML = resultsHTML(out[key]);
    }
  } catch (err) {
    setStatus(keys, err.message);
  }
  return out;
}

function handleSource(src) {
  currentSrc = src;
  analyse(src);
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
  // switching model re-runs the current image
  for (const radio of document.querySelectorAll('input[name="mode"]')) {
    radio.addEventListener("change", () => analyse(currentSrc));
  }
}

// ?test=<image url>&model=A|B|C|all runs the prediction and writes JSON to the page (used for headless testing)
async function runTestMode(src, mode) {
  if (mode === "both") mode = "all"; // old test URLs from the two-model version
  const radio = document.querySelector(`input[name="mode"][value="${mode}"]`);
  if (radio) radio.checked = true;
  currentSrc = src;
  const out = await analyse(src);
  $("test-output").textContent = JSON.stringify(out); // stays hidden, read via --dump-dom
}

async function init() {
  setupUI();
  const keys = selectedKeys();
  layoutPanels(keys);
  try {
    setStatus(keys, "Loading model…");
    await Promise.all(keys.map(loadModel));
    setStatus(keys, "Model ready. Upload a leaf image or click an example.");
    const params = new URLSearchParams(location.search);
    if (params.get("test")) await runTestMode(params.get("test"), params.get("model") || "all");
  } catch (err) {
    setStatus(keys, `Failed to load the model: ${err.message}`);
    $("test-output").textContent = `ERROR: ${err.message}`;
  }
}

init();
