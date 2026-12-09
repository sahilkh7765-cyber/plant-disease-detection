# Build journal: Plant Disease Detection

A record of how this project was actually built, in order, including the mistakes.
Every number here comes from the training/evaluation outputs, the git log or the terminal output at the time.

## 1. Overview

**Goal:** classify PlantVillage leaf photos into 38 disease/healthy classes with transfer learning, explain
predictions with Grad-CAM, and wrap it in a Gradio app that can be deployed (Docker + Hugging Face Space).

**Result:** EfficientNet-B0 reached 99.69% test accuracy (macro F1 0.9947) on a held-out split of 8,146 images,
in a 16 MB checkpoint that takes about 19 ms per image on 2 CPU threads. The numbers are real, but they only
hold for clean lab-style photos, not field photos (see Limitations).

**Time:** first commit 22:10, README commit 22:59 on 3 Dec 2026, so about 50 minutes, not counting the planning before it.
About 23 minutes of that was GPU training (three 5-epoch runs plus one rerun).

**How it was built:** I worked with Claude Code (an AI coding assistant), which wrote and ran most of the code.
I set the rules up front in `CLAUDE.md`: fixed seed, stratified 70/15/15 split, subset test before full
training, real numbers only, never handle my tokens.

## 2. Timeline

**Setup.** I checked the environment first: Python 3.12.10, torch 2.6.0+cu124, and
`torch.cuda.is_available()` returned `True`. I also checked what was missing: pytest, `datasets` and pyarrow
were not installed, and **Docker is not installed** on my laptop. I wrote a plan first (structure, run order,
commit plan), then ran `git init` and committed `.gitignore` + requirements. The `.gitignore` blocks `data/`, `outputs/`,
`venv/`, `.env` and all `*.pth` files except `models/best_model.pth`.

**Data.** I compared Hugging Face mirrors of PlantVillage (details in section 3) and picked
`BrandonFors/Plant-Diseases-PlantVillage-Dataset`. `scripts/download_data.py` reads its parquet files, decodes each
image and saves it to `data/plantvillage/<class>/`. Result: **54,305 images in 38 classes**, which matches the
original PlantVillage color set. Classes are very imbalanced: Potato healthy has 152 images, Orange Haunglongbing 5,507.

**Split.** `src/dataset.py` does a two-step stratified `train_test_split` with seed 42 and saves the result to
`outputs/split.json`: 38,013 train / 8,146 val / 8,146 test.

**Models and training code.** `src/model.py` builds MobileNetV2, ResNet18 or EfficientNet-B0 from torchvision with
ImageNet weights and a new 38-class head. `src/train.py`: AdamW (lr 1e-3), cosine schedule, mixed precision,
batch 64, keeps the checkpoint with the best val accuracy and logs the time. `--subset N` trains on a small
stratified sample, saved to a separate `outputs/<model>_subset/` folder so smoke tests can't overwrite real runs.

**Smoke tests.** One epoch on 500 images for each model, then evaluation and the comparison table.
All three ran end to end in about 25–27 s of training each. Accuracy was 43–53%, which is expected and
meaningless after 1 epoch on 500 images. The only point was to prove the pipeline works.

**Full training.** 5 epochs each, same settings, run back to back:

| Model | Val acc after epoch 1 → 5 | Best val acc | Time |
|---|---|---|---|
| MobileNetV2 | 0.9139 → 0.9932 | 0.9932 | 7.4 min (cold cache), 5.2 min (rerun) |
| ResNet18 | 0.8906 → 0.9942 | 0.9942 | 4.0 min |
| EfficientNet-B0 | 0.9740 → 0.9978 | 0.9978 | 6.3 min |

**Evaluation.** `src/evaluate.py` computes test accuracy, macro F1, a confusion matrix, checkpoint size,
and median CPU latency over 100 single-image runs. I had to redo the latency part twice (section 3).

**Grad-CAM.** I wrote my own small Grad-CAM with hooks in `src/gradcam.py` instead of adding a library. The figure
`docs/gradcam_examples.png` shows 5 test images. The heatmaps mostly sit on the lesions and the leaf, not the
background, and all 5 were predicted correctly (99.1–100% confidence).

**App.** `app.py` is a Gradio Blocks app: upload an image → top-3 label + Grad-CAM image. I tested it for real by
starting `python app.py` and calling the `/analyse` endpoint with `gradio_client` on `examples/tomato_0.jpg`.
It returned *Tomato - Early blight* at 0.99981, with *Tomato - Late blight* second, plus a heatmap file.

**Tests.** `tests/test_predict.py` checks loading, output shape, probabilities summing to 1, top-3 ordering and
the Grad-CAM output size, for all three architectures. It uses random weights so it runs on a clean clone without the
dataset. First run: **15 passed in 8.76 s**.

**Docker.** I wrote a CPU-only Dockerfile (python:3.12-slim, CPU torch wheels, non-root user, port 7860).
**I could not build or run it**, because Docker isn't installed on my machine. It's untested.

**Deployment.** When this section was first written, the plan was a Gradio Space, and it wasn't deployed yet. It was pushed to
GitHub right after. Later that evening it became a free *static* Space running the model in the browser, and then a
39-class model. See section 9.

## 3. What went wrong and how I fixed it

1. **Picking a dataset mirror.**
   *Symptom:* several PlantVillage copies on Hugging Face, with different formats and even different class counts
   (one listed 39 labels).
   *Cause:* they're re-uploads by different people.
   *Fix:* I listed the actual files in each repo. `sdmlai/plantvillage` had the right 38 folders but only
   **342 files** in total, so it was incomplete. `mohanty/PlantVillage` is a single 2.2 GB zip with all three variants (color/
   grayscale/segmented). `BrandonFors/...` had 43,456 + 10,849 = 54,305 rows and 38 class names in its card,
   so I used it. The download script checks the class and image counts at the end. Both came out right (38 / 54,305).

2. **PowerShell broke my inline Python.**
   *Symptom:* `SyntaxError: invalid syntax` at `print(rid, ->, ...)`.
   *Cause:* PowerShell 5.1 stripped the double quotes when passing a `python -c` here-string to the native exe.
   *Fix:* I put the probe code in a `.py` file and ran that instead.

3. **Missing packages.** pyarrow (needed to read the parquet files) and pytest weren't installed. I installed both and
   added pyarrow to `requirements-dev.txt`.

4. **Wrong progress bar during download.** The bar stopped at "85/218" even though all 54,305 images were saved.
   *Cause:* I used the number of parquet row groups as the total, but iterated in batches of 256.
   *Fix:* total = ceil(rows / 256). Cosmetic, but I fixed it anyway.

5. **Divide-by-zero warning in the confusion matrix** (`RuntimeWarning: invalid value encountered in divide`).
   *Cause:* in the 500-image smoke test, some classes had 0 test images, so a row sum was 0.
   *Fix:* divide by `max(row_sum, 1)`.

6. **Scary "NativeCommandError" in the training logs.**
   *Cause:* PowerShell 5.1 wraps the first stderr line (tqdm's progress output) as an error record.
   Training itself was fine. The exit code was 0 and all epochs completed. No fix needed. I just checked
   that it wasn't hiding a real error.

7. **MobileNetV2's training time was unfair.**
   *Symptom:* its first epoch took 243 s, but later epochs took about 50 s.
   *Cause:* it ran first, so it was the first run to read all 54k images from disk (cold file cache).
   *Fix:* I reran it once the cache was warm. It took 5.2 min instead of 7.4 min, and the losses and accuracies were **identical**
   (fixed seed), so only the timing changed. The table uses 5.2.

8. **CPU latency measured while the GPU was training.**
   *Symptom:* ResNet18 measured 52.3 ms and EfficientNet 24.3 ms, versus 36.0 / 18.3 ms in the idle smoke test.
   *Cause:* I evaluated those two while MobileNet was retraining in the background, and its data loading was
   using the CPU.
   *Fix:* I threw those numbers away and re-evaluated all three after training finished.

9. **Undefined CPU thread count.**
   *Symptom:* a helper script printed `torch threads: 1`, while a fresh Python process uses 8.
   *Cause:* not fully pinned down. The thread count seemed to change after CUDA/DataLoader work in the same process,
   so my latency numbers depended on what had run before.
   *Fix:* `cpu_latency_ms` now calls `torch.set_num_threads(2)` (same as a free HF CPU Space) and saves `cpu_threads`
   in `metrics.json`. The final numbers changed a bit: MobileNet 11.7 → 13.4 ms, ResNet18 35.5 → 32.6 ms,
   EfficientNet 17.5 → 19.4 ms. The ranking didn't change.

10. **Windows DataLoader crash in a throwaway script.**
    *Symptom:* `RuntimeError: An attempt has been made to start a new process before the current process has
    finished its bootstrapping phase`. The command then hung until the 10-minute timeout.
    *Cause:* my error-analysis script had no `if __name__ == "__main__":` guard. Windows uses *spawn*, so each
    DataLoader worker re-imported the script. This is exactly the rule in my CLAUDE.md, and I broke it in a
    scratch file. The project code already had the guard.
    *Fix:* I stopped the hung process, added the guard and reran it.

11. **Grad-CAM hooks: a fix made before testing, not a bug that happened.** The first draft used
    `register_full_backward_hook` and registered new hooks on every call. Before running it, I switched to a tensor
    hook (more robust with in-place ReLU/SiLU) and remove the hook after each call, so the app wouldn't stack hooks on every
    request. Tests passed on the first run after that.

12. **README claims I had to correct.** When I re-checked the analysis against the error counts, my sentence
    "corn is the most common confusion for EfficientNet and ResNet18" wasn't accurate for ResNet18. Its top single
    confusion was tomato Early → Late blight (8). I rewrote it with the exact counts.

## 4. Decisions and trade-offs

- **EfficientNet-B0 for deployment.** It had the fewest test errors (25, vs 41 for ResNet18 and 49 for MobileNetV2) and the best
  macro F1 (0.9947). It's 15.7 MB (2.7× smaller than ResNet18's 42.8 MB) and 19.4 ms on CPU (1.7× faster than
  ResNet18's 32.6 ms). MobileNetV2 is smaller and faster (8.9 MB, 13.4 ms), but it made about twice as many errors. For a web
  demo, 6 ms doesn't matter, but accuracy does. On a phone I'd probably pick MobileNetV2.
- **That dataset mirror.** It's complete (54,305 images, 38 classes), public, CC0, needs no login, and at ~850 MB of
  parquet it's much smaller than the 2.2 GB zip. Its own train/test split is ignored. I merged the files and re-split them myself.
- **One fixed split for all models.** The split is computed once with seed 42 and cached to `outputs/split.json`, so all three
  models see exactly the same train/val/test images. Otherwise, differences of a few dozen errors could just be
  luck of the split. The test set was only used after training, and the checkpoint was chosen on validation.
- **Pre-resizing images to 256 px** at download time, so the Windows DataLoader decodes smaller files. The originals
  turned out to be 256×256 already (I checked: all 54,305), so in practice nothing was resized.
- **Committing the checkpoint.** 16 MB is well under the 100 MB rule, and the app and Docker image need it.

## 5. Results

| Model | Test accuracy | Macro F1 | Size (MB) | CPU ms / image (2 threads) | Training time (min) |
|---|---|---|---|---|---|
| MobileNetV2 | 99.40% | 0.9923 | 8.9 | 13.4 | 5.2 |
| ResNet18 | 99.50% | 0.9927 | 42.8 | 32.6 | 4.0 |
| EfficientNet-B0 | 99.69% | 0.9947 | 15.7 | 19.4 | 6.3 |

Test set: 8,146 images. GPU: RTX 4070 Laptop. CPU: Ryzen 9 8945H.

Most confused classes (test set):
- MobileNetV2 (49 errors): Tomato Spider mites → Target spot **21**, Corn Northern Leaf Blight → Gray leaf spot 6,
  Tomato Late → Early blight 4
- ResNet18 (41 errors): Tomato Early → Late blight **8**, Corn NLB ↔ Gray leaf spot 4 + 4
- EfficientNet-B0 (25 errors): Corn NLB ↔ Gray leaf spot 6 + 3, Tomato Late ↔ Early blight 3 + 2

Honest read: all three are above 99%, and the gaps are a few dozen images from a single seed, so I wouldn't call the
ranking final. The errors make sense, because they're mostly between diseases that look alike on the same crop. The one
odd result is MobileNetV2 confusing spider mites with target spot 21 times. ResNet18 did it twice, and for
EfficientNet-B0 it wasn't in the top 5 confusions, so at most once.
I haven't looked into why.

## 6. Limitations I found

- **Lab backgrounds.** Every image is one leaf on a plain background. The original PlantVillage paper reported about 31%
  accuracy on images from other sources. I have no field photos in my test set, so 99.7% says nothing about real
  farm use.
- **Possible near-duplicate leakage.** PlantVillage has several photos of the same leaf. I used a random stratified
  split, not a split grouped by leaf (the `mohanty/PlantVillage` repo has a `leaf-map.json` that would allow one), so test scores are
  probably a bit optimistic.
- **Single seed, 5 epochs, no tuning.** No error bars.
- **Closed set.** It always picks one of 38 classes, even for a non-leaf image.
- **Docker untested.** I couldn't build it locally.

## 7. What I'd do next

- Test on real field photos (e.g. the PlantDoc dataset) to measure the gap, then fine-tune on field images.
- Re-split by leaf using `leaf-map.json` and see how much accuracy drops.
- Run 3+ seeds per model and report mean ± std.
- Export to ONNX (and TFLite for MobileNetV2) and measure speed on a phone.
- Dig into MobileNetV2's spider mites → target spot errors with Grad-CAM.
- ~~Add an "unknown / not a leaf" rejection.~~ Done as a 39th class + 0.70 warning (section 9). A real out-of-distribution
  method and a field-photo test set are still to do.

## 8. Lessons learned

- **Check the data, not the dataset card.** One mirror looked right (38 folders) but had 342 files. Counting the files
  and comparing with the known total (54,305) caught it.
- **Benchmark on a quiet machine.** ResNet18 measured 52.3 ms while training was running, against 32.6 ms in the final
  run, about 60% too high. Run order matters too: the first run paid the cold-disk cost.
- **Pin anything that affects a measurement** (seed, split, thread count), and save it next to the result.
- **On Windows, every script that uses DataLoader workers needs `if __name__ == "__main__":`.** That includes quick
  throwaway scripts.
- **Smoke-test with `--subset` first.** A 30-second run showed the whole train → evaluate → compare pipeline
  worked before I spent 18 minutes of GPU time.
- **Re-read my own claims against the numbers** before publishing. I found one sentence in my README that wasn't true.

## 9. Updates after the first version

### 3 Dec 2026, ~23:00–23:10: static in-browser demo
Hugging Face now needs a paid plan for Gradio/Docker Spaces, so I switched to a free **static** Space.
- Exported EfficientNet-B0 to ONNX (opset 17, 15.5 MB). Against PyTorch on 5 test images: same top-1, max diff 1.96e-05 (logits).
- `space_static/` runs it with onnxruntime-web. I tested it in headless Chrome: on the 3 examples, the probabilities match PyTorch within 2.4e-07.
- **Gotcha:** on a 640×480 photo, the browser gave 98.8% vs 99.8% in PyTorch (same top-3). The browser canvas resizes differently from PIL.
  I put this in the README.
- Deployed and checked the live site. (The Space also has a leftover `style.css` from HF's template. Harmless.)

### 3–4 Dec 2026, 23:40–00:45: 39th class "Not a leaf / unsupported"
**Why:** a red sports car came out as *Tomato healthy*. I first noted 56.5% from the browser demo. Re-measured in PyTorch it was
62.3%, and the potato field photo was 54.6% (64.8% in the browser). I checked it: **the browser numbers exactly reproduce mine**,
so the whole gap is the resizing difference above.

**Negative data (6,044 images, never committed):** COCO 2,500, DTD 1,200, Flowers-102 1,600, Folio 519, Swedish Leaf 225.
I removed anything that could show one of the 14 crops: 666 COCO images (labels/captions) and 6 Folio species.

**What went wrong:**
1. **Flavia: HTTP 403.** SourceForge refused all three download URLs (the body just said `no`). I didn't try to get around it,
   and dropped the source. That lost ~1,600 planned plain-background leaves.
2. **The official Oxford server was very slow** (~80–100 KB/s, so ~3 h for DTD + Flowers). With my OK, I switched to HF mirrors and
   checked that their counts match the official ones exactly (5,640 and 8,189). My first speed test was wrong: I forgot `curl -L`,
   so I measured a 343-byte redirect page.
3. **Flowers mirror crashed my script:** `TypeError: 'NoneType' object is not subscriptable`. The parquet files have no HF
   metadata, and that's where I read class names from. I added a fallback to the HF dataset-viewer API. Its labels were just numbers,
   so I checked the 102 real names from another mirror. None is a crop.
4. **Killing the first download run lost COCO's manifest rows.** The manifest is only written at the end. I re-ran COCO from the zip
   that was already on disk. I checked that the server answered 416, so it didn't download 778 MB again. Fixed seed, so it saved the same images.
5. **Browser cache served the old model** during local testing. The car still showed *Tomato healthy*, and a stale screenshot fooled me
   at first. Fix: the model and class list now load from versioned URLs (`?v=39cls-v1`), so visitors also get the new model.

**Setup:** the leaf split was left unchanged (checked SHA-256 before and after). Negatives: 500 held out first, then capped at
3 × average leaf class = 4,287 → 3,000 / 643 / 644. EfficientNet-B0 only, same settings. Training took 7.0 min; the best checkpoint
was from epoch 4 (val 99.49%).

**Before → after (real numbers from `outputs/*/rejection.json`):**
- Leaf accuracy 99.69% → **99.55%**, macro F1 0.9947 → 0.9921 (25 → 37 errors; new ones are mostly potato late blight → tomato late
  blight). A small drop, and with one seed I can't separate it from noise.
- Leaves predicted "Not a leaf": 0 of 8,146.
- Held-out negatives confidently called a crop: **32.6% → 0.6%** (3 of 500: an elephant, a scaly texture, a painting).
- Sports car: *Tomato healthy* 62.3% → *Not a leaf* 99.99%.
- **Potato field photo: *Potato early blight* 54.6% → *Not a leaf* 99.99%.** It was right before, and it's wrong now.

**What I learned from it:**
- A negative class can turn into "doesn't look like my training photos". 0 of 8,146 lab leaves were rejected, but the one
  real field photo was. The held-out negatives come from the same sources as the training ones, so 99.2% rejection is optimistic.
- A confidence threshold is not out-of-distribution detection. The old model was ≥ 70% sure on a third of the random images.
- When a test result looks too familiar, suspect caching before believing it.

### 9 Dec 2026: both models in one app, and a small field-photo test
**Why:** neither model is clearly better. Model A (38 classes) names a disease for anything, even a car. Model B (39 classes)
rejects unrelated images but also rejected my potato field photo. So I ship both and show the difference instead of hiding it.

**What I did (no retraining):**
- Kept both checkpoints: `models/model_38.pth` (Model A, copied from `outputs/efficientnet/best.pth`) and `models/model_39.pth`
  (Model B, renamed from `best_model.pth`). I checked the SHA-256 of both against their sources.
- Gradio app: Model A / Model B / Compare both, with top-3, the 0.70 warning and Grad-CAM for each model, plus an honest note.
  `compare_models()` and `warning_text()` now live in `src/predict.py`, so the app and the field test share the same logic.
- Browser demo: the same selector. Both models are exported to ONNX and load lazily from versioned URLs (`?v=2models-v1`).
  ONNX vs PyTorch: Model A 5/5 same top-1, max difference 1.96e-05 (logits) / 3.93e-06 (probabilities). Model B 7/7, 1.81e-05 / 6.56e-07.
- `scripts/field_test.py`: runs both models on the photos in `test_images/` (git-ignored, never committed) and writes
  `outputs/field_test.csv`. The true label comes from the filename.

**Field test (small and informal, not a benchmark):** 7 web photos of supported crops + the sports car.
- **Crop photos (n = 7):** Model A correct 4, wrong 3 (3 of the correct ones were below 0.70). Model B correct 0, rejected 6, wrong 1.
- **Sports car (n = 1):** Model B rejected it; Model A said *Tomato healthy*.
- **Stands out:** the only photo that was *not* rejected by Model B is the one that looks most like PlantVillage (a single tomato leaf on
  a white surface), and both models got that one wrong. This fits my hypothesis that "Not a leaf" learned "not a PlantVillage-style
  photo", but 7 photos can't prove it.

**What went wrong:**
1. **Downloads.** The corn rust link I was given returned HTTP 403 from UMN. The UMass late-blight page was also 403. The Ohio State corn
   image downloaded at a crawl and came back truncated twice, so I stopped waiting for it. Corn and banana are still missing; I'll add them
   by hand and rerun `field_test.py`.
2. **Truncated files look fine until you open them.** curl reported HTTP 200 for the strawberry, corn and banana images, but they
   were cut off by the timeout. Opening every file with PIL caught it.
3. **Rules I followed to keep the test honest:** I picked the first reasonable leaf photo on each page and checked every image
   before running any model. I skipped a UMass apple-scab figure because it was a multi-panel collage. The strawberry photo is a
   tray of plants, not a single leaf, and the potato late-blight photo has a small arrow drawn on it. Both are noted in `test_images/SOURCES.txt`.
4. **PowerShell 5.1:** `Set-Content -Encoding` was rejected in this shell, and apostrophes inside a single-quoted here-string
   broke a script. Nothing was half-written; I redid both edits with the editor.
