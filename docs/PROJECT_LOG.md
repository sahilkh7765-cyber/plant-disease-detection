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

### 9–10 Dec 2026: optimising Model A for field photos (work in progress, this entry is updated as runs finish)
**Goal:** make the 38-class model better on real field photos without touching Model B. One change per run, seed 42,
5 epochs, same hyperparameters. `test_images/` is not used until the very end.

**Step 0: measuring honestly first**
- **Model A re-measured:** 99.69% / macro F1 0.9947 on the original test split (same as before).
- **Grouped split:**
  - **How:** a 64-bit DCT perceptual hash for every image; same-class pairs at Hamming distance ≤ 4 are merged into groups; whole groups
    are assigned with `StratifiedGroupKFold` (seed 42) → 38,015 / 8,146 / 8,144.
  - **Why T = 4:** I looked at a contact sheet of pairs at each distance. At 0–4 the pairs are mostly the same leaf; at 6, union-find
    chained 2,118 *different* soybean leaves into one group. Only 2.6% of images end up in a group of 2+.
  - **Caveat:** the hash only finds near-identical photos, not the same leaf from another angle. `split.json` is unchanged (SHA checked).
- **Model A on a leak-free test set:** the 7,955 original test images with no near-duplicate in the original train split. Result:
  **99.69%**, the same as before. So detectable near-duplicates were *not* inflating the score. (Model A on the grouped test split is
  not meaningful, because many of those images were in its training data.)
- **PlantDoc** (CC BY 4.0, real field/web photos):
  - **Data:** 27 of its classes map onto ours; 2,340 "train" images are my field-val set (only for comparing configs, never trained
    on) and 236 "test" images are kept for the end.
  - **Model A on field-val: 20.4% accuracy**, ECE 0.42. When it was right, it still showed the low-confidence warning 36% of the time;
    when it was wrong, only 62% of the time.

**Masks for background replacement: took four tries.**
1. **Distance from the border colour:** often kept the leaf's *shadow* and dropped the leaf.
2. **Chroma (colour saturation):** lost dark bluish-green leaves.
3. **Chromaticity (colour without brightness):** good on most leaves, but my reviewer found that coverage alone let through masks with
   holes, a diagonal cut, a missing middle and lost diseased tissue. → **added solidity ≥ 0.90** (mask area / convex hull area).
4. **Corn common rust:** these photos are on a black background and left a dark fringe. I removed near-black pixels (RGB all < 25)
   and re-cleaned, then checked 12 masks on a sheet: the big fringe was gone, but a thin dark halo was still visible at full size.
   As agreed beforehand, **Corn common rust is never pasted**. I also excluded the 104 other black-background photos (101 Tomato
   late blight), because they have the same cause.

**Result:** 10,118 of 38,015 training masks are usable (26.6%). **Pasting is class-balanced:** each class gets the probability that
pastes ~35% of its images where possible. Only 8 classes reach 35%. Five get **no** pasting at all: Corn common rust, Grape esca,
Peach healthy, Grape black rot, Corn healthy. The masks fail on dark glossy, lobed or frame-filling leaves. Risk: the model could
learn "cluttered background → not one of those classes". I'll check those classes on PlantDoc after training.

**PlantDoc clean-up (before any optimised run was evaluated):**
- **Train vs test overlap:** 15 PlantDoc "train" images are identical to "test" images. I excluded them from field-val, so choosing a
  config can't peek at the field-test.
- **Overlap with my informal photos:** two of them are in PlantDoc "train". `potato_early_blight.jpg` is at hash distance 2, and
  `potato_late_blight_1.jpg` is identical to a PlantDoc image **labelled early blight**, while Cornell's extension page calls it late
  blight, which is an example of PlantDoc label noise. I excluded both from field-val, so the final informal check stays independent of
  the config choice. Field-val is now **2,323** images; field-test is unchanged at 236.
- **Model A's field-val number:** the 20.4% above was measured on all 2,340 images. I re-measure it on the 2,323 for the final table.
- **A bug I caught in my own script:** `opt_eval.py` first wrote its results into `outputs/efficientnet/metrics.json`, which the original
  `evaluate.py` also uses. The original keys survived, but I moved the new results to a separate `opt_metrics.json`.

**Runs a–e (seed 42, grouped split, 6.1–6.6 min each).** Field-val = 2,323 PlantDoc images; ECE and flag rates are on field-val.

| Run | Grouped PV test | Field-val acc | Field-val ECE | Correct flagged | Wrong flagged |
|---|---|---|---|---|---|
| a baseline | 99.78% | 20.10% | 0.579 | 22.1% | 36.7% |
| b strong aug | 99.69% | 19.59% | 0.510 | 30.1% | 50.6% |
| c background paste | 99.55% | 20.06% | 0.368 | 39.9% | 68.9% |
| d strong aug + paste | 99.63% | 24.88% | 0.340 | 37.0% | 71.3% |
| e d + label smoothing 0.1 | 99.64% | 25.70% | 0.222 | 55.1% | 78.8% |

What I saw (before the seed repeats, so none of this is a conclusion yet):
- **Each change alone (b, c) did nothing for field accuracy**, but together (d) they gave about +5 points. Possibly an interaction:
  pasted backgrounds plus crops, blur and perspective look more like field photos than either alone.
- **Label smoothing** made the model much less confident everywhere. On PlantVillage its ECE went *up* (0.001 → 0.095, i.e. underconfident),
  on field-val it went down (0.34 → 0.22).
- **The shortcut risk I worried about shows up.** For the classes that were never pasted, strong augmentation alone (b) gave Corn common rust
  20% and Grape black rot 55% on field-val, but with pasting (d, e) they fell to 5–6% and 30–32%. Peach healthy is ~0% in every run.
  These are small counts (106, 56, 103 images), so it's a hint, not proof.
- **The best 2 by field-val are e and d**, so both get seeds 43 and 44.

**Seed repeats: stopped, not finished.** The first one (e, seed 43) was stopped by Claude Code during epoch 1 because the laptop ran
critically low on memory (16 GB, with training workers + pasting). No checkpoint was written, so there's no half-finished run that could
be mistaken for a complete one. I did **not** restart it on my own, because memory might still be short. Until these seed repeats are done,
**I can't say whether d or e is really better than the baseline or than each other**; the d-vs-e gap (0.8 points) is certainly too small
to call. The final PlantDoc field-test and the `test_images/` check are also on hold, because the winning config isn't fixed yet.

**Calibration (seed-42 runs d and e, from cached logits; field-test not touched):**
- **Run e:** T_pv = 0.54 (it *sharpens*, because label smoothing made the model underconfident on lab images). That fixes PlantVillage
  ECE (0.096 → 0.0015) but makes field-val worse (0.22 → 0.47).
- **Run e, other way round:** T_field = 1.47 brings field-val ECE to 0.04 (in-sample), but then 98% of *correct* field answers get the
  low-confidence warning, and PlantVillage ECE becomes 0.40.
- **Run d:** T_pv ≈ 1.00 (no change). T_field = 2.41 → field-val ECE 0.34 → 0.055 (in-sample), but 84% of correct field answers flagged.
- **Lesson:** one temperature can't calibrate both lab photos and field photos. The model's confidence means something different in each
  setting, so the 0.70 warning can't be tuned to work well for both with a single number.

**Decisions made before the seed repeats (so the results can't influence them):**
- **Winner rule:** the config (d or e) with the higher *mean* field-val accuracy over seeds 42/43/44 wins. If the two means are within the
  seed spread, the one with the lower field-val ECE wins.
- **No temperature in Model C.** Neither T_pv nor T_field helps both settings (see above). Model C keeps the plain softmax and the 0.70
  warning, which is labelled as a rough heuristic.
- **Restarted the seed repeats with 2 DataLoader workers instead of 4.** This changes speed, not results; the data order depends on the seed.
  A watchdog checks free RAM every 20 s and stops training below 1 GB.
- **Skip check fixed:** the run script used to skip any run that had a `best.pth`. A run killed after epoch 1 would have one, so now it only
  skips runs with a `train_meta.json`, which is written at the very end.

**Seed repeats, second attempt (2 workers): training finished, evaluation was stopped by low memory.**
- **All 4 runs trained completely** (5 epochs each, 8.3–8.5 min, about 25% slower with 2 workers). Each has `best.pth` and `train_meta.json`.
  Best grouped PlantVillage val accuracy: e s43 99.58%, e s44 99.61%, d s43 99.64%, d s44 99.51%.
- **Then memory got critical again.** About 10 s after the evaluation step started (01:33), Claude Code stopped both the run script and
  my watchdog. The watchdog never fired: the lowest free RAM it logged (every 20 s) was 2.99 GB, so the spike was faster than its interval.
  No evaluation output was written (no logits cache, no `opt_metrics.json` for the seed runs), so nothing half-finished is left. No Python
  process was left running.
- **As instructed, I stopped here and did not continue.** Not done yet: evaluating the 4 seed runs, re-measuring Model A on the 2,323-image
  field-val, the comparison report, locking the winner, the PlantDoc field-test and the `test_images/` check. **No winner has been chosen.**
- **My guess at the cause (not verified):** evaluation loads PlantDoc field photos at full size (often several megapixels) in worker
  processes while the training run's memory may not have been released yet. Running evaluation alone, with fewer workers, is the obvious
  next try.

**The memory problem, overall (three stops):**
1. **Seed repeats, first try (4 workers):** Claude Code stopped training during epoch 1 because the laptop ran critically low on memory.
2. **Seed repeats, second try (2 workers):** training finished, but evaluation, started right after, was stopped within about 10 s. My
   watchdog (20 s interval) never saw it coming: the lowest it logged was 2.99 GB.
3. **Fix that worked:** evaluation on its own, **one checkpoint per fresh Python process**, 2 workers, logits and metrics saved after every
   eval set, and a guard that checks free RAM **every 2 s** and stops the process tree below 1 GB. Image loading and resizing were **not**
   changed. Lowest free RAM across all evaluations was 3.85 GB; the guard never fired. My guess at the cause (not verified): evaluation
   started while the previous training process's RAM was still in use.
- **Two bugs in my own wrapper script**, neither a memory or model problem:
  - `Start-Process -PassThru` in Windows PowerShell reports an empty exit code unless the process handle is read straight away, so a
    successful run was reported as "failed". I fixed it by caching the handle.
  - `$LASTEXITCODE` isn't set by a `.ps1` script that ends without `exit`, so the follow-up Model A evaluation silently didn't run. I
    noticed because Model A still showed the old 2,340-image number, and re-ran it.

**Seed repeats: results (field-val = 2,323 PlantDoc images)**

| Config | Seed 42 | Seed 43 | Seed 44 | Mean ± std | Field-val ECE mean |
|---|---|---|---|---|---|
| d strong aug + paste | 24.88% | 22.04% | 24.58% | 23.83 ± 1.56% | 0.354 |
| e d + label smoothing | 25.70% | 24.49% | 24.41% | 24.87 ± 0.72% | 0.264 |

- **Winner rule (fixed before these numbers existed):** e's mean is 1.03 points higher, but that's within the seed spread (d's std is
  1.56). So the tie-break applies: lower field-val ECE → **e wins**. Saved to `outputs/opt_winner.json` *before* the field-test was run.
  Model C = the seed-42 run of e (`outputs/opt_strongaug_bg_ls/best.pth`), as fixed in advance, with no temperature.
- **Model A re-measured** on the same 2,323 images: **20.32%**, ECE 0.420.
- **What I can and can't claim:** all 6 d/e runs (22.0–25.7%) beat the single-seed baseline a (20.10%) and Model A (20.32%). But the
  baseline was only run with one seed, so "about +4 points on field-val" is likely but not seed-tested for the baseline itself.
  Lab accuracy barely moved (99.65–99.69% vs 99.78%).

**Final, touched once: PlantDoc field-test (236 images)**
- **Memory dry run first:** the same script, settings and guard on field-val with the winner's logits cache moved aside, so every image
  was loaded again. It fitted (lowest 4.39 GB free) and reproduced the cached logits exactly (max difference 0.0).
- **Model C 31.78% (75/236) vs Model A 28.39% (67/236).** ECE 0.247 vs 0.385 (field-test). Paired on the same images: C alone right on 26, A alone on
  18. **Exact McNemar p = 0.29**; paired bootstrap 95% CI for C − A: **−2.1 to +8.9 points**. **This is not a significant improvement on
  the held-out field set.** It points the same way as field-val, but 236 images can't confirm it.
- **Temperature on field-test** (to confirm the no-temperature decision): T_pv makes field ECE worse (0.25 → 0.48); T_field gets it to 0.065
  but flags 97% of correct answers. Unchanged conclusion.

**Final, touched once: my informal `test_images/`** (7 crop photos + a sports car; tiny n, and 2 photos also appear in PlantDoc "train")
- **Model A 4/7 correct, Model C 2/7.** C got Grape black rot and Strawberry leaf scorch. It lost Pepper bacterial spot and Potato early
  blight, which A got right with low confidence. Both missed Apple scab, Potato late blight and Tomato Septoria (both said early blight
  at ~90%). Both showed a disease label for the sports car, with a warning.
- So on my own photos, Model C did **worse**. With n = 7 this proves nothing either way, but it's an honest counterweight to the PlantDoc
  numbers.

**Overall, honestly:** background pasting plus strong augmentation plus label smoothing gave a consistent ~+4 points on field-val across
3 seeds and a non-significant +3.4 points on the held-out field-test. Even so, the best model is right on only about 1 in 3–4 field photos.
The real fix is field training data, not lab tricks. **Stopped before integrating Model C into the app**, as instructed.

**10 Dec 2026: Model C goes into the app (as an experiment)**
- **Decision (made by me after reading the numbers):** ship config e, seed 42, with **no temperature**, labelled "field-tuned experiment",
  as a third option next to A and B. A and B are unchanged: their checkpoints and ONNX files are byte-identical; only the page around them
  changed.
- **Checkpoint:** `models/model_38_field.pth` is a byte-identical copy of `outputs/opt_strongaug_bg_ls/best.pth` (SHA-256 checked). It has
  the same 38 labels in the same order as Model A.
- **Gradio app:** A / B / C / Compare all, one column per model (top-3 + warning + Grad-CAM). Checked by calling every mode in-process
  and through a real launch with `gradio_client`.
- **A naming problem I hit in the ONNX export:** files were named `model_<number of classes>.onnx`, so Model C (also 38 classes) would
  have overwritten Model A's `model_38.onnx`. Each model now has its own file name (`model_38_field.onnx` for C). C shares
  `class_names_38.json` with A, and the export refuses to run if that file's list would change. I checked with git that A's and B's files
  didn't change. ONNX vs PyTorch for C: 5/5 top-1 agreement, max logit difference 7.5e-06.
- **Static Space:** a third radio button and result card, and "Compare all" lays out 3 columns. I bumped the cache version to `3models-v1`
  (A and B files are the same, only the URL changes). Old `?model=both` test links still work and mean "all".
  **Checks:** headless Chrome in all 5 modes matched PyTorch's top-1 and probability, and I looked at a screenshot of the three-column layout.
- **Tests:** 29 → 37. New ones:
  - grouped split: the hash, union-find, and no group crossing splits
  - Model C loads, has A's labels and *different* weights (catches a copied Model A file), and appears in compare
  - every model has its own ONNX file, and the shipped C ONNX matches its checkpoint
- **Not done, as instructed:** no push, no redeploy. The live Space still shows A and B only.

**Notes for the write-up (asked for explicitly):**
- **Pasting may hurt the classes that were never pasted.** On PlantDoc field-val, strong augmentation alone (b) got Corn common rust 20%
  (of 106) and Grape black rot 55% (of 56). Once pasting was added (d, e) these fell to 5–6% and 30–32%. A plausible reason: the model
  learns "cluttered background → not one of the classes that only ever had plain backgrounds". Small counts and one seed, so it's a
  warning sign, not proof. Peach healthy is ~0% in every run.
- **One temperature can't fit both lab and field photos.** On run e, T fitted on PlantVillage (0.54) fixes lab ECE but doubles field ECE;
  T fitted on PlantDoc (1.47) fixes field ECE but makes 98% of correct field answers show the low-confidence warning. So Model C will not
  include a temperature, and its 0.70 warning is only a rough heuristic.
