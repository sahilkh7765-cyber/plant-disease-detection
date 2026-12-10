"""Gradio demo with three EfficientNet-B0 models: top-3 predictions + Grad-CAM, one model or all side by side.

Model A: 38 PlantVillage classes (always names a crop disease).
Model B: 39 classes, adds "Not a leaf / unsupported".
Model C: 38 classes, field-tuned experiment (strong augmentation + background pasting + label smoothing).

Run: python app.py   (then open http://localhost:7860)
"""
import os
from pathlib import Path

import gradio as gr
import torch

from src import config
from src.gradcam import explain
from src.predict import compare_models, load_all_models, pretty

torch.set_num_threads(max(1, os.cpu_count() or 1))
MODELS = load_all_models("cpu")  # all loaded once at startup (~16 MB each)
KEYS = list(config.MODELS)  # ["A", "B", "C"]
LABELS = {key: label for key, (label, _) in config.MODELS.items()}
COMPARE = "Compare all"
MODES = [LABELS[k] for k in KEYS] + [COMPARE]
EXAMPLES = sorted(str(p) for p in Path("examples").glob("*.jpg"))

NOTE = (
    "**Honest note.** Model B rejects most non-leaf images (in our held-out test, confident wrong answers on "
    "unrelated images dropped from 32.6% to 0.6%), but it also rejects real field photos of supported crops: "
    "in a small informal test of 7 web photos it rejected 6. Model A usually still names a disease "
    "(4 of those 7 were right, 3 of them with low confidence) but it also confidently mislabels some leaves "
    "and non-leaf images. **Model C is an experiment** trained to cope better with field photos: on 2,323 PlantDoc "
    "field photos it averaged 24.9% accuracy over 3 training seeds vs 20.3% for Model A, but on the held-out 236 "
    "field photos the gain (31.8% vs 28.4%) is not statistically significant, and on the 7 web photos it got 2 right. "
    "All three were trained on PlantVillage lab photos. **None of them is a diagnostic tool.**"
)


def warning_md(text):
    return f"⚠️ **{text}**" if text else ""


def model_outputs(key, res, image):
    model, _, model_name = MODELS[key]
    heatmap, _ = explain(model, model_name, image)
    return {pretty(n): p for n, p in res[key]["top"]}, warning_md(res[key]["warning"]), heatmap


def keys_for(mode):
    return KEYS if mode == COMPARE else [k for k in KEYS if LABELS[k] == mode]


def analyse(image, mode):
    """Returns label/warning/heatmap for every model column (empty for models that aren't shown)."""
    out = []
    keys = keys_for(mode)
    res = compare_models({k: MODELS[k] for k in keys}, image, top_k=3) if image is not None else {}
    for key in KEYS:
        out += model_outputs(key, res, image) if key in res else (None, "", None)
    return tuple(out)


def update_columns(mode):
    """Show only the columns of the chosen model(s)."""
    keys = keys_for(mode)
    return tuple(gr.update(visible=k in keys) for k in KEYS)


with gr.Blocks(title="Plant Disease Detection") as demo:
    gr.Markdown(
        "# Plant leaf disease detection: three models\n"
        "Upload a photo of a single leaf. All models are EfficientNet-B0 trained on PlantVillage "
        "(38 classes, 14 crops); Model B adds a *Not a leaf / unsupported* class, and Model C is a field-tuned "
        "experiment. Grad-CAM heatmaps show which regions drove each prediction. A warning appears when the top "
        f"probability is below {config.LOW_CONF:.2f} (a rough heuristic, not a calibrated threshold).\n\n" + NOTE
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Leaf image")
            mode = gr.Radio(MODES, value=COMPARE, label="Model")
            btn = gr.Button("Analyse", variant="primary")
    columns, outputs = [], []
    with gr.Row():
        for key in KEYS:
            with gr.Column(visible=True) as col:
                gr.Markdown(f"### {LABELS[key]}")
                outputs += [gr.Label(num_top_classes=3, label="Top-3 predictions"), gr.Markdown(),
                            gr.Image(type="pil", label="Grad-CAM heatmap")]
            columns.append(col)
    mode.change(update_columns, inputs=mode, outputs=columns)
    btn.click(analyse, inputs=[inp, mode], outputs=outputs)
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=inp)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
