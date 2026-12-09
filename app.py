"""Gradio demo with both EfficientNet-B0 models: top-3 predictions + Grad-CAM, one model or both side by side.

Model A: 38 PlantVillage classes (always names a crop disease).
Model B: 39 classes, adds "Not a leaf / unsupported".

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
MODELS = load_all_models("cpu")  # both loaded once at startup (~16 MB each)
LABELS = {key: label for key, (label, _) in config.MODELS.items()}
COMPARE = "Compare both"
MODES = [LABELS["A"], LABELS["B"], COMPARE]
EXAMPLES = sorted(str(p) for p in Path("examples").glob("*.jpg"))

NOTE = (
    "**Honest note.** Model B rejects most non-leaf images (in our held-out test, confident wrong answers on "
    "unrelated images dropped from 32.6% to 0.6%), but it also rejects real field photos of supported crops: "
    "in a small informal test of 7 web photos it rejected 6. Model A usually still names a disease "
    "(4 of those 7 were right, 3 of them with low confidence) but it also confidently mislabels some leaves "
    "and non-leaf images. Both were trained on PlantVillage lab photos. **Neither model is a diagnostic tool.**"
)


def warning_md(text):
    return f"⚠️ **{text}**" if text else ""


def model_outputs(key, res, image):
    model, _, model_name = MODELS[key]
    heatmap, _ = explain(model, model_name, image)
    return {pretty(n): p for n, p in res[key]["top"]}, warning_md(res[key]["warning"]), heatmap


def analyse(image, mode):
    """Returns label/warning/heatmap for the left column, then the same for the right column."""
    empty = (None, "", None)
    if image is None:
        return (*empty, *empty)
    keys = ["A", "B"] if mode == COMPARE else ["A" if mode == LABELS["A"] else "B"]
    res = compare_models({k: MODELS[k] for k in keys}, image, top_k=3)
    left = model_outputs(keys[0], res, image)
    right = model_outputs("B", res, image) if mode == COMPARE else empty
    return (*left, *right)


def update_columns(mode):
    """Right column only in compare mode; left column title follows the chosen model."""
    left_title = LABELS["A"] if mode in (LABELS["A"], COMPARE) else LABELS["B"]
    return gr.update(value=f"### {left_title}"), gr.update(visible=mode == COMPARE)


with gr.Blocks(title="Plant Disease Detection") as demo:
    gr.Markdown(
        "# Plant leaf disease detection: two models\n"
        "Upload a photo of a single leaf. Both models are EfficientNet-B0 trained on PlantVillage "
        "(38 classes, 14 crops); Model B adds a *Not a leaf / unsupported* class. "
        "Grad-CAM heatmaps show which regions drove each prediction. A warning appears when the top "
        f"probability is below {config.LOW_CONF:.2f}.\n\n" + NOTE
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Leaf image")
            mode = gr.Radio(MODES, value=COMPARE, label="Model")
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column():
            title_l = gr.Markdown(f"### {LABELS['A']}")
            label_l = gr.Label(num_top_classes=3, label="Top-3 predictions")
            warn_l = gr.Markdown()
            cam_l = gr.Image(type="pil", label="Grad-CAM heatmap")
        with gr.Column(visible=True) as right_col:
            gr.Markdown(f"### {LABELS['B']}")
            label_r = gr.Label(num_top_classes=3, label="Top-3 predictions")
            warn_r = gr.Markdown()
            cam_r = gr.Image(type="pil", label="Grad-CAM heatmap")
    outputs = [label_l, warn_l, cam_l, label_r, warn_r, cam_r]
    mode.change(update_columns, inputs=mode, outputs=[title_l, right_col])
    btn.click(analyse, inputs=[inp, mode], outputs=outputs)
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=inp)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
