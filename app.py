"""Gradio demo: upload a leaf photo -> top-3 diseases + Grad-CAM heatmap.

Run: python app.py   (then open http://localhost:7860)
"""
import os
from pathlib import Path

import gradio as gr
import torch

from src import config
from src.gradcam import explain
from src.predict import LOW_CONF_MESSAGE, is_low_confidence, load_model, predict, pretty

torch.set_num_threads(max(1, os.cpu_count() or 1))
MODEL, CLASS_NAMES, MODEL_NAME = load_model(config.BEST_MODEL_PATH, device="cpu")
EXAMPLES = sorted(str(p) for p in Path("examples").glob("*.jpg"))


def warning_text(top3):
    if top3[0][0] == config.NEG_CLASS:
        return f"⚠️ **{config.NEG_PRETTY}:** this doesn't look like one of the 38 supported leaf classes."
    if is_low_confidence(top3):
        return f"⚠️ **{LOW_CONF_MESSAGE}**"
    return ""


def analyse(image):
    if image is None:
        return None, "", None
    top3 = predict(MODEL, CLASS_NAMES, image, top_k=3)
    heatmap, _ = explain(MODEL, MODEL_NAME, image)
    return {pretty(name): p for name, p in top3}, warning_text(top3), heatmap


with gr.Blocks(title="Plant Disease Detection") as demo:
    gr.Markdown(
        f"# Plant leaf disease detection\n"
        f"Upload a photo of a single leaf. Model: **{MODEL_NAME}**, trained on PlantVillage (38 classes, 14 crops)"
        f"{' plus a *' + config.NEG_PRETTY + '* class' if config.NEG_CLASS in CLASS_NAMES else ''}.\n\n"
        "The heatmap (Grad-CAM) shows which regions drove the prediction. "
        "**Limitation:** PlantVillage photos are lab shots on plain backgrounds, so real field photos "
        "and crops/diseases outside the 38 classes will often be wrong. This is not a diagnostic tool."
    )
    with gr.Row():
        inp = gr.Image(type="pil", label="Leaf image")
        with gr.Column():
            label = gr.Label(num_top_classes=3, label="Top-3 predictions")
            warning = gr.Markdown()
            cam = gr.Image(type="pil", label="Grad-CAM heatmap")
    btn = gr.Button("Analyse", variant="primary")
    btn.click(analyse, inputs=inp, outputs=[label, warning, cam])
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=inp)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
