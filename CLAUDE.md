# Plant Disease Detection: project rules

## About me
- 3rd-year B.E. AI & Data Science student. Keep code simple, modular, readable.
- Use short comments that explain why, not obvious what. Student-style, not over-engineered.

## Environment
- Windows 11, PowerShell. Project folder: C:\Users\Sahil\projects\plant-disease-detection
- Python 3.12 virtual environment at ./venv (already active, don't recreate it).
- PyTorch 2.6 + CUDA 12.4, torchvision, gradio, matplotlib, scikit-learn, pandas, tqdm installed.
- GPU: RTX 4070 Laptop (8 GB VRAM), 16 GB RAM. Use mixed precision and a batch size that fits 8 GB.
- DataLoader: num_workers 2-4 on Windows. Training code goes under if __name__ == "__main__":.
- Use PowerShell syntax in commands, not bash.

## Project goal
Plant leaf disease classifier (PlantVillage) with transfer learning (MobileNetV2, ResNet18,
EfficientNet-B0), Grad-CAM explainability, Gradio app, Dockerfile, and a live demo on
Hugging Face Spaces.

## Structure
src/ (config, dataset, model, train, evaluate, gradcam, predict), app.py, tests/,
requirements.txt, Dockerfile, README.md. Details are in the project prompt.

## Rules
- Fixed random seed in config.py. Stratified 70/15/15 split.
- Never commit: data/, venv/, outputs/, model checkpoints over 100 MB, tokens, API keys, .env files.
- Never ask me to paste tokens into chat or write them to any file. Tell me to log in myself in my terminal.
- Commit in small steps with clear messages (one change per commit).
- Run pytest before every push. Don't push if tests fail.
- Before any full training run, test on a small --subset first.
- If a command fails, show me the exact error and fix the cause. Don't skip the step or fake results.
- Report real numbers only. Never invent accuracies for the README.
- Be honest in the README about limitations (PlantVillage has clean backgrounds, so field photos will do worse).

## Git
- git is configured. gh is logged in as sahilkh7765-cyber.
- Repo name: plant-disease-detection, public.

## Commands
- Activate env: venv\Scripts\activate
- Check GPU: python -c "import torch; print(torch.cuda.is_available())"
- Train: python -m src.train --model mobilenet --epochs 5
- Evaluate: python -m src.evaluate --model mobilenet
- Run app: python app.py
- Tests: pytest