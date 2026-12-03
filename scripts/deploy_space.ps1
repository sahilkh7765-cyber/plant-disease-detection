# Deploy the Gradio app to a Hugging Face Space.
# Log in yourself FIRST, in your own terminal:  hf auth login
# (the token is stored by the hf CLI; never paste it into chat or into files in this repo)
#
# Usage: .\scripts\deploy_space.ps1 -User <your-hf-username>
param(
    [Parameter(Mandatory = $true)][string]$User,
    [string]$Space = "plant-disease-detection"
)

$ErrorActionPreference = "Stop"
$repo = "$User/$Space"

# fail early if not logged in or the model is missing
hf auth whoami
if ($LASTEXITCODE -ne 0) { throw "Not logged in. Run: hf auth login" }
if (-not (Test-Path "models/best_model.pth")) { throw "models/best_model.pth not found. Train and evaluate first." }

hf repos create $repo --type space --sdk gradio --public --exist-ok
if ($LASTEXITCODE -ne 0) { throw "Could not create Space $repo" }

# upload only what the app needs (no data, outputs or venv)
hf upload $repo . . --type space `
    --include "app.py" --include "requirements.txt" --include "README.md" `
    --include "src/*.py" --include "models/best_model.pth" --include "examples/*.jpg" `
    --commit-message "Deploy plant disease detection app"
if ($LASTEXITCODE -ne 0) { throw "Upload failed" }

Write-Host "Done. Space: https://huggingface.co/spaces/$repo (first build takes a few minutes)"
