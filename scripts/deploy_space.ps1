# Deploy the in-browser demo (space_static/) to a free *static* Hugging Face Space.
# Gradio/Docker Spaces need a paid plan now; the static Space runs the ONNX model in the visitor's browser.
#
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

# fail early if not logged in or the exported model is missing
hf auth whoami
if ($LASTEXITCODE -ne 0) { throw "Not logged in. Run: hf auth login" }
foreach ($f in "index.html", "app.js", "class_names.json", "model.onnx", "README.md") {
    if (-not (Test-Path "space_static/$f")) { throw "space_static/$f not found. Run: python scripts/export_onnx.py" }
}

hf repos create $repo --type space --sdk static --public --exist-ok
if ($LASTEXITCODE -ne 0) { throw "Could not create Space $repo" }

# upload the contents of space_static/ to the root of the Space
hf upload $repo space_static . --type space --commit-message "Deploy static in-browser demo"
if ($LASTEXITCODE -ne 0) { throw "Upload failed" }

Write-Host "Done. Space: https://huggingface.co/spaces/$repo"
