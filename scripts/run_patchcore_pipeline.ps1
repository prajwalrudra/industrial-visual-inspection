$ErrorActionPreference = "Stop"

$outputDirectory = "results\patchcore"
$logPath = Join-Path $outputDirectory "patchcore_run.log"
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
Start-Transcript -Path $logPath -Append

try {
    Write-Host "Installing the PatchCore training dependencies..."
    uv sync --extra dev --extra notebook --extra ml
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed with exit code $LASTEXITCODE."
    }

    Write-Host "Training and evaluating PatchCore on MVTec AD Bottle..."
    uv run python scripts/train_patchcore.py `
        --category bottle `
        --data-root data/mvtec `
        --output-root results/patchcore `
        --accelerator cpu `
        --batch-size 4 `
        --num-workers 0 `
        --coreset-ratio 0.01
    if ($LASTEXITCODE -ne 0) {
        throw "PatchCore pipeline failed with exit code $LASTEXITCODE."
    }

    Write-Host "Exporting PatchCore for live dashboard inference..."
    uv run python scripts/export_patchcore.py
    if ($LASTEXITCODE -ne 0) {
        throw "PatchCore export failed with exit code $LASTEXITCODE."
    }

    Write-Host "Evaluating pixel localization and calibrating the live model..."
    uv run python scripts/evaluate_patchcore_pixels.py
    if ($LASTEXITCODE -ne 0) {
        throw "PatchCore pixel evaluation failed with exit code $LASTEXITCODE."
    }
}
finally {
    Stop-Transcript
}
