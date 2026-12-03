# Second backbone (ResNet-50 CNN) on the SAME conservative group-aware folds (split seed 42).
# Start AFTER RUN_REVISION_EXPERIMENTS.ps1 has finished (one GPU job at a time).
# Run from the project root in the PyCharm terminal:   .\RUN_RESNET_EXPERIMENTS.ps1
# First run downloads the ImageNet ResNet-50 weights from the timm/Hugging Face hub (~100 MB).
# Completed folds are skipped if restarted; an interrupted fold must be moved away first.
$ErrorActionPreference = 'Stop'
$py = '.\.venv\Scripts\python.exe'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Invoke-Run([int]$seed, [string[]]$extra) {
    $env:PYTHONHASHSEED = [string]$seed
    & $py '.\run_groupaware_extended.py' '--seed' $seed '--split-seed' '42' '--backbone' 'resnet50' @extra
    if ($LASTEXITCODE -ne 0) { throw "Run failed: seed=$seed $extra" }
}

# Priority 1: primary contrast on ResNet-50 (mask-supervised vs segmentation-free global), seed 42
Invoke-Run 42 @('--methods', 'global_only', '--seg-weight', '0', '--output', 'results_resnet_segfree_seed42')
Invoke-Run 42 @('--output', 'results_resnet_seed42')            # global, lesion, fusion (mask-supervised)

# Priority 2: training-seed replicates (run if time allows)
Invoke-Run 123  @('--methods', 'global_only', '--seg-weight', '0', '--output', 'results_resnet_segfree_seed123')
Invoke-Run 123  @('--output', 'results_resnet_seed123')
Invoke-Run 2026 @('--methods', 'global_only', '--seg-weight', '0', '--output', 'results_resnet_segfree_seed2026')
Invoke-Run 2026 @('--output', 'results_resnet_seed2026')

Write-Host 'ALL RESNET RUNS FINISHED'
