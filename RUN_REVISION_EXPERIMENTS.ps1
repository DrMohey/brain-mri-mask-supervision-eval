# ESWA revision experiments (conservative group-aware folds, SAME partitions as the published seed-42 run).
# Run from the project root in the PyCharm terminal:   .\RUN_REVISION_EXPERIMENTS.ps1
# Each block can also be run alone. Completed folds are skipped automatically if interrupted and restarted.
# Approximate time on RTX 4060 Laptop: ~40 min per method x 5 folds.
$ErrorActionPreference = 'Stop'
$py = '.\.venv\Scripts\python.exe'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Invoke-Run([int]$seed, [string[]]$extra) {
    $env:PYTHONHASHSEED = [string]$seed
    & $py '.\run_groupaware_extended.py' '--seed' $seed '--split-seed' '42' @extra
    if ($LASTEXITCODE -ne 0) { throw "Run failed: seed=$seed $extra" }
}

# A) Segmentation-free DeiT-Tiny baseline (classification loss only), seed 42   (~40 min)
Invoke-Run 42 @('--methods', 'global_only', '--seg-weight', '0', '--output', 'results_rev_segfree_seed42')

# B) Training-seed replicates, all three representations, same folds          (~2 h each)
Invoke-Run 123  @('--output', 'results_rev_seed123')
Invoke-Run 2026 @('--output', 'results_rev_seed2026')

# C) Segmentation-free baseline for the two extra seeds                         (~40 min each)
Invoke-Run 123  @('--methods', 'global_only', '--seg-weight', '0', '--output', 'results_rev_segfree_seed123')
Invoke-Run 2026 @('--methods', 'global_only', '--seg-weight', '0', '--output', 'results_rev_segfree_seed2026')

Write-Host 'ALL REVISION RUNS FINISHED'
