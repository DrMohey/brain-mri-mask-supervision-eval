# Two extra predeclared DeiT training seeds (7, 314) for the primary and equivalence contrasts.
# Same group-aware folds (split seed 42). ~45 min per arm per seed -> ~4.5 h total.
# Run from the project root in the PyCharm terminal:   .\RUN_EXTRA_SEEDS.ps1
$ErrorActionPreference = 'Stop'
$py = '.\.venv\Scripts\python.exe'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
function Invoke-Run([int]$seed, [string[]]$extra) {
    $env:PYTHONHASHSEED = [string]$seed
    & $py '.\run_groupaware_extended.py' '--seed' $seed '--split-seed' '42' @extra
    if ($LASTEXITCODE -ne 0) { throw "Run failed: seed=$seed $extra" }
}
foreach ($s in @(7, 314)) {
    Invoke-Run $s @('--methods', 'global_only', '--seg-weight', '0', '--output', "results_rev_segfree_seed$s")
    Invoke-Run $s @('--methods', 'global_only', 'adaptive_fusion', '--output', "results_rev_seed$s")
}
Write-Host 'EXTRA SEEDS FINISHED'
