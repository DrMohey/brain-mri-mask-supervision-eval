# Addendum 3 runs (PREDECLARED_ANALYSIS_PLAN.md). DeiT-Tiny, split seed 42. About 7 hours in total.
# Run from the project root in ONE terminal only:   .\RUN_CONTROLS.ps1
# Interrupted folds are moved to <output>\_interrupted automatically on restart; completed folds are skipped.
$ErrorActionPreference = 'Stop'
$py = '.\.venv\Scripts\python.exe'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Invoke-Run([int]$seed, [string[]]$extra) {
    $env:PYTHONHASHSEED = [string]$seed
    & $py '.\run_groupaware_extended.py' '--seed' $seed '--split-seed' '42' @extra
    if ($LASTEXITCODE -ne 0) { throw "Run failed: seed=$seed $extra" }
}

# B. Shuffled-mask control, global arm (5 folds per seed, ~45 min each)
foreach ($s in 42, 123, 2026) {
    Invoke-Run $s @('--methods', 'global_only', '--mask-control', 'shuffled', '--output', "results_shufmask_seed$s")
}

# A. Random slice split, extra training seeds (seg-free, then global + fusion)
foreach ($s in 123, 2026) {
    Invoke-Run $s @('--split-mode', 'random_slice', '--methods', 'global_only', '--seg-weight', '0', '--output', "results_randsplit_segfree_seed$s")
    Invoke-Run $s @('--split-mode', 'random_slice', '--methods', 'global_only', 'adaptive_fusion', '--output', "results_randsplit_seed$s")
}

& $py '.\analyze_controls.py'
Write-Host 'CONTROL RUNS FINISHED'
