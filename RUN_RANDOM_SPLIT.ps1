# Leakage reference: naive stratified RANDOM SLICE split (patients shared between train and test),
# same DeiT-Tiny, seed and hyper-parameters as the group-aware runs. ~2-2.5 h in total.
# Run from the project root in the PyCharm terminal:   .\RUN_RANDOM_SPLIT.ps1
# Interrupted folds are moved to <output>\_interrupted automatically on restart.
$ErrorActionPreference = 'Stop'
$py = '.\.venv\Scripts\python.exe'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:PYTHONHASHSEED = '42'
& $py '.\run_groupaware_extended.py' '--seed' '42' '--split-seed' '42' '--split-mode' 'random_slice' '--methods' 'global_only' '--seg-weight' '0' '--output' 'results_randsplit_segfree_seed42'
if ($LASTEXITCODE -ne 0) { throw 'Random-split seg-free run failed' }
& $py '.\run_groupaware_extended.py' '--seed' '42' '--split-seed' '42' '--split-mode' 'random_slice' '--methods' 'global_only' 'adaptive_fusion' '--output' 'results_randsplit_seed42'
if ($LASTEXITCODE -ne 0) { throw 'Random-split supervised run failed' }
& $py '.\analyze_split_inflation.py'
Write-Host 'RANDOM-SPLIT RUNS FINISHED'
