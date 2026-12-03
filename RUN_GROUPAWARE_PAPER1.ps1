# Run from project root, where run_fusion_study_fixed.py, src/, and .venv/ exist.
$ErrorActionPreference = 'Stop'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:PYTHONHASHSEED = '42'
$py = '.\.venv\Scripts\python.exe'
if (!(Test-Path $py)) { throw "Python environment not found at $py" }
if (!(Test-Path '.\run_fusion_study_fixed.py')) { throw 'Missing corrected run_fusion_study_fixed.py in project root' }
if (!(Test-Path '.\candidate_id_families.csv')) { throw 'Missing candidate_id_families.csv in project root' }
$argsCommon = @(
    '--cache', 'data/cheng_224.npz',
    '--candidate-families', 'candidate_id_families.csv',
    '--seed', '42',
    '--epochs', '30',
    '--patience', '9',
    '--batch-size', '4',
    '--device', 'cuda',
    '--output', 'results_paper1_GROUPAWARE_seed42'
)
Write-Host '1/2 - Validate all conservative 5-fold splits without GPU/training'
& $py '.\run_paper1_conservative_groupaware.py' @argsCommon '--dry-run'
if ($LASTEXITCODE -ne 0) { throw 'Group-aware preflight failed' }
Write-Host '2/2 - Train 3 methods x 5 conservative folds'
& $py '.\run_paper1_conservative_groupaware.py' @argsCommon
if ($LASTEXITCODE -ne 0) { throw 'Conservative group-aware experiment failed' }
Write-Host 'DONE: results_paper1_GROUPAWARE_seed42'
