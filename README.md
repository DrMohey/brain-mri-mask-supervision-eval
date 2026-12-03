# Mask supervision, lesion pooling and data leakage in brain-tumor MRI classification

Code, group-aware folds and all model outputs for the article
*"Mask supervision, lesion pooling and data leakage in brain-tumor MRI classification: a multi-seed evaluation across two backbones"*
(M. A. Sayedelahl, submitted to *Computer Methods and Programs in Biomedicine*).

The study compares four classification representations on the Cheng et al. contrast-enhanced T1 dataset
(3,064 slices, 233 patient identifiers). The encoder, mask head, loss and checkpoint rule are held fixed:

| Arm | Classifies from | Mask loss |
|---|---|---|
| seg-free global | global token (DeiT class token / ResNet GAP) | no (weight 0) |
| global | global token | yes (weight 0.5) |
| lesion | tokens pooled by the predicted mask | yes |
| fusion | gated mix of global and lesion features | yes |

Backbones: DeiT-Tiny (5 training seeds) and ResNet-50 with output stride 16 (3 seeds). All runs use the same
five **group-aware** folds, in which identifiers sharing an MR-number stem (18 families, 42 identifiers) are kept
together, giving 209 groups. A naive random slice-level split is included as a leakage reference, and a
shuffled-mask arm tests whether the supervision gain needs the image's own tumor mask.

## What is in this repository

| Path | Content |
|---|---|
| `run_groupaware_extended.py` | Entry point for every training run (folds, seeds, backbone, seg-free, random split, shuffled masks) |
| `run_fusion_study_fixed.py`, `src/` | Model, training loop, checkpoint rule and evaluation (unchanged during the study) |
| `run_paper1_conservative_groupaware.py`, `candidate_id_families.csv` | Construction of the 209 groups and the group-aware folds |
| `RUN_*.ps1` | The exact command sequences used for every experiment |
| `PREDECLARED_ANALYSIS_PLAN.md` | Analysis plan and its three amendments, as written during the study |
| `analyze_*.py`, `make_paper_assets.py`, `make_supp_tables.py` | Statistics and every table and figure of the article |
| `runs/` | For every training run: manifest, group mapping, fold indices, per-fold metrics, slice and patient predictions, training histories |
| `aggregate/` | Outputs of the analysis scripts (contrasts, per-seed results, deferral, leakage, controls) |

Not included: the MRI images (see below) and trained checkpoints (about 24 MB each for DeiT-Tiny and 170 MB for
ResNet-50; available from the author on request).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# install the CUDA build of PyTorch 2.14.1 for your system from https://pytorch.org first
pip install -r requirements.txt
```

## Data

```powershell
python download_figshare.py --download                  # Cheng et al. release on figshare
python prepare_data.py --input data\extracted --output data\cheng_224.npz
```

Every run manifest (`runs/*/EXTENDED_MANIFEST.json`) records the SHA-256 of the cache it used
(`cache_sha256`), so you can check that your cache is identical.

## Reproducing the analyses from the saved predictions (no GPU needed)

The analysis scripts read run folders from the working directory:

```powershell
Copy-Item runs\* . -Recurse
python analyze_multiseed.py --seeds 42 123 2026 7 314 --output results_multiseed_deit_5seeds
python analyze_multiseed.py --backbone resnet50 --seeds 42 123 2026 --output results_multiseed_resnet50
python analyze_robustness.py
python analyze_controls.py
python analyze_interaction.py
python make_paper_assets.py --out manuscript
python make_extra_figures.py --out manuscript   # needs the image cache for the dataset figures
python make_supp_tables.py
```

## Re-training

Runs are deterministic on a given GPU and software stack. The scripts refuse to start unless the two
environment variables below are set, because they affect reproducibility.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:PYTHONHASHSEED = '42'      # must equal --seed
python run_groupaware_extended.py --seed 42 --methods global_only --seg-weight 0 --output results_rev_segfree_seed42
```

The `RUN_*.ps1` scripts contain every run of the paper. On one RTX 4060 Laptop GPU a DeiT-Tiny fold takes about
9 minutes and a ResNet-50 fold about 12 minutes.

## Caveat on identity

The 209 groups are a precaution. Identifier strings that share a stem were merged without access to acquisition
metadata, so the groups are an upper bound on the number of independent patients and have not been verified.

## License

Code: MIT. Derived files in `runs/` and `aggregate/`: CC BY 4.0. The MRI data remain under the terms of the
original release.

## Citation

See `CITATION.cff`. Please also cite the original dataset (Cheng et al., 2015; figshare release).
