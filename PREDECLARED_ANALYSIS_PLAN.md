# Predeclared analysis plan for revision runs (written 2026-12-01, before any seed-123/2026 or seg-free result exists)

Partitions: conservative group-aware folds, split seed 42 (identical to the published run).
Training seeds: 42 (existing), 123, 2026. No seed is selected; all are reported.

## Primary endpoints (group level, 209 units; PID level as secondary)
1. Macro-F1 and correct count per representation and seed; mean and range across seeds.
2. Paired exact McNemar and paired bootstrap macro-F1 difference for:
   adaptive_fusion vs global_only; lesion_only vs global_only; adaptive_fusion vs lesion_only;
   global_only (seg-weight 0.5) vs segmentation-free global_only (seg-weight 0). Holm adjustment within each seed.

## Secondary endpoints
3. Calibration: equal-mass ECE (10 bins), Brier, NLL.
4. Selective prediction: AURC with max-probability confidence.
5. Hypothesis carried over from the seed-42 exploratory analysis (to be confirmed or rejected, not tuned):
   H-defer: deferring units on which the three representations disagree retains fewer errors than
   max-probability deferral of the adaptive-fusion model at the same coverage.
   Test on each new seed separately; report counts at equal coverage regardless of direction.
6. Expert-mask-free mask-confidence deferral (mask foreground confidence) is NOT expected to beat
   max-probability (seed-42 finding); reported as is.
7. Fusion gate alpha distribution by class.

## Not allowed
- Changing hyperparameters, checkpoint rule, folds or thresholds after seeing new results.
- Dropping a seed or a fold.

## Addendum 1 (written 2026-12-02, after the 3-seed DeiT analysis, BEFORE seeds 7 and 314 exist)
Status after seeds 42/123/2026 (results_multiseed_deit/):
- global - segfree: per-seed +5.46 / -0.35 / +3.28 pp; mean +2.80 pp, seed x unit bootstrap CI [+0.24, +5.45].
- fusion - global: mean -0.16 pp, CI [-1.71, +1.49] (within the +/-2 pp margin).
- Disagreement deferral never beat the 3-representation ensemble max-probability; the 3-seed global ensemble
  is at least as good as any 3-representation ensemble at equal coverage. H-defer is therefore REJECTED.
Two further training seeds, 7 and 314, are added for arms segfree, global and fusion (same folds, split seed 42).
Final DeiT analysis = all 5 seeds (42, 123, 2026, 7, 314), all reported; no seed dropped.
Primary contrast (global - segfree): seed-averaged group macro-F1 difference with seed x unit bootstrap 95% CI;
claim a supervision benefit only if the CI excludes 0. Secondary (Holm over the two): fusion - global
equivalence within +/-2 pp; lesion - global (3 seeds only, reported as is).
ResNet-50: same arms and seeds 42/123/2026, analysed with the same script; reported whatever the direction.

## Addendum 2 (2026-12-03, before any random-split run exists)
Leakage reference: naive stratified random slice-level 5-fold split (seed 42), arms seg-free global, global, fusion,
training seed 42, otherwise identical. Endpoint: pooled slice-level accuracy and macro-F1 (the unit most published
work on this dataset reports), compared with the same arm on the group-aware folds; gap CI by patient-level bootstrap.
Reported whatever the size or direction of the gap. Fraction of test slices whose PID occurs in training is reported.

## Addendum 3 (2026-12-03, after the internal review of the CMPB draft, BEFORE any run below exists)
Two additions, both DeiT-Tiny on the same split seed 42, all seeds reported, no hyperparameter change.
A. Random-split reference, training seeds 123 and 2026 (arms seg-free global, global, fusion), joining seed 42.
   Endpoint: per seed, paired slice-accuracy gap (random minus group-aware, same training seed) with a
   group-resampling bootstrap; summary = mean gap over the 3 seeds with a seed x group bootstrap CI.
   Group-level macro-F1 gap reported the same way as a secondary endpoint.
B. Shuffled-mask control: global arm, seg-weight 0.5, each image's expert mask replaced by the mask of another
   image (one fixed derangement over all 3,064 slices, permutation seed 20261203, independent of class and of the
   training seed). Training seeds 42, 123, 2026.
   Contrasts (group-level macro-F1, same statistics as the main analysis, both seed-fixed and seed-random intervals):
   B1 global (true masks) - shuffled: tests whether the supervision gain needs the image's own tumour mask.
   B2 shuffled - seg-free: tests whether an uninformative dense loss alone helps.
   Interpretation fixed now: if B1 CI excludes 0 (>0), the gain is attributed to tumour-specific supervision;
   if B1 is within +/-2 pp and B2 > 0, the gain is attributed to the extra loss; otherwise inconclusive.
