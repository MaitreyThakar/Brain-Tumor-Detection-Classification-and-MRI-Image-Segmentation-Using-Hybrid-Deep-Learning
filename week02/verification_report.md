# Week 02 verification report

Seed 42 | image size 256x256 | split hash `9336899299ac`

## Splits (patient-disjoint, stratified by tumor type)

| split | patients | slices | meningioma (pat/slices) | glioma (pat/slices) | pituitary (pat/slices) | share of slices |
| --- | --- | --- | --- | --- | --- | --- |
| train | 159 | 2036 | 56 / 460 | 61 / 951 | 42 / 625 | 66.4% |
| val | 40 | 514 | 14 / 115 | 15 / 238 | 11 / 161 | 16.8% |
| test | 34 | 514 | 12 / 133 | 13 / 237 | 9 / 144 | 16.8% |
| ALL | 233 | 3064 | 82 / 708 | 89 / 1426 | 62 / 930 | 100.0% |

Test = 15% of patients per class. The remaining patients are in 5 CV folds; default val = fold 0, train = folds 1-4.

## Checks

| check | result | detail |
| --- | --- | --- |
| Patient overlap between splits | PASS | {'train-val': 0, 'train-test': 0, 'val-test': 0} |
| Every slice assigned to exactly one split | PASS | 3064 slices, 0 unassigned |
| One tumor type per patient | PASS | 233 patients |
| All classes present in every split | PASS | missing: none |
| CV folds are patient-disjoint | PASS | 5 folds over 199 patients |
| Split is reproducible (same seed, same result) | PASS | hash 9336899299ac |
| Normalization fitted on training slices only | PASS | fit on 2036 slices / 159 patients; train has 2036 / 159 |
| Cache matches recorded statistics | PASS | max sum difference 0 on 50 slices |
| No mask lost by resizing | PASS | 0 empty after resize; median area change 0.2%, max 5.9% |
| Masks are binary after resizing | PASS | values in {0,1} |
| Augmentation keeps image and mask aligned | PASS | mask-as-image test, mean Dice 0.996, min 0.980, 0/50 masks pushed out of frame |
| Augmentation is deterministic per (seed, epoch, slice) | PASS | same call repeats exactly; a new epoch gives a new augmentation |
| No augmentation on val/test | PASS | output shape (1, 256, 256) |

## Normalization

Fitted on 2036 training slices (159 patients): mean 0.2373, std 0.2458 (on per-slice [0,1] intensities). Applied unchanged to val and test.

| split | slices | norm_mean | norm_std |
| --- | --- | --- | --- |
| train | 2036 | 0.000 | 1.000 |
| val | 514 | 0.030 | 1.010 |
| test | 514 | -0.015 | 1.003 |

Train should be close to mean 0, std 1; val and test close to it but not identical.

## Authors' own folds (cvind.mat)

{
  "available": true,
  "patients": 233,
  "patients_in_multiple_folds": 0,
  "slices_of_those_patients": 0,
  "slices_total": 3064
}
