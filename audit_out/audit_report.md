# Dataset Audit - Brain Tumor MRI (Week 01)

- Files inventoried: **3064**
- Patient-ID coverage: **100.0%** (patient-level splits feasible)
- Mask coverage (tumor classes): **100.0%**

## Usable counts per category

| tumor_type   |   files_found |   excluded |   classification_only |   usable_for_classification |   usable_for_segmentation |   slices_usable_seg |   patients_with_id |   patients_usable_seg |
|:-------------|--------------:|-----------:|----------------------:|----------------------------:|--------------------------:|--------------------:|-------------------:|----------------------:|
| glioma       |          1426 |          0 |                     0 |                        1426 |                      1426 |                1426 |                 89 |                    89 |
| meningioma   |           708 |          0 |                     0 |                         708 |                       708 |                 708 |                 82 |                    82 |
| pituitary    |           930 |          0 |                     0 |                         930 |                       930 |                 930 |                 62 |                    62 |
| TOTAL        |          3064 |          0 |                     0 |                        3064 |                      3064 |                3064 |                233 |                   233 |

## Exclusions by reason

None

## Warnings (kept, but review)

None

## Definitions

- **usable_for_segmentation**: image readable, mask present, same shape (and affine for NIfTI), mask non-empty, not a duplicate.
- **classification_only**: valid image with a tumor label but no mask.
- **excluded**: see `exclusions.csv` for file-level reasons.
- Patient IDs from `file_metadata` are trusted; `filename_regex`/`folder_name` IDs should be spot-checked; `unknown` means no patient-level split is possible for that file.

_Research use only. Not a clinical diagnostic dataset audit._