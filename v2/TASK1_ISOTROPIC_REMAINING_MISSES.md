# Task 1 audit of three remaining missed tumors

The frozen 1 mm epoch-50 model missed four of 92 tumors. Both fixed donor rules recovered the same tumor, leaving three misses shared by the 1 mm result and both donor candidates. This retrospective subset spans folds 3 and 4.

| Archived comparator | Joint misses with tumor overlap |
| --- | ---: |
| Original crop fallback | 0/3 |
| Original gated rescue | 0/3 |
| Original full union | 0/3 |
| Standalone full-volume transfer | 0/3 |
| Existing boundary rescue | 0/3 |
| Anisotropic epoch 50 | 0/3 |
| 1 mm epoch 25 | 0/3 |
| Anisotropic continuation | 0/3 |
| Tumor-centered training | 0/3 |
| Anisotropic continuation rescue | 0/3 |
| Tumor-centered rescue | 0/3 |

### Inference

Coverage includes 3/3 joint misses and 92/92 scans.

| Arm | Joint misses recovered | Added FP on recovered misses (mL total) | Added FP across completed scans (mL/scan) |
| --- | ---: | ---: | ---: |
| Wider crop | 0/3 | 0.00 | 2.60 |
| Full MRI | 0/3 | 0.00 | 34.10 |
| Mirroring | 0/3 | 0.00 | 0.33 |

### Training seed

Coverage includes 1/3 joint misses and 74/92 scans.

| Arm | Joint misses recovered | Added FP on recovered misses (mL total) | Added FP across completed scans (mL/scan) |
| --- | ---: | ---: | ---: |
| Seed 43 | 0/1 | 0.00 | 0.59 |
| Seed ensemble | 0/1 | 0.00 | 0.21 |
| Seed ensemble + transfer rescue | 0/1 | 0.00 | 0.71 |

A recovery means any overlap with the reference. Added false-positive volume measures new voxels outside the reference relative to the frozen 1 mm prediction.
