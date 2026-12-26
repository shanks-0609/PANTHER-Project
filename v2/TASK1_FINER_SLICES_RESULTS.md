# Task 1 finer-slice control

Both runs used the same CT initialization, fold, crop method and 25+25 epoch schedule. The patch size was checked on the GPU before training.

- Voxel spacing (z, y, x): (1.5, 1.1875, 1.1875) mm. Physical patch: 192 × 114 × 152 mm. Original physical patch: 192 × 114 × 152 mm.
- Mean tumor Dice: 0.57843 to 0.55821.
- New misses: 1. Recovered misses: 0.
- Paired HD95: 16.85 to 12.90 mm across 18/19 scans.
- Expansion rule met: no.
