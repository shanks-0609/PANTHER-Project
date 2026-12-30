"""Native-grid tumor metrics. Surface samples are boundary voxel centers."""
import numpy as np
from scipy.ndimage import binary_erosion, find_objects
from scipy.spatial import cKDTree


def dice(pred, truth):
    denominator = pred.sum() + truth.sum()
    return float(2 * np.count_nonzero(pred & truth) / denominator) if denominator else 1.0


def _surface(mask, spacing):
    box = find_objects(mask, max_label=1)[0]
    crop = mask[box]
    indices = np.argwhere(crop & ~binary_erosion(crop))
    return (indices + [s.start for s in box]) * spacing


def tumor_metrics(pred, truth, spacing_zyx):
    """Inputs are original class IDs, in SimpleITK array order (z, y, x)."""
    if pred.shape != truth.shape:
        raise ValueError("Masks must be aligned")
    spacing = np.asarray(spacing_zyx)
    a, b = pred == 1, truth == 1
    result = {
        "dice": dice(a, b),
        "volume_error_ml": (int(a.sum()) - int(b.sum())) * float(spacing.prod()) / 1000,
        "empty_prediction": not a.any(),
    }
    if not a.any() or not b.any():
        # Missing surfaces do not have finite distance. Never silently score them as zero.
        return dict(result, surface_dice_5mm=result["dice"], masd_mm=None, hd95_mm=None)
    p, q = _surface(a, spacing), _surface(b, spacing)
    pq = cKDTree(q).query(p)[0]
    qp = cKDTree(p).query(q)[0]
    return dict(
        result,
        surface_dice_5mm=float((np.sum(pq <= 5) + np.sum(qp <= 5)) / (len(p) + len(q))),
        masd_mm=float((pq.mean() + qp.mean()) / 2),
        hd95_mm=float(max(np.percentile(pq, 95), np.percentile(qp, 95))),
    )


def summarize(rows):
    summary = {"cases": len(rows), "empty_predictions": sum(r["empty_prediction"] for r in rows)}
    for key in ("dice", "surface_dice_5mm", "masd_mm", "hd95_mm"):
        values = [r[key] for r in rows if r[key] is not None]
        summary[key] = float(np.mean(values)) if values else None
    summary["finite_distance_cases"] = sum(r["masd_mm"] is not None for r in rows)
    summary["volume_rmse_ml"] = float(np.sqrt(np.mean([r["volume_error_ml"] ** 2 for r in rows])))
    return summary
