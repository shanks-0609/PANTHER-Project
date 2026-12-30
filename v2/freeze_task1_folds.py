"""Freeze Task 1 patient-proxy folds without changing the development split."""
import hashlib
import json
from pathlib import Path

from sklearn.model_selection import GroupKFold

from v2.data_audit import MANIFEST, patient


def freeze_folds(manifest=MANIFEST):
    source_bytes = manifest.read_bytes()
    source = json.loads(source_bytes)
    rows = sorted(source["1"]["train"] + source["1"]["val"], key=lambda row: row["image"])
    groups = [patient(row["image"]) for row in rows]
    if len(rows) != 92 or len({row["image"] for row in rows}) != len(rows):
        raise ValueError("Expected 92 distinct audited Task 1 cases")
    output = manifest.parent / "task1-folds"
    output.mkdir(exist_ok=True)
    covered = set()
    for fold, (train, val) in enumerate(GroupKFold(n_splits=5, shuffle=True, random_state=42).split(rows, groups=groups)):
        held = {groups[i] for i in val}
        if held & {groups[i] for i in train} or held & covered:
            raise RuntimeError("Patient group overlap")
        covered.update(held)
        payload = dict(
            root=source["root"], source_sha256=hashlib.sha256(source_bytes).hexdigest(),
            seed=42, fold=fold,
            **{"1": {"train": [rows[i] for i in train], "val": [rows[i] for i in val]},
               "2": {"val": source["2"]["val"]}},
        )
        path = output / f"fold-{fold}.json"
        content = json.dumps(payload, indent=2) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Existing fold definition differs: {path}")
        path.write_text(content, encoding="utf-8")
        print(f"Fold {fold}: {len(train)} training, {len(val)} held out")
    if covered != set(groups):
        raise RuntimeError("Incomplete validation coverage")


if __name__ == "__main__":
    freeze_folds()
