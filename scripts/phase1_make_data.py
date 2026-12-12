"""Steps 1.5–1.9: generate (lvpinn.data_generation.generate_all_datasets), save and re-verify all data sets.

Run from finalproject/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn import data_generation as dg  # noqa: E402

DATA_DIR = ROOT / "data"


def generate() -> dict:
    return dg.generate_all_datasets(DATA_DIR)


def verify() -> dict:
    """Reload every file and check the invariants the later phases rely on."""
    paths = sorted(DATA_DIR.glob("*.npz"))
    checks = dict(n_files=len(paths), split_counts={})
    test_signature: dict[tuple, bytes] = {}
    full_values: dict[tuple, dict] = {}
    for path in paths:
        data = dg.load_dataset(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        key = (meta["surface"], meta["eta_volpts"], meta["seed"])
        n_label = (meta["n_strikes"], meta["n_maturities"])
        assert not np.isnan(data["iv_obs"]).any(), path
        assert np.all(np.isin(data["split"], list(dg.SPLIT_CODES.values()))), path
        assert np.allclose(data["C"], data["c"] * dg.S0 * np.exp(-dg.DIVIDEND * data["T"]), rtol=1e-13, atol=1e-12), path
        assert np.allclose(data["K"], data["F"] * np.exp(data["y"])), path
        if meta["eta_volpts"] > 0:
            assert np.allclose(np.round(data["C"] / dg.TICK), data["C"] / dg.TICK, atol=1e-6), f"not on tick: {path}"
        else:
            assert np.array_equal(data["c"], data["c_clean"]), path
        # Test set must be identical (same quotes, same values) in every sparsity level
        test_rows = data["split"] >= dg.SPLIT_CODES["test_strike"]
        signature = np.concatenate([data["mat_idx"][test_rows], data["strike_idx"][test_rows], data["c"][test_rows]]).tobytes()
        assert test_signature.setdefault(key, signature) == signature, f"test set differs: {path}"
        # Training pool must never contain a test strike or the test maturity
        pool = data["split"] <= dg.SPLIT_CODES["val"]
        assert not np.any(data["strike_idx"][pool] % 4 == 1) and not np.any(data["mat_idx"][pool] == dg.TEST_MATURITY_INDEX), path
        checks["split_counts"].setdefault(f"n{n_label[0]}x{n_label[1]}", meta["split_counts"])
        if n_label == (21, 8):
            full_values[key] = {(m, s): v for m, s, v in zip(data["mat_idx"], data["strike_idx"], data["c"])}
    # Sparse sets must be exact subsets of the full set (noise drawn once, then subsampled)
    for path in paths:
        data = dg.load_dataset(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        reference = full_values[(meta["surface"], meta["eta_volpts"], meta["seed"])]
        assert all(reference[(m, s)] == v for m, s, v in zip(data["mat_idx"], data["strike_idx"], data["c"])), path
    checks["all_invariants_passed"] = True
    return checks


def main() -> None:
    summary = generate()
    summary["verification"] = verify()
    out = ROOT / "results" / "phase1_data_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["verification"], indent=2))
    noise = summary["noise"]
    for eta in dg.ETAS:
        rows = [row for row in noise if row["eta"] == eta]
        print(f"eta={eta}: tick RMS {np.mean([r['tick_err_volpts_rms'] for r in rows]):.3f} vp, "
              f"tick max {max(r['tick_err_volpts_max'] for r in rows):.3f} vp, "
              f"total RMS {np.mean([r['total_err_volpts_rms'] for r in rows]):.3f} vp, "
              f"clipped {sum(r['n_clipped'] for r in rows)}")


if __name__ == "__main__":
    main()
