"""Step 1.10: figures F1 and F2 from the saved data files. Run from finalproject/."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.data_generation import dataset_name, load_dataset  # noqa: E402
from lvpinn.plotting import plot_f1, plot_f2  # noqa: E402

DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
NOISY_ETA = 1.0


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    clean = {s: load_dataset(DATA_DIR / f"{dataset_name(s, 0.0, 21, 8, 0)}.npz") for s in ("A", "B")}
    plot_f1(clean, FIG_DIR / "F1_true_local_vol.png")
    for surface in ("A", "B"):
        noisy = load_dataset(DATA_DIR / f"{dataset_name(surface, NOISY_ETA, 21, 8, 0)}.npz")
        plot_f2(clean[surface], noisy, surface, NOISY_ETA, FIG_DIR / f"F2_smiles_{surface}.png")
    print("figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
