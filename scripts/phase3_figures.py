"""All tables and figures of Phases 3 and 6 (T1–T7, F3–F9), from results/results.csv and the saved models.

Run from finalproject/ after scripts/phase3_run_all.py and, for the four-method versions, after the Phase 6
sweep (scripts/phase5_run_all.py --group sweep) and scripts/phase6_postprocess.py. Re-aggregates
results/results.csv first, so the CSV always contains every finished run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn import analysis  # noqa: E402
from lvpinn.experiments import aggregate  # noqa: E402
from lvpinn.plotting import plot_f3, plot_f4, plot_f5, plot_f6, plot_f7, plot_f8, plot_f9  # noqa: E402

F4_MATURITIES = (0.25, 1.0, 2.0)


def main(root: Path = ROOT) -> None:
    aggregate(root)
    frame = pd.read_csv(root / "results" / "results.csv")
    weak_done = {"WF", "STWF"} <= set(frame["method"]) and "pde_residual_rms" in frame
    figures, results = root / "figures", root / "results"
    figures.mkdir(exist_ok=True)

    tables = {"T1": analysis.t1_table(frame), "T2_paired": analysis.t2_paired(frame),
              "T3_pooled": analysis.pooled_paired(frame),
              "T4_price_sigma_tracking": analysis.price_sigma_tracking(frame)}
    if weak_done:
        tables.update({"T2w_weak_paired": analysis.weak_paired(frame), "T2s_short_maturity_paired": analysis.short_maturity_paired(frame),
                       "T3w_weak_pooled": analysis.weak_pooled(frame), "T6_runtime": analysis.runtime_table(frame, analysis.adam_step_ms(root)),
                       "T7_pde_consistency": analysis.pde_consistency(frame)})
    tracking = analysis.validation_tracking(root)
    tracking.to_csv(results / "validation_tracking_runs.csv", index=False)
    tables["validation_tracking"] = analysis.validation_tracking_summary(tracking)
    for name, table in tables.items():
        table.to_csv(results / f"{name}.csv", index=False)
        (results / f"{name}.md").write_text(analysis.to_markdown(table) + "\n")
        print(f"\n{name}\n{analysis.to_markdown(table)}")

    plot_f3(analysis.f3_panels(root, frame), figures / "F3_sigma_heatmaps.png")
    plot_f4(analysis.f4_slices(root, F4_MATURITIES), F4_MATURITIES, figures / "F4_sigma_slices.png")
    plot_f5(analysis.f5_data(frame), figures / "F5_noise_sweep.png")
    plot_f6(analysis.f6_data(frame), figures / "F6_sparsity_sweep.png")
    if weak_done:
        profiles = pd.read_csv(results / "phase6_profiles.csv")
        plot_f8(analysis.f8_data(profiles), figures / "F8_sigma_error_by_maturity.png")
        plot_f9(analysis.f9_data(frame), figures / "F9_runtime.png")
    history = json.loads((results / "phase3" / "runs" / "A_eta0.5_n21x8_seed0_default.json").read_text())["history"]
    plot_f7(history, figures / "F7_training_curves.png", "Training curves: Surface A, η = 0.5, seed 0")
    print("\nfigures written to", figures)


if __name__ == "__main__":
    main()
