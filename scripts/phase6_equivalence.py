"""Phase 6 check: on trained sweep nets (WF and STWF), the WF residual equals the strong residual tested against
the same hats (integration by parts holds on the nets actually trained), up to rounding.

Run from finalproject/:  python3 scripts/phase6_equivalence.py   ->  results/phase6_equivalence.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lvpinn.experiments import load_phase5_models  # noqa: E402
from lvpinn.weak_form import WFQuadrature, strong_tested_residuals, wf_residuals  # noqa: E402

torch.set_default_dtype(torch.float64)
Z_RANGE = (-2.5, 1.5)
T_EQ = torch.tensor([1 / 52, 1 / 12, 0.25, 0.5, 1.0, 2.0])
# Seeds 1 and 3 of every setting: none of these is a copied Phase 5 net, which was already checked there
SAMPLE = [f"{setting}_n21x8_seed{seed}_{method}_sweep" for setting in ("A_eta0", "A_eta0.5", "B_eta0.5")
          for seed in (1, 3) for method in ("WF", "STWF")]


def main() -> None:
    quad = WFQuadrature(Z_RANGE, n_per_half=8)
    report = {}
    for name in SAMPLE:
        price_net, vol_net = load_phase5_models(ROOT / "models" / "phase5" / f"{name}.pt")
        weak = wf_residuals(price_net, vol_net, T_EQ, quad).detach()
        strong = strong_tested_residuals(price_net, vol_net, T_EQ, quad).detach()
        report[name] = dict(max_difference=float((weak - strong).abs().max()), max_residual=float(strong.abs().max()))
        print(f"{name}: max |R^WF - int R_strong phi| = {report[name]['max_difference']:.1e} vp "
              f"(residuals up to {report[name]['max_residual']:.2f} vp)")
    (ROOT / "results" / "phase6_equivalence.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
