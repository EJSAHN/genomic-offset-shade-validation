"""Describe relative wins, absolute gains, cover calibration, and paired nonzero rescoring using archived decisions.

Run from any directory with Python and pandas. The counts describe overlapping
cell by chromosome by climate-model evaluations, not biological replicates.
The cell ranks describe the conditional no-PC example only.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def contrasts(root):
    res = Path(root) / "results"
    fold = pd.read_csv(res / "fold_decision_loss_ledger.csv.gz")
    if len(fold) != 56133:
        raise ValueError("Expected the complete focal holdout table")
    if not np.allclose(fold.reduction_pct, 100*(1-fold.go_c/fold.go_0), atol=1e-8, rtol=1e-10):
        raise ValueError("Reduction differs from the distance ratio")
    keys = ["heldout_chr", "heldout_gcm", "cell_5m"]
    def matrix(penalty):
        keep = (fold.action_lambda == penalty) & (fold.judge_lambda == penalty)
        a = fold[keep].pivot(index=keys, columns="rule", values=["reduction_pct", "chosen_cover_pct"])
        if len(a) != 693 or a.isna().any().any():
            raise ValueError("Incomplete pairings")
        return a.reduction_pct, a.chosen_cover_pct
    eps = 1e-9
    r, c = matrix(1.)
    g = r.genomic
    win = g > r.M0_climate_coords + eps
    zero = c.genomic.abs() < eps
    low, _ = matrix(.0001)
    delta = low.genomic - low.fixed_30
    cells = pd.read_csv(res / "posthoc_nopc_limit_cells.csv")
    first, control, target = cells.cover_limit, cells.cover_M0, cells.cover_target
    if len(cells) != 21 or not target.between(0,50,inclusive="neither").all():
        raise ValueError("Interior planted optima required")
    # In this affine setting, projected distance is proportional to the
    # absolute deviation from the interior optimum for each cell.
    gain = 100*(1-(first-target).abs()/target)
    control_gain = 100*(1-(control-target).abs()/target)
    np.testing.assert_allclose(gain-control_gain, cells.target_delta_pp, atol=1e-8, rtol=0)
    # Paired rescoring of the 22 nonzero genomic prescriptions at selection lambda = 1
    meta = pd.read_csv(Path(root) / "data" / "processed" / "uganda_canephora_metadata.csv")
    forest_map = meta.groupby("cell_5m")["forest_id"].agg(lambda s: "|".join(sorted(set(s))))
    sub1 = fold[(fold.action_lambda == 1.0) & (fold.rule.isin(["genomic", "M0_climate_coords", "fixed_0"]))]
    cov1 = sub1.pivot(index=keys, columns=["judge_lambda", "rule"], values="chosen_cover_pct")
    red1 = sub1.pivot(index=keys, columns=["judge_lambda", "rule"], values="reduction_pct")
    if cov1.shape != (693, 9) or red1.shape != (693, 9) or cov1.isna().any().any() or red1.isna().any().any():
        raise ValueError("Incomplete selection lambda = 1 paired table")
    for rule_name in ("genomic", "M0_climate_coords", "fixed_0"):
        if not (cov1.xs(rule_name, level="rule", axis=1).nunique(axis=1) == 1).all():
            raise ValueError(f"Chosen cover varied across scoring penalties for {rule_name}")
    nz_mask = cov1[(1.0, "genomic")] > eps
    nz_idx = cov1.index[nz_mask]
    nz_forests = sorted(set(nz_idx.get_level_values("cell_5m").map(forest_map)))
    nz_gcms = sorted(set(nz_idx.get_level_values("heldout_gcm")))
    p22 = {}
    for lam, tag in ((1.0, "1"), (0.05, "005"), (0.0001, "1e4")):
        g_s = red1.loc[nz_mask, (lam, "genomic")]
        m_s = red1.loc[nz_mask, (lam, "M0_climate_coords")]
        p22[f"paired22_beat_open_{tag}"] = int((g_s > eps).sum())
        p22[f"paired22_beat_m0_{tag}"] = int((g_s > m_s + eps).sum())
        p22[f"paired22_g_mean_{tag}_pct"] = float(g_s.mean())
        p22[f"paired22_m0_mean_{tag}_pct"] = float(m_s.mean())
        p22[f"paired22_delta_{tag}_pp"] = float((g_s - m_s).mean())
    out = dict(
        wins=int(win.sum()), wins_open=int((win & zero).sum()),
        wins_worse=int((win & (g < -eps)).sum()),
        wins_better=int((win & (g > eps)).sum()),
        shared_open=int((zero & (c.M0_climate_coords.abs() < eps)).sum()),
        n_win_30=int((delta>eps).sum()), n_loss_30=int((delta<-eps).sum()),
        mean_win_pp=float(delta[delta>eps].mean()), mean_loss_pp=float(-delta[delta<-eps].mean()),
        mean_margin_pp=float(delta.mean()),
        rank_rho=float(first.rank().corr(target.rank())),
        g_below=int((first < target).sum()), lower_than_control=int((first < control).sum()),
        control_below=int((control < target).sum()),
        overshoot=int(((first < target) & (control > target) & ((first-target).abs() > (control-target).abs())).sum()),
        closer_control=int(((control-target).abs() < (first-target).abs()).sum()),
        target_gain_positive=int((gain>eps).sum()),
        paired22_n=int(nz_mask.sum()),
        paired22_cells=int(nz_idx.get_level_values("cell_5m").nunique()),
        paired22_forest=nz_forests[0] if len(nz_forests) == 1 else "|".join(nz_forests),
        paired22_gcm=nz_gcms[0] if len(nz_gcms) == 1 else "|".join(nz_gcms),
    )
    out.update(p22)
    return out
if __name__ == "__main__":
    print(json.dumps(contrasts(Path(__file__).resolve().parents[1]),indent=2))
