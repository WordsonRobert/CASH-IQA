#!/usr/bin/env python3
"""
Significance of the in-domain gain (nested protocol, tpe_hb) without treating the 10 splits as independent.

The 10 outer splits re-draw train and test parts from the same images, so the per-split differences are correlated.
stage4_analysis.py reports the paired Wilcoxon test over splits (the usual practice). This script adds three checks:

  1. cluster bootstrap   resamples the independent units of a dataset (reference images for synthetic sets, images for
                         authentic sets) and recomputes the mean paired SROCC difference over the 10 splits. A unit that
                         occurs in several test parts is resampled jointly in all of them. The trained models stay fixed,
                         so this covers the sampling of test content, not the re-drawing of the training part.
  2. corrected t-test    Nadeau & Bengio (2003): variance factor 1/n + n_test/n_train instead of 1/n. It also covers the
                         training part and is conservative. Differences of raw SROCC.
  3. across datasets     Wilcoxon signed-rank test over the 6 datasets, one mean difference each (Demsar, 2006).
                         The datasets are independent; with n = 6 the smallest two-sided p is 0.03125.

Reads  results/predictions_nested.npz (test predictions of tpe_hb and the ridge baselines), features/*/meta.csv,
       results/stage1_automl
Writes results/tables/significance_robust.csv            python robust_significance.py     (about 2 min, CPU)
"""
import json, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, wilcoxon, t as tdist

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
DS = ["kadid10k", "csiq", "tid2013", "koniq10k", "livec", "spaq"]
E = ["arniqa", "contrique", "resnet50", "dinov2", "clip", "mae"]
B, SEED, N = 2000, 0, 10


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i])); a[i] = run
    return a


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def main():
    Z = np.load(R / "predictions_nested.npz"); rng = np.random.default_rng(SEED); rows = []
    for ds in DS:
        meta = pd.read_csv(ROOT / "features" / ds / "meta.csv")
        unit, names = pd.factorize(meta["ref"].astype(str)); parts = []; ratio = []
        for k in range(N):
            te = Z[f"{ds}/{k}/test_idx"]
            base = json.loads((R / f"stage1_automl/main/nested/{ds}/split{k:02d}/baselines.json").read_text())["baselines"]
            best = max(E, key=lambda e: base[f"ridge_{e}"]["inner"])                 # chosen on inner CV, not on test
            parts.append((unit[te], meta["q"].values[te], Z[f"{ds}/{k}/tpe_hb"], Z[f"{ds}/{k}/ridge_concat"], Z[f"{ds}/{k}/ridge_{best}"]))
            ratio.append(len(te) / (len(meta) - len(te)))

        def diffs(w=None):
            out = []
            for u, *cols in parts:
                i = np.arange(len(u)) if w is None else np.repeat(np.arange(len(u)), w[u])
                if len(np.unique(u[i])) < 2: continue
                q, a, b, c = (rankdata(x[i]) for x in cols)
                s = pearson(q, a); out.append((s - pearson(q, b), s - pearson(q, c)))
            return np.array(out)

        d = diffs(); G = len(names)
        boot = np.array([diffs(np.bincount(rng.integers(0, G, G), minlength=G)).mean(0) for _ in range(B)])
        for j, name in enumerate(["ridge_concat", "best_single_ridge"]):
            x, y = boot[:, j], d[:, j]
            se = math.sqrt((1 / N + float(np.mean(ratio))) * y.var(ddof=1))
            rows.append(dict(baseline=name, ds=ds, n_units=G, mean_diff=y.mean(), wins=int((y > 0).sum()),
                             boot_lo95=np.percentile(x, 2.5), boot_hi95=np.percentile(x, 97.5),
                             p_boot=min(1.0, 2 * (min((x <= 0).sum(), (x >= 0).sum()) + 1) / (B + 1)),
                             p_wilcoxon=wilcoxon(y).pvalue, p_corrected_t=2 * tdist.sf(abs(y.mean() / se), N - 1)))
    df = pd.DataFrame(rows).sort_values("baseline", ascending=False, kind="stable").reset_index(drop=True)
    for c in ["boot", "wilcoxon", "corrected_t"]:
        df[f"p_{c}_holm"] = 0.0
        for b in df.baseline.unique():
            m = df.baseline == b; df.loc[m, f"p_{c}_holm"] = holm(df.loc[m, f"p_{c}"])
    df["p_across_datasets"] = df.baseline.map({b: wilcoxon(g.mean_diff).pvalue for b, g in df.groupby("baseline")})
    df.to_csv(R / "tables" / "significance_robust.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.round(4).to_string(index=False)); print("\nwrote results/tables/significance_robust.csv")


if __name__ == "__main__":
    main()
