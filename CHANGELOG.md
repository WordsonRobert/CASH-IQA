# Changelog

## 1.0.0 (2026-12-29)

First archived release. Changes since the last commit of October 2026 (no experiment was re-run and no raw result
of stages 0-6 changed):

- **Fidelity check re-run on 10 splits.** The previous table came from 3 splits, although it was described as 10.
  CONTRIQUE on TID2013 is 0.818 (previously 0.735; published 0.843). `verify_features.py` now defaults to 10.
- **Significance without assuming independent splits.** New `03_analysis/robust_significance.py`,
  `results/tables/significance_robust.csv` and `results/predictions_nested.npz`.
- **Corrected statements.** The four search strategies agree within 0.008 (not 0.005); the ARNIQA × CONTRIQUE
  redundancy is dominant on synthetic data only; the TID2013 standing depends on the protocol; the gap to the best
  fine-tuned models is 0.007-0.022.
- **`plan.json` explained.** It is a stage-0 snapshot with the earlier stage-2 budget (400); stage 2 ran at 800.
- Licences, third-party notices, citation metadata and pinned package versions added.
