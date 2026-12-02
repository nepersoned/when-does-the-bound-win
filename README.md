# When Does the Bound Win? — code and results

Code, trained models and result summaries for the CPAIOR 2027 submission
"When Does the Bound Win? Mapping Optimality-Gap Estimation from a Few Heuristic Runs".

The scripts are research code: each one regenerates one part of the paper from the stored runs. They are kept as they were
used, with local paths replaced by `./data` (processed data) and `./raw` (downloaded sources).

## Setup

```
pip install -r requirements.txt
```

Python 3.11. CPU only. Instance solving uses HiGHS (`highspy`) and OR-Tools CP-SAT.

## Data

Third-party data are not redistributed; download them into `./raw` and build the tasks with the `build_*` scripts.

| Test bed | Source | Build |
|---|---|---|
| Exhaustive tables | public HPO / fitness-landscape tables | `build_tasks.py` |
| COCO | COCO data archive (bbob) | `build_coco.py` |
| RCPSP j30, JSP | PSPLIB; closed job-shop instances | `factory_gen.py`, `build_factory.py`, `bounds_lp.py`, `bounds_cpsat.py` |
| Weise JSSP | moptipy JSSP experiment logs (T. Weise) | `build_weise.py` |
| Hard job shops | Taillard / DMU instances closed in the literature | `build_jsp_hard.py`, `build_jsp_hard2.py`, `cpsat_runs.py`, `cpsat_runs2.py` |
| TSP | TSPLIB (EUC_2D, 50-1000 cities) | `tsp_gen.py`, `tsp_ils.py` |
| GAP | generated (type D, Chu & Beasley) | `gap_gen.py`, `gap_runs.py`, `gap_rho.py`, `gap_rho2.py`, `gap_rho3.py`, `gap_highs.py` |
| MIPLIB 2017 | miplib.zib.de (benchmark set, `miplib2017-v31.solu`) | `miplib_runs.py` |
| Facility location | generated (Cornuejols et al. 1991) | `cfl_gen.py`, `cfl_runs.py` |

## Estimators

`floor_v1.py` (E8, bound-free network; classical baselines), `floor_v2.py` (E9, with the bound), `eval_lp.py` (E6/E7,
quantile regression and gradient boosting). Trained weights: `model_v1b.pt` (E8), `model_v2.pt` (E9); all are trained on
synthetic run sets only.

## Paper parts and scripts

| Paper | Scripts | Results |
|---|---|---|
| Sect. 3, minimax weight | `minimax.py` | printed |
| Table 2 (crossover and forecast) | `eval_w1.py`, `eval_w5.py` | `results_w5/` |
| Fig. 1, Table 3 (the map) | `eval_sweep.py`, `eval_tsp.py`, `eval_gap_sweep.py`, `figures/make_figs.py` | `results_sweep/` |
| Table 4 (no bound, loose bound) | `eval_sweep.py`, `eval_w4.py`, `eval_w6b.py`, `eval_gap_cooke.py` | `results_sweep/`, `results_w4/` |
| Sect. 5.3 (real bounds) | `bounds_lp.py`, `bounds_cpsat.py` | `results_lp/` |
| Sect. 5.5 (transfer across sizes) | `eval_w6.py`, `eval_tsp.py`, `eval_tsp_ils.py`, `eval_mip.py`, `eval_w7.py`-`eval_w10_size.py`, `eval_jspbig.py` | `results_w6/`-`results_w8/` |
| Sect. 5.6, Table 5 (what predicts transfer) | `rho_proxy.py` (tests 1-2, proxies), `rho3_analysis.py`, `test3x.py`, `homog_analysis.py`, `tsp4.py` | `results_w8/` |
| Sect. 5.7, Fig. 2 (solver runs) | `gap_highs.py`, `miplib_analysis.py`, `cfl_analysis.py`, `cfl_weak.py`, `figures/make_fig_rho.py` | `results_w8/` |
| Sect. 6, Table 6 (guide, stop rule) | `guide_e2e.py`, `guide_e2e_weise.py`, `v18_analysis.py`, `calcurve.py`, `stop_rule.py` | `results_w8/` |

Run a script with `python -I <script>.py` from this folder. Most analyses print a log; the stored logs are in the
`results_*` folders.

## License

Code: MIT (see `LICENSE`). Third-party instances and logs keep their own licenses.
