# Reproduction guide

Run commands from the indicated experiment directory. Python dependencies are in the root `requirements.txt`. For reproducible thread counts on Linux/macOS, set `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`; PowerShell users can set `$env:OPENBLAS_NUM_THREADS="1"` and corresponding variables. Full runs may be computationally expensive and will overwrite same-named local outputs. The archived root `data/` directory is unchanged by these runs. Runtime measurements vary across machines.

| Directory | Main commands (in order) |
|---|---|
| ht03 | `python verify.py` |
| ht03cd | `python verify.py` |
| ht03e | `python run.py` |
| ht04 | `python run.py`, `python flux_baseline.py`, `python fast_coeff.py`, `python summarize.py` |
| ht05 | `python run.py`, `python audit.py`, `python retained.py`, `python timing.py` |
| ht06b | `python elliptic.py`, `python ablation.py` |
| ht06c | `python experiment.py`, `python summarize.py` (archived batch summaries: `all_results.csv`, `all_timings.csv`) |
| jht01_02 | `python audit.py`, `python heterogeneous.py`, `python spectral_complete.py` |
| jht03_05 | `python leakage.py`, `python operator_enclosure.py`, `python tensor2d.py`, `python convergence.py` |
| jht08 | `python approx.py`, `python individual.py`, `python reconstructed.py`, `python baseline.py`, `python irregular.py`, `python irregular_startup.py`, `python irregular_leakage.py` |

Individual READMEs document reference definitions, parameter choices, and important qualifications. The full original simulation suite has not been freshly rerun as part of release packaging. The verification script checks finite, positive reference errors and key reported counts and effectivities from the archived V2 data; it is not a proof of the estimators. Use `python plots.py` at the repository root for figures from the frozen V2 CSVs. The root CSV files are intentionally separate from working outputs to ensure the published figures can be reconstructed from the exact release snapshot.
