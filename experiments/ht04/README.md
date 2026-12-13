# HT04 — Spectrally resolved activation-defect propagation

Reproduction (Python 3, NumPy, SciPy, pandas; use single-threaded BLAS for comparable timings):

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python flux_baseline.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python fast_coeff.py
python summarize.py
```

`run.py` reproduces 288 single-event certificate evaluations (24 defects, 4 mode budgets, 3 times) and 320 growth-event evaluations (4 projections, 16 events, 5 budgets). The activation code is taken from HT03-E; the single-event material properties are homogeneous with both step and spatially varying temperature data. The reference uses a 32x32 analytic Robin product basis and a bound for omitted modes. Two quadrature orders are compared for the reference coefficients. These are floating-point consistency checks, not interval-arithmetic enclosures. In particular, tiny bound/reference differences at roundoff are tolerated, not interpreted as strict numerical inequalities. Growth tracks only the response to the actual FEM activation jumps, not full temperature solution error; the reference is the same spectral construction at higher rank, not an independently implemented full thermal PDE solution. Unknown history is carried with a global contraction bound. The code uses rectangular domains, unit conductivity/capacity, positive Robin coefficients, aligned conforming triangular meshes, and exact event times.

`flux_baseline.py` reconstructs a global RT0 flux with cellwise mean divergence and includes the within-cell Poincare data oscillation. This is one implementation of an equilibrated negative-norm bound, not a reproduction of the full high-order parabolic estimators in the literature. `fast_coeff.py` compares tensor-factorized integration and elementwise quadrature at identical quadrature orders (3 repeats; median time). It requires aligned rectangular grids and does not accelerate arbitrary unstructured geometries. Timing excludes thermal solve, activation projection, and eigenvalue setup. `single_comparison.csv` merges the baseline data; `timing.csv` stores timing tests. Theorems underlying the spectral certificate apply in exact arithmetic given exact spectral information; certified spectral subspaces on general domains and numerical quadrature/eigenvalue error budgets are future work.
