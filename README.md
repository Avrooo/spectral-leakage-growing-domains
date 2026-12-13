# Spectral leakage-aware a posteriori error certification for finite element approximation of heat conduction on growing domains

Computational reproducibility archive for the JCAM manuscript (V2), version 1.0.0.

**Author:** Sakib Shahrear Avro, Department of Mechanical Engineering, The University of Texas at El Paso.

Reproducibility archive accompanying the JCAM manuscript V2. Includes finite element solvers, exact- and approximate-mode spectral leakage estimates, residual certification, discontinuous deposition benchmarks, baseline comparisons, raw numerical results, and figure-generation scripts. Numerical certification is conditional on the mathematical assumptions and valid residual and spectral bounds; computations use ordinary floating-point arithmetic.

## Quick start

Tested packaging environment: Python 3.13.5. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/check_data.py
python plots.py
python experiments/jht01_02/audit.py
```

The last three commands check archived data, regenerate all seven manuscript figures, and recalculate earlier certificate statistics. They do not rerun the full PDE simulations. The plot command overwrites the derived PDFs in `figures/`. The audit command rewrites its summary CSV. For fresh PDE simulations use the experiment instructions below, preferably in a separate copy to preserve the release data.

## Repository contents

| Path | Contents |
|---|---|
| `data/` | Frozen V2 figure/table source CSVs |
| `figures/` | Seven original manuscript figure PDFs |
| `plots.py` | Figure regeneration and summary statistics |
| `experiments/ht03*` | Activation and finite element verification |
| `experiments/ht04` | Isolated spectral activation-error tests |
| `experiments/ht05` | General-geometry complete-error estimators |
| `experiments/ht06b` | Scalar-bound ablation and elliptic comparisons |
| `experiments/ht06c` | Retained-error reconstruction |
| `experiments/jht01_02` | Consolidation and discontinuous 1D tests |
| `experiments/jht03_05` | Leakage, 2D analytical references and convergence |
| `experiments/jht08` | Approximate spectral bounds, baseline and irregular-domain tests |
| `docs/` | Reproduction guide, proof audit, release instructions and data provenance |
| `CITATION.cff`, `.zenodo.json` | Release citation and archival metadata |

See [reproduction guide](docs/REPRODUCE.md) for exact entry points and [data provenance](docs/DATA_PROVENANCE.md) for the mapping from V2 CSVs to experiment outputs. Each experiment directory retains its original methodological README. Earlier stages are included as supporting experiments, not independent replications of all claims.

## Scientific limitations

- The exact-mode operator-norm enclosure is a worst-case contraction result, not a lower bound on an individual temperature error. Approximate modes require valid continuous residual and spectral separation bounds.
- 1D and separable 2D tests use analytical modal references with truncation bounds. The 2D complete-error tests use global historical contraction. Irregular hot-deposition tests use refined numerical references rather than certified continuum truth.
- All runs use ordinary floating-point arithmetic, not interval arithmetic. Timing is hardware-dependent. The published-method comparator is an adaptation to the tested Robin setting, not an exact reproduction of all published experiments.
- No general accuracy–cost superiority, arbitrary-growth optimal convergence, or universally sharp irregular-domain estimate is claimed.

## Citation and release

Cite the archived version-specific DOI after the first Zenodo release is published. `CITATION.cff` and `.zenodo.json` contain the initial metadata. A DOI has not yet been assigned; see [release instructions](docs/RELEASE.md). The proposed license is MIT; the author must confirm rights and license selection before publication. No downloaded journal articles or unpublished manuscript PDF/source are included.

## Acknowledgment

The author acknowledges the assistance of ChatGPT (OpenAI) in conducting the literature review, supporting theoretical understanding and mathematical exploration, developing computational code, and improving the grammar and language of the manuscript. The author takes full responsibility for the accuracy, originality and integrity of the work, including all mathematical arguments, computational results and the final manuscript.
