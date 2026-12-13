# Release packaging validation

- Python 3.13.5; NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8.
- All Python files parsed successfully.
- The 15 frozen manuscript CSV files match the V2 source bundle byte for byte and their SHA-256 checksums are recorded.
- `python tools/check_data.py` passed.
- `python plots.py` regenerated all seven figure PDFs in a disposable repository copy.
- `python experiments/jht01_02/audit.py` completed in that copy and recalculated archived smooth-case and spectral verification summaries.
- Full PDE benchmark suites were not rerun during packaging; the release preserves existing solver scripts and numerical records. No new scientific result or independently reviewed proof is asserted.
