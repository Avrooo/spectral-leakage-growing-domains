"""Check the frozen V2 data snapshot; this is not a continuum proof."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
COUNTS = {'all_results':1296,'all_timings':72,'approx':144,'baseline':504,'baseline_HT06B':324,'convergence':10,'heterogeneous':504,'individual':144,'irregular_leakage':504,'irregular_startup':216,'leakage':2016,'leakage_32_comparison':504,'operator_enclosure':320,'reconstructed':144,'tensor2d':1512}
for name, count in COUNTS.items():
    df = pd.read_csv(DATA / (name + '.csv'))
    assert len(df) == count, (name, len(df), count)
    for col in ['error', 'reference_error']:
        if col in df:
            assert np.all(np.isfinite(df[col]) & (df[col] > 0)), (name,col)
    print(f'{name}: {count} rows')
for name, col, ref in [('all_results','bound','error'),('heterogeneous','support','error'),('leakage','bound','error'),('tensor2d','bound','error'),('irregular_startup','retained','reference_error')]:
    d = pd.read_csv(DATA / (name + '.csv'))
    assert (d[col] + 1e-9 >= d[ref]).all(), name
    print(f'{name}: median effectivity {np.median(d[col]/d[ref]):.6f}; no observed upper-bound violations against stored reference (tolerance 1e-9)')
if (ROOT/'DATA_SHA256.txt').exists():
    for row in (ROOT/'DATA_SHA256.txt').read_text().splitlines():
        expected, relpath = row.split('  ', 1)
        assert hashlib.sha256((ROOT/relpath).read_bytes()).hexdigest() == expected, relpath
    print('Frozen CSV checksums verified.')
print('Archived-data checks passed. No claim of interval-certified floating-point or continuum verification.')
