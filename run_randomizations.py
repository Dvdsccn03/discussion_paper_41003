"""
Experiment 2 - Breiman's randomizations at low and high SNR (Figures 2-3 and Table 1).

MARS function, n = 200 training points, p = 5, 1000 test inputs, R = 200 noise draws,
SNR = 0.05 (very noisy) and SNR = 6 (clean). Eleven methods (see settings.methods_mars).

Output: results/randomizations.json

Usage:
    python run_randomizations.py          # R = 200, as in the paper (about 1 minute on 10 cores)
    python run_randomizations.py 5        # quick test run
"""
import json
import sys
from pathlib import Path

import bias_variance
from settings import mars, methods_mars

RESULTS = Path(__file__).resolve().parent / "results"


def main(R=200):
    rows, meta = bias_variance.run(mars, p=5, n=200, R=R, snrs=[0.05, 6.0], methods=methods_mars())
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "randomizations.json"
    path.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print("saved", path)


if __name__ == "__main__":
    main(*[int(a) for a in sys.argv[1:]])
