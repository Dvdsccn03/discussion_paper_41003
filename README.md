# Which randomness regularizes?

Code for *Which randomness regularizes? A discussion of Mentch and Zhou (2020)* (D. Saccone, 2026).

```bash
pip install -r requirements.txt
python run_replication.py      # Experiment 1 -> results/replication.json
python run_randomizations.py   # Experiment 2 -> results/randomizations.json
python make_figures.py         # Figures 1-3  -> figures/
python make_tables.py          # Table 1 and quoted numbers -> results/
```

All runs are seeded. `results/` holds the saved outputs used in the paper.
