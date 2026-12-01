# DSCI 552 Homework 8

Haresh Sambandamoorthy

The supplied data files are preserved under `data/`. The notebook displays the executed results; the complete numerical experiments are implemented in `hw8.py`. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python hw8.py
python make_outputs.py
jupyter notebook DSCI_552_HW8.ipynb
```

The notebook reads the included computed CSV results by default. Run the commands above (or set `RECOMPUTE=True` in the notebook) to regenerate them. Monte Carlo seeds are fixed. Use `hw8.run_all(jobs=1)` if parallel workers are not available.

Question 1 uses 30 paired train/test splits, 456 training and 113 testing observations. Question 2 uses a fixed random 900/472 split and 50 paired trials with 90 pool sizes. CSV files contain actual trial-level values. `make_outputs.py` validates row counts, ranges, sample counts, paired endpoints, and recomputes all representative-run metrics from saved predictions.

Implementation decisions: Q1 uses standardization for SVMs and min-max scaling for clustering; Q2 standardizes each labeled pool and each CV fold. L1 squared-hinge SVMs use LIBLINEAR with a convex numerical fallback for any stalled solver, preserving the objective. Q2 starts with five randomly selected examples per class to permit stratified five-fold CV; active-learning ties are randomized reproducibly. Spectral clustering is transductive for test evaluation, using training labels only for the cluster-to-class majority mapping. The test features are involved in the joint spectral fit; this is not an inductive holdout estimate. No test labels enter any training or class mapping.
