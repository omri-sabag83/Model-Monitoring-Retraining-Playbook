# Model Monitoring & Retraining Playbook

A module-by-module learning playbook for the analyst's side of models in
production: **tracking a deployed model's performance over time, telling data
drift from concept drift, and deciding when and how to retrain it**, with every
check written from scratch and every retrained model compared on real numbers.

The program, progress table and per-module detail are in
[CURRICULUM.md](CURRICULUM.md).

| # | Notebook | Topic |
|---|----------|-------|
| 1 | `01_why_models_decay.ipynb` | Monthly grades against a launch check: MAE, bias, relative error; is the decay beyond chance? |

## Dataset

**Bike Sharing**: Fanaee-T, H. (2013). *Bike Sharing.* UCI Machine Learning
Repository. [https://doi.org/10.24432/C5W894](https://doi.org/10.24432/C5W894).
Licensed **CC BY 4.0** (Creative Commons Attribution 4.0). Hourly rentals of
Capital Bikeshare, Washington, DC, 2011–2012, with the weather of each hour.
Not committed: `data/get_data.py` downloads it and checks its checksum.

## Reproduce

```bash
conda activate base                 # tested env: Python 3.13, scikit-learn 1.6.1, pandas 2.2.3
python data/get_data.py             # downloads data/raw/hour.csv (checksummed)
jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
```

All randomness is seeded, so re-running gives identical outputs. `common.py`
holds the shared loader, the fixed time windows and the model. The notebooks
keep their outputs, so every number can be read without the data.
