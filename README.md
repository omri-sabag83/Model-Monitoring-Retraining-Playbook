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
| 2 | `02_data_drift.ipynb` | Did the inputs move? PSI and KS test by hand against the training months' own spread; why a p-value flags tiny gaps at hundreds of hours |
| 3 | `03_concept_drift.ipynb` | Same inputs, different outcome? The MAE's rise split into input mix vs. relationship change (rate vs. mix), tested on built cases with a known answer |
| 4 | `04_monitoring_before_outcomes.ipynb` | What can be watched before the outcomes arrive? Three early signals (inputs, the predictions' mix, the average prediction) checked against the months that really decayed; why prediction monitors cannot see concept drift |
| 5 | `05_thresholds_and_alerts.ipynb` | How high must a month's MAE be before acting? Thresholds from the launch check's own ups and downs; false alarms against late alarms on built months; the cheapest rule from the ratio of the 2 mistakes' costs; why a busy month can look decayed |
| 6 | `06_retraining_strategies.ipynb` | When and on which hours to retrain? Never vs. every month; all the hours so far vs. a recent window; every month, every quarter or when the alert fires, weighed by error, number of retrainings and how far the predictions shift |
| 7 | `07_champion_vs_challenger.ipynb` | Is the retrained model really better? The champion and a challenger graded on the same unseen month; the gap's range from a paired bootstrap of the days; a swap rule with a minimum gain, tested on a twin with a known answer; 5 quarterly decisions checked against the months that followed |
| 8 | `08_monitoring_report.ipynb` | One month's monitoring report, built from Modules 1 to 7: what changed, why, how sure we are, and what to do; replace the model or keep it, how often to retrain, and research leads |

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
holds the shared loader, the 3 fixed time frames (the training hours, the launch check, the live months) and the model. The notebooks
keep their outputs, so every number can be read without the data.
