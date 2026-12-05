# Machine Forecast Disagreement (SML)

Stony Brook SML team project, Fall 2026, advised by Dr. Danling Jiang.

We train a crowd of machine learning "investors" on stock data and measure how much their return forecasts disagree. The question: do stocks the models disagree about earn lower returns next month? Theory (Miller, 1977) says yes, because when short selling is hard, prices reflect the most optimistic investors and the stock ends up overpriced.

Our twist on the original MFD paper is splitting the investors into two tracks: one sees only **accounting** features (76) and one sees only **market** features (51). That gives three scores per stock: accounting disagreement, market disagreement, and the gap between the two tracks.

## Results (2005 to 2015, 131 test months)

Each month we buy the 10% of stocks with the lowest disagreement and short the 10% with the highest (equal weighted, Newey-West t-stats).

| Score | Return per month | t-stat | Six-factor alpha |
|---|---|---|---|
| Accounting disagreement | 0.86% | 2.61 | 0.56% (t = 2.06) |
| Market disagreement | 0.72% | 2.09 | 0.74% (t = 3.89) |
| Cross-track gap | 0.78% | 2.61 | 0.76% (t = 3.59) |
| Combined within-track | 1.01% | 2.89 | pending |

- High-disagreement stocks earn almost nothing (about 0.1% a month), so the paper's main finding holds in our data.
- Most of the effect comes from small stocks. Value-weighted spreads are not significant.
- The result gets stronger without 2008 to 2009, so it is not a crisis artifact.
- Calm and stressed months (VIX above 19.2) look about the same (p = 0.96), unlike the paper.
- The forecasts themselves are only slightly better than chance at ranking stocks (rank IC about 0.036 for both tracks).

## How it works

1. **Data** (`src/full_preprocess_colab.py`): cleans the 2000 to 2015 JKP U.S. panel from 1.02M to 483K stock-months and writes 192 monthly Parquet files. `config/feature_manifest.json` lists the features in each track and the 24 mixed features we left out.
2. **Investors** (`src/investor_rf.py`): 50 per track, each a GPU random forest (XGBoost, 2,000 trees, depth 3) trained on a random half of its track's features.
3. **Rolling run** (`src/rolling_window.py`, `src/experiment_runner.py`): refits every year on the previous 60 months and forecasts 2005 to 2015. That is 1,100 model fits, about 2.4 GPU-hours on NVwulf.
4. **Scores** (`src/evaluate_oos.py`): turns the forecasts into disagreement scores and accuracy stats and saves `mfd_60.csv`.

## Running it on NVwulf

Copy the monthly files to scratch with `feature_manifest.json` next to the `monthly/` folder, then from the repo root:

```bash
export SML_DATA_DIR=/lustre/nvwulf/scratch/akummetha/sml-data/monthly
export SML_PYTHON=/lustre/nvwulf/home/akummetha/conda/envs/sml/bin/python
export SML_OUTPUT_DIR=/lustre/nvwulf/scratch/akummetha/sml-full-60-$(date +%Y%m%d-%H%M%S)
export SML_GPU_PARTITION=b40x4
export SML_MAX_PARALLEL=2
bash slurm/submit_full_60.sh
```

Progress is in `submitted-jobs-60.txt` and `logs/` in the output folder. To resume, keep the same output folder, set `SML_RESUME=1`, and rerun. Scratch is purged after 30 days, so copy results off once the run finishes.

## Where things are

- `src/` pipeline code, plus `data_analysis.ipynb` for data exploration
- `slurm/` job scripts for NVwulf
- `analysis/` and `docs/` forecast accuracy notebook and report
- `tests/` unit tests

The output files (`mfd_60.csv`, accuracy files, and the portfolio and regime results with charts) are too large for GitHub and live in the team Drive folder `mfd_60_month_results_20261030`. Note: the `mfd` column in `mfd_60.csv` is the cross-track gap, not the paper's pooled measure.

## Next steps

- Get data past 2015 so we can run the paper's 120-month window and test more years.
- Check whether the signal survives in larger, easier-to-trade stocks.

## Team

Anju (lead, data prep and NVwulf run), Junwei, Matthew, Daehyun, Karina
