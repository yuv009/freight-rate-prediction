# Freight rate prediction

Predicts the total price (`posted_rate`) of truckload shipments. The model learns from 48,000 loads from January to October 2025 and predicts 12,000 loads in November and December 2025.

**Result:** on months the model had not seen, the average error was $40 per load (1.7%) excluding extreme rates, and $94 (4.1%) including them. See [report.pdf](report.pdf) for the approach and validation.

## Run it

The assignment data is not included in this repository. First copy these four files into this folder (not into `data/`), with exactly these names:

- `train-test.csv`
- `validation.csv`
- `validation-predictions-template.csv`
- `december-chart-inputs.csv`

Then, using Python 3.12 (the version this was tested with), run from this folder:

```bash
python -m pip install -r requirements.txt
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

`predict.py` trains the model and writes both prediction files. `score.py` checks them and creates `scorer_results/candidate_december.png`.

To see the analysis, open `eda.ipynb` and `modeling.ipynb` in VS Code or Jupyter and run all cells.

## Files

| File | Purpose |
|---|---|
| `features.py` | Cleaning, features and model, shared by all steps |
| `predict.py` | Trains on all labeled loads and writes the predictions |
| `eda.ipynb` | Data exploration and data-quality checks |
| `modeling.ipynb` | Date-based validation and model comparison |
| `report.pdf` | Validation approach, results and December chart |
| `validation_predictions.csv` | Final predictions: `load_id,predicted_rate` |
| `december_predictions.csv` | Predictions for the fixed December route |
| `score.py` | Scorer provided with the assignment, unchanged |

## Approach

- **Validation:** three date-based splits, each training on earlier months and testing on the next two.
- **Model:** linear regression with curves and Huber loss, predicting the log of price per mile.
- **Cleaning:** no rows are dropped. Negative weights have the sign removed, and missing values are filled with medians.
- **Excluded feature:** `quote_signal` nearly copies the price but changes direction between months, so it is not used.
