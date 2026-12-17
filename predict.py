"""Train on all labeled loads, then write the validation and December predictions."""
import pandas as pd

from features import add_features, clean, fit, make_model, predict

train = clean(pd.read_csv("train-test.csv"))
validation = clean(pd.read_csv("validation.csv"))
model = fit(make_model(), add_features(train))

# 1. The 12,000 validation loads, in the template's order
rates = pd.Series(predict(model, add_features(validation)).round(2).values, index=validation["load_id"])
template = pd.read_csv("validation-predictions-template.csv")
template["predicted_rate"] = template["load_id"].map(rates)
template.to_csv("validation_predictions.csv", index=False)

# 2. The 31 December days. This file has no coordinates or market_index, so look them up:
#    coordinates from the training cities, market_index from that day's validation loads.
december = pd.read_csv("december-chart-inputs.csv")
inputs = december.copy()
inputs["date"] = pd.to_datetime(inputs["date"])
for side in ["pickup", "delivery"]:
    cities = train.drop_duplicates(side).set_index(side)
    for axis in ["lat", "lon"]:
        inputs[f"{side}_{axis}"] = inputs[side].map(cities[f"{side}_{axis}"])
inputs["market_index"] = inputs["date"].map(validation.groupby("date")["market_index"].median())
december["predicted_rate"] = predict(model, add_features(inputs)).round(2)
december.to_csv("december_predictions.csv", index=False)

print(f"Wrote validation_predictions.csv ({len(template):,} rows) and december_predictions.csv ({len(december)} rows)")
