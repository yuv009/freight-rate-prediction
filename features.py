"""Cleaning, features and model shared by every step, so all files are treated the same way."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

START = pd.Timestamp("2025-01-01")
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
# quote_signal is left out on purpose: it nearly copies the price but flips direction by month.
FEATURES = ["log_distance", "weight", "market_index", "equipment", "weekday",
            "days_since_start", "days_to_quarter_end", *COORDS]


def clean(df):
    """Repair bad values. No rows are dropped and the input is not modified."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["weight"] = df["weight"].abs()  # -32,000 -> 32,000 (missing weights are filled inside the model)
    same_day = df.groupby("date")["market_index"].transform("median")
    df["market_index"] = df["market_index"].fillna(same_day)
    return df


def add_features(df):
    df = df.copy()
    df["log_distance"] = np.log(df["distance"])
    df["weekday"] = df["date"].dt.dayofweek
    df["days_since_start"] = (df["date"] - START).dt.days
    quarter_end = df["date"] + pd.offsets.QuarterEnd(0)
    df["days_to_quarter_end"] = (quarter_end - df["date"]).dt.days.clip(upper=30)
    return df


def find_extreme_rates(df):
    """True where the rate is under half or over double what is typical for its distance."""
    rate_per_mile = df["posted_rate"] / df["distance"]
    typical = rate_per_mile.groupby(pd.qcut(df["distance"], 20), observed=True).transform("median")
    return ~(rate_per_mile / typical).between(0.5, 2)


def make_model(robust=True):
    """Linear model with curves. robust=True uses Huber, which limits the pull of extreme rates."""
    def curve(knots, degree=3):
        return make_pipeline(SplineTransformer(n_knots=knots, degree=degree), StandardScaler())

    columns = ColumnTransformer([
        ("distance", curve(6), ["log_distance"]),
        ("quarter_end", curve(4, 2), ["days_to_quarter_end"]),
        ("location", curve(5), COORDS),
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         ["weight", "market_index", "days_since_start"]),
        ("categories", OneHotEncoder(handle_unknown="ignore"), ["equipment", "weekday"]),
    ])
    return make_pipeline(columns, HuberRegressor(alpha=0.01, max_iter=2000) if robust else Ridge(1.0))


def fit(model, df):
    """Learn the log of price per mile."""
    return model.fit(df[FEATURES], np.log(df["posted_rate"] / df["distance"]))


def predict(model, df):
    """Predict the total rate in dollars."""
    return np.exp(model.predict(df[FEATURES])) * df["distance"]
