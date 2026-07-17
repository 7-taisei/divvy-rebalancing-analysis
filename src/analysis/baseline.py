"""要因分析と類型化（重回帰・K-means クラスタリング）。

日次利用件数の重回帰で気象・時間要因の影響を定量化し、時間帯別の
利用比率からステーションを類型化する。後段の偏在分析・最適化は
ここで得るクラスタ対応を前提に積む。
"""
from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLUSTER_RANDOM_STATE,
    K_CLUSTERS,
    MIN_STATION_TRIPS,
    PROCESSED_DIR,
)

REG_FEATURES = ["temp", "precip", "wind", "is_weekend", "is_holiday", "month"]
NUM_COLS = ["temp", "precip", "wind", "month"]


def run_daily_regression(daily: pd.DataFrame) -> dict:
    """日次利用件数の重回帰。標準化済み係数と Train/Test R² を返す。"""
    X = daily[REG_FEATURES].copy()
    y = daily["ride_count"]
    scaler = StandardScaler()
    X[NUM_COLS] = scaler.fit_transform(X[NUM_COLS])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)

    coefs = pd.Series(model.coef_, index=REG_FEATURES).sort_values(
        key=abs, ascending=False
    )
    result = {
        "coefficients": coefs,
        "intercept": model.intercept_,
        "train_r2": r2_score(y_train, model.predict(X_train)),
        "test_r2": r2_score(y_test, model.predict(X_test)),
    }
    coefs.rename("coefficient").to_csv(PROCESSED_DIR / "regression_coefs.csv")
    return result


def build_station_features(df: pd.DataFrame) -> pd.DataFrame:
    """時間帯 × 平日週末の利用比率でステーション特徴量行列を作る。"""
    station_hour = (
        df.groupby(["start_station_name", "hour", "is_weekend"])
        .size()
        .reset_index(name="count")
    )
    total = station_hour.groupby("start_station_name")["count"].transform("sum")
    station_hour["ratio"] = station_hour["count"] / total

    features = station_hour.pivot_table(
        index="start_station_name",
        columns=["is_weekend", "hour"],
        values="ratio",
        fill_value=0,
    )
    counts = df["start_station_name"].value_counts()
    valid = counts[counts >= MIN_STATION_TRIPS].index
    return features[features.index.isin(valid)]


def run_clustering(features: pd.DataFrame, k: int = K_CLUSTERS) -> pd.DataFrame:
    """K-means でステーションを類型化し、station → cluster の対応を返す。"""
    X = StandardScaler().fit_transform(features)
    km = KMeans(n_clusters=k, random_state=CLUSTER_RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X)
    out = pd.DataFrame(
        {"station": features.index, "cluster": labels}
    ).reset_index(drop=True)
    out.to_csv(PROCESSED_DIR / "station_clusters.csv", index=False)
    return out
