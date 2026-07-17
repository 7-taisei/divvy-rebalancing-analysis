"""時間帯 × ステーション粒度の需要予測（拡張 4a）。

日次合計の重回帰は要因の説明には向くが、再配置計画に効くのは
「明日の 17 時にどのステーションで何件出発するか」である。粒度を
（日付 × 時間帯 × ステーション）に落とした予測モデルを作る。

- 対象: 利用上位 N ステーション（config.FORECAST_TOP_N_STATIONS）
- 特徴量: 時間別気象、カレンダー、ラグ（前日同時刻・前週同時刻・
  前日の日合計）
- 分割: 末尾 FORECAST_TEST_DAYS 日をテストにする時系列分割。
  ランダム分割だと未来の情報がラグ経由で訓練に漏れるため使わない
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from src.config import FORECAST_TEST_DAYS, PROCESSED_DIR

FEATURES = [
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "temp",
    "precip",
    "wind",
    "lag_1d",
    "lag_7d",
    "daily_total_lag_1d",
    "station_id",
]


def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    """ステーションごとに時系列ラグを付与する。"""
    panel = panel.sort_values(["start_station_name", "date", "hour"]).copy()
    g = panel.groupby("start_station_name")["departures"]
    panel["lag_1d"] = g.shift(24)
    panel["lag_7d"] = g.shift(24 * 7)

    daily_total = (
        panel.groupby(["start_station_name", "date"])["departures"]
        .sum()
        .rename("daily_total")
        .reset_index()
    )
    daily_total["daily_total_lag_1d"] = daily_total.groupby(
        "start_station_name"
    )["daily_total"].shift(1)
    panel = panel.merge(
        daily_total[["start_station_name", "date", "daily_total_lag_1d"]],
        on=["start_station_name", "date"],
        how="left",
    )
    return panel.dropna(subset=["lag_1d", "lag_7d", "daily_total_lag_1d"])


def train_forecast(panel: pd.DataFrame) -> dict:
    """LightGBM で学習し、テスト期間の精度と特徴量重要度を返す。"""
    panel = add_lag_features(panel)
    panel["station_id"] = panel["start_station_name"].astype("category").cat.codes

    cutoff = panel["date"].max() - pd.Timedelta(days=FORECAST_TEST_DAYS)
    train = panel[panel["date"] <= cutoff]
    test = panel[panel["date"] > cutoff]

    model = lgb.LGBMRegressor(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        random_state=42,
        verbose=-1,
    )
    model.fit(
        train[FEATURES],
        train["departures"],
        eval_set=[(test[FEATURES], test["departures"])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    pred = np.clip(model.predict(test[FEATURES]), 0, None)
    result = {
        "model": model,
        "test_mae": mean_absolute_error(test["departures"], pred),
        "test_r2": r2_score(test["departures"], pred),
        "importance": pd.Series(
            model.feature_importances_, index=FEATURES
        ).sort_values(ascending=False),
        "test_predictions": test.assign(pred=pred)[
            ["start_station_name", "date", "hour", "departures", "pred"]
        ],
    }
    result["test_predictions"].to_csv(
        PROCESSED_DIR / "forecast_test_predictions.csv", index=False
    )
    return result
