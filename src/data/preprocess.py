"""前処理。

型変換・特徴量生成・外れ値除去・日次集計・気象結合までの加工手順と、
時間帯別予測用の hourly パネルの構築。
"""
from __future__ import annotations

import glob

import holidays
import pandas as pd

from src.config import (
    END_DATE,
    EXTERNAL_DIR,
    MAX_DURATION_MIN,
    MIN_DURATION_MIN,
    PROCESSED_DIR,
    RAW_DIR,
    START_DATE,
)


def load_trips() -> pd.DataFrame:
    """月次 CSV を結合し、特徴量生成と外れ値除去まで行う。"""
    files = sorted(glob.glob(str(RAW_DIR / "*.csv")))
    if not files:
        raise FileNotFoundError(
            "data/raw/ に CSV がない。先に src/data/download.py を実行する。"
        )
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    df["started_at"] = pd.to_datetime(df["started_at"], format="mixed")
    df["ended_at"] = pd.to_datetime(df["ended_at"], format="mixed")
    df["date"] = df["started_at"].dt.normalize()
    df["hour"] = df["started_at"].dt.hour
    df["day_of_week"] = df["started_at"].dt.dayofweek
    df["month"] = df["started_at"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["duration_min"] = (
        df["ended_at"] - df["started_at"]
    ).dt.total_seconds() / 60

    df = df[
        (df["duration_min"] >= MIN_DURATION_MIN)
        & (df["duration_min"] <= MAX_DURATION_MIN)
    ]
    # 月初ファイルへの前月分の混入に備えて期間で絞る
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)]
    return df.reset_index(drop=True)


def build_daily(df: pd.DataFrame) -> pd.DataFrame:
    """日次集計＋気象・祝日の結合。日次分析用の daily テーブルを作る。"""
    daily = (
        df.groupby("date")
        .agg(
            ride_count=("ride_id", "count"),
            avg_duration=("duration_min", "mean"),
            casual_ratio=("member_casual", lambda x: (x == "casual").mean()),
        )
        .reset_index()
    )
    weather = pd.read_csv(EXTERNAL_DIR / "weather_daily.csv", parse_dates=["date"])
    daily = daily.merge(weather, on="date", how="inner")

    us_holidays = holidays.US(state="IL", years=[2025, 2026])
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["is_weekend"] = daily["day_of_week"].isin([5, 6]).astype(int)
    daily["is_holiday"] = daily["date"].apply(lambda d: int(d in us_holidays))
    daily["year_month"] = daily["date"].dt.to_period("M").astype(str)

    daily.to_csv(PROCESSED_DIR / "daily.csv", index=False)
    return daily


def build_hourly_panel(df: pd.DataFrame, stations: list[str]) -> pd.DataFrame:
    """指定ステーション群の（日付 × 時間帯 × ステーション）出発数パネルを作る。

    観測ゼロの枠も 0 件として明示的に埋める。埋めないと「利用がなかった時間」が
    学習データから消え、予測モデルが需要の谷を学べない。
    """
    sub = df[df["start_station_name"].isin(stations)]
    counts = (
        sub.groupby(["start_station_name", "date", "hour"])
        .size()
        .rename("departures")
        .reset_index()
    )
    full_index = pd.MultiIndex.from_product(
        [stations, pd.date_range(START_DATE, END_DATE, freq="D"), range(24)],
        names=["start_station_name", "date", "hour"],
    )
    panel = (
        counts.set_index(["start_station_name", "date", "hour"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )

    weather = pd.read_csv(
        EXTERNAL_DIR / "weather_hourly.csv", parse_dates=["datetime"]
    )
    weather["date"] = weather["datetime"].dt.normalize()
    weather["hour"] = weather["datetime"].dt.hour
    panel = panel.merge(
        weather[["date", "hour", "temp", "precip", "wind"]],
        on=["date", "hour"],
        how="left",
    )

    panel["day_of_week"] = panel["date"].dt.dayofweek
    panel["is_weekend"] = panel["day_of_week"].isin([5, 6]).astype(int)
    panel["month"] = panel["date"].dt.month

    panel.to_parquet(PROCESSED_DIR / "hourly_panel.parquet", index=False)
    return panel


def station_coords(df: pd.DataFrame) -> pd.DataFrame:
    """乗降履歴からステーション代表座標（平均）を出す。"""
    return (
        df.groupby("start_station_name")
        .agg(lat=("start_lat", "mean"), lng=("start_lng", "mean"))
        .reset_index()
        .rename(columns={"start_station_name": "station"})
    )
