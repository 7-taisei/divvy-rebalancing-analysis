"""純流量分析と、容量で正規化した逼迫度（拡張 1）。

優先度を利用規模だけで測ると（|純流量| × log(総利用件数)）、ドック数の
違いが見えない。同じ流入超 100 件でも、容量 40 の大型ステーションと
容量 10 の小型ステーションでは満車に至る速さがまるで違う。
GBFS の容量データを結合し、純流量を容量で割った指標を優先度に加える。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import EXTERNAL_DIR, MIN_STATION_TRIPS, PROCESSED_DIR


def build_station_flow(df: pd.DataFrame) -> pd.DataFrame:
    """ステーション × 時間帯 × 平日週末の出発・到着・純流量を集計する。

    到着イベントの時間帯は ended_at で数える。出発時刻の hour を到着側にも
    流用すると、各時間帯の出発総数と到着総数が恒等的に一致してしまい、
    時間帯別の純流量が原理的に測れない。
    """
    df = df.copy()
    df["end_hour"] = df["ended_at"].dt.hour
    depart = (
        df.groupby(["start_station_name", "hour", "is_weekend"])
        .size()
        .reset_index(name="departures")
        .rename(columns={"start_station_name": "station"})
    )
    arrive = (
        df.groupby(["end_station_name", "end_hour", "is_weekend"])
        .size()
        .reset_index(name="arrivals")
        .rename(columns={"end_station_name": "station", "end_hour": "hour"})
    )
    flow = depart.merge(
        arrive, on=["station", "hour", "is_weekend"], how="outer"
    ).fillna(0)
    flow["net_flow"] = flow["departures"] - flow["arrivals"]
    return flow


def build_station_totals(flow: pd.DataFrame) -> pd.DataFrame:
    """ステーション単位の累積値に畳む。"""
    totals = flow.groupby("station").agg(
        total_departures=("departures", "sum"),
        total_arrivals=("arrivals", "sum"),
        net_flow_total=("net_flow", "sum"),
    )
    totals["total_trips"] = (
        totals["total_departures"] + totals["total_arrivals"]
    )
    return totals.reset_index()


def add_priority_scores(totals: pd.DataFrame) -> pd.DataFrame:
    """従来スコアと容量正規化スコアの両方を付与する。

    - priority_score:     |純流量| × log(総利用件数)（利用規模ベース）
    - saturation_score:   |純流量| ÷ 容量。1 日あたりに直すと「容量の何倍の
      偏りが毎日積み上がるか」を表し、小型ステーションの逼迫を拾える
    """
    capacity = pd.read_csv(EXTERNAL_DIR / "station_capacity.csv")
    out = totals.merge(capacity[["station", "capacity"]], on="station", how="left")

    out["priority_score"] = np.abs(out["net_flow_total"]) * np.log1p(
        out["total_trips"]
    )
    out["saturation_score"] = np.abs(out["net_flow_total"]) / out["capacity"]

    matched = out["capacity"].notna().mean()
    print(f"容量データと名寄せできた割合: {matched:.1%}")

    out = out[out["total_trips"] >= MIN_STATION_TRIPS]
    out.to_csv(PROCESSED_DIR / "station_flow_scored.csv", index=False)
    return out


def top_rankings(scored: pd.DataFrame, score_col: str, n: int = 10) -> dict:
    """流出超（補充が必要）・流入超（回収が必要）それぞれの上位を返す。"""
    cols = ["station", "net_flow_total", "total_trips", "capacity", score_col]
    return {
        "replenish": scored[scored["net_flow_total"] > 0]
        .nlargest(n, score_col)[cols],
        "collect": scored[scored["net_flow_total"] < 0]
        .nlargest(n, score_col)[cols],
    }
