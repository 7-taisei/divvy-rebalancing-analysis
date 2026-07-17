"""member / casual 分割分析（拡張 2）。

「ビジネス街集中型＝通勤」という解釈が正しければ、その時間帯
プロファイルは member が支配しているはずである。ここではクラスタ ×
会員種別の構成比と、会員種別ごとの時間帯プロファイル・純流量を出し、
解釈の裏を取る。
"""
from __future__ import annotations

import pandas as pd

from src.config import PROCESSED_DIR


def cluster_member_share(df: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    """クラスタごとの member 比率。通勤仮説ならビジネス街集中型で最大になる。"""
    merged = df.merge(
        clusters, left_on="start_station_name", right_on="station", how="inner"
    )
    share = (
        merged.groupby("cluster")["member_casual"]
        .value_counts(normalize=True)
        .unstack()
        .rename_axis(columns=None)
    )
    share.to_csv(PROCESSED_DIR / "cluster_member_share.csv")
    return share


def hourly_profile_by_segment(df: pd.DataFrame) -> pd.DataFrame:
    """会員種別 × 平日週末 × 時間帯の利用比率プロファイル。"""
    counts = (
        df.groupby(["member_casual", "is_weekend", "hour"])
        .size()
        .rename("count")
        .reset_index()
    )
    total = counts.groupby(["member_casual", "is_weekend"])["count"].transform(
        "sum"
    )
    counts["ratio"] = counts["count"] / total
    profile = counts.pivot_table(
        index="hour", columns=["member_casual", "is_weekend"], values="ratio"
    )
    profile.to_csv(PROCESSED_DIR / "segment_hourly_profile.csv")
    return profile


def netflow_by_segment(df: pd.DataFrame) -> pd.DataFrame:
    """会員種別ごとの平日・時間帯別平均純流量。

    通勤による偏在（朝の流入超・夕の流出超）が member 側に集中して
    現れるかを確認する。
    """
    weekday = df[df["is_weekend"] == 0]
    rows = []
    for seg, sub in weekday.groupby("member_casual"):
        dep = sub.groupby(["start_station_name", "hour"]).size()
        arr = sub.groupby(["end_station_name", "hour"]).size()
        dep.index.names = arr.index.names = ["station", "hour"]
        net = dep.sub(arr, fill_value=0).rename("net_flow").reset_index()
        mean_net = net.groupby("hour")["net_flow"].mean().rename(seg)
        rows.append(mean_net)
    out = pd.concat(rows, axis=1)
    out.to_csv(PROCESSED_DIR / "segment_netflow_hourly.csv")
    return out
