"""再配置の最適化（時間帯別）。

累積純流量から作る 1 日 1 回の計画では、朝に自転車が溜まる駅と夕方に
枯れる駅が同一の場合に偏在が相殺されて見えなくなり、実運用に使えない。
そこで平日の時間帯ごとに偏在量を持ち、各時間帯を独立の最小費用輸送問題
として解く。通勤（朝）と退勤（夕）の 2 つの山は、この定式化なら閾値を
超える時間帯として自動的に浮かび上がる。

- 供給側: その時間帯に流入超のステーション（回収して回せる台数）
- 需要側: 流出超のステーション（補充が必要な台数）
- 目的関数: Σ 距離(km) × 移動台数 の最小化（時間帯ごと）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pulp

from src.config import PROCESSED_DIR, REBALANCE_MIN_UNITS, REBALANCE_TOP_N


def haversine_km(lat1, lng1, lat2, lng2) -> float:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lng2 - lng1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def build_hourly_imbalance(
    flow: pd.DataFrame, coords: pd.DataFrame, n_weekdays: int
) -> pd.DataFrame:
    """平日の（ステーション × 時間帯）1 日平均純流量（台）を作る。"""
    weekday = flow[flow["is_weekend"] == 0].copy()
    imb = (
        weekday.groupby(["station", "hour"])["net_flow"].sum() / n_weekdays
    ).rename("daily_imbalance").reset_index()
    return imb.merge(coords, on="station", how="inner")


def _solve_one_window(window: pd.DataFrame) -> pd.DataFrame:
    """1 つの時間帯の輸送問題を解く。window は daily_imbalance 列を持つ。"""
    supply = window[window["daily_imbalance"] < 0].copy()
    demand = window[window["daily_imbalance"] > 0].copy()
    supply["units"] = np.floor(-supply["daily_imbalance"]).astype(int)
    demand["units"] = np.floor(demand["daily_imbalance"]).astype(int)
    supply = supply[supply["units"] >= REBALANCE_MIN_UNITS]
    demand = demand[demand["units"] >= REBALANCE_MIN_UNITS]
    if supply.empty or demand.empty:
        return pd.DataFrame(columns=["from", "to", "bikes", "km"])

    total_moved = min(supply["units"].sum(), demand["units"].sum())
    dist = {
        (i, j): haversine_km(si.lat, si.lng, dj.lat, dj.lng)
        for i, si in supply.iterrows()
        for j, dj in demand.iterrows()
    }
    prob = pulp.LpProblem("rebalancing", pulp.LpMinimize)
    x = {
        k: pulp.LpVariable(f"x_{k[0]}_{k[1]}", lowBound=0, cat="Integer")
        for k in dist
    }
    prob += pulp.lpSum(dist[k] * x[k] for k in x)
    for i, si in supply.iterrows():
        prob += pulp.lpSum(x[(i, j)] for j in demand.index) <= si.units
    for j, dj in demand.iterrows():
        prob += pulp.lpSum(x[(i, j)] for i in supply.index) <= dj.units
    prob += pulp.lpSum(x.values()) == total_moved
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[prob.status] != "Optimal":
        return pd.DataFrame(columns=["from", "to", "bikes", "km"])

    return pd.DataFrame(
        [
            {
                "from": supply.loc[i, "station"],
                "to": demand.loc[j, "station"],
                "bikes": int(v.value()),
                "km": round(dist[(i, j)], 2),
            }
            for (i, j), v in x.items()
            if v.value() and v.value() > 0.5
        ]
    )


def solve_rebalancing_hourly(imbalance: pd.DataFrame) -> pd.DataFrame:
    """全時間帯を独立に解き、hour 列付きの移動計画を返す。

    偏在の小さい時間帯は _solve_one_window 内の閾値で自然に空計画になる。
    """
    plans = []
    for h in range(24):
        window = imbalance[imbalance["hour"] == h].copy()
        # 各時間帯で偏在の大きい上位だけを対象にし問題サイズを抑える
        window["abs_imb"] = window["daily_imbalance"].abs()
        window = window.nlargest(REBALANCE_TOP_N, "abs_imb")
        plan = _solve_one_window(window)
        if not plan.empty:
            plan.insert(0, "hour", h)
            plans.append(plan)

    if not plans:
        out = pd.DataFrame(columns=["hour", "from", "to", "bikes", "km"])
    else:
        out = pd.concat(plans, ignore_index=True)

    out.to_csv(PROCESSED_DIR / "rebalancing_plan_hourly.csv", index=False)
    summary = (
        out.groupby("hour")
        .agg(routes=("bikes", "size"), bikes=("bikes", "sum"),
             km=("km", lambda s: (s * out.loc[s.index, "bikes"]).sum()))
        .round(1)
    )
    if not summary.empty:
        print("時間帯別サマリ（routes/台数/延べkm）:")
        print(summary.to_string())
    return out
