"""多期間の再配置最適化（在庫・容量つき）。

時間帯を独立に解く計画には、同一駅で朝に補充した自転車を夕方回収する
往復（実データで全移動の 2 割強）が含まれる。この往復のうち、ドックの
空きで吸収できた分は削れるはずである。それを判定するため、在庫の推移を
時間軸でつないだ 1 本の最適化問題として解き直す。

定式化（平日 1 日の定常計画）:
  変数   x[i,j,t] ≥ 0 : 時間帯 t に i から j へ運ぶ台数（連続、報告時に丸め）
         s[i,t]       : 時間帯 t 開始時点の在庫
         u[i,t] ≥ 0   : 在庫制約のスラック（不足/超過の許容量、重ペナルティ）
  遷移   s[i,t+1] = s[i,t] − imbalance[i,t] + Σ_j x[j,i,t] − Σ_j x[i,j,t]
         （imbalance = 利用者の出発 − 到着 の 1 日平均）
  制約   0 ≤ s[i,t] ≤ capacity[i]（スラック u で軟制約化し可解性を保証）
         s[i,24] = s[i,0]（翌日も同じ計画を回せる巡回条件)
         Σ_ij x[i,j,t] ≤ 時間帯あたり輸送能力（config.REBALANCE_HOURLY_CAP）
  目的   Σ 距離 × x + M × Σ u の最小化
仮定    初期在庫は容量の半分。輸送は時間帯内に完了する。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pulp

from src.config import (
    EXTERNAL_DIR,
    PROCESSED_DIR,
    REBALANCE_HOURLY_CAP,
    REBALANCE_TOP_N,
)
from src.models.rebalancing_opt import haversine_km

MAX_ARC_KM = 10.0  # この距離を超える駅ペアは輸送アークを張らない（問題サイズ制御）
SLACK_PENALTY = 1e4


def solve_multiperiod(imbalance: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """hour 列つき偏在表（build_hourly_imbalance の出力）から多期間計画を解く。"""
    capacity = pd.read_csv(EXTERNAL_DIR / "station_capacity.csv")
    imb = imbalance.merge(capacity[["station", "capacity"]], on="station").dropna(
        subset=["capacity"]
    )
    # 1 日の偏在絶対量が大きい上位駅に絞る
    order = (
        imb.groupby("station")["daily_imbalance"]
        .apply(lambda s: s.abs().sum())
        .nlargest(REBALANCE_TOP_N)
        .index
    )
    imb = imb[imb["station"].isin(order)]

    stations = sorted(imb["station"].unique())
    info = imb.groupby("station").agg(
        lat=("lat", "first"), lng=("lng", "first"), cap=("capacity", "first")
    )
    flow = imb.pivot_table(
        index="station", columns="hour", values="daily_imbalance", fill_value=0
    ).reindex(stations, fill_value=0)
    for h in range(24):
        if h not in flow.columns:
            flow[h] = 0.0
    flow = flow[sorted(flow.columns)]

    arcs = [
        (i, j, haversine_km(info.lat[i], info.lng[i], info.lat[j], info.lng[j]))
        for i in stations
        for j in stations
        if i != j
        and haversine_km(info.lat[i], info.lng[i], info.lat[j], info.lng[j])
        <= MAX_ARC_KM
    ]

    prob = pulp.LpProblem("multiperiod_rebalancing", pulp.LpMinimize)
    x = {
        (i, j, t): pulp.LpVariable(f"x_{n}_{t}", lowBound=0)
        for n, (i, j, _) in enumerate(arcs)
        for t in range(24)
    }
    s = {
        (i, t): pulp.LpVariable(f"s_{i}_{t}", lowBound=0, upBound=float(info.cap[i]))
        for i in stations
        for t in range(25)
    }
    u = {
        (i, t): pulp.LpVariable(f"u_{i}_{t}", lowBound=0)
        for i in stations
        for t in range(24)
    }

    dist = {(i, j): d for i, j, d in arcs}
    prob += pulp.lpSum(
        dist[(i, j)] * x[(i, j, t)] for (i, j, t) in x
    ) + SLACK_PENALTY * pulp.lpSum(u.values())

    # 時間帯あたりの輸送能力（トラック台数×積載の上限）。これがないと
    # 「いつ運ぶか」のコストがゼロのため、柔軟な移動が特定の時間帯
    # （典型的には 0 時台）へ無制限に押し込まれ、実行不能な計画になる
    for t in range(24):
        prob += (
            pulp.lpSum(v for (a, b, tt), v in x.items() if tt == t)
            <= REBALANCE_HOURLY_CAP
        )

    for i in stations:
        prob += s[(i, 0)] == float(info.cap[i]) / 2  # 初期在庫の仮定
        prob += s[(i, 24)] == s[(i, 0)]  # 巡回条件
        for t in range(24):
            inflow = pulp.lpSum(v for (a, b, tt), v in x.items() if b == i and tt == t)
            outflow = pulp.lpSum(v for (a, b, tt), v in x.items() if a == i and tt == t)
            balance = s[(i, t)] - float(flow.loc[i].iloc[t]) + inflow - outflow
            # スラックは上下両方向に効かせる（不足なら足し、超過なら引く）
            prob += s[(i, t + 1)] <= balance + u[(i, t)]
            prob += s[(i, t + 1)] >= balance - u[(i, t)]

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    status = pulp.LpStatus[prob.status]

    rows = [
        {
            "hour": t,
            "from": i,
            "to": j,
            "bikes": int(round(v.value())),
            "km": round(dist[(i, j)], 2),
        }
        for (i, j, t), v in x.items()
        if v.value() and v.value() >= 0.5
    ]
    plan = pd.DataFrame(
        rows, columns=["hour", "from", "to", "bikes", "km"]
    ).sort_values(["hour", "bikes"], ascending=[True, False])
    plan.to_csv(PROCESSED_DIR / "rebalancing_plan_multiperiod.csv", index=False)

    slack_used = sum(v.value() for v in u.values() if v.value())
    stats = {
        "status": status,
        "total_bikes": int(plan["bikes"].sum()) if not plan.empty else 0,
        "total_km": (
            round(float((plan["bikes"] * plan["km"]).sum()), 1)
            if not plan.empty
            else 0.0
        ),
        "slack_used": round(slack_used, 1),
        "n_stations": len(stations),
        "n_arcs": len(arcs),
    }
    print(
        f"status={status}, moved={stats['total_bikes']}台, "
        f"延べ{stats['total_km']}km, slack={stats['slack_used']}"
    )
    return plan, stats
