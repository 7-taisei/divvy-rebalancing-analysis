"""パイプライン一括実行。

使い方:
    python scripts/run_all.py --download   # 初回のみ（生データ取得）
    python scripts/run_all.py              # 前処理〜全分析の実行
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import FORECAST_TOP_N_STATIONS, PROCESSED_DIR, REPORTS_DIR
from src.analysis import academic, baseline, netflow, segments
from src.data import preprocess
from src.models import hourly_forecast, rebalancing_multiperiod, rebalancing_opt
from src.viz import maps


class Tee:
    """print をコンソールとログファイルの両方に流す。"""

    def __init__(self, path: Path):
        self.terminal = sys.stdout
        self.log = open(path, "w", encoding="utf-8")

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main(download: bool) -> None:
    if download:
        from src.data import download as dl

        dl.download_divvy_trips()
        dl.download_weather_daily()
        dl.download_weather_hourly()
        dl.download_station_capacity()

    print("=== 前処理 ===")
    df = preprocess.load_trips()
    daily = preprocess.build_daily(df)
    coords = preprocess.station_coords(df)
    n_weekdays = int((daily["is_weekend"] == 0).sum())
    print(f"trips={len(df):,}, days={len(daily)}")

    print("=== ベースライン再現（重回帰・クラスタリング） ===")
    reg = baseline.run_daily_regression(daily)
    print(f"Test R2 = {reg['test_r2']:.4f}")
    print(reg["coefficients"].round(0))
    features = baseline.build_station_features(df)
    clusters = baseline.run_clustering(features)
    maps.cluster_map(clusters, coords)

    print("=== 拡張1: 容量正規化した逼迫度 ===")
    flow = netflow.build_station_flow(df)
    totals = netflow.build_station_totals(flow)
    scored = netflow.add_priority_scores(totals)
    for name, table in netflow.top_rankings(scored, "saturation_score").items():
        print(f"--- {name} (saturation_score) ---")
        print(table.to_string(index=False))
    maps.priority_map(scored, coords, "saturation_score")

    print("=== 拡張2: member/casual 分割 ===")
    print(segments.cluster_member_share(df, clusters).round(3))
    segments.hourly_profile_by_segment(df)
    print(segments.netflow_by_segment(df).round(2))

    print("=== 拡張3: 同気温帯での学期・休暇比較 ===")
    print(academic.term_break_comparison(df, daily).to_string(index=False))

    print("=== 拡張4a: 時間帯別需要予測 ===")
    top_stations = (
        df["start_station_name"].value_counts().head(FORECAST_TOP_N_STATIONS).index.tolist()
    )
    panel = preprocess.build_hourly_panel(df, top_stations)
    fc = hourly_forecast.train_forecast(panel)
    print(f"Test MAE = {fc['test_mae']:.3f}, Test R2 = {fc['test_r2']:.4f}")
    print(fc["importance"].head(8))

    print("=== 拡張4b: 時間帯別・再配置最適化 ===")
    imbalance = rebalancing_opt.build_hourly_imbalance(flow, coords, n_weekdays)
    plan = rebalancing_opt.solve_rebalancing_hourly(imbalance)
    maps.rebalancing_plan_map(plan, coords)

    print("=== 拡張4c: 多期間・在庫容量つき再配置最適化 ===")
    plan_mp, mp_stats = rebalancing_multiperiod.solve_multiperiod(imbalance)
    ind_km = float((plan["bikes"] * plan["km"]).sum())
    if mp_stats["total_km"] and ind_km:
        print(
            f"独立時間帯版 {ind_km:.1f}km → 多期間版 {mp_stats['total_km']}km "
            f"(削減率 {1 - mp_stats['total_km'] / ind_km:.1%})"
        )
    maps.rebalancing_plan_map(plan_mp, coords, filename="rebalancing_plan_map_multiperiod.html")

    print(f"\n完了。成果物: {PROCESSED_DIR} と reports/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="生データを取得する")
    args = parser.parse_args()

    log_path = REPORTS_DIR / (
        f"run_summary_{datetime.now():%Y%m%d_%H%M%S}.txt"
    )
    sys.stdout = Tee(log_path)
    print(f"log: {log_path}")
    main(args.download)
