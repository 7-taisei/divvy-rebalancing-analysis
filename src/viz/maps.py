"""folium による地図可視化。

クラスタ分布・再配置優先度・最適化で得た移動計画の 3 種類を HTML に出す。
"""
from __future__ import annotations

import folium
import numpy as np
import pandas as pd

from src.config import REPORTS_DIR

CLUSTER_COLORS = {0: "orange", 1: "red", 2: "blue"}


def cluster_map(clusters: pd.DataFrame, coords: pd.DataFrame) -> str:
    m = folium.Map(location=[41.88, -87.63], zoom_start=11)
    merged = clusters.merge(coords, on="station")
    for _, r in merged.iterrows():
        folium.CircleMarker(
            [r.lat, r.lng],
            radius=4,
            color=CLUSTER_COLORS.get(r.cluster, "gray"),
            fill=True,
            fill_opacity=0.7,
            tooltip=f"{r.station} (cluster {r.cluster})",
        ).add_to(m)
    dest = REPORTS_DIR / "cluster_map.html"
    m.save(str(dest))
    return str(dest)


def priority_map(scored: pd.DataFrame, coords: pd.DataFrame, score_col: str) -> str:
    m = folium.Map(location=[41.88, -87.63], zoom_start=12)
    merged = scored.merge(coords, on="station").dropna(subset=["lat", "lng"])
    max_score = merged[score_col].quantile(0.99)
    for _, r in merged.iterrows():
        color = "blue" if r.net_flow_total < 0 else "red"
        radius = max(3, min(18, r[score_col] / max_score * 18))
        folium.CircleMarker(
            [r.lat, r.lng],
            radius=radius,
            color=color,
            fill=True,
            fill_opacity=0.6,
            tooltip=(
                f"{r.station}<br>純流量: {int(r.net_flow_total):+,}"
                f"<br>{score_col}: {r[score_col]:.1f}"
            ),
        ).add_to(m)
    dest = REPORTS_DIR / f"priority_map_{score_col}.html"
    m.save(str(dest))
    return str(dest)


def rebalancing_plan_map(
    plan: pd.DataFrame,
    coords: pd.DataFrame,
    filename: str = "rebalancing_plan_map.html",
) -> str:
    """時間帯別移動計画のアニメーション地図。

    タイムスライダーで平日 1 日を再生する。各移動は、経路を補間した
    LineString に時刻列を与え、先頭マーカー（add_last_point）を動く点として
    使う標準パターンで描く。点の後ろには duration ぶんの残像（尾）が付き、
    移動の向きが分かる。常時表示の薄い経路線を下に敷いて全体構造も見せる。
    """
    from branca.colormap import LinearColormap
    from folium.plugins import TimestampedGeoJson

    m = folium.Map(
        location=[41.88, -87.63], zoom_start=13, tiles="cartodbpositron"
    )
    dest = REPORTS_DIR / filename
    if plan.empty:
        m.save(str(dest))
        return str(dest)

    cmap = LinearColormap(
        ["#4575b4", "#74add1", "#fdae61", "#d73027"],
        vmin=float(plan["bikes"].min()),
        vmax=float(plan["bikes"].max()),
        caption="移動台数（台/時間帯）",
    )
    cmap.add_to(m)

    c = coords.set_index("station")
    base = "2026-01-15"  # 代表平日（表示用の日付ラベル）
    steps = 6            # 1 時間 = 6 コマ（10 分刻み）
    features = []
    for _, r in plan.iterrows():
        if r["from"] not in c.index or r["to"] not in c.index:
            continue
        src, dst = c.loc[r["from"]], c.loc[r["to"]]
        color = cmap(r.bikes)

        # 常時表示の薄い経路線（アニメーションとは独立に構造を見せる）
        folium.PolyLine(
            [[src.lat, src.lng], [dst.lat, dst.lng]],
            color=color,
            weight=1.5,
            opacity=0.25,
            tooltip=f"{int(r.hour)}時台: {r['from']} → {r['to']} {r.bikes}台 ({r.km}km)",
        ).add_to(m)

        # 動く点: 補間座標 + 時刻列。先頭マーカーが時間とともに経路上を進む
        t0 = pd.Timestamp(f"{base} {int(r.hour):02d}:00")
        times = [
            (t0 + pd.Timedelta(minutes=60 * k / steps)).isoformat()
            for k in range(steps + 1)
        ]
        lngs = np.linspace(src.lng, dst.lng, steps + 1)
        lats = np.linspace(src.lat, dst.lat, steps + 1)
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [float(x), float(y)] for x, y in zip(lngs, lats)
                    ],
                },
                "properties": {
                    "times": times,
                    "style": {
                        "color": color,
                        "weight": max(3, min(10, 2 + r.bikes)),
                        "opacity": 0.8,
                    },
                    "icon": "circle",
                    "iconstyle": {
                        "fillColor": color,
                        "fillOpacity": 0.95,
                        "stroke": "true",
                        "color": "#333333",
                        "weight": 1,
                        "radius": max(5, min(13, 4 + r.bikes)),
                    },
                    "popup": (
                        f"{int(r.hour)}時台: {r['from']} → {r['to']} "
                        f"{r.bikes}台 ({r.km}km)"
                    ),
                },
            }
        )

    TimestampedGeoJson(
        {"type": "FeatureCollection", "features": features},
        period="PT10M",          # スライダー 1 コマ = 10 分
        duration="PT20M",        # 点の後ろに 2 コマぶんの尾を残す
        transition_time=300,
        auto_play=True,
        loop=True,
        add_last_point=True,     # 先頭マーカー = 動く点
        time_slider_drag_update=True,
    ).add_to(m)

    legend = """
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;
         background:white;padding:10px;border:1px solid #999;
         border-radius:5px;font-size:13px;">
      <b>時間帯別・再配置計画（平日 1 日の再生）</b><br>
      動く点＝トラックによる移動（大きさ・色＝台数、尾＝進行方向）<br>
      薄い線＝計画の全経路。再生は下部スライダーで操作
    </div>"""
    m.get_root().html.add_child(folium.Element(legend))

    m.save(str(dest))
    return str(dest)
