"""学期効果の同気温帯比較（拡張 3）。

気温と学期サイクルは時期的に重なるため、単純な期間比較では両者の影響を
分離できない。完全な分離には会員属性が要るが、部分的な識別は個票と気象
だけでできる。方法は二段構えである。

1. 大学エリア（Hyde Park のボックス内）発着の利用に絞る
2. 気温帯を固定し、同じ気温帯の中で学期中と休暇中の平均利用件数を比べる

同気温帯の中での差なら、気温の主効果は（帯の幅の範囲で）統制されている。
残る交絡は帯内の気温分布の偏りと日照・イベント等であり、その限界は
結果の解釈に明記する。
"""
from __future__ import annotations

import pandas as pd

from src.config import PROCESSED_DIR, TEMP_BANDS, UCHICAGO_BBOX

# シカゴ大学は quarter 制。公開されている年度カレンダーに基づく授業期間
UCHICAGO_TERMS = [
    ("2025-03-24", "2025-06-07"),  # Spring 2025
    ("2025-09-29", "2025-12-13"),  # Autumn 2025
    ("2026-01-05", "2026-03-21"),  # Winter 2026
    ("2026-03-30", "2026-06-13"),  # Spring 2026
]


def is_term(date: pd.Timestamp) -> int:
    return int(
        any(pd.Timestamp(s) <= date <= pd.Timestamp(e) for s, e in UCHICAGO_TERMS)
    )


def campus_daily_counts(df: pd.DataFrame) -> pd.DataFrame:
    """大学エリア発の日次利用件数。エリア判定は出発座標のボックス内包で行う。"""
    b = UCHICAGO_BBOX
    mask = (
        df["start_lat"].between(b["lat_min"], b["lat_max"])
        & df["start_lng"].between(b["lng_min"], b["lng_max"])
    )
    campus = (
        df[mask].groupby("date").size().rename("campus_rides").reset_index()
    )
    return campus


def term_break_comparison(
    df: pd.DataFrame, daily: pd.DataFrame
) -> pd.DataFrame:
    """気温帯別に学期中・休暇中の大学エリア利用を比較する。

    返り値は気温帯 × (学期中平均, 休暇中平均, 比, 各日数) の表。
    比が 1 を明確に超える帯が並べば、気温だけでは説明できない
    学期由来の需要が存在する証拠になる。
    """
    campus = campus_daily_counts(df)
    merged = daily[["date", "temp", "is_weekend"]].merge(
        campus, on="date", how="left"
    )
    merged["campus_rides"] = merged["campus_rides"].fillna(0)
    # 通学は平日の現象なので平日に絞る（週末を混ぜると比較が濁る）
    merged = merged[merged["is_weekend"] == 0].copy()
    merged["in_term"] = merged["date"].apply(is_term)

    rows = []
    for lo, hi in TEMP_BANDS:
        band = merged[(merged["temp"] >= lo) & (merged["temp"] < hi)]
        term = band[band["in_term"] == 1]["campus_rides"]
        brk = band[band["in_term"] == 0]["campus_rides"]
        if len(term) < 5 or len(brk) < 5:
            continue  # 比較に足る日数がない帯は捨てる
        rows.append(
            {
                "temp_band": f"{lo}-{hi}℃",
                "term_mean": term.mean(),
                "break_mean": brk.mean(),
                "ratio": term.mean() / brk.mean() if brk.mean() > 0 else None,
                "term_days": len(term),
                "break_days": len(brk),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED_DIR / "academic_term_comparison.csv", index=False)
    return out
