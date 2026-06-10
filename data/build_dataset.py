"""
TQQQ 일봉 데이터셋 빌더 (2010-02-11 ~ 2026-04)

네트워크 정책상 Yahoo/Stooq 등 금융 API 가 차단되어 있어, GitHub 에 공개된
3개 데이터셋(모두 분할조정 가격)을 오버랩 구간으로 스케일 정렬하여
하나의 연속 조정 OHLC 시계열로 이어붙인다.

소스:
  - nateGeorge/simulate_leveraged_ETFs  : 2010-02-11 ~ 2019-10-04 (Adj_ OHLC)
  - seyoungseyoung/trade                : 2015-01-02 ~ 2025-04-22 (조정 OHLC, 백본)
  - do0405/invest-prototype             : 2024-12-30 ~ 2026-04-24 (OHLC, 최신)

정렬 원리:
  조정종가 시계열은 분할/배당 조정 기준일이 소스마다 달라 절대 스케일이 다르다.
  그러나 같은 날짜의 두 조정종가 비율은 (순수 조정 시계열이라면) 상수여야 한다.
  오버랩 구간에서 비율의 중앙값을 스케일 팩터로 사용해 백본(seyoung) 스케일로 통일.
"""
import pandas as pd
import numpy as np

RAW = "data/raw"


def _load_nate():
    df = pd.read_csv(f"{RAW}/nate_TQQQ.csv", parse_dates=["Date"])
    df = df[["Date", "Adj_Open", "Adj_High", "Adj_Low", "Adj_Close"]].copy()
    df.columns = ["Date", "Open", "High", "Low", "Close"]
    return df.sort_values("Date").reset_index(drop=True)


def _load_seyoung():
    df = pd.read_csv(f"{RAW}/seyoung_TQQQ.csv")
    df["Date"] = pd.to_datetime(df["Date"].str[:10])
    df = df.rename(columns={
        "TQQQ_open": "Open", "TQQQ_high": "High",
        "TQQQ_low": "Low", "TQQQ_close": "Close"})
    return df[["Date", "Open", "High", "Low", "Close"]].sort_values("Date").reset_index(drop=True)


def _load_do0405():
    df = pd.read_csv(f"{RAW}/do0405_TQQQ.csv")
    df["Date"] = pd.to_datetime(df["date"].str[:10])
    df = df[["Date", "Open", "High", "Low", "Close"]].sort_values("Date").reset_index(drop=True)
    # do0405 원본은 분할 미조정. TQQQ 는 2025-08-20 에 2:1 분할(종가 ~89→~44).
    # 분할일 이후 가격을 분할비율만큼 곱해 분할 이전 스케일(=백본 seyoung 스케일)로 연속화.
    raw_close = df["Close"].values
    mult = np.ones(len(df))
    cur = 1.0
    for i in range(1, len(df)):
        ratio = raw_close[i - 1] / raw_close[i]
        if 1.7 < ratio < 2.3:          # 2:1 분할 감지
            cur *= 2.0
            print(f"  [do0405] {df['Date'][i].date()} 2:1 분할 감지 → 이후 가격 x{cur:g}")
        mult[i] = cur
    for c in ["Open", "High", "Low", "Close"]:
        df[c] = df[c].values * mult
    return df


def _scale_factor(src, ref, label):
    """src 를 ref(백본) 스케일로 맞추는 팩터 = median(ref/src) (공통 날짜 종가)."""
    m = pd.merge(src[["Date", "Close"]], ref[["Date", "Close"]],
                 on="Date", suffixes=("_src", "_ref"))
    if m.empty:
        raise ValueError(f"{label}: 오버랩 없음")
    ratio = m["Close_ref"] / m["Close_src"]
    f = ratio.median()
    cv = ratio.std() / ratio.mean()  # 변동계수: 0에 가까울수록 두 시계열이 정합적
    print(f"  [{label}] overlap={len(m)}일  factor={f:.6g}  "
          f"ratio변동계수={cv:.4%}  (작을수록 정합적)")
    return f


def build():
    nate, sey, do = _load_nate(), _load_seyoung(), _load_do0405()
    print("스케일 정렬(백본=seyoung):")
    f_nate = _scale_factor(nate, sey, "nate→sey")
    f_do = _scale_factor(do, sey, "do0405→sey")

    for c in ["Open", "High", "Low", "Close"]:
        nate[c] *= f_nate
        do[c] *= f_do

    # 구간 분할: nate(<2015) + seyoung(전체) + do0405(seyoung 종료 이후)
    sey_start = sey["Date"].min()
    sey_end = sey["Date"].max()
    nate_part = nate[nate["Date"] < sey_start]
    do_part = do[do["Date"] > sey_end]

    out = pd.concat([nate_part, sey, do_part], ignore_index=True)
    out = out.drop_duplicates("Date").sort_values("Date").reset_index(drop=True)

    # 연속성 검증: 이어붙인 경계에서 일간수익률이 비정상적으로 튀지 않는지
    out["ret"] = out["Close"].pct_change()
    seams = [sey_start, do_part["Date"].min() if len(do_part) else None]
    print("경계 연속성 점검(일간수익률, 정상범위 TQQQ 보통 |r|<25%):")
    for s in seams:
        if s is None:
            continue
        r = out.loc[out["Date"] == s, "ret"]
        if len(r):
            print(f"  seam {s.date()}  일간수익률={r.iloc[0]:+.2%}")
    print(f"극단 일간수익률 |r|>30% 발생수: {(out['ret'].abs() > 0.30).sum()}")

    out = out.drop(columns=["ret"])
    out.to_csv("data/tqqq_daily.csv", index=False)
    print(f"\n저장: data/tqqq_daily.csv  {len(out)}행  "
          f"{out['Date'].min().date()} ~ {out['Date'].max().date()}")
    return out


if __name__ == "__main__":
    build()
