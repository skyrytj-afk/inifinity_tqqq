"""
TQQQ 무한매수법(Infinite Buying Method, 라오어) 및 파생 전략 백테스트 엔진.

모든 의사결정/체결은 '종가(LOC/MOC, 종가 동시호가)' 기준으로 모델링한다.
 - 의사결정에 사용하는 가격(종가)은 그날 장 마감에 확정 → 미래참조(lookahead) 없음.
 - LOC 매수: 지정가 이상으로 안 사겠다는 주문 → 종가 <= 지정가면 종가에 체결.
 - LOC 매도: 지정가 이하로 안 팔겠다는 주문 → 종가 >= 지정가면 종가에 체결.
 - 슬리피지: 체결가에 불리하게 slip 비율 적용(매수는 +, 매도는 -). 수수료 0(현대 증권사).
 - 현금 이자수익: 기본 0 (보수적). cash_yield 로 연이자 부여 가능.

각 전략은 일별 평가자산(equity) 시계열, 거래로그, 요약지표를 반환한다.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# 공통 결과 컨테이너
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    name: str
    equity: pd.Series                 # 일별 총평가자산 (index=Date)
    trades: list = field(default_factory=list)
    cycles: int = 0                   # 완료된 사이클(전량익절) 수
    wins: int = 0                     # 익절로 끝난 사이클 수

    def summary(self) -> dict:
        eq = self.equity.dropna()
        if len(eq) < 2:
            return {}
        start_v, end_v = eq.iloc[0], eq.iloc[-1]
        days = (eq.index[-1] - eq.index[0]).days
        years = max(days / 365.25, 1e-9)
        cagr = (end_v / start_v) ** (1 / years) - 1
        roll_max = eq.cummax()
        dd = eq / roll_max - 1
        mdd = dd.min()
        rets = eq.pct_change().dropna()
        vol = rets.std() * np.sqrt(TRADING_DAYS)
        sharpe = (rets.mean() * TRADING_DAYS) / vol if vol > 0 else 0.0
        return {
            "전략": self.name,
            "최종자산": round(end_v, 0),
            "총수익률%": round((end_v / start_v - 1) * 100, 1),
            "CAGR%": round(cagr * 100, 1),
            "MDD%": round(mdd * 100, 1),
            "연변동성%": round(vol * 100, 1),
            "Sharpe": round(sharpe, 2),
            "사이클수": self.cycles,
            "익절수": self.wins,
            "거래횟수": len(self.trades),
        }


def _equity_series(dates, equity_vals):
    return pd.Series(equity_vals, index=pd.DatetimeIndex(dates), name="equity")


# --------------------------------------------------------------------------- #
# 벤치마크: TQQQ 단순 보유 (Buy & Hold)
# --------------------------------------------------------------------------- #
def buy_and_hold(df: pd.DataFrame, seed: float = 1_000_000, slip: float = 0.001) -> Result:
    px = df["Close"].values
    shares = seed * (1 - slip) / px[0]
    equity = shares * px
    return Result("TQQQ 단순보유(B&H)", _equity_series(df["Date"], equity),
                  trades=[("BUY", df["Date"].iloc[0], px[0], shares)])


# --------------------------------------------------------------------------- #
# 무한매수법 통합 엔진 (V1 / V2.2 / 공격형 / SMA필터)
# --------------------------------------------------------------------------- #
def infinite_buying(
    df: pd.DataFrame,
    seed: float = 1_000_000,
    divisor: int = 40,            # 분할수 (시드를 몇 등분해 1회 매수)
    sell_target: float = 0.10,    # 전량익절 목표 (평단 대비 +10%)
    partial_target: float = 0.05, # 부분익절 목표 (평단 대비 +5%)
    partial_frac: float = 0.25,   # 부분익절 시 보유수량 매도 비율
    big_band: float = 0.10,       # 큰수 LOC 매수 밴드 (평단*(1+0.10) 이하면 절반 매수)
    use_partial: bool = True,     # V2.2식 분할매수/분할매도 사용 여부 (False=V1 원조)
    sma_filter: int = 0,          # >0 이면 종가>SMA(n) 일 때만 신규 사이클 시작
    slip: float = 0.001,
    cash_yield: float = 0.0,      # 현금 연이자(기본 0)
    name: str = "무한매수법",
) -> Result:
    dates = df["Date"].tolist()
    close = df["Close"].values
    n = len(df)
    portion = seed / divisor

    # SMA 는 가능하면 '전체 시계열에서 선계산된' 컬럼(_SMA{n})을 사용한다.
    # (슬라이스 내부에서 재계산하면 구간 첫 n일이 NaN→필터 미작동 → 기간 간 불공정)
    if sma_filter > 0:
        col = f"_SMA{sma_filter}"
        if col in df.columns:
            sma = df[col].values
        else:
            sma = pd.Series(close).rolling(sma_filter).mean().values
    else:
        sma = None

    cash = seed
    shares = 0.0
    cost = 0.0          # 보유분 총매수원가 (평단 = cost/shares)
    invested = 0.0      # 이번 사이클 누적 투입금 (분할수 소진 판정용)
    daily_cash_factor = (1 + cash_yield) ** (1 / TRADING_DAYS)

    equity = np.empty(n)
    trades = []
    cycles = wins = 0

    def avg():
        return cost / shares if shares > 0 else 0.0

    for i in range(n):
        cash *= daily_cash_factor
        c = close[i]
        A = avg()
        cycle_active = shares > 0

        # ---- 1) 매도(분할/전량) : 보유분 대상, 종가>=목표가면 체결 ----
        if cycle_active:
            if c >= A * (1 + sell_target):
                # 전량 익절 (큰수 도달)
                proceeds = shares * c * (1 - slip)
                cash += proceeds
                trades.append(("SELL_ALL", dates[i], c, shares))
                shares = cost = invested = 0.0
                cycles += 1
                wins += 1
                equity[i] = cash
                continue  # 같은 날 재매수 안함(사이클 종료)
            elif use_partial and c >= A * (1 + partial_target):
                qty = shares * partial_frac
                if qty > 0:
                    cash += qty * c * (1 - slip)
                    cost *= (1 - partial_frac)   # 평단 유지하며 수량/원가 동시 감소
                    shares -= qty
                    trades.append(("SELL_PART", dates[i], c, qty))

        # ---- 2) 매수(LOC 분할) : 분할수 미소진 시 ----
        start_ok = True
        if shares == 0 and sma is not None:
            # 신규 사이클은 종가>SMA 일 때만 (블루팀 추세필터). SMA 미형성 구간은 매수 허용.
            start_ok = np.isnan(sma[i]) or c > sma[i]

        if invested < seed - 1e-6 and start_ok:
            buy_cash = 0.0
            if shares == 0:
                buy_cash = portion                       # 사이클 첫 매수: 시장가 1 portion
            elif not use_partial:
                buy_cash = portion                       # V1: 매일 1 portion 시장가
            else:
                if c <= A:
                    buy_cash = portion                   # 작은수+큰수 모두 체결
                elif c <= A * (1 + big_band):
                    buy_cash = portion / 2               # 큰수만 체결
            buy_cash = min(buy_cash, cash, seed - invested)
            if buy_cash > 1e-6:
                fill = c * (1 + slip)
                qty = buy_cash / fill
                shares += qty
                cost += buy_cash
                cash -= buy_cash
                invested += buy_cash
                trades.append(("BUY", dates[i], c, qty))

        equity[i] = cash + shares * c

    r = Result(name, _equity_series(dates, equity), trades=trades, cycles=cycles, wins=wins)
    return r


# --------------------------------------------------------------------------- #
# 라오어 밸류 리밸런싱 (Value Rebalancing, VR)
# --------------------------------------------------------------------------- #
def value_rebalancing(
    df: pd.DataFrame,
    seed: float = 1_000_000,
    init_invest: float = 0.5,      # 초기 TQQQ 투입비중
    monthly_growth: float = 0.01,  # 목표가치(풀)의 월 성장률
    band: float = 0.15,            # 무거래 밴드 (목표 대비 ±15%)
    rebal_days: int = 21,          # 리밸런싱 주기(거래일)
    slip: float = 0.001,
    cash_yield: float = 0.0,
    name: str = "밸류 리밸런싱(VR)",
) -> Result:
    dates = df["Date"].tolist()
    close = df["Close"].values
    n = len(df)

    cash = seed * (1 - init_invest)
    invest0 = seed * init_invest
    shares = invest0 * (1 - slip) / close[0]
    target = invest0                        # 목표 풀 가치 G
    daily_cash_factor = (1 + cash_yield) ** (1 / TRADING_DAYS)

    equity = np.empty(n)
    trades = [("BUY", dates[0], close[0], shares)]
    rebals = 0

    for i in range(n):
        cash *= daily_cash_factor
        c = close[i]
        if i > 0 and i % rebal_days == 0:
            target *= (1 + monthly_growth)
            val = shares * c
            if val > target * (1 + band):          # 가치 초과 → 일부 매도(현금화)
                sell_val = val - target
                qty = sell_val / c
                qty = min(qty, shares)
                cash += qty * c * (1 - slip)
                shares -= qty
                trades.append(("SELL", dates[i], c, qty))
                rebals += 1
            elif val < target * (1 - band):        # 가치 미달 → 현금으로 매수
                buy_val = min(target - val, cash)
                if buy_val > 1e-6:
                    qty = buy_val / (c * (1 + slip))
                    shares += qty
                    cash -= buy_val
                    trades.append(("BUY", dates[i], c, qty))
                    rebals += 1
        equity[i] = cash + shares * c

    return Result(name, _equity_series(dates, equity), trades=trades, cycles=rebals)
