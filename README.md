# TQQQ 무한매수법 백테스트 (레드팀 / 블루팀 / 저지)

TQQQ "무한매수법(Infinite Buying Method, 라오어)" 의 여러 버전을 코드로 구현하고
**2010 / 2015 / 2020 / 2022 / 2024** 시작 기간에 대해 백테스트한 결과를 데이터화한다.
검증은 **레드팀(전략 구현·공격적 검증) → 블루팀(약점 보완·개선) → 저지(공정성 심판)**
프로세스로 진행한다.

## 빠른 실행
```bash
pip3 install pandas numpy matplotlib tabulate
python3 data/build_dataset.py   # GitHub 공개 데이터 3종 → data/tqqq_daily.csv (연속 조정 OHLC)
python3 run_all.py              # 백테스트 실행 → results/ 산출
```

## 구성
| 파일 | 설명 |
|---|---|
| `data/build_dataset.py` | 금융 API 차단 환경 대응: GitHub 공개 데이터셋 3종을 오버랩 스케일정렬로 이어붙여 2010~2026 연속 조정 OHLC 생성 |
| `data/tqqq_daily.csv` | 빌드된 TQQQ 일봉 (Date,Open,High,Low,Close) |
| `data/raw/` | 원본 소스 CSV (재현용) |
| `src/infinite_buying.py` | 전략 엔진: 단순보유 / V1 원조 / V2.2 / 공격형 / 밸류 리밸런싱 / 200일선 필터 |
| `run_all.py` | 기간×전략 백테스트 + 저지 점검 + 리포트/차트 생성 |
| `results/REPORT.md` | 레드/블루/저지 서술형 리포트 + 결과표 |
| `results/summary_all.csv` | 전체 지표 표 (기간×전략) |
| `results/equity_*.png` | 기간별 자산곡선(로그스케일) |

## 전략 요약
- **TQQQ 단순보유(B&H)** — 벤치마크
- **V1 원조(40분할)** — 매일 시드/40 시장가 매수, 평단 +10% 전량익절·재시작
- **V2.2 표준(40분할)** — LOC 분할매수(작은수/큰수) + 평단 +5% 부분익절·+10% 전량익절
- **V2.2 공격형(20분할)** — 분할수를 20으로 줄인 공격형
- **밸류 리밸런싱(VR)** — 목표가치 월 +1% 성장, ±15% 밴드 리밸런싱
- **V2.2+200일선(블루팀)** — 추세필터로 약세장 신규진입 회피

## 핵심 결론 (요약)
- 무한매수법은 B&H 대비 **MDD·변동성을 크게 낮추지만**, 강세장에서는 **현금 드래그로 수익률이 B&H에 크게 못 미친다.**
- 횡보/완만한 하락장(예: 2024~)에서 **위험대비 수익(Sharpe)** 이 B&H를 능가하는 구간이 나타난다.
- 공격형(20분할)은 상방을 키우지만 약세장 MDD가 깊어 효율이 낮다.
- 상세 수치는 `results/REPORT.md` 및 `results/summary_all.csv` 참조.

> 데이터 한계: 금융 API 차단으로 GitHub 공개 조정가격을 사용했으며, 현금이자 0 가정 등은 `REPORT.md`에 명시.
