# Walmart Store Sales — Data Shift & Propensity Score Weighting

평가 데이터의 변수 패턴을 닮은 학습 데이터 샘플을 모델에게 별도로 알려준다면 (성향점수 개념을 모델링에 도입한다면), 별도로 알려주지 않은 모델과 비교했을 때 성능적으로 우위를 보이는가?

> 세부 EDA 과정, PSI/Wasserstein/Adversarial Validation 전체 수치, propensity score 재실험 상세 결과는 [docs/DETAILED_ANALYSIS.md](docs/DETAILED_ANALYSIS.md) 참고

---

## 핵심 결과

| 모델 | WMSE | Baseline 대비 |
|---|---|---|
| Baseline (weighting 미적용) | 71,258,340.83 | - |
| Weighted (1차) | 93,964,522.55 | **+31.86% 악화** |
| Weighted (스무딩+clip 강화 후) | 76,903,000.56 | +7.9% 악화 (1차 대비 약 18% 개선) |

- **data shift가 존재한다는 사실 자체가 propensity score weighting의 효과를 보장하지 않는다**는 것을 확인. 오히려 data shift가 지나치게 뚜렷해 Adversarial Validation 모델 (train과 test 데이터를 분류하는데 기여하는 변수를 찾는 모델, 성향점수 부여 모델)이 train/val을 거의 완벽히 분류(AUC ≈ 1)하는 경우, propensity score가 양극단으로 쏠려 sample_weight가 극소수 표본에만 집중되고 실질적 학습 표본이 크게 줄어 일반화 성능이 오히려 저해됨
- propensity_score 히스토그램 확인 결과 **0 근처와 1 근처에만 몰린 쌍봉(bimodal) 분포**, 0.2~0.8 중간 구간은 거의 비어있음 — 스무딩(제곱근 변환)과 clip 기준 강화(99th→90th percentile)로 1차 대비 약 18% 개선했으나 baseline은 여전히 못 넘음
- 근본 원인은 **AV 모델의 과도한 분류력과 그로 인한 표본의 이분법적 분포**로, weighting 계산 이후 단계의 후처리로는 완전히 해결되지 않는 구조적 한계로 판단

## 참고사항

본 프로젝트는 원래 `walmart-recruiting-store-sales-forecasting (modeling)` 프로젝트와 결합된 형태였으나, 내용이 길어져 **data shift 확인 및 propensity score weighting 실험 과정만 별도로 분리**했습니다. 본 주제와 직접 관련된 코드는 `03_verify_datashift`, `04_is_propensity_score_weighting_useful` 두 파일이며, `02_EDA`, `02-1/02-2_timeseries_analysis` 등은 원본 모델링 프로젝트를 위해 남겨둔 참고용 파일입니다.

## 데이터

**Walmart Recruiting - Store Sales Forecasting** — [Kaggle 링크](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting)

미국 45개 Walmart 매장의 부서별 주간 매출 데이터. 관측 기간 2010-02-05 ~ 2012-10-26. 원본 파일: `train.csv`(매장×부서×날짜 매출), `features.csv`(매장×날짜 외부 변수), `stores.csv`(매장 속성).

### 주요 변수

| 변수명 | 설명 | 단위 |
|---|---|---|
| weekly_sales | 매장·부서·주 매출 (타깃) | USD |
| temperature | 매장 지역 평균 기온 | °F |
| fuel_price | 매장 지역 유가 | USD/gallon |
| cpi | 소비자 물가지수 | - |
| unemployment | 지역 실업률 | % |
| markdown1~5 | 프로모션 마크다운 금액 (2011-11-04부터 발생) | USD |
| type / size | 매장 유형(A/B/C) / 매장 면적 | - / sqft |

## 검증 설계

1. 데이터를 (2010+2011)과 (2012)로 분리, 연속형 변수(temperature, fuel_price, cpi, unemployment)의 data shift를 PSI·Wasserstein distance·Adversarial Validation 세 방법으로 교차 확인
2. data shift가 확인되면 XGBoost로 (2010+2011) vs (2012)를 구분하는 이진 분류 모델(Adversarial Validation) 학습 — StratifiedKFold로 "답안지를 보고 채점하는" 문제 방지
3. 학습된 모델의 예측 확률을 propensity score로 사용 — 원본 표본이 2012년 분포와 얼마나 닮았는지의 척도
4. propensity score를 percentile capping + 정규화하여 `sample_weight` 생성
5. `sample_weight`를 적용한 XGBoost 모델과 미적용 모델을 동일 val 구간(2012-02-05~2012-10-26)에서 WMSE로 비교

## data shift 확인 방법론

- **PSI**: 분포 구간별 데이터 비율 차이를 비교, 클수록 shift가 크다고 판단
- **Wasserstein distance**: 두 분포를 정렬 후 같은 순위끼리 짝지어 차이를 평균 낸 값
- **Adversarial Validation**: 두 기간을 0/1로 라벨링해 분류 모델을 학습, 분류에 중요하게 작용한 변수를 shift 변수로 의심

## 분석 흐름

1. 원본 데이터(train, features, stores) 결측치 확인 및 처리
2. 매장×부서×날짜 단위로 데이터 병합·정제
3. 기간을 (2010+2011) / (2012)로 분리
4. PSI, Wasserstein distance, Adversarial Validation으로 주요 연속형 변수의 data shift 확인
5. Adversarial Validation 모델(OOF)로 각 표본의 propensity score 산출
6. propensity score를 capping·정규화하여 sample_weight 생성
7. sample_weight를 적용한 XGBoost 모델과 미적용 모델을 각각 학습
8. 두 모델을 동일 val 구간에 대해 WMSE로 비교
9. 결과 해석 및 원인 분석
10. propensity_score 분포를 히스토그램으로 재확인하여 원인 가설(극단값 쏠림) 검증
11. 제곱근 스무딩 + clip 기준 강화(90th percentile)로 재실험하여 개선 여부 확인

## 결론

Data shift 검증 결과 temperature, fuel_price, cpi, unemployment 네 변수만으로 2010/2011년과 2012년 데이터가 거의 완벽히 분류될 만큼(AUC≈1) 뚜렷한 분포 shift가 확인되었습니다. 이 뚜렷함이 오히려 propensity score weighting의 발목을 잡았습니다 — AV 모델이 분리 경계를 너무 정확히 학습해버려 propensity score가 양극단(매우 닮음/매우 안 닮음)으로만 쏠렸고, 그 결과 실질적으로 전체 데이터의 약 21%만으로 학습하는 것과 같은 효과가 발생해 WMSE가 baseline 대비 약 32% 악화되었습니다. 스무딩과 clip 강화로 이 쏠림을 일부 완화해 1차 대비 약 18% 개선했으나, 근본 원인인 "표본의 이분법적 분포"는 후처리로 해결되지 않는 구조적 한계로 남았습니다. 이번 실험은 "data shift가 존재하면 무조건 weighting이 도움될 것"이라는 직관이 항상 성립하지 않으며, **AV 모델의 분류력이 지나치게 높은 경우 오히려 weighting이 역효과를 낼 수 있다**는 것을 보여줍니다. 

## 후속 실험 아이디어

1. AV 모델 자체의 규제를 강화(max_depth 하향 등)해 propensity_score 분포를 더 완만하게 만드는 실험
2. AV AUC 수준별로 weighting 효과가 어떻게 달라지는지 비교하는 실험
3. 이분법적으로 분리되는 fuel_price, cpi 대신 shift가 상대적으로 약했던 변수만으로 별도 AV를 구성해 weighting에 활용하는 실험

## Output

`output/`에 data drift 리포트(HTML) 포함 — 용량 관계로 저장소에는 포함하지 않으며 로컬에서 재생성 가능.

## 프로젝트 구조

```
walmart-datashift-propensity/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── DETAILED_ANALYSIS.md      # 상세 EDA, PSI/Wasserstein/AV 전체 수치, 재실험 결과
├── output/
│   └── (drift_report.html — 로컬 전용, .gitignore 처리)
├── 01_sql/
├── notebooks/
```
