# Detailed Analysis

> [README.md](../README.md)의 상세 버전. 결측치 세부 확인, PSI/Wasserstein/Adversarial Validation 전체 수치, propensity score 재실험 상세 결과를 담고 있음.

---

# (중요) 파일 구성 참고사항

본 프로젝트는 원래 `walmart-recruiting-store-sales-forecasting (modeling)` 프로젝트와 결합된 형태였으나, 내용이 너무 길어져 data shift 확인 및 propensity score weighting 실험 과정만 별도로 분리했다. 따라서 본 프로젝트와 직접적으로 관련 있는 코드 파일은 **`03_verify_datashift`와 `04_is_propensity_score_weighting_useful`** 두 개뿐이다.

프로젝트에 포함되어 있으나 본 주제와 직접 관련 없는 파일은 다음과 같다:

1. `02_EDA_part1`, `02-1_timeseries_analysis_part1`, `02-2_timeseries_analysis_part2` — 원래 프로젝트인 `walmart-recruiting-store-sales-forecasting (modeling)`의 `weekly_sales` 시계열 예측 모델링을 위해, 변수들의 시계열 패턴을 확인해 둔 참고용 파일이다.
2. `01-1_sql_little_eda`, `01-2_sql_creation_of_mart_table` — SQL 코드 중 일부(본 프로젝트와 무관한 test 데이터 추출 과정 등)가 섞여 있으나, 비중이 크지 않아 크게 신경 쓸 부분이 아니다.
3. `03_verify_datashift`, `04_is_propensity_score_weighting_useful` 파일은 프로젝트가 도중에 분리된 과정에서 남은 메모 중 일부 문맥이 어색한 부분이 있다. **설계 방식과 결과는 이 문서(및 README)를 기준으로 참고할 것.**

---

# 세부적인 흐름

📌 분석 데이터 형성 전, 원본 데이터 결측치 확인

* `stores` 테이블(매장 단위): 결측치 없음
* `features` 테이블(매장 x 날짜 단위): 결측치 있음
  1. markdown1: 4,158개
  2. markdown2: 5,269개
  3. markdown3: 4,577개
  4. markdown4: 4,726개
  5. markdown5: 4,140개
  6. cpi: 585개
  7. unemployment: 585개
* `train` 테이블(매장 x 부서 x 날짜 단위): 결측치 없음

📌 features 테이블 결측치에 대한 세부 고찰

* **데이터를 별도로 확인한 결과, markdown 관련 변수(프로모션 변수)는 2011-11-04 이전까지 전부 결측이었다.**
* markdown1~5 프로모션 시작일(2011-11-04) 이후 발생한 결측치는 각각:
  1. md1: 18개
  2. md2: 1,129개
  3. md3: 437개
  4. md4: 586개
  5. md5: 0개 → 매장별로 md1, md5 프로모션은 거의 상시 진행되며, md2 프로모션은 상대적으로 발생이 드문 편이다.
* cpi와 unemployment의 결측치 발생 시작일과 마지막일이 동일하다 (2013-05-03 ~ 2013-07-26).
* cpi 결측치는 총 585개이며, 결측 구간 내 값이 전부 결측이다.
* unemployment 결측치도 총 585개로, cpi와 동일하게 특정 기간 동안 모든 값이 결측이다. → 특정 사유로 인해 해당 기간 동안 cpi(소비자 물가지수)와 unemployment(지역 실업률)가 게재되지 않은 것으로 보인다.

📌 분석에 필요한 train_df 형성 과정은 **별도 SQL 파일 참고**

📌 data shift 확인

* 원본 train_df에서 data shift 확인을 위해 데이터를 분리:
  1. 학습 데이터(train): **2010년, 2011년 각 2월 5일 ~ 10월 26일**
  2. 평가 데이터(val): **2012년 2월 5일 ~ 10월 26일**
* data shift 확인에 사용한 변수: temperature(온도), fuel_price(유가), cpi(소비자 물가지수), unemployment(실업률)
* **결과: 위 네 변수의 분포가 2012년 전후로 다른가?**

**1) Wasserstein distance** → 모든 변수에서 data drift가 발견됨 (기준: drift score 0.1)

* fuel_price는 train 표준편차의 **2.85배**만큼 분포가 이동
* cpi는 train 표준편차의 **0.16배**
* unemployment는 **0.53배**
* temperature는 **0.11배**

**2) PSI** (0.1~0.25: 주의 구간, bin 개수 10개로 지정) → temperature는 분포가 거의 비슷했으나, fuel_price / cpi / unemployment는 분포 차이가 컸다

* temperature: PSI = 0.0306
* fuel_price: PSI = 4.2748
* cpi: PSI = 2.9474
* unemployment: PSI = 0.5348

**3) Adversarial Validation** (XGBoost: `n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, random_state=42, eval_metric='auc', early_stopping_rounds=30`) → temperature, fuel_price, cpi, unemployment 네 변수만으로 2010/2011년 데이터와 2012년 데이터를 **완전히 분류 가능** (AUC = 1)

* feature_importances 기준 분류에 중요하게 작용한 변수: fuel_price = 0.43, cpi = 0.36, unemployment = 0.14, temperature = 0.07

* **결론**: 2010/2011년과 2012년 데이터는 **fuel_price + cpi, 또는 fuel_price + unemployment 조합만으로 완벽히 분류가 가능**했다. Wasserstein distance에서는 cpi가 상대적으로 작은 변동을 보인 반면 PSI/Adversarial Validation에서는 unemployment보다 큰 변동을 보이는 등 세 방법 간 세부 순위 차이는 있었으나, **두 기간을 구분하는 데 가장 크게 기여한 변수는 fuel_price라는 점에서 세 방법의 결과가 모두 일치했다.**

📌 propensity_score_weighting 적용 모델과 일반 모델 비교

* 타깃: weekly_sales
* 데이터: train (2010-02-05~2010-10-26 / 2011-02-05~2011-10-26), val (2012-02-05~2012-10-26)
* **가정**: 특정 변수들의 2010/2011년 분포는 2012년 분포와 다르다. 그렇다면 2010/2011년 표본 중 2012년 데이터와 유사한 표본을 틀렸을 때 모델이 더 큰 벌점을 받도록 학습시키면, 2012년 데이터의 타깃을 예측할 때 그렇게 학습된 모델의 점수가 조금이라도 더 좋아야 한다.
* 만약 점수가 더 좋지 않다면 다음 두 가지 경우 중 하나일 것이다:
  1. 분포가 바뀐 변수들이 애초에 예측 변수로서 중요도가 높지 않다.
  2. propensity score를 산출하는 과정에 문제가 있었다.
* **sample_weight 계산**: 앞서 구한 train 데이터의 propensity_score 중, val 데이터와 매우 닮은 표본은 값이 매우 큰 경우가 종종 있다. 이 점수가 압도적으로 클 경우 모델이 학습 과정에서 그 표본에만 쏠려 학습하게 되어 편향된 결과가 발생할 수 있다. 따라서 sample_weight를 만드는 과정에서는 편향을 방지하기 위해 압도적으로 큰 propensity_score 값을 capping(적당한 값으로 상한을 누르는 것)하고, 이후 값을 정규화하는 과정을 거쳤다.

* **결과**
  1. 아래 WMSE 점수는 시계열 패턴 파생변수를 생성하지 않은 상태에서 비교한 값으로, 오직 baseline과 weighted 모델 간 상대 비교 용도로만 사용한다.
  2. **오히려 propensity_score_weighting을 적용한 모델의 WMSE 점수가 더 낮은(나쁜) 결과를 보였다:**
     * [Baseline] WMSE: 71,258,340.83
     * [Weighted] WMSE: 93,964,522.55 → Weighted가 Baseline보다 약 **31.86%** 더 나쁨 (배율로는 1.32배)
  3. **성능이 오히려 나빠진 이유**
     * XGBoost 모델에 `sample_weight = df.loc[train_mask, 'sample_weight']`를 적용하면, 모델은 val 데이터와 닮은 train 표본을 틀렸을 때 큰 벌점을 받는다. 즉 손실을 줄이는 방향이 'val 데이터와 닮은 표본을 맞히는 것'에 강하게 국한된다. 그 결과, val 데이터와 닮지 않은 표본(전체의 약 79%)은 틀려도 모델 입장에서 손실에 거의 기여하지 않으므로, 사실상 전체 데이터 중 약 21%만으로 학습하는 것과 같은 효과가 발생했다.
     * 왜 이런 현상이 발생했는가: temperature, fuel_price, cpi, unemployment 네 변수만으로 train과 val 데이터가 완벽히 분리될 만큼 data shift가 뚜렷했다. Adversarial Validation 모델이 이 뚜렷한 분리 경계를 정확히 학습해버리면서, 정말 닮은 표본에는 매우 큰 점수를, 그렇지 않은 표본에는 거의 0에 가까운 점수를 부여해 완벽에 가까운 분리를 만들어냈다. 문제는 이 과정에서 train 데이터 중 val 데이터와 닮은 표본(propensity_score가 매우 큰 표본)이 전체의 약 21%에 불과했고, 점수가 양극단(매우 크거나 매우 작음)으로 쏠려 있는 상태에서 모델이 점수가 큰 소수 표본 위주로 파라미터를 튜닝하다 보니, 2012년 데이터 예측에 필요한 '일반적인' 패턴을 충분히 학습하지 못했을 가능성이 크다.
     * 결론적으로, train 표본 중 val 표본과 닮은 표본의 비율이 낮았다는 점과 두 데이터 간 data shift가 매우 뚜렷했다는 점이 맞물려, propensity score 라벨링 모델이 소수의 표본에만 극단적으로 높은 점수를 부여했다. 이 상태로 sample_weight를 적용해 타깃 예측 모델을 학습시키자, train 데이터 중 val 데이터와 거의 완벽히 닮았다고 분리된 소수 표본에만 학습이 치중되었고, 그 결과 비교 평가지표에서 baseline보다 낮은(나쁜) 성능을 보였다.

📌 propensity_score 분포 재확인 및 극단값 완화 재실험

* 앞선 결과의 원인을 다시 짚어보기 위해 `propensity_score`의 실제 분포를 히스토그램으로 확인했다. **분포는 0 근처와 1 근처 양극단에 표본이 몰려 있고, 0.2~0.8 사이 '중간 구간'은 거의 비어 있는 극단적인 쌍봉(bimodal) 형태였다.** 이는 앞서 추정한 원인(AV 모델이 train/val을 거의 완벽하게 분류하면서 애매한 표본 없이 양극단으로 점수를 부여했다는 것)을 시각적으로 뒷받침한다.
* 이 쏠림을 완화하기 위해 두 가지 조치를 함께 적용했다:
  1. `propensity_score`에 제곱근(`np.sqrt`)을 적용해 극단값의 영향을 스무딩
  2. clip 기준을 기존 99th percentile에서 **90th percentile**로 낮춰 더 많은 상위 표본의 weight를 눌러줌
* **결과**: 두 조치를 적용한 뒤 WMSE가 다음과 같이 개선되었다.
  * 조치 전 [Weighted] WMSE: 93,964,522.55
  * 조치 후 [Weighted] WMSE: 76,903,000.56 → 약 **18% 개선**

  다만 baseline([Baseline] WMSE: 71,258,340.83)과 비교하면 여전히 더 나쁜 상태이다.

* **남은 한계점**: 스무딩과 clip 강화로 극단값 자체는 억제되었지만, 근본 원인인 **'중간 구간의 공백'**은 해소되지 않았다. propensity_score가 0.2~0.8 사이인 표본이 애초에 거의 존재하지 않기 때문에, 어떤 방식으로 스무딩·capping을 적용하더라도 결국 표본은 '매우 닮음'과 '매우 안 닮음' 두 그룹으로만 나뉘고, 모델이 완만하게 연속적인 가중치 스펙트럼을 학습할 기회 자체가 데이터 단계에서 이미 제한되어 있다. 즉 이번 완화 조치는 weighting 계산 단계의 부작용(극단값 폭주)은 줄였지만, **그 원인이 된 AV 모델의 과도하게 높은 분류력(AUC ≈ 1)과 그로 인한 표본 자체의 이분법적 분포는 근본적으로 해소하지 못했다.**

---

# 결과

* 본 실험을 통해, **data shift가 존재한다는 사실 자체가 propensity score weighting의 효과를 보장하지 않는다**는 점을 확인했다. 오히려 data shift가 지나치게 뚜렷하여 Adversarial Validation 모델이 train/test를 거의 완벽하게 분류할 수 있는 경우(AUC ≈ 1), propensity score 분포가 양극단으로 쏠리면서 sample_weight 역시 극소수 표본에 집중되었고, 이는 실질적인 학습 표본 크기를 크게 줄여 모델의 일반화 성능을 오히려 저해했다.
* 즉, propensity score weighting은 "미래 데이터와 닮은 표본에 가중치를 준다"는 아이디어 자체는 타당하더라도, **AV 모델의 AUC가 지나치게 높은(=구분이 너무 쉬운) 상황에서는 weight 쏠림으로 인해 역효과를 낼 수 있다**는 것이 이번 프로젝트의 핵심 결론이다.
* 이 가설을 직접 검증하기 위해 propensity_score를 제곱근으로 스무딩하고 clip 기준을 90th percentile로 강화하는 재실험을 진행했다. 그 결과 [Weighted] WMSE가 93,964,522.55 → 76,903,000.56으로 **약 18% 개선**되어, 극단값 완화가 실제로 효과가 있다는 것을 확인했다. 그러나 여전히 baseline(71,258,340.83)보다는 낮은 성능에 머물렀다.
* 이 남은 격차의 원인을 propensity_score 히스토그램으로 재확인한 결과, **분포가 0 근처와 1 근처에만 몰려 있고 0.2~0.8 사이 '중간 구간'이 거의 비어 있는 쌍봉 형태**임을 확인했다. 이는 스무딩·capping 같은 후처리로는 완전히 해결할 수 없는 한계다 — 애초에 AV 모델이 train/val을 이분법적으로 완벽에 가깝게 분류해버려서, 완만하게 이어지는 가중치 스펙트럼을 만들어낼 표본 자체가 데이터에 존재하지 않기 때문이다. 즉 **후처리(스무딩, capping)는 증상을 완화할 수 있지만, 근본 원인(AV 모델의 과도한 분류력과 그로 인한 표본의 이분법적 분포)은 weighting 계산 이후 단계에서 해결할 수 있는 문제가 아니라는 것이 이번 추가 실험의 결론이다.**
* 추가로 검증해볼 수 있는 방향으로는 (1) AV 모델 자체의 규제를 강화하거나(max_depth를 더 낮추는 등) 덜 예리하게 학습시켜 propensity_score 분포를 애초에 더 완만하게 만드는 실험, (2) AV AUC 수준별로 weighting의 효과가 어떻게 달라지는지 비교하는 실험, (3) 이분법적으로 분리되는 소수의 covariate(fuel_price, cpi) 대신 shift가 상대적으로 약했던 변수만으로 별도의 AV를 구성해 weighting에 활용하는 실험 등이 있다.
