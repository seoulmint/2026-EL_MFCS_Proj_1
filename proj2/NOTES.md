# EL2001 Project 2-1 작업 공유

> 팀원끼리 할 일과 진행 상황을 공유하는 파일이다. git에 올라간다.
> 수정하기 전에 `git pull`로 최신 내용을 받고, 바꾼 내용은 **6. 진행 기록**에 한 줄 남긴다.

## 1. 과제 개요

- 주제: Naive Bayes 알고리즘으로 에너지 분야 이상치 탐지 시스템을 설계하고 구현한다. Naive Bayes는 직접 구현한다.
- 팀: 2인 1팀
- **평가: 2026-12-07.** GitHub에 올라간 구현을 기준으로 평가한다.
- 스켈레톤·데이터셋: https://github.com/hw5773/math-project-2026 의 `2/` 폴더 (`bayes.py`, `training.csv`, `testing.csv`)
- 참고 자료: https://machinelearningmastery.com/naive-bayes-classifier-scratch-python/
- 슬라이드 TODO
  1. 팀 저장소 만들기 → 이 저장소의 `proj2/` 폴더
  2. 데이터셋과 스켈레톤을 저장소로 복사 → `proj2/data/` (완료)
- LLM 사용 가능 (교수님 공지)

## 2. 채점 기준

기본 20점에 항목별로 0~2점을 더한다.

| 항목 | 2점 | 1점 | 0점 |
|---|---|---|---|
| 역할 분담 | 팀원에게 적절히 나눔 | 나눴지만 한 명이 훨씬 많이 함 | 한 명이 전부 함 |
| 특징 선택 | 특징 조합을 2개 이상 고르고 이유를 제시 | 특징 조합 1개를 고르고 이유를 제시 | 특징을 수동으로 고름 |
| 확률 (모델) | 필요한 확률을 어떻게 구했는지 명확히 설명 | 어느 정도 잘 설명 | 설명하지 않음 |
| 파라미터 튜닝 | 하이퍼파라미터를 명확히 찾고, 값을 바꿔 가며 결과를 그래프로 보고 | 하이퍼파라미터를 어느 정도 찾음 (그래프) | 하이퍼파라미터를 찾지 못하고 결과도 보고하지 않음 |
| 구현 | GitHub에서 결과까지 완벽하게 동작 | 동작하지만 오류가 일부 있음 | GitHub에서 동작하지 않음 |

- 가산점 +1: 특징이나 모델을 자동으로 고르는 방법을 제안

## 3. 역할 분담

| 담당 (GitHub ID) | 맡은 일 |
|---|---|
| seoulmint | 특징 세트 구성, 확률분포 결정 (11/30) |
| Chaos-fusion | 구현(`training`/`predict`), 세트 비교 실험, 하이퍼파라미터 튜닝과 그래프, 실행·결과 정리 (11/30) |

## 4. 할 일

슬라이드의 TODO와 채점 기준 5개 항목을 기준으로 나눴다. 괄호 안은 관련 채점 항목이다.

### 4-0. 준비 (슬라이드 TODO, 역할 분담)

- [x] 팀 저장소 만들기 → 이 저장소의 `proj2/`
- [x] 스켈레톤·데이터셋 복사 → `proj2/data/` (11/23)
- [x] 역할 분담 정하고 **3장** 표 채우기 (역할 분담)
  - 둘이 비슷한 양을 맡아야 2점이다. 한 명에게 몰리면 1점, 한 명이 다 하면 0점
  - 누가 무엇을 했는지 GitHub 기록으로 보이도록 각자 자기 계정으로 커밋한다

### 4-1. 데이터 이해

- 데이터: `training.csv` = 2021년, `testing.csv` = 2022년 일별 기록 (각 365행)
- 열: `date`, 기온 `avg`/`max`/`min`, 습도 `avg`/`max`/`min`, `power`(전력), `label`
- `label`: 1 = 이상치. training에 40개, testing에 47개이고, **모두 6~9월에 있다**
- [ ] 특징별로 label 0과 1의 분포를 비교한다 (어떤 특징이 이상치를 잘 구분하는지)
- [ ] 연속값을 어떻게 다룰지 정한다: 정규분포(Gaussian) 가정 vs 구간 나누기(binning)

### 4-2. 확률 모델 (확률)

- [x] 사전확률 P(label) 계산 방법 정리
- [x] 우도 P(특징 | label) 계산 방법 정리 (예: label별 평균·분산으로 정규분포)
- [x] 사후확률을 비교해 0/1을 정하는 방법 정리 (확률을 많이 곱하면 0에 가까워지므로 로그 확률 사용 검토)
- [x] 위 내용을 문서로 정리한다 → **[RESULTS.md](RESULTS.md) 1장**, 분포 선택 근거는 [FEATURE_SETS.md](FEATURE_SETS.md) 8장. 필요한 확률을 **어떻게 구했는지 명확히 설명**해야 2점

### 4-3. 구현 (구현)

- [x] `training(instances, labels)`: 학습한 파라미터를 반환
- [x] `predict(instance, parameters)`: **0 또는 1만** 반환 (다른 값이면 프로그램이 종료됨)
- [x] Naive Bayes는 직접 구현한다 (라이브러리의 Naive Bayes 분류기는 쓰지 않음)
- 실행: `cd proj2/data` 후 `python bayes.py -t training.csv -u testing.csv` → accuracy, precision, recall 출력
- 스켈레톤 주의점
  - `instance[0]`은 날짜 문자열이다. 숫자 특징은 1~7번
  - 1로 예측한 것이 하나도 없으면 `report()`의 precision 계산에서 0으로 나누기 오류가 난다

### 4-4. 특징 선택 (특징 선택)

- → 평가할 세트 10개(본 세트 6 + 대조군 4)를 확정했다. 구성·이유·근거는 **[FEATURE_SETS.md](FEATURE_SETS.md)** 참고 (11/30)
- [x] 특징 조합을 **2개 이상** 정한다 (예: 기온만 / 기온+습도 / 전체)
- [x] 조합마다 고른 이유를 적는다 (FEATURE_SETS.md) (분포 비교, 상관관계 등 근거)
- [x] 조합별 결과를 비교한다 → **[RESULTS.md](RESULTS.md) 2장** (`experiments/compare_sets.py`, 같은 fold·같은 F1)
- 아이디어: `date`에서 월·계절 같은 특징을 새로 만든다 (이상치가 모두 6~9월)

### 4-5. 하이퍼파라미터 튜닝 (파라미터 튜닝)

- [x] 하이퍼파라미터를 정한다 (임계값 τ, 분산 보정 ε, prior). 후보 예시
  - 판정 기준값: P(1 | x)가 얼마 이상이면 1로 볼지
  - 분산 smoothing: 분산이 0에 가까울 때 더하는 작은 값
  - 구간 나누기를 쓰면 구간 개수, Laplace smoothing 값
  - 사전확률을 데이터 비율 그대로 쓸지 조정할지
- [x] 값을 바꿔 가며 결과를 **그래프**로 그린다 (예: x축 = 값, y축 = accuracy/precision/recall)
- [x] 그래프 이미지를 GitHub에 올린다 → `experiments/figures/sets/` (결과는 [RESULTS.md](RESULTS.md) 3장)

### 4-6. 가산점 +1 (특징·모델 자동 선택)

- [x] 특징이나 모델을 자동으로 고르는 방법을 만든다 → `experiments/auto_select.py` (모든 부분집합 탐색 + 교차검증 + 1 표준오차 규칙), 설명과 결과는 [RESULTS.md](RESULTS.md) 6장
- 권장: 고를 때 testing 데이터를 쓰지 않고, training 안에서 검증용 데이터를 따로 떼어 고른다

### 4-7. 마무리 (평가 12/7)

- [x] 결과 문서 정리: 특징 조합과 이유, 확률 계산 방법, 튜닝 그래프, 결과표 → [RESULTS.md](RESULTS.md)
- [x] GitHub에서 새로 clone해서 처음부터 실행되는지 확인 (11/30, `bayes.py`와 `experiments/compare_sets.py` 모두 정상, 결과 동일)
- [ ] 역할 분담 표 최종 정리

## 5. 합의 사항

- (정해지면 추가)

## 6. 진행 기록

| 날짜 | 누가 | 내용 |
|---|---|---|
| 2026-11-23 | seoulmint | 저장소를 `proj1/`·`proj2/` 구조로 정리하고 이 파일 추가 |
| 2026-11-23 | seoulmint | 스켈레톤·데이터셋을 `proj2/data/`에 추가, 슬라이드 기준으로 할 일(4장) 정리 |
| 2026-11-30 | Chaos-fusion | 설계 정리 문서 `DESIGN.md` 추가 (주어진 조건 / 정할 조건 / Probabilities 설명 / 진행 순서) |
| 2026-11-30 | seoulmint | 평가할 특징 세트와 확률분포 결정 → `FEATURE_SETS.md`. 분석 스크립트(`analysis/`)와 그래프(`figures/`) 추가. 3장에 seoulmint 담당 기입 |
| 2026-11-30 | Chaos-fusion | `bayes.py`에 `training`/`predict` 구현(label별 정규분포, 로그 확률), 불쾌지수 특징 추가, 세트 11개 교차검증 비교·튜닝 스크립트(`experiments/compare_sets.py`)와 그래프, 결과 문서 `RESULTS.md`. 최종 모델은 세트 3, test F1 0.83 |
| 2026-11-30 | Chaos-fusion | 자동화 파이프라인 `experiments/auto_select.py`(분포·feature·모델 선택, 튜닝)와 결과·그래프 추가. 전체 후보 자동 선택은 month를 외워 test F1 0.75, month 제외 시 0.93 (RESULTS.md 6장) |
