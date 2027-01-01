# HW2 · 경사면 점성 중력류 실험

[HW2 뷰어](https://jinyoung-jeong.github.io/PDEPlayground/#hw2) · [두 영상](https://jinyoung-jeong.github.io/PDEPlayground/?video=models#hw2) · [가중치 비교](https://jinyoung-jeong.github.io/PDEPlayground/weights.html) · [적응 가중치와 적분형](https://jinyoung-jeong.github.io/PDEPlayground/integral.html)

## 관측량과 시간 외삽

경사 24°에서 액막이 퍼지는 하나의 궤적을 유한체적법으로 계산했다. 신경망은 (x, y, t)를 받아 액막 두께를 직접 예측한다. 0.05~7초에서 미관측점을 보간 시험용으로 따로 두고 7.05~10초의 모든 셀로 외삽을 평가했다. 다른 초기조건이나 물성에 대한 일반화는 평가하지 않았다.

MLP는 Tanh 은닉층 두 개를 쓰는 3→128→128→1 구조다. Adam으로 30,000회 갱신하면서 학습률을 0.001에서 0.0001까지 코사인으로 줄였다. 100%는 관측점 56,000개다. 각 시드에서 작은 표본은 큰 표본에 포함된다. 오차는 각 평가 집합에서 100 × ‖예측 − FVM‖₂ / ‖FVM‖₂로 계산했다. 아래 표는 시드 17·29·43의 평균과 표본 표준편차다. 마지막 열은 각 모델의 7초 예측을 모든 미래 시각에 반복한 오차의 평균이다.

| 조건 | 보간 (%) | 외삽 (%) | 자기 7초 예측 고정 (%) |
|---|---:|---:|---:|
| Data 100% | 18.36 ± 1.59 | 35.60 ± 3.52 | 24.68 |
| Data 10% | 19.17 ± 0.60 | 40.63 ± 2.29 | 26.51 |
| PDE + IC + BC | 33.00 ± 1.21 | 38.26 ± 1.72 | 39.10 |
| Data + IC + BC 10% | 20.96 ± 1.25 | 47.37 ± 0.55 | 28.55 |
| Data + PDE + IC + BC 10% | 22.05 ± 0.98 | 32.74 ± 2.03 | 25.04 |
| Data + PDE + IC + BC 10% (적응 가중치) | 22.27 ± 0.49 | 32.84 ± 1.08 | 24.72 |

10%에서 물리 항을 함께 사용하면 Data 단독보다 외삽 오차가 작아졌다. 그러나 7초 예측을 그대로 유지했을 때보다 오차가 컸다. 따라서 외삽 오차의 감소만으로 전선의 이동을 정확히 예측했다고 판단할 수 없다.

## 대표 비교 영상

[영상 두 편 열기](https://jinyoung-jeong.github.io/PDEPlayground/?video=models#hw2)에서 0초, 학습 구간이 끝나는 7초, 외삽 마지막 시각인 10초로 바로 이동할 수 있다. 영상은 뷰어의 실험 선택과 독립된 고정 예시다.

- [모델별 예측 MP4](../docs/media/hw2-models.mp4)는 FVM과 Data, PDE + IC + BC, Data + PDE + IC + BC를 나란히 보여준다. Data가 들어간 모델은 관측점 5,600개를 사용했다. 두 PDE 모델은 강형 λ=1을 사용했다.
- [PDE 가중치와 잔차 형식 MP4](../docs/media/hw2-residuals.mp4)는 관측 10%에서 강형 λ=0.1과 1을 비교하고 같은 λ=1에서 강형과 적분형을 비교한다.

시드 17의 30,000번째 스텝에서 각 좌표 (x, y, t)에 대해 독립적으로 예측한 96×96 두께장을 0.05초 간격으로 201장 연결해 0.5배속으로 재생한다. 흰 선은 FVM의 0.08 mm 등고선이고 보라색은 음의 두께다. 오차는 각 시각의 전체 격자에서 FVM 기준으로 계산한 상대 L₂(%)다. 구간별 성능 판단에는 세 시드를 집계한 표를 사용한다.

저장된 원본 예측과 FVM 자료가 있는 저장소 루트에서 재생성할 수 있다. 영상 생성과 검증에는 NumPy, Pillow, contourpy, FFmpeg(libx264), Windows의 맑은 고딕 및 Segoe UI가 필요하다. 브라우저 검사는 Playwright와 H.264를 지원하는 브라우저를 사용한다.

```powershell
python hw2/time_movies.py
python hw2/check_time_movies.py
node tests/hw2_movies.cjs
```

검증 스크립트는 복호화한 각 프레임의 네 지도를 원본과 대조하고 `artifacts/hw2_005/study30/time_comparison/`에 7초와 10초 비교 그림, 시간별 오차표와 검증 결과를 저장한다.

## PDE 가중치 민감도 · 10% 관측, 강형과 적분형

Data + IC + BC + λ PDE에서 PDE의 가중치만 바꿨다. λ=0은 관측과 IC·BC가 남는 공통 대조군이다. 기존 대조군과 두 λ=1의 9건을 검증해 사용했고 강형과 적분형의 중간 가중치에 18건을 추가했다. 표는 시드 17, 29, 43의 최종 30,000회 평균 ± 표본 표준편차다. 편향은 보간점 중 전선 띠를 제외한 액막 안에서 예측 − FVM, 폭은 7초 단면에서 정점 하류 80%에서 20%까지의 거리다.

Data는 관측값, PDE는 지배방정식, IC는 초기조건, BC는 경계조건과의 오차다. 강형은 각 점에서 방정식을, 적분형은 작은 시공간 상자에서 질량 보존을 검사한다. 예를 들어 λ=0.1이면 PDE 손실에만 0.1을 곱한다.

| 학습에 쓴 항 | PDE 형식 | 가중치 λ | 보간 (%) | 외삽 (%) | 내부 편향 (mm) | 폭 (mm) |
|---|---|---:|---:|---:|---:|---:|
| Data + IC + BC | 없음 | 0 | 20.96 ± 1.25 | 47.37 ± 0.55 | -0.088 ± 0.042 | 6.81 ± 0.22 |
| Data + PDE + IC + BC | 강형 | 0.1 | 19.52 ± 1.65 | 39.97 ± 3.41 | -0.118 ± 0.026 | 7.33 ± 0.43 |
| Data + PDE + IC + BC | 강형 | 0.25 | 20.10 ± 1.24 | 38.51 ± 2.32 | -0.140 ± 0.029 | 8.05 ± 0.55 |
| Data + PDE + IC + BC | 강형 | 0.5 | 21.02 ± 1.18 | 36.73 ± 1.47 | -0.158 ± 0.025 | 8.65 ± 0.73 |
| Data + PDE + IC + BC | 강형 | 1 | 22.05 ± 0.98 | 32.74 ± 2.03 | -0.183 ± 0.029 | 9.43 ± 0.94 |
| Data + PDE + IC + BC | 적분형 | 0.1 | 20.25 ± 1.64 | 43.05 ± 3.21 | -0.115 ± 0.035 | 6.97 ± 0.12 |
| Data + PDE + IC + BC | 적분형 | 0.25 | 21.76 ± 0.27 | 45.85 ± 2.08 | -0.145 ± 0.019 | 8.32 ± 0.67 |
| Data + PDE + IC + BC | 적분형 | 0.5 | 23.80 ± 0.81 | 44.10 ± 4.66 | -0.187 ± 0.029 | 9.93 ± 1.19 |
| Data + PDE + IC + BC | 적분형 | 1 | 26.22 ± 1.98 | 42.70 ± 3.36 | -0.234 ± 0.031 | 12.06 ± 1.58 |

같은 λ·시드의 12쌍 모두 적분형의 보간·외삽 오차가 컸다. λ=0.1에서는 적분형의 폭이 0.36 mm 좁았지만 한 셀(2.08 mm)보다 작은 차이다. λ=0의 후반 90개 시점에서 두 잔차의 하강 방향 모두 내부 두께를 낮췄다. 강형 λ=0.1→1의 외삽 오차 제곱 감소 중 74%는 마른 외부에서 나왔고 여전히 외부 48%가 음수였다. 2차 미분만으로 번짐을 설명하기 어렵다. 고주파 학습 부진과 관측·물리 제약의 경쟁이 함께 관찰됐다.

## 적응 가중치와 국소 질량 보존

기존 39건을 보존하고 고정 가중치 Data + PDE + IC + BC의 잔차만 바꾼 세 건을 더했다. 10%의 5,600점, 30,000회, 시드 17·29·43이다. 초기화, 데이터 배치와 IC·BC 추출 규칙, 무차원 계수, 가중치 1과 학습률 일정을 유지했다. 4×4셀 × 0.25초 상자 21개, 6면, 면마다 2×2 가우스 구적을 써서 504개 좌표의 평가 수를 맞췄다. 공간 2차 미분을 생략할 수 있지만 독립적인 잔차는 21개다. 이전 5,000회 적분형과 파일을 공유하지 않는다.

| 10% 방법 | 보간 (%) | 외삽 (%) | 7초 전선 폭 (mm) | 최대 총량 편차 (%) |
|---|---:|---:|---:|---:|
| 고정 강형 | 22.05 ± 0.98 | 32.74 ± 2.03 | 9.43 | 7.32 |
| 적응 가중치 | 22.27 ± 0.49 | 32.84 ± 1.08 | 9.85 | 21.99 |
| 적분형 | 26.22 ± 1.98 | 42.70 ± 3.36 | 12.06 | 8.30 |

전선 폭은 하류 80→20% 구간이다. 고정 강형 대비 적분형의 통제된 CPU 갱신 비용은 약 39% 줄었으나 전선 폭과 독립 평가 국소 수지는 악화됐다. 21개 상자의 기울기 방향은 504개 독립점보다 배치 간 변동이 컸다. 미분 차수, 상자 평균, 독립 표본 수의 영향을 분리하려면 추가 대조가 필요하다.

## 재현 방법

뷰어에는 60개 실험의 대표 단계 8개씩을 담았다. 최종 예측은 0.05초, 중간 단계는 0.25초 간격이다. 저장된 지도의 압축과 오차 계산을 분리했다. 웹에서 제공하는 결과는 바로 열 수 있다. 아래는 새 환경에서 원본 체크포인트와 분석 자료까지 다시 만드는 절차다. 저장소 루트에서 실행하며, 학습 결과는 `artifacts/hw2_005/`에 생성된다.

### 1. 기준해와 기본 실험

저장소 루트에서 실행한다. 기준 환경은 Python 3.12.4, CPU용 PyTorch 2.5.1, 한 프로세스당 한 스레드다. 새 환경에서만 의존성을 설치한다. 그림은 맑은 고딕 등 한국어 글꼴을 쓴다.

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r hw2/requirements.txt
```

새 프로젝트에서만 `python hw2/design.py`로 공통 기준해와 분할을 생성한다. 아래 명령은 완료된 실험을 검사하여 재사용한다. 중단된 30,000회 실험은 옵티마이저 상태가 없으므로 기존 파일에 이어 쓰지 않는다. 필요한 경우 원본을 별도로 보관한 새 작업 경로에서 해당 조건을 처음부터 실행한다.

```powershell
python hw2/physics_loss.py
python hw2/study30.py manifest
python hw2/study30.py fit
python hw2/study30.py restore
python hw2/adapt30.py register
python hw2/adapt30.py fit
python hw2/adapt30.py audit
python hw2/audit30.py --strict
python hw2/study_metrics.py
python hw2/c30grad.py
python hw2/c30grad.py --group improved
python hw2/c30measure.py
python hw2/c30bench.py
python hw2/c30bench.py --update
python hw2/c30bench.py --update --repeat
python hw2/c30plots.py
python hw2/study_figures.py
python hw2/coverage30.py
python hw2/remedy30.py
```

### 2. 적분형 세 모델 추가

```powershell
python hw2/integral30.py prepare
python hw2/integral30.py fit
python hw2/integral_audit.py
python hw2/integral_eval.py
python hw2/integral_cost.py
python hw2/integral_cost.py --repeat
python hw2/integral_local.py
python hw2/integral_noise.py
python hw2/integral_figures.py
```

### 3. 가중치 실험과 뷰어 생성

```powershell
python hw2/weight30.py prepare
python hw2/weight30.py fit --kind strong
python hw2/weight30.py fit --kind box
python hw2/weight_audit.py --strict
python hw2/weight_eval.py
python hw2/weight_local.py
python hw2/weight_direction.py
python hw2/weight_grads.py
python hw2/weight_grad_plots.py
python hw2/weight_plots.py
python hw2/export_viewer.py
```

### 4. 브라우저 확인

Chrome과 Node.js에서 Playwright를 사용한다. 영상 생성 방법은 위의 대표 비교 영상 절을 참고한다.

```powershell
node tests/hw2_viewer.cjs --weights
node tests/hw2_movies.cjs
```

AI 활용 · OpenAI Codex가 코드 작성, 실험 분석, 검산, 시각화와 문서 편집을 도왔다.
