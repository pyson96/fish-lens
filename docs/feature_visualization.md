# DINOv2 내부 feature 시각화 (`explain_features.py`)

고정된 DINOv2 ViT-S/14 백본 **안의 feature 하나**가 어떤 이미지 패턴에 반응하는지 보는 분석 스크립트입니다. 방법, 실행법, 검증 결과, 실제 결과에서 본 것, 해석할 때 주의할 점을 정리했습니다.

- 기준: 2026-12-09 실행 결과 (`output/feature_patterns/`, 분석 이미지 23,747장, 215종)
- 작성일: 2026-12-09
- 2차 개선(SmoothGrad, Feature Mask Optimization, internal feature occlusion, Activation Maximization 확장)은 2026-12-10에 더했고 [14절](#v2)에 있습니다. 1~13절은 1차 버전의 기록 그대로입니다.
- 3차 개선(guided projection: ResNet의 Guided Backprop처럼 선명한 그림, `--pick`)은 2026-12-16에 더했고 [15절](#v3)에 있습니다.
- 모델 구조는 [model_architecture.md](model_architecture.md), 다른 스크립트는 [scripts.md](scripts.md)를 참고하세요.
- 이 문서의 수치는 모두 위 실행에서 실제로 나온 값입니다. 각 실행의 인자·시간·검사 결과는 `output/feature_patterns/config.json`의 `runs`에 남아 있습니다.

## 1. 요약

| | `explain_classes.py` (기존, 그대로 유지) | `explain_features.py` (신규) |
|---|---|---|
| 설명 대상 | **어종 점수** 하나 | **백본 내부 유닛** 하나 (token feature 또는 MLP neuron) |
| 이미지를 고르는 기준 | 그 어종의 점수 | 그 유닛의 activation (어종과 무관) |
| 방법 | 패치를 가렸을 때의 log-odds 변화(occlusion) | activation map, Top-K 이미지, 입력 gradient, Activation Maximization, feature ablation |
| 출력 | `output/class_patterns/` | `output/feature_patterns/` |

백본 가중치는 건드리지 않습니다. 학습·미세조정은 없고, 모델은 `backbones.load_backbone`으로, 입력은 `fish_crop.classifier_input`으로 기존 분류기와 똑같이 만듭니다. `explain_classes.py`에서는 `log_odds`, `pick`, `korean_names` 세 함수만 가져다 쓰며 파일은 수정하지 않았습니다.

분석은 세 단계로 나뉩니다.

| 단계 | 내용 | 옵션 | 기본 대상 |
|---|---|---|---|
| 1 | 12개 Block의 token feature: activation map, Top-K 이미지, 입력 gradient, HTML 보고서 | `--mode token`, `--diverse`, `--gradient` | 모든 feature (gradient는 지정한 feature만) |
| 2 | MLP hidden neuron, Activation Maximization | `--mode mlp`, `--maximize` | 모든 neuron (Activation Maximization은 지정한 것만) |
| 3 | feature ablation (Block 안에서 feature를 바꾸고 이후를 모두 다시 계산) | `--ablation` | 지정한 feature만 |

## 2. Zeiler & Fergus(2014)의 DeconvNet과 무엇이 다른가

Zeiler & Fergus, *Visualizing and Understanding Convolutional Networks* (ECCV 2014)는 CNN feature map의 activation 하나를 **DeconvNet**으로 픽셀 공간에 되돌려 그렸습니다. max-pooling이 기억해 둔 위치(switch)로 unpooling하고, ReLU를 거치고, 학습된 필터를 뒤집어(transposed) 적용하는 과정을 층마다 반복합니다.

ViT에는 pooling switch도, 뒤집어 적용할 convolution 필터도 없습니다. Block마다 self-attention이 모든 토큰을 섞고, 비선형은 GELU와 LayerNorm입니다. 그래서 이 스크립트는 DeconvNet을 흉내 내지 않고, **논문이 던진 질문**(이 유닛은 무엇에 반응하는가, 어느 입력 영역 때문인가, 그 유닛이 결과에 필요한가)을 ViT에서 계산할 수 있는 양으로 답합니다.

| 논문 | 이 스크립트 | 같은 점 / 다른 점 |
|---|---|---|
| feature map의 top-9 activation | Top-K 이미지 + 패치 격자 위의 activation map | 같은 생각. 다만 ViT 토큰은 첫 Block의 attention부터 이미지 전체를 볼 수 있어, 패치를 잘라 보여 주지 않고 이미지 전체에 지도를 겹칩니다. |
| DeconvNet 투영 | activation 하나의 **입력 gradient** | DeconvNet이 아닙니다. 선택한 activation을 입력 픽셀로 미분한 국소 민감도입니다. CNN에서는 DeconvNet과 gradient가 ReLU를 거꾸로 지나는 규칙만 다르다고 알려져 있지만(Simonyan et al., 2014), 그 대응은 GELU·LayerNorm·attention에는 그대로 옮겨지지 않습니다. |
| (논문에 없음) | Activation Maximization | 입력을 최적화해 activation을 키웁니다. 정규화 조건에 따라 결과가 달라지는 합성 이미지입니다. |
| occlusion sensitivity | 클래스 수준은 `explain_classes.py`, 유닛 수준은 **feature ablation** | ablation은 입력이 아니라 네트워크 내부 값을 바꾸는 개입입니다. |

## 3. 확인한 모델 구조

스크립트는 차원을 코드에 적어 두지 않고 불러온 모델에서 읽은 뒤, 실제 forward pass의 텐서 모양과 맞는지 확인합니다(맞지 않으면 실행을 멈춥니다). 2026-12-09에 확인한 값입니다.

| 항목 | 값 | 확인 방법 |
|---|---|---|
| 모델 클래스 | `DinoVisionTransformer` (`torch.hub facebookresearch/dinov2`, `dinov2_vits14`) | `type(model)` |
| Block | 12개 (`model.blocks[0..11]`, `NestedTensorBlock`), `chunked_blocks = False` | `len(model.blocks)` |
| 입력 → 토큰 | 224×224, patch 14 → 16×16 = 256개 spatial token + CLS 1개 | `model.patch_size`, forward |
| register token | 0개 (있는 모델이면 자동으로 지도에서 제외) | `model.num_register_tokens` |
| Block 출력 | `[B, 257, 384]` | forward hook |
| MLP | `fc1: Linear(384→1536) → act: GELU → fc2: Linear(1536→384)` | 모듈 이름과 hook |
| MLP hidden (`mlp.act` 출력) | `[B, 257, 1536]` | forward hook |
| 분류기 embedding | `[B, 384]` (마지막 LayerNorm 뒤의 CLS) | `model(x)` |
| 토큰 순서 | index 0 = CLS, 1..256 = spatial (행 우선) | `get_intermediate_layers`와 값 비교, 패치 하나의 픽셀만 바꿔 움직이는 토큰 확인 |

분류는 `embedding → L2 정규화 → 선형 헤드(215 클래스)`입니다. 헤드는 `output/classifier/dinov2_vits14_crop/head.pt`를 그대로 씁니다.

## 4. feature를 읽는 위치와 번호 규칙

| 이름 | 위치 | 크기 | 설명 |
|---|---|---|---|
| **token feature** | `model.blocks[b]`의 출력 (residual stream) | 384 | `--norm none`(기본): 다음 Block으로 넘어가는 값 그대로(pre-norm). `--norm final`: 모델의 마지막 LayerNorm을 적용한 값(`get_intermediate_layers(norm=True)`와 같음). |
| **MLP neuron** | `model.blocks[b].mlp.act`의 출력 | 1536 | GELU 뒤, 두 번째 Linear(`fc2`) 앞. |

- activation map과 순위에는 **spatial token 256개만** 씁니다. CLS 값은 따로 기록합니다(`cls`).
- 이미지 한 장의 점수는 **256개 패치 중 최댓값**입니다. Top-K는 이 점수로 정합니다.
- 값은 모델 자신의 모듈에 건 forward hook으로 읽습니다. 지정한 Block까지만 계산하고 멈춥니다(뒤 Block은 그 값을 바꿀 수 없으므로).

번호 규칙은 한 가지로 고정했습니다.

| 대상 | 규칙 | 예 |
|---|---|---|
| Block (`--blocks`, 폴더, 보고서) | **1부터** | Block 1 = `model.blocks[0]`, Block 12 = 마지막 |
| feature / neuron (`--features`, 파일 이름) | **0부터** (텐서 index 그대로) | token 0..383, MLP 0..1535 |
| 패치 (`--patch 행,열`, 보고서의 `r c`) | **0부터**, 행 0 = 위, 열 0 = 왼쪽 | token = 행×16 + 열, 픽셀 = `[14·행, 14·행+14) × [14·열, 14·열+14)` |

## 5. 분석 방법

### 5.1 activation map

feature 값을 16×16 패치 격자에 그대로 놓고 입력 이미지 위에 겹칩니다. 보간하지 않으므로 칸 하나가 패치 하나입니다.

- `act +`(주황)와 `act −`(파랑)를 따로 그립니다. MLP neuron은 GELU 뒤라 −0.17 아래로 내려가지 않으므로 `act +`만 그립니다.
- 색 농도는 **패널 하나 안에서 같은 척도**입니다(패널 제목의 `color scale`, 그 패널 이미지들의 |activation| 최댓값). 이미지마다 따로 정규화하지 않습니다.
- 원본 지도는 `.npz`의 `maps`(`[K, 16, 16]`, float32)에 저장합니다.

### 5.2 Top-K 이미지

| 방식 | 옵션 | 내용 |
|---|---|---|
| 순수 순위 | (기본) | 점수가 높은 이미지 K장. 어종·영상과 무관합니다. |
| 그룹 분산 | `--diverse` | 촬영 그룹(영상, iNat 관찰 등 `samples.csv`의 `group`)마다 가장 높은 1장만 남기고 그중 상위 K장. `explain_classes.pick()`과 같은 결과입니다(self test로 확인). |

순수 순위는 같은 영상의 거의 같은 프레임으로 채워질 수 있습니다([10.3절](#103-한-영상이-top-9를-채우는-경우) 참고). 그럴 때 그룹 분산으로 다시 봅니다.

전체 이미지를 한 번만 통과시키면서 12개 Block의 순위를 동시에 구합니다(GPU에서 feature별 running top-K). 순위는 Block별로 `cache/`에 저장되어 다음 실행에서 다시 계산하지 않습니다.

### 5.3 입력 gradient (`--gradient`)

Top-K 이미지 각각에서 **activation 하나**(feature f, 패치 p)를 입력 픽셀로 미분합니다. 목표는 내부 activation이며 클래스 점수가 아닙니다.

- 패치 p는 기본으로 그 이미지에서 activation이 최대인 패치이고, `--patch 행,열`로 직접 지정할 수 있습니다.
- `torch.no_grad()` / `torch.inference_mode()` 안에서는 실행을 거부합니다. gradient는 입력에만 붙고 파라미터는 계속 고정입니다.
- 패널에 추가되는 행(`--grad-views`로 고를 수 있음):

| 행 | 내용 |
|---|---|
| `grad` | 부호 있는 RGB gradient (회색 = 0) |
| `\|grad\|` | 채널 절댓값의 합 (검정→빨강→노랑→흰색) |
| `grad x in` | gradient × (입력 − letterbox 평균색), 주황 = 양, 파랑 = 음 |
| `grad +` / `grad -` | 양·음 부분만 |

- 보기 좋게 하려고 **이미지마다** 99.9 백분위수로 밝기를 맞춥니다. 그래서 밝기는 한 이미지 안의 위치끼리만 비교할 수 있습니다. 정규화하지 않은 gradient는 `.npz`의 `grad`(`[K, 3, 224, 224]`)에 그대로 있습니다.
- gradient의 L1 합 중 목표 패치 안, 주변 3×3 패치 안에 들어 있는 비율을 함께 기록합니다(`grad_in_patch`, `grad_in_3x3`).

### 5.4 Activation Maximization (`--maximize`)

모델은 고정하고 **입력 이미지**를 최적화해 activation을 키웁니다.

- 이미지 = `sigmoid(z)`, Adam으로 `z`를 갱신합니다.
- 손실 = `−목적값 / (분석 집합 표준편차) + tv·(total variation) + l2·mean((이미지 − 0.5)²)`
- 목적값은 token feature에서는 activation 그대로입니다. **MLP neuron에서는 GELU의 입력**(같은 neuron의 GELU 직전 값)을 씁니다. GELU는 입력 −0.75에서 최솟값 −0.17을 갖고, 그보다 왼쪽에서는 입력이 커질수록 출력이 줄어듭니다. 그래서 출력을 직접 올리려 하면, 꺼진 상태(입력이 −0.75보다 작음)에서 시작한 neuron은 입력이 더 작아지는 쪽으로 밀려 출력 −0.00에서 끝나고 영영 켜지지 않습니다. 입력을 올리면 이 함정이 없고, −0.75 위에서는 입력이 커지면 출력도 커집니다. 보고하는 값과 곡선은 항상 실제 activation(GELU 뒤)입니다. `--am-raw`를 주면 출력을 직접 올립니다(비교용, [10.5절](#105-activation-maximization)).
- 매 step 이미지를 무작위로 몇 픽셀 밀고(`--am-jitter`), 몇 step마다 `z`를 Gaussian blur합니다(`--am-blur`). 고주파 잡음만으로 activation을 올리는 해를 억제합니다. 앞쪽 Block의 유닛은 이 blur 때문에 켜지지 않을 수 있습니다. 그때는 `--am-blur 0`을 씁니다([10.5절](#105-activation-maximization)).
- 목표: 모든 패치의 평균(`--am-target mean`) 또는 패치 하나(`--am-target patch`).
- 시작: 무작위 노이즈(`--am-init noise`) 또는 Top-K 이미지(`--am-init image`). `--am-runs`개의 서로 다른 시작으로 따로 실행합니다.
- 저장: 최종 이미지(무손실 PNG), 중간 과정 6장, iteration별 activation 곡선, 시작·최종 activation(JSON). 곡선에는 실제 이미지에서 나온 최고값을 기준선으로 함께 그립니다.

### 5.5 feature ablation (`--ablation`)

읽는 위치에 건 hook이 그 지점의 출력을 바꿔서 돌려주고, **그 Block의 남은 연산과 이후 모든 Block, 마지막 LayerNorm, 헤드는 모델의 평소 forward로 다시 계산**됩니다.

| 축 | 값 |
|---|---|
| 바꾸는 토큰 | `patch`(spatial 256개), `cls`(CLS), `all`(둘 다) |
| 넣는 값 | `zero`(0), `mean`(분석 집합에서 그 feature의 평균. patch와 CLS 각각의 평균) |
| 이미지 | 그 feature의 Top-K 이미지, 그리고 무작위 이미지 `--ablate-sample`장(기본 64) |
| 비교 기준 | 같은 Block의 **무작위 feature** `--ablate-random`개(기본 20)를 같은 방식으로 바꾼 결과 |

- 측정값은 그 이미지 정답 어종의 **log-odds 하락**(바꾸기 전 − 후, `explain_classes.log_odds`)과 예측 어종이 바뀐 이미지 수입니다.
- `rand_mean`은 무작위 feature들의 평균 하락, `rand_ge`는 무작위 feature 중 하락이 선택한 feature 이상인 비율입니다.
- `--ablate-joint`: `--features`로 지정한 feature(2개 이상)를 한꺼번에 바꾸고, 같은 개수의 무작위 집합과 비교합니다. 무작위 이미지(`--ablate-sample`)에서 측정합니다.
- 실험이 끝나면 hook을 지우고, 같은 이미지의 logit이 실험 전과 같은지 다시 확인합니다.
- 마지막 Block에서는 patch 토큰을 바꿔도 CLS로 전달될 경로가 없어 하락이 0입니다(self test의 검사 항목).
- `--norm final`의 token feature는 ablation하지 않습니다. 중간 Block에 마지막 LayerNorm을 적용한 값은 forward 계산에 쓰이는 변수가 아니기 때문입니다.

## 6. 실행 방법

모든 명령은 프로젝트 폴더에서 `venv\Scripts\python.exe explain_features.py ...`로 실행합니다. `--help`에 전체 옵션이 있습니다.

```
# 1단계: token feature
python explain_features.py --blocks all --mode token                 # 12 Block × 384 feature 전체 패널
python explain_features.py --blocks 8 --mode token --top-k 9         # Block 8만
python explain_features.py --blocks 8 --features 123 --diverse       # 그룹 분산 Top-K
python explain_features.py --blocks 8 --features 123 --gradient      # 입력 gradient (최대 패치)
python explain_features.py --blocks 8 --features 123 --gradient --patch 8,8   # 패치 직접 지정
python explain_features.py --blocks 8 --features 0-31 --norm final   # 마지막 LayerNorm을 적용한 token feature

# 2단계: MLP neuron, Activation Maximization
python explain_features.py --blocks 8 --mode mlp                     # Block 8의 neuron 1536개
python explain_features.py --blocks 8 --mode mlp --features 123 --maximize
python explain_features.py --blocks 8 --features 123 --maximize --am-target patch --am-init image

# 3단계: feature ablation
python explain_features.py --blocks 8 --features 123 --ablation
python explain_features.py --blocks 8 --features 5 123 200 --ablation --ablate-joint
python explain_features.py --blocks 4 8 12 --ablation --allow-all --ablate-sample 0 --ablate-random 10   # 전수 스크린

# 그 밖
python explain_features.py --selftest                                # 작은 부분집합으로 검증 (32초)
python explain_features.py --report-only                             # 기존 결과로 index.html / summary.csv만 다시 생성
python explain_features.py --out output/feature_patterns/val --split val --blocks 8 --features 123 --ablation
```

주요 옵션입니다.

| 옵션 | 기본 | 설명 |
|---|---|---|
| `--blocks` | `all` | Block 번호(1부터). `3-6` 같은 범위 가능 |
| `--mode` | `token` | `token`, `mlp`, `both` |
| `--features` | 전체 | feature·neuron index(0부터). `0-31` 같은 범위 가능 |
| `--top-k` | 9 | 패널의 이미지 수 |
| `--diverse` (`--group-diverse`) | 끔 | 그룹 분산 Top-K |
| `--norm` | `none` | token feature를 `none`(pre-norm) 또는 `final`(마지막 LayerNorm 뒤)로 |
| `--split` | `all` | `all` = `samples.csv` 전체 + 배포 헤드, `val` = fold 0의 iNat 검증 사진 + 그 사진 없이 다시 맞춘 헤드, `train` = 나머지 |
| `--source` | 전체 | `inat`, `coex`, `web` 중 선택 |
| `--max-images` | 0 (전체) | 무작위 부분집합 크기 |
| `--batch`, `--device`, `--seed` | 128, auto, 42 | |
| `--out` | `output/feature_patterns` | 출력 폴더. **이미지 집합이 다르면 다른 폴더**를 써야 합니다(같은 폴더면 실행을 거부) |
| `--resume` | 끔 | 중단된 순위 계산을 이어서 하고, 이미 끝난 feature는 건너뜀 |
| `--fresh` | 끔 | 저장된 순위를 무시하고 다시 계산 |
| `--allow-all` | 끔 | `--features` 없이 gradient / Activation Maximization / ablation을 모든 feature에 실행 |
| `--patch` | 최대 패치 | gradient와 `--am-target patch`의 목표 패치 `행,열` |
| `--grad-views` | `all` | 패널에 그릴 gradient 행: `signed`, `abs`, `gxi`, `pos`, `neg` |
| `--am-target`, `--am-init` | `mean`, `noise` | 목표(`mean` / `patch`), 시작(`noise` / `image`) |
| `--ablate-random`, `--ablate-sample`, `--ablate-joint` | 20, 64, 끔 | 무작위 feature 수, 무작위 이미지 수, 여러 feature 동시 ablation |
| `--save-every` | 60 | 순위 계산 중 중단 지점을 저장하는 간격(초) |
| `--am-steps`, `--am-lr`, `--am-runs` | 256, 0.05, 3 | Activation Maximization 반복 수, 학습률, 시작 개수 |
| `--am-tv`, `--am-l2`, `--am-blur`, `--am-jitter` | 1.0, 0.1, 0.5, 8 | 정규화 세기 |
| `--am-noise`, `--am-blur-every` | 0.3, 4 | 시작 노이즈의 크기, blur 간격(step) |
| `--am-raw` | 끔 | MLP neuron에서 GELU 입력 대신 출력을 직접 올림 ([5.4절](#54-activation-maximization---maximize)) |

비용이 큰 분석(gradient, Activation Maximization, ablation)은 `--features`로 지정한 feature에만 실행됩니다. 지정 없이 켜면 실행을 거부하고, `--allow-all`을 주어야 전체에 실행합니다.

나중 실행은 앞 실행의 결과를 지우지 않습니다. 예를 들어 `--gradient`로 만든 패널에 `--ablation`만 다시 실행하면 gradient 행은 그대로 남습니다. `index.html`과 `summary.csv`는 실행할 때마다 폴더 안의 모든 결과로 다시 만듭니다.

## 7. 출력

```
output/feature_patterns/
├── index.html                       보고서 (검색·필터·정렬, 한 쪽에 20개, 이미지는 보일 때 불러옴)
├── summary.csv                      feature 하나당 한 줄
├── config.json                      구조, 번호 규칙, 실행 기록(인자, 시간, 검사 결과)
├── block_01 … block_12/
│   ├── token_features/f0123_pure.jpg      패널
│   │                  f0123_pure.json     수치 (이미지별 최대·평균·CLS·패치, gradient·ablation 요약)
│   │                  f0123_pure.npz      원본 배열 (maps, cls, rows, grad, grad_patch)
│   │                  f0123_pure_grad.jpg gradient 행만 224px 원본 크기로
│   └── mlp_neurons/n0123_pure.{jpg,json,npz}
├── activation_maximization/         b08_token_0123_mean_noise_{final.png, steps.jpg, curve.png} + .json
├── feature_ablation/                b08_token_0123_pure.csv (이미지 × 범위 × 교체값), joint_*.{csv,json}
├── cache/                           Block별 순위(rank_*.npz), 중단 지점, val용 헤드
├── val/                             `--out`으로 따로 준 폴더의 예 (검증 split, 같은 구조)
└── selftest/                        self test가 만든 결과와 selftest.json
```

파일 이름의 `_pure` / `_diverse`는 Top-K 방식, `_ln`은 `--norm final`입니다.

`summary.csv`의 주요 열입니다.

| 열 | 내용 |
|---|---|
| `block`, `kind`, `norm`, `index`, `select` | 어느 feature의 어느 패널인지 |
| `max_activation`, `mean_top_max`, `mean_top_mean` | top-1의 최댓값, Top-K 최댓값의 평균, Top-K 지도 평균의 평균 |
| `dataset_mean`, `dataset_std`, `z_max` | 분석 집합 전체(모든 이미지의 모든 패치)의 평균·표준편차, `(max − 평균) / 표준편차` |
| `n_species`, `n_groups`, `top_species`, `species` | Top-K 이미지의 어종 수, 그룹 수, 어종 목록 |
| `grad_in_patch`, `grad_in_3x3` | gradient L1 중 목표 패치 / 주변 3×3 패치 안의 비율 (Top-K 평균) |
| `am_<target>_<init>_initial`, `_final` | Activation Maximization 시작·최종 activation |
| `abl_top_<범위>_<교체값>_drop`, `_rand`, `_rand_std`, `_pred_changed` | Top-K 이미지에서의 log-odds 하락, 무작위 feature 평균·표준편차, 예측이 바뀐 이미지 수 |
| `abl_sample_…` | 무작위 이미지에서의 같은 값 |

`index.html`에서는 종류(token/MLP), Block, 순위 방식, feature 번호(`123`, `10-40`), 어종(한글명·학명)으로 거르고, 최대 activation·표준화 최댓값·ablation 하락·어종 수·Activation Maximization 증가량으로 정렬할 수 있습니다.

패널에는 데이터셋 사진이 들어 있어 `output/feature_patterns/`는 `.gitignore`에 넣었습니다(`output/class_patterns/`와 같은 이유).

## 8. 검증 결과

`python explain_features.py --selftest`는 무작위 300장으로 아래 항목을 확인하고 `output/feature_patterns/selftest/selftest.json`에 기록합니다. 2026-12-09 최종 코드로 실행해 **26개 항목 모두 통과**했습니다(32초).

| 확인한 것 | 결과 |
|---|---|
| 텐서 모양이 모델 속성과 일치 | Block 출력 `[2, 257, 384]`, MLP hidden `[2, 257, 1536]`, embedding `[2, 384]`, 12 Block, 격자 16×16 |
| spatial token이 `get_intermediate_layers`와 같음 (CLS 제외), 12개 Block 모두 | 앞의 토큰 1개 제외, spatial 256개 |
| 패치 번호와 픽셀 위치의 대응 | 패치 (행 3, 열 11)의 픽셀만 바꾸면 token 59(= 3×16 + 11)만 변함 |
| 패널의 지도 칸이 그 패치의 픽셀 위에 그려짐 | token 59 → 타일의 행 24..31, 열 88..95 |
| feature 값이 같은 batch의 다른 이미지에 영향받지 않음 | 최대 차이 1.8e-05 |
| 분류 결과가 학습 때의 cache(`views.npy` + `head.pt`)와 같음 | 256장 모두 같은 예측, logit 최대 차이 0.001 (cache가 float16) |
| running top-K = 전체 정렬 (합성 점수) | 일치 |
| running 그룹 분산 top-K = `explain_classes.pick()` (그룹이 batch 경계를 넘는 합성 데이터) | 일치 |
| 실제 순위 = 부분집합 전수 계산, 점수 내림차순 | 300장, 6개 지점에서 일치 |
| 실제 그룹 분산 top-9 = `pick()`, 서로 다른 9개 그룹 | 188개 그룹에서 일치 |
| activation map의 최댓값 = 순위에 기록된 점수 | 최대 차이 5.0e-06 |
| 중단 후 `--resume`한 순위 = 중단 없는 순위 | 일치 |
| 입력 이미지 캐시가 호출 사이에 비워져도 각 호출의 이미지가 디스크의 이미지와 같음 | 일치 |
| 입력 gradient: 유한, 0이 아님, 한 장씩 계산한 것과 같음 | 이미지별 L1 63.2, 48.3, 68.4, 123.7 |
| gradient가 같은 activation의 유한 차분과 일치 | 상대 오차 0.5% |
| `inference_mode` / `no_grad` 안에서는 gradient 분석을 거부 | 거부함 |
| gradient 출력에 NaN / Inf 없음 | 0개 |
| Activation Maximization이 activation을 0 위로 올림 (48 step, 꺼진 채 시작하는 MLP neuron 포함) | Block 6 token 123: −0.05 → 0.35, Block 12 token 123: 0.20 → 8.44, Block 6 MLP 123: −0.09 → 2.46, Block 12 MLP 123: −0.14 → 2.69 |
| ablation 뒤 추론이 원래대로 (hook 제거) | 8개 실험에서 logit 변화 0.0 |
| 중간 Block ablation = 이후 Block을 손으로 다시 계산한 값 | log-odds −13.581, −15.239, −12.216 → −13.492, −15.149, −12.254 (두 방법 일치) |
| 아무것도 바꾸지 않는 ablation은 출력을 그대로 둠 | 일치 |
| 마지막 Block: patch 토큰 ablation은 embedding에 닿지 않고 CLS ablation은 닿음 | patch 3.8e-06, CLS 0.148 |
| 모델 가중치 불변, gradient를 요구하는 파라미터 없음 | 가중치 해시 동일 |
| 모든 분석 뒤 같은 이미지의 embedding 변화 | 0.0 |
| HTML, CSV, 이미지 출력 생성 | 생성됨 |
| `explain_classes.py` 파일 해시 불변 | `11d3e2d8ae6a…` 그대로 |

전체 실행에서도 매번 같은 불변 조건을 확인합니다. 가중치 해시와 probe 이미지 16장의 embedding이 실행 전후로 같지 않으면 실행이 오류로 끝납니다. 2026-12-09의 기록된 실행 20개는 모두 가중치 불변, embedding 변화 0.0, gradient의 NaN/Inf 0개, 지도 최댓값과 순위 점수의 차이 7e-06 이하였습니다.

self test만으로는 잡히지 않고 전체 데이터 실행에서 드러나 고친 문제가 둘 있습니다.

- **입력 이미지 캐시**: 캐시가 한 호출 도중에 비워져 `KeyError`로 실행이 멈췄습니다(feature 22개를 처리한 뒤, 캐시가 256장을 넘는 순간). 호출 사이에만 비우도록 고치고 위 표의 캐시 검사를 추가했습니다.
- **MLP neuron의 Activation Maximization**: GELU 출력을 직접 올리는 방식이 꺼진 neuron을 켜지 못했습니다. GELU 입력을 올리도록 바꾸고 검사를 "0 위로 올라가야 통과"로 강화했습니다([10.5절](#105-activation-maximization)).

## 9. 실행 시간과 GPU 메모리

환경: NVIDIA GeForce RTX 3080 (10 GB), Intel i5-12400F (12 thread), Windows 11, PyTorch 2.14.1 + CUDA 12.6, batch 128. 분석 이미지는 23,747장입니다. GPU 메모리는 실행마다 `torch.cuda.max_memory_allocated()`로 잰 최대 할당량입니다. 모든 값은 `config.json`의 `runs`에 기록되어 있습니다.

| 실행 | 대상 | 전체 시간 | 내역 | GPU 최대 |
|---|---|---|---|---|
| `--blocks all --mode token` | 패널 4,608개 (12 Block × 384) | 172.6초 | 순위 44.7초 (약 530장/초), 지도 42.8초, 나머지는 모델 로딩과 패널 그리기·저장 | 733 MB |
| `--blocks 8 --mode mlp` (순위는 cache) | 패널 1,536개 | 46.7초 | 지도 19.9초 | 712 MB |
| `--blocks all --mode mlp --features 123 --gradient --maximize --ablation` | feature 12개 | 214.6초 | gradient 0.4초, Activation Maximization 45.1초 (feature당 3.8초), ablation 155.1초 (feature당 12.9초) | 1,223 MB |
| `--blocks 4 8 12 --ablation --allow-all --ablate-sample 0 --ablate-random 10` | feature 1,152개 | 1,162.3초 | ablation 1,044.7초 (feature당 0.9초) | 792 MB |
| `--split val … --gradient --ablation` | 1,208장, feature 2개 | 42.0초 | 순위 2.4초, 헤드 다시 맞추기 포함 | 836 MB |
| `--selftest` | 300장 | 32초 | | (기록하지 않음) |

- 순위 계산(1차 통과)의 속도는 주로 이미지 파일을 읽고 디코딩하는 데 묶여 있습니다. MLP 12개 Block(Block당 1,536개)의 순위도 한 번의 통과로 46초였습니다(진행 표시 기준).
- ablation의 비용은 forward 횟수입니다. 기본 설정은 feature 하나에 `(무작위 20 + 1) × (top 9 + 무작위 이미지 64) × 범위 3 × 교체값 2 = 9,198`번입니다. 전수 스크린은 `11 × 9 × 6 = 594`번으로 줄여서 실행했습니다.
- 전수 스크린의 1,162초 중 처음 약 4분은 같은 GPU에서 다른 검증 작업이 함께 돌았습니다. 단독으로 돌 때의 속도는 feature당 약 0.9초였습니다.
- 디스크: `output/feature_patterns/` 전체 1,124 MB (패널 6,167개의 jpg·json·npz, self test 32 MB, cache 17 MB, 검증 split 12 MB). `index.html` 6.0 MB, `summary.csv` 2.4 MB.

## 10. 실제 결과에서 본 것

2026-12-09에 실행한 결과입니다. 패널 6,167개(token 4,610개, MLP 1,557개) 중 gradient가 있는 것 35개, ablation이 있는 것 1,175개, Activation Maximization이 있는 것 35개입니다. feature 123은 미리 아무 이유 없이 고른 번호이고, 나머지 예시는 아래에 적은 기준으로 골랐습니다.

예시 파일은 모두 `output/feature_patterns/` 아래에 있습니다(저장소에는 올리지 않는 폴더).

### 10.1 Block별 token feature

순수 순위 top-9 패널 4,608개의 요약입니다.

| Block | 최대 activation 중앙값 | 분석 집합 표준편차 중앙값 | top-9의 어종 수 평균 | top-9의 그룹 수 평균 | top-9가 3개 이하 그룹에서 나온 feature | top-9의 최대 패치가 모두 2×2 안에 있는 feature |
|---|---|---|---|---|---|---|
| 1 | 0.46 | 0.03 | 5.9 | 6.2 | 26 | 3 |
| 2 | 0.23 | 0.02 | 7.1 | 7.3 | 4 | 2 |
| 3 | 0.15 | 0.02 | 7.6 | 7.9 | 3 | 2 |
| 4 | 0.14 | 0.02 | 7.8 | 8.1 | 3 | 3 |
| 5 | 0.15 | 0.03 | 7.8 | 8.1 | 2 | 2 |
| 6 | 0.23 | 0.05 | 7.4 | 7.9 | 13 | 13 |
| 7 | 0.30 | 0.06 | 7.6 | 7.9 | 4 | 8 |
| 8 | 0.46 | 0.09 | 7.4 | 7.8 | 4 | 6 |
| 9 | 0.69 | 0.13 | 7.0 | 7.5 | 10 | 4 |
| 10 | 1.05 | 0.20 | 6.7 | 7.4 | 11 | 4 |
| 11 | 1.60 | 0.29 | 6.8 | 7.4 | 11 | 4 |
| 12 | 4.32 | 0.81 | 6.0 | 6.9 | 32 | 1 |

- 값의 크기는 Block 4 부근에서 가장 작고 뒤로 갈수록 커집니다. Block끼리 activation 크기를 직접 비교하면 안 되고, 표준화 최댓값(`z_max`)이나 같은 Block 안의 순위로 봐야 합니다.
- 대부분의 feature는 top-9가 7~8개 어종에 걸쳐 있습니다. 좌표 하나가 한 어종에 대응하는 경우는 드뭅니다. Block 12에서 어종 수가 가장 적지만(평균 6.0) 그래도 한 종만 나오는 feature는 384개 중 8개입니다.

### 10.2 이미지 내용이 아니라 위치에 묶인 feature

- **Block 1 token feature 5** (`block_01/token_features/f0005_pure.jpg`): 9장 모두에서 같은 열에 세로 띠가 나타납니다(열 2~3·10~11이 양, 열 5~6·14~15가 음). top-9의 점수가 0.0978~0.0997로 거의 같아, 순위가 사실상 이미지 내용과 무관합니다.
- **Block 7·8 token feature 278** (`block_08/token_features/f0278_pure.jpg`): top-9의 최대 패치가 Block 8에서는 모두 (행 15, 열 9), Block 7에서는 모두 (행 0, 열 9)입니다. 9장 모두 letterbox의 평균색 띠 안입니다. Block 8에서 분석 집합 평균이 0.675(표준편차 0.26)로, 값의 대부분이 상수 성분입니다.
- 위 표의 마지막 열처럼, top-9의 최대 패치가 한자리에 모이는 feature는 Block 6(13개)과 7(8개)에 가장 많습니다.
- **Block 1 MLP neuron 123** (`block_01/mlp_neurons/n0123_pure.jpg`): 9장 중 7장에서 사진의 위쪽 가장자리(위 letterbox 띠와의 경계, 또는 이미지 맨 윗줄)를 따라 켜집니다. 전처리(letterbox)가 만든 경계에 반응하는 사례입니다.

이런 feature는 "어떤 물고기 무늬에 반응하는가"의 답이 아닙니다. 패널을 볼 때 최대 패치(흰 네모)가 모든 이미지에서 같은 자리인지 먼저 확인하는 것이 좋습니다.

### 10.3 한 영상이 top-9를 채우는 경우

- **Block 9 token feature 351**: 순수 순위는 9장 모두 훔볼트펭귄, 한 촬영 그룹입니다(`f0351_pure.jpg`). 그룹 분산으로 보면 9개 그룹이 9개 어종입니다(`f0351_diverse.jpg`, 훔볼트펭귄은 1장, 점수 0.76~0.60).
- **Block 8 MLP neuron 748**: 순수 순위는 초코칩불가사리 한 영상의 거의 같은 프레임 9장이고 최대 패치도 모두 (행 6, 열 8)입니다(`n0748_pure.jpg`). 그룹 분산으로는 9개 어종입니다(`n0748_diverse.jpg`).
- Block 8 MLP neuron 1,536개 중 순수 순위 top-9가 한 종뿐인 것은 9개였고(훔볼트펭귄, 작은발톱수달, 초코칩불가사리, 뱀목거북, 리트리 말미잘), 그룹 분산으로 다시 보면 어종 수가 9, 8, 6, 9, 7, 6, 5, 9, 8이 됩니다. 한 종이 여러 그룹에 걸쳐 남는 것은 neuron 1180(작은발톱수달 4개 그룹), 528(훔볼트펭귄 4개 그룹), 1346(작은발톱수달 3, 훔볼트펭귄 3) 정도입니다.

순수 순위에서 "한 어종 전용"으로 보이는 유닛의 대부분은 한 영상에 반응한 것이었습니다. 어종과 연결해 말하려면 그룹 분산 패널을 함께 봐야 합니다.

### 10.4 입력 gradient는 Block이 깊을수록 목표 패치 밖으로 퍼진다

feature 123의 top-9 이미지에서, gradient의 L1 합 중 목표 패치 안 / 주변 3×3 패치 안에 있는 비율입니다. 패치 하나는 이미지 면적의 0.39%, 3×3은 3.5%입니다.

| Block | token 123: 패치 안 | token 123: 3×3 안 | MLP 123: 패치 안 | MLP 123: 3×3 안 |
|---|---|---|---|---|
| 1 | 0.620 | 0.647 | 0.176 | 0.226 |
| 2 | 0.427 | 0.490 | 0.461 | 0.502 |
| 4 | 0.237 | 0.436 | 0.172 | 0.424 |
| 6 | 0.136 | 0.376 | 0.112 | 0.346 |
| 8 | 0.090 | 0.274 | 0.087 | 0.259 |
| 10 | 0.079 | 0.248 | 0.041 | 0.144 |
| 12 | 0.039 | 0.142 | 0.044 | 0.204 |

- token feature 123의 경우 Block 8에서는 gradient의 91%가 목표 패치 밖, 73%가 주변 3×3 밖에 있습니다. Block 12에서는 96%가 패치 밖입니다. "이 패치에서 activation이 높다"가 "이 패치의 픽셀 때문이다"로 이어지지 않는다는 것을 수치로 보여 줍니다.
- 예시: `block_08/token_features/f0123_pure.jpg`(gradient가 목표 패치 주변에 모임), `block_12/token_features/f0123_pure.jpg`(이미지 전체에 퍼지고, 최대 패치가 letterbox 띠나 모서리에 있는 이미지도 있음).
- gradient 그림은 잡음처럼 보이는 경우가 많습니다. 물체의 윤곽이 드러나는 그림은 아닙니다.

### 10.5 Activation Maximization

**token feature**: 무작위 노이즈에서 시작해 256 step 동안 모든 feature에서 activation이 올랐습니다. 다만 합성 이미지의 activation은 실제 이미지의 범위를 크게 벗어납니다.

| | 시작 | 최종 | 실제 이미지 기준값 (top-1 이미지의 패치 평균) |
|---|---|---|---|
| Block 1 token 123 | 0.012 | 0.038 | 0.013 |
| Block 4 token 123 | 0.032 | 0.134 | 0.005 |
| Block 8 token 123 | −0.022 | 0.790 | −0.006 |
| Block 12 token 123 | 0.326 | 10.87 | 0.848 |
| Block 12 token 120 | 1.03 | 11.03 | 2.34 |

Block 12에서는 실제 이미지의 5~13배입니다. 이 이미지는 "이 feature를 실제로 켜는 장면"이 아니라 "정규화 조건 안에서 값을 가장 크게 만드는 입력"입니다. 결과 그림은 Block 8에서는 반복되는 결 무늬(`activation_maximization/b08_token_0123_mean_noise_final.png`), Block 12에서는 굽은 선과 고리 모양의 더 큰 구조(`b12_token_0123_mean_noise_final.png`)였습니다. 서로 다른 시작 3개의 결과는 비슷한 종류의 무늬였습니다.

**MLP neuron과 GELU**: 처음 구현은 GELU 출력을 그대로 올렸는데(`--am-raw`와 같음), 꺼진 상태에서 시작한 neuron이 켜지지 않고 더 꺼지는 쪽으로 끝났습니다. neuron 123의 실측값입니다.

| Block | GELU 출력을 올림 (`--am-raw`) | GELU 입력을 올림 (기본) | 실제 이미지 최고값 (패치 최댓값) |
|---|---|---|---|
| 5 | −0.09 → −0.00 (양수 패치 0%) | −0.095 → 1.897 | 1.81 |
| 10 | −0.08 → −0.00 (0%) | −0.084 → 4.093 | 1.85 |
| 12 | −0.14 → −0.00 (0%) | −0.137 → 3.992 | 2.67 |
| 8 | −0.15 → 3.45 | −0.148 → 3.469 | 2.29 |

기본 방식(GELU 입력을 올림)으로는 Block 5~12에서 패치의 96~100%가 켜졌습니다. 저장된 PNG를 다시 모델에 넣으면 보고된 값이 그대로 나옵니다(차이 0.007 이내, 8비트 저장 때문).

**Block 1~4의 MLP neuron과 blur**: 기본 설정으로는 Block 1·3의 neuron 123이 켜지지 않았습니다(Block 1: −0.113 → −0.126, Block 3: −0.067 → −0.070, Block 4: −0.134 → 0.079). 원인은 주기적 Gaussian blur였습니다. Block 1 neuron 123은 실제 이미지(activation 4.7)에서 시작해도, 기본 blur에서는 4 step마다 값이 깎여 −0.15 안팎까지 떨어졌습니다. blur를 끄면(`--am-blur 0`) 올라갑니다.

| Block 1 MLP neuron 123 | 시작 | 최종 |
|---|---|---|
| 노이즈, 패치 평균, 기본 blur 0.5 | −0.113 | −0.126 |
| 노이즈, 패치 (8, 8), 기본 blur 0.5 | −0.134 | −0.100 |
| 실제 이미지, 최대 패치, 기본 blur 0.5 | 4.67 | −0.16, −0.12, −0.16 (시작 3개) |
| 실제 이미지, 최대 패치, `--am-blur 0` | 4.67 | 6.25 |
| 노이즈, 패치 평균, `--am-blur 0` | −0.113 | 0.844 |

앞쪽 Block의 유닛은 픽셀 단위의 날카로운 무늬에 반응하는데, 고주파를 누르는 정규화가 바로 그 무늬를 지웁니다. 앞쪽 Block에서는 `--am-blur 0`으로 실행하고, 결과가 고주파 잡음일 수 있다는 점을 감안해야 합니다. Block 3 neuron 123은 blur를 꺼도 패치 평균으로는 켜지지 않았고(−0.067 → −0.014), 패치 하나를 목표로 하면 0.364까지 올랐습니다(실제 이미지 최고값 1.54). 모든 패치에서 동시에 켤 수 없는 neuron에는 패치 평균 목표가 맞지 않습니다.

보고서의 Activation Maximization 그림에는 실행에 쓴 TV·blur 값이 함께 적혀 있습니다.

### 10.6 feature ablation

**무작위로 고른 feature 123**: 12개 Block 모두에서 token feature 123의 ablation 효과는 무작위 feature와 구별되지 않았습니다. top-9 이미지에서 log-odds 하락이 −0.07~+0.02, 무작위 이미지 64장에서는 ±0.01 이내였고 예측이 바뀐 이미지는 없었습니다. MLP neuron 123도 같았습니다(top-9에서 최대 +0.035, 무작위 이미지 64장에서 예측 변경 0건). activation이 높게 나오는 이미지가 있다는 것과 분류에 쓰인다는 것은 별개입니다.

**전수 스크린** (Block 4·8·12의 token feature 1,152개, 각 feature의 top-9 이미지, 무작위 feature 10개와 비교):

| Block | 하락 중앙값 (0으로) | 95 백분위 | 최대 (0으로) | 최대 (평균으로) | 0.5 넘는 feature (0으로 / 평균으로) | patch 토큰만: 최대 | CLS만: 최대 |
|---|---|---|---|---|---|---|---|
| 4 | 0.003 | 0.094 | 3.70 (278) | 0.49 (28) | 3 / 0 | 0.49 | 3.61 |
| 8 | 0.009 | 0.146 | 5.62 (278) | 0.82 (286) | 5 / 3 | 0.79 | 4.87 |
| 12 | 0.025 | 0.128 | 0.43 (120) | 0.40 (120) | 0 / 0 | 0.000 | 0.43 |

- **대부분의 좌표는 하나를 바꿔도 거의 변화가 없습니다.** 그 feature가 가장 높은 9장에서조차 하락 중앙값이 0.03 이하입니다.
- **0으로 바꾸는 것과 평균으로 바꾸는 것이 전혀 다른 답을 줄 수 있습니다.** token feature 278은 Block 8에서 0으로 바꾸면 5.62 떨어지고 9장 중 4장의 예측이 바뀌지만, 평균으로 바꾸면 0.007입니다. 무작위 이미지 64장에서도 CLS를 0으로 바꾸면 3.97 하락·18장 예측 변경, 평균으로 바꾸면 0.001입니다. 10.2절에서 본 것처럼 이 좌표는 상수 성분이 큽니다. 0은 모델이 본 적 없는 값이고, 그 좌표가 이미지마다 다른 정보를 싣고 있다는 뜻이 아닙니다. 중요도를 말할 때는 평균 교체 결과를 함께 봐야 합니다.
- **평균으로 바꿔도 효과가 남는 좌표가 소수 있습니다.** Block 8 token feature 68은 무작위 이미지 64장에서 평균 교체로 0.70 하락(3장 예측 변경)했고, 무작위 feature 20개는 0.015 ± 0.032였습니다.
- **평균이 몇 장에 좌우되기도 합니다.** Block 8 token feature 130의 top-9 평균 하락 0.79는 9장 중 2장(둘 다 옐로우탱, 2.70과 3.29)에서 나왔고 나머지 7장은 −0.39~+1.00입니다(`block_08/token_features/f0130_pure.jpg`). 무작위 이미지에서는 0.26입니다.
- **높게 켜지는 이미지에서만 효과가 있는 좌표도 있습니다.** Block 12 token feature 120은 top-9가 모두 제패니즈 씨네틀(2개 그룹)이고 9장 모두에서 CLS 교체로 0.37~0.51 하락했지만, 무작위 이미지 64장에서는 0.007로 무작위 feature(0.008)와 같았습니다(`block_12/token_features/f0120_pure.jpg`).
- **마지막 Block의 patch 토큰 경유 하락은 정확히 0입니다.** 분류 embedding은 CLS뿐이고, Block 12 뒤에는 토큰을 섞는 attention이 없기 때문입니다.
- 같은 좌표 번호(278, 68, 181, 18)가 Block 4와 8의 상위에 함께 나옵니다. residual stream의 좌표가 Block을 지나며 유지된다는 것과 맞는 관찰입니다.

**여러 feature 동시 ablation** (`--ablate-joint`, 무작위 이미지 64장, 같은 개수의 무작위 집합 20개와 비교):

| Block | feature | 0으로 (patch+CLS) | 예측 변경 | 평균으로 (patch+CLS) | 예측 변경 | 무작위 집합 (0으로) |
|---|---|---|---|---|---|---|
| 4 | 68, 181, 278 | 6.07 | 38/64 | 0.53 | 2/64 | 0.066 ± 0.134 |
| 8 | 68, 130, 278 | 5.96 | 40/64 | 0.97 | 3/64 | 0.041 ± 0.046 |
| 12 | 12, 120, 373 | 0.046 | 1/64 | 0.047 | 0/64 | 0.023 ± 0.014 |

Block 4·8의 큰 하락은 대부분 feature 278을 0으로 만든 효과이고, 평균 교체로는 0.5~1.0입니다. Block 12의 세 feature는 각자의 top 이미지에서만 효과가 있었으므로 무작위 이미지에서는 무작위 집합과 차이가 작습니다.

### 10.7 검증 split

`--split val`은 fold 0의 iNat 검증 사진 1,208장(312개 그룹, 96종)과, 그 사진 없이 다시 맞춘 헤드를 씁니다(`output/feature_patterns/val/`).

| | 전체 (23,747장, 배포 헤드) | 검증 (1,208장, 다시 맞춘 헤드) |
|---|---|---|
| Block 8 token 123: top-1 최댓값 | 0.431 | 0.376 |
| Block 8 token 123: top-9 하락 (0으로, patch+CLS) / 무작위 | +0.023 / +0.008 | +0.011 / +0.005 |
| Block 12 token 123: top-1 최댓값 | 5.17 | 4.37 |
| Block 12 token 123: top-9 하락 (CLS) / 무작위 | −0.004 / +0.016 | +0.119 / −0.002 |
| Block 12 token 123: 무작위 64장 하락 / 예측 변경 | +0.009 / 0건 | +0.009 / 2건 |

헤드가 보지 않은 사진에서도 feature 123의 결론은 같습니다(무작위 feature와 큰 차이 없음). 검증 사진은 정답 어종의 log-odds 자체가 낮아(top-9에서 −1.1~+3.9) 작은 변화로도 예측이 바뀔 수 있습니다. 이 비교는 feature 두 개에 대한 것이고, 일반화에 대한 근거로 쓰기에는 부족합니다.

### 10.8 켜지지 않는 MLP neuron

분석 집합 전체(23,747장 × 256 패치)에서 최댓값이 0.1을 넘지 않는 MLP neuron은 Block 4에 2개, Block 6에 1개, Block 9에 3개, Block 10에 1개, Block 12에 3개였습니다(Block당 1,536개 중). 그중 Block 4 neuron 1443, Block 9 neuron 606, Block 10 neuron 687은 한 번도 0을 넘지 않았습니다. 이런 neuron의 패널은 의미 있는 반응 패턴이 아닙니다. `summary.csv`의 `max_activation`으로 걸러낼 수 있습니다.

## 11. 해석할 때 주의할 점

- **activation이 높다고 분류에 중요한 것은 아닙니다.** 중요도는 ablation 같은 개입으로 따로 확인해야 하고, 그 결과도 아래 한계 안에서 읽어야 합니다.
- **패치 위치의 activation이 그 패치의 픽셀에서만 온 것이 아닙니다.** self-attention이 첫 Block부터 다른 토큰의 정보를 섞습니다. 지도는 "어느 토큰 위치에서 값이 큰가"이지 "어느 픽셀 때문인가"가 아닙니다. 실제로 gradient는 뒤 Block으로 갈수록 목표 패치 밖으로 퍼집니다([10.4절](#104-입력-gradient는-block이-깊을수록-목표-패치-밖으로-퍼진다)).
- **feature 하나가 여러 개념에 반응할 수 있습니다.** Top-K 9장은 분포의 맨 위만 보여 주며, 그보다 낮은 activation에서 무엇에 반응하는지는 보여 주지 않습니다.
- **residual stream의 좌표는 특별한 기준축이 아닙니다.** token feature d는 384차원 공간의 한 좌표일 뿐이고, 의미 있는 방향이 좌표축과 나란하다는 보장이 없습니다. MLP neuron은 GELU가 좌표별로 적용되므로 축에 의미가 있을 가능성이 더 높지만, 그것도 보장은 아닙니다.
- **입력 gradient는 국소 민감도입니다.** 그 이미지 근처에서 픽셀을 아주 조금 바꿨을 때의 변화율이며, 이미지 복원도 DeconvNet도 아닙니다. 밝기를 이미지마다 맞췄으므로 이미지끼리 세기를 비교하려면 `.npz`의 원본을 써야 합니다.
- **Activation Maximization 이미지는 정규화 조건의 산물입니다.** total variation, blur, jitter 세기를 바꾸면 다른 그림이 나옵니다. 학습 이미지의 복원이 아니고, 그 유닛의 유일한 의미도 아닙니다. 합성 이미지의 activation은 실제 이미지에서 나오는 범위를 크게 벗어날 수 있습니다.
- **ablation은 분포 밖 표현을 만들 수 있습니다.** 좌표 하나를 0이나 평균으로 바꾼 값은 모델이 본 적 없는 조합일 수 있습니다. log-odds 하락은 "이 개입에 대한 민감도"이고 인과적 증명이 아닙니다. 무작위 feature 대비 값(`rand_mean`, `rand_ge`)과 함께 읽어야 합니다.
- **분석 이미지는 분류 헤드의 학습 crop입니다.** 백본은 이 데이터로 학습한 적이 없지만(Meta 공개 가중치), 헤드는 이 이미지를 모두 봤습니다. 보지 못한 이미지에서의 일반화를 보여 주는 결과가 아닙니다. `--split val`은 fold 0의 iNat 검증 사진과 그 사진 없이 다시 맞춘 헤드를 쓰지만, 그 헤드는 배포 헤드가 아니고 별도의 held-out test set은 없습니다.
- **보기 좋은 그림이 충실한 설명은 아닙니다.** 선명한 패턴이 보여도 그것이 모델의 계산을 정확히 설명한다는 근거는 되지 않습니다.
- 이 문서와 보고서는 feature에 의미 이름을 붙이지 않습니다. 관찰한 사실(어느 이미지, 어느 위치, 수치)만 적습니다.

## 12. 한계와 다음에 할 수 있는 것

한계입니다.

- **좌표 단위 분석입니다.** residual stream에서 의미 있는 방향이 좌표축과 다르면 token feature 패널은 여러 방향이 섞인 것을 보여 줍니다.
- **이미지 점수가 패치 최댓값입니다.** 넓게 약하게 반응하는 feature보다 한 점에서 강하게 반응하는 feature가 위에 옵니다. 고정된 위치에서 항상 큰 값을 내는 토큰도 순위에 그대로 들어옵니다.
- **attention은 분석하지 않습니다.** attention head의 가중치, query·key·value는 대상이 아닙니다. MLP는 GELU 뒤 hidden만 봅니다.
- **입력 gradient는 보정하지 않은 단순 gradient입니다.** 포화나 잡음에 약합니다(Integrated Gradients, SmoothGrad 같은 보정 없음).
- **분석 집합이 치우쳐 있습니다.** COEX 영상 프레임이 많고 종마다 장수가 다릅니다. Top-K 이미지와 평균·표준편차는 이 분포를 따릅니다.
- `samples.csv`의 23,937장 중 190장은 학습 뒤 디스크에서 지워져 분석에서 빠졌습니다(그중 184장이 한 종). 배포 헤드는 그 crop까지 보고 학습됐습니다.
- ablation의 기준은 같은 Block의 무작위 feature 10~20개입니다. 표본이 작아 `rand_ge`의 해상도는 5~10%입니다.
- **0으로 바꾸는 ablation은 상수 성분이 큰 좌표를 과대평가합니다**(10.6절의 feature 278). 보고서의 정렬 기준은 0 교체이므로, 상위 feature는 `summary.csv`의 `abl_top_all_mean_drop`으로 다시 확인해야 합니다.
- **Activation Maximization의 기본 정규화는 뒤쪽 Block에 맞춰져 있습니다.** 앞쪽 Block에서는 blur가 자극 자체를 지울 수 있고(10.5절), 패치 평균 목표는 일부 위치에서만 켜지는 유닛에 맞지 않습니다. 정규화 값은 feature 123 하나로 정한 것이며 체계적으로 고른 값이 아닙니다.
- gradient·Activation Maximization·기본 설정 ablation을 실행한 feature는 수십 개입니다. 10절의 관찰은 그 범위 안의 사례이고, 전체 feature에 대한 통계가 아닙니다(전수로 한 것은 Top-K 패널과 Block 4·8·12의 간이 ablation뿐).

다음에 할 수 있는 것입니다.

- **Sparse autoencoder(또는 PCA/ICA)로 방향 단위 분석**: 좌표 대신 학습된 방향에 같은 패널·gradient·ablation을 적용. 추출 지점과 hook은 그대로 쓸 수 있습니다.
- **attention head 분석**: head별 attention map, head 단위 ablation.
- **어종과 연결**: 헤드 가중치 방향(`W[c]`)을 마지막 Block의 feature로 분해해, 한 어종의 점수에 기여하는 feature를 찾고 `explain_classes.py`의 occlusion 지도와 비교.
- **gradient 보정**: SmoothGrad, Integrated Gradients, 또는 attention rollout과의 비교.
- **경로 단위 개입**: 좌표를 0으로 만드는 대신 다른 이미지의 값으로 바꾸는 activation patching.
- **held-out 이미지**: 헤드가 보지 않은 실제 수조 사진으로 같은 분석.

## 13. 코드 구성

`explain_features.py` 한 파일입니다. 위에서 아래로 읽는 순서대로입니다.

| 부분 | 이름 | 역할 |
|---|---|---|
| 모델 | `Hooks` | forward hook을 걸고 반드시 지우는 context manager |
| | `Net` | 고정 백본과 두 추출 지점. 차원을 모델에서 읽고 forward로 확인. `feat`(한 지점의 feature), `upto`(지정 Block까지), `embed`(분류 embedding) |
| | `fingerprint` | 가중치 전체의 해시 (실행 전후 비교) |
| 데이터 | `load_samples` | `samples.csv` → 분석 집합(split·source·부분집합), 그룹순 정렬, 입력 서명 |
| | `load_head` | 배포 헤드, 또는 검증 사진 없이 다시 맞춘 헤드 |
| | `load_input`, `batches`, `input_loader` | `fish_crop.classifier_input`으로 입력 생성, 멀티스레드 디코딩, 다시 쓰는 이미지의 캐시 |
| | `guarded` | CUDA 메모리 부족 시 batch를 반으로 줄여 재시도 |
| 1차 통과 | `push`, `merge`, `group_best`, `flush` | feature별 running top-K (순수 / 그룹 분산) |
| | `collect`, `ensure_ranks` | 여러 Block을 한 번의 forward로 순위 계산, 저장·재개 |
| 2차 통과 | `collect_maps` | 선택된 이미지·feature의 activation map만 다시 계산 |
| gradient | `gradients`, `grad_view`, `grad_stats` | 입력 gradient, 5가지 보기, 목표 패치 안의 비율 |
| Activation Maximization | `maximize`, `save_am` | 입력 최적화, 결과·곡선 저장 |
| ablation | `ablate`, `ablation_table` | hook으로 feature 교체 후 전체 재계산, 무작위 대비 표 |
| 패널 | `panel`, `heat`, `mark` | 패널 이미지 |
| 보고서 | `write_report`, `PAGE` | `summary.csv`, `index.html` |
| 실행 | `run` | 한 번의 실행: 순위 → 지도 → (gradient / Activation Maximization / ablation) → 패널 → 보고서 → 불변 조건 확인 |
| | `selftest` | 8절의 검사 |
| | `main` | 명령행 인자 |

<a id="v2"></a>

## 14. 2차 개선: SmoothGrad · Feature Mask Optimization · Activation Maximization 확장

- 기준: 2026-12-10 실행 결과 (`output/feature_patterns_v2/`, 분석 이미지 23,747장, 215종, 1차와 같은 이미지 집합·같은 서명 `665cba6869`)
- 1~13절은 1차 버전(커밋 `5ec4bd3`)의 기록이며 고치지 않았습니다. 1차 결과 폴더 `output/feature_patterns/`도 그대로 있습니다(2차 실행은 그 폴더의 순위 캐시를 **읽기만** 합니다).
- 이 절의 수치는 모두 위 실행에서 실제로 나온 값입니다. 실행별 인자·시간·검사 결과는 `output/feature_patterns_v2/config.json`의 `runs`에 있습니다.

### 14.1 무엇이 바뀌었나

| | 1차 | 2차 |
|---|---|---|
| 픽셀 공간 민감도 | 입력 gradient 한 장 (`--gradient`) | **SmoothGrad** (`--smoothgrad`, `--gradient`는 같은 뜻의 별칭). raw gradient는 비교 기준으로 항상 함께 계산·저장하고, `--raw-gradient`로 단독 실행도 가능 |
| 실제 이미지 안의 패턴 | 없음 | **Feature Mask Optimization** (`--feature-mask`): activation을 유지하는 가장 작은 영역 |
| 입력을 가리는 실험 | 없음 (`explain_classes.py`는 어종 점수 대상) | **Internal Feature Occlusion** (`--occlusion`), **통제 입력** (`--controls`) |
| Activation Maximization | 픽셀 매개변수, 노이즈·이미지 시작 | + Fourier 매개변수, 다중 해상도, 회색 시작, 저장된 PNG 재평가, 같은 방식으로 잰 실제 이미지 기준선 |
| 패널 | activation · gradient · ablation | image / act± / raw grad / SmoothGrad / mask / pattern / removed / occlusion / act. max. / ablation 행이 **같은 열(같은 이미지)** 로 정렬 |
| 출력 폴더 | `output/feature_patterns/` | `output/feature_patterns_v2/` (기본값), 방법별 하위 폴더 |

바뀐 기본값: `--out`은 `output/feature_patterns_v2`, `--grad-views`는 `signed`(1차는 `all`; 전체 보기는 방법별 폴더의 큰 그림에 항상 들어 있음)입니다. 1차의 명령은 그대로 동작합니다.

세 방법 모두 **DeconvNet과 수학적으로 같지 않습니다**(2절). SmoothGrad는 노이즈 평균을 낸 국소 민감도, feature mask는 입력 일부만 남겼을 때의 충분성, Activation Maximization은 입력 최적화입니다. 윤곽선 필터·엠보싱 같은 이미지 처리는 어디에도 쓰지 않았고, 모든 그림은 모델의 forward / backward 계산값입니다.

### 14.2 픽셀 공간 분석이 설명하는 값

SmoothGrad, feature mask, occlusion, 통제 입력은 모두 **Top-K 이미지 하나당 activation 하나**를 설명합니다: feature f의, 고정된 패치 p에서의 값(기본은 그 이미지에서 최대인 패치, `--patch 행,열`로 지정 가능). 패치는 한 번 정하면 입력을 바꿔도(노이즈, 마스크, 가림) 다시 고르지 않습니다.

비율로 적는 값은 모두 다음 정의를 씁니다.

```
a0 = 원본 이미지에서의 activation          ab = 기준 이미지(아무 내용 없이 전체가 기준색)에서의 activation
_rel(a)  = (a − ab) / (a0 − ab)           # 남은 비율(유지율)
drop_rel = (a0 − a) / (a0 − ab)           # 잃은 비율
```

`a0 − ab`가 그 feature의 분석 집합 표준편차의 `--min-margin`(기본 0.25)배보다 작으면 **비율을 내지 않습니다**(`no_margin`). 분모가 0에 가까운 비율은 아무 뜻이 없기 때문입니다. 이 경우 절댓값(activation, 기준 이미지 activation, 하락폭)만 기록하고, 마스크는 최적화하지 않습니다. 기준 이미지에서도 높게 나오는 feature가 실제로 있습니다([14.11절](#1411-실제-결과)의 Block 8 token 68).

### 14.3 SmoothGrad (`--smoothgrad`)

Smilkov et al. (2017). 이미지에 가우시안 노이즈를 더한 복사본 n개에서 **같은 activation**(같은 Block·feature·패치)의 입력 gradient를 구해 평균합니다.

- `--smooth-samples`(기본 50)개, 노이즈 표준편차 `--smooth-noise`(기본 0.05, 픽셀 범위 [0, 1] 기준), 복사본은 [0, 1]로 자릅니다.
- 복사본 i의 노이즈는 `(seed, i)`로 만든 난수이므로 `--smooth-batch`(한 번에 backward하는 복사본 수, GPU 메모리가 모자라면 자동으로 절반)는 결과를 바꾸지 않습니다. n = 1, σ = 0이면 raw gradient와 같습니다(self test 항목).
- 두 가지 집계를 **구분해서** 저장합니다.

| 이름 | 정의 | 패널 행 |
|---|---|---|
| signed mean | 부호 있는 gradient의 평균 | `SmoothGrad signed` (회색 = 0) |
| mean of magnitudes | 절댓값을 먼저 취한 뒤 평균. 항상 `≥ \|signed mean\|` | `SmoothGrad mean of \|.\|` (`--grad-views mag`) |

- 부호 일관성 `coherence = L1(signed mean) / L1(mean of magnitudes)`: 1이면 모든 복사본의 gradient 부호가 같고, 0에 가까우면 복사본마다 부호가 뒤집혀 평균에서 지워진 것입니다.
- `cos_raw`: raw gradient와의 cosine. `in_patch` / `in_3x3`: L1 합 중 대상 패치 / 주변 3×3 패치 안의 비율.
- 밝기는 이미지마다 99.9 백분위수로 맞춥니다. `--grad-norm shared`를 주면 행 전체가 한 척도를 쓰고, raw gradient와 SmoothGrad signed 행이 같은 척도가 됩니다. 방법별 폴더의 큰 그림은 두 방식 모두 저장합니다.
- **깨끗해 보인다고 더 충실한 것은 아닙니다.** 그래서 삭제 실험을 같이 합니다: 입력을 8px 칸으로 나누고, 각 지도(raw gradient, SmoothGrad, mean of magnitudes)가 가장 크다고 한 상위 10% 칸을 기준색으로 바꾼 뒤 activation을 다시 재서, 무작위 10% 칸(10회)을 지웠을 때와 비교합니다(`deletion_*`, 값은 `drop_rel`).

### 14.4 Feature Mask Optimization (`--feature-mask`)

모델은 고정하고 **마스크만** 최적화합니다. 모델 입력은 `x·m + base·(1−m)`입니다(`m` = 1이면 원본 픽셀, 0이면 기준 이미지). 찾는 것은 "대상 activation을 목표 비율(`--mask-retention`, 기본 90%)만큼 유지하는 가장 작은 영역"입니다.

목표값: `a0 > 0`이면 `ρ·a0 + (1−ρ)·max(ab, 0)`, 아니면 `ab + ρ·(a0 − ab)`.

#### 기본 방식 `--mask-mode region`

Fong, Patrick & Vedaldi (2019)의 extremal perturbation을 따랐습니다. 면적 예산 `--mask-areas`(기본 1, 2, 5, 10, 20, 40%)마다 마스크를 하나씩, 한 배치로 함께 최적화합니다.

```
m    = bilinear↑( blur_σ( sigmoid(z) ) )            z: mask_res × mask_res 격자의 logit (유일한 최적화 변수)
loss = − min(rel, 1)  +  w_area · ramp · mean((sort(m_low) − template_a)²)  +  w_tv · TV(m)
```

- `template_a`는 "셀의 a만큼이 1, 나머지가 0"인 마스크를 정렬한 것입니다. 정렬한 마스크가 이 틀에 가까워지도록 하면 면적이 a로 고정되고 값이 0/1로 갈립니다.
- `blur_σ`(`--mask-smooth`, 기본 8 px)는 마스크가 모델에 닿기 전에 거치는 가우시안입니다. 한 셀짜리 점은 흐려져 값이 거의 0이 되고, 흐림 폭보다 넓은 덩어리만 1에 도달합니다. 즉 **마스크가 담을 수 있는 가장 작은 구조**를 정합니다.
- 보상은 원본 activation에서 멈춥니다(`min(rel, 1)`). 원본보다 더 키워도 얻는 것이 없습니다.
- `ramp`는 첫 1/4 step 동안 0→1로 올라갑니다. 면적 항이 셀을 확정하기 전에 모델의 gradient가 셀의 순서를 정하게 합니다.
- 마지막 1/5 구간의 iterate 중 activation이 가장 높은 것을 예산별로 남기고, 이미지마다 **저장된(float16) 마스크로 다시 잰 activation이 목표 이상인 가장 작은 예산**의 마스크를 결과로 씁니다. 어느 예산도 목표에 못 미치면 가장 높은 것을 `not_met`으로 표시해 돌려줍니다. 손실이 줄었다는 것만으로 성공으로 치지 않습니다.
- 기본 가중치: `--mask-area 300`, `--mask-tv 0.5`, `--mask-steps 300`, `--mask-lr 0.05`(Adam).

**이 방식을 기본으로 한 이유(실제로 시도한 순서).**

1. 처음에는 요구사항의 식 그대로 `λ_act·hinge(목표 − a) + λ_area·mean(m) + λ_tv·TV(m)`을 썼습니다(지금의 `--mask-mode blend`). 목표는 9/9 달성했지만 마스크가 **이미지 전체를 옅게 만든 균일한 회색**이었습니다. `mean(m)`은 "이미지 10%를 온전히 남긴 것"과 "이미지 전체를 10% 대비로 남긴 것"을 구별하지 못하고, 모델은 옅은 전체 이미지에도 activation을 유지했습니다. 영역을 뽑아낸 것이 아닙니다.
2. 면적을 이진 틀에 맞추는 방식으로 바꾸자(흐림 없이) 마스크가 **이미지 전체에 흩어진 점 무늬**가 됐습니다. 면적 2~4%의 점들만으로 activation 100%가 유지됐습니다. 모델에 대해서는 참인 결과지만(실제 forward 값), 물고기의 어느 부분도 보여 주지 않는 적대적 입력에 가깝습니다.
3. 마스크에 가우시안을 걸어 덩어리만 허용하자 하나(가끔 둘)의 국소 영역으로 모였습니다. 앞쪽 Block에서는 그 영역이 대상 패치 위에 놓이고 지우면 activation이 사라집니다([14.11절](#1411-실제-결과)). 방법이 국소 feature를 국소로 찾는다는 확인입니다.

두 실패 사례는 `--mask-mode blend`, `--mask-smooth 0`으로 다시 만들 수 있고, 실제 결과를 [14.11절](#1411-실제-결과)에 실었습니다.

#### 옵션

| 옵션 | 기본 | 설명 |
|---|---|---|
| `--mask-mode` | `region` | `region`(위) / `blend`(면적 평균 벌점, 목표를 지킨 iterate 중 면적이 가장 작은 것) |
| `--mask-areas` | 0.01 0.02 0.05 0.1 0.2 0.4 | region: 시도할 면적 예산 |
| `--mask-res` | 56 | 마스크를 최적화하는 격자 (28 / 56 / 112 / 224). 224로는 bilinear 확대 |
| `--mask-multiscale` | 끔 | 28에서 시작해 `--mask-res`까지 단계적으로 확대 |
| `--mask-smooth` | 8 | 마스크에 거는 가우시안 σ (입력 픽셀). 0 = 끔 |
| `--mask-baseline` | `mean` | 지운 자리를 채우는 기준 이미지: `mean`(letterbox 색), `blur`(원본을 σ=`--mask-blur-sigma` 10으로 흐린 것), `gray`(0.5) |
| `--mask-retention` | 0.9 | 유지해야 하는 비율 ρ |
| `--mask-area`, `--mask-tv` | region 300 / 0.5, blend 1 / 2 | 면적 항, total variation 가중치 |
| `--mask-act`, `--mask-hinge`, `--mask-init` | 20, `linear`, 3.0 | blend 전용: 미달 벌점 가중치, hinge 종류(`linear` / `squared`), 시작 logit |
| `--mask-steps`, `--mask-lr` | 300, 0.05 | |
| `--mask-random`, `--mask-other` | 10, 8 | 무작위 영역 수, 같은 마스크로 볼 다른 이미지 수 |

확대는 해상도를 올려 주지 않습니다. 56×56 격자(셀 하나 = 4 px)에서 최적화하고 σ 8 px로 흐린 마스크의 윤곽은 224로 그려도 그 정도로만 정확합니다. 기록(`optimized_resolution`, `rendered_resolution`, `upsampling`, `smooth_sigma_px`, `resolution_note`)에 최적화 해상도와 그린 해상도를 따로 적습니다.

#### 마스크가 찾은 것을 검증하는 값

모두 실제 forward로 다시 잰 activation입니다.

| 값 | 뜻 |
|---|---|
| `retention_rel` (keeps) | 마스크 영역만 남겼을 때 남은 비율 — **충분성** |
| `drop_rel` (loses) | 마스크 영역만 지웠을 때 잃은 비율 — **필요성** |
| `random_shift_*` | 같은 마스크를 뒤집고 무작위 위치로 옮긴 것 10개의 평균 ± 표준편차 (모양·면적·매끄러움이 같음) |
| `random_blob_*` | 마스크 값의 히스토그램을 그대로 두고 흐린 노이즈의 순위대로 다시 배치한 것 10개 (면적 같음, TV가 가장 가까운 흐림 폭 선택) |
| `silhouette_rel` | 마스크 안을 그 안의 평균색으로 채운 것. 유지율에 가까우면 **무늬가 아니라 윤곽·색**이 activation을 만든 것 |
| `other_content_rel` | 같은 마스크로 다른 이미지 8장을 본 것. 유지율에 가까우면 **내용이 아니라 마스크 위치·모양**(경계 인공물)이 만든 것 |
| `<baseline>_keep_rel`, `_drop_rel` | 같은 마스크를 다른 기준 이미지(mean / blur / gray)로 평가한 것 |
| `at_target`, `centroid_to_target_px` | 대상 패치 위 마스크 값의 평균, 마스크 무게중심과 대상 패치 중심의 거리 |
| `in_box` / `box_share`, `in_content` / `content_share` | 마스크 질량 중 검출 박스(이미지 내용) 안의 비율과, 무작위라면 기대되는 값(박스·내용의 면적 비율) |
| `by_area` | 예산별 (실제 면적, 도달한 유지율): 이미지별 충분성 곡선 |

상태는 이미지마다 `ok` / `no_reduction` / `not_met` / `no_margin` 중 하나입니다.

### 14.5 Internal Feature Occlusion (`--occlusion`)

`explain_classes.py`의 가림 규칙(패치마다 그 패치를 중심으로 한 3×3 패치 창, 가장자리에서는 잘림, 지도 값 = 그 패치를 덮은 창들의 평균 하락)을 **내부 activation**에 적용합니다. 창을 기준 이미지(`--occ-fill`)로 채우고 같은 (Block, feature, 패치)의 activation을 다시 읽습니다.

- feature ablation(5.5절)과 다릅니다. ablation은 **내부 값**을 바꾸고 **분류 점수**를 봅니다. occlusion은 **입력**을 바꾸고 **내부 activation**을 봅니다.
- 기록: 가장 큰 하락과 그 위치, 대상 패치를 가렸을 때의 하락, 가장 큰 하락 위치와 대상 패치의 거리(패치 단위), 양의 하락 중 대상 3×3 안에 있는 비율.
- `explain_classes.py`는 수정하지 않았습니다. 창을 만드는 규칙은 `occlusion_windows`에 다시 구현했고, `content_rect`(내용 영역 계산)만 가져다 씁니다.

### 14.6 통제 입력 (`--controls`)

activation이 letterbox, 위치, 배경, 물고기 중 무엇에 달려 있는지 보려고 입력을 한 가지씩만 바꿉니다.

| 조건 | 바꾸는 것 |
|---|---|
| `bars_gray` / `bars_black` / `bars_white` | letterbox 띠의 색 (띠가 있는 이미지만) |
| `bars_edge_blur` | 내용과 띠의 경계 ±7 px을 흐림 |
| `shift_up/down/left/right` | 입력 전체를 한 패치 이동(빈 띠는 letterbox 색). **같은 패치**에서 읽은 값(`rel`)과 **내용을 따라 옮긴 패치**에서 읽은 값(`rel_moved`) |
| `no_background` (`_blur`) | 검출 박스 밖을 기준색(흐린 이미지)으로 |
| `no_fish` (`_blur`) | 검출 박스 안을 기준색(흐린 이미지)으로 |
| `no_random` | 박스와 같은 크기의 사각형을 내용 안 무작위 위치에서 지움 (`--control-random` 10회) |

"물고기 영역"은 검출 박스입니다. 분할 마스크나 부위 주석이 없어서 근사일 뿐입니다. 박스가 이미지 대부분을 차지하는 crop에서는 `no_fish`가 거의 전부를 지우는 것과 같으므로 `box_share`를 함께 봐야 합니다.

### 14.7 Activation Maximization 확장

| 옵션 | 기본 | 추가된 것 |
|---|---|---|
| `--am-param` | `pixel` | `fourier`: 이미지 logit의 2D 실수 FFT 계수를 최적화. 주파수 w의 계수에 `1 / max(\|w\|, 1/r)^decay`(`--am-decay` 1.0, RMS 1로 정규화)를 곱해, 한 step이 저주파를 더 멀리 움직입니다. 도달할 수 있는 이미지는 같습니다 |
| `--am-scales` | 224 | `56 112 224`처럼 주면 작은 캔버스에서 시작해 단계마다 확대(step을 균등 분할). 모델이 보는 이미지는 항상 224로 맞춰지므로 대상 패치 위치는 그대로입니다 |
| `--am-init` | `noise` | `gray`(logit 표준편차 0.01의 거의 회색) 추가. `image`는 r번째 실행이 r번째 상위 이미지에서 시작 |
| `--am-target` | `mean` | `mean` = 전체 패치 평균(global), `patch` = 패치 하나(local): `--patch`, 없으면 시작 이미지의 최대 패치, 노이즈·회색 시작이면 가운데 패치 |
| `--am-raw` | 끔 | (1차와 같음) MLP neuron에서 GELU 입력 대신 출력을 직접 올림 |

- 같은 seed의 pixel 실행과 Fourier 실행은 **같은 시작 이미지**에서 출발합니다(self test 항목).
- MLP neuron의 최적화 목적값은 기본으로 GELU **입력**이지만, 보고하는 값·곡선은 **항상 GELU 뒤 activation**입니다. local 목표에서는 올린 입력값(`final_objective`)도 함께 기록합니다.
- **실제 이미지 기준선은 목표와 같은 방식으로 잰 값**입니다. global 목표는 "이미지 하나의 패치 평균"의 분석 집합 분포(최대·평균·표준편차·99%), local 목표는 "같은 패치 위치"에서의 분포입니다. 곡선 그림에 평균 ± 표준편차 띠와 최댓값 선으로 그립니다.
- 저장한 8비트 PNG를 다시 읽어 모델에 넣은 값(`reloaded_activation`)과 차이(`png_difference`)를 기록합니다. 그림 파일이 보고한 수치를 실제로 재현하는지 확인하는 값입니다.
- 결과 파일 이름은 `<id>_<target>_<init>_<param>[_ms]_<설정 해시>`이고 설정이 다르면 서로 덮어쓰지 않습니다.

### 14.8 방법 간 일치 (`comparison/*_agreement.csv`)

activation map, raw gradient, SmoothGrad(signed mean의 크기 / mean of magnitudes), mask, occlusion 지도를 모두 패치 격자(16×16)로 줄여(픽셀 지도는 패치별 합) 이미지별 Spearman 순위 상관을 구합니다. **일치는 정확성이 아닙니다.** 지도마다 묻는 것이 다릅니다(어디서 값이 큰가 / 어느 픽셀이 값을 움직이는가 / 어느 픽셀이면 충분한가 / 어디를 가리면 떨어지는가).

### 14.9 실행 방법

```
# SmoothGrad (raw gradient는 비교용으로 항상 같이 계산)
python explain_features.py --blocks 8 --features 123 --diverse --smoothgrad
python explain_features.py --blocks 8 --features 123 --smoothgrad --smooth-samples 100 --smooth-noise 0.05
python explain_features.py --blocks 8 --features 123 --smoothgrad --grad-views signed mag --grad-norm shared
python explain_features.py --blocks 8 --features 123 --raw-gradient             # raw gradient만

# Feature Mask Optimization
python explain_features.py --blocks 8 --features 123 --diverse --feature-mask
python explain_features.py --blocks 8 --features 123 --feature-mask --mask-baseline blur
python explain_features.py --blocks 8 --features 123 --feature-mask --mask-res 112 --mask-multiscale
python explain_features.py --blocks 1 --mode mlp --features 123 --feature-mask --mask-smooth 4 --mask-areas 0.005 0.01 0.02 0.05
python explain_features.py --blocks 8 --features 123 --feature-mask --mask-mode blend      # 면적 평균 벌점(비교용)

# Internal Feature Occlusion, 통제 입력
python explain_features.py --blocks 8 --features 123 --occlusion --controls

# Activation Maximization
python explain_features.py --blocks 8 --mode mlp --features 123 --maximize --am-param fourier
python explain_features.py --blocks 8 --features 123 --maximize --am-param fourier --am-scales 56 112 224
python explain_features.py --blocks 8 --features 123 --maximize --am-target patch --am-init gray

# 한 번에 전부 (이번 결과를 만든 명령)
python explain_features.py --blocks 1 4 8 12 --mode both --features 123 --diverse \
    --smoothgrad --feature-mask --occlusion --controls --maximize --ablation --grad-views signed mag
python explain_features.py --blocks 8 --mode token --features 68 130 278 --diverse \
    --smoothgrad --feature-mask --occlusion --controls --maximize --ablation --ablate-joint --grad-views signed mag

# 검증 split, self test, 보고서만 다시 만들기
python explain_features.py --split val --out output/feature_patterns_v2/val --blocks 8 --features 123 --diverse --feature-mask
python explain_features.py --selftest
python explain_features.py --report-only
```

추가된 공통 옵션입니다(방법별 옵션은 14.3~14.7절).

| 옵션 | 기본 | 설명 |
|---|---|---|
| `--rank-cache` | `output/feature_patterns/cache` | `--out`에 순위 캐시가 없을 때 **읽기만** 할 폴더. 이미지 집합 서명이 같은 캐시만 쓰입니다 |
| `--min-margin` | 0.25 | 비율을 내는 데 필요한 `a0 − ab`의 최소 크기(분석 집합 표준편차의 배수) |
| `--smooth-batch` | 32 | SmoothGrad에서 한 번에 backward하는 복사본 수 |
| `--grad-views` | `signed` | 패널의 SmoothGrad 행: `signed`, `abs`, `gxi`, `pos`, `neg`, `mag`, `all` |
| `--grad-norm` | `image` | `shared` = 행 전체가 한 척도 |

실행 사이의 규칙:

- 비용이 큰 분석은 1차와 같이 `--features`로 지정한 feature에만 실행됩니다(`--allow-all`로 해제).
- 나중 실행은 앞 실행의 결과를 지우지 않습니다. 같은 feature·같은 상위 이미지·같은 대상 패치일 때만 앞 결과를 패널에 이어 씁니다.
- 설정이 다른 mask / Activation Maximization 결과는 파일 이름의 설정 해시가 달라 나란히 남고, 보고서 카드의 표에 모두 나옵니다.
- `--resume`은 **지금 설정과 저장된 설정이 같은** feature만 건너뜁니다. 설정을 바꾸면 다시 계산합니다.
- 순위·분포 캐시는 이미지 집합 서명으로 구분합니다. activation map의 최댓값이 순위의 점수와 0.01 넘게 다르면(다른 모델·다른 이미지의 캐시) 실행을 중단합니다.

### 14.10 출력

```
output/feature_patterns_v2/
├── index.html                 보고서 (검색·필터·정렬·쪽 나눔·지연 로딩은 1차와 같음)
├── summary.csv                feature 패널 하나당 한 줄 (방법별 요약 열 추가)
├── mask_summary.csv           mask 변형 하나당 한 줄 (설정 `cfg_*` 포함)
├── am_summary.csv             Activation Maximization 결과 하나당 한 줄
├── config.json                구조, 번호 규칙, 체크포인트 해시, 실행 기록
├── block_XX/{token_features,mlp_neurons}/   통합 패널 .jpg, 기록 .json, activation 지도 .npz
├── raw_gradient/              <id>_<sel>.jpg (전체 보기), .npz (gradient [K,3,224,224])
├── smoothgrad/                <id>_<sel>.jpg, _shared.jpg (공통 척도), .npz (mean, magnitude, 복사본별 activation)
├── feature_mask/              <id>_<sel>_<mode>_<baseline>_r<res>[ms]_<해시>.{jpg,json,npz}, _steps.jpg, _curve.png
├── extracted_patterns/        같은 이름.jpg: 원본과 남긴 픽셀(중립 회색 배경, 표시용)
├── internal_occlusion/        <id>_<sel>.npz (하락 지도 [K,16,16], 창별 하락 [K,256])
├── activation_maximization/   <id>_<target>_<init>_<param>[_ms]_<해시>{_final.png,_steps.jpg,_curve.png,.npz,.json}
├── feature_ablation/          1차와 같음
├── comparison/                <id>_<sel>.jpg (224px 통합 패널), _controls.{csv,jpg}, _agreement.csv, layers_*.jpg (Block 간 비교)
├── cache/                     분포 캐시, (필요하면) 순위 캐시
├── val/                       검증 split (같은 구조)
├── sg_noise_<σ>/              SmoothGrad 노이즈 크기 비교 (같은 구조, 14.11절)
└── selftest/                  self test 결과와 selftest.json
```

`<id>`는 `b08_token_0123` 꼴, `<sel>`은 `pure` / `diverse`입니다.

- **원본 텐서**는 모두 `.npz`에 있습니다: gradient, SmoothGrad 두 집계, 마스크(float16)와 iteration별 activation·면적, 예산별 결과, occlusion 지도, Activation Maximization의 float 이미지와 곡선.
- **`config.json`**: `checkpoints`(백본 이름과 state dict의 SHA-1, `head.pt` 경로와 SHA-1, `samples.csv` SHA-1), 이미지 집합 서명, 실행마다 전체 인자(seed, 기준 이미지, 마스크 해상도, 최적화 인자 포함)·처리한 이미지 수·단계별 시간·GPU 최대 메모리·검사 결과.
- 각 기록(JSON)의 방법별 항목에는 그 결과를 만든 `config`가 들어 있습니다.

`index.html`에 추가된 것:

- 정렬: mask 유지율, 남긴 면적, 대상 패치를 덮는 정도, 패턴 제거 시 하락, 제거 하락 − 무작위 제거 하락, Activation Maximization 증가량.
- 필터: SmoothGrad / mask / occlusion / act. max. / ablation이 있는 카드만.
- 카드: SmoothGrad 요약(3×3 비율, cosine, 부호 일관성, 삭제 실험), mask 변형 표(방식·기준 이미지·해상도·면적·유지율·무작위 대조·대상 패치·검출 박스·실루엣·다른 이미지·다른 기준 이미지), occlusion 요약, 통제 입력 요약(비율과 절댓값), 방법 간 일치, 이미지별 수치 표.
- 맨 아래: Block 간 비교 그림 목록.

패널에는 데이터셋 사진이 들어 있어 `output/feature_patterns_v2/`도 `.gitignore`에 넣었습니다.

### 14.11 실제 결과

2026-12-10 실행입니다. 대상은 feature 11개입니다.

- token feature 123과 MLP neuron 123을 Block 1·4·8·12에서 (8개). 123은 1차 때 아무 이유 없이 고른 번호입니다.
- Block 8 token 68·130·278 (1차의 위치 분석과 ablation에서 눈에 띈 것, 10.2·10.6절).

feature마다 그룹 분산 top-9(`--diverse`)와 순수 top-9를 모두 분석했습니다(선택마다 이미지 99장). 아래 표는 따로 적지 않으면 **그룹 분산 top-9, 이미지 9장의 평균**이고 비율의 정의는 14.2절과 같습니다. MLP neuron 123(네 Block)과 Block 12 token 123은 순수 top-9가 이미 서로 다른 9개 그룹이어서 두 선택이 같은 이미지입니다. 나머지의 순수 top-9는 3~8개 그룹이었습니다(Block 8 token 278이 3개).

feature에 의미 이름은 붙이지 않고, 어느 이미지의 어느 영역에서 수치가 어땠는지만 적습니다. 그림에는 데이터셋 사진이 들어 있어 저장소에 넣지 않았고 경로만 적습니다.

| 볼 것 | 파일 (`output/feature_patterns_v2/` 아래) |
|---|---|
| 통합 패널 (모든 행이 같은 이미지 열로 정렬) | `comparison/b01_token_0123_diverse.jpg`, `comparison/b08_token_0130_diverse.jpg`, `comparison/b12_mlp_0123_diverse.jpg` 등 22개 |
| raw gradient와 SmoothGrad 비교 | `smoothgrad/b08_token_0123_diverse.jpg`(이미지별 척도), `smoothgrad/b08_token_0123_diverse_shared.jpg`(공통 척도) |
| feature mask top-9 (mask / overlay / pattern / kept / removed) | `feature_mask/b01_token_0123_diverse_region_mean_r56_388575.jpg`, 같은 이름의 `_steps.jpg`(최적화 과정), `_curve.png` |
| 중립 회색 배경 위의 추출 패턴 | `extracted_patterns/` 아래 같은 이름 |
| Activation Maximization | `activation_maximization/b12_token_0123_mean_noise_fourier_495dbf_final.png`, 같은 이름의 `_steps.jpg`, `_curve.png` |
| Block 간 비교 | `comparison/layers_token_0123_diverse.jpg`, `comparison/layers_mlp_0123_diverse.jpg` |
| 통제 입력 | `comparison/b01_mlp_0123_diverse_controls.jpg`, `.csv` |

#### 14.11.1 먼저 결론

1. **Block 1에서는 모든 방법이 같은 곳을 가리킵니다.** 마스크가 대상 패치 위에 놓이고(89~91%), 그 영역만 남기면 activation의 93~96%가 유지되며, 그 영역만 지우면 88~100%를 잃습니다. occlusion의 최대 하락도 대상 패치에서 나옵니다.
2. **Block 4부터는 "충분하다"와 "필요하다"가 갈라집니다.** 이미지의 3~6%만 남겨도 98~101%가 유지되지만, 그 영역은 대상 패치를 2~62%만 덮고, 지워도 0~47%만 잃습니다. 같은 이미지에서 occlusion은 대상 패치 둘레를 가릴 때 48~102%가 떨어집니다(Block 8 token 278만 9%). 마스크가 남긴 영역을 "그 feature가 보는 패턴"이라고 부를 수 없습니다.
3. **SmoothGrad가 raw gradient보다 충실하다는 근거는 나오지 않았습니다.** 삭제 실험에서 두 지도의 차이는 평균 1~2%p이고 노이즈 크기에 따라 순서가 바뀝니다. 지도는 더 매끈해 보이지만 그것은 충실도의 증거가 아닙니다.
4. **Block 8 token 68·278은 이미지 내용이 아니라 위치·letterbox에 묶여 있고, Block 1 MLP 123은 위가 어둡고 아래가 밝은 가로 경계(top-9에서는 대부분 letterbox 경계)에 반응합니다.** Block 8 token 130은 물고기 몸통이 아니라 배경 쪽에서 값이 큽니다.
5. **Activation Maximization은 설정에 따라 실패합니다.** 기본 설정(pixel, blur 0.5)은 Block 1에서 activation을 올리지 못했고, 실제 이미지에서 시작한 실행은 Block 1에서 원래 있던 activation을 지웠습니다. Block 8·12에서는 합성 이미지의 값이 같은 방식으로 잰 실제 이미지 최댓값의 2~16배입니다.
6. **패턴이 뚜렷한 것과 분류에 중요한 것은 별개입니다.** 국소 패턴이 가장 분명한 Block 1 feature는 ablation 효과가 무작위 feature와 같습니다. 평균 교체에서도 분류가 움직이는 Block 8 token 68은, 픽셀 공간 분석의 대상인 최대 패치가 letterbox 위에 있어서 이 분석으로는 설명되지 않았습니다.

#### 14.11.2 raw gradient와 SmoothGrad

SmoothGrad는 복사본 50개, 노이즈 σ 0.05입니다. "삭제"는 각 지도가 고른 상위 10% 칸(8 px)을 기준색으로 바꿨을 때 잃은 비율이고, 무작위는 무작위 10% 칸 10회의 평균입니다. 100%를 넘는 값은 activation이 기준 이미지에서의 값보다도 낮아졌다는 뜻입니다.

| feature | L1 중 대상 3×3 안: raw → SmoothGrad | cos(raw, SmoothGrad) | 부호 일관성 | 삭제: raw | 삭제: SmoothGrad | 삭제: mean of magnitudes | 삭제: 무작위 |
|---|---|---|---|---|---|---|---|
| Block 1 token 123 | 69% → 69% | 1.00 | 0.97 | 101% | 101% | 101% | 11% |
| Block 4 token 123 | 45% → 50% | 0.91 | 0.71 | 91% | 91% | 92% | 19% |
| Block 8 token 123 | 27% → 32% | 0.42 | 0.46 | 128% | 132% | 132% | 43% |
| Block 12 token 123 | 14% → 19% | 0.25 | 0.44 | 65% | 72% | 67% | 20% |
| Block 1 MLP 123 | 23% → 26% | 0.96 | 0.81 | 100% | 100% | 100% | 9% |
| Block 4 MLP 123 | 42% → 49% | 0.54 | 0.52 | 100% | 100% | 99% | 29% |
| Block 8 MLP 123 | 26% → 28% | 0.37 | 0.44 | 88% | 89% | 90% | 21% |
| Block 12 MLP 123 | 20% → 25% | 0.28 | 0.46 | 88% | 92% | 90% | 23% |
| Block 8 token 68 | 38% → 30% | 0.06 | 0.27 | 여유 없음 | 여유 없음 | 여유 없음 | 여유 없음 |
| Block 8 token 130 | 30% → 29% | 0.38 | 0.47 | 85% | 88% | 90% | 14% |
| Block 8 token 278 | 46% → 45% | 0.22 | 0.38 | 2% | 5% | 7% | −2% |

노이즈 크기를 바꿔 같은 11개 feature를 다시 계산했습니다(`sg_noise_<σ>/`, 삭제 실험은 여유가 있는 10개의 평균).

| 노이즈 σ | cos(raw, SmoothGrad) | 부호 일관성 | 대상 3×3 안 (raw 34.6%) | 삭제: raw | 삭제: SmoothGrad | 삭제: mean of magnitudes | 삭제: 무작위 |
|---|---|---|---|---|---|---|---|
| 0.02 | 0.69 | 0.64 | 35.5% | 84.8% | 85.9% | 85.8% | 18.5% |
| 0.05 (기본) | 0.49 | 0.54 | 36.4% | 84.8% | 87.1% | 86.8% | 18.5% |
| 0.10 | 0.37 | 0.47 | 36.9% | 84.8% | 86.1% | 86.9% | 18.5% |
| 0.20 | 0.28 | 0.42 | 37.3% | 84.8% | 86.6% | 86.7% | 18.5% |

- **세 지도 모두 무작위보다 훨씬 많이 맞힙니다**(85~87% 대 18.5%). gradient가 가리키는 칸은 실제로 그 activation을 움직이는 칸입니다. 예외는 Block 8 token 278로, 어느 지도의 상위 10%를 지워도 2~7%만 줄었습니다. 이 feature의 값은 대부분 이미지 내용에서 오지 않습니다(14.11.6).
- **raw gradient와 SmoothGrad의 차이는 작고 일정하지 않습니다.** 평균 차이는 1.1~2.3%p이고, signed mean과 mean of magnitudes 중 어느 쪽이 높은지는 σ마다 다릅니다. feature별로 가장 큰 차이는 Block 12 token 123의 7%p(65% → 72%)입니다. 이 정도로는 SmoothGrad가 더 충실하다고 말할 수 없습니다. 기본값 0.05는 raw gradient의 고주파 무늬가 줄면서도 raw와의 cosine이 0.5 가까이 남는 지점으로 고른 것이며, 충실도로 고른 값이 아닙니다.
- **Block 1에서는 둘이 사실상 같습니다**(cosine 0.96~1.00). 노이즈를 더해도 gradient가 바뀌지 않을 만큼 국소적으로 선형이라는 뜻입니다. feature 123의 Block 8·12에서는 cosine이 0.25~0.42로 떨어지고 부호 일관성이 0.44~0.46입니다. 복사본 사이에 부호가 엇갈려 평균에서 지워지는 몫이 커서, signed mean의 크기가 mean of magnitudes의 절반 이하입니다.
- **깊은 Block일수록 gradient가 대상 패치 밖으로 퍼지는 것은 SmoothGrad에서도 같습니다**(token 123: 대상 3×3 안 69% → 50% → 32% → 19%). 10.4절의 관찰은 raw gradient의 잡음 때문이 아니었습니다.
- Block 8 token 68은 raw와 SmoothGrad의 cosine이 0.06입니다. 두 지도가 서로 다른 것을 보여 주며, 어느 쪽도 믿을 근거가 없습니다(이 feature는 기준 이미지에서도 같은 값이 나옵니다).

#### 14.11.3 feature mask: 충분한 영역과 필요한 영역

기본 설정(`region`, 기준 이미지 mean, 56×56 격자, σ 8 px, 목표 90%)입니다. "무작위"는 같은 마스크를 뒤집어 다른 위치로 옮긴 것 10개의 평균입니다(재배치한 덩어리 10개의 값도 1~3%p 안에서 같았습니다).

| feature | 목표 달성 | 남긴 면적 | 남겼을 때 유지 | 무작위 위치에 남겼을 때 | 지웠을 때 하락 | 무작위 위치를 지웠을 때 | 대상 패치를 덮는 정도 | 안을 평균색으로 채움 | 같은 마스크, 다른 이미지 |
|---|---|---|---|---|---|---|---|---|---|
| Block 1 token 123 | 9/9 | 4% | 96% | 6% | 88% | 4% | 89% | 0% | 3% |
| Block 4 token 123 | 8/9 (미달 1) | 4% | 98% | 29% | 47% | 2% | 59% | −9% | 4% |
| Block 8 token 123 | 9/9 | 3% | 100% | 11% | 25% | 2% | 24% | 17% | 11% |
| Block 12 token 123 | 9/9 | 4% | 100% | 29% | 16% | 1% | 39% | 7% | 20% |
| Block 1 MLP 123 | 9/9 | 5% | 93% | 2% | 100% | 5% | 91% | 0% | 0% |
| Block 4 MLP 123 | 9/9 | 4% | 99% | 55% | 17% | 2% | 21% | 0% | −1% |
| Block 8 MLP 123 | 9/9 | 3% | 101% | 29% | 19% | 3% | 9% | 8% | 9% |
| Block 12 MLP 123 | 9/9 | 3% | 101% | 5% | 3% | 1% | 11% | 0% | 6% |
| Block 8 token 68 | 0/9 (여유 없음 9) | – | – | – | – | – | – | – | – |
| Block 8 token 130 | 8/9 (미달 1) | 6% | 99% | 37% | 39% | 2% | 62% | 37% | 14% |
| Block 8 token 278 | 9/9 | 3% | 101% | 53% | 0% | 0% | 2% | −4% | −11% |

99장 중 88장이 목표를 달성했고, 2장은 어느 면적 예산(최대 40%)에서도 90%에 못 미쳐 `not_met`으로 남았으며, 9장(Block 8 token 68 전부)은 기준 이미지와의 차이가 없어 마스크를 맞추지 않았습니다.

- **Block 1: 국소적이고, 충분하면서 필요합니다.** 마스크가 대상 패치 위에 있고(89~91%), 다른 곳에 둔 같은 모양의 영역은 2~6%만 유지하며, 그 영역을 지우면 88~100%를 잃습니다. token 123이 남긴 영역은 9장 모두 밝고 어두운 점·선이 촘촘하게 반복되는 무늬 위입니다(그물·반점 무늬의 몸통, 철망, 어두운 바탕의 흰 글자, 자갈). 9장은 7종이고, 영역이 물고기 몸통인 이미지도 배경인 이미지도 있습니다. MLP 123이 남긴 영역은 9장 중 7장에서 내용과 letterbox 띠가 만나는 가로 경계입니다(14.11.6).
- **Block 4 이후: 작은 영역으로 충분하지만 그 영역이 필요하지는 않습니다.** 유지율은 98~101%인데, 그 영역을 지웠을 때의 하락은 Block 4 token 47%, Block 8 token 25%, Block 12 token 16%, MLP는 17% → 19% → 3%입니다. 마스크가 대상 패치를 덮는 정도도 59% → 24% → 39%(token), 21% → 9% → 11%(MLP)로 낮습니다. 나머지를 전부 지운 입력에서는 멀리 있는 작은 영역 하나가 대상 패치의 값을 원래대로 올려놓지만, 나머지가 그대로 있는 입력에서는 그 영역이 없어도 값이 거의 유지됩니다. 깊은 Block의 토큰 하나는 여러 곳의 내용으로부터 같은 값을 만들 수 있다는 뜻이고, **"남겨서 충분한 영역" 하나를 그 feature의 패턴으로 읽으면 안 됩니다.**
- **무작위 위치의 같은 모양도 꽤 유지하는 feature가 있습니다.** Block 4 MLP 123은 55%, Block 8 token 278은 53%, Block 8 token 130은 37%입니다. 이미지의 어느 조각이든 보이기만 하면 값의 상당 부분이 돌아온다는 것이므로, 최적화된 영역의 고유한 몫은 그만큼 작습니다. Block 1(2~6%)과 Block 12 MLP(5%)에서는 그렇지 않습니다.
- **윤곽이나 색만으로는 유지되지 않습니다.** 마스크 안을 그 안의 평균색으로 채우면 −9~17%입니다(Block 8 token 130만 37%). 영역 안의 무늬가 값을 만듭니다.
- **마스크의 경계나 위치가 값을 만든 것도 아닙니다.** 같은 마스크로 다른 이미지 8장을 보면 −11~20%입니다. 가장 높은 Block 12 token 123(20%)과 Block 8 token 130(14%)에서는 내용과 무관한 몫이 그만큼 있다고 읽어야 합니다.
- **마스크가 물고기 쪽으로 모이지는 않았습니다.** 마스크 질량 중 검출 박스 안의 비율은 40~66%이고 박스의 면적 비율은 43~60%여서, 차이가 −12~+13%p입니다.

Block 간 비교 그림(`comparison/layers_token_0123_diverse.jpg`)에서 token 123의 남긴 영역이 대상 패치를 덮는 정도는 이미지별로 Block 1에서 83~99%, Block 4에서 8~99%, Block 8에서 5~73%, Block 12에서 2~98%입니다. Block 8·12의 남긴 영역에서는 9장에 공통된 무늬를 찾지 못했습니다.

#### 14.11.4 마스크 설정을 바꿨을 때

같은 11개 feature, 그룹 분산 top-9입니다. 값은 여유가 있는 10개 feature(90장)의 평균입니다.

| 설정 | 목표 달성 / 미달 | 면적 | 유지 | 무작위 위치 유지 | 지웠을 때 하락 | 대상 패치를 덮는 정도 | 무게중심과 대상 패치의 거리 | 같은 마스크를 mean / blur / gray 기준 이미지로 평가한 유지율 |
|---|---|---|---|---|---|---|---|---|
| **기본**: region, mean, 56, σ 8 | 88 / 2 | 4% | 99% | 26% | 35% | 41% | 61 px | 99% / 56% / 96% |
| 격자 28 | 87 / 3 | 5% | 98% | 26% | 36% | 42% | 59 px | 98% / 57% / 96% |
| 격자 112 | 89 / 1 | 4% | 99% | 26% | 35% | 41% | 57 px | 99% / 56% / 96% |
| 격자 224 | 89 / 1 | 4% | 99% | 27% | 36% | 41% | 60 px | 99% / 56% / 95% |
| 다중 해상도 28 → 56 → 112 | 90 / 0 | 3% | 99% | 10% | 36% | 42% | 48 px | 99% / 53% / 96% |
| σ 4 px (예산 0.5~20%) | 90 / 0 | 2% | 100% | 25% | 38% | 36% | 65 px | 100% / 49% / 98% |
| σ 0 (흐림 없음) | 89 / 1 | 3% | 109% | 25% | 29% | 18% | 79 px | 109% / 47% / 101% |
| 기준 이미지 blur | 83 / 7 | 7% | 97% | 16% | 73% | 60% | 56 px | 71% / 97% / 61% |
| `blend` (면적 평균 벌점) | 90 / 0 | 7% | 97% | 39% | 31% | 38% | 60 px | 97% / 64% / 95% |

- **격자 해상도는 결과를 거의 바꾸지 않습니다.** 28 / 56 / 112 / 224에서 면적 4~5%, 유지 98~99%, 대상 패치를 덮는 정도 41~42%입니다. 마스크가 담을 수 있는 가장 작은 구조는 격자가 아니라 흐림 폭(σ 8 px)이 정하기 때문입니다. 224 격자의 마스크도 픽셀 단위의 위치를 말해 주지 않습니다.
- **다중 해상도**는 면적이 가장 작고(3%), 무작위 위치의 유지율이 가장 낮으며(10%), 무게중심이 대상 패치에 가장 가깝습니다(48 px). 미달도 없었습니다.
- **흐림을 끄면(σ 0)** 마스크가 이미지 전체에 흩어진 점이 됩니다. 면적 3%의 점들로 activation이 원본의 109%가 되고, 대상 패치를 덮는 정도는 18%로 떨어집니다. 모델에 대해서는 참인 측정이지만 이미지의 어느 부분도 보여 주지 않습니다. σ 4 px에서는 면적이 2%로 줄면서 덩어리 모양이 유지됩니다.
- **`blend`** 의 면적 7%는 "마스크 값의 평균"이며 이미지 전체를 옅게 남긴 것이어서 다른 줄의 면적과 같은 뜻이 아닙니다. 무작위 위치의 유지율이 39%로 가장 높습니다.
- **기준 이미지가 결과를 바꿉니다.** mean 기준으로 찾은 마스크를 blur 기준(지운 자리를 원본의 흐린 버전으로 채움)으로 평가하면 유지율이 99% → 56%로 내려갑니다. "충분한 영역"은 나머지를 무엇으로 채웠는지에 대한 답입니다. blur 기준으로 최적화하면 면적이 커지고(7%, Block 8 token 123은 17%, Block 8 token 130은 15%), 미달이 늘며(7장), 마스크가 대상 패치에 더 붙고(60%), 지웠을 때의 하락도 커집니다(Block 8 token 123: 25% → 69%, Block 12 token 123: 16% → 25%, Block 12 MLP 123: 3% → 16%). 흐린 이미지에는 색과 큰 구조가 남아 있어 그것만으로 유지되는 몫이 빠지기 때문입니다. 평균의 73%에는 Block 8 token 278의 306%가 들어 있고, 이 feature를 빼면 47%입니다. token 278은 전체를 흐린 이미지에서도 1.8~2.6(원본 2.5)이 나오는데, 마스크 영역만 흐리면 8장 중 7장에서 그보다 더 낮아집니다(0.8~2.2, 그중 4장은 0.8~1.2). 일부만 흐린 입력이 전체를 흐린 입력보다 값을 더 낮추므로, 내용이 사라져서가 아니라 흐린 영역과 선명한 영역이 섞인 입력에 대한 반응입니다. 분모(원본 − 전체를 흐린 이미지, 0.2~0.8)가 작아 비율도 부풀었습니다. blur 기준에서 여유가 없는 9장은 Block 8 token 68의 8장과 token 278의 1장입니다.

실패한 두 방식(`blend`의 균일한 옅은 마스크, σ 0의 점 무늬)의 결과도 `feature_mask/`에 같은 형식으로 남아 있습니다(`…_blend_mean_r56_aa6fa6.jpg`, `…_region_mean_r56_239a2e.jpg`).

#### 14.11.5 internal feature occlusion

3×3 패치 창을 기준색으로 채웠을 때의 하락입니다.

| feature | 최대 하락 | 대상 패치를 가렸을 때 | 최대 하락 위치와 대상 패치의 거리 (패치) | 양의 하락 중 대상 3×3 안 | mask: 대상 패치를 덮는 정도 | mask를 지웠을 때 하락 |
|---|---|---|---|---|---|---|
| Block 1 token 123 | 101% | 101% | 0.2 | 63% | 89% | 88% |
| Block 4 token 123 | 86% | 86% | 0.1 | 58% | 59% | 47% |
| Block 8 token 123 | 102% | 101% | 0.1 | 49% | 24% | 25% |
| Block 12 token 123 | 61% | 59% | 0.4 | 43% | 39% | 16% |
| Block 1 MLP 123 | 100% | 100% | 0.1 | 58% | 91% | 100% |
| Block 4 MLP 123 | 88% | 87% | 0.1 | 55% | 21% | 17% |
| Block 8 MLP 123 | 70% | 70% | 0.1 | 46% | 9% | 19% |
| Block 12 MLP 123 | 48% | 48% | 0.2 | 40% | 11% | 3% |
| Block 8 token 130 | 73% | 73% | 0.1 | 56% | 62% | 39% |
| Block 8 token 278 | 9% | 7% | 1.4 | 24% | 2% | 0% |
| Block 8 token 68 | 0.10 (절댓값, 원본 0.93) | – | 2.8 | 30% | – | – |

- **가장 크게 떨어지는 창은 거의 언제나 대상 패치 위입니다**(거리 0.1~0.4 패치). 모든 Block에서 그 토큰 자리의 픽셀이 가장 필요합니다.
- **깊어질수록 한 창으로 지울 수 있는 몫이 줄고**(token: 101% → 86% → 102% → 61%, MLP: 100% → 88% → 70% → 48%), 하락이 대상 3×3 밖으로 퍼집니다(63% → 43%, 58% → 40%).
- mask와 나란히 놓으면 14.11.3의 차이가 보입니다. Block 12 MLP 123은 대상 패치 둘레를 가리면 48%가 떨어지는데, mask가 남긴 영역은 그 패치를 11%만 덮고 지워도 3%만 잃습니다. 두 방법은 서로 다른 질문에 답합니다(무엇이 있으면 충분한가 / 무엇을 가리면 떨어지는가).
- Block 8 token 278과 68은 어디를 가려도 거의 변하지 않습니다.

#### 14.11.6 letterbox · 위치 · 배경 의존

통제 입력(`--controls`)과 1차의 위치 분석(위치 R² = 패치 위치만으로 설명되는 분산)을 함께 봅니다. 값은 원본 대비 유지율입니다.

| feature | top-9 최대 activation | 전체가 기준색인 이미지의 activation | 위치 R² | 대상 패치가 내용 안 / 검출 박스 안 | 띠 색: 회색 / 검정 / 흰색 | 경계만 흐림 | 한 패치 이동: 같은 자리 / 내용을 따라간 자리 |
|---|---|---|---|---|---|---|---|
| Block 1 token 123 | 0.58 | 0.00 | 1% | 9/9, 8/9 | 100% / 100% / 98% | 96% | 14% / 100% |
| Block 4 token 123 | 0.16 | 0.00 | 9% | 9/9, 9/9 | 100% / 98% / 92% | 92% | 13% / 100% |
| Block 8 token 123 | 0.43 | 0.01 | 12% | 9/9, 5/9 | 100% / 96% / 95% | 87% | 37% / 95% |
| Block 12 token 123 | 5.17 | −0.69 | 10% | 9/9, 5/9 | 100% / 96% / 97% | 96% | 66% / 98% |
| Block 1 MLP 123 | 4.83 | −0.10 | 1% | 9/9, 4/9 | 95% / 144% / 23% | 21% | 34% / 100% |
| Block 4 MLP 123 | 2.50 | −0.05 | 4% | 8/9, 8/9 | 100% / 100% / 93% | 91% | −1% / 100% |
| Block 8 MLP 123 | 2.29 | −0.03 | 18% | 9/9, 8/9 | 100% / 97% / 98% | 98% | 58% / 98% |
| Block 12 MLP 123 | 2.67 | −0.15 | 18% | 9/9, 9/9 | 100% / 99% / 99% | 98% | 71% / 99% |
| Block 8 token 68 | 0.93 | 0.94 | 28% | 2/9, 1/9 | 여유 없음 | 여유 없음 | 여유 없음 |
| Block 8 token 130 | 0.77 | −0.15 | 9% | 9/9, 3/9 | 100% / 100% / 99% | 96% | 51% / 100% |
| Block 8 token 278 | 2.54 | 1.78 | 29% | 0/9, 0/9 | 87% / 80% / 78% | 99% | 36% / −88% |

| feature | 배경(박스 밖)을 지움: 기준색 / blur | 박스 안을 지움: 기준색 / blur | 박스 크기의 무작위 사각형을 지움 |
|---|---|---|---|
| Block 1 token 123 | 77% / 77% | 18% / 19% | 23% |
| Block 4 token 123 | 80% / 79% | 14% / 1% | 12% |
| Block 8 token 123 | 31% / 54% | 5% / 24% | 4% |
| Block 12 token 123 | 71% / 68% | 22% / 37% | 31% |
| Block 1 MLP 123 | 41% / 34% | 58% / 67% | 66% |
| Block 4 MLP 123 | 87% / 88% | 11% / 16% | 16% |
| Block 8 MLP 123 | 86% / 87% | 9% / 50% | 15% |
| Block 12 MLP 123 | 93% / 93% | 1% / 7% | 3% |
| Block 8 token 130 | 45% / 75% | 66% / 79% | 61% |
| Block 8 token 278 | 74% / 73% | 24% / 100% | 28% |

- **Block 8 token 68: 위치·letterbox feature.** 아무 내용이 없는 이미지에서도 0.94가 나오고, top-9의 최댓값(0.93)이 그보다 높지 않습니다. 대상 패치가 이미지 내용 안에 있는 것은 9장 중 2장이고, 나머지는 letterbox 띠 위입니다. 비율을 낼 분모가 없어 절댓값만 기록했습니다.
- **Block 8 token 278: 위치 feature.** 기준 이미지에서 1.78(원본 2.54)이고, 대상 패치가 9장 모두 내용 밖입니다. 입력을 한 패치 옮기면 같은 자리의 값은 36%가 남고 내용을 따라간 자리의 값은 기준 이미지보다도 낮아집니다(−88%). 값이 내용이 아니라 자리에 묶여 있습니다. 띠 색을 바꾸면 78~87%로 내려가 letterbox의 영향도 있습니다. 박스 안을 흐려도 100%가 유지됩니다.
- **Block 1 MLP 123: 위가 어둡고 아래가 밝은 가로 경계이고, top-9에서는 대부분 letterbox가 만든 경계입니다.** 표의 평균(검정 144%, 흰색 23%, 경계 흐림 21%)은 두 종류의 이미지가 섞인 값입니다. 대상 패치가 위쪽 띠 바로 아래에 있는 7장은 띠를 검정으로 바꾸면 153~157%, 흰색으로 바꾸면 0%, 경계 ±7 px만 흐려도 0%입니다. 나머지 2장은 대상 패치가 내용 안의 경계에 있고 띠를 어떻게 바꿔도 99~103%입니다. 검증 split의 top-9에는 대상 패치가 아래쪽 띠 위에 놓인 이미지가 3장 있는데, 여기서는 반대로 흰 띠에서 187~207%, 검은 띠에서 0~3%가 됩니다(14.11.10). 두 경우 모두 경계의 위쪽이 어둡고 아래쪽이 밝을수록 값이 커집니다. 이동하면 값이 내용을 따라갑니다(100%). 방향과 밝기 순서가 정해진 경계에 반응하는 feature이고, 이 데이터에서 그런 경계를 가장 강하게 만드는 것이 전처리의 letterbox입니다.
- **Block 8 token 130: 배경 쪽에서 큰 값.** activation 지도에서 양의 값은 자갈·수초·바닥 같은 배경에, 음의 값은 물고기 몸통과 띠에 있습니다(`comparison/b08_token_0130_diverse.jpg`). 대상 패치가 박스 안에 있는 것은 9장 중 3장이고, 배경을 지우면 45%, 박스 안을 지우면 66%가 남습니다.
- **나머지(feature 123)는 letterbox에 거의 영향받지 않습니다**(띠 색 92~100%, 경계 흐림 87~98%). 한 패치 이동에서 같은 자리의 값이 Block 1·4에서는 −1~14%로 사라지고 Block 8·12에서는 37~71%가 남습니다. 깊은 Block의 값은 한 패치만큼의 이동에 덜 민감합니다.
- **"물고기 영역"에 대해서는 결론을 내지 못했습니다.** 박스 안을 지웠을 때 남는 값(1~22%)은 같은 크기의 무작위 사각형을 지웠을 때(3~31%)와 비슷합니다. 박스가 내용의 43~60%를 차지해, 그만한 사각형은 어디에 두어도 대상 패치를 덮는 일이 많기 때문입니다. 검출 박스는 물고기 영역의 거친 근사이고, 분할 마스크나 부위 주석이 없어서 "물고기의 형태에 반응하는가"는 이 실험으로 가릴 수 없었습니다.

#### 14.11.7 Activation Maximization 변형

시작값 → 최종값(3회 실행의 평균)이고 괄호 안은 **같은 방식으로 잰** 실제 이미지의 최댓값입니다. global은 패치 평균, local은 패치 하나의 값이므로 두 열의 숫자를 서로 비교하면 안 되고, 각각 괄호 안의 값과 비교해야 합니다. 정규화는 따로 적지 않으면 기본값(TV 1.0, L2 0.1, blur σ 0.5를 4 step마다, jitter 8 px)입니다.

| feature | pixel, global (기본) | Fourier, global | Fourier, global, 56 → 112 → 224 | pixel, global, 회색 시작 | pixel, local | Fourier, local | pixel, local, 실제 이미지에서 시작 |
|---|---|---|---|---|---|---|---|
| Block 1 token 123 | 0.01 → 0.04 (0.03) | 0.01 → 0.07 (0.03) | 0.00 → 0.02 (0.03) | 0.01 → 0.05 (0.03) | 0.05 → 0.02 (0.49) | 0.05 → 0.15 (0.49) | 0.52 → 0.00 (0.58) |
| Block 4 token 123 | 0.03 → 0.13 (0.03) | 0.03 → 0.13 (0.03) | 0.02 → 0.11 (0.03) | 0.02 → 0.14 (0.03) | 0.02 → 0.33 (0.10) | 0.02 → 0.28 (0.10) | 0.15 → 0.27 (0.16) |
| Block 8 token 123 | −0.02 → 0.79 (0.07) | −0.02 → 0.91 (0.07) | −0.01 → 0.80 (0.07) | 0.03 → 0.71 (0.07) | −0.03 → 1.93 (0.33) | −0.03 → 1.91 (0.33) | 0.42 → 1.65 (0.43) |
| Block 12 token 123 | 0.33 → 10.87 (2.74) | 0.33 → 11.01 (2.74) | 0.77 → 10.46 (2.74) | −0.02 → 10.10 (2.74) | 0.32 → 16.26 (4.22) | 0.32 → 19.79 (4.22) | 4.95 → 16.23 (5.17) |
| Block 1 MLP 123 | −0.11 → −0.13 (0.15) | −0.11 → 0.33 (0.15) | −0.13 → −0.10 (0.15) | −0.10 → −0.12 (0.15) | −0.13 → −0.10 (2.69) | −0.13 → 1.08 (2.69) | 4.67 → −0.15 (4.83) |
| Block 4 MLP 123 | −0.13 → 0.08 (0.05) | −0.13 → 0.29 (0.05) | −0.08 → 0.20 (0.05) | −0.11 → 0.10 (0.05) | −0.09 → 1.65 (1.57) | −0.09 → 1.35 (1.57) | 2.39 → 1.32 (2.50) |
| Block 8 MLP 123 | −0.15 → 3.47 (0.24) | −0.15 → 3.82 (0.24) | −0.13 → 3.59 (0.24) | −0.13 → 3.43 (0.24) | −0.15 → 7.10 (1.26) | −0.15 → 7.20 (1.26) | 2.21 → 6.72 (2.29) |
| Block 12 MLP 123 | −0.14 → 3.99 (0.48) | −0.14 → 4.77 (0.48) | −0.12 → 4.33 (0.48) | −0.14 → 4.33 (0.48) | −0.11 → 7.76 (2.08) | −0.11 → 8.03 (2.08) | 2.57 → 6.89 (2.67) |
| Block 8 token 68 | 0.79 → 1.15 (0.61) | 0.79 → 1.18 (0.61) | 0.67 → 1.14 (0.61) | 0.93 → 1.17 (0.61) | 0.89 → 1.65 (0.85) | 0.89 → 1.55 (0.85) | 0.93 → 1.56 (0.93) |
| Block 8 token 130 | −0.30 → 0.87 (0.22) | −0.30 → 0.91 (0.22) | −0.31 → 0.89 (0.22) | −0.22 → 0.82 (0.22) | −0.35 → 1.87 (0.67) | −0.35 → 1.81 (0.67) | 0.74 → 1.53 (0.77) |
| Block 8 token 278 | 1.08 → 2.52 (1.01) | 1.08 → 2.59 (1.01) | 1.13 → 2.48 (1.01) | 0.93 → 2.52 (1.01) | 0.89 → 3.86 (1.56) | 0.89 → 4.07 (1.56) | 2.52 → 4.21 (2.54) |

앞쪽 Block의 blur와, MLP neuron의 목적값(GELU 입력 / 출력)을 따로 비교했습니다(pixel, global, 노이즈 시작).

| feature | blur 0.5 (기본) | blur 없음 (`--am-blur 0`) | GELU 출력을 직접 올림 (`--am-raw`) |
|---|---|---|---|
| Block 1 token 123 | 0.01 → 0.04 | 0.01 → 0.37 | – |
| Block 4 token 123 | 0.03 → 0.13 | 0.03 → 0.17 | – |
| Block 1 MLP 123 | −0.11 → −0.13 | −0.11 → 0.84 | −0.11 → −0.07 |
| Block 4 MLP 123 | −0.13 → 0.08 | −0.13 → 0.17 | −0.13 → 0.03 |
| Block 8 MLP 123 | −0.15 → 3.47 | (실행하지 않음) | −0.15 → 3.45 |
| Block 12 MLP 123 | −0.14 → 3.99 | (실행하지 않음) | −0.14 → −0.00 |

- **Block 1에서 기본 설정은 실패합니다.** pixel 매개변수와 blur 0.5로는 MLP 123이 −0.11 → −0.13(꺼진 채), token 123이 0.01 → 0.04입니다. blur를 끄면 0.84와 0.37로 올라갑니다(실제 이미지 최댓값 0.15, 0.03). 4 step마다의 blur가 이 feature가 반응하는 고주파 무늬를 지웁니다(10.5절에서 본 것과 같습니다). 다중 해상도와 회색 시작도 Block 1 MLP 123을 켜지 못했습니다(−0.10, −0.12).
- **Fourier 매개변수는 앞쪽 Block에서만 차이를 냅니다.** 최종값이 Block 1 MLP 123에서 −0.13(pixel) 대 0.33(Fourier, blur는 그대로), Block 4 MLP 123에서 0.08 대 0.29입니다. Block 8·12에서는 pixel보다 1~20% 높은 정도입니다(3.47 / 3.82, 3.99 / 4.77, 10.87 / 11.01). 도달한 값이 비슷하다는 것이지, 그림이 더 해석하기 쉬워졌다는 측정은 아닙니다.
- **실제 이미지에서 시작하면 Block 1·4에서 activation이 오히려 사라집니다.** Block 1 MLP 123: 4.67 → −0.15, Block 1 token 123: 0.52 → 0.00, Block 4 MLP 123: 2.39 → 1.32. 정규화(blur, TV)가 원래 있던 자극을 지우는 속도가 gradient가 올리는 속도보다 빠릅니다. 실패한 실행으로 기록했습니다.
- **local 목표는 global보다 실제 범위에 가깝지만, 깊은 Block에서는 역시 벗어납니다.** Block 4 MLP 123의 local 값(1.35~1.65)은 실제 최댓값(1.57) 근처입니다. Block 12 token 123은 local 16.3~19.8로 실제 최댓값 4.22의 4~5배이고, global 11.0은 2.74의 4배입니다. Block 8 MLP 123의 global 값은 실제 최댓값의 14~16배입니다. 이런 합성 이미지는 실제 이미지가 만드는 범위 밖의 입력이므로, "이 feature가 실제로 반응하는 무늬"가 아니라 "이 값을 가장 크게 만드는 입력"으로 읽어야 합니다.
- **GELU 출력을 직접 올리면 Block 12 MLP 123은 켜지지 않습니다**(−0.14 → −0.00). 꺼진 neuron에서 GELU의 기울기가 0에 가깝기 때문이며 1차에서 본 것과 같습니다. Block 8 MLP 123은 두 방식이 같습니다(3.47 / 3.45).
- 저장한 PNG를 다시 읽어 모델에 넣은 값은 96개 결과(실행 288개) 모두에서 보고한 값과 0.67% 안에서 같았습니다.

#### 14.11.8 ablation과의 관계

Block 안에서 feature를 바꾸고 이후 Block을 다시 계산했을 때 정답 어종의 log-odds 하락입니다(모든 토큰, 괄호 안은 같은 Block의 무작위 feature 20개의 평균). "표본"은 무작위 이미지 64장입니다.

| feature | 0으로 교체: top-9 | 0으로 교체: 표본 | 평균으로 교체: top-9 | 평균으로 교체: 표본 | 분석 집합에서의 평균 / 표준편차 |
|---|---|---|---|---|---|
| Block 1 token 123 | 0.019 (0.006) | 0.001 (0.010) | 0.018 (0.008) | −0.000 (0.002) | 0.01 / 0.03 |
| Block 4 token 123 | 0.002 (0.069) | 0.006 (0.067) | −0.002 (0.079) | 0.006 (0.071) | 0.01 / 0.02 |
| Block 8 token 123 | 0.017 (0.005) | −0.002 (0.009) | 0.017 (0.004) | −0.004 (0.011) | −0.01 / 0.09 |
| Block 12 token 123 | −0.004 (0.016) | 0.009 (0.011) | −0.003 (0.019) | 0.005 (0.013) | 0.64 / 0.87 |
| Block 1 MLP 123 | 0.000 (−0.001) | −0.002 (0.001) | −0.002 (−0.000) | −0.001 (0.001) | −0.10 / 0.11 |
| Block 4 MLP 123 | 0.004 (0.004) | −0.000 (0.005) | −0.001 (0.002) | −0.001 (0.003) | −0.06 / 0.13 |
| Block 8 MLP 123 | 0.016 (−0.007) | 0.002 (0.001) | 0.021 (−0.004) | 0.004 (0.002) | −0.04 / 0.19 |
| Block 12 MLP 123 | −0.001 (0.001) | 0.008 (0.002) | −0.002 (0.000) | 0.006 (0.001) | −0.01 / 0.31 |
| Block 8 token 68 | 1.651 (0.011) | 0.971 (0.016) | 0.808 (0.006) | 0.698 (0.015) | 0.33 / 0.23 |
| Block 8 token 130 | 0.449 (0.007) | 0.292 (0.007) | 0.485 (0.013) | 0.265 (0.012) | 0.00 / 0.15 |
| Block 8 token 278 | 3.890 (0.024) | 4.346 (0.029) | −0.056 (0.017) | −0.007 (0.022) | 0.68 / 0.26 |

- **feature 123은 어느 Block에서도 분류에 거의 영향이 없습니다**(0.02 이하, 무작위 feature와 같은 크기). Block 1 token 123처럼 국소 패턴이 분명하고 충분성·필요성이 모두 확인된 feature도 그렇습니다. 패턴이 뚜렷하게 보인다는 것은 그 feature가 분류에 쓰인다는 근거가 아닙니다.
- **Block 8 token 278: 0 교체의 효과는 전부 상수 성분입니다.** 0으로 바꾸면 3.9~4.3이 떨어지지만(대부분 CLS 토큰: 표본에서 CLS만 0으로 바꿔도 3.97, 64장 중 18장의 예측이 바뀜) 평균으로 바꾸면 −0.06~−0.01입니다. 이미지마다 달라지는 부분은 분류에 쓰이지 않습니다. 픽셀 공간 분석의 결과(위치에 묶인 값, 내용을 가려도 변하지 않음)와 맞습니다.
- **Block 8 token 68: 분류에 쓰이지만 이 분석으로는 무엇을 보는지 알 수 없었습니다.** 평균으로 바꿔도 0.70~0.81이 떨어지고(표본 64장 중 3장의 예측이 바뀜), 그 효과는 patch 토큰 쪽에 있습니다(patch만 평균 교체: 표본 0.699, CLS만: −0.002). 그런데 최대 패치는 9장 중 7장이 letterbox 위이고 기준 이미지와 값이 같아서, 최대 패치를 대상으로 한 픽셀 공간 분석에는 설명할 것이 없었습니다. 분류에 쓰이는 것은 내용 위 패치들에서의 **값의 차이**일 가능성이 있고, 그것을 보려면 대상을 내용 안의 패치(`--patch`)나 "내용 영역의 평균"으로 바꿔야 합니다. 이번에는 하지 않았습니다.
- **Block 8 token 130: 분류에 쓰이고, 배경 쪽 값이 큰 feature입니다.** 평균 교체로 top-9에서 0.49, 표본에서 0.27이 떨어집니다(patch 토큰 쪽). 14.11.6에서 본 것처럼 양의 값은 배경에, 음의 값은 물고기 몸통에 있습니다. 물고기와 배경을 가르는 정보가 분류에 쓰인다고 읽을 수 있지만, 9장과 64장에서 본 것이고 인과적 증명은 아닙니다.
- 세 feature를 함께 바꾸면(`--ablate-joint`, 표본 64장, 무작위 3개 묶음 20개와 비교) 0 교체 5.96(무작위 0.04, 예측 40장 변경), 평균 교체 0.97(무작위 0.04, 예측 3장 변경)입니다.

#### 14.11.9 방법 사이의 일치

패치 격자(16×16)로 줄인 지도 사이의 Spearman 상관, 이미지 9장의 평균입니다.

| feature | raw gradient ~ SmoothGrad | SmoothGrad ~ occlusion | mask ~ occlusion | SmoothGrad ~ mask | activation map ~ occlusion |
|---|---|---|---|---|---|
| Block 1 token 123 | 0.99 | −0.19 | 0.49 | −0.17 | 0.01 |
| Block 4 token 123 | 0.86 | 0.20 | 0.39 | −0.04 | 0.00 |
| Block 8 token 123 | 0.79 | 0.39 | 0.39 | 0.53 | 0.19 |
| Block 12 token 123 | 0.71 | 0.41 | 0.33 | 0.43 | 0.26 |
| Block 1 MLP 123 | 0.88 | 0.17 | 0.51 | 0.08 | −0.07 |
| Block 4 MLP 123 | 0.73 | 0.37 | 0.20 | 0.15 | −0.01 |
| Block 8 MLP 123 | 0.77 | 0.31 | 0.30 | 0.56 | 0.36 |
| Block 12 MLP 123 | 0.68 | 0.56 | 0.41 | 0.57 | 0.33 |
| Block 8 token 68 | 0.66 | 0.24 | – | – | 0.36 |
| Block 8 token 130 | 0.79 | 0.31 | 0.24 | 0.25 | 0.22 |
| Block 8 token 278 | 0.76 | 0.10 | 0.08 | −0.13 | −0.00 |

- raw gradient와 SmoothGrad의 패치 단위 순위는 모든 feature에서 높게 일치합니다(0.66~0.99). 픽셀 단위 cosine이 0.25까지 떨어지는 Block 12에서도 0.68~0.71입니다. 둘은 픽셀 무늬가 다를 뿐 같은 패치들을 가리킵니다.
- **Block 1에서 SmoothGrad와 occlusion의 상관이 0 근처이거나 음수인 것은 불일치가 아닙니다.** 두 지도 모두 대상 패치에서 최대이고(14.11.2, 14.11.5), 나머지 250여 개 패치는 두 지도 모두 0에 가까워 순위가 잡음으로 정해집니다. 국소적인 지도에서는 순위 상관이 좋은 요약이 아닙니다.
- activation map과 occlusion 지도의 상관은 0.36 이하입니다. "어디서 값이 큰가"와 "어디를 가리면 대상 패치의 값이 떨어지는가"는 다른 질문입니다.
- **세 방법이 같은 패턴을 보여 주는가**에 대한 답은 Block에 따라 다릅니다. Block 1에서는 gradient·mask·occlusion이 같은 패치를 가리키고, Activation Maximization(blur 없이)의 합성 이미지도 패치 크기의 고주파 무늬입니다. Block 8·12에서는 gradient와 occlusion은 대상 패치 둘레를, mask는 다른 곳의 작은 영역을 가리키며, 합성 이미지는 실제 범위를 벗어난 입력입니다.

#### 14.11.10 검증 split

`--split val`은 fold 0의 iNat 검증 사진 1,208장(312 그룹, 96종, 서명 `74fcbc1d72`)입니다. 같은 11개 feature의 그룹 분산 top-9에 SmoothGrad, feature mask, occlusion, 통제 입력, ablation을 실행했습니다(`output/feature_patterns_v2/val/`).

이미지의 구분은 다음과 같습니다.

| 구분 | 이번 분석에서 |
|---|---|
| 배포 헤드의 학습에 쓰인 이미지 | 본 분석 집합 23,747장 전부. 배포 헤드(`head.pt`)는 모든 crop으로 학습했습니다 |
| 헤드 학습에서 뺀 이미지 | 검증 split 1,208장. ablation은 이 사진 없이 다시 맞춘 헤드로 계산합니다(배포 헤드가 아님). SmoothGrad·mask·occlusion·통제 입력은 백본만 쓰고 헤드를 쓰지 않습니다 |
| 백본의 사전학습에 쓰인 이미지 | 알 수 없습니다. 백본은 Meta 공개 가중치이고 이 프로젝트의 데이터로 학습한 적이 없지만, 개별 iNat 사진이 사전학습 데이터에 있었는지는 확인할 방법이 없습니다 |
| 처음 보는 수조 환경 | 없습니다. 검증 split은 iNat 사진뿐이고, 따로 떼어 둔 수조 영상이 없어 **실행하지 못했습니다** |

| feature | 목표 달성 | 면적 | 유지 | 무작위 위치 유지 | 지웠을 때 하락 | 대상 패치를 덮는 정도 | occlusion 최대 하락 | 삭제: raw / SmoothGrad / 무작위 |
|---|---|---|---|---|---|---|---|---|
| Block 1 token 123 | 9/9 | 3% | 92% | 6% | 86% | 87% | 102% | 101% / 101% / 14% |
| Block 4 token 123 | 8/9 (미달 1) | 3% | 102% | 35% | 31% | 44% | 80% | 84% / 87% / 20% |
| Block 8 token 123 | 9/9 | 3% | 101% | 19% | 14% | 16% | 88% | 114% / 122% / 46% |
| Block 12 token 123 | 9/9 | 3% | 100% | 36% | 9% | 13% | 50% | 58% / 60% / 23% |
| Block 1 MLP 123 | 9/9 | 5% | 94% | 5% | 100% | 85% | 100% | 100% / 100% / 13% |
| Block 4 MLP 123 | 9/9 | 7% | 104% | 60% | 34% | 32% | 89% | 100% / 100% / 25% |
| Block 8 MLP 123 | 9/9 | 3% | 101% | 31% | 15% | 16% | 72% | 89% / 93% / 22% |
| Block 12 MLP 123 | 9/9 | 3% | 101% | 8% | 10% | 32% | 58% | 90% / 90% / 23% |
| Block 8 token 68 | 0/9 (여유 없음 9) | – | – | – | – | – | 0.04 (절댓값, 원본 0.92) | – |
| Block 8 token 130 | 9/9 | 3% | 99% | 45% | 2% | 13% | 72% | 80% / 84% / 17% |
| Block 8 token 278 | 9/9 | 3% | 101% | 60% | 0% | 2% | 10% | 3% / 9% / −3% |

- **구조는 본 분석 집합과 같습니다.** Block 1은 충분하면서 필요하고(지웠을 때 86~100%, 대상 패치 85~87%), Block 4 이후는 충분하지만 필요하지 않으며(0~34%), occlusion의 최대 하락은 대상 패치 위에서 50~102%입니다. raw gradient와 SmoothGrad의 삭제 실험 차이는 0~8%p입니다.
- **Block 8 token 68·278은 여기서도 위치에 묶여 있습니다.** 68은 기준 이미지 0.93 대 top-9 최댓값 0.92, 대상 패치가 내용 안인 것 1/9, 위치 R² 41%. 278은 기준 이미지 1.78 대 2.46, 내용 안 0/9, 한 패치 이동 시 같은 자리 36% / 따라간 자리 −107%, 위치 R² 36%.
- **Block 1 MLP 123**은 대상 패치가 9장 모두 검출 박스 밖입니다. 박스 밖을 지우면 12%, 박스 안을 지우면 89%가 남습니다. 띠가 있는 8장 중 7장에서 경계를 흐리면 0%가 됩니다. 띠 색의 효과는 대상 패치의 위치에 따라 반대입니다: 위쪽 띠 바로 아래(3장)에서는 검정 168~171% / 흰색 1~3%, 아래쪽 띠 위(3장)에서는 검정 1~3% / 흰색 187~207%. 평균(87% / 100%)만 보면 띠 색이 영향이 없는 것처럼 보이므로 이미지별 값(`val/comparison/b01_mlp_0123_diverse_controls.csv`)을 봐야 합니다.
- **달라진 것**: Block 8 token 130의 mask는 본 집합에서 대상 패치를 62% 덮고 지우면 39%를 잃었지만, 검증 사진에서는 13%와 2%입니다. top-9 이미지가 바뀌면 "충분한 영역"의 성격도 바뀝니다.
- **ablation(검증 사진 없이 맞춘 헤드)**: Block 8 token 68은 평균 교체로 top-9 0.61 / 표본 0.47, token 130은 0.73 / 0.26, token 278은 0.05 / 0.02(0 교체는 2.85 / 3.51)입니다. feature 123은 0.07 이하입니다. 본 집합과 같은 순서입니다.

이 결과가 말하는 것은 "헤드가 보지 않은 iNat 사진에서도 같은 구조가 나온다"까지입니다. 픽셀 공간 분석은 헤드와 무관하고 백본은 어느 쪽 사진으로도 학습한 적이 없으므로, 두 집합의 차이는 일반화의 척도가 아니라 사진 구성의 차이(iNat 사진만 / 수조 영상 프레임이 섞인 전체)입니다. 처음 보는 수조에서의 결과는 알 수 없습니다.

#### 14.11.11 순수 top-9와의 비교

두 선택이 다른 6개 feature입니다(값은 순수 / 그룹 분산).

| feature | 순수 top-9의 그룹 수 | 면적 | 유지 | 지웠을 때 하락 | 대상 패치를 덮는 정도 | occlusion 최대 하락 |
|---|---|---|---|---|---|---|
| Block 1 token 123 | 6 | 4% / 4% | 97% / 96% | 90% / 88% | 91% / 89% | 101% / 101% |
| Block 4 token 123 | 7 | 4% / 4% | 97% / 98% | 59% / 47% | 69% / 59% | 87% / 86% |
| Block 8 token 123 | 7 | 4% / 3% | 100% / 100% | 16% / 25% | 10% / 24% | 94% / 102% |
| Block 8 token 130 | 8 | 5% / 6% | 99% / 99% | 35% / 39% | 56% / 62% | 74% / 73% |
| Block 8 token 278 | 3 | 3% / 3% | 101% / 101% | 0% / 0% | 2% / 2% | 12% / 9% |
| Block 8 token 68 | 6 | 여유 없음 | 여유 없음 | – | – | 0.06 / 0.10 (절댓값) |

결론은 어느 선택에서도 같습니다. 순수 top-9는 같은 영상의 프레임이 여러 장 들어가므로(Block 8 token 278은 9장이 3개 그룹) 9장의 평균이 사실상 더 적은 수의 독립된 이미지에서 나온 값입니다. 보고서와 이 문서의 기본은 그룹 분산 선택입니다.

### 14.12 검증 결과

`python explain_features.py --selftest`는 무작위 300장으로 **62개 항목**을 확인하고 `output/feature_patterns_v2/selftest/selftest.json`에 기록합니다. 2026-12-10 최종 코드로, 다른 작업이 없는 GPU에서 실행해 **62개 모두 통과**했습니다(두 번 실행해 두 번 모두, 183초). 1차의 26개 항목(8절)은 그대로 들어 있고, 아래는 추가된 항목입니다.

| 확인한 것 | 결과 |
|---|---|
| **SmoothGrad** | |
| 복사본 1개, 노이즈 0 = raw gradient | 최대 차이 0.0 |
| 복사본을 32 / 5 / 1개씩 나눠 계산해도 같은 결과 | 최대 차이 3.7e-07 (가장 큰 값 6.4e-02) |
| seed가 다르면 노이즈 표본이 다름 | 다름 |
| mean of magnitudes ≥ \|signed mean\|이고 둘이 다름 | L1 비율 0.695, 위반 없음(1.9e-09) |
| 출력 모양 `[K, 3, 224, 224]`와 `[복사본, K]`, NaN / Inf 없음 | 일치, 0개 |
| 노이즈 복사본마다 최대 패치를 다시 고르지 않고 **준 패치**를 설명 | 준 패치의 값 0.001~0.06, 복사본별 최댓값 0.16~0.18 (서로 다른 값) |
| **feature mask** | |
| 모양 `[K, 1, 224, 224]`, 값이 [0, 1] 안 | 0.036~0.948 |
| 마스크만 최적화됨 (가중치 해시 불변, gradient를 요구하는 파라미터·입력 없음) | 일치 |
| 최적화 중 남긴 면적이 줄어듦 | 마스크 평균 0.500 → 0.053 |
| `met`으로 보고한 곳은 저장된 마스크를 모델에 다시 넣어도 목표 이상 | 4/4, (activation − 목표) / 여유 = 0.03~0.07 |
| 도달할 수 없는 목표는 `not_met` | 원본의 300%를 요구 → 9장 모두 `not_met`, 도달한 값 104%를 기록 |
| 여유가 없으면 `no_margin`, 마스크를 맞추지 않고 비율도 내지 않음 | 일치 |
| `blend` 방식: [0, 1] 안, 돌려준 iterate가 목표를 만족 | 2/2 |
| 마스크 흐림: 한 셀짜리 점은 지워지고 넓은 덩어리는 값을 유지 | 최댓값 0.04 / 1.00 |
| 기록의 상태가 이미지마다 넷 중 하나이고 합이 맞음 | ok 35, not_met 1 (4개 feature × 9장) |
| `ok` = 저장된 마스크로 잰 activation이 목표 이상 | 35 / 36장 (나머지 1장은 `not_met`) |
| 비율은 여유가 있는 이미지에만 있음 | 일치 |
| 최적화된 영역이 같은 모양의 무작위 위치보다 더 유지 | 35장 중 34장 (지웠을 때 더 많이 잃는 것은 24장: 요구 조건이 아니라 기록) |
| 최적화 해상도·그린 해상도·확대 방식·흐림·면적 예산이 기록됨 | 일치 |
| `.npz`: 마스크 `[K, 224, 224]`, 이력 `[step + 1, K]`, 예산별 activation | 일치 |
| **occlusion · 통제 입력** | |
| 창 하나의 하락 = 손으로 그 창을 채운 입력의 activation과의 차 | 0.1501 대 0.1501 |
| 통제 입력: 바꾸지 않은 입력은 대상 activation을 재현 (rel = 1) | 9장 |
| 픽셀 공간 분석의 대상 = 순위에 기록된 최댓값 | 최대 차이 3.8e-06 |
| **Activation Maximization** | |
| pixel과 Fourier 매개변수가 같은 이미지에서 시작 | 최대 차이 1.8e-07 |
| activation이 올라감: pixel / Fourier, global / local, 다중 해상도 (꺼진 채 시작하는 MLP neuron 포함) | Block 6 token 123: −0.05 → 0.35, Block 12 token 123: 0.20 → 8.44, Block 6 MLP 123: −0.09 → 2.46, Block 12 MLP 123: −0.14 → 2.69 등 |
| 실제 이미지에서 시작한 실행도 최적화·기록됨 (증가를 요구하지 않음) | 4개 결과 |
| MLP neuron, local 목표: 보고값이 GELU 뒤의 값 (= 올린 입력의 GELU) | 4개 결과 |
| 저장한 PNG를 다시 읽어 넣으면 보고한 activation이 재현됨 | 최대 차이 0.21% (8비트 반올림) |
| 다중 해상도 결과가 224이고 모든 결과에 실제 이미지 기준선이 있음 | 일치 |
| **저장 · 재개 · 불변 조건** | |
| `--resume`: 같은 설정이면 다시 계산하지 않음 | 일치 |
| `--resume`: 설정이 다르면 다시 계산하고 앞의 변형을 옆에 남김 | 일치 |
| 모델에 hook이 남지 않음 | 0개 |
| 가중치 불변, gradient를 요구하는 파라미터 없음, `head.pt` 불변 | 일치 |
| 모든 분석 뒤 같은 이미지의 embedding 변화 | 0.0 |
| HTML · CSV · 이미지 · 원본 텐서, 방법별 폴더 | 생성됨 |
| `config.json`: 체크포인트 해시, 이미지 집합 서명, 실행별 인자 | 기록됨 |
| `explain_classes.py` 파일 해시 불변 | `11d3e2d8ae6a…` 그대로 |
| 1차 결과 폴더 불변 (모든 파일의 이름·크기·수정 시각) | `output/feature_patterns`: `bd695cec19d7` 그대로 |

전체 실행에서도 실행마다 같은 불변 조건을 확인합니다. 2026-12-10에 `config.json`에 기록된 실행 36개(본 폴더), 검증 split 2개, 노이즈 비교 8개는 모두 가중치 불변, `head.pt` 불변, embedding 변화 0.0, gradient의 NaN / Inf 0개, ablation 뒤 logit 변화 0.0, 지도 최댓값과 순위 점수의 차이 7e-06 이하였습니다.

개발 중에 실제 데이터에서 드러나 고친 것들입니다.

- **마스크 방식 두 번 교체**(14.4절): 면적 평균 벌점은 전체가 옅어진 마스크를, 흐림 없는 이진 틀은 점 무늬를 냈습니다. 둘 다 "목표 달성"으로 보고되는 결과였고, 그림을 보고서야 영역이 아니라는 것을 알았습니다. 손실값과 달성 여부만으로는 잡히지 않는 실패입니다.
- **분모가 없는 비율**: Block 8 token 68에서 유지율이 수백 %로 나왔습니다. 기준 이미지와의 차이가 표준편차의 0.25배보다 작으면 비율을 내지 않도록 했습니다.
- **self test의 float32 허용 오차**: "mean of magnitudes ≥ \|signed mean\|" 검사가 절대 허용 오차 때문에 실패했습니다(값의 크기에 비례하는 허용 오차로 변경).
- **GPU 동시 사용**: self test와 두 실험을 같은 GPU에서 함께 돌리자 메모리가 넘쳐 feature 하나에 12분이 걸렸습니다. 14.13절의 시간은 단독으로 돌린 실행에서 잰 값입니다.

### 14.13 실행 시간과 GPU 메모리

환경은 9절과 같습니다(RTX 3080 10 GB, batch 128). 순위는 1차의 캐시를 읽으므로 0초입니다. feature 하나는 top-9 이미지 9장입니다.

| 실행 | 대상 | 전체 시간 | 내역 | GPU 최대 |
|---|---|---|---|---|
| 본 실행 1 (`--blocks 1 4 8 12 --mode both --features 123 --diverse`, 모든 방법) | feature 8개 | 375.8초 | raw gradient 2.5, SmoothGrad 13.2, mask 208.9, occlusion 11.2, 통제 입력 2.2, Activation Maximization 29.0, ablation 100.9, 패널 3.9 | 3,044 MB |
| 본 실행 2 (`--blocks 8 --mode token --features 68 130 278 --diverse`, 모든 방법 + `--ablate-joint`) | feature 3개 | 144.1초 | SmoothGrad 5.6, mask 66.1, occlusion 5.3, Activation Maximization 12.7, ablation 48.2 | 2,219 MB |
| 순수 top-9 (Activation Maximization 제외) | feature 8 + 3개 | 361.5 + 133.9초 | mask 216.2 + 67.3, ablation 103.6 + 48.6 | 3,155 MB |
| 검증 split (순위 2.3초, 분포 2.2초 포함) | feature 8 + 3개 | 357.3 + 122.7초 | mask 209.8 + 66.3, ablation 106.8 + 37.6 | 3,099 MB |
| mask만, 격자 112 / 224 / 다중 해상도 / `blend` | feature 8개 | 251.3 / 279.3 / 225.9 / 63.4초 | | 3,092 / 3,172 / 3,092 / 594 MB |
| Activation Maximization만 (변형 하나) | feature 8개 | 33~43초 | | 442 MB |
| `--selftest` | 300장 | 183초 | | (기록하지 않음) |

feature 하나당 비용입니다.

| 방법 | 계산량 | 시간 |
|---|---|---|
| raw gradient | backward 9번 | 0.3초 |
| SmoothGrad | 복사본 50 × 9장 = backward 450번 (32개씩) | 1.7초 |
| feature mask (`region`, 격자 56) | 마스크 54개(9장 × 예산 6개)를 한 batch로 300 step + 대조 실험 | 26~27초 (격자 112: 31초, 224: 35초, `blend`: 7초) |
| internal occlusion | 창 256개 × 9장 = forward 2,304번 | 1.4초 |
| 통제 입력 | 이미지당 입력 20여 개 | 0.3초 |
| Activation Maximization | 실행 3개를 한 batch로 256 step | 3.6초 |
| ablation (기본 설정) | forward 9,198번 (9절) | 12.6초 |

- mask가 전체의 절반 이상입니다. 격자 해상도를 올려도 결과가 달라지지 않았으므로(14.11.4) 기본값 56을 유지했습니다.
- 대상 Block까지만 forward합니다(`Net.feat`). 그래서 앞쪽 Block이 빠릅니다. 본 실행 1에서 feature 하나의 모든 방법에 걸린 시간은 Block 1이 22~23초, Block 4가 36초, Block 8이 55~56초, Block 12가 72초였습니다.
- GPU 메모리가 모자라면 SmoothGrad의 복사본 batch, occlusion의 창 batch, mask를 함께 최적화하는 이미지 수를 절반으로 줄여 다시 시도합니다(`guarded`). 이번 실행의 로그에는 줄어든 기록이 없습니다.
- 분포 통과(전체 23,747장을 한 번 forward, 지점당 처음 한 번만 계산해 캐시)는 45~71초로 기록됐지만, 다른 작업과 GPU를 나눠 쓰는 동안 잰 값입니다. 같은 통과가 1차에서는 44.7초였습니다(9절).
- 디스크: `output/feature_patterns_v2/` 전체 약 1.9 GB. Activation Maximization 308 MB, SmoothGrad 230 MB, 검증 split 213 MB, 노이즈 비교 4개 727 MB, mask 166 MB, self test 140 MB, raw gradient 117 MB. gradient 원본 텐서(float32 `[9, 3, 224, 224]`)의 `.npz`가 대부분입니다. `index.html` 368 KB.

### 14.14 연구 질문에 대한 현재 답

feature 11개, top-9 이미지에서 본 것입니다. 전체 feature에 대한 통계가 아닙니다.

| 질문 | 지금 말할 수 있는 것 |
|---|---|
| 어떤 시각 패턴이 내부 feature를 켜는가 | Block 1에서는 패치 크기의 국소 패턴으로 특정됩니다: token 123은 촘촘하게 반복되는 고대비 무늬, MLP 123은 위가 어둡고 아래가 밝은 가로 경계. Block 4 이후의 feature 123은 이번 방법으로 하나의 패턴으로 특정하지 못했습니다 |
| 어느 픽셀이 일관되게 영향을 주는가 | 대상 패치와 그 둘레입니다(occlusion의 최대 하락 위치가 대상 패치에서 0.1~0.4 패치, gradient 상위 10% 칸을 지우면 85~87% 하락). 깊을수록 바깥으로 퍼집니다 |
| 이미지의 어느 부분이면 충분한가 | 면적 3~6%로 93~101%가 유지됩니다. 다만 Block 4 이후에서는 그 영역이 유일하지 않고, 기준 이미지를 바꾸면 달라집니다 |
| 추출한 패턴을 지우면 크게 줄어드는가 | Block 1: 88~100%. Block 4: 17~47%. Block 8·12: 0~39% |
| 같은 feature가 여러 어종에서 같은 패턴에 반응하는가 | Block 1 token 123은 7종 9장에서 같은 종류의 무늬에 반응했고, 그 무늬는 물고기 몸통에도 배경에도 있었습니다. 어종이 아니라 무늬입니다 |
| 경계·색·무늬·부위 중 무엇에 반응하는가 | Block 1: 경계와 무늬. 영역 안을 평균색으로 채우면 유지되지 않으므로 색·윤곽만은 아닙니다. 해부학적 부위에 대해서는 주석이 없어 판단하지 못했습니다 |
| 강하게 켜는 합성 입력을 만들 수 있는가 | 만들 수 있지만 설정에 따라 실패하고(Block 1의 blur), 깊은 Block의 합성 입력은 실제 이미지 범위를 2~16배 벗어납니다 |
| 세 방법이 같은 패턴을 보여 주는가 | Block 1에서만 그렇습니다. Block 8·12에서는 gradient·occlusion과 mask가 서로 다른 곳을 가리킵니다 |
| 앞쪽과 뒤쪽 Block의 차이 | 앞쪽은 국소적이고(한 패치의 픽셀이 값을 정함) 한 패치 이동에 값이 사라집니다. 뒤쪽은 값이 여러 영역에 나뉘어 의존하고 이동에 덜 민감합니다. CNN 논문의 "경계 → 부위 → 물체" 계층을 확인한 것은 아닙니다 |
| 배경·위치·전처리에 반응하는 feature가 있는가 | 있습니다. Block 8 token 68·278(위치·letterbox), Block 1 MLP 123(top-9의 대부분이 letterbox 경계), Block 8 token 130(배경) |
| 찾은 feature가 분류에 중요한가 | feature 123은 어느 Block에서도 아닙니다. Block 8 token 68·130은 평균 교체에서도 log-odds가 0.27~0.81 떨어집니다. token 278은 상수 성분만 쓰입니다 |
| 데이터·모델 개선에 쓸 수 있는가 | 전처리의 letterbox 경계와 위치에 묶인 feature가 있고 그중 하나(68)가 분류에 쓰이므로, letterbox 색·경계를 바꾸는 증강이나 padding 방식이 분류에 미치는 영향을 실험해 볼 근거가 됩니다. 배경에서 값이 큰 feature(130)가 분류에 쓰이는 것은 배경 의존을 점검할 근거입니다. 그 실험 자체는 이번에 하지 않았습니다 |

### 14.15 해석할 때 주의할 점 (추가)

11절의 주의점은 그대로이고, 2차의 방법에 대해 더합니다.

- **feature mask의 "남긴 영역"은 충분성만 말합니다.** "그 영역이 feature가 보는 패턴"이라고 읽으려면 지웠을 때의 하락(필요성)이 함께 커야 합니다. 보고서의 정렬 기준 "제거 하락 − 무작위 제거 하락"이 그 확인용입니다.
- **마스크를 씌운 입력은 모델이 본 적 없는 이미지입니다.** 대부분이 단색이고 작은 조각만 남은 입력에서의 activation이 원본에서의 activation과 같은 이유로 생긴다는 보장이 없습니다. 유지율이 100%를 넘는 경우(σ 0에서 109%)는 그런 입력이 원본보다 값을 더 키울 수 있다는 것을 보여 줍니다.
- **"충분한 영역"은 기준 이미지에 대한 답입니다.** mean 기준의 마스크는 blur 기준에서 56%만 유지합니다(14.11.4).
- **마스크의 윤곽은 흐림 폭(σ 8 px)보다 정밀하지 않습니다.** 224로 그려도, 224 격자에서 최적화해도 마찬가지입니다.
- **SmoothGrad는 노이즈 평균을 낸 국소 민감도입니다.** 더 매끈한 그림이 더 충실한 설명이라는 근거는 이번 측정에서 나오지 않았습니다. σ에 따라 그림이 달라집니다.
- **9장 평균이 두 종류의 이미지를 섞을 수 있습니다.** Block 1 MLP 123의 띠 색 실험처럼 이미지별 값이 0%와 150%로 갈리는 경우가 있습니다. 평균이 이상하면 이미지별 표(`comparison/*_controls.csv`, 카드의 이미지별 수치)를 봐야 합니다.
- **검출 박스는 물고기 영역이 아닙니다.** 박스에는 배경이 들어 있고 물고기가 박스 밖으로 나가기도 합니다. `no_fish` / `no_background`는 "박스 안 / 밖"으로 읽어야 합니다.
- **방법 사이의 순위 상관은 국소적인 지도에서 뜻이 없습니다**(14.11.9).
- **Activation Maximization의 값은 같은 방식으로 잰 실제 이미지 기준선과만 비교합니다.** global과 local의 숫자를 서로 비교하면 안 됩니다.

### 14.16 한계, 실행하지 못한 것, 다음에 할 수 있는 것

실행하지 못했거나 하지 않은 것입니다.

| 항목 | 상태 | 이유 |
|---|---|---|
| 해부학적 부위(눈·지느러미 등)와, 시각 속성이 비슷한 비부위 패턴의 비교 | **실행하지 못함** | 부위 주석과 분할 마스크가 없습니다. 검출 박스로는 부위를 정의할 수 없습니다 |
| 처음 보는 수조 환경에서의 분석 | **실행하지 못함** | 따로 떼어 둔 수조 영상이 없습니다 |
| 백본 사전학습 이미지와의 구분 | **실행하지 못함** | 사전학습 데이터의 구성을 알 수 없습니다 |
| 모든 feature에 대한 픽셀 공간 분석 | 하지 않음 | 계획대로 선택한 11개만 실행했습니다(모든 방법을 켜면 feature당 평균 47초, token feature 4,608개면 약 60시간) |
| 검증 split의 Activation Maximization, 순수 top-9, mask 변형 | 하지 않음 | 그룹 분산 top-9와 기본 mask 설정만 실행했습니다 |
| Block 8·12의 blur 없는 Activation Maximization | 하지 않음 | blur 비교는 Block 1·4에만 실행했습니다(14.11.7의 빈칸) |
| Block 8 token 68의, 내용 안 패치를 대상으로 한 분석 | 하지 않음 | 최대 패치만 대상으로 했습니다. `--patch`로 가능합니다 |
| SmoothGrad의 복사본 수 비교 | 하지 않음 | 50개로 고정하고 노이즈 크기만 바꿨습니다 |

한계입니다.

- **사례 수가 작습니다.** feature 11개, feature당 이미지 9장입니다. Block별 경향은 token / MLP 각 한 개의 번호(123)에서 본 것입니다.
- **마스크는 국소 최적해입니다.** 300 step의 Adam이 찾은 영역이며 가장 작은 충분 영역이라는 보장이 없습니다. 면적 예산이 6개(1~40%)뿐이어서 보고되는 면적은 그 근처 값으로 양자화됩니다. 흐림이 하나 또는 몇 개의 덩어리를 선호하게 만들므로, 넓게 흩어진 증거에 의존하는 feature에는 맞지 않습니다.
- **충분성만 최적화했습니다.** 지웠을 때의 하락은 사후에 잰 값입니다. 필요한 영역을 직접 찾는 최적화(가장 작은 영역을 지워 activation을 없애기)는 구현하지 않았습니다.
- **삭제 실험은 한 가지 설정입니다**(8 px 칸, 상위 10%, mean 기준). 다른 비율·칸 크기·기준 이미지에서는 raw gradient와 SmoothGrad의 순서가 달라질 수 있습니다.
- **occlusion 창은 3×3 패치 하나의 크기뿐**이고, 통제 입력의 이동은 한 패치, 띠 색은 세 가지뿐입니다.
- **대상이 패치 하나입니다.** 이미지 전체에 퍼진 feature나 CLS 토큰의 값은 이 틀로 설명하지 않습니다.
- 12절의 한계(좌표 단위 분석, attention 미분석, 치우친 분석 집합 등)는 그대로입니다. 그중 "입력 gradient는 보정하지 않은 단순 gradient"는 SmoothGrad로 보완했지만, 14.11.2의 결과대로 그것이 더 충실하다고 확인된 것은 아닙니다.

다음에 할 수 있는 것입니다.

- **필요성을 함께 최적화하는 마스크**: 남겼을 때 유지 + 지웠을 때 하락을 한 손실에 넣거나, 삭제 마스크를 따로 최적화.
- **분할 마스크로 물고기 영역 정의**: 검출 박스 대신 분할 모델의 마스크를 쓰면 14.11.6의 "물고기 / 배경" 질문을 다시 물을 수 있습니다. 부위 주석이 있으면 부위 대 비부위 비교가 가능합니다.
- **Block 8 token 68·130을 내용 안 패치 대상으로 재분석**: 분류에 쓰이는 두 feature가 내용 위에서 무엇에 따라 달라지는지.
- **letterbox를 바꾼 입력으로 분류 정확도 확인**: 띠 색·경계 흐림·padding 방식을 바꿨을 때 헤드의 예측이 얼마나 바뀌는지(`--controls`의 입력을 분류 점수에 적용).
- **held-out 수조 영상**을 확보해 같은 분석.
- 12절의 나머지(SAE 방향 분석, attention head, activation patching).

### 14.17 코드 구성 (추가·변경)

여전히 `explain_features.py` 한 파일입니다(1,614줄 → 3,354줄). 13절의 표에 더해지는 부분입니다.

| 부분 | 이름 | 역할 |
|---|---|---|
| 대상 | `target_patches`, `target_of`, `measure`, `ensure_dist`, `dist_summary` | 이미지별 대상 패치와 `a0`, 고정된 패치에서의 activation 측정, 분석 집합의 분포(평균·표준편차·위치별 값) 캐시 |
| gradient | `gradients`, `smoothgrad` | raw gradient, 노이즈 복사본의 signed mean / mean of magnitudes (복사본별 난수, batch 무관) |
| | `grad_field`, `grad_draw`, `grad_row`, `grad_stats`, `deletion` | 보기 7가지, 공통 / 이미지별 척도, 대상 패치 안의 비율, 삭제 실험 |
| | `add_gradient`, `add_smoothgrad` | 계산·저장(`raw_gradient/`, `smoothgrad/`)·기록 |
| mask | `baseline_of`, `mask_target`, `mask_defaults`, `mask_stages`, `mask_tag` | 기준 이미지, 목표값, 방식별 기본 가중치, 다중 해상도 단계, 변형 이름 |
| | `smooth`, `up`, `mask_of`, `tv2` | 마스크의 흐림·확대·total variation |
| | `fit_region`, `fit_blend` | 두 방식의 최적화 (마스크 logit만 변수) |
| | `moved_masks`, `blob_masks` | 무작위 대조 영역 (같은 모양을 옮긴 것 / 같은 히스토그램의 덩어리) |
| | `add_mask`, `mask_views`, `mask_curves`, `small_tiles` | 최적화 → 재측정 → 대조 실험 → 위치 통계 → 그림·`.npz`·기록 |
| occlusion · 통제 | `occlusion_windows`, `occlude`, `add_occlusion` | 3×3 패치 창, 내부 activation의 하락 지도 |
| | `geometry`, `rect_mask`, `add_controls` | 내용 영역·검출 박스, letterbox / 이동 / 배경 / 박스 / 무작위 사각형 입력 |
| 일치 | `pool`, `add_agreement` | 패치 격자로 줄인 지도 사이의 Spearman 상관 |
| Activation Maximization | `Canvas`, `am_value`, `maximize`, `save_am`, `am_conf`, `am_name`, `add_maximization`, `am_tiles` | pixel / Fourier 매개변수, 다중 해상도, global / local 목표, 실제 이미지 기준선, PNG 재평가, 설정별 이름 |
| ablation | `add_ablation`, `joint_ablation` | (1차와 같은 계산) 기록 구조 정리, 여러 feature 동시 교체 |
| 패널 | `panel`, `sheet`, `layer_sheets` | 정렬된 통합 패널(`block_XX/`용 128 px, `comparison/`용 224 px), Block 간 비교 그림 |
| 보고서 | `write_report`, `PAGE`, `compact`, `am_row`, `mask_row` | `summary.csv` / `mask_summary.csv` / `am_summary.csv`, 카드의 방법별 표·정렬·필터 |
| 저장 · 재개 | `short_key`, `keep_earlier`, `load_arrays`, `feature_record`, `write_feature` | 설정 해시, 앞 실행의 결과를 이어 쓰는 조건, 기록 병합 |
| 실행 | `run`, `selftest`, `tree_digest`, `main` | 방법별 단계와 시간·메모리 기록, 62개 항목 self test, 1차 폴더 불변 확인, 명령행 인자 |

바꾸지 않은 것: `Hooks`, `Net`, 순위 계산(`collect`, `ensure_ranks`), `ablate`, `ablation_table`의 계산. 다른 파일은 `.gitignore`(출력 폴더 한 줄)와 `docs/scripts.md`(설명 한 줄)만 고쳤고, `explain_classes.py`와 백본·헤드 가중치는 건드리지 않았습니다.

<a id="v3"></a>
## 15. 3차 개선: guided projection (`--guided`, `--pick`)

- 기준: 2026-12-16 실행 (`output/feature_patterns_v3/`, 분석 이미지 34,960장, 234종). 이미지 집합이 달라져 1·2차의 feature 순위·수치와 직접 비교할 수 없습니다.

### 15.1 왜 ViT 그림만 흐렸나

[ResNet 문서](resnet_feature_visualization.md)의 선명한 그림은 **Guided Backprop** 줄입니다. 이 스크립트에는 일반 gradient와 SmoothGrad만 있었고, ResNet도 일반 gradient로 그리면 잡음처럼 보입니다. 즉 큰 차이는 모델이 아니라 역전파 규칙이었습니다. 여기에 ViT 고유의 이유(14 px 패치 격자, attention으로 넓게 퍼지는 영향)와, feature 123이 반응이 뚜렷하지 않은 유닛이라는 점이 더해졌습니다(새 집합에서 Block 12 MLP 123의 상위 9장 평균 z는 7.9, 그 Block의 중앙값은 17.2).

### 15.2 방법

Guided 규칙을 ViT에 그대로 옮기면 깨끗해 보이지만 깊은 Block에서 틀린 곳을 가리킵니다. Block 12 MLP 518에서 상위 1% 칸을 지웠을 때 activation 하락은 일반 gradient 94%, guided 규칙만 쓴 지도 5%였습니다. 그래서 두 질문을 나눠 답합니다.

| 질문 | 가져오는 곳 |
|---|---|
| **어디** (패치별 비중) | 일반 gradient의 패치별 L1 비율. 모델의 실제 미분 |
| **모양** (패치 안의 픽셀) | guided 역전파: GELU는 양의 신호와 양의 입력만 통과, attention 가중치와 LayerNorm의 scale은 상수로 취급 |

이미지를 한 패치 안에서 7×7가지로 옮겨(2 px 간격) 각각 계산하고, 되돌려서 그 위치의 activation으로 가중 평균합니다. 이미지 구조는 남고 14 px 격자와 패치마다 반복되는 무늬는 사라집니다. 그림은 지도 질량의 70%가 들어가는 가장 작은 정사각형(window)으로 확대해 원본의 같은 영역과 나란히 놓습니다.

`--pick N`은 feature를 번호로 고르는 대신, 상위 이미지의 최대값이 전체 분포에서 가장 두드러지는(평균 z가 큰) N개를 Block마다 고릅니다. 최대 패치가 몇 자리에 몰리거나 절반 넘게 한 행·한 열에 있는 feature는 위치에 묶인 것으로 보고 뺍니다.

### 15.3 실행과 출력

```
python explain_features.py --blocks 2 4 6 8 10 12 --mode both --pick 8 --diverse --guided --out output/feature_patterns_v3
python explain_features.py --blocks 12 --mode mlp --features 1399 --diverse --guided --out output/feature_patterns_v3
```

학습 crop이 바뀌었으므로 기존 폴더(`feature_patterns_v2`)에는 이어 쓸 수 없습니다. `--out`을 지정하세요.

| 파일 | 내용 |
|---|---|
| `guided_projection/<id>_<sel>.jpg` | 논문 배치: 왼쪽 투영, 오른쪽 원본의 같은 영역 |
| `guided_projection/<id>_<sel>_methods.jpg` | 같은 이미지에서 activation map · raw gradient · guided projection · 확대를 줄로 비교 |
| `guided_projection/<id>_<sel>.npz` | 투영(이미지별 최댓값으로 나눈 float16) |
| `index.html` | 카드마다 투영 그림과 수치. 위쪽 `guided` 체크박스로 거르기 |

시간은 feature당 약 2초(9장, Block 12는 약 3초), 순위 계산 63초, 분포 계산 59초이고 GPU 메모리는 최대 1.75 GB입니다. 저장 용량은 feature당 약 10 MB입니다.

### 15.4 결과

`--pick 8`로 고른 96개 feature의 평균입니다. 하락은 지도 상위 1% 칸(8 px)을 레터박스 색으로 지웠을 때 잃은 activation의 비율입니다.

| | raw gradient | guided projection | 윤곽선 대조 | 무작위 칸 |
|---|---|---|---|---|
| 전체 | 92% | 96% | 95% | 5% |
| MLP, Block 12 | 71% | 88% | 90% | 8% |
| token, Block 12 | 87% | 97% | 96% | 5% |

그림에서 읽히는 것의 예입니다. 상위 9장을 눈으로 본 해석이며 대조 실험으로 확인한 이름이 아닙니다.

| 유닛 | 상위 이미지에서 공통으로 강조된 것 |
|---|---|
| Block 6 MLP 1261 | 둥근 점과 고리(가오리의 흰 점, 눈, 빨판) |
| Block 6 MLP 1222 | 가는 세로 막대가 가로선과 만나는 곳 |
| Block 8 MLP 799 | 한 점에서 퍼지는 방사형 줄무늬 |
| Block 8 MLP 844 | 좌우 대칭 구조의 중심(정면 얼굴, 위에서 본 머리, 불가사리) |
| Block 12 MLP 1399 | 사람의 손·손가락·팔다리 |
| Block 12 token 58 | 수초의 잎 |
| Block 12 token 71 | 블루탱의 몸통 무늬 |

### 15.5 해석할 때 주의할 점

- **선의 모양은 상당 부분 사진의 윤곽선입니다.** 네트워크를 쓰지 않는 윤곽선(원본 − Gaussian blur)을 같은 비중으로 채운 대조 지도와의 cosine이 평균 0.73이고, 삭제 실험 점수도 대조 지도와 거의 같습니다(96%와 95%). feature를 구별하는 정보는 **어느 부분이 강조되었는가**에 있습니다. 그림을 feature가 기억하는 무늬의 원형으로 읽으면 안 됩니다.
- token feature에서는 guided 모양이 feature를 거의 구별하지 않습니다. 같은 비중을 주면 다른 feature의 모양과 cosine이 0.96~1.0입니다(Block 4~12, 각 5개). MLP neuron은 0.58~0.86입니다.
- 질감이 없는 부위에 값이 몰린 이미지에서는 점 무늬가 남습니다(Block 12 token 121).
- 카드 제목의 z가 낮은 feature는 이 방법으로도 공통 패턴이 잘 보이지 않을 수 있습니다.

### 15.6 코드

`GuidedGELU` · `frozen_norm` · `frozen_attention` · `guided_feat`(forward 값은 모델과 같고 역전파 규칙만 다름), `guided_projection`(두 지도의 결합과 이동 평균), `mass_window` · `paper_sheet` · `add_guided`(그림·수치·저장), `pick_features`(`--pick`). self test에 9개 항목을 더해 71개이고 모두 통과했습니다.
