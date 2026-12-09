# DINOv2 내부 feature 시각화 (`explain_features.py`)

고정된 DINOv2 ViT-S/14 백본 **안의 feature 하나**가 어떤 이미지 패턴에 반응하는지 보는 분석 스크립트입니다. 방법, 실행법, 검증 결과, 실제 결과에서 본 것, 해석할 때 주의할 점을 정리했습니다.

- 기준: 2026-12-09 실행 결과 (`output/feature_patterns/`, 분석 이미지 23,747장, 215종)
- 작성일: 2026-12-09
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
