# ResNet-50 분류기와 DeconvNet 방식 feature 투영 (`train_crop_backbone.py`, `explain_resnet_features.py`)

기존 DINOv2 ViT-S/14 분류기 옆에 **ImageNet 사전학습 ResNet-50** 분류기를 같은 조건으로 추가하고, ResNet-50 안의 feature map 하나가 어떤 이미지 패턴에 반응하는지를 Zeiler & Fergus(ECCV 2014)의 DeconvNet 방식으로 입력 픽셀까지 되돌려 그리는 분석입니다. 방법, 실행법, 검증, 실제 결과, 한계를 정리했습니다.

- 기준: 2026-12-09–10 실행 결과 (`output/classifier/resnet50_crop/`, `output/resnet50_visualization/`, crop 23,747장, 215종, NVIDIA GeForce RTX 3080)
- 이 문서의 수치는 모두 위 실행에서 실제로 나온 값입니다. 실행별 인자·시간·검사 결과는 `output/resnet50_visualization/config.json`의 `runs`, 검증 결과는 `output/resnet50_visualization/selftest/selftest.json`에 남아 있습니다.
- DINOv2 쪽 분석은 [feature_visualization.md](feature_visualization.md), 스크립트 목록은 [scripts.md](scripts.md)를 참고하세요.
- 이 구현은 논문 알고리즘의 **정확한 재현이 아니라 "ResNet-50에 맞춘 DeconvNet 방식 Feature Projection"** 입니다. 차이는 §6에 적었습니다.

## 1. 요약

| | DINOv2 쪽 (기존, 그대로 유지) | ResNet-50 쪽 (신규) |
|---|---|---|
| 분류기 | `train_crop_classifier.py` → `output/classifier/dinov2_vits14_crop/` | `train_crop_backbone.py` → `output/classifier/resnet50_crop/` |
| 백본 | 고정 DINOv2 ViT-S/14, 384차원 | 고정 torchvision ResNet-50 (`IMAGENET1K_V2`, `fc = Identity`), 2048차원 |
| 헤드 | L2 정규화 → 로지스틱 회귀(C=10, balanced) | 같은 방식, 같은 crop·클래스 번호·분할 |
| 어종 점수 설명 | `explain_classes.py` (occlusion) | `explain_resnet_features.py --species` (같은 occlusion 설정 + feature 투영) |
| 내부 유닛 설명 | `explain_features.py` (gradient, Activation Maximization, ablation) | `explain_resnet_features.py` (DeconvNet 방식 투영, Backprop·Guided Backprop 비교, occlusion, deletion) |

기존 DINOv2 가중치·평가 결과·데이터셋·시각화 결과는 읽기만 하고 수정하지 않았습니다(self test가 파일 해시로 확인, §12).

**핵심 결과**

- **분류는 DINOv2가 모든 평가에서 앞섭니다.** iNat 5-fold top-1은 DINOv2 0.920, ResNet-50 0.745이고, 촬영 단위를 뺀 평가(G5)에서는 0.786 대 0.618입니다(§4).
- **층이 깊어질수록 경계·색 → 무늬 → 부분 → 전체 생김새로 바뀌지만, 어종 하나에만 반응하는 채널은 거의 없습니다.** 촬영 그룹당 1장으로 제한하면 top-9가 2종 이하인 채널은 어느 층에서도 0.4% 이하입니다(§8).
- **투영은 "어디"를 맞게 짚습니다.** 투영이 높게 본 영역 20%를 지우면 뉴런 값이 74–95% 줄고, 같은 면적을 무작위로 지우면 17–35% 줄어듭니다(§9.3).
- **세 역방향 규칙은 크기가 자릿수로 다르고, 작은 영역만 지울 때는 Guided Backprop > Backprop > DeconvNet 순으로 정확했습니다.** 깊은 층의 DeconvNet 투영은 격자 무늬가 얹힌 덩어리여서 논문의 그림처럼 읽히지 않습니다(§8.3, §9).
- **채널 하나가 켜진 곳은 어종 판단의 근거와 거의 겹치지 않습니다.** feature occlusion 지도와 어종 occlusion 지도의 순위 상관은 중앙값 0.08 이하입니다(§9.2, §10.1).
- **검출 박스 쪽으로 모이는 것은 layer4뿐입니다**(이미지 내용 안에서 0.87, 박스 면적 비율 0.72). 다만 박스는 마스크가 아니어서 "물고기를 본다"는 증거로는 약하고, 레터박스 여백에서 켜지는 채널도 있습니다(§10.3).
- **같은 채널이 처음 보는 사진에서도 같은 종에 반응합니다.** layer3·layer4에서 89종 중 91–94%가 학습 쪽의 자기 종 프로필과 가장 잘 맞습니다(우연 1.1%, §11).
- self test 43개가 모두 통과했습니다(§12). 실행하지 않은 것은 §14에 적었습니다.

## 2. 기존 저장소와의 통합

| 파일 | 변경 | 내용 |
|---|---|---|
| `backbones.py` | 수정 | 레지스트리에 `resnet50` 추가, `load_backbone`에 torchvision 분기 추가(가중치 enum에서 전처리 값을 읽음). 다른 백본 항목은 그대로 |
| `train_crop_classifier.py` | 수정(2줄) | `embed_views(df, n_aug, device, key=KEY)`: 임베딩할 백본을 인자로 받음. 기본값이 기존 DINOv2라 기존 동작은 같음 |
| `train_crop_backbone.py` | 신규 | `samples.csv`(읽기 전용)의 crop을 다른 백본으로 임베딩 → 헤드 학습 → 평가 → DINOv2와 비교. `train_crop_classifier.fit / embed_views`를 그대로 사용 |
| `resnet_deconv.py` | 신규 | ResNet-50의 연산별 forward와 그 역연산(투영의 핵심) |
| `explain_resnet_features.py` | 신규 | 순위 매기기, 패널, 세 가지 역방향 규칙 비교, occlusion, deletion, 어종·유사종 분석, HTML/CSV 보고서, self test |
| `.gitignore`, `docs/scripts.md` | 수정 | 출력 폴더 제외, 스크립트 안내 추가 |

재사용한 기존 코드: `fish_crop.classifier_input`(입력 만들기), `backbones.load_backbone`, `train_crop_classifier.fit / embed_views / views_of`, `explain_classes.log_odds / pick / content_rect / korean_names`, `explain_features`의 순위 풀(`new_pools / push / flush / finalize`)과 그리기 도우미. ResNet-50 임베딩은 DINOv2의 `output/classifier_crops/views.npy`와 **따로** `output/backbones/resnet50/classifier_crops/views.npy`에 저장합니다(행 번호는 `samples.csv`의 줄 번호로 같음).

## 3. ResNet-50 구조 (불러온 모델에서 확인한 값)

| 항목 | 값 |
|---|---|
| 모델 | `torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)`, `model.fc = Identity()` |
| 파라미터 | 23,508,032개(fc 제외), buffer(BatchNorm running mean/var 등) 53,173개 |
| 상태 | 전부 고정(`requires_grad=False`), `eval()` — BatchNorm은 running statistics를 쓰고 갱신하지 않음 |
| stem | conv1 7×7 stride 2 padding 3 (64채널) → bn1 → ReLU → max pooling 3×3 stride 2 padding 1 |
| Bottleneck | conv 1×1 → bn → ReLU → conv 3×3(stride) → bn → ReLU → conv 1×1 → bn → (+ skip: identity 또는 1×1 conv + bn) → ReLU |
| block 수 | layer1 3개, layer2 4개, layer3 6개, layer4 3개 |
| 임베딩 | layer4 출력의 공간 평균(global average pooling) = 2048차원 |

224×224 입력에서 실제 forward pass로 확인한 feature map 크기와, 모듈의 kernel·stride·padding에서 계산한 수용영역입니다.

| 읽는 위치 | 모듈 | feature map (C×H×W) | 수용영역 | 뉴런 간격 |
|---|---|---|---|---|
| `conv1` | conv1 → bn1 → ReLU (max pooling 앞) | 64 × 112 × 112 | 7 px | 2 px |
| `layer1.2` (layer1 출력) | `model.layer1[2]` | 256 × 56 × 56 | 35 px | 4 px |
| `layer2.3` (layer2 출력) | `model.layer2[3]` | 512 × 28 × 28 | 91 px | 8 px |
| `layer3.5` (layer3 출력) | `model.layer3[5]` | 1024 × 14 × 14 | 267 px | 16 px |
| `layer4.2` (layer4 출력) | `model.layer4[2]` | 2048 × 7 × 7 | 427 px | 32 px |

**번호 규칙.** layer·block 이름은 torchvision 모듈 이름 그대로입니다(`layer3.5` = `model.layer3[5]`, block은 0부터). 채널 번호와 feature map 위의 (행, 열)도 0부터 세며, 뉴런 (행, 열)의 수용영역 중심은 입력 픽셀 (행 × 간격, 열 × 간격)입니다. `post` = ReLU 뒤 값(다음 연산이 읽는 값, 기본), `pre` = ReLU에 들어가는 값(conv1은 bn1 출력, block은 bn3 출력 + skip). 중간 block은 `--blocks`로 고릅니다.

layer3·layer4의 이론적 수용영역은 224px 입력보다 큽니다. 이 층에서는 뉴런 하나가 이미지 전체를 볼 수 있으므로 패널은 잘라낸 패치 대신 입력 전체를 보여 줍니다.

feature map은 hook 없이 읽습니다. `resnet_deconv.Net.forward`가 모델의 가중치로 conv·BatchNorm·ReLU·max pooling·residual 합을 연산 단위로 직접 실행하고, 그 결과가 모델 자신의 forward와 같은지 `Net`을 만들 때마다 확인합니다. torchvision의 ReLU는 in-place라서 hook으로 ReLU 앞 값을 읽으면 덮어쓰인 값을 읽게 되는데, 이 방식에는 그 문제가 없습니다(self test는 반대로 torchvision 모듈에 hook을 걸어 같은 값이 나오는지 대조합니다).

## 4. 분류 결과: ResNet-50 vs DINOv2

`python train_crop_backbone.py --c-grid 1 100` (로그: `output/resnet50_1_classifier.log`). 두 백본 모두 **같은 행, 같은 클래스 번호, 같은 분할, 같은 헤드 학습법**(L2 정규화 임베딩 → `LogisticRegression(C=10, class_weight="balanced")`, 백본 고정)입니다.

- 데이터: `output/classifier_crops/samples.csv` 23,937행 중 crop 파일이 남아 있는 23,747행(없어진 190행은 모두 COEX crop), 215종. 클래스 번호는 `dinov2_vits14_crop/labels.json`과 같습니다.
- ResNet-50 임베딩: 23,747장 × 5개 view(기본 1 + jitter 4)를 2분 30초에 계산, 2048차원, 저장된 벡터의 L2 norm 0.9997–1.0003.
- 저장한 헤드(`resnet50_crop/head.pt`, 215 × 2048)는 모든 crop으로 학습했고 학습 정확도는 0.9761입니다(DINOv2는 같은 행에서 0.9935).

### 4.1 정확도

| 평가 | 백본 | top-1 | top-5 | macro-F1 |
|---|---|---|---|---|
| **E1** iNat 사진 5-fold(수족관 그룹 단위), 기본 crop | DINOv2 ViT-S/14 | 0.920 ± 0.007 | 0.989 ± 0.003 | 0.912 ± 0.009 |
| | ResNet-50 | 0.745 ± 0.015 | 0.937 ± 0.007 | 0.728 ± 0.013 |
| **E2** + 학습 crop의 jitter view 4개 | DINOv2 ViT-S/14 | 0.925 ± 0.006 | 0.989 ± 0.003 | 0.917 ± 0.009 |
| | ResNet-50 | 0.772 ± 0.016 | 0.948 ± 0.008 | 0.759 ± 0.016 |
| **E3** + COEX crop 전부를 학습에 추가 | DINOv2 ViT-S/14 | 0.913 ± 0.008 | 0.983 ± 0.004 | 0.911 ± 0.013 |
| | ResNet-50 | 0.755 ± 0.012 | 0.934 ± 0.011 | 0.749 ± 0.009 |
| **E4** iNat으로 학습 → COEX 영상 crop 4,463장(47종) | DINOv2 ViT-S/14 | 0.779 | 0.933 | 0.773 |
| | ResNet-50 | 0.583 | 0.832 | 0.528 |
| **G5** 촬영 단위를 통째로 뺀 5-fold (iNat + COEX 영상) | DINOv2 ViT-S/14 | 0.786 ± 0.028 | 0.933 ± 0.023 | 0.813 ± 0.029 |
| | ResNet-50 | 0.618 ± 0.037 | 0.833 ± 0.014 | 0.619 ± 0.013 |
| **R5** G5와 같은 행을 무작위로 나눈 5-fold (누출 있음) | DINOv2 ViT-S/14 | 0.973 ± 0.003 | 0.996 ± 0.001 | 0.961 ± 0.005 |
| | ResNet-50 | 0.914 ± 0.004 | 0.981 ± 0.002 | 0.881 ± 0.007 |

- E1–E4는 기존 `train_crop_classifier.evaluate`의 평가 방식 그대로입니다. 이 스크립트가 다시 계산한 DINOv2 E1·E2는 기존 `output/classifier_crops/eval.json`과 일치합니다(E1 0.9204 / 0.9204, E2 0.9254 / 0.9254). E3는 0.9133 / 0.9143으로 조금 다른데, 그 사이 COEX crop 190장이 디스크에서 빠져 학습 행이 달라졌기 때문입니다.
- **ResNet-50은 모든 평가에서 DINOv2보다 낮습니다.** 어종별로 보면 E1의 96종 중 95종, G5의 133종 중 125종에서 ResNet-50이 더 낮았습니다(G5에서 ResNet-50이 더 높은 종은 6종: 푸른바다거북 0.31 vs 0.13, 철갑상어류 *Acipenser sinensis* 0.60 vs 0.37 등).
- C를 바꿔도 순위는 같습니다: C=1에서 E1 0.658 / G5 0.561, C=100에서 E1 0.761 / G5 0.622 (DINOv2는 0.903 / 0.764, 0.920 / 0.779). 저장한 헤드는 기존 설정과 같은 C=10입니다.

### 4.2 같은 영상의 프레임이 학습·평가 양쪽에 들어가는 문제

COEX crop은 영상에서 뽑은 프레임이라 같은 영상의 프레임끼리 매우 비슷합니다. 기존 평가를 확인한 결과입니다.

- E1–E3는 iNat 사진만 시험에 쓰고 수족관 그룹(`StratifiedGroupKFold`) 단위로 나누므로, 학습·시험 양쪽에 걸친 그룹은 **0개**입니다. E4도 학습(iNat)과 시험(COEX)이 다른 출처입니다. 즉 기존 수치에는 프레임 누출이 없습니다.
- 다만 기존 평가에는 COEX 영상 crop을 **촬영 단위로 떼어 놓은** 시험이 없었습니다. 그래서 원본을 바꾸지 않고 **G5**를 추가했습니다. 단위 = iNat 수족관 그룹, COEX는 "세션 + 영상 라벨"(같은 라벨의 번호만 다른 take는 한 단위로 합침). 웹 사진은 학습에만 쓰고 스크린샷은 제외합니다. 단위가 2개 이상인 133종, 17,427행이 시험 대상이고, 단위가 1개뿐인 종의 4,606행은 시험할 수 없어 학습에만 들어갑니다.
- 같은 행을 무작위로 나눈 **R5**에서는 5개 fold 합계 2,971개 단위가 학습·시험 양쪽에 걸립니다. 이때 COEX 영상 crop의 top-1은 DINOv2 0.989 / ResNet-50 0.971인데, 단위를 떼어 놓은 G5에서는 0.711 / 0.552입니다. **무작위 분할 수치는 같은 영상의 프레임을 다시 맞히는 능력을 재는 것**이므로 일반화 성능으로 쓰면 안 됩니다. G5에서도 iNat 사진은 0.910 / 0.724로 E1과 비슷합니다.

### 4.3 크기와 속도

| | DINOv2 ViT-S/14 | ResNet-50 |
|---|---|---|
| 백본 파라미터 | 22,056,576 | 23,508,032 |
| 헤드 파라미터 (215종) | 82,775 | 440,535 |
| 임베딩 차원 | 384 | 2048 |
| 이미지 1장 지연 (중앙값 / p95) | 3.96 ms / 7.01 ms | 4.78 ms / 8.19 ms |
| 처리량 (batch 64) | 885 장/초 | 1,301 장/초 |
| GPU 메모리: 가중치 / batch 1 최대 / batch 64 최대 | 84.5 / 97.3 / 394.4 MB | 91.6 / 112.0 / 765.3 MB |

RTX 3080, fp32, 입력이 이미 GPU에 있는 상태에서 정규화 + 백본 + L2 + 헤드를 잰 값입니다(batch 1은 200회, batch 64는 30회). PyTorch 기본 설정이라 cuDNN 합성곱은 TF32로 돌았습니다. 이 GPU는 측정 전용이 아니었습니다. 데스크톱 프로그램들과 12월 4일부터 떠 있는 `live_demo.py`가 같은 GPU를 쓰고 있었고(이 분석을 뺀 점유 약 2.1 GB), 따라서 절대값은 참고용이며 두 백본을 같은 조건에서 연달아 잰 상대 비교로 읽어야 합니다. 두 백본 모두 실시간 예측이 캐시된 임베딩의 예측과 64장 중 64장 일치했습니다.

비교 파일: `output/resnet50_visualization/backbone_comparison/`의 `comparison.txt`, `comparison.json`, `per_species.csv`(어종별 정확도), `confusion_<백본>_<E1|G5>.csv`와 `confusion_G5.png`(혼동 행렬), `confusion_pairs.csv`(자주 헷갈리는 쌍), `oof_predictions.csv`(행별 held-out 예측).

## 5. DeconvNet 방식 투영의 구현 (`resnet_deconv.py`)

선택한 activation 하나(또는 feature map 전체)를 네트워크가 forward에서 실제로 쓴 연산을 **거꾸로** 따라 입력 픽셀까지 보냅니다. 역방향 네트워크를 따로 학습하지 않고, 이미지에 필터를 씌우지도 않습니다. 쓰는 것은 forward의 가중치, BatchNorm 통계, max pooling 위치, ReLU 통과 여부뿐입니다.

```
선택한 activation ──▶ (block마다) ReLU 규칙 ─▶ BN 역 ─▶ conv 1×1ᵀ ─▶ ReLU 규칙 ─▶ BN 역 ─▶ conv 3×3ᵀ ─▶ ReLU 규칙 ─▶ BN 역 ─▶ conv 1×1ᵀ ─┐
                              └──────────── skip: 그대로, 또는 BN 역 ─▶ conv 1×1ᵀ ─────────────────────────────────────────────────────────(+)─▶ …
… ─▶ max unpooling(기록한 위치) ─▶ ReLU 규칙 ─▶ BN 역 ─▶ conv 7×7ᵀ ─▶ ÷ std ─▶ RGB 투영 (부호 있음, ReLU 없음)
```

| forward 연산 | 역방향 연산 | 구현 |
|---|---|---|
| convolution | **transposed convolution** — 같은 가중치, stride, padding, dilation, groups. stride 2에서 사라진 한 줄은 `output_padding`으로 복원해 입력 크기를 그대로 맞춤 | `conv_t` (`F.conv_transpose2d`) |
| BatchNorm (eval) | 채널별 배율 `g · γ / √(running_var + eps)`. 건너뛰지 않음 | `bn_t` |
| max pooling 3×3 stride 2 | forward에서 기록한 **switch**(최댓값 위치)로 되돌림. 창이 겹치므로 한 위치가 여러 창의 최댓값이면 신호를 **더함**(`scatter_add_`; `max_unpool2d`는 겹침을 덮어쓰므로 쓰지 않음) | `unpool` |
| residual 합 | 신호를 main branch와 skip branch 양쪽으로 보내고 block 입력에서 **더함**. skip이 1×1 conv + BN이면 그것도 역으로 통과 | `Net.reverse` |
| ReLU | 방법마다 다른 유일한 지점 (아래 표) | `relu_rule` |
| 입력 정규화 `(x − mean) / std` | `÷ std` | `Net.reverse` |

| 방법 | ReLU를 거꾸로 지날 때 | 의미 |
|---|---|---|
| Backprop | `g · (forward 입력 > 0)` | 실제 gradient (autograd와 같음) |
| **DeconvNet** (기본) | `max(g, 0)` | 논문의 규칙. forward에서 꺼져 있던 뉴런도 통과시키고, 음의 신호만 버림 |
| Guided Backprop | `max(g, 0) · (forward 입력 > 0)` | 두 조건 모두 (Springenberg et al., 2015) |

**시작 신호.** 고른 채널 밖은 모두 0입니다. `--target neuron`(기본)은 위치 하나(기본: 그 이미지에서 채널이 가장 높은 곳, 또는 `--position 행,열`), `--target map`은 채널 전체입니다. `--init activation`(기본, 논문 방식)은 관측한 activation 값에서, `--init unit`은 1에서 시작합니다. 시작 신호는 그래프에서 떼어 낸 상수입니다. 뉴런 하나일 때는 activation 시작 = unit 시작 × activation 값이라 그림은 같고 크기만 다릅니다.

**그리기.** 투영은 부호가 있는 RGB 값입니다. `0.5 + 0.5 · P / scale`로 그려 0이 중간 회색, 양수가 밝게, 음수가 어둡게 나오고 R·G·B는 각자 값을 유지합니다. `scale`은 |P|의 99.9 백분위(뉴런 하나일 때는 수용영역 안에서 계산)이며 이미지마다(`--vis-norm image`, 기본) 또는 패널 전체 공통(`shared`)으로 잡을 수 있습니다. 경계 검출·엠보싱 같은 후처리는 없습니다. `--save-raw`로 정규화 전 값을 float32 그대로 저장합니다.

**분석 과정은 그래프가 필요 없습니다.** 역연산을 직접 구현했으므로 전부 `torch.inference_mode()`에서 돌고, autograd는 self test에서 대조할 때만 씁니다.

## 6. 논문(Zeiler & Fergus 2014)과 다른 점

| | 논문 | 이 구현 |
|---|---|---|
| 네트워크 | AlexNet 계열(conv 5층 + pooling 3번), BatchNorm·skip 없음 | ResNet-50: Bottleneck 16개, BatchNorm 53개, residual 합 16번, max pooling 1번 |
| max pooling | 층마다 switch로 unpooling | switch는 stem의 max pooling 하나뿐. 이후의 해상도 감소는 stride-2 convolution이며 switch가 없으므로 transposed convolution이 그대로 되돌립니다(격자 무늬의 원인, §8.3) |
| BatchNorm | 없음 | 선형 부분(채널별 배율)을 역으로 적용. bias·평균 이동은 신호의 기울기가 아니므로 역방향에 나타나지 않음 |
| skip connection | 없음 | 양쪽 branch로 보내고 더함. 논문에 규정이 없어 "연산의 전치"라는 같은 원칙을 적용한 것 |
| 층별 정규화 | local contrast normalization을 역방향에서 생략 | 해당 연산 없음 |
| ReLU | 역방향 신호에 ReLU | 같음(`max(g, 0)`). residual 합 뒤의 ReLU에도 같은 규칙 |
| 마지막 층 | 필터를 뒤집어 적용 | 같음(conv1의 transposed convolution, 그 뒤 ReLU 없음) |
| 이미지 선택 | validation set의 top-9 | 어종과 무관하게 채널 activation의 top-9. 순수 순위와 그룹 분산 순위 두 가지 |
| 학습 | ImageNet으로 학습한 그 네트워크를 그 데이터로 봄 | ImageNet으로 학습한 백본을 **본 적 없는 수족관 crop**으로 봄. 백본은 어류 데이터로 학습되지 않았음 |

따라서 결과 그림은 논문 Fig. 2와 같은 종류의 그림이지만 같은 알고리즘의 재현은 아닙니다. 특히 BatchNorm과 skip을 어떻게 되돌릴지는 논문에 없는 선택입니다.

## 7. 실행 방법

```
# 0) 분류기: 임베딩 → 헤드 → 평가·비교 (약 20분)
python train_crop_backbone.py --c-grid 1 100

# 1) 검증: 작은 예제 + 실제 crop 600장 (약 3분)
python explain_resnet_features.py --selftest

# 2) feature map 분석
python explain_resnet_features.py --layers layer1                       # layer1 출력의 모든 채널
python explain_resnet_features.py --layers layer3 --channels 123        # 채널 하나 (DeconvNet 투영이 기본)
python explain_resnet_features.py --layers layer3 --channels 123 --method deconv
python explain_resnet_features.py --layers layer3 --channels 123 --method all          # Backprop·DeconvNet·Guided BP 비교
python explain_resnet_features.py --layers layer3 --channels 123 --occlusion           # Fig. 6: feature·어종 occlusion
python explain_resnet_features.py --layers layer3 --channels 123 --deletion --del-curve
python explain_resnet_features.py --layers all --top-k 9                # 5개 stage 출력의 모든 채널
python explain_resnet_features.py --layers all --top-k 9 --select both --overview 24   # 순수 + 그룹 분산, 한눈에 보기

# 3) 어종·유사종
python explain_resnet_features.py --species "Amphiprion ocellaris"      # 어종별 Fig. 6 패널 (--species all)
python explain_resnet_features.py --pairs 12                            # 가장 자주 헷갈리는 12쌍
python explain_resnet_features.py --pair "Amphiprion clarkii" "Amphiprion ocellaris"

# 4) 학습에 쓰지 않은 사진
python explain_resnet_features.py --split val --layers all --channels 0-31 --select both
python explain_resnet_features.py --compare-splits                      # train / val / test 채널 프로필 비교

python explain_resnet_features.py --report-only                         # index.html, summary.csv만 다시 만들기
```

| 옵션 | 기본값 | 내용 |
|---|---|---|
| `--layers` | all | `conv1`, `layer1`–`layer4`, `all` |
| `--blocks` | 마지막 block | stage 안의 Bottleneck 번호(0부터), 범위(`0-2`), `all` |
| `--channels` | all | 채널 번호(0부터), 범위(`0-31`) |
| `--position` | 최댓값 위치 | 투영·측정할 뉴런 `행,열`(0부터) |
| `--act` | post | ReLU 뒤(`post`) / 앞(`pre`) |
| `--method` | deconv | `deconv`, `backprop`, `guided`, `all` |
| `--target` / `--init` | neuron / activation | 뉴런 하나·feature map 전체 / activation·unit(`both`) 시작 |
| `--vis-norm` | image | 투영 척도: 이미지별, 패널 공통, 둘 다 |
| `--top-k` | 9 | 패널의 이미지 수 |
| `--select`, `--diverse` | pure | 순수 순위 / 그룹 분산(촬영 그룹마다 1장) / 둘 다 |
| `--split`, `--val-fold`, `--test-fold` | all, 0, 1 | `val`·`test` = iNat fold 0·1, `train` = 나머지. 결과는 `<out>/<split>/` |
| `--source`, `--max-images` | 전체 | 출처(inat·coex·web), 무작위 부분집합 |
| `--batch`, `--device`, `--seed`, `--out` | 64, auto, 42, `output/resnet50_visualization` | CUDA 메모리가 모자라면 batch를 자동으로 절반으로 줄임 |
| `--resume`, `--fresh`, `--save-every` | | 중단된 순위 계산 이어 하기·완료된 패널 건너뛰기 / 캐시 무시 / 체크포인트 간격(초) |
| `--occlusion`, `--occ-window`, `--occ-stride`, `--occ-fill`, `--occ-measure` | 42, 14, mean | 가림창 크기·간격·채움 색, 따라갈 feature 값(max·sum·mean·neuron) |
| `--deletion`, `--del-pct`, `--del-curve`, `--del-blur`, `--del-random`, `--region` | 0.2, –, 12, 5, 14 | 삭제 비율, 곡선용 비율, blur 반경, 무작위 반복 수, 영역 크기(px) |
| `--species`, `--strongest` | –, max | 어종 패널, 가장 강한 채널을 고르는 기준(원값·z) |
| `--pairs N`, `--pair A B`, `--pair-channels`, `--pair-images` | 0, –, 3, 3 | 유사종 비교 |
| `--save-raw / --no-save-raw` | 채널·어종을 지정했을 때만 | 원시 feature map·투영(.npz, float32) 저장 |
| `--overview N`, `--compare-splits`, `--report-only`, `--selftest` | | 한눈에 보기, 분할 간 비교, 보고서만, 검증 |

**이미지 집합이 바뀌면.** 결과 폴더는 한 이미지 집합(crop 경로와 박스의 서명)의 결과만 담습니다. crop이 추가·삭제된 뒤 같은 폴더에 패널을 만들려고 하면 이전 결과와 섞이지 않도록 멈추고 `--out`으로 새 폴더를 지정하라고 알려 줍니다. 이 문서의 수치는 2026-12-09–10의 23,747장에 대한 것입니다.

**실행 구조.** ① 순위 패스: 요청한 모든 위치의 feature map을 **한 번의 forward**에서 읽어, 채널별 top-K(순수·그룹 분산)와 통계만 GPU에서 누적합니다(activation 텐서는 batch가 끝나면 버림). 결과는 `cache/rank_*.npz`에 저장되고 중간 체크포인트에서 이어 할 수 있습니다. ② 패널 패스: 고른 이미지·요청한 채널에 대해서만 역투영·occlusion·deletion을 계산합니다. 채널마다 전체 데이터를 다시 돌리지 않습니다.

**출력** (`output/resnet50_visualization/`)

```
index.html, summary.csv, config.json          보고서(검색·필터·정렬·페이지), 패널별 수치, 실행 기록
conv1/, layer1/ … layer4/block_B/             cNNNN[_pre][_map]_<pure|diverse>.jpg/.json (+ _methods.jpg)
feature_maps/, deconvnet/, backpropagation/, guided_backpropagation/    원시 값(.npz)
occlusion/, deletion/                         Fig. 6 방식 시트·원시 지도, 삭제 실험 표(.csv)·곡선(.png)
species/, pairs/, overview/                   어종별 패널, 유사종 비교, layer별 한눈에 보기
train/, val/, test/                           --split 결과(같은 구조)
backbone_comparison/                          §4의 비교 파일
generalization.csv, generalization_species.csv    --compare-splits
selftest/                                     검증 실행의 출력
```

## 8. 실제 crop에서 본 layer별 feature

`python explain_resnet_features.py --layers all --top-k 9 --select both`를 전체 crop 23,747장(215종, 촬영 그룹 1,907개)에 실행한 결과입니다. 5개 stage 출력의 모든 채널(3,904개)에 대해 순수 순위와 그룹 분산 순위 패널을 하나씩, 모두 7,808개를 만들었습니다. 채널 0–31은 `overview/<위치>_<pure|diverse>.jpg`에 한 장으로 모아 두었습니다(논문 Fig. 2와 같은 배치: 왼쪽 투영 3×3, 오른쪽 이미지 3×3).

### 8.1 수치 (채널에 대한 중앙값 또는 평균)

| | conv1 | layer1.2 | layer2.3 | layer3.5 | layer4.2 |
|---|---|---|---|---|---|
| 채널 수 | 64 | 256 | 512 | 1,024 | 2,048 |
| 채널의 최대 activation (중앙값) | 35.96 | 18.54 | 16.39 | 14.76 | 24.04 |
| 그 값의 z (이미지별 최댓값 분포 기준, 중앙값) | 5.3 | 6.1 | 5.7 | 6.1 | 13.5 |
| feature map이 0이 아닌 이미지 비율 (중앙값) | 1.00 | 1.00 | 1.00 | 1.00 | **0.445** |
| top-9의 어종 수 평균: 순수 순위 / 그룹 분산 | 6.95 / 8.23 | 7.30 / 8.22 | 7.41 / 8.34 | 6.78 / 8.17 | 6.26 / 8.08 |
| top-9의 과(family) 수 평균: 순수 / 그룹 분산 | 6.39 / 7.47 | 6.56 / 7.33 | 6.65 / 7.43 | 6.21 / 7.41 | 5.89 / 7.49 |
| top-9가 2종 이하인 채널: 순수 / 그룹 분산 | 0% / 0% | 2.0% / 0.4% | 1.2% / 0% | 2.8% / 0.2% | 4.2% / 0.1% |
| top-9가 한 촬영 그룹에서만 나온 채널 (순수) | 0% | 0.8% | 0.2% | 0.7% | 0.8% |
| top-9 중 COEX 영상 crop의 비율 (순수) | 0.25 | 0.37 | 0.47 | 0.58 | 0.71 |

기준값: 아무 이미지나 9장을 뽑으면 어종 8.61종·과 8.10개, 서로 다른 그룹에서 1장씩 9장을 뽑으면 8.77종·8.25개입니다(무작위 2만 번). 전체 crop 중 COEX 영상 crop은 70.5%입니다.

### 8.2 눈으로 확인한 패턴 (그룹 분산 top-9, 채널 0–31)

| 위치 | 수용영역 | 보이는 것 | 예 |
|---|---|---|---|
| conv1 | 7 px | 방향이 있는 경계·줄무늬(가로·세로·대각), 색 덩어리(노랑·초록·자홍·보라), 주황–파랑 같은 보색 경계, 중심–주변 점 | 채널 1(가로 줄), 7·9(세로), 2(연두 덩어리), 18·23(주황/파랑 경계) |
| layer1.2 | 35 px | 특정 색의 경계선과 곡선, 가는 선, 점, 그물 무늬 | 채널 16(어두운 바탕의 밝은 점: 그룹 분산 top-9 중 8장이 블랙다이아몬드레이 *Potamotrygon leopoldi*), 11(벌집·그물 무늬: 벌집 곰치, 벵가이카디날), 24(철망·가는 선) |
| layer2.3 | 91 px | 무늬와 부분: 점박이, 줄무늬, 눈, 지느러미 끝, 주황–흰색 띠 | 채널 14(어두운 바탕의 흰 점), 9(줄무늬), 1(주황·노랑 몸의 띠: 클라운피쉬, 나비고기류) |
| layer3.5 | 267 px (이미지 전체) | 몸의 한 부분: 색이 있는 몸 위의 흰 띠 등. 공통점이 분명하지 않은 채널도 많음 | 채널 27(흰 띠: 클라운피쉬 3장, 토마토클라운피쉬, 라쿤 나비고기 2장, 훔볼트펭귄), 8(피라루쿠 2장, 피라냐 2장 외 5종 — 공통점을 한마디로 말하기 어려움) |
| layer4.2 | 427 px (이미지 전체) | 몸 전체의 생김새나 장면: 비슷한 체형·색의 여러 종이 섞임 | 채널 30(몸이 높은 민물고기: 피라냐 4장 + 시클리드 3종), 12(훔볼트펭귄 4장 + 금붕어, 수달 등) |

- **conv1의 투영은 9장이 모두 같습니다.** conv1 뉴런 하나의 투영은 그 7×7 필터에 activation 값을 곱한 것이어서 이미지에 따라 달라지지 않습니다(달라지는 것은 크기뿐). 오른쪽의 이미지 조각이 실제로 무엇에 반응했는지를 보여 줍니다.
- 얕은 층에서 깊은 층으로 갈수록 "경계·색 → 무늬 → 부분 → 전체 생김새"로 바뀌는 흐름은 overview 시트에서 확인됩니다. layer4.2는 이미지의 절반 이상에서 꺼져 있고(0이 아닌 map 44.5%) 가장 강한 값의 z가 13.5로, 가장 선택적인 층입니다.
- layer4.2는 임베딩의 바로 앞이라 채널 하나가 어종 logit에 얼마나 기여하는지 정확히 계산됩니다. top-9 이미지에서 그 채널의 기여는 88%가 양수이지만 크기는 중앙값 0.046(순수 순위)이고, 그 이미지의 2,048개 채널 중 기여 순위의 중앙값은 41위입니다. 채널 하나가 어종 하나를 결정하지 않습니다.

### 8.3 기대와 달랐거나 해석이 애매한 결과

1. **어느 층에도 "어종 검출기"인 채널은 거의 없습니다.** 순수 순위 top-9의 어종 수는 6.3–7.4종으로 무작위(8.6종)보다 조금 적을 뿐이고, top-9가 2종 이하인 채널은 layer4.2에서도 4.2%입니다. 그룹당 1장으로 제한하면 0.1%로 줄어듭니다. 즉 순수 순위에서 한두 종으로 보이는 채널의 대부분은 **같은 영상의 비슷한 프레임이 반복된 것**입니다(예: layer4.2 채널 4는 순수 순위에서 4종·4그룹, 채널 17은 2종·3그룹). 채널 하나를 "○○ 어종 feature"라고 부르려면 그룹 분산 패널을 함께 봐야 합니다. 예외에 가까운 것은 layer1.2 채널 16처럼 그 종만 가진 무늬(검은 몸의 흰 점)가 있는 경우입니다.
2. **얕은 층의 top 이미지는 COEX 영상이 아니라 iNat·웹 사진에 몰립니다.** COEX crop이 전체의 70.5%인데 conv1 top-9에서는 25%, layer1.2 37%, layer2.3 47%, layer3.5 58%이고 layer4.2에서야 71%가 됩니다. 얕은 층의 강한 반응은 어종보다 **사진의 선명도·대비**(정지 사진 대 영상 프레임)를 따라간다는 뜻입니다.
3. **물고기가 아닌 것에 반응하는 채널이 있습니다.** layer2.3 채널 14(흰 점)의 top-9에는 안내판의 QR 코드가 들어 있고, layer1.2 채널 20·22와 layer2.3 채널 28의 top 조각에는 화면의 글자(자막·워터마크)가, layer1.2 채널 24·28에는 철망이 들어 있습니다. layer1.2 채널 13은 그룹 분산 top-9의 최대 위치가 9장 모두 검출 박스 밖(crop 가장자리)입니다. 배경 의존성은 §10.3에서 다룹니다.
4. **layer3·layer4의 DeconvNet 투영은 논문 Fig. 2처럼 알아볼 수 있는 부분 그림이 되지 않습니다.** 뉴런 위치 주변의 덩어리에 규칙적인 격자 무늬가 얹힌 모양입니다. 원인으로 짚을 수 있는 것은 (a) switch가 있는 pooling이 stem의 한 번뿐이고 나머지 해상도 감소가 stride-2 convolution이라 transposed convolution의 격자가 그대로 남는다는 점, (b) DeconvNet 규칙은 forward의 ReLU 상태를 쓰지 않아 신호가 층을 지날수록 커진다는 점입니다(투영 크기의 중앙값: conv1 146 → layer1.2 130 → layer2.3 1.6×10³ → layer3.5 7.7×10³ → layer4.2 6.6×10⁵; §9.1). 논문의 그림과 같은 품질을 기대하면 안 되고, §9의 비교와 occlusion·deletion 수치를 함께 봐야 합니다.
5. **이론적 수용영역과 실제로 쓰는 영역은 다릅니다.** layer3.5·layer4.2의 수용영역은 이미지 전체보다 크지만, 투영 절댓값의 절반은 이미지 픽셀의 4.8%(layer3.5)·8.6%(layer4.2) 안에 있습니다(DeconvNet 기준, §9.1 표).
6. **검출 박스에 대한 집중은 층을 따라 단조롭게 늘지 않습니다.** 이미지 내용(레터박스 여백 제외) 안에서 activation이 박스 안에 있는 비율은 conv1 0.72, layer1.2 0.73, layer2.3 0.72, layer3.5 0.71로 박스 면적 비율(0.72)과 같고, layer4.2에서만 0.87로 올라갑니다(§10.3).
7. **통계 결함을 한 번 고쳤습니다.** 처음 구현에서는 "채널의 최대 위치가 레터박스 여백에 있는 이미지 비율"이 layer4.2에서 62%로 나왔습니다. 확인해 보니 layer4.2 채널은 이미지의 절반 이상에서 map 전체가 0이고, 0뿐인 map의 argmax는 0번 위치(왼쪽 위 모서리 = 여백)를 돌려주기 때문이었습니다. 0뿐인 map을 세지 않도록 고친 뒤 이 값은 7.5%입니다. 현재 결과는 모두 고친 뒤 다시 실행한 것입니다.

## 9. 세 가지 역방향 규칙, occlusion, deletion

채널 0–31(각 stage 출력)을 대상으로 한 실행입니다. 채널 번호에는 순서의 의미가 없으므로 0–31은 임의의 32개와 같습니다.

```
python explain_resnet_features.py --layers all --channels 0-31 --method all --select both --overview 32
python explain_resnet_features.py --layers all --channels 0-31 --method all --select diverse --occlusion --deletion --del-curve
```

### 9.1 Backprop · DeconvNet · Guided Backprop

세 방법은 **같은 이미지, 같은 뉴런, 같은 시작 신호**에서 출발하고 ReLU를 거꾸로 지나는 규칙만 다릅니다. `cNNNN_<pure|diverse>_methods.jpg`가 입력, activation map, 세 투영을 한 장에 나란히 보여 줍니다. 아래는 그림 옆에 남긴 수치입니다(layer마다 패널 64개 = 채널 32개 × 순위 2가지, 패널 안 9장의 중앙값을 다시 패널에 대해 중앙값. 수용영역 안에서 계산).

| | 방법 | conv1 | layer1.2 | layer2.3 | layer3.5 | layer4.2 |
|---|---|---|---|---|---|---|
| 투영의 크기 (\|P\|의 99.9 백분위) | Backprop | 146 | 66 | 36 | 31 | 119 |
| | DeconvNet | 146 | 130 | 1.6×10³ | 7.7×10³ | 6.6×10⁵ |
| | Guided BP | 146 | 36 | 8.7 | 6.7 | 35 |
| \|P\|의 절반이 모인 면적 (수용영역 픽셀 중 비율) | Backprop | 16.3% | 5.5% | 4.2% | 3.2% | 7.0% |
| | DeconvNet | 16.3% | 6.9% | 6.2% | 4.8% | 8.6% |
| | Guided BP | 16.3% | 2.3% | 1.2% | 1.1% | 2.3% |
| \|P\| 중 검출 박스 안 | Backprop | 1.00 | 1.00 | 0.84 | 0.65 | 0.72 |
| | DeconvNet | 1.00 | 1.00 | 0.81 | 0.67 | 0.71 |
| | Guided BP | 1.00 | 1.00 | 0.92 | 0.79 | 0.82 |
| 양수 값의 비율 | Backprop | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| | DeconvNet | 0.50 | 0.41 | 0.33 | 0.24 | 0.20 |
| | Guided BP | 0.50 | 0.51 | 0.50 | 0.47 | 0.45 |
| 픽셀 순위 상관 (Spearman) | DeconvNet–Backprop | 1.00 | 0.83 | 0.92 | 0.94 | 0.82 |
| | DeconvNet–Guided | 1.00 | 0.85 | 0.93 | 0.94 | 0.86 |
| | Backprop–Guided | 1.00 | 0.93 | 0.95 | 0.93 | 0.83 |

- **conv1에서는 세 방법이 같습니다.** 거꾸로 지나는 ReLU가 선택한 뉴런 자신의 것 하나뿐이고, 그 뉴런은 켜져 있으므로 세 규칙이 같은 값을 냅니다.
- **크기가 자릿수로 다릅니다.** DeconvNet은 forward에서 꺼져 있던 뉴런으로도 신호를 보내므로 깊은 층일수록 값이 커집니다(layer4.2에서 Backprop의 약 5,600배). 그래서 세 방법을 한 척도로 그리면(`--vis-norm shared`) Backprop과 Guided BP는 회색으로 사라집니다. 비교 시트는 방법별 척도와 공통 척도를 둘 다 그리고, 각 행에 척도의 중앙값을 적습니다.
- **생김새.** Backprop은 수용영역 안의 고주파 잡음처럼 보이고, DeconvNet은 뉴런 주변의 덩어리에 격자 무늬가 얹히며(음수가 많아 어둡게 보임: 양수 비율 20–41%), Guided BP는 반응을 일으킨 구조의 가는 윤곽선(점의 테두리, 띠의 경계, 눈의 고리)으로 나옵니다. 가장 좁게 모이는 것도 Guided BP입니다(\|P\|의 절반이 수용영역의 1–2%).
- **순위 상관 0.82–0.95는 높아 보이지만 조심해서 읽어야 합니다.** 세 방법 모두 뉴런 중심에서 멀어질수록 값이 작아지므로, 그 공통된 모양만으로도 상관이 높게 나옵니다. feature map 전체를 대상으로 하면(layer3.5 채널 123, `--target map`) 상관은 0.54–0.60으로 내려갑니다.
- **또렷한 그림이 더 충실한 설명이라는 뜻은 아닙니다.** 어느 순위가 feature를 실제로 더 잘 짚는지는 그림이 아니라 §9.3의 삭제 실험으로 판단했습니다.

### 9.2 Occlusion (논문 Fig. 6 방식)

회색 창으로 입력의 일부를 가리고 값의 변화를 지도로 그립니다. 설정은 DINOv2 쪽 `explain_classes.py`와 같습니다: 224px 입력, 42×42 창, 14px 간격, 16×16 = 256 위치, 채움색 = 레터박스 색(ImageNet 평균). 결과 시트는 `occlusion/<위치>_cNNNN_<순위>.jpg`(입력 / 투영 / feature 감소 지도 / 어종 log-odds 감소 지도), 원시 지도는 같은 이름의 `.npz`입니다.

- **A. feature occlusion**: 고른 채널·고른 뉴런을 고정하고, 창 위치마다 그 값이 얼마나 줄어드는지.
- **B. classification occlusion**: 같은 창에서 정답 어종의 확률·logit·log-odds와 예측이 어떻게 바뀌는지(헤드는 `resnet50_crop/head.pt`).
- **C. 대응**: A 지도, B 지도, 투영(\|P\|를 14px 영역으로 평균)의 관계. 상관은 이미지 내용 안의 영역에 대한 Spearman입니다.

layer마다 이미지 288장(채널 32개 × 그룹 분산 top-9)의 결과입니다.

| | conv1 | layer1.2 | layer2.3 | layer3.5 | layer4.2 |
|---|---|---|---|---|---|
| A: 가장 해로운 창에서 feature 감소 (중앙값) | 92% | 99.7% | 100% | 98% | 100% |
| A: 감소가 50% 이상인 이미지 | 97% | 100% | 100% | 99% | 98% |
| B: 가장 해로운 창에서 log-odds 감소 (중앙값) | 1.14 | 1.17 | 1.19 | 1.32 | 1.30 |
| B: 예측이 바뀌는 창 위치 | 1.9% | 1.5% | 1.5% | 1.3% | 0.9% |
| B: 예측이 한 번이라도 바뀌는 이미지 | 19% | 23% | 19% | 18% | 15% |
| C: feature 지도 ↔ class 지도 순위 상관 (중앙값) | 0.02 | 0.08 | 0.01 | 0.04 | −0.04 |
| C: 그 상관이 0.3보다 큰 이미지 | 20% | 17% | 9% | 16% | 22% |
| C: 가장 민감한 창이 서로 같은 이미지 | 0.7% | 1.0% | 0.7% | 2.4% | 4.5% |
| C: 투영 ↔ feature 지도 순위 상관 (중앙값) | 0.28 | 0.54 | 0.57 | 0.41 | 0.48 |
| C: 투영 ↔ class 지도 순위 상관 (중앙값) | 0.01 | 0.06 | 0.02 | 0.07 | 0.09 |
| feature 감소 중 검출 박스 안 | 0.93 | 0.90 | 0.80 | 0.74 | 0.81 |
| class 감소 중 검출 박스 안 | 0.84 | 0.83 | 0.82 | 0.83 | 0.82 |
| 박스 면적 비율 (이미지 내용 대비) | 0.74 | 0.72 | 0.72 | 0.72 | 0.73 |

- **A.** 어느 층에서든 42px 창 하나로 뉴런의 값을 거의 0으로 만들 수 있습니다. 얕은 층은 수용영역이 창보다 작으니 당연하지만, 수용영역이 이미지 전체보다 큰 layer3.5·layer4.2에서도 그렇습니다. 깊은 층의 뉴런도 이미지의 좁은 한 곳에 의존한다는 뜻이고, §8.3의 5번(투영이 좁은 영역에 모임)과 같은 결론입니다.
- **투영은 feature occlusion 지도와 같은 곳을 가리킵니다**(순위 상관 0.28–0.57). 논문이 Fig. 6에서 보인 "투영이 가리키는 곳을 가리면 그 feature가 꺼진다"가 이 구현에서도 성립합니다. conv1의 상관이 낮은 것은 수용영역(7px)이 영역 하나(14px)보다 작아 대부분의 영역이 0으로 동점이기 때문입니다.
- **C. 임의의 채널 하나는 분류기가 보는 곳을 알려 주지 않습니다.** feature 지도와 class 지도의 상관은 중앙값이 0 근처이고, 가장 민감한 창이 일치하는 이미지는 1–5%입니다. 채널 0–31은 어종과 무관하게 고른 채널이므로 예상할 수 있는 결과입니다. 어종 점수에 실제로 쓰이는 채널로 같은 비교를 한 것이 §10.1입니다.
- 어종 점수의 근거(class 감소)는 박스 면적 비율(0.72–0.74)보다 박스 안에 더 많이 있습니다(0.82–0.84).

### 9.3 Deletion test

투영을 14px 영역 단위의 relevance(\|P\|를 RGB로 더해 영역 평균)로 바꾸고, 이미지 내용 안의 영역 중 **relevance 상위 k%**, **하위 k%**, **무작위 k%**(5세트)를 같은 면적만큼 blur(반경 12)로 바꾼 뒤 feature와 어종 log-odds의 변화를 잽니다. 레터박스 영역은 지우지도 세지도 않습니다. 순위는 다섯 가지입니다: 세 투영, feature occlusion 지도, class occlusion 지도. 표·곡선은 `deletion/<이름>.csv`, `.png`에 있습니다.

**k = 20%, 뉴런 하나의 값(상대 감소, 1 = 사라짐)**, layer마다 288장:

| 지운 영역 | conv1 | layer1.2 | layer2.3 | layer3.5 | layer4.2 |
|---|---|---|---|---|---|
| 무작위 20% | 0.17 | 0.19 | 0.19 | 0.19 | 0.35 |
| DeconvNet 상위 20% | 0.83 | 0.82 | 0.74 | 0.82 | 0.95 |
| Backprop 상위 20% | 0.83 | 0.82 | 0.74 | 0.82 | 0.95 |
| Guided BP 상위 20% | 0.83 | 0.82 | 0.74 | 0.83 | 0.96 |
| feature occlusion 상위 20% | 0.83 | 0.82 | 0.74 | 0.82 | 0.96 |
| 세 투영의 하위 20% | 0.00 | 0.00 | 0.00 | 0.00 | −0.01 |
| 상위 > 무작위인 이미지 (DeconvNet) | 99.7% | 98.6% | 97.9% | 95.8% | 98.6% |

- **투영이 짚은 영역을 지우면 feature가 74–95% 줄고, 같은 면적을 무작위로 지우면 17–35%, 투영이 낮게 본 영역을 지우면 0%입니다.** 이미지의 96–100%에서 상위 영역이 무작위보다 해롭습니다. 투영은 "어디"에 대해서는 실제 원인을 짚습니다.
- blur는 정보를 완전히 지우지 못해서 상위 20%를 지워도 값의 5–26%가 남습니다.
- **20%에서는 세 방법이 구분되지 않습니다.** 뉴런 하나가 의존하는 영역이 좁아서 20%면 어느 순위든 그 영역을 다 덮기 때문입니다. conv1·layer1.2·layer2.3은 5%에서도 같습니다(수용영역이 14px 영역 몇 개에서 수십 개 크기).

**작은 삭제 비율에서의 방법 비교** (feature의 상대 감소):

순수 top-9(채널 0–31, layer마다 288장)에서 이미지 내용의 1–20%만 지운 실행입니다. 1%는 14px 영역 약 2개, 2%는 3–4개, 5%는 8–9개에 해당합니다.

```
python explain_resnet_features.py --layers layer2 layer3 layer4 --channels 0-31 --select pure --method all --deletion --del-pct 0.02 --del-curve 0.01 0.05 0.1 0.2
```

| 층 | 지운 비율 | 무작위 | DeconvNet | Backprop | Guided BP | Guided − DeconvNet (95% 구간) | Guided가 더 큰 / 작은 이미지 |
|---|---|---|---|---|---|---|---|
| layer2.3 | 1% | 0.01 | 0.55 | 0.64 | 0.68 | +0.14 (+0.09 ~ +0.18) | 42% / 11% |
| | 2% | 0.02 | 0.69 | 0.72 | 0.74 | +0.04 (+0.02 ~ +0.08) | 34% / 21% |
| | 5% | 0.06 | 0.73 | 0.73 | 0.73 | −0.00 (−0.01 ~ +0.00) | 24% / 34% |
| | 20% | 0.19 | 0.75 | 0.75 | 0.75 | −0.00 (−0.00 ~ +0.00) | 15% / 16% |
| layer3.5 | 1% | 0.01 | 0.32 | 0.38 | 0.46 | +0.14 (+0.11 ~ +0.16) | 58% / 20% |
| | 2% | 0.01 | 0.47 | 0.55 | 0.64 | +0.17 (+0.13 ~ +0.21) | 66% / 24% |
| | 5% | 0.05 | 0.71 | 0.72 | 0.76 | +0.05 (+0.02 ~ +0.08) | 45% / 33% |
| | 10% | 0.10 | 0.80 | 0.80 | 0.82 | +0.01 (−0.00 ~ +0.03) | 40% / 40% |
| | 20% | 0.21 | 0.83 | 0.83 | 0.83 | +0.00 (−0.01 ~ +0.01) | 35% / 35% |
| layer4.2 | 1% | 0.02 | 0.22 | 0.33 | 0.41 | +0.19 (+0.14 ~ +0.24) | 68% / 27% |
| | 2% | 0.04 | 0.40 | 0.46 | 0.59 | +0.19 (+0.13 ~ +0.24) | 64% / 31% |
| | 5% | 0.09 | 0.69 | 0.72 | 0.86 | +0.16 (+0.12 ~ +0.20) | 57% / 20% |
| | 10% | 0.17 | 0.89 | 0.87 | 0.94 | +0.05 (+0.02 ~ +0.08) | 33% / 17% |
| | 20% | 0.32 | 0.96 | 0.95 | 0.97 | +0.01 (−0.00 ~ +0.02) | 16% / 10% |

구간은 채널 32개를 단위로 한 bootstrap(5,000회)입니다. 순수 top-9는 같은 영상의 비슷한 프레임이 겹치므로 이미지 288장을 독립 표본으로 보지 않았습니다.

- **작은 비율에서는 Guided BP > Backprop > DeconvNet 순으로 feature를 더 많이 지웁니다.** 차이는 깊은 층에서 크고(layer4.2의 5%에서 0.86 대 0.69) 구간이 0을 포함하지 않습니다. 10–20%로 가면 세 방법이 같은 영역을 다 덮어 차이가 사라집니다.
- 그룹 분산 top-9에서도 방향이 같습니다(5%: layer3.5에서 DeconvNet 0.70 / Backprop 0.72 / Guided 0.77, layer4.2에서 0.71 / 0.74 / 0.86). 같은 5%에서 feature occlusion 지도로 고른 영역은 0.76·0.88로 Guided BP와 비슷합니다. occlusion 지도는 이미지마다 forward 256번, 투영은 역방향 1번이 듭니다.
- **즉 이 실험에서는 가장 또렷한 Guided BP가 "어디"를 가장 정확히 짚었고, 논문의 방식인 DeconvNet 규칙이 가장 덜 정확했습니다.** 이 결론은 그림의 선명함이 아니라 삭제 결과에서 나온 것입니다. DeconvNet 투영은 격자 무늬와 함께 넓게 퍼져서(\|P\|의 절반이 모인 면적 4.8–8.6%, Guided BP는 1.1–2.3%) 14px 영역 순위가 흐려진 것으로 보입니다.
- 읽을 때의 제한: relevance를 "\|P\|의 14px 영역 평균"으로 정한 한 가지 방식에서의 결과이고, 재는 것은 뉴런 하나의 값입니다. 어느 방법이 feature의 "무엇"을 더 잘 그리는지, 어종 판단을 더 잘 설명하는지는 이 표가 말해 주지 않습니다.

**어종 점수에 미치는 영향** (k = 20%, log-odds 감소): 임의 채널의 투영 상위 영역을 지웠을 때 0.85–1.15로 무작위(0.77–1.14)와 같은 수준이고, 상위가 무작위보다 해로운 이미지는 46–58%로 반반입니다. 반면 class occlusion 지도의 상위 20%를 지우면 2.64–2.78 줄고 94–96%의 이미지에서 무작위보다 해롭습니다. 즉 **삭제 실험 자체는 어종 근거를 가려낼 수 있고, 임의 채널의 투영이 어종 근거가 아닐 뿐입니다**(§9.2의 C와 같은 결론).

**feature map 전체를 대상으로** (`--target map`, 값 = map의 합):

채널 0–7(layer1.2–layer4.2, 그룹 분산 top-9, layer마다 72장)에서 뉴런 하나 대신 채널의 map 전체를 시작점으로 삼은 실행입니다. occlusion·deletion이 재는 값도 map의 합입니다.

```
python explain_resnet_features.py --layers layer1 layer2 layer3 layer4 --channels 0-7 --target map --method all --select diverse --occlusion --deletion --del-curve
```

| | layer1.2 | layer2.3 | layer3.5 | layer4.2 |
|---|---|---|---|---|
| occlusion: 가장 해로운 창에서 map 합 감소 (중앙값) | 6% | 12% | 32% | 86% |
| 삭제 20%: 무작위 | 0.03 | 0.03 | 0.13 | 0.27 |
| 삭제 20%: DeconvNet 상위 | 0.11 | 0.11 | 0.47 | 0.77 |
| 삭제 20%: Backprop 상위 | 0.10 | 0.10 | 0.46 | 0.78 |
| 삭제 20%: Guided BP 상위 | 0.13 | 0.14 | 0.53 | 0.79 |
| 삭제 20%: feature occlusion 상위 | 0.08 | 0.11 | 0.54 | 0.86 |
| 삭제 20%: 세 투영의 하위 | −0.05 | −0.07 ~ −0.08 | −0.04 ~ −0.06 | −0.05 ~ −0.06 |
| 상위 > 무작위인 이미지 (DeconvNet / Backprop / Guided) | 85% / 86% / 90% | 78% / 71% / 92% | 99% / 96% / 99% | 92% / 93% / 96% |
| 투영 ↔ feature occlusion 지도 순위 상관 (중앙값) | 0.66 | 0.70 | 0.61 | 0.36 |
| 방법 간 픽셀 순위 상관 | 0.44–0.61 | 0.54–0.66 | 0.67–0.75 | 0.77–0.80 |
| \|P\|의 절반이 모인 면적 (DeconvNet / Backprop / Guided) | 17% / 16% / 10% | 12% / 11% / 7% | 10% / 8% / 3% | 10% / 6% / 3% |

- **얕은 층의 map은 한 곳을 가려서는 꺼지지 않습니다.** layer1.2·layer2.3의 채널은 이미지 곳곳에서 켜지므로 42px 창 하나로는 합이 6–12%만 줄고, 상위 20%를 지워도 10–14%만 줄어듭니다(그래도 무작위의 약 4배). layer4.2는 창 하나로 86%가 줄어, 깊은 층의 map은 사실상 한 곳에서만 켜진다는 것을 다시 보여 줍니다.
- **하위 영역을 지우면 map의 합이 오히려 늘어납니다**(−0.04 ~ −0.08). blur가 정보를 지우기만 하는 것이 아니라 새 반응(흐려진 영역의 경계 등)을 만든다는 뜻입니다. feature occlusion 지도의 하위 20%를 지우면 layer4.2에서 합이 66% 늘어납니다. 이 영역은 가리면 값이 **오르는** 곳이기 때문입니다.
- **map 전체에서는 세 방법이 서로 덜 닮습니다**(순위 상관 0.44–0.80, 뉴런 하나일 때 0.82–0.95). 뉴런 하나일 때 상관을 끌어올리던 "중심에서 멀수록 작아지는 공통 모양"이 없기 때문입니다. 여기서도 Guided BP가 가장 좁게 모이고 삭제 효과가 조금 더 큽니다.
- 채널 8개, 이미지 72장의 결과라 방향만 참고할 수 있습니다.

### 9.4 한 채널을 여러 각도로: layer3.5 채널 123

`--layers layer3 --channels 123`에 옵션을 바꿔 가며 실행한 결과입니다(`layer3/block_5/c0123_*`, 원시 값은 `feature_maps/`, `deconvnet/`, `backpropagation/`, `guided_backpropagation/`).

- 그룹 분산 top-9: 라쿤 나비고기, 브라운탱 *Zebrasoma scopas*, 쓰레드핀버터플라이피쉬 2장, 클라키클라운피쉬 2장, 금붕어, 샛별돔 *Dascyllus trimaculatus*, 장구애비(7종). 공통된 생김새를 한마디로 말하기 어려운 채널입니다. 임의로 고른 번호라서 "잘 보이는 예"가 아니라는 점이 오히려 전형적입니다.
- **top-9와 평소의 반응은 다릅니다.** top-9에서는 최댓값이 물고기 위에 있지만(값 11.3–13.5), 전체 이미지에서 이 채널의 이미지별 최댓값은 평균 5.9이고 **82%의 이미지에서 최대 위치가 레터박스 여백**입니다(activation의 57%가 여백, 기대값 36%). top-9 패널은 분포의 꼬리만 보여 준다는 점을 기억해야 합니다.
- 세 방법(한 뉴런): 크기 Backprop 55 / DeconvNet 1.9×10⁴ / Guided 8.4, \|P\|의 절반이 모인 면적 4.9% / 5.6% / 2.1%, 순위 상관 0.92–0.94.
- occlusion: 가장 해로운 창에서 feature −72%(9장 평균), 투영 ↔ feature 지도 상관 0.68, feature 지도 ↔ class 지도 상관 0.17.
- deletion: 상위 5%에서 DeconvNet 0.81 / Backprop 0.75 / Guided 0.77 / 무작위 0.07, 상위 20%에서 0.88 / 0.87 / 0.88 / 무작위 0.29. 9장 모두에서 상위가 무작위보다 해롭습니다.
- `--init unit`: 뉴런 하나일 때는 activation 시작 = unit 시작 × activation 값이므로 그림은 같고 척도만 다릅니다(비교 시트의 아래쪽 행).
- `--target map`(채널 전체): 투영이 map이 켜진 모든 곳으로 퍼지고(\|P\|의 절반이 이미지의 13.9%, 한 뉴런일 때 5.6%), 방법 간 순위 상관은 0.54–0.60으로 내려갑니다. map의 합은 창 하나로 17%만 줄고(뉴런 하나는 72%), 투영 상위 20%를 지우면 DeconvNet 0.24 / Backprop 0.22 / Guided 0.20, 무작위 0.04입니다.
- `--act pre`(ReLU 앞): 최댓값이 양수라 top-9와 값이 post와 같습니다. pre는 음수 영역까지 map에 보인다는 점만 다릅니다.
- `--blocks 0-4`(layer3의 다른 Bottleneck): 같은 채널 번호 123의 top-9가 block 1–5에서 서로 겹치고(샛별돔, 쓰레드핀버터플라이피쉬, 브라운탱), 여백에서 최대가 나오는 비율도 78–82%로 같습니다. skip connection이 채널을 그대로 넘기므로 한 stage 안에서는 채널 번호가 같은 feature를 가리킵니다. block 0(stage의 첫 block, skip이 1×1 conv)만 top-9가 다릅니다.

## 10. 어종, 유사종, 배경

### 10.1 어종별 패널 (`--species`)

```
python explain_resnet_features.py --species "Amphiprion ocellaris"
python explain_resnet_features.py --species all
```

어종마다 어종 점수(log-odds)가 높은 crop을 촬영 그룹당 1장씩 먼저 골라 최대 9장을 싣고, crop마다 **layer4.2에서 가장 강하게 켜진 채널**(기본: 최댓값 기준, `--strongest z`: 그 채널의 평소 값 대비)을 고릅니다. 그 채널·뉴런을 고정한 채 투영, feature occlusion 지도, 어종 log-odds occlusion 지도, 삭제 실험을 한 장(`species/NNN_<학명>.jpg`)에 그립니다. 215종, crop 1,934장의 결과입니다.

| | 값 |
|---|---|
| 가장 강한 뉴런이 검출 박스 안 / 레터박스 여백 | 95.9% / 1.2% |
| A: 가장 해로운 창에서 feature 감소 (중앙값, 5–95%) | 82% (42–100%) |
| B: 가장 해로운 창에서 log-odds 감소 (중앙값, 5–95%) | 1.38 (0.63–3.01) |
| B: 창 하나로 예측이 바뀌는 crop | 2.1% |
| C: feature 지도 ↔ class 지도 순위 상관 (중앙값, 5–95%) | 0.08 (−0.49–0.61) |
| C: 가장 민감한 창이 서로 같은 crop | 9.0% |
| 투영 ↔ feature 지도 / 투영 ↔ class 지도 순위 상관 (중앙값) | 0.50 / 0.18 |
| feature 감소 / class 감소 중 검출 박스 안 (박스 면적 비율 0.73) | 0.89 / 0.84 |
| 삭제 20%, log-odds 감소: 투영 상위 / 하위 / 무작위 | 1.99 / 1.05 / 1.41 |
| 삭제 20%, 투영 상위가 무작위보다 해로운 crop: feature / 어종 | 98.8% / 64.4% |
| 삭제 20%, class occlusion 상위: log-odds 감소, 무작위보다 해로운 crop | 3.22, 93.5% |

- **가장 강한 채널이 가리키는 곳은 어종 근거와 약하게만 겹칩니다.** 투영 상위 영역을 지우면 log-odds가 1.99 줄어 무작위(1.41)보다 크고 64%의 crop에서 더 해롭습니다. 임의 채널(§9.3, 46–58%)보다는 높지만, class occlusion 지도로 고른 영역(3.22, 94%)에는 한참 못 미칩니다. feature 지도와 class 지도의 상관도 중앙값 0.08입니다. "가장 강하게 켜진 feature = 그 어종이라고 판단한 이유"라고 읽으면 안 됩니다.
- **가장 강한 채널은 몇 개가 여러 종에 되풀이됩니다.** 1,934장 중 채널 816이 266장(13.8%), 1782가 121장, 1678이 82장에서 가장 강합니다. 종 하나의 9장에서 가장 강한 채널은 중앙값 5개로 갈립니다.
- **클라운피쉬 *Amphiprion ocellaris*의 예**(`species/017_Amphiprion_ocellaris.jpg`): 9장 중 4장에서 채널 517이 가장 강한데, 517은 클라키클라운피쉬 *A. clarkii*와 토마토클라운피쉬 *A. frenatus*에서도 가장 자주 고른 채널입니다. 종이 아니라 *Amphiprion* 속의 공통된 생김새(주황·검정 몸의 흰 띠)에 반응하는 채널로 보입니다. feature occlusion 지도는 몸의 한 곳(주로 머리와 흰 띠 주변)에 모이고, 어종 log-odds 지도는 몸 전체에 양·음이 섞여 퍼집니다.
- 이 패널의 crop은 헤드 학습에 쓰인 crop입니다(헤드는 디스크의 모든 crop으로 학습). 그래서 1,934장 모두 정답이고 점수가 높게 나옵니다. 학습에 쓰지 않은 사진의 결과는 §11에 있습니다.

### 10.2 헷갈리는 종 쌍 (`--pairs`, `--pair`)

```
python explain_resnet_features.py --pairs 12
python explain_resnet_features.py --pair "Amphiprion clarkii" "Amphiprion ocellaris"
```

쌍은 §4의 G5(촬영 단위를 뺀 평가)에서 ResNet-50이 서로 가장 자주 바꿔 부른 12쌍입니다(`backbone_comparison/confusion_pairs.csv`, 양방향 합). 쌍마다 layer4.2에서 (a) 두 종 모두에서 켜지는 채널, (b) 한쪽에서만 켜지는 채널(표준화한 차이 d′가 큰 순), (c) 헤드가 두 종을 가르는 데 가장 많이 쓰는 채널을 3개씩 골라, 각 종의 이미지 3장과 투영을 나란히 그립니다(`pairs/<A>__<B>.jpg`).

| 종 A \| 종 B | 혼동 수 | 이미지 A / B | \|d′\| > 1인 채널 (2,048개 중) | 가장 큰 \|d′\| | activation 차이 ↔ 헤드 기여 차이 순위 상관 |
|---|---|---|---|---|---|
| 금붕어 *Carassius auratus* \| 혈앵무 Cichlidae hybrid | 296 | 324 / 410 | 39 | 2.34 | 0.75 |
| 맵푸퍼 *Arothron mappa* \| 블랙블로치포큐파인 *Diodon liturosus* | 145 | 242 / 159 | 24 | 2.53 | 0.59 |
| 래빗피쉬 *Siganus puellus* \| 더블바래빗피쉬 *Siganus virgatus* | 144 | 299 / 65 | 13 | 1.23 | 0.65 |
| 클라키클라운피쉬 *Amphiprion clarkii* \| 클라운피쉬 *Amphiprion ocellaris* | 139 | 309 / 790 | 26 | 1.48 | 0.58 |
| 프론토사 *Cyphotilapia frontosa* \| 밴디드 레포리너스 *Leporinus fasciatus* | 121 | 350 / 75 | 32 | 2.04 | 0.64 |
| 뱀목거북 *Chelodina longicollis* \| 핑크벨리 사이드넥 터틀 *Emydura subglobosa* | 102 | 241 / 161 | 26 | 1.43 | 0.53 |
| 보라줄무늬해파리 *Chrysaora colorata* \| 제패니즈 씨네틀 *Chrysaora pacifica* | 98 | 314 / 124 | 4 | 1.14 | 0.61 |
| 블루길 *Lepomis macrochirus* \| 배스 *Micropterus salmoides* | 72 | 251 / 500 | 13 | 1.44 | 0.64 |
| 컬러 젤리 해파리 *Catostylus mosaicus* \| 점박이 라군 해파리 *Mastigias papua* | 68 | 200 / 160 | 1 | 1.07 | 0.59 |
| 블랙팁리프샤크 *Carcharhinus melanopterus* \| 샌드타이거샤크 *Carcharias taurus* | 63 | 70 / 271 | 2 | 1.07 | 0.55 |
| 클라키클라운피쉬 *Amphiprion clarkii* \| 파이어고비 *Nemateleotris magnifica* | 55 | 309 / 510 | 46 | 2.40 | 0.53 |
| 래빗피쉬 *Siganus puellus* \| 세일핀스내퍼 *Symphorichthys spilurus* | 55 | 299 / 97 | 20 | 1.79 | 0.62 |

- **두 종을 혼자서 가르는 채널은 없습니다.** 가장 잘 가르는 채널도 d′가 1.1–2.5이고, d′가 1을 넘는 채널은 2,048개 중 1–46개입니다. 해파리 두 쌍과 상어 쌍은 1–4개뿐입니다. 헤드는 많은 채널의 작은 차이를 더해서 구분합니다(activation 차이와 헤드 기여 차이의 순위 상관 0.53–0.75).
- **가장 잘 가르는 채널로는 실제 혼동을 설명하지 못합니다.** G5에서 상대 종으로 잘못 불린 이미지를 따로 모아 보면(이미지 10장 이상인 18개 경우), 12개 경우에서 그 이미지들은 여전히 자기 종 쪽 채널이 더 강합니다. 예를 들어 블랙블로치포큐파인으로 불린 맵푸퍼 143장은 맵푸퍼 쪽 채널의 z가 +2.74, 상대 쪽이 −0.16입니다. 상대 종처럼 보인 경우는 2개(클라키클라운피쉬로 불린 클라운피쉬 21장 등)이고 4개는 비슷했습니다.
- 이 어긋남의 이유로 추정되는 것은 **촬영 단위**입니다. "A에서만 켜지는 채널"은 모든 이미지로 고른 것이고, G5의 헤드는 시험할 촬영 단위를 빼고 학습한 것입니다. 패널에서 클라키클라운피쉬 쪽 채널의 top 이미지 여러 장이 파란 조명 아래에서 찍힌 프레임이어서, 이 채널들이 종의 생김새보다 그 영상의 조명·배경을 따라갔을 가능성이 있습니다. 이 분석만으로는 둘을 분리하지 못하므로 추정으로 남깁니다.
- 잘못 불린 이미지가 한쪽 종에 크게 쏠린 쌍이 많습니다(맵푸퍼: 맞은 것 28장, 블랙블로치포큐파인으로 불린 것 143장. 프론토사: 7장 대 121장). 촬영 단위가 적은 종은 한 단위를 빼면 남는 학습 영상이 거의 없기 때문이며, 이는 feature가 아니라 데이터 구성의 문제입니다.

### 10.3 배경 의존성

입력은 세 영역으로 나뉩니다: **검출 박스**(입력의 46%), 박스 밖 **crop 가장자리**(18%), **레터박스 여백**(36%, ImageNet 평균색). 채널마다 activation이 어디에 있고 최댓값이 어디서 나오는지를 전체 23,747장에서 집계했습니다(채널에 대한 중앙값). "기대값"은 이미지를 전혀 보지 않는 feature가 받을 값입니다. map 전체가 0인 이미지는 세지 않습니다.

| | conv1 | layer1.2 | layer2.3 | layer3.5 | layer4.2 | 기대값 |
|---|---|---|---|---|---|---|
| activation 중 박스 안 | 0.47 | 0.51 | 0.61 | 0.48 | 0.78 | 0.46 |
| activation 중 레터박스 여백 | 0.35 | 0.30 | 0.14 | 0.33 | 0.09 | 0.36 |
| 최대 위치가 박스 안 | 0.65 | 0.67 | 0.70 | 0.56 | 0.81 | 0.44–0.47 |
| 최대 위치가 레터박스 여백 | 0.05 | 0.02 | 0.01 | 0.14 | 0.08 | 0.36 |
| **이미지 내용 안에서만**: activation 중 박스 안 | 0.72 | 0.73 | 0.72 | 0.71 | **0.87** | 0.72 |
| **이미지 내용 안에서만**: 최대 위치가 박스 안 | 0.69 | 0.72 | 0.72 | 0.69 | **0.89** | 0.72 |
| 그 비율이 면적 비율보다 높은 채널 (activation) | 34% | 58% | 50% | 40% | 96% | |
| 여백의 activation이 기대값보다 많은 채널 | 17% | 34% | 18% | 40% | 8% | |
| 최대 위치가 여백인 일이 기대값보다 잦은 채널 | 1.6% | 7.4% | 4.7% | 18.3% | 7.5% | |
| 그룹 분산 top-9: 뉴런이 박스 안 / 여백 | 0.87 / 0.00 | 0.76 / 0.02 | 0.69 / 0.02 | 0.68 / 0.03 | 0.79 / 0.04 | |

- **conv1–layer3.5는 박스 안과 밖을 가리지 않습니다.** 이미지 내용 안에서 activation이 박스 안에 있는 비율(0.71–0.73)이 박스의 면적 비율(0.72)과 같습니다. **layer4.2만 박스 쪽으로 모입니다**(0.87, 채널의 96%).
- **그러나 이것을 "layer4는 물고기를 본다"로 읽을 수는 없습니다.** crop은 검출 박스에 10% 여백을 붙여 자른 것이어서 박스가 이미지 내용의 72%를 차지합니다. "박스 안"에는 물·바위·산호·다른 개체가 그대로 들어 있고 "박스 밖"은 crop 가장자리의 얇은 띠입니다. 그래서 이 통계가 실제로 재는 것은 **crop의 가운데 대 가장자리**에 가깝습니다. 박스는 마스크가 아니므로, 물고기와 배경을 가르려면 분할 마스크가 필요합니다(§14).
- **레터박스 여백에서 켜지는 채널이 있습니다.** 여백은 정규화 후 값이 0인 평평한 영역인데, layer1.2 채널의 34%, layer3.5 채널의 40%가 기대값보다 많은 activation을 여백에 둡니다. 예: layer2.3 채널 29는 activation의 79%가 여백에 있고, layer3.5 채널 24와 123은 이미지의 79%·82%에서 최댓값이 여백에 있습니다. 이런 채널도 top-9에서는 물고기 위에서 최댓값이 나오므로 top-9 패널만 보면 드러나지 않습니다. 보고서의 정렬 "레터박스 여백에서 최대인 비율 큰 순"으로 찾을 수 있습니다.
- **물고기가 아닌 구조에 반응하는 채널**: 안내판의 QR 코드(layer2.3 채널 14), 화면의 글자·워터마크(layer1.2 채널 20·22, layer2.3 채널 28), 철망(layer1.2 채널 24·28), crop과 여백의 경계(layer1.2 채널 13: 그룹 분산 top-9의 최대 위치가 9장 모두 박스 밖). 눈으로 본 채널은 층마다 0–31번뿐이므로 전체에서의 빈도는 알 수 없습니다.
- **출처(촬영 조건) 의존**: 얕은 층의 top 이미지는 선명한 iNat·웹 사진에 몰립니다(§8.3의 2번). §10.2의 파란 조명 예처럼, 깊은 층에서는 특정 영상의 조명·배경이 채널에 실릴 수 있습니다.
- 어종 점수의 근거(class occlusion)는 박스 안에 조금 더 많습니다(0.84 대 면적 0.73). 215종 중 박스 안 비율이 면적 비율보다 낮은 종은 7종이고, 0.10 이상 낮은 종은 없습니다. 가장 낮은 쪽은 누치 *Hemibarbus labeo*(0.67 대 0.70), 제패니즈 씨네틀 *Chrysaora pacifica*(0.71 대 0.73)입니다. 위와 같은 이유로 이 수치도 "배경을 보지 않는다"는 증거로는 약합니다.

## 11. 일반화: train / val / test

### 11.1 분할과 헤드

```
python explain_resnet_features.py --split train --layers all --channels 0-31 --method all --select both --overview 32
python explain_resnet_features.py --split val   --layers all --channels 0-31 --method all --select both --overview 32
python explain_resnet_features.py --split test  --layers all --channels 0-31 --method all --select both --overview 32
python explain_resnet_features.py --split val  --species all
python explain_resnet_features.py --split test --species all
python explain_resnet_features.py --compare-splits
```

| 분할 | 구성 | 이미지 | 촬영 그룹 | 어종 |
|---|---|---|---|---|
| train | iNat fold 2–4 + COEX 영상 crop 전부 + 웹 사진 | 21,259 | 1,255 | 215 |
| val | iNat fold 0 (기존 분류기의 검증 사진, `--val-fold`) | 1,208 | 312 | 96 |
| test | iNat fold 1 (`--test-fold`) | 1,280 | 340 | 96 |

- fold는 §4의 E1과 같은 수족관 그룹 단위 분할이라 한 그룹이 두 분할에 걸치지 않습니다(self test가 확인).
- **백본은 어느 분할로도 학습하지 않았습니다**(ImageNet 가중치 고정). 그래서 여기서 "일반화"가 묻는 것은 두 가지입니다: (1) train 이미지에서 본 채널의 성질이 새 사진에서도 같은가, (2) 헤드가 본 적 없는 사진에서도 feature와 어종 근거의 관계가 같은가.
- 저장된 `head.pt`는 모든 crop으로 학습해서 val·test 사진을 이미 봤습니다. 분할 실행은 이를 쓰지 않고 **train 행만으로 헤드를 다시 학습**합니다(같은 방법, C=10, 기본 view. `cache/head_train_v0_t1.pt`에 저장하며 `resnet50_crop/head.pt`는 건드리지 않음).

| train 행만으로 학습한 헤드 | 행 | top-1 | top-5 |
|---|---|---|---|
| train (학습에 쓴 행) | 21,259 | 0.981 | 0.998 |
| val | 1,208 | 0.686 | 0.901 |
| test | 1,280 | 0.706 | 0.916 |

val·test 정확도가 §4의 E3(0.755)보다 낮은 것은 조건이 다르기 때문입니다. 여기서는 iNat 학습 사진이 fold 4개가 아니라 3개이고 jitter view를 쓰지 않았습니다.

### 11.2 채널의 성질은 새 사진에서도 같은가

**층별 통계** (채널 0–31, 채널에 대한 중앙값 또는 평균):

| | 분할 | conv1 | layer1.2 | layer2.3 | layer3.5 | layer4.2 |
|---|---|---|---|---|---|---|
| top-1 activation의 z | train | 4.9 | 5.8 | 5.6 | 6.2 | 13.7 |
| | val | 3.8 | 4.2 | 4.1 | 5.0 | 9.6 |
| | test | 4.0 | 4.1 | 4.0 | 4.8 | 8.6 |
| 순수 top-9의 어종 수 (평균) | train | 7.3 | 7.1 | 7.7 | 6.3 | 6.3 |
| | val | 7.0 | 7.0 | 7.9 | 7.9 | 7.9 |
| | test | 7.0 | 7.3 | 8.1 | 7.8 | 7.5 |
| 이미지 내용 안에서 activation 중 박스 안 | train | 0.72 | 0.73 | 0.72 | 0.72 | 0.87 |
| | val | 0.73 | 0.74 | 0.74 | 0.73 | 0.88 |
| | test | 0.73 | 0.74 | 0.73 | 0.73 | 0.88 |
| DeconvNet: \|P\|의 절반이 모인 면적 | train | 16.3% | 7.0% | 6.2% | 4.8% | 8.7% |
| | val | 16.3% | 7.2% | 6.2% | 4.8% | 8.5% |
| | test | 16.3% | 7.1% | 6.0% | 4.9% | 8.8% |
| DeconvNet–Backprop 픽셀 순위 상관 | train | 1.00 | 0.83 | 0.92 | 0.94 | 0.82 |
| | val | 1.00 | 0.83 | 0.92 | 0.94 | 0.84 |
| | test | 1.00 | 0.83 | 0.92 | 0.94 | 0.82 |

- 박스 집중(layer4.2만 0.87–0.88, 박스 면적 비율 0.72–0.73), 투영이 모이는 정도, 방법 간 상관은 **세 분할에서 같습니다.** §8–§10의 결론은 train에 든 영상 프레임 때문에 생긴 것이 아닙니다.
- z가 val·test에서 낮은 것은 이미지 수가 1/17이라 top-9로 뽑히는 값이 덜 극단적이기 때문이고, 일반화의 실패가 아닙니다.
- train에서 깊은 층의 순수 top-9가 적은 종으로 채워지는 것(6.3종)은 val·test(7.5–7.9종)에는 없습니다. val·test에는 영상 프레임이 없으므로, §8.3에서 본 "순수 top-9가 같은 영상의 프레임으로 채워진다"는 설명과 맞습니다.

**어종별 채널 프로필** (`generalization.csv`, `generalization_species.csv`). 어종의 프로필 = 그 종의 이미지에서 채널별 "이미지 최댓값"의 평균(train의 평균·표준편차로 표준화). 분할 안에서 비교 대상 종들의 평균 프로필을 빼서 사진 스타일처럼 모든 종에 공통인 부분을 없앤 뒤, train의 프로필과 val·test의 프로필을 비교했습니다. 양쪽에 이미지가 5장 이상인 89종입니다.

| | 분할 | conv1 | layer1.2 | layer2.3 | layer3.5 | layer4.2 |
|---|---|---|---|---|---|---|
| 같은 종끼리의 상관 (중앙값) | val | 0.60 | 0.52 | 0.53 | 0.61 | 0.57 |
| | test | 0.64 | 0.55 | 0.58 | 0.64 | 0.61 |
| 다른 종과의 상관 (중앙값) | val·test | −0.00 ~ −0.01 | | | | |
| train 프로필과 가장 닮은 것이 자기 종인 비율 (우연 1.1%) | val | 30% | 58% | 84% | 91% | 92% |
| | test | 35% | 61% | 73% | 94% | 91% |
| 종별 상위 5% 채널의 겹침 (우연 4.7–5.0%) | val | 0.33 | 0.34 | 0.36 | 0.41 | 0.40 |
| | test | 0.38 | 0.35 | 0.36 | 0.43 | 0.41 |
| 채널 평균값의 상관 (train ↔ 분할) | val | 0.990 | 0.991 | 0.982 | 0.976 | 0.951 |
| | test | 0.992 | 0.992 | 0.982 | 0.974 | 0.950 |

- **같은 채널이 새 사진에서도 같은 종에 반응합니다.** 헤드도 백본도 본 적 없는 다른 수족관의 사진인데, layer3.5·layer4.2에서는 89종 중 91–94%가 train의 자기 종 프로필과 가장 잘 맞습니다(우연이면 1.1%).
- **깊을수록 종을 더 잘 가립니다**(30% → 92%). conv1의 64개 채널(색·방향)만으로도 30–35%가 맞는데, 이는 종마다 색 분포가 다르다는 정도의 정보입니다.
- **맞지 않은 종의 절반 이상은 닮은 종으로 갑니다.** layer4.2 기준 val 7종, test 8종이 어긋났습니다. 그중 val 4종, test 5종이 같은 속이거나 §10.2의 혼동 쌍입니다: 클라키클라운피쉬 *Amphiprion clarkii*·클라운피쉬 *A. ocellaris* → 토마토클라운피쉬 *A. frenatus*, 빅벨리해마 *Hippocampus abdominalis*·라인드해마 *H. erectus* → 긴주둥이해마 *H. reidi*, 파우더블루탱 *Acanthurus leucosternon* → 파우더브라운탱 *A. japonicus*, 블랙팁리프샤크 → 샌드타이거샤크. 나머지 3종(모노닥 *Monodactylus argenteus*, 그린크로미스 *Chromis viridis*, *Chrysiptera parasema*)은 두 분할 모두에서 어긋났고 val·test 이미지가 6–13장뿐입니다(모노닥의 상관 0.09–0.12). 분할 쪽 이미지 수가 적을수록 상관이 낮습니다(상관과 log 이미지 수의 상관 0.37–0.48).
- 주의: train에는 COEX 영상 프레임과 웹 사진이 섞여 있고 val·test는 iNat 사진뿐입니다. 종 평균을 빼서 공통 스타일은 없앴지만, 종마다 출처 구성이 다른 영향은 남아 있습니다. 그런데도 상관이 0.5–0.6이라는 점은 프로필이 출처보다 종을 따른다는 쪽의 근거입니다.

**눈으로 본 예** (val의 그룹 분산 top-9, `val/layer*/block_*/`): 전체 이미지에서 본 패턴이 처음 보는 사진에서도 그대로 나옵니다.

- layer2.3 채널 13: 전체 이미지의 top-9는 눈(*Naso lituratus*, *Metriaclima estherae*, *Nimbochromis venustus*)과 둥근 반점(블랙다이아몬드레이의 흰 점, 세일핀스내퍼의 꼬리 쪽 검은 점)이 섞여 있습니다. val에서는 9장 모두 수용영역 한가운데에 눈이나 눈 모양 무늬가 있습니다: 진짜 눈 7장(브라운탱 3장, 샛별돔, 파우더블루탱, 모노닥, *Nimbochromis venustus*)과 눈 모양 무늬 2장(세일핀스내퍼의 꼬리 쪽 점, 쓰레드핀버터플라이피쉬의 등지느러미 점). 이 채널이 반응하는 것은 "눈"이 아니라 "주변과 대비되는 둥근 점"이고, 그 성질이 처음 보는 사진에서도 같습니다.
- layer3.5 채널 27(§8.2의 "흰 띠"): val에서는 클라운피쉬 대신 파우더블루탱, *Naso lituratus*, *Heniochus acuminatus*, 라쿤 나비고기, *Rhinecanthus aculeatus*처럼 **어두운 바탕과 맞닿은 굵은 밝은 띠**가 있는 종이 나옵니다.
- layer4.2 채널 30(§8.2: 피라냐 4장 + 시클리드 3종): val에서는 파쿠 3장, 피라냐 2장, *Astronotus ocellatus*, *Osteoglossum bicirrhosum*, 전기뱀장어, 버드래스입니다. 바닷물고기인 버드래스를 빼면 **옆에서 본 큰 민물고기**라는 같은 묶음입니다.

### 11.3 본 적 없는 사진의 어종 패널

val·test의 어종 패널은 train 헤드가 본 적 없는 crop으로 만든 것입니다(§10.1과 같은 방법, 종마다 점수가 높은 crop 최대 9장).

| | 전체 (헤드가 본 crop, §10.1) | val | test |
|---|---|---|---|
| 어종 / crop | 215 / 1,934 | 96 / 774 | 96 / 782 |
| 패널 crop 중 정답 | 100% | 77.5% | 78.8% |
| 정답 어종의 log-odds (중앙값) | 3.43 | 0.05 | 0.15 |
| A: 가장 해로운 창에서 feature 감소 (중앙값) | 82% | 80% | 79% |
| B: 가장 해로운 창에서 log-odds 감소 (중앙값) | 1.38 | 1.32 | 1.27 |
| B: 창 하나로 예측이 바뀌는 crop | 2.1% | 50.8% | 49.4% |
| B: 예측이 바뀌는 창 위치 | 0.03% | 5.9% | 5.3% |
| C: feature 지도 ↔ class 지도 순위 상관 (중앙값) | 0.08 | 0.03 | 0.03 |
| C: 가장 민감한 창이 서로 같은 crop | 9.0% | 7.8% | 7.4% |
| 투영 ↔ feature 지도 / 투영 ↔ class 지도 | 0.50 / 0.18 | 0.48 / 0.10 | 0.46 / 0.09 |
| feature 감소 / class 감소 중 박스 안 (면적 0.72–0.73) | 0.89 / 0.84 | 0.88 / 0.83 | 0.88 / 0.83 |
| 가장 강한 뉴런이 박스 안 | 95.9% | 96.8% | 97.3% |
| 삭제 20%, feature 감소: 투영 상위 / 무작위 | 0.93 / 0.24 | 0.92 / 0.21 | 0.91 / 0.21 |
| 삭제 20%, log-odds 감소: 투영 상위 / 하위 / 무작위 | 1.99 / 1.05 / 1.41 | 1.29 / 0.56 / 0.77 | 1.33 / 0.53 / 0.71 |
| 삭제 20%, 투영 상위가 무작위보다 해로운 crop: feature / 어종 | 98.8% / 64.4% | 98.2% / 66.5% | 98.6% / 66.6% |
| 삭제 20%, class occlusion 상위: log-odds 감소, 무작위보다 해로운 crop | 3.22, 93.5% | 2.67, 96.5% | 2.61, 95.9% |

- **feature 쪽 결과는 본 적 없는 사진에서도 같습니다.** 창 하나로 feature가 약 80% 줄고, 투영은 feature occlusion 지도와 같은 곳을 가리키며(상관 0.46–0.48), 투영 상위 영역을 지우면 feature가 91–92% 줄어듭니다(무작위 21%). 백본이 고정이므로 예상한 대로입니다.
- **feature와 어종 근거의 관계도 같습니다.** 가장 강한 채널의 투영이 가리키는 곳은 어종 근거와 약하게만 겹치고(상위 삭제가 무작위보다 해로운 crop 66–67%, 전체에서는 64%), class occlusion 지도로 고른 영역이 훨씬 해롭습니다(96%).
- **달라지는 것은 판단의 여유입니다.** 헤드가 본 crop에서는 창 하나로 예측이 바뀌는 일이 2%였는데, 본 적 없는 사진에서는 절반(49–51%)입니다. 패널에 실린 crop은 종마다 점수가 높은 쪽인데도 정답 어종의 log-odds 중앙값이 0.05–0.15(확률 약 50%)이고, 헤드가 본 crop에서는 3.43입니다. 가장 해로운 창의 효과(1.3) 자체는 같습니다.
- 어종 근거가 박스 면적 비율보다 박스 밖에 더 있는 종은 val 1종, test 11종(96종 중)입니다. §10.3과 같은 이유로 이 수치는 배경 의존성의 증거로는 약합니다.

## 12. 검증 (`--selftest`)

`python explain_resnet_features.py --selftest`는 작은 수치 예제와 실제 crop 600장으로 구현을 검사하고 결과를 `output/resnet50_visualization/selftest/selftest.json`에 남깁니다. 아래 표는 2026-12-10 10:41 실행의 값입니다: **43개 통과, 0개 실패**, 소요 2분 39초, GPU 최대 2,176 MB. 로그는 `output/resnet50_2_selftest.log`입니다. 그 뒤 dataset에서 crop이 더 삭제되고(디스크에 없는 crop 190 → 267장) `explain_features.py`가 바뀐 2026-12-11 상태에서 다시 돌려도 43개 모두 통과했습니다(2분 46초). 이때 검사에 쓰는 crop 600장이 달라져 오차 값은 표와 조금 다릅니다(예: float64 상대 오차 2.1×10⁻¹⁵ 이하). self test는 매번 `selftest/` 폴더를 비우고 시작합니다.

| 묶음 | 검사 | 결과 |
|---|---|---|
| 수치 예제 (float64) | `[1, 3, 6] * [-1, 1] = [2, 3]`, 그 transposed convolution `[-2, -1, 3]` | 일치 |
| | transposed convolution = convolution의 autograd (7×7·3×3·1×1, stride 2, padding, dilation, groups, 짝수·홀수 크기) | 8개 층, 상대 오차 0 |
| | BatchNorm 역 = eval BatchNorm의 autograd | 상대 오차 1.1×10⁻¹⁶ |
| | 겹치는 3×3 stride-2 max pooling의 unpooling: switch를 공유하면 더함 (= max pooling의 gradient) | 한 최댓값을 4개 창이 공유하면 신호 9개 중 4개를 받음, 차이 0 |
| | ReLU 규칙: 신호 `[-2, -1, 3, 4]`, forward 입력 `[1, -1, -1, 2]` → backprop `[-2, 0, 0, 4]`, deconv `[0, 0, 3, 4]`, guided `[0, 0, 0, 4]` | 일치 |
| 구조 (실제 crop) | feature map 크기 64×112×112, 256×56×56, 512×28×28, 1024×14×14, 2048×7×7, 임베딩 2048 | 실제 forward에서 확인. 파라미터 23,508,032개 |
| | 명시적 forward의 tap = torchvision 모듈에 건 forward hook의 값 (bn1, relu, maxpool, Bottleneck 16개), pre-ReLU tap = ReLU 입력, hook 제거 | 19개 텐서, 차이 0, 남은 hook 0 |
| | max pooling switch가 각 창의 최댓값을 가리킴, unpooling이 64×112×112를 복원 | 위치의 4.6%가 여러 창의 switch, 창의 8.1%는 전부 0 |
| | feature 값이 batch의 다른 이미지에 의존하지 않음 | 임베딩 차이 2.1×10⁻⁶ |
| 역방향 vs autograd | Bottleneck 하나(identity skip, 1×1 conv + BN skip) = main + skip 신호의 합 = autograd | 4.2×10⁻¹⁶ |
| | 전체 역방향(pooling switch, BN, residual 합, transposed conv) = 같은 ReLU 규칙을 넣은 autograd: 세 방법 × conv1…layer4.2 × post/pre × 뉴런/map × activation/unit 시작 | 126개 투영, float64 상대 오차 ≤ 1.6×10⁻¹⁵, float32 1.1×10⁻⁶ |
| | backprop 규칙 = 수정하지 않은 torchvision 모델의 입력 gradient | 8.7×10⁻⁷ |
| | DeconvNet은 forward의 ReLU 상태를 쓰지 않고(mask를 꺼도 같은 투영) backprop·guided는 씀. 세 투영이 서로 다름 | 최대 \|값\| backprop 1.44×10³, deconv 1.75×10⁵, guided 1.22×10² |
| | 투영 모양 = 입력 모양, NaN·Inf 없음, 0 시작 → 0, activation 시작 = 값 × unit 시작 | 일치 |
| 위치 규칙 | 뉴런 (행, 열)의 중심 = 픽셀 (행·간격, 열·간격), 수용영역 밖 투영 0, 수용영역 밖 픽셀을 바꿔도 뉴런 값 불변 | conv1의 support = 7×7 상자와 정확히 일치 |
| 순위 | 누적 top-K = 전체 정렬, 그룹 분산 top-K = `explain_classes.pick()` | 합성 데이터와 600장 모두 일치 |
| | 파이프라인 top-9·통계 = torchvision 모듈에 hook을 걸어 600장을 통째로 계산한 값 | 5개 위치 일치 |
| | 배경 통계(0이 아닌 map 중 최대 위치가 박스 안인 비율) = 박스 좌표로 직접 계산한 값 | 일치 |
| | 중단 후 이어 하기 = 한 번에 실행, `--resume`은 끝난 패널을 건너뜀 | 재계산 0개 |
| 분류 | 실시간 임베딩 = 학습 캐시(`views.npy`), 예측 = 캐시 + `head.pt` | cosine 0.99998–1, 256장 중 100% 같은 예측 |
| | `labels.json` = DINOv2 `labels.json` = `samples.csv`의 어종 정렬 | 215종 |
| | 분할: fold 0 = 기존 검증 사진, 그룹이 두 분할에 걸치지 않음, DINOv2 헤드 재평가 = `eval.json` | E1 0.9204 = 0.9204 |
| | 백본 고정: 모든 파라미터·BatchNorm 통계가 임베딩을 만들 때와 같고 분석 뒤에도 같음, eval 모드, gradient 없음 | 상태 sha1 `66a00dc4aec4` |
| occlusion·deletion | 기본 설정 = `explain_classes.py`(42px 창, 14px 간격, 16×16 = 256 위치, 레터박스 색) | 일치 |
| | A: 채널·뉴런 고정, 수용영역 밖의 창은 값을 바꾸지 않음 | 밖에서의 최대 변화 9.5×10⁻⁷ |
| | B: 확률·logit·log-odds·예측 = 한 장씩 헤드에 넣은 값, log-odds = `explain_classes.log_odds` | 차이 0 |
| | deletion: 같은 비율이면 top·bottom·random의 영역 수가 같음, 레터박스 영역은 지우지 않음, 같은 seed → 같은 표 | 일치 |
| 통합 | HTML·CSV·패널·방법 비교·원시 텐서·occlusion·deletion·어종·유사종 출력 생성, NaN·Inf 없음 | 18개 파일 확인 |
| | DINOv2는 그대로 동작(384차원, 캐시와 같은 예측) | 64장 중 100% |
| | 기존 파일 불변: `explain_classes.py`, `explain_features.py`, `fish_crop.py`, `samples.csv`, DINOv2 views·head·labels·`eval.json`, `class_patterns/`·`feature_patterns/` 전체, ResNet-50 head | 20,233개 파일 해시 일치 |

**TF32에 대해.** 처음 실행에서는 43개 중 9개가 실패했습니다(수용영역 밖 픽셀을 바꿨는데 뉴런 값이 1.6×10⁻² 달라짐, 순위가 hook 계산과 어긋남 등). 원인은 구현이 아니라 RTX 30 계열에서 PyTorch가 기본으로 켜는 cuDNN TF32였습니다. TF32는 합성곱을 낮은 정밀도로 계산해 상대 오차가 10⁻³ 수준이고, 같은 이미지라도 batch 구성에 따라 값이 달라집니다. 분석과 self test는 `exact_float32()`로 TF32를 끄고 돌며, 그 뒤 모든 검사가 통과했습니다. §4.3의 속도 측정은 PyTorch 기본 설정(TF32 켬)에서 잰 것입니다.

전체 데이터 실행마다 같은 불변 조건을 다시 확인해 `config.json`의 `runs`에 남깁니다: 패널의 activation map 최댓값 = 순위 점수(최대 차이 7.6×10⁻⁵), 투영에 NaN·Inf 0개, 수용영역 밖 투영 비율 ≤ 3.6×10⁻⁷, 가중치 불변, 분석 전후 임베딩 차이 0, 남은 hook 0.

## 13. 실행 시간과 메모리

NVIDIA GeForce RTX 3080(10 GB) 한 대, Windows 11, batch 64, fp32(TF32 끔)에서 잰 값입니다. 시간은 스크립트가 출력한 벽시계 시간이고, GPU 메모리는 그 실행에서 PyTorch가 할당한 최댓값(`torch.cuda.max_memory_allocated`)입니다. 실행마다 `config.json`의 `runs[*].timing`에 남습니다. 12월 9일 실행은 `live_demo.py` 등 다른 프로그램이 같은 GPU를 쓰는 중에 돌았습니다(§4.3).

| 실행 | 대상 | 시간 | GPU 최대 |
|---|---|---|---|
| `train_crop_backbone.py --c-grid 1 100` | ResNet-50 임베딩 23,747장 × 5 view(2분 30초) + 헤드 학습 + 두 백본의 평가(E1–E4, G5, R5, C 3가지) | 약 20분 | §4.3 |
| `--selftest` | 수치 예제 + crop 600장 | 2분 39초 | 2,176 MB |
| `--layers all --top-k 9 --select both` | 23,747장, 5개 위치, 3,904채널 → 패널 7,808개 | 9분 35초 (순위 64초 + 패널 470초) | 1,148 MB |
| `--layers all --channels 0-31 --method all --select both --overview 32` | 패널 320개, 세 규칙 | 54초 (순위는 캐시) | 592 MB |
| 위 + `--select diverse --occlusion --deletion --del-curve` | 패널 160개, 이미지 1,440장 | 15분 52초 | 1,284 MB |
| `--layers layer3 --channels 123 --method all --init both --vis-norm both --occlusion --deletion --del-curve` | 패널 2개, 원시 텐서 저장 | 20초 | 1,088 MB |
| `--layers layer3 --blocks 0-4 --channels 123` | 새 위치 5개의 순위 + 패널 10개 | 59초 (순위 52초) | 970 MB |
| `--pairs 12` | 12쌍 | 34초 | 920 MB |
| `--species all` | 215종, crop 1,934장 (occlusion + deletion) | 종당 약 4.6초 (재개 후 66종 304초; 215종이면 약 17분으로 추정) | 1,088 MB |
| `--split train` / `val` / `test` (채널 0–31, 세 규칙) | 21,259 / 1,208 / 1,280장, 패널 320개씩 | 123초 / 56초 / 56초 | 1,147 MB |
| `--split val --species all` / `test` | 96종씩 | 6분 31초 / 6분 42초 | 1,088 MB |
| `--compare-splits` | 캐시만 읽음 | 12초 | – |
| `--target map` (layer1–4, 채널 0–7, occlusion + deletion) | 패널 32개 | 3분 12초 | 1,088 MB |
| 작은 삭제 비율 (layer2–4, 채널 0–31, 순수 top-9) | 패널 96개 | 2분 32초 | 835 MB |

- **순위 패스**는 이미지 약 370장/초입니다(23,747장, 5개 위치를 한 번의 forward로 읽어 64초). 채널 수와 거의 무관하고, 결과가 캐시되므로 같은 이미지 집합·같은 위치의 다음 실행은 0초입니다.
- **패널 패스**는 투영만이면 패널당 약 0.06–0.15초이고, occlusion(이미지당 forward 256번)과 deletion(이미지·순위·비율마다 forward)을 켜면 패널당 약 6초가 됩니다. 그래서 occlusion·deletion은 모든 채널이 아니라 고른 채널(0–31, 123, 어종별 가장 강한 채널)에만 돌렸습니다. **3,904개 채널 전부에 대한 occlusion·deletion은 실행하지 않았습니다**(같은 속도면 그룹 분산 패널만으로 약 6시간).
- GPU 메모리는 전체 데이터 분석 실행 어디에서도 1.3 GB를 넘지 않았습니다. activation 텐서를 쌓지 않고 batch마다 top-K와 통계만 남기기 때문입니다.
- 디스크: `output/resnet50_visualization/` 3.9 GB, 파일 약 22,000개. 큰 것은 어종 패널의 원시 투영 `deconvnet/`(1.1 GB), `val/`·`test/`(각 0.55 GB, 그중 0.42 GB가 어종 패널의 원시 투영), `layer4/`(0.46 GB), `selftest/`(0.3 GB)입니다. 원시 값이 필요 없으면 `--no-save-raw`로 줄일 수 있습니다. ResNet-50 임베딩 캐시 `output/backbones/resnet50/`은 468 MB입니다.
- 로그: `output/resnet50_1_classifier.log`(분류기), `resnet50_2_selftest.log`, `resnet50_3_layers.log`(전체 채널), `resnet50_4_analysis.log`, `resnet50_5_resumed.log`(나머지 분석).

**중단과 재개.** `--species all` 실행은 215종 중 149종까지 끝난 시점(2026-12-09 20:29)에 Windows Update가 PC를 다시 시작해 중단됐습니다. 다음 날 `--species all --resume`으로 남은 66종(304초)만 실행했고, 그 뒤의 분할·비교 실행을 이어서 했습니다. 재개 전에 이미 만든 결과 파일 7,985개의 JSON이 모두 읽히는지, 순위 캐시가 온전한지 확인했습니다. 그래서 `runs`의 기록과 로그는 12월 9일과 10일로 나뉘어 있습니다.

## 14. 한계와 다음 단계

**방법의 한계**

- **논문의 재현이 아닙니다.** BatchNorm과 skip connection을 되돌리는 방식은 논문에 없는 선택이고(§6), 다른 선택(예: BatchNorm을 건너뛰기, skip 쪽 신호를 버리기)을 하면 그림이 달라집니다. 이 구현은 "각 연산의 전치"라는 한 가지 원칙을 일관되게 적용한 것입니다.
- **깊은 층의 DeconvNet 투영은 읽기 어렵습니다.** switch가 있는 pooling이 한 번뿐이라 stride-2 transposed convolution의 격자 무늬가 남고, forward의 ReLU 상태를 쓰지 않아 신호 크기가 층마다 커집니다(§8.3, §9.1). 투영은 "어디"에 대해서는 믿을 만하지만(§9.3) "무엇"을 그려 주지는 못합니다.
- **선명한 그림이 곧 충실한 설명은 아닙니다.** 이 데이터의 삭제 실험에서는 가장 또렷한 Guided Backprop이 작은 삭제 비율에서 feature를 가장 많이 지웠습니다(§9.3). 그러나 그것은 삭제 결과로 확인한 것이지 선명함에서 나온 결론이 아니며, 확인된 것은 "어디"뿐입니다. 그림에 보이는 가는 윤곽선이 feature가 실제로 쓰는 구조인지는 검증하지 않았습니다. 선행 연구(Adebayo et al. 2018; Nie et al. 2018)는 Guided Backprop·DeconvNet의 그림이 모델의 판단보다 입력의 경계를 복원하는 성격이 강하다고 보고했습니다. 그래서 그림만 보고 결론을 내리지 않고 occlusion·deletion 수치를 함께 적었습니다.
- **max pooling switch의 모호함.** 창의 값이 모두 0이면(창의 8.1%) switch는 그 창의 첫 위치가 됩니다. forward 값이 0이라 Backprop·Guided Backprop에서는 영향이 없지만, DeconvNet 규칙은 그 위치로도 신호를 보냅니다.
- **뉴런 하나의 삭제 실험은 금방 포화됩니다.** 얕은 층은 수용영역이 14px 영역 몇 개뿐이어서 어떤 순위로 지워도 결과가 같습니다. 방법 간 비교는 깊은 층, 작은 삭제 비율, 또는 feature map 전체를 대상으로 한 실험에서만 의미가 있습니다(§9.3).
- **방법 비교의 표본이 작습니다.** 세 규칙의 비교는 층마다 채널 32개(feature map 전체는 8개)에서 한 것이고, relevance를 "\|P\|의 14px 영역 평균"으로 정한 한 가지 방식의 결과입니다. 구간은 채널 단위 bootstrap이며 여러 비교에 대한 보정은 하지 않았습니다.
- **blur로 지운 영역도 정보를 남깁니다.** 투영 상위 20%를 지운 뒤에도 뉴런 값의 5–26%가 남고, 반대로 blur가 새 반응을 만들기도 합니다(feature map 전체의 합은 하위 영역을 지우면 4–8% 늘어남, §9.3). 무작위 영역을 같은 면적으로 지운 결과와 비교해서 읽어야 합니다.

**데이터의 한계**

- **검출 박스는 마스크가 아닙니다.** crop은 박스에 10% 여백을 붙인 것이라 박스가 이미지 내용의 72%를 차지합니다. "박스 안"에는 물·바위·산호·다른 개체가 들어 있고 "박스 밖"은 crop 가장자리의 얇은 띠입니다. 그래서 박스 통계는 "물고기 대 배경"이 아니라 "crop의 가운데 대 가장자리"에 가깝고, layer4.2가 박스에 집중한다는 결과도 중앙 편향과 구분되지 않습니다(§10.3). 배경 의존성을 제대로 재려면 분할 마스크가 필요합니다.
- **백본은 어류로 학습되지 않았습니다.** 여기서 보는 feature는 ImageNet이 만든 것이고, 어종 구분은 그 위의 선형 헤드가 2,048개 채널을 조합해서 합니다. 채널 하나에서 어종 고유의 패턴이 나오지 않는 것은 이 설정에서는 자연스러운 결과입니다.
- **val·test는 iNat 사진만입니다.** COEX 영상 crop은 fold가 없어 모두 train에 들어가므로, §11의 일반화 결과는 "새 iNat 사진"에 대한 것입니다. 수족관 영상에 대한 일반화는 §4의 G5(촬영 단위 분리)가 재는 것이고, feature 수준에서는 아직 보지 않았습니다.
- **이미지 수가 적은 종이 많습니다.** 어종 패널은 종마다 최대 9장이고, 그룹이 하나뿐인 종은 같은 영상의 프레임만으로 채워집니다.
- **레터박스.** 입력의 36%가 평균색 여백입니다. 여백에서 켜지는 채널이 있고(§10.3), 여백과 이미지의 경계가 얕은 층에서 경계 feature로 잡힙니다.

**실행하지 않은 것**

- 3,904개 채널 전부에 대한 occlusion·deletion(채널 0–31, layer3.5 채널 123, 어종별 가장 강한 채널에만 실행. §13).
- stage 출력이 아닌 중간 block과 ReLU 앞 값의 전수 분석(layer3의 block 0–4와 `--act pre`는 채널 123에서만 확인).
- COEX 영상의 촬영 단위를 떼어 놓은 feature 분석(분할 분석의 val·test는 iNat 사진뿐).
- 분할 마스크를 쓴 배경 분석, CPU나 다른 GPU에서의 속도 측정.

**실행 환경의 한계**

- 속도·메모리 수치는 다른 프로그램과 함께 쓰는 GPU 한 대에서 잰 값입니다(§4.3, §13).
- TF32를 끄고 분석하므로(§12) 이 문서의 activation 값은 TF32가 켜진 앱·ONNX 추론의 값과 10⁻³ 수준에서 다를 수 있습니다.

**다음 단계**

1. 분할 마스크(예: 박스 안에서 SAM 계열로 만든 마스크)를 붙여 "물고기 대 배경"을 직접 재기.
2. 헤드가 실제로 쓰는 방향을 설명하기: 채널 하나가 아니라 어종별 헤드 가중치 방향(2,048차원)을 대상으로 같은 투영·occlusion을 적용.
3. 어류 데이터로 layer4를 미세조정한 ResNet-50과 비교해, 어종에 특화된 채널이 생기는지 확인.
4. G5의 촬영 단위 분할을 feature 분석에도 적용해 수족관 영상에서의 일반화를 보기.
5. 방법 비교를 더 많은 채널로 넓히고, relevance를 정하는 다른 방식(양수 부분만, 최댓값 등)과 Integrated Gradients·Grad-CAM 같은 다른 방법을 추가.
