# fish-lens 스크립트 안내

COEX 아쿠아리움 영상에서 어종별 학습 이미지를 만들고, 모델을 학습해 앱(ONNX)으로 내보내기까지 쓰는 파일들을 정리했습니다.
모든 명령은 프로젝트 폴더에서 `venv\Scripts\python.exe <파일>`로 실행합니다.

## 전체 순서

| 단계 | 파일 | 언제 |
|---|---|---|
| 1. 프레임 추출 | `extract_frames.py` | 새 촬영 영상이 들어왔을 때 |
| 2. 이름 정리 | `sync_species_names.py`, `normalize_frames.py`, `rename_species.py`, `label_sync.py` | 새 폴더나 스크린샷을 넣었을 때, 학명(라벨)·국명·영명을 바꿀 때 |
| 3. 검수 | `review_frames.py` | 추출 결과를 사람이 확인할 때 |
| 4. 학습 | `train_crop_classifier.py`, `train_detector.py` | 검수가 끝난 뒤 |
| 5. 평가 | `eval_pipeline.py` | 학습 직후 |
| 6. 앱 내보내기 | `export_onnx.py` | 결과가 괜찮을 때 |
| 확인용 | `live_demo.py`, `predict.py` | 학습된 모델을 직접 써 볼 때 |

## 데이터 파일

| 파일 | 내용 |
|---|---|
| `dataset/coex_aquarium/species.csv` | **종 이름의 기준 목록**(한국이름, 영어이름, 학명 등). 학명·영어·한글 이름은 모두 이 파일을 따릅니다. |
| `dataset/coex_aquarium/video_labels.csv` | 영상 파일마다 어떤 종이 찍혔는지. 모든 세션의 라벨이 여기 있고, `site` 열(coex / busan / common)이 그 세션의 영상·crop이 있는 곳입니다. |
| `dataset/coex_aquarium/species_info.csv` | 영상 없이 스크린샷만 있는 종 |
| `dataset/coex_aquarium/species_alias.csv` | iNaturalist에서 철자가 다른 학명 → species.csv 학명 |
| `dataset/coex_aquarium/` | COEX에서 찍은 영상: `videos/<세션>/`, 학습 crop `frames/<학명>/`, 학습 제외 crop `review/` |
| `dataset/busan_aquarium/` | 부산 아쿠아리움에서 찍은 영상(세션 261208). 폴더 구성은 COEX와 같음 |
| `dataset/inat_aquarium/<학명>/` | **공통(자체수집) 폴더**: iNaturalist 사진, 스크린샷 `ss_*`, 웹 사진 `<YYMMDD>_web_*`, YouTube 영상 crop `261204_*`, 검수 페이지에서 올린 사진 `<YYMMDD>_up_*`. 폴더에 있으면 학습에 쓰이고, 뺀 사진은 `dataset/_removed/<날짜>/dataset/inat_aquarium/`에 있습니다. YouTube 원본 영상은 `_videos/<세션>/` |

학습 클래스는 종 폴더 이름(학명)입니다. 위치를 정하는 코드는 `data_sites.py` 한 곳에 있습니다.

---

## 1. 프레임 추출

### `extract_frames.py`
영상에서 라벨 어종이 나오는 장면만 골라 crop 이미지로 저장합니다.

- **입력**: `dataset/<사이트>/videos/<세션>/*.mp4` + `video_labels.csv` (사이트 = 세션의 `site`: COEX는 `coex_aquarium`, 부산은 `busan_aquarium`).
  공통 폴더로 옮긴 인터넷 영상 세션(261204)은 손으로 정리한 결과가 지워지지 않게 실행을 거부합니다.
- **동작**
  1. 초당 4장 디코딩, 거의 변하지 않는 프레임은 건너뜀
  2. OWLv2로 물고기·가오리·상어·물범·펭귄 등 박스 검출
  3. 흐림·잘림 같은 품질 검사
  4. 같은 개체를 프레임 사이로 이어 트랙렛 생성
  5. 영상에서 가장 많이 나오는 개체, 다른 종 대표 이미지, 기존 분류기 판단을 함께 보고 라벨 어종인지 판정
  6. 서로 다른 장면 위주로 영상당 20~60장 선택(영상 길이에 비례)
- **출력**
  - `dataset/<사이트>/frames/<학명>/` 학습용 crop
  - `dataset/<사이트>/review/` 애매한 crop, `review/_held/` 분류기 판단과 크게 달라 보류한 영상
  - `output/coex_aquarium/<세션>/` manifest·tracks·videos CSV
- **예시**: `python extract_frames.py --session 261104`
- 번호가 붙은 영상(`Lutjanus_kasmira2.mp4` 등)은 같은 종 폴더로 들어갑니다.
- **최대한 많이 뽑기** (세션 261208에서 사용): 장수 제한 대신 "서로 충분히 다른 crop은 전부" 저장합니다.
  `python extract_frames.py --session 261208 --fps 6 --k 100000 --k-per-sec 0 --dedup 0.93 --novel-labels --big-ok 0.1`
  - `--dedup 0.93` 이미 고른 crop과 DINOv2 코사인 유사도가 0.93 이상이면 중복으로 보고 버림
  - `--novel-labels` 분류기가 모르는 새 어종에서 분류기의 엉뚱한 답을 "다른 종" 근거로 쓰지 않음
  - `--big-ok 0.1` 화면의 10% 이상을 차지하는 큰 개체(문어·거북·가오리 근접 촬영)는 화면 가장자리에 걸려도 사용
  - `--pass2-only` 검출 캐시가 있으면 판정·저장만 다시 실행(약 10분)
- **눈으로 본 결과 반영**: `output/coex_aquarium/<세션>/overrides.json`에 적어 두면 다음 실행부터 자동 적용됩니다.
  영상 ID는 `<세션>_<파일명(공백→_)>`, 트랙 번호는 `tracks.csv`의 `track` 값입니다.

  | 키 | 의미 |
  |---|---|
  | `only_track` | 이 트랙들만 라벨 어종(혼합 수조). 나머지는 전부 제외 |
  | `review_track` | 라벨 어종 후보지만 확신 없음 → `review/`로 보냄 |
  | `reject_track` | 대체로 맞는 영상에서 다른 어종 트랙만 제외 |
  | `main_track` | 이 트랙이 속한 군집을 라벨 어종으로 지정 |
  | `trust_label` | 분류기 판단과 달라 보류된 영상을 정상으로 인정 |
  | `hold` | 눈으로도 구분이 안 됨 → `review/_held/`로 보류 |
  | `skip` | 라벨 어종이 영상에 없음 → 아무것도 저장하지 않음 |

## 2. 이름 정리

### `sync_species_names.py`
`video_labels.csv`, `species_info.csv`의 영어·한글 이름을 `species.csv` 기준으로 채웁니다(학명으로 매칭).
species.csv에 없는 종은 목록으로 알려 줍니다.

```
python sync_species_names.py           # 바뀔 내용만 출력
python sync_species_names.py --apply   # 실제 수정
```

### `normalize_frames.py`
COEX·부산의 `frames/` 폴더를 돌면서 파일명을 폴더 이름에 맞춥니다.

- 스크린샷: `스크린샷 2026-11-17 155809.png` → `ss_<학명>_20261117_155809.png`
- 다른 영상 폴더에서 손으로 옮긴 crop: `<세션>_<학명>_m<k>_...jpg`로 바꾸고 manifest 경로도 갱신
- 라벨 파일과 `species.csv`에 모두 없는 폴더는 경고(그대로 두면 학습이 멈춤)

```
python normalize_frames.py             # 바뀔 내용만 출력
python normalize_frames.py --apply     # 실제 변경
```

## 3. 검수

### `rename_species.py` — 라벨(학명) 이름 바꾸기
학명이 곧 AI 라벨(학습 클래스 이름)이라, 라벨 표·어종 폴더·사진 파일 이름에 모두 그 이름이 들어 있습니다. 이 스크립트는 한 라벨의 이름을 그 모든 곳에서 한 번에 바꿉니다. 생물목록 DB 웹페이지의 **라벨 동기화** 버튼도 학명이 달라진 라벨에 이 스크립트를 씁니다(아래 `label_sync.py`, `species_db_app.py`).

```
python rename_species.py "Zebrasoma flavescens" "Zebrasoma aureum"           # 바뀔 내용만 출력
python rename_species.py "Zebrasoma flavescens" "Zebrasoma aureum" --apply   # 실제 변경 (MySQL이 떠 있으면 DB의 AI 라벨도 맞춤)
```

| 바뀌는 것 | 내용 |
|---|---|
| 라벨 표 | `species.csv`(학명), `video_labels.csv`·`species_info.csv`·`web_images.csv`(species), `species_alias.csv`(옛 이름을 가리키던 철자가 새 이름을 가리킴. 옛 이름이 iNaturalist 클래스 이름이면 새 이름의 별칭으로 남김) |
| 폴더 | COEX·부산의 `frames/<학명>`, `review/<학명>`, `review/_held·_rejected·_deleted/<학명>`, 자체수집 `dataset/inat_aquarium/<학명>`, `dataset/_removed/*/dataset/inat_aquarium/<학명>` |
| 파일 이름 | 영상 crop `<세션>_<학명>[_k]_f…_t….jpg`, 스크린샷 `ss_<학명>_<날짜>_<시각>.png` (다른 어종 폴더로 옮겨 둔 것 포함) |
| 영상 | 그 라벨의 영상 중 파일 이름이 옛 학명(뒤에 번호가 붙은 것 포함: `<학명>.mp4`, `<학명>2.mp4`, `<학명>_2.mp4`, `<학명> (3).mp4`, 밑줄로 쓴 `<Genus>_<species>2.mp4`)인 것: `videos/<세션>/`·`inat_aquarium/_videos/<세션>/`의 영상 파일, `video_labels.csv`(file), 그리고 영상 이름에 묶인 것 — 세션별 `cache/<영상 이름>.*`(.json 안의 file 포함), `thumbs/<영상 번호>_t*.jpg`, `manifest.csv`·`tracks.csv`·`videos.csv`·`overrides.json`·`review.html`의 영상 번호(video id), `mined.csv`. 눈으로 고른 결과(`overrides.json`)와 1차 캐시가 그대로 유효하고, crop 이름의 영상 순번도 그대로입니다 |
| 관리 파일 | 세션별 `manifest.csv`(species, dest)·`tracks.csv`·`videos.csv`·`removed_crops.csv`, `_removed/*/removed.csv`, `output/classifier_crops/views_pool.csv`·`upload_boxes.csv`(임베딩·박스 캐시가 그대로 유효), `dataset/sealife_images/images.csv`, MySQL의 AI 라벨(`species_csv_name`)과 이미지 원본 경로 |

- **바뀌지 않는 것**: 이름에 옛 학명이 없는 영상(오타로 찍힌 이름, 다른 이름으로 촬영한 영상 — 미리보기에 따로 알려 줌), NAS 등 다른 곳에 있는 영상 사본, `dataset/inat_aquarium_crops`와 iNat 표(받은 사진 기준이라 그대로 두어도 학습이 사진을 찾음), 이미 학습된 모델·앱의 클래스 이름(다음 학습 때 새 이름이 됨).
- **거부하는 경우**: 새 이름이 이미 있는 라벨(두 라벨을 합치지 않음), 새 이름의 폴더·파일·영상이 이미 있음, 영상 이름을 바꾸면 한 세션 안의 영상 순번(crop 이름의 `_k`)이 달라짐, 이 PC에서 `review_frames.py`가 매니페스트를 다시 읽지 못하는 예전 버전으로 떠 있음(재시작하면 됨).
- 중간에 실패하면 그때까지 한 것을 모두 되돌립니다. 바꾼 기록은 `output/species_rename/<시각>_<옛>__<새>/`에 남습니다(`plan.json`, 고치기 전 표 `before/`). 되돌리려면 두 이름을 바꿔서 다시 실행합니다.
- 데이터는 스크립트(또는 웹페이지 서버)가 도는 PC의 것만 바뀝니다.

### `label_sync.py` — 라벨 데이터를 생물목록(DB)에 맞추기
생물목록 DB 웹페이지의 **라벨 동기화** 버튼이 하는 일입니다. 목록(MySQL에 저장된 학명·국명·영명)이 기준이고, 라벨 데이터가 다르게 적고 있는 곳을 찾아 라벨 데이터를 고칩니다. 웹페이지에서 학명·국명·영명을 고쳐 저장하는 것만으로는 라벨 데이터가 바뀌지 않고, 이 동기화를 해야 바뀝니다.

```
python label_sync.py     # 지금 다른 곳만 출력 (아무것도 바꾸지 않음; 반영은 웹페이지의 [라벨 동기화])
```

비교는 AI 라벨(그 행의 라벨 데이터가 들어 있는 클래스, `sealife_entry.species_csv_name`)마다 합니다.

| 다른 것 | 바꾸는 것 |
|---|---|
| 학명 | 라벨 이름이 그 행의 학명과 다르면 `rename_species.py`로 라벨 이름을 바꿉니다(라벨 표, 어종 폴더, 사진 파일 이름, 영상 파일 이름, 관리 파일) |
| 국명·영명 | `species.csv`(한국이름, 영어이름, 코엑스 국명, 코엑스 영명, 부산 국명, 부산 영명)와 `video_labels.csv`·`species_info.csv`(korean_name, common_name, `*_coex`, `*_busan`)의 이름을 목록 값으로 고칩니다 |

- 목록에 값이 있는 이름만 비교합니다. 한국이름·영어이름은 코엑스 이름을 따릅니다. 목록에 한 지점 이름만 있으면, 라벨 데이터의 다른 지점 이름은 그것이 같은 값을 베껴 둔 것일 때만 함께 바뀝니다(목록에는 코엑스만 있고 라벨 데이터에 손으로 넣어 둔 부산 이름이 따로 있으면 그대로 둠).
- AI 라벨이 없는 행(라벨 데이터가 없는 종), 보유 지점·수조·수집여부·분포 등은 비교하지 않습니다. 목록에 없고 라벨 데이터에만 있는 종도 그대로입니다.
- 한 라벨을 여러 행이 함께 쓰는데 학명이 서로 다르면 바꾸지 않고 알려 줍니다(학명을 하나로 맞춘 뒤 다시).
- 이름만 바꾼 기록도 `output/species_rename/<시각>_<라벨>__names/`에 남습니다(고치기 전 표 `before/`). 앱에 들어가는 이름은 다음 `export_onnx.py` 때 반영됩니다.
- 동기화 뒤에는 `sync_species_names.py`가 바꿀 것이 없습니다(`species.csv`와 라벨 표가 같은 값이 됨).

### `review_frames.py`
`frames/`를 종별로 보여 주는 검수 웹페이지입니다. 같은 망의 다른 PC에서도 접속할 수 있습니다.
상단 데이터 선택: **COEX**(`/`), **부산**(`/?set=busan`), **자체수집(공통)**(`/?set=inat`), **전체**(`/?set=all`, 셋을 학습 클래스별로 합침).

- 위쪽: 학습에 들어가는 사진 → 선택 후 **삭제**하면 `review/_deleted/`로 이동(복구 가능)
- 아래쪽: 학습에 안 들어간 사진(review, 보류, 제외, 삭제) → **frames로 이동**
- **선택한 사진 어종 옮기기**: 잘못 분류된 사진을 다른 어종 폴더로 옮깁니다. 창에서 학명·국명·영명으로 검색해 어종을 누르면(또는 ↑↓ + Enter) 바로 이동합니다.
  - 모은 곳은 바뀌지 않습니다: COEX 사진은 COEX, 부산 사진은 부산, 자체수집 사진은 `dataset/inat_aquarium/` 안의 새 어종 폴더로 이동
  - 제외 사진은 새 어종의 '제외' 칸으로 가고(제외 사유 유지), 창에서 **학습 사진으로 넣기**를 체크하면 학습 사진이 됩니다.
  - 학습은 폴더 이름으로 어종을 정하므로 옮긴 사진은 다음 학습부터 새 어종으로 들어갑니다. 파일 이름은 그대로이며, COEX·부산 crop 이름은 `normalize_frames.py --apply`로 맞출 수 있습니다.
  - 어종 목록은 `species.csv`와 라벨 파일에서 옵니다. 목록에 없는 어종은 `species.csv`에 추가한 뒤 페이지를 새로고침하면 나옵니다.
- **사진올리기**: 어종 이름 옆을 체크하고 사진 파일을 페이지에 끌어다 놓으면 올릴 곳(COEX / 부산 / 자체수집)과 날짜를 묻습니다. 그곳에 이미 있는 날짜가 장수와 함께 나오고, 다른 날짜를 직접 넣을 수도 있습니다.
  - 저장 위치: COEX·부산은 `frames/<학명>/`, 자체수집은 `dataset/inat_aquarium/<학명>/`. 이름은 `<고른 날짜>_up_<원래 이름>`이라 날짜 선택에서 그 날짜로 묶입니다(자체수집 화면은 날짜가 아니라 제외 사유로 나누므로 파일 이름에만 남음).
  - 올린 사진은 다음 학습부터 쓰입니다(물고기 위치는 학습할 때 자동으로 찾음, 아래 `train_crop_classifier.py`).
- 날짜 선택: 한 촬영 세션의 영상 어종과 사진만 보기
- 주소: `http://localhost:8765`, `http://<PC IP>:8765`
- **자체수집(공통) 보기**: `/?set=inat`은 `dataset/inat_aquarium`을 같은 방식으로 봅니다.
  - 위쪽: 폴더에 남아 있는 사진(학습에 쓰임) → **삭제**하면 `dataset/_removed/<오늘 날짜>/dataset/inat_aquarium/<종>/`으로 이동하고 그날 `removed.csv`에 `removed_by_hand`로 기록
  - 아래쪽: 제외된 사진(`dataset/_removed/*/`) → **되돌리기**하면 원래 폴더로 복귀하고 `removed.csv`에서 빠짐
  - 날짜 선택 자리는 **제외 사유** 선택이 됩니다(물고기가 작음, 흐림 등). 사진에 마우스를 올리면 사유가 보입니다.
  - 2026-11-27 자동 정리 기준(4,161장 제외, `dataset/_removed/261127/removed.csv`): 물고기 박스 없음 / 박스가 사진의 10% 미만이거나 긴 변 224px 미만 / 검출 점수 0.40 미만 / 선명도(박스 안 Laplacian 분산, 긴 변 256px 기준) 30 미만

## 4. 학습

### `train_crop_classifier.py` — 분류기
crop 이미지를 보고 어종을 맞히는 모델입니다.

- **데이터**: COEX·부산 `frames/`의 영상 crop + 공통 폴더의 YouTube crop·스크린샷·웹 사진 + iNaturalist 수족관 사진 crop
- **검수 페이지에서 올린 사진** `<YYMMDD>_up_*`: 세 폴더 어디에 있든 읽습니다. 물고기 위치는 지금 검출기로 찾고(여러 마리면 검출 점수 × 크기 × 그 어종일 확률이 가장 높은 박스), 못 찾거나 산호면 사진 전체를 씁니다. 박스가 사진의 15%보다 작으면, 짧은 변이 64px 이상이고 분류기가 사진 전체보다 그 어종에 더 가깝다고 볼 때만 박스를 씁니다(바짝 자른 스크린샷에서 지느러미나 다른 물고기를 고르는 것을 막음). 찾은 박스는 `output/classifier_crops/upload_boxes.csv`에 남아 다음 학습에 다시 쓰입니다.
- **모델**: 고정된 DINOv2 ViT-S/14 특징 → 선형 분류 헤드 2개(crop용, 사진 전체용)
- **평가**: iNat 사진을 수족관 단위로 나눈 5-fold 교차검증, COEX 영상 crop 정확도(E4)
- **출력**: `output/classifier/dinov2_vits14_crop/` (head.pt, head_full.pt, labels.json)
- **특징 캐시**: 한 번 계산한 사진별 특징은 `output/classifier_crops/views_pool.npy`(목록 `views_pool.csv`)에 계속 남고, 다음 학습에서는 새로 들어오거나 바뀐 사진만 계산합니다(경로·박스가 같고 파일이 계산 시점보다 오래된 사진은 재사용). `--sites`·`--until`로 일부만 학습해도 나머지 사진의 특징은 지워지지 않습니다. `views.npy`와 `samples.csv`는 마지막 학습에 쓴 사진만 담습니다. 전부 다시 계산하려면 `--re-embed`.
- **옵션**: `--no-eval` — 5-fold 검증을 건너뛰고 최종 헤드만 학습(정확도 수치는 안 나옴)
- **옵션**: `--sites <카테고리…>` — 학습에 쓸 데이터 카테고리 선택. `coex`(COEX), `busan`(부산), `inat`(자체수집 = 공통 폴더) 중에서 고르고, 안 쓰면 `all`(전체)입니다. 여러 개는 띄어 쓰거나 `+`로 잇습니다(`--sites coex+inat`).

  | 학습 데이터 | 명령 |
  |---|---|
  | COEX만 | `python train_crop_classifier.py --sites coex` |
  | 부산만 | `python train_crop_classifier.py --sites busan` |
  | COEX + 자체수집 | `python train_crop_classifier.py --sites coex inat` |
  | 부산 + 자체수집 | `python train_crop_classifier.py --sites busan inat` |
  | COEX + 부산 | `python train_crop_classifier.py --sites coex busan` |
  | 전체 | `python train_crop_classifier.py` |

  - 카테고리는 **사진이 놓인 폴더**로 정해집니다. `dataset/coex_aquarium/frames/` = coex, `dataset/busan_aquarium/frames/` = busan, `dataset/inat_aquarium/` = inat(iNaturalist 사진, YouTube crop, 스크린샷, 웹 사진). 검수 페이지에서 올린 사진은 올린 곳의 카테고리입니다.
  - 고른 카테고리에 사진이 있는 종만 클래스가 됩니다. 고르지 않은 카테고리는 읽지 않으므로, 그쪽이 검수 중이어도 영향이 없습니다.
  - 결과는 전체 학습과 **같은 폴더에 덮어씁니다**(`output/classifier/dinov2_vits14_crop/`, `output/classifier_crops/`). 그래서 `export_onnx.py`, `install_app_models.py`는 그대로 쓰면 됩니다. 어떤 선택으로 학습했는지는 config.json의 `training.sites`, labels.json 각 종의 `sites`, samples.csv의 `site` 열에 남습니다.
  - 특징 캐시는 선택과 상관없이 `output/classifier_crops/views_pool.npy`에 모아 두므로, 조합을 바꿔 가며 학습해도 같은 사진을 다시 계산하지 않습니다.
  - `inat`이 빠진 선택(COEX만, 부산만, COEX + 부산)은 5-fold 검증을 건너뜁니다(검증 사진이 iNat 사진이라서). 같은 이유로 `eval_pipeline.py`, `train_detector.py`도 그 상태에서는 안내 메시지를 내고 멈춥니다. 이런 모델의 정확도는 내보낸 뒤 `eval_xlsx.py`로 확인하세요.
  - `mine_frames.py`와 올린 사진의 물고기 위치 찾기는 지금 학습돼 있는 분류기를 씁니다. 일부 카테고리로만 학습해 둔 상태에서는 그 분류기가 모르는 종이 늘어나므로, 이 작업 전에는 전체로 다시 학습해 두세요.
  - `--until`과 함께 쓸 수 있습니다(예: `--sites coex inat --until 261204`).
- **옵션**: `--until YYMMDD` — 그날까지 수집한 데이터만 사용. 더 나중 세션(`video_labels.csv`의 session)의 영상 crop, 더 나중 날짜의 스크린샷(`ss_..._YYYYMMDD_...`)·웹 사진(`YYMMDD_web_...`)·올린 사진(`YYMMDD_up_...`)은 읽지 않습니다. 파일은 그대로 있고, 그 세션에만 있는 종은 이번 학습의 클래스에서 빠집니다. 검수 중인 세션을 빼고 학습할 때 씁니다(예: 261208 검수 중 → `--until 261204`). 사용한 날짜와 세션 목록은 config.json의 `training.data_until`, `training.coex_sessions`에 남습니다.

### `train_detector.py` — 검출기
사진에서 물고기 위치(박스)를 찾는 모델입니다. 별도 박스 라벨 없이, OWLv2가 찾은 박스를 정답으로 써서 작은 모델로 옮겨 배웁니다.

- **모델**: 고정된 DINOv2 ViT-S/14 + CenterNet 방식 검출 헤드(약 100만 파라미터), 입력 336px
- **출력**: `output/detector/dinov2_vits14_336/` (head.pt, eval.json)

> 백본(DINOv2)은 두 모델 모두 고정이고, 학습되는 것은 헤드뿐입니다.

## 5. 평가

### `eval_pipeline.py`
앱과 같은 방식(검출 → crop → 분류)으로 학습에 쓰지 않은 iNat 사진에서 top-1/top-5 정확도를 잽니다.
사진 전체 모델과 박스 모델을 합치는 방식 등 여러 조합을 비교합니다.
검출기 데이터 목록(`output/detector/data/index.json`)은 읽기만 합니다. 새 세션 영상을 검출기 데이터에 넣는 것은 `train_detector.py`만 합니다.
검증 사진이 iNat 사진이므로, 분류기를 `inat` 없이 학습한 상태(`--sites coex` 등)에서는 실행되지 않습니다.

### 학습 한 번에 돌리기

```
python normalize_frames.py --apply
python train_crop_classifier.py > output/run_1_classifier.log 2>&1
python train_detector.py        > output/run_2_detector.log   2>&1
python eval_pipeline.py         > output/run_3_eval.log       2>&1
```

`train_detector.py`에는 날짜 옵션이 없습니다. `video_labels.csv`에 있는 영상 중 아직 검출기 데이터에 없는 것을 모두 추가하므로, 검수 중인 세션이 있을 때는 돌리지 말고 기존 검출기를 그대로 쓰세요.
카테고리 선택(`--sites`)도 분류기에만 있습니다. 검출기는 어종과 상관없이 물고기 위치만 찾으므로 항상 전체 데이터로 학습합니다.

카테고리별 모델을 만들 때(예: COEX만):

```
python train_crop_classifier.py --sites coex > output/run_1_classifier.log 2>&1
python export_onnx.py
python eval_xlsx.py            # 내보낸 모델을 검증용 엑셀 사진으로 채점
```

## 6. 앱 내보내기

### `export_onnx.py`
학습된 검출기·분류기를 하나의 ONNX(fp32)로 묶고 PyTorch 결과와 일치하는지 검증합니다.

- **출력**: `output/onnx/fish_lens/` (model.onnx, labels.json, preprocess.json)
- labels.json의 이름은 `species.csv` → 라벨 파일 순으로 가져옵니다.
- 앱에 넣을 때는 아래 `install_app_models.py`를 씁니다.

### `install_app_models.py`
내보낸 모델을 앱(`F:\AndroidStudioProjects\fishlens`)에 **버전으로** 넣습니다. 앱 화면에서 버전을 골라 쓸 수 있습니다.

- 위치: `app/src/main/assets/models/<YYMMDD>/` (detector.onnx, classifier.onnx, labels.json, pipeline.json, model_info.json)
- 앱에는 **최신 포함 최대 3개**만 둡니다. 넘치면 가장 오래된 버전을 `output/backup/model_<YYMMDD>/app_assets/`에 복사한 뒤 앱에서 지웁니다.
- 버전 하나가 약 180MB라 3개면 APK가 약 540MB입니다.
- `model_info.json`의 top1/top5는 `eval_pipeline.py`를 그 모델 학습 뒤에 돌렸을 때만 들어갑니다(이전 모델의 수치가 따라붙지 않게).

```
python install_app_models.py                     # output/onnx/fish_lens를 오늘 날짜 버전으로
python install_app_models.py --version 261203
python install_app_models.py --from output/backup/model_261130/app_assets --version 261130
python install_app_models.py --list
```

## 확인용 도구

### `live_demo.py`
연결된 카메라 화면이나 업로드·붙여넣기한 사진을 `fish_api.py`와 똑같이 판정해 주 박스와 top-5 종을 보여 주는 테스트 페이지입니다(사진은 원본 그대로 전송).
"모든 물고기 박스"를 켜면 물고기마다 박스와 top-1을 보여 주지만, API·앱과 다른 계산(crop head만)입니다. 모델을 새로 내보내면 다시 실행해야 합니다.
`http://localhost:8766`, 휴대폰 카메라는 `https://<PC IP>:8767`(자체 서명 인증서).

### `predict.py`
이미지 파일을 넣으면 종 예측을 출력합니다. 예: `python predict.py 사진.jpg --topk 3`

### `fish_api.py`
사진을 올리면 top-5 어종(확률, 한국어 이름, 영문명, 학명)을 JSON으로 돌려주는 REST API입니다. `output/onnx/fish_lens`의 ONNX 모델을 씁니다(torch 없이 onnxruntime으로 추론).
- 실행: `powershell -ExecutionPolicy Bypass -File run_api.ps1` — uvicorn(`127.0.0.1:8000`, 내부 http)과 Caddy(`443`, https)를 함께 띄웁니다. Ctrl+C로 둘 다 종료.
- https: 외부 443 → 이 PC 443(Caddy) → uvicorn. [Caddyfile](../Caddyfile) 설정대로 Caddy가 Let's Encrypt IP 인증서(shortlived, 약 6.7일)를 받고 만료 전에 자동 갱신·적용합니다(재시작 없음).
- 문서(Swagger): `https://<공인IP>/docs`, 이 PC에서는 `http://127.0.0.1:8000/docs`
- `POST /api/v1/predict` (multipart `image`, 선택 `?top_k=5`), `GET /api/v1/model`, `GET /api/v1/species`
- 재학습 후 `export_onnx.py`를 다시 돌리면 서버 재시작만으로 새 모델이 반영됩니다.

## 모델 해석·비교 (앱에는 들어가지 않음)

| 스크립트 | 내용 | 출력 |
|---|---|---|
| `explain_classes.py` | DINOv2 분류기: 어종 점수가 이미지의 어느 영역에 의존하는지(occlusion) | `output/class_patterns/` |
| `explain_features.py` | DINOv2 백본 내부 유닛이 반응하는 패턴(guided projection · SmoothGrad · feature mask · occlusion · activation maximization · ablation) — [feature_visualization.md](feature_visualization.md) | `output/feature_patterns_v3/` (이전 이미지 집합: `output/feature_patterns_v2/`, `output/feature_patterns/`) |
| `train_crop_backbone.py` | 다른 고정 백본(기본 `resnet50`)으로 같은 crop·같은 클래스·같은 분할에서 선형 헤드를 학습하고 DINOv2와 비교. `samples.csv`와 DINOv2 파일은 읽기만 함 | `output/classifier/resnet50_crop/`, `output/backbones/resnet50/`, `output/resnet50_visualization/backbone_comparison/` |
| `explain_resnet_features.py` | ResNet-50 feature map의 DeconvNet 방식 투영, Backprop·Guided Backprop 비교, occlusion·deletion — [resnet_feature_visualization.md](resnet_feature_visualization.md) | `output/resnet50_visualization/` |

```
python train_crop_backbone.py --c-grid 1 100 > output/resnet50_1_classifier.log 2>&1   # 임베딩 → 헤드 → 평가·비교
python explain_resnet_features.py --selftest                                          # 일부 crop으로 검증
python explain_resnet_features.py --layers all --top-k 9 --select both                # 모든 채널의 top-9 투영 패널
```

---

## 생물목록 DB (MySQL)

### `build_species_db.py`
씨라이프 전체생물목록 xlsx(기본 `dataset/261210_씨라이프_전체생물목록.xlsx`)를 MySQL `fish_lens` DB에 넣습니다. 실행할 때마다 `sealife_*` 표를 지우고 다시 만들므로, 새 목록이 오면 `--xlsx dataset/<새 목록>.xlsx`로 다시 돌리면 됩니다. 단, 웹페이지(`species_db_app.py`)에서 고친 내용이 있으면(`sealife_edit_log`에 행이 있으면) 멈추고, `--force`를 줘야 다시 만듭니다(그때 xlsx에 있는 컬럼은 웹에서 고친 글자가 xlsx 값으로 돌아가고, 수정이력·렌더링 여부와 xlsx에 없는 분포·크기·보존 등급·해설은 같은 NO·학명이면 남습니다). 이름은 목록에 적힌 그대로 넣습니다. 웹페이지에서 추가한 행은 xlsx에 없으므로 `--force`로 다시 만들면 사라집니다. 라벨 데이터(`species.csv` 등)의 이름은 웹페이지의 **라벨 동기화**로 이 목록에 맞춥니다.

| 표 / 뷰 | 내용 |
|---|---|
| `sealife_entry` | NO마다 한 행: 학명, 보유 지점(공통·코엑스·부산), `species_csv_name`(웹페이지의 **AI 라벨**: 그 종의 사진이 학습되는 클래스 이름. 라벨 데이터(`species.csv`·`video_labels.csv`·`species_info.csv`·iNat 클래스)에 있는 이름이며 `species_alias.csv`를 거친 것 포함; 없으면 NULL. 웹페이지에서 학명을 고쳐 라벨 데이터에 없는 이름이 되면, 라벨 동기화 전까지 고치기 전의 클래스를 그대로 가리킴) |
| ↳ `owned_image`, `internet_image` | **보유 이미지**(코엑스·부산에서 찍은 사진 중 가장 명확한 1장)와 **인터넷 대표 이미지**(학명으로 검색한 사진 또는 자체수집 폴더 사진 1장). 경로가 아니라 이미지 파일 자체(JPEG/PNG 바이트)가 들어 있고, 알맞은 사진이 없으면 NULL |
| ↳ `image_rendered` | **이미지 렌더링 여부**(0 미완료 / 1 완료). 웹페이지의 체크박스로 바꾸며, 다시 만들어도 같은 NO·학명이면 유지 |
| ↳ `distribution`, `size_cm`, `conservation_status`, `description` | **분포**, **크기(cm)**, **보존 등급**, **해설**. xlsx에 없는 컬럼이라 웹페이지에서만 입력합니다(비어 있으면 NULL, 글자 그대로 저장: 크기도 `30~40`처럼 글자). 다시 만들어도 같은 NO·학명이면 유지. 예전에 만든 DB에는 웹페이지를 띄울 때 자동으로 추가됩니다 |
| `sealife_image_info` | 이미지마다 크기·형식과 출처(촬영 지점 / iNaturalist·YouTube·자체수집, 라이선스, 저작자, 링크, 원본 파일), 비어 있으면 그 이유 |
| `sealife_entry_site` | NO × 지점(`coex`·`busan`): 국명, 영명, 전시중인 수조(원문), 수집여부 |
| `sealife_tank`, `sealife_entry_tank` | 목록에 나온 수조(COEX `(1) 별빛바다`, 부산 `B2_05_상어탐험대`·`SN 1` 등)와 종-수조 연결 |
| `sealife_issue` | 확인이 필요한 곳: species.csv와 이름이 다름, species.csv에 없는 학명, 같은 학명이 두 번, 시트끼리 다른 값 등 |
| `sealife_meta` | 원본 파일, sha256, 만든 시각 |
| `sealife_edit_log` | 웹페이지 수정이력: 시각, 수정자, NO, 항목, 이전 값, 새 값. 다시 만들어도 지우지 않음 |
| `sealife_list` (뷰) | 첫 시트처럼 NO마다 한 줄 (+ 분포·크기·보존 등급·해설) |
| `sealife_tank_species` (뷰) | 수조별 종 |

- 이미지 원본: `dataset/sealife_images/`(`owned/`, `internet/`, 목록 `images.csv`). 스크립트가 이 폴더를 읽어 DB에 넣습니다. 사진을 바꾸려면 파일을 바꾸거나 `images.csv`의 `file`을 고친 뒤 다시 실행하세요(`file`을 비우면 NULL). 폴더가 없으면 DB에 이미 들어 있는 이미지를 그대로 유지합니다.
- 이미지 꺼내기: `SELECT owned_image FROM sealife_entry WHERE no = 3`의 결과 바이트를 그대로 `.jpg`로 저장하면 됩니다(형식은 `sealife_image_info.mime`). `sealife_list` 뷰에는 이미지 대신 `has_owned_image`, `has_internet_image`만 있습니다(`image_rendered`는 그대로 있음).
- 접속 정보: 프로젝트 `.env`의 `MYSQL_HOST/PORT/DATABASE/USER/PASSWORD` (`MYSQL_ROOT_PASSWORD`는 관리용).
- MySQL 8.4 서버는 `D:\mysql`에 있고(Windows 서비스 아님, `127.0.0.1:3306`만 받음) PC를 켠 뒤 직접 띄워야 합니다:
  `powershell -ExecutionPolicy Bypass -File D:\mysql\start.ps1` / 끄기 `D:\mysql\stop.ps1`. 설정 `D:\mysql\my.ini`, 로그 `D:\mysql\mysqld.err`.

```
python build_species_db.py
D:\mysql\server\bin\mysql.exe --defaults-file=D:\mysql\my.ini -u fishlens -p fish_lens   # 비밀번호: .env의 MYSQL_PASSWORD
SELECT tank, korean_name, status FROM sealife_tank_species WHERE site='coex' ORDER BY number;
SELECT * FROM sealife_issue;
```

### `species_db_app.py` + `static/species_db.html`
위 DB를 보고 고치는 웹페이지입니다. MySQL이 떠 있어야 합니다.

```
python species_db_app.py                    # http://127.0.0.1:8100, 내부망에서는 http://172.30.1.66:8100 (로그인 없음)
python species_db_app.py --host 127.0.0.1   # 이 PC에서만
```

- 표: NO, 학명, 보유 지점, 지점별 국명·영명·수조·수집여부, 분포, 크기(cm), 보존 등급, 해설, AI 라벨, 보유 이미지, 인터넷 대표 이미지(출처·라이선스), 이미지 렌더링 여부. 머리글을 누르면 정렬, 그 아래 칸은 컬럼별 필터, 위쪽은 전체 검색.
- 이미지: 행마다 **다운로드**(DB에 든 원본 그대로, 파일 이름 `NNN_<학명>_보유|인터넷.jpg`), 썸네일을 누르면 크게 보기.
- **컬럼 숨기기**: 고른 컬럼을 감춥니다(브라우저에 기억). **엑셀 다운로드**는 보이는 컬럼만, 382행 전체를 원본 목록과 같은 모양(머리글 자동 필터, 틀 고정)으로 내려받고 이미지는 썸네일로 들어갑니다. 화면에서 건 필터·검색과는 무관하게 전체 행이 들어갑니다.
- **수정**: 글자 칸을 눌러 고치고(Enter 확정, Esc 취소) 보유 지점은 목록에서 고르고, 이미지 렌더링 여부는 체크박스로 바꿉니다. 어느 것이든 **저장**을 눌러야 DB에 들어갑니다(체크박스도 누르는 즉시 저장되지 않음). 저장 전까지 수정한 칸은 노란 바탕·주황 테두리·모서리 표시로 구분되고, 칸에 마우스를 올리면 수정 전 값이 보입니다. **되돌리기**는 저장하지 않은 수정을 모두 취소합니다. **저장**을 누르면 바뀌는 칸 목록을 보여 주고 수정자 이름을 물은 뒤 DB에 반영합니다. 이름은 브라우저마다 기억하며, 머리글 오른쪽의 "수정자: …"를 눌러 바꿉니다. 그 사이 다른 사람이 같은 칸을 바꿨으면 저장하지 않고 알려 줍니다. 수조 칸을 고치면 `sealife_tank`·`sealife_entry_tank`도 다시 맞춥니다. AI 라벨과 이미지·출처는 화면에서 고칠 수 없습니다.
- **행 추가**: 맨 위에 새 행(연두색)이 생깁니다. 칸을 채우고 **저장**을 눌러야 DB에 들어가며, 학명과 보유 지점은 꼭 넣어야 합니다. NO는 저장할 때 마지막 번호 다음으로 정해집니다. 저장 전에는 행의 **취소**나 **되돌리기**로 지울 수 있습니다. 저장한 행을 지우는 기능은 없습니다.
- **라벨 동기화**: 학명·국명·영명을 고쳐 저장해도 라벨 데이터(라벨 표, 어종 폴더, 사진 파일 이름)는 그대로입니다. **라벨 동기화**를 누르면 목록(저장된 값)과 라벨 데이터를 비교해 다른 곳을 라벨별로 보여 주고(줄 그은 값 = 지금 라벨 데이터, 초록 = 목록), 고른 것만 목록 기준으로 바꿉니다(위 `label_sync.py`). 버튼의 숫자는 지금 다른 라벨 수입니다. 학명이 라벨과 달라진 행은 AI 라벨 칸이 주황색으로 보입니다. 저장하지 않은 수정이 있으면 먼저 저장해야 합니다. 바뀌는 것은 이 페이지 서버가 도는 PC의 데이터뿐이고, 수정이력에 "라벨 동기화: …"로 남습니다.
  - 학명을 고쳐도 그 행은 고치기 전의 AI 라벨을 계속 가리킵니다(동기화하면 그 라벨의 이름이 새 학명으로 바뀜). 단, 새 학명이 이미 있는 다른 라벨이면 그 라벨을 가리키고, 같은 라벨을 다른 행이 학명으로 가리키고 있으면(중복 행을 고친 경우) 고친 행은 AI 라벨이 없어집니다.
- **해설**은 글이 길어 두 줄까지만 보이고 뒤는 말줄임표(…)로 줄입니다. 칸을 누르면 전체가 펼쳐져 고칠 수 있고, 마우스를 올리면 전체 글이 보입니다(5,000자까지; 분포 500자, 크기·보존 등급 100자). 엑셀에는 전체 글이 들어갑니다.
- 머리글 오른쪽에 **최근 수정** 일시와 수정자가 보입니다(누르면 수정이력).
- **수정이력**: 전체 또는 NO별(행의 "이력")로 누가 언제 무엇을 어떻게 바꿨는지 봅니다(`sealife_edit_log`).
- `sealife_issue`는 마지막으로 `build_species_db.py`를 돌린 때의 내용이라 웹에서 고친 것은 반영되지 않습니다.

---

## 그 밖의 파일

| 파일 | 내용 |
|---|---|
| `fish_detector.py` | 검출기 모델 정의(train_detector, predict, export에서 사용) |
| `fish_crop.py` | crop 규칙(박스 + 여백). 학습·추론·앱이 모두 같은 규칙을 씀 |
| `crop_inat.py` | iNat 수족관 사진에서 물고기를 잘라 학습용 crop 생성 |
| `backbones.py` | 비교 실험용 백본 목록(DINOv2, ConvNeXt V2, Swin V2, torchvision ResNet-50 등) |
| `resnet_deconv.py` | ResNet-50의 연산별 forward와 그 역연산(transposed convolution, BatchNorm, unpooling, ReLU 규칙). `explain_resnet_features.py`가 사용 |
| `analyze_dinov2.py`, `linear_probe.py`, `compare_backbones.py` | 백본 비교 실험 |
| `train_classifier.py` | 이전 방식(사진 전체) 분류기 학습 |
| `segment_fish.py`, `segment_samples.py` | SAM으로 물고기 윤곽 추출(실험) |
| `app.py` | OpenAI Vision API 테스트 서버(별도 실험) |
