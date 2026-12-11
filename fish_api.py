"""
Fish Lens 어종 인식 API (FastAPI + ONNX Runtime)

학습된 모델(output/onnx/fish_lens: detector.onnx + classifier.onnx)로 사진 속 물고기 어종을 예측합니다.
전처리는 pipeline.json / export_onnx.onnx_pipeline 과 동일합니다.

실행 (외부 https://<공인IP> -> 공유기 443 -> 이 PC 443 Caddy -> 127.0.0.1:8000 uvicorn):
    powershell -ExecutionPolicy Bypass -File run_api.ps1
    Caddy(Caddyfile)가 Let's Encrypt IP 인증서(약 6.7일)를 받고 만료 전에 자동 갱신합니다.
    API만 내부에서 띄우기:
    venv\\Scripts\\python.exe -m uvicorn fish_api:app --host 127.0.0.1 --port 8000 --proxy-headers --forwarded-allow-ips=127.0.0.1
문서:
    Swagger UI  https://<공인IP>/docs      (이 PC에서는 http://127.0.0.1:8000/docs)
    ReDoc       https://<공인IP>/redoc
    OpenAPI     https://<공인IP>/openapi.json

환경변수:
    FISH_MODEL_DIR   모델 폴더 (기본 output/onnx/fish_lens)
    FISH_INT8=1      양자화(int8) 모델 사용 (파일은 작지만 CPU에서 더 느리고 top-1 일치율 95%)
"""

import io
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

import fish_crop as F

ROOT = Path(__file__).parent
MODEL_DIR = Path(os.getenv("FISH_MODEL_DIR", ROOT / "output" / "onnx" / "fish_lens"))
USE_INT8 = os.getenv("FISH_INT8", "0") == "1"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
PHOTO_RESIZE, PHOTO_SIZE = 256, 224  # 'photo' 입력: 짧은 변 256 -> 중앙 224 (export_onnx.preprocess_img)
EVAL_FILE = ROOT / "output" / "detector" / "dinov2_vits14_336" / "pipeline_strategies.json"


# ---------------------------------------------------------------- 모델 로드

def _session(name: str) -> ort.InferenceSession:
    path = MODEL_DIR / (name.replace(".onnx", "_int8.onnx") if USE_INT8 else name)
    if not path.exists():
        raise SystemExit(f"모델 파일이 없습니다: {path} (export_onnx.py로 먼저 내보내세요)")
    return ort.InferenceSession(str(path), providers=[p for p in ort.get_available_providers() if p != "AzureExecutionProvider"])


PIPELINE = json.loads((MODEL_DIR / "pipeline.json").read_text(encoding="utf-8"))
LABELS = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
SCORE_THRESHOLD = float(PIPELINE["detector"]["score_threshold"])
DET = _session(PIPELINE["detector"]["file"])
CLS = _session(PIPELINE["classifier"]["file"])
assert len(LABELS) == PIPELINE["classifier"]["output"]["probs"][1], "labels.json과 classifier 클래스 수가 다릅니다"

try:
    _EVAL = json.loads(EVAL_FILE.read_text(encoding="utf-8"))["full+main"]
except (OSError, KeyError):
    _EVAL = None


# ---------------------------------------------------------------- 추론

def photo_input(img: Image.Image) -> np.ndarray:
    w, h = img.size
    s = PHOTO_RESIZE / min(w, h)
    img = img.resize((max(PHOTO_RESIZE, round(w * s)), max(PHOTO_RESIZE, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = round((w - PHOTO_SIZE) / 2), round((h - PHOTO_SIZE) / 2)
    return F.to_array(img.crop((left, top, left + PHOTO_SIZE, top + PHOTO_SIZE)))


def predict(img: Image.Image):
    """pipeline.json 순서 그대로: 검출 -> 주 박스 선택 -> crop + 전체사진 두 입력으로 분류."""
    lb, s, (ox, oy) = F.letterbox(img, F.DET_SIZE)
    boxes, scores = DET.run(None, {"image": F.to_array(lb)[None]})
    boxes, scores = boxes[0], scores[0]
    keep = scores >= SCORE_THRESHOLD
    w, h = img.size
    boxes = np.clip((boxes[keep] - np.array([ox, oy, ox, oy])) / s, 0, [w, h, w, h])
    scores = scores[keep]
    i = F.main_box_index(boxes, scores, w, h)
    box, box_score = (boxes[i], float(scores[i])) if i >= 0 else (None, None)
    probs = CLS.run(None, {"crop": F.to_array(F.classifier_input(img, box))[None],
                           "photo": photo_input(img)[None]})[0][0]
    return box, box_score, probs


# ---------------------------------------------------------------- 스키마

class SpeciesPrediction(BaseModel):
    rank: int = Field(..., description="순위 (1 = 가장 유력)", examples=[1])
    confidence: float = Field(..., ge=0, le=1, description="예측 확률 (0~1). 5개 후보의 합은 1 이하",
                              examples=[0.936])
    confidence_percent: float = Field(..., description="예측 확률(%) — 소수 첫째 자리 반올림", examples=[93.6])
    korean_name: str = Field(..., description="한국어 이름 (없으면 영문명)", examples=["골든트레발리"])
    english_name: str = Field(..., description="영문 일반명 (없으면 학명)", examples=["Golden trevally"])
    scientific_name: str = Field(..., description="학명", examples=["Gnathanodon speciosus"])
    family: str = Field("", description="과(科) 학명", examples=["Carangidae"])


class Detection(BaseModel):
    found: bool = Field(..., description="물고기 박스를 찾았는지. false면 사진 전체로 분류했음")
    box: list[float] | None = Field(None, description="분류에 쓴 주 박스 [x0, y0, x1, y1] (원본 사진 픽셀, EXIF 회전 적용 후)",
                                    examples=[[8.0, 18.0, 182.0, 102.0]])
    score: float | None = Field(None, description="검출 점수 (0~1)", examples=[0.91])


class PredictResponse(BaseModel):
    top5: list[SpeciesPrediction] = Field(..., description="확률이 높은 순서의 상위 후보 (기본 5개)")
    detection: Detection
    image_size: list[int] = Field(..., description="[너비, 높이] (EXIF 회전 적용 후)", examples=[[200, 120]])
    elapsed_ms: float = Field(..., description="서버 추론 시간(ms)", examples=[250.3])


class ModelInfo(BaseModel):
    num_classes: int = Field(..., examples=[213])
    trained_at: datetime | None = Field(None, description="어종 분류 모델의 최종 학습 일시 (ISO 8601, 시간대 포함). 기록이 없으면 null",
                                        examples=["2026-11-30T18:10:53+09:00"])
    precision: str = Field(..., examples=["fp32"])
    providers: list[str]
    score_threshold: float = Field(..., description="검출 박스 최소 점수")
    eval_top1: float | None = Field(None, description="검증 사진 기준 top-1 정확도 (검출+분류 전체 파이프라인)")
    eval_top5: float | None = Field(None, description="검증 사진 기준 top-5 정확도")


class SpeciesItem(BaseModel):
    index: int
    korean_name: str
    english_name: str
    scientific_name: str
    family: str


class ErrorResponse(BaseModel):
    detail: str


# ---------------------------------------------------------------- 앱

app = FastAPI(
    title="Fish Lens 어종 인식 API",
    version="1.0.0",
    description=(
        "물고기 사진을 올리면 어종 **상위 5개 후보**와 각 후보의 **예측 확률**, "
        "**한국어 이름 / 영문명 / 학명**을 돌려줍니다.\n\n"
        "**동작 방식**\n"
        "1. 검출 모델(DINOv2 ViT-S/14)이 사진에서 물고기 박스를 찾고, 점수와 크기로 주 박스 하나를 고릅니다.\n"
        "2. 분류 모델이 *주 박스 crop* 과 *사진 전체* 두 입력의 확률을 평균해 어종을 예측합니다. "
        "박스가 없으면 사진 전체를 씁니다.\n\n"
        "**참고**\n"
        "- `confidence`는 모델이 그 후보에 준 확률이며, 모델 전체의 정확도와는 다릅니다. "
        "모델 정확도는 `GET /api/v1/model` 의 `eval_top1`/`eval_top5`를 보세요.\n"
        "- 이름은 `dataset/coex_aquarium/species.csv` 기준입니다."
    ),
    openapi_tags=[
        {"name": "예측", "description": "사진으로 어종 예측"},
        {"name": "정보", "description": "모델·어종 목록 조회"},
    ],
)

# 브라우저 프론트가 다른 주소(포트)에서 호출할 수 있게 허용. FISH_CORS_ORIGINS="http://a.com,http://b.com"으로 제한 가능
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("FISH_CORS_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _names(label: dict) -> dict:
    english = label.get("common_name") or label["species"]
    return {"korean_name": label.get("korean_name") or english, "english_name": english,
            "scientific_name": label["species"], "family": label.get("family", "")}


@app.post(
    "/api/v1/predict",
    tags=["예측"],
    summary="사진으로 어종 top-5 예측",
    response_model=PredictResponse,
    responses={400: {"model": ErrorResponse, "description": "이미지가 아니거나 읽을 수 없음"},
               413: {"model": ErrorResponse, "description": "20MB 초과"}},
)
def predict_species(
    image: UploadFile = File(..., description="물고기 사진 (JPEG / PNG / WebP 등, 최대 20MB)"),
    top_k: int = Query(5, ge=1, le=20, description="돌려줄 후보 수"),
):
    data = image.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "이미지가 20MB를 넘습니다.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, f"이미지를 읽을 수 없습니다: {image.filename}")

    t0 = time.perf_counter()
    box, box_score, probs = predict(img)
    elapsed = (time.perf_counter() - t0) * 1000

    order = np.argsort(-probs)[:top_k]
    top = [SpeciesPrediction(rank=r + 1, confidence=round(float(probs[i]), 4),
                             confidence_percent=round(float(probs[i]) * 100, 1), **_names(LABELS[i]))
           for r, i in enumerate(order)]
    return PredictResponse(
        top5=top,
        detection=Detection(found=box is not None,
                            box=[round(float(v), 1) for v in box] if box is not None else None,
                            score=round(box_score, 4) if box_score is not None else None),
        image_size=list(img.size),
        elapsed_ms=round(elapsed, 1),
    )


@app.get("/api/v1/model", tags=["정보"], summary="모델 정보(최종 학습 일시 포함)와 검증 정확도", response_model=ModelInfo)
def model_info():
    return ModelInfo(num_classes=len(LABELS), trained_at=PIPELINE.get("trained_at"), precision="int8" if USE_INT8 else "fp32",
                     providers=CLS.get_providers(), score_threshold=SCORE_THRESHOLD,
                     eval_top1=round(_EVAL["top1"], 4) if _EVAL else None,
                     eval_top5=round(_EVAL["top5"], 4) if _EVAL else None)


@app.get("/api/v1/species", tags=["정보"], summary="인식 가능한 어종 목록", response_model=list[SpeciesItem])
def species_list():
    return [SpeciesItem(index=l["index"], **_names(l)) for l in LABELS]


@app.get("/health", tags=["정보"], summary="헬스 체크")
def health():
    return {"status": "ok"}
