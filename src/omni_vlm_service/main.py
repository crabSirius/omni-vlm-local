from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings
from .model_hub import BackendUnavailableError, ModelHub
from .schemas import (
    GemmaGenerateRequest,
    GemmaGenerateResponse,
    ModelStatusResponse,
    QwenDescribeResponse,
    SamSegmentResponse,
)


settings = Settings.from_env()
hub = ModelHub(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await hub.preload()
    yield


app = FastAPI(
    title="omni-vlm-local",
    version="0.1.0",
    description="Resident local API service for Qwen, Gemma, and SAM on Apple Silicon.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=dict)
async def health() -> dict:
    return {
        "status": "ok",
        "models": hub.list_status(),
    }


@app.get("/v1/models", response_model=list[ModelStatusResponse])
async def list_models() -> list[dict]:
    return hub.list_status()


@app.post("/v1/qwen/describe", response_model=QwenDescribeResponse)
async def describe_image_with_qwen(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    system_prompt: str | None = Form(default=None),
    max_tokens: int = Form(default=512),
    temperature: float = Form(default=0.2),
    top_p: float = Form(default=0.9),
) -> dict:
    image_path = await _save_upload(image=image, expected_prefix="image/")
    try:
        return await hub.qwen.describe(
            image_path=image_path,
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    except BackendUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        image_path.unlink(missing_ok=True)


@app.post("/v1/gemma/generate", response_model=GemmaGenerateResponse)
async def generate_with_gemma(request: GemmaGenerateRequest) -> dict:
    try:
        return await hub.gemma.generate_text(
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
        )
    except BackendUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/v1/sam/segment", response_model=SamSegmentResponse)
async def segment_with_sam(
    image: UploadFile = File(...),
    prompt: str | None = Form(default=None),
    prompts_json: str | None = Form(default=None),
    score_threshold: float = Form(default=0.25),
) -> dict:
    prompts = _parse_prompts(prompt=prompt, prompts_json=prompts_json)
    if not prompts:
        raise HTTPException(status_code=422, detail="At least one prompt is required.")

    image_path = await _save_upload(image=image, expected_prefix="image/")
    try:
        return await hub.sam.segment(
            image_path=image_path,
            prompts=prompts,
            score_threshold=score_threshold,
        )
    except BackendUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        image_path.unlink(missing_ok=True)


async def _save_upload(*, image: UploadFile, expected_prefix: str) -> Path:
    if image.content_type and not image.content_type.startswith(expected_prefix):
        raise HTTPException(status_code=400, detail=f"Expected {expected_prefix.rstrip('/')} file.")

    suffix = Path(image.filename or "upload.bin").suffix or ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(await image.read())
        return Path(handle.name)


def _parse_prompts(*, prompt: str | None, prompts_json: str | None) -> list[str]:
    if prompts_json:
        try:
            items = json.loads(prompts_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="prompts_json must be valid JSON.") from exc

        if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
            raise HTTPException(
                status_code=400,
                detail="prompts_json must be a JSON string array.",
            )
        return [item.strip() for item in items if item.strip()]

    if prompt:
        return [item.strip() for item in prompt.split(",") if item.strip()]

    return []


def run() -> None:
    import uvicorn

    uvicorn.run(
        "omni_vlm_service.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )
