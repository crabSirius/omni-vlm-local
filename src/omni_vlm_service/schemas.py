from __future__ import annotations

from pydantic import BaseModel, Field


class ModelStatusResponse(BaseModel):
    name: str
    kind: str
    enabled: bool
    autoload: bool
    loaded: bool
    configured_path: str
    existing_candidates: list[str] = Field(default_factory=list)
    error: str | None = None
    loaded_at: str | None = None


class GemmaGenerateRequest(BaseModel):
    system_prompt: str | None = Field(default=None, description="Optional system prompt.")
    prompt: str = Field(min_length=1, description="User prompt.")
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=200)


class GemmaGenerateResponse(BaseModel):
    model: str
    prompt: str
    system_prompt: str | None = None
    output_text: str
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int


class QwenDescribeResponse(BaseModel):
    model: str
    prompt: str
    system_prompt: str | None = None
    output_text: str
    max_tokens: int
    temperature: float
    top_p: float
    prompt_tokens: int | None = None
    generation_tokens: int | None = None
    peak_memory_gb: float | None = None


class SamDetection(BaseModel):
    label: str | None = None
    score: float
    box_xyxy: list[float]
    mask_png_base64: str
    track_id: int | None = None


class SamSegmentResponse(BaseModel):
    model: str
    prompts: list[str]
    score_threshold: float
    image_size: list[int]
    detections: list[SamDetection]
