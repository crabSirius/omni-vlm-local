from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from starlette.concurrency import run_in_threadpool

from .config import ModelConfig, Settings


class BackendUnavailableError(RuntimeError):
    """Raised when a model backend cannot be loaded or used."""


@dataclass(slots=True)
class BaseBackend:
    settings: Settings
    config: ModelConfig

    def __post_init__(self) -> None:
        self._lock = asyncio.Lock()
        self._infer_lock = asyncio.Lock()
        self._loaded = False
        self._error: str | None = None
        self._loaded_at: str | None = None
        self._resolved_path = self.config.resolved_path(self.settings.model_root)
        self._model_name = self._resolved_path.name

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def model_name(self) -> str:
        return self._model_name

    async def preload(self) -> None:
        if not self.config.enabled or not self.config.autoload:
            return
        try:
            await self.ensure_loaded()
        except BackendUnavailableError:
            return

    async def ensure_loaded(self) -> None:
        if not self.config.enabled:
            raise BackendUnavailableError(f"{self.config.name} is disabled.")

        async with self._lock:
            if self._loaded:
                return

            self._resolved_path = self.config.resolved_path(self.settings.model_root)
            self._model_name = self._resolved_path.name

            if not self._resolved_path.exists():
                self._error = f"Model path does not exist: {self._resolved_path}"
                raise BackendUnavailableError(self._error)

            try:
                await run_in_threadpool(self._load_sync, self._resolved_path)
            except Exception as exc:  # noqa: BLE001
                self._loaded = False
                self._error = f"{type(exc).__name__}: {exc}"
                raise BackendUnavailableError(self._error) from exc

            self._loaded = True
            self._error = None
            self._loaded_at = datetime.now(timezone.utc).isoformat()

    def status(self) -> dict[str, Any]:
        return {
            "name": self.config.name,
            "kind": self.config.kind,
            "enabled": self.config.enabled,
            "autoload": self.config.autoload,
            "loaded": self._loaded,
            "configured_path": str(self._resolved_path),
            "existing_candidates": [
                str(path) for path in self.config.existing_candidates(self.settings.model_root)
            ],
            "error": self._error,
            "loaded_at": self._loaded_at,
        }

    def _load_sync(self, resolved_path: Path) -> None:
        raise NotImplementedError

    @staticmethod
    def _clear_cache() -> None:
        try:
            import mlx.core as mx

            mx.clear_cache()
            if hasattr(mx, "metal"):
                mx.metal.clear_cache()
        except Exception:  # noqa: BLE001
            return


class QwenVLMBackend(BaseBackend):
    def _load_sync(self, resolved_path: Path) -> None:
        from mlx_vlm import load as load_vlm

        self._model, self._processor = load_vlm(str(resolved_path))

    async def describe(
        self,
        *,
        image_path: Path,
        prompt: str,
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> dict[str, Any]:
        await self.ensure_loaded()
        async with self._infer_lock:
            return await run_in_threadpool(
                self._describe_sync,
                image_path,
                prompt,
                system_prompt,
                max_tokens,
                temperature,
                top_p,
            )

    def _describe_sync(
        self,
        image_path: Path,
        prompt: str,
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> dict[str, Any]:
        from mlx_vlm import generate as generate_vlm

        final_prompt = prompt if not system_prompt else f"{system_prompt}\n\nUser: {prompt}"
        try:
            result = generate_vlm(
                self._model,
                self._processor,
                prompt=final_prompt,
                image=str(image_path),
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                verbose=False,
            )
        finally:
            self._clear_cache()

        output_text = getattr(result, "text", str(result)).strip()
        return {
            "model": self.model_name,
            "prompt": prompt,
            "system_prompt": system_prompt,
            "output_text": output_text,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "prompt_tokens": getattr(result, "prompt_tokens", None),
            "generation_tokens": getattr(result, "generation_tokens", None),
            "peak_memory_gb": getattr(result, "peak_memory", None),
        }


class GemmaLogicBackend(BaseBackend):
    def _load_sync(self, resolved_path: Path) -> None:
        from mlx_lm import load as load_lm

        self._model, self._tokenizer = load_lm(str(resolved_path))

    async def generate_text(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> dict[str, Any]:
        await self.ensure_loaded()
        async with self._infer_lock:
            return await run_in_threadpool(
                self._generate_text_sync,
                prompt,
                system_prompt,
                max_tokens,
                temperature,
                top_p,
                top_k,
            )

    def _generate_text_sync(
        self,
        prompt: str,
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> dict[str, Any]:
        from mlx_lm import generate as generate_lm
        from mlx_lm.sample_utils import make_sampler

        final_prompt = self._render_prompt(prompt=prompt, system_prompt=system_prompt)
        sampler = make_sampler(temp=temperature, top_p=top_p, top_k=top_k)

        try:
            output_text = generate_lm(
                self._model,
                self._tokenizer,
                final_prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
        finally:
            self._clear_cache()

        return {
            "model": self.model_name,
            "prompt": prompt,
            "system_prompt": system_prompt,
            "output_text": output_text.strip(),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        }

    def _render_prompt(self, *, prompt: str, system_prompt: str | None) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        tokenizer = self._tokenizer
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except TypeError:
                return tokenizer.apply_chat_template(messages, tokenize=False)

        if system_prompt:
            return f"System: {system_prompt}\n\nUser: {prompt}\nAssistant:"
        return prompt


class SamSegmenterBackend(BaseBackend):
    def _load_sync(self, resolved_path: Path) -> None:
        from mlx_vlm import load as load_vlm
        from mlx_vlm.models.sam3_1.generate import Sam3Predictor

        self._model, self._processor = load_vlm(str(resolved_path))
        self._predictor = Sam3Predictor(self._model, self._processor)

    async def segment(
        self,
        *,
        image_path: Path,
        prompts: list[str],
        score_threshold: float,
    ) -> dict[str, Any]:
        await self.ensure_loaded()
        async with self._infer_lock:
            return await run_in_threadpool(
                self._segment_sync,
                image_path,
                prompts,
                score_threshold,
            )

    def _segment_sync(
        self,
        image_path: Path,
        prompts: list[str],
        score_threshold: float,
    ) -> dict[str, Any]:
        from mlx_vlm.models.sam3_1.generate import predict_multi

        image = Image.open(image_path).convert("RGB")

        try:
            if len(prompts) == 1:
                result = self._predictor.predict(
                    image,
                    text_prompt=prompts[0],
                    score_threshold=score_threshold,
                )
                if len(result.scores) > 0:
                    result.labels = [prompts[0]] * len(result.scores)
                else:
                    result.labels = []
            else:
                result = predict_multi(
                    self._predictor,
                    image,
                    prompts,
                    score_threshold=score_threshold,
                )
        finally:
            self._clear_cache()

        detections: list[dict[str, Any]] = []
        labels = result.labels or []
        track_ids = (
            result.track_ids.tolist()
            if getattr(result, "track_ids", None) is not None
            else []
        )

        for index, score in enumerate(result.scores.tolist()):
            label = labels[index] if index < len(labels) else None
            track_id = track_ids[index] if index < len(track_ids) else None
            detections.append(
                {
                    "label": label,
                    "score": round(float(score), 6),
                    "box_xyxy": [round(float(value), 2) for value in result.boxes[index].tolist()],
                    "mask_png_base64": self._mask_to_base64(result.masks[index]),
                    "track_id": track_id,
                }
            )

        return {
            "model": self.model_name,
            "prompts": prompts,
            "score_threshold": score_threshold,
            "image_size": [image.width, image.height],
            "detections": detections,
        }

    @staticmethod
    def _mask_to_base64(mask: np.ndarray) -> str:
        scaled = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255
        image = Image.fromarray(scaled, mode="L")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")


class ModelHub:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.qwen = QwenVLMBackend(settings, settings.qwen_vlm)
        self.gemma = GemmaLogicBackend(settings, settings.gemma_logic)
        self.sam = SamSegmenterBackend(settings, settings.sam_segmenter)
        self._backends = {
            self.qwen.config.name: self.qwen,
            self.gemma.config.name: self.gemma,
            self.sam.config.name: self.sam,
        }

    async def preload(self) -> None:
        for backend in self._backends.values():
            await backend.preload()

    def list_status(self) -> list[dict[str, Any]]:
        return [backend.status() for backend in self._backends.values()]
