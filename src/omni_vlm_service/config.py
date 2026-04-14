from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


load_dotenv()


TRUE_VALUES = {"1", "true", "yes", "on"}
DEFAULT_MODEL_ROOT = Path.home() / ".cache" / "modelscope" / "hub" / "models" / "mlx-community"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in TRUE_VALUES


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)


def _env_path(name: str) -> Path | None:
    value = os.getenv(name)
    if not value:
        return None
    return Path(value).expanduser()


@dataclass(slots=True, frozen=True)
class ModelConfig:
    name: str
    kind: str
    explicit_path: Path | None
    candidates: tuple[str, ...]
    autoload: bool = True
    enabled: bool = True

    def resolved_path(self, model_root: Path) -> Path:
        if self.explicit_path is not None:
            return self.explicit_path

        for candidate in self.candidates:
            path = model_root / candidate
            if path.exists():
                return path

        return model_root / self.candidates[0]

    def existing_candidates(self, model_root: Path) -> list[Path]:
        matches: list[Path] = []
        for candidate in self.candidates:
            path = model_root / candidate
            if path.exists():
                matches.append(path)
        return matches


@dataclass(slots=True, frozen=True)
class Settings:
    host: str
    port: int
    model_root: Path
    qwen_vlm: ModelConfig
    gemma_logic: ModelConfig
    sam_segmenter: ModelConfig

    @classmethod
    def from_env(cls) -> "Settings":
        model_root = _env_path("OMNI_MODEL_ROOT") or DEFAULT_MODEL_ROOT

        return cls(
            host=os.getenv("OMNI_HOST", "0.0.0.0"),
            port=_env_int("OMNI_PORT", 8000),
            model_root=model_root,
            qwen_vlm=ModelConfig(
                name="qwen_vlm",
                kind="mlx_vlm",
                explicit_path=_env_path("OMNI_QWEN_VLM_PATH"),
                candidates=(
                    "Qwen3.5-4B-OptiQ-4bit",
                    "Qwen3___5-4B-OptiQ-4bit",
                    "Qwen3.5-9B-MLX-4bit",
                    "Qwen3___5-9B-MLX-4bit",
                ),
                autoload=_env_bool("OMNI_AUTOLOAD_QWEN", True),
            ),
            gemma_logic=ModelConfig(
                name="gemma_logic",
                kind="mlx_lm",
                explicit_path=_env_path("OMNI_GEMMA_PATH"),
                candidates=("gemma-4-e4b-it-OptiQ-4bit",),
                autoload=_env_bool("OMNI_AUTOLOAD_GEMMA", True),
            ),
            sam_segmenter=ModelConfig(
                name="sam_segmenter",
                kind="sam3_1",
                explicit_path=_env_path("OMNI_SAM_PATH"),
                candidates=("sam3.1-bf16", "sam3___1-bf16"),
                autoload=_env_bool("OMNI_AUTOLOAD_SAM", True),
            ),
        )
