# omni-vlm-local

本项目把本地 Apple Silicon 上的 3 个常驻模型封装成一个 `FastAPI` 服务：

- `Qwen3.5-4B-OptiQ` / `Qwen3.5-9B-MLX`：图像理解接口
- `Gemma-4-E4B-it`：文本逻辑与结构化输出接口
- `SAM 3.1-bf16`：文本提示驱动的检测与分割接口

## 1. 环境准备

你已经有 `conda` 环境 `omni-vlm`，这里直接在该环境里用 `uv` 管理依赖：

```bash
conda activate omni-vlm
uv sync --active
```

如果只需要开发工具：

```bash
conda activate omni-vlm
uv sync --active --group dev
```

## 2. 模型路径

默认模型根目录：

```bash
~/.cache/modelscope/hub/models/mlx-community
```

当前代码会按下面顺序自动找模型：

- Qwen VLM:
  `Qwen3.5-4B-OptiQ-4bit`
  `Qwen3___5-4B-OptiQ-4bit`
  `Qwen3.5-9B-MLX-4bit`
  `Qwen3___5-9B-MLX-4bit`
- Gemma:
  `gemma-4-e4b-it-OptiQ-4bit`
- SAM:
  `sam3.1-bf16`
  `sam3___1-bf16`

如果你想强制指定路径，复制 `.env.example` 为 `.env` 并填入：

```bash
cp .env.example .env
```

## 3. 启动服务

```bash
conda activate omni-vlm
uv run --active omni-vlm-api
```

或者：

```bash
conda activate omni-vlm
uv run --active uvicorn omni_vlm_service.main:app --host 0.0.0.0 --port 8000 --reload
```

启动后可以先看模型状态：

```bash
curl http://127.0.0.1:8000/v1/models
```

## 4. API 说明

### 4.1 Qwen 图像理解

```bash
curl -X POST "http://127.0.0.1:8000/v1/qwen/describe" \
  -F "image=@/absolute/path/to/example.jpg" \
  -F "prompt=请描述图像中的主要目标，并给出巡检风险点" \
  -F "max_tokens=512" \
  -F "temperature=0.2"
```

### 4.2 Gemma 文本生成

```bash
curl -X POST "http://127.0.0.1:8000/v1/gemma/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "system_prompt": "你是一个巡检报告助手，请输出 JSON。",
    "prompt": "根据以下目标输出结构化报告：屋顶、塔吊、临边防护。",
    "max_tokens": 512,
    "temperature": 0.1,
    "top_p": 0.9,
    "top_k": 40
  }'
```

### 4.3 SAM 文本提示分割

单提示词：

```bash
curl -X POST "http://127.0.0.1:8000/v1/sam/segment" \
  -F "image=@/absolute/path/to/example.jpg" \
  -F "prompt=tower crane" \
  -F "score_threshold=0.25"
```

多提示词：

```bash
curl -X POST "http://127.0.0.1:8000/v1/sam/segment" \
  -F "image=@/absolute/path/to/example.jpg" \
  -F 'prompts_json=["tower crane","roof","worker"]' \
  -F "score_threshold=0.25"
```

返回结果里的 `mask_png_base64` 是每个目标的二值掩码 PNG，可直接解码后落盘或叠加显示。

## 5. 已知情况

- 你当前缓存目录里已经有 `Qwen3.5-4B-OptiQ-4bit`、`Qwen3.5-9B-MLX-4bit`、`gemma-4-e4b-it-OptiQ-4bit` 和 `sam3.1-bf16`。
- 服务会优先加载 `Qwen3.5-4B-OptiQ-4bit`；如果你想切换到 9B，可以在 `.env` 里显式设置 `OMNI_QWEN_VLM_PATH`。
- 每个模型是独立装载的。即使某个模型加载失败，服务依然会启动，失败信息会显示在 `/v1/models`。

## 6. 开发检查

```bash
python3 -m compileall src
ruff check .
```
