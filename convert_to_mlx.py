#!/usr/bin/env python3
"""
convert_to_mlx.py
-----------------
Converts and quantizes the fine-tuned Gemma 4 12B Catalan multimodal checkpoint
(`gemma4_unified`, including `embed_audio` + vision + text) into Apple MLX format
using `mlx_vlm` (NOT `mlx_lm`, which strips `embed_audio`!).

Can be executed either:
- On the Linux H100 server (`pip install -U 'mlx[cpu]' mlx-vlm safetensors huggingface_hub`) —
  recommended because converting a 24 GB bf16 checkpoint needs >24 GB RAM, whereas the resulting
  4-bit MLX checkpoint is only ~6.8 GB and runs smoothly on a 16 GB Apple Silicon Mac!
- Or directly on an Apple Silicon Mac with >=32 GB Unified Memory (`pip install -U mlx mlx-vlm`).
"""

from __future__ import annotations

import argparse
import inspect
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

from scripts.check_secrets import scan_directory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("convert_to_mlx")

CRITICAL_AUX_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def build_mlx_model_card(upload_repo: str, source_model: str, bits: int, group_size: int) -> str:
    return f"""---
language:
- ca
license: apache-2.0
library_name: mlx
pipeline_tag: any-to-any
base_model: {source_model}
tags:
- mlx
- mlx-vlm
- gemma4
- audio
- speech-to-text
- automatic-speech-recognition
- speaker-diarization
- catalan
- {bits}-bit
---

# {upload_repo}

**{bits}-bit quantized Apple MLX** version (group size `{group_size}`) of **`{source_model}`** — a fine-tuned **Gemma 4 12B** (`gemma4_unified`) specialized for **Catalan Speech-to-Text (ASR) and Speaker Diarization**.

Converted with `mlx-vlm` so that the encoder-free **`embed_audio`** and vision projection weights remain intact alongside the quantized language backbone (~6.8 GB at 4-bit, runs locally on 16 GB+ Apple Silicon Macs).

## Quick Usage (CLI)

```bash
pip install -U "mlx-vlm>=0.6.0"

python -m mlx_vlm.generate \\
  --model {upload_repo} \\
  --audio veu_catala.wav \\
  --prompt "Transcriu aquest àudio en català." \\
  --max-tokens 256 \\
  --temp 0.0
```

## Quick Usage (Python)

```python
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template

model, processor = load("{upload_repo}")

messages = [
    {{
        "role": "user",
        "content": [
            {{"type": "audio", "audio": "veu_catala.wav"}},
            {{"type": "text", "text": "Transcriu aquest àudio en català."}},
        ],
    }}
]

prompt = apply_chat_template(processor, model.config, messages)
result = generate(model, processor, prompt, audio=["veu_catala.wav"], max_tokens=256, temp=0.0)
print(result.text if hasattr(result, "text") else result)
```
"""


def copy_missing_aux_files(src_model: str, mlx_dir: Path, base_fallback: str, hf_token: str | None) -> None:
    """Ensures chat_template.jinja, processor_config.json, etc. exist in the MLX output directory."""
    src_path = Path(src_model)
    for fname in CRITICAL_AUX_FILES:
        dest = mlx_dir / fname
        if dest.exists():
            continue
        if src_path.is_dir() and (src_path / fname).is_file():
            shutil.copy2(src_path / fname, dest)
            logger.info("Copied %s from local source %s", fname, src_path)
            continue
        for repo_candidate in ([src_model, base_fallback] if not src_path.is_dir() else [base_fallback]):
            try:
                cached = hf_hub_download(
                    repo_id=repo_candidate,
                    filename=fname,
                    repo_type="model",
                    token=hf_token,
                )
                shutil.copy2(cached, dest)
                logger.info("Copied %s from HF repo %s", fname, repo_candidate)
                break
            except Exception:
                continue


def verify_audio_weights_preserved(mlx_dir: Path) -> None:
    """Verifies that `embed_audio` tensors exist in the converted MLX safetensors shards."""
    st_files = sorted(mlx_dir.glob("*.safetensors"))
    if not st_files:
        raise RuntimeError(f"No .safetensors files were produced inside {mlx_dir}!")

    audio_keys: list[str] = []
    total_keys = 0
    for st_path in st_files:
        try:
            ctx = safe_open(str(st_path), framework="pt")
        except Exception:
            ctx = safe_open(str(st_path), framework="np")
        with ctx as f:
            for k in f.keys():
                total_keys += 1
                if "audio" in k.lower():
                    audio_keys.append(k)

    if not audio_keys:
        raise RuntimeError(
            f"CRITICAL: Converted MLX checkpoint ({total_keys} tensors) does NOT contain any "
            "`embed_audio` tensors! Upgrade `mlx-vlm` (`pip install -U 'mlx-vlm>=0.6.0'`) "
            "and never use text-only `mlx-lm`."
        )
    logger.info(
        "Verified multimodal MLX weights: %d total tensors, %d audio tensors preserved (%s).",
        total_keys,
        len(audio_keys),
        audio_keys[:4],
    )


def run_mlx_vlm_convert(
    hf_path: str,
    mlx_path: Path,
    bits: int,
    group_size: int,
    q_mode: str,
    dtype: str,
) -> None:
    try:
        from mlx_vlm import convert as mlx_convert_mod
    except ImportError as exc:
        raise ImportError(
            "Could not import `mlx_vlm`. Install it first:\n"
            "  - On Linux (H100 node): pip install -U 'mlx[cpu]' 'mlx-vlm>=0.6.0'\n"
            "  - On macOS (Apple Silicon): pip install -U mlx 'mlx-vlm>=0.6.0'"
        ) from exc

    if mlx_path.exists():
        logger.info("Removing existing output directory %s before conversion...", mlx_path)
        shutil.rmtree(mlx_path)

    convert_fn = getattr(mlx_convert_mod, "convert", None)
    if callable(convert_fn):
        sig = inspect.signature(convert_fn).parameters
        kwargs = {
            "hf_path": hf_path,
            "mlx_path": str(mlx_path),
            "quantize": True,
            "q_bits": bits,
            "q_group_size": group_size,
            "q_mode": q_mode,
            "dtype": dtype,
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig}
        logger.info("Running mlx_vlm.convert(%s)...", filtered_kwargs)
        convert_fn(**filtered_kwargs)
    else:
        cmd = [
            sys.executable,
            "-m",
            "mlx_vlm.convert",
            "--hf-path",
            hf_path,
            "--mlx-path",
            str(mlx_path),
            "-q",
            "--q-bits",
            str(bits),
            "--q-group-size",
            str(group_size),
            "--dtype",
            dtype,
        ]
        logger.info("Running CLI: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert and quantize Gemma 4 12B Catalan multimodal checkpoint to Apple MLX."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="./checkpoints/gemma-4-12B-it-ca-v2/merged_foresight_model",
        help="Local merged model directory OR Hugging Face repo ID (e.g. 'bloodbare/gemma-4-12B-it-ca').",
    )
    parser.add_argument(
        "--mlx-path",
        type=Path,
        default=None,
        help="Output folder for the quantized MLX model (defaults to ./gemma-4-12B-it-ca-mlx-<bits>bit).",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=[4, 6, 8],
        help="Quantization bit-width: 4 (~6.8 GB, fits 16 GB Macs), 6 (~9.8 GB), or 8 (~13 GB).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=64,
        choices=[32, 64, 128],
        help="Quantization group size (64 is standard for Gemma 4 in mlx-community).",
    )
    parser.add_argument(
        "--q-mode",
        type=str,
        default="affine",
        choices=["affine", "mxfp4", "mxfp8"],
        help="MLX quantization mode (default: 'affine').",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16"],
        help="Precision kept for non-quantized multimodal/norm layers (`embed_audio`, `embed_vision`).",
    )
    parser.add_argument(
        "--upload-repo",
        type=str,
        default=None,
        help="Optional Hugging Face repo ID to upload the quantized MLX model (e.g. 'bloodbare/gemma-4-12B-it-ca-mlx-4bit').",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make --upload-repo private on Hugging Face.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="google/gemma-4-12B-it",
        help="Fallback base repo to fetch auxiliary processor/template configs if missing.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mlx_dir = args.mlx_path or Path(f"./gemma-4-12B-it-ca-mlx-{args.bits}bit")

    run_mlx_vlm_convert(
        hf_path=args.model,
        mlx_path=mlx_dir,
        bits=args.bits,
        group_size=args.group_size,
        q_mode=args.q_mode,
        dtype=args.dtype,
    )

    copy_missing_aux_files(
        src_model=args.model,
        mlx_dir=mlx_dir,
        base_fallback=args.base_model,
        hf_token=args.hf_token,
    )
    verify_audio_weights_preserved(mlx_dir)

    total_bytes = sum(p.stat().st_size for p in mlx_dir.rglob("*") if p.is_file())
    logger.info(
        "MLX %d-bit conversion complete at %s (total size: %.2f GB)",
        args.bits,
        mlx_dir.resolve(),
        total_bytes / (1024**3),
    )

    if args.upload_repo:
        api = HfApi(token=args.hf_token)
        user_info = api.whoami()
        logger.info("Authenticated on Hugging Face as: %s", user_info.get("name"))

        source_label = args.model if not Path(args.model).exists() else "bloodbare/gemma-4-12B-it-ca"
        (mlx_dir / "README.md").write_text(
            build_mlx_model_card(args.upload_repo, source_label, args.bits, args.group_size),
            encoding="utf-8",
        )

        leaked = scan_directory(mlx_dir)
        if leaked:
            raise RuntimeError(
                "Blocked Hugging Face upload due to detected secrets in MLX directory:\n  - "
                + "\n  - ".join(leaked)
            )

        api.create_repo(
            repo_id=args.upload_repo,
            repo_type="model",
            private=args.private,
            exist_ok=True,
        )
        logger.info("Uploading MLX model to https://huggingface.co/%s ...", args.upload_repo)
        api.upload_folder(
            repo_id=args.upload_repo,
            repo_type="model",
            folder_path=str(mlx_dir),
            commit_message=f"Upload {args.bits}-bit MLX Gemma 4 12B Catalan multimodal audio model",
        )
        logger.info("Upload complete! https://huggingface.co/%s", args.upload_repo)


if __name__ == "__main__":
    main()
