#!/usr/bin/env python3
"""
upload_to_hf.py
---------------
Valida el model entrenat (`merged_foresight_model`, o fusiona un `lora_adapter` si cal),
verifica que tots els fitxers multimodals crítics de Gemma 4 (`chat_template.jinja`,
`generation_config.json`, `processor_config.json`, `tokenizer.json`, etc.) hi siguin presents,
genera una Model Card i el puja a Hugging Face Hub a màxima velocitat.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
import transformers
from huggingface_hub import HfApi, hf_hub_download
from peft import PeftModel
from transformers import AutoProcessor

from scripts.check_secrets import scan_directory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("upload_to_hf")

# Fitxers auxiliars del repo base `google/gemma-4-12B-it` que vLLM / Ollama / MLX / LiteRT-LM esperen trobar
CRITICAL_AUX_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def build_model_card(repo_id: str, base_model: str) -> str:
    return f"""---
language:
- ca
license: apache-2.0
library_name: transformers
pipeline_tag: any-to-any
base_model: {base_model}
tags:
- gemma4
- audio
- automatic-speech-recognition
- speech-to-text
- speaker-diarization
- catalan
- aina
- common-voice
---

# {repo_id}

Versió de **`{base_model}`** especialitzada en **Speech-to-Text (ASR) i Speaker Diarization en català**, entrenada amb DoRA (`r=64`) sobre el tronc del model de llenguatge i adaptació completa de la projecció d'àudio *encoder-free* (`embed_audio`).

## Dades d'entrenament
- **Mozilla Common Voice Català (`ca`)**
- **Projecte AINA**: `LaFrescat`, `festcat_trimmed_denoised`, `openslr-slr69-ca-trimmed-denoised` i `parlament_parla_v3` (`< 30s`, 16 kHz mono).

## Ús ràpid amb `transformers`

```python
import librosa
import numpy as np
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM

model_id = "{repo_id}"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForMultimodalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
)

audio, _ = librosa.load("veu_catala.wav", sr=16000, mono=True)
messages = [
    {{
        "role": "user",
        "content": [
            {{"type": "audio"}},
            {{"type": "text", "text": "Transcriu aquest àudio en català."}},
        ],
    }}
]

prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = processor(text=prompt, audio=np.asarray(audio, dtype=np.float32), return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(processor.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```
"""


def merge_lora_if_needed(
    base_model_id: str,
    adapter_dir: Path,
    output_merged_dir: Path,
    hf_token: str | None,
) -> Path:
    logger.info("Carregant model base %s per fusionar l'adaptador %s...", base_model_id, adapter_dir)
    auto_cls = getattr(
        transformers,
        "AutoModelForMultimodalLM",
        getattr(transformers, "AutoModelForImageTextToText"),
    )
    try:
        base_model = auto_cls.from_pretrained(
            base_model_id,
            dtype=torch.bfloat16,
            use_kernels=False,
            device_map="cpu",
            token=hf_token,
        )
    except TypeError:
        base_model = auto_cls.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            token=hf_token,
        )

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.config.use_cache = True

    output_merged_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Desant model fusionat a %s...", output_merged_dir)
    merged.save_pretrained(str(output_merged_dir), safe_serialization=True)

    processor = AutoProcessor.from_pretrained(base_model_id, token=hf_token)
    processor.save_pretrained(str(output_merged_dir))
    return output_merged_dir


def scrub_secrets_in_dir(model_dir: Path) -> None:
    """
    Neteja qualsevol token `hf_...` o camp `*token*` que s'hagi pogut desar per error
    dins `training_metadata.json` abans de fer el commit a Hugging Face Hub.
    """
    meta_path = model_dir / "training_metadata.json"
    if not meta_path.is_file():
        return

    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            cleaned = {
                k: v
                for k, v in data.items()
                if "token" not in k.lower()
                and "secret" not in k.lower()
                and not (isinstance(v, str) and v.startswith("hf_"))
            }
            text_out = json.dumps(cleaned, indent=2, ensure_ascii=False)
        else:
            text_out = meta_path.read_text(encoding="utf-8")
        text_out = re.sub(r"hf_[A-Za-z0-9]{20,}", "[REDACTED]", text_out)
        meta_path.write_text(text_out, encoding="utf-8")
        logger.info("Netejats possibles secrets de %s", meta_path)
    except Exception:
        meta_path.unlink(missing_ok=True)


def ensure_critical_files(model_dir: Path, base_model_id: str, hf_token: str | None) -> None:
    """
    Garanteix que `chat_template.jinja`, `generation_config.json`, etc. hi siguin presents
    copiant-los del repo oficial `google/gemma-4-12B-it` si falten.
    """
    api = HfApi(token=hf_token)
    try:
        base_files = set(api.list_repo_files(repo_id=base_model_id, repo_type="model"))
    except Exception as exc:
        logger.warning("No s'ha pogut consultar la llista de fitxers de %s: %s", base_model_id, exc)
        return

    for fname in CRITICAL_AUX_FILES:
        target = model_dir / fname
        if not target.exists() and fname in base_files:
            logger.info("Copiant fitxer auxiliar %s des de %s...", fname, base_model_id)
            cached = hf_hub_download(
                repo_id=base_model_id,
                filename=fname,
                repo_type="model",
                token=hf_token,
            )
            shutil.copy2(cached, target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Puja el Gemma 4 12B Català fusionat a Hugging Face Hub llest per a Foresight."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="ID de destinació a Hugging Face (ex: 'el-teu-usuari/gemma-4-12B-it-ca').",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("./checkpoints/gemma-4-12B-it-ca-lora/merged_foresight_model"),
        help="Directori del model ja fusionat (`merged_foresight_model` o `final_model`).",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Opcional: si només tens `lora_adapter`, passa'l aquí i es fusionarà abans de pujar.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="google/gemma-4-12B-it",
        help="Model base original per completar configs auxiliars o fusionar LoRA.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Crea el repositori com a privat a Hugging Face.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="Token de Hugging Face amb permisos d'escriptura (write).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.hf_token:
        logger.info("HF_TOKEN no definit a l'entorn; s'utilitzarà la sessió de `hf auth login` si existeix.")

    target_dir = args.model_dir
    if args.adapter_dir is not None:
        target_dir = merge_lora_if_needed(
            base_model_id=args.base_model,
            adapter_dir=args.adapter_dir,
            output_merged_dir=args.model_dir,
            hf_token=args.hf_token,
        )

    if not target_dir.is_dir() or not (target_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"No s'ha trobat cap checkpoint vàlid amb config.json a {target_dir}. "
            "Revisa --model-dir o passa --adapter-dir."
        )

    scrub_secrets_in_dir(target_dir)
    ensure_critical_files(target_dir, args.base_model, args.hf_token)

    leaked = scan_directory(target_dir)
    if leaked:
        raise RuntimeError(
            "Bloquejada la pujada a Hugging Face per secrets detectats a la carpeta:\n  - "
            + "\n  - ".join(leaked)
        )

    readme_path = target_dir / "README.md"
    if not readme_path.exists():
        readme_path.write_text(build_model_card(args.repo_id, args.base_model), encoding="utf-8")

    api = HfApi(token=args.hf_token)
    try:
        user_info = api.whoami()
        logger.info("Autenticat a Hugging Face com a: %s", user_info.get("name"))
    except Exception as exc:
        raise RuntimeError(
            "El token actual (HF_TOKEN o ~/.cache/huggingface/token) és invàlid o ha estat revocat (401). "
            "Crea un token nou amb permisos 'Write' a https://huggingface.co/settings/tokens i fes: "
            "export HF_TOKEN='hf_...'"
        ) from exc

    logger.info("Creant/verificant repositori %s (private=%s)...", args.repo_id, args.private)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    logger.info("Pujant fitxers de %s a https://huggingface.co/%s ...", target_dir, args.repo_id)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(target_dir),
        commit_message="Upload Gemma 4 12B Catalan speech-to-text & audio model",
    )
    logger.info("Pujada completada! Model disponible a: https://huggingface.co/%s", args.repo_id)


if __name__ == "__main__":
    main()
