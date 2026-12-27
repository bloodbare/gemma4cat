#!/usr/bin/env python3
"""
eval_gemma4_cat.py
------------------
Avalua WER i CER en català sobre `test.jsonl` (desglossat per font: Common Voice, 3CatParla, ParlamentParla)
o permet provar un fitxer d'àudio individual tant en mode Speech-to-Text com en mode comprensió oral
(estil Foresight: preguntar o demanar un resum directament sobre un àudio en català).
"""

from __future__ import annotations

import argparse
import json
import os
import re

os.environ.setdefault("USE_HUB_KERNELS", "0")
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import transformers
from jiwer import cer, wer
from tqdm import tqdm
from transformers import AutoProcessor


def normalize_for_wer(text: str) -> str:
    """Normalització estàndard per comparar WER de manera justa (minúscules, sense puntuació externa)."""
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("’", "'").replace("‘", "'")
    # Conservem lletres, xifres, espais, apòstrofs i punt volat català (·)
    text = re.sub(r"[^\w\s'·]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_model_and_processor(model_path: str):
    auto_cls = getattr(
        transformers,
        "AutoModelForMultimodalLM",
        getattr(transformers, "AutoModelForImageTextToText"),
    )
    # En un node amb 8x H100 (80GB), `device_map="auto"` reparteix un model de 24GB entre les 8 GPUs
    # en paral·lelisme de pipeline (5x més lent en inferència). Si cap en 1 sola GPU, usem cuda:0!
    target_device_map: str | dict[str, int] = "auto"
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 36.0:
            target_device_map = {"": 0}

    processor = AutoProcessor.from_pretrained(model_path)
    try:
        model = auto_cls.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            use_kernels=False,
            device_map=target_device_map,
        )
    except TypeError:
        model = auto_cls.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=target_device_map,
        )
    for submodule in model.modules():
        if hasattr(submodule, "set_use_kernels"):
            try:
                submodule.set_use_kernels(False)
            except Exception:
                pass
        if hasattr(submodule, "_use_kernels"):
            submodule._use_kernels = False
    model.eval()
    return model, processor


def run_single_audio(
    model: torch.nn.Module,
    processor: Any,
    audio_file: Path,
    prompt: str,
    max_new_tokens: int = 256,
    enable_thinking: bool = False,
) -> str:
    waveform, _ = librosa.load(str(audio_file), sr=16_000, mono=True)
    waveform = np.asarray(waveform, dtype=np.float32)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    try:
        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = processor(
        text=prompt_text,
        audio=waveform,
        return_tensors="pt",
    )

    device = next(model.parameters()).device
    inputs = {
        k: v.to(device=device, dtype=torch.bfloat16)
        if torch.is_floating_point(v)
        else v.to(device=device)
        for k, v in inputs.items()
    }
    prompt_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return processor.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Avalua o prova Gemma 4 12B Català (ASR + comprensió).")
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Ruta al model fusionat (`merged_foresight_model`) o `google/gemma-4-12B-it` per comparar.",
    )
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=None,
        help="Manifest test.jsonl generat per prepare_data.py per calcular WER/CER.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=500,
        help="Nombre màxim de mostres de test a avaluar.",
    )
    parser.add_argument(
        "--audio-file",
        type=Path,
        default=None,
        help="Fitxer d'àudio individual (.wav, .mp3, .flac) per fer una prova interactiva.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Transcriu aquest àudio en català.",
        help="Instrucció per a --audio-file (ex: 'Escolta l'àudio i respon en català al que demana l'usuari.').",
    )
    parser.add_argument("--enable-thinking", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, processor = load_model_and_processor(args.model_path)

    if args.audio_file is not None:
        answer = run_single_audio(
            model=model,
            processor=processor,
            audio_file=args.audio_file,
            prompt=args.prompt,
            enable_thinking=args.enable_thinking,
        )
        print("\n=== PROMPT ===")
        print(args.prompt)
        print("\n=== RESPOSTA GEMMA 4 12B ===")
        print(answer)

    if args.test_jsonl is not None:
        rows: list[dict[str, Any]] = []
        with args.test_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if args.max_samples and len(rows) > args.max_samples:
            rows = rows[: args.max_samples]

        refs_by_src: dict[str, list[str]] = defaultdict(list)
        hyps_by_src: dict[str, list[str]] = defaultdict(list)
        samples_shown_by_src: dict[str, int] = defaultdict(int)

        for row in tqdm(rows, desc="Avaluant test"):
            hyp = run_single_audio(
                model=model,
                processor=processor,
                audio_file=Path(row["audio_path"]),
                prompt=row["prompt"],
                enable_thinking=args.enable_thinking,
            )
            ref_norm = normalize_for_wer(row["text"])
            hyp_norm = normalize_for_wer(hyp)
            if not ref_norm:
                continue
            src = row.get("source", "unknown")
            refs_by_src[src].append(ref_norm)
            hyps_by_src[src].append(hyp_norm)
            if samples_shown_by_src[src] < 2:
                samples_shown_by_src[src] += 1
                tqdm.write(f"[{src}] REF: {row['text']}")
                tqdm.write(f"[{src}] HYP: {hyp}\n")

        all_refs: list[str] = []
        all_hyps: list[str] = []
        print("\n=== RESULTATS WER / CER EN CATALÀ ===")
        for src in sorted(refs_by_src):
            r = refs_by_src[src]
            h = hyps_by_src[src]
            all_refs.extend(r)
            all_hyps.extend(h)
            print(f"- {src:32s} ({len(r):4d} clips) | WER: {wer(r, h)*100:6.2f}% | CER: {cer(r, h)*100:6.2f}%")

        if all_refs:
            print("-" * 72)
            print(
                f"  GLOBAL                           ({len(all_refs):4d} clips) | "
                f"WER: {wer(all_refs, all_hyps)*100:6.2f}% | CER: {cer(all_refs, all_hyps)*100:6.2f}%"
            )


if __name__ == "__main__":
    main()
