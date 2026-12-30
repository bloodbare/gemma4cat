#!/usr/bin/env python3
"""
train_gemma4_cat.py
-------------------
Fine-tuning multimodal d'àudio de `google/gemma-4-12B-it` en català, optimitzat per a 4x H100 (80GB).

Detalls d'arquitectura de Gemma 4 12B (`Gemma4UnifiedForConditionalGeneration`):
- A diferència d'E2B/E4B (que usen un encoder Conformer separat), el Gemma 4 12B és *encoder-free*:
  projecta trames d'ona crua de 16kHz (40ms = 640 mostres -> 25 tokens/s) directament a l'espai
  latent de 3840 dimensions mitjançant `model.embed_audio` i processa la comprensió acústica
  dins les mateixes capes Transformer del LLM.
- Per això:
  1) En mode `--mode lora` (recomanat per mantenir intactes les capacitats generals a Foresight),
     adaptem totes les projeccions lineals del LLM amb LoRA/DoRA d'alt rang (`r=64`) i descongelen
     explícitament `embed_audio` via `modules_to_save`.
  2) En mode `--mode full` (viable a 4x H100 amb DeepSpeed ZeRO-2 + optimizer offload), entrenem tot el LLM + `embed_audio`
     mantenint congelada la part visual (`--freeze-vision`) per estalviar VRAM i no degradar imatge.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os

# Desactivem els Hub Kernels precompilats de `kernels-community` abans d'importar `transformers`
# per evitar errors d'ABI (`undefined symbol: torch_call_dispatcher`) en contenidors PyTorch/NGC.
os.environ.setdefault("USE_HUB_KERNELS", "0")

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import transformers
from datasets import load_dataset
from jiwer import cer, wer
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoProcessor,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | [rank %(process)d] %(message)s",
)
logger = logging.getLogger("train_gemma4_cat")


def disable_hub_kernels(model: torch.nn.Module) -> None:
    """Desactiva `use_kernels` recursivament a tots els submòduls PreTrainedModel."""
    for submodule in model.modules():
        if hasattr(submodule, "set_use_kernels"):
            try:
                submodule.set_use_kernels(False)
            except Exception:
                pass
        if hasattr(submodule, "_use_kernels"):
            submodule._use_kernels = False


def load_gemma4_multimodal_model(
    model_id: str,
    attn_implementation: str,
    hf_token: str | None = None,
) -> torch.nn.Module:
    """
    Carrega `Gemma4UnifiedForConditionalGeneration` (12B) o `Gemma4ForConditionalGeneration` (E2B/E4B)
    sense `device_map='auto'` perquè sigui 100% compatible amb DDP / DeepSpeed ZeRO-2 a 4x H100.
    """
    auto_cls = getattr(
        transformers,
        "AutoModelForMultimodalLM",
        getattr(transformers, "AutoModelForImageTextToText", None),
    )
    if auto_cls is None:
        raise ImportError(
            "La versió instal·lada de `transformers` és massa antiga per a Gemma 4. "
            "Instal·la `transformers>=5.10.1`."
        )

    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "attn_implementation": attn_implementation,
        "use_kernels": False,
        "token": hf_token,
    }
    try:
        model = auto_cls.from_pretrained(model_id, **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        try:
            model = auto_cls.from_pretrained(model_id, **load_kwargs)
        except TypeError:
            load_kwargs.pop("dtype", None)
            load_kwargs["torch_dtype"] = torch.bfloat16
            model = auto_cls.from_pretrained(model_id, **load_kwargs)
    except Exception as exc:
        if attn_implementation == "flash_attention_2":
            logger.warning(
                "No s'ha pogut activar flash_attention_2 (%s). Es fa fallback a 'sdpa'.",
                exc,
            )
            load_kwargs["attn_implementation"] = "sdpa"
            model = auto_cls.from_pretrained(model_id, **load_kwargs)
        else:
            raise

    disable_hub_kernels(model)
    return model


def detect_audio_module_names(model: torch.nn.Module) -> list[str]:
    """
    Detecta el mòdul de projecció d'àudio de Gemma 4 (`embed_audio` al 12B Unified,
    o `audio_tower` / `multi_modal_projector` si es fa servir E2B/E4B).
    """
    found: set[str] = set()
    for name, _ in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf in {"embed_audio", "audio_projector"}:
            found.add(leaf)
    return sorted(found)


def detect_llm_linear_targets(model: torch.nn.Module) -> list[str]:
    """
    Retorna els noms exactes de les capes lineals del tronc de llenguatge (excloent capes de visió i àudio),
    evitant aplicar LoRA a mòduls d'imatge o col·lisionar amb `modules_to_save` d'àudio.
    """
    llm_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    excluded_keywords = ("vision", "image", "visual", "embed_vision", "audio", "embed_audio")
    matched_names: list[str] = []

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        lower_name = name.lower()
        if any(kw in lower_name for kw in excluded_keywords):
            continue
        if name.endswith(llm_suffixes):
            matched_names.append(name)

    if not matched_names:
        return list(llm_suffixes)
    return matched_names


def freeze_vision_parameters(model: torch.nn.Module) -> int:
    """Congela els paràmetres exclusius de visió durant full fine-tuning d'àudio+text."""
    vision_keywords = ("vision", "image", "visual", "embed_vision")
    frozen_params = 0
    for name, param in model.named_parameters():
        if any(vk in name.lower() for vk in vision_keywords):
            param.requires_grad = False
            frozen_params += param.numel()
    return frozen_params


@dataclass
class Gemma4AudioDataCollator:
    """
    DataCollator multimodal per a Gemma 4 (12B / E4B / E2B):
    - Carrega els clips FLAC 16kHz mono com a arrays `float32`.
    - Executa `processor.apply_chat_template` mantenint `input_features`, `input_features_mask`
      i `mm_token_type_ids`.
    - Construeix `labels` emmascarant amb `-100` tots els tokens del prompt d'usuari, els tokens
      especials d'àudio (`boa_token_id`, `audio_token_id`, `eoa_token_index`) i el padding,
      de manera que la loss només penalitza la resposta en català de l'assistent.
    """

    processor: Any
    audio_special_token_ids: set[int]
    enable_thinking: bool = False
    compute_dtype: torch.dtype = torch.bfloat16

    def _render_chat_text(
        self,
        conversation: list[dict[str, Any]],
        add_generation_prompt: bool,
    ) -> str:
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        try:
            return self.processor.apply_chat_template(
                conversation,
                enable_thinking=self.enable_thinking,
                **kwargs,
            )
        except TypeError:
            return self.processor.apply_chat_template(conversation, **kwargs)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        waveforms: list[np.ndarray] = []
        prompt_texts: list[str] = []
        full_texts: list[str] = []

        for item in features:
            waveform, sr = sf.read(item["audio_path"], dtype="float32", always_2d=False)
            if waveform.ndim > 1:
                waveform = np.mean(waveform, axis=-1)
            waveform = np.asarray(waveform, dtype=np.float32)
            if sr != 16_000:
                raise ValueError(
                    f"S'esperava àudio a 16000 Hz però {item['audio_path']} té {sr} Hz. "
                    "Executa primer prepare_data.py."
                )

            user_msg = {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {"type": "text", "text": item["prompt"]},
                ],
            }
            assistant_msg = {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": item["text"]},
                ],
            }
            waveforms.append(waveform)
            prompt_texts.append(self._render_chat_text([user_msg], add_generation_prompt=True))
            full_texts.append(
                self._render_chat_text([user_msg, assistant_msg], add_generation_prompt=False)
            )

        full_batch = self.processor(
            text=full_texts,
            audio=waveforms,
            padding=True,
            return_tensors="pt",
        )
        prompt_batch = self.processor(
            text=prompt_texts,
            audio=waveforms,
            padding=True,
            return_tensors="pt",
        )

        input_ids = full_batch["input_ids"]
        attention_mask = full_batch["attention_mask"]
        labels = input_ids.clone()

        # Emmascarament exacte per prefix comú (independent de padding_side 'left' o 'right'
        # i compatible amb `<|turn>model` i `<|channel>thought...<channel|>` de Gemma 4).
        for i in range(input_ids.size(0)):
            valid_full_positions = attention_mask[i].nonzero(as_tuple=True)[0]
            valid_prompt_positions = prompt_batch["attention_mask"][i].nonzero(as_tuple=True)[0]

            # 1) Emmascarar tot el padding
            labels[i, attention_mask[i] == 0] = -100

            # 2) Trobar el prefix comú exacte entre prompt+generation_header i conversa completa
            full_seq = input_ids[i, valid_full_positions]
            prompt_seq = prompt_batch["input_ids"][i, valid_prompt_positions]

            max_common = min(full_seq.size(0), prompt_seq.size(0))
            mismatch = (full_seq[:max_common] != prompt_seq[:max_common]).nonzero(as_tuple=True)[0]
            prefix_len = int(mismatch[0].item()) if mismatch.numel() > 0 else max_common

            # Emmascarar tots els tokens del prompt fins a l'inici real de la resposta
            prompt_token_indices = valid_full_positions[:prefix_len]
            labels[i, prompt_token_indices] = -100

        # 3) Cinturó de seguretat: cap token d'àudio no pot contribuir mai a la loss
        for special_id in self.audio_special_token_ids:
            labels[input_ids == special_id] = -100

        full_batch["labels"] = labels
        out_batch: dict[str, torch.Tensor] = {}
        for k, v in full_batch.items():
            if isinstance(v, torch.Tensor) and torch.is_floating_point(v):
                out_batch[k] = v.to(dtype=self.compute_dtype)
            else:
                out_batch[k] = v
        return out_batch


class CatalanWERCallback(TrainerCallback):
    """
    Avalua periòdicament el WER i CER real en generació autoregressiva sobre un subconjunt
    de validació (només al procés principal rank 0 per no bloquejar DDP/ZeRO-2).
    """

    def __init__(
        self,
        processor: Any,
        eval_samples: list[dict[str, Any]],
        enable_thinking: bool = False,
        max_new_tokens: int = 192,
    ) -> None:
        self.processor = processor
        self.eval_samples = eval_samples
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        # Amb ZeRO-2 tots els pesos són a cada GPU; desencapsulem `.module` per no disparar hooks DDP/DeepSpeed només a rank 0.
        if not state.is_world_process_zero or model is None or not self.eval_samples:
            return

        gen_model = model.module if hasattr(model, "module") else model
        was_training = gen_model.training
        gen_model.eval()
        preds: list[str] = []
        refs: list[str] = []

        device = next(gen_model.parameters()).device
        for sample in self.eval_samples:
            waveform, _ = sf.read(sample["audio_path"], dtype="float32", always_2d=False)
            if waveform.ndim > 1:
                waveform = np.mean(waveform, axis=-1)
            waveform = np.asarray(waveform, dtype=np.float32)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio"},
                        {"type": "text", "text": sample["prompt"]},
                    ],
                }
            ]
            try:
                prompt_text = self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                prompt_text = self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            inputs = self.processor(
                text=prompt_text,
                audio=waveform,
                return_tensors="pt",
            )

            inputs = {
                k: v.to(device=device, dtype=torch.bfloat16)
                if torch.is_floating_point(v)
                else v.to(device=device)
                for k, v in inputs.items()
            }
            prompt_len = inputs["input_ids"].shape[-1]

            with torch.inference_mode():
                generated = gen_model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )

            pred_text = self.processor.decode(
                generated[0][prompt_len:], skip_special_tokens=True
            ).strip()
            preds.append(pred_text)
            refs.append(sample["text"].strip())

        sample_wer = wer(refs, preds)
        sample_cer = cer(refs, preds)
        logger.info(
            "[Step %d] Mostres generació Català (%d clips) -> WER: %.2f%% | CER: %.2f%%",
            state.global_step,
            len(refs),
            sample_wer * 100.0,
            sample_cer * 100.0,
        )
        for idx in range(min(2, len(refs))):
            logger.info("  REF [%d]: %s", idx, refs[idx])
            logger.info("  HYP [%d]: %s", idx, preds[idx])

        if metrics is not None:
            metrics["eval_sample_wer"] = round(sample_wer, 4)
            metrics["eval_sample_cer"] = round(sample_cer, 4)

        if was_training:
            gen_model.train()


def collect_audio_special_ids(config: Any) -> set[int]:
    ids: set[int] = set()
    for attr in ("audio_token_id", "boa_token_id", "eoa_token_index", "eoa_token_id"):
        val = getattr(config, attr, None)
        if isinstance(val, int) and val >= 0:
            ids.add(val)
    return ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tuning de Gemma 4 12B per a Speech-to-Text i comprensió d'àudio en català."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="google/gemma-4-12B-it",
        help="Checkpoint base a Hugging Face (`google/gemma-4-12B-it`).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./data/gemma4_ca_audio"),
        help="Directori amb train.jsonl i val.jsonl generats per prepare_data.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./checkpoints/gemma-4-12B-it-ca-audio"),
        help="Directori on es desaran els checkpoints i el model final.",
    )
    parser.add_argument(
        "--mode",
        choices=["lora", "full"],
        default="lora",
        help=(
            "'lora' (recomanat: LoRA/DoRA d'alt rang + entrenament complet de `embed_audio`, "
            "evita oblit catastròfic a Foresight) o 'full' (full fine-tuning a 4x H100)."
        ),
    )
    # LoRA / DoRA hyperparameters
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--use-dora",
        action="store_true",
        help="Activa DoRA (Weight-Decomposed LoRA); millora la convergència en tasques d'àudio.",
    )
    parser.add_argument(
        "--freeze-audio-embed",
        action="store_true",
        help="Si s'activa en mode LoRA, NO entrena `embed_audio` (per defecte SÍ que s'entrena).",
    )
    parser.add_argument(
        "--merge-on-save",
        action="store_true",
        default=True,
        help="En acabar l'entrenament LoRA, fusiona l'adaptador en un model complet llest per a Foresight.",
    )
    # Full FT options
    parser.add_argument(
        "--freeze-vision",
        action="store_true",
        default=True,
        help="Congela la branca de visió en mode 'full' per estalviar memòria i preservar imatge.",
    )
    # Optimization & hardware (tuned for 4x H100 80GB -> 4 GPUs * 4 batch * 8 accum = 128 global batch)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="LR (per defecte: 1e-4 per a LoRA, 1.5e-5 per a Full FT).",
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.04)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="flash_attention_2",
        choices=["flash_attention_2", "sdpa", "eager"],
    )
    parser.add_argument(
        "--deepspeed",
        type=str,
        default=None,
        help="Ruta al fitxer JSON de DeepSpeed (ex: configs/ds_zero2_4xh100.json).",
    )
    parser.add_argument("--dataloader-num-workers", type=int, default=6)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--wer-eval-samples", type=int, default=32)
    parser.add_argument("--enable-thinking", action="store_true", default=False)
    parser.add_argument("--report-to", type=str, default="none", help="'wandb', 'tensorboard' o 'none'.")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_file = args.data_dir / "train.jsonl"
    val_file = args.data_dir / "val.jsonl"
    if not train_file.is_file():
        raise FileNotFoundError(
            f"No s'ha trobat {train_file}. Executa primer `python prepare_data.py`."
        )

    lr = args.learning_rate
    if lr is None:
        lr = 1e-4 if args.mode == "lora" else 1.5e-5

    logger.info("Carregant processor de %s...", args.model_id)
    processor = AutoProcessor.from_pretrained(args.model_id, token=args.hf_token)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "right"
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    logger.info(
        "Carregant model %s (mode=%s, attn=%s, lr=%g)...",
        args.model_id,
        args.mode,
        args.attn_implementation,
        lr,
    )
    model = load_gemma4_multimodal_model(
        model_id=args.model_id,
        attn_implementation=args.attn_implementation,
        hf_token=args.hf_token,
    )
    model.config.use_cache = False

    audio_special_ids = collect_audio_special_ids(model.config)
    logger.info("Tokens especials d'àudio detectats per emmascarar a -100: %s", audio_special_ids)

    if args.mode == "lora":
        target_modules = detect_llm_linear_targets(model)
        modules_to_save = [] if args.freeze_audio_embed else detect_audio_module_names(model)
        logger.info(
            "Configurant PEFT %s: %d capes lineals LLM | modules_to_save=%s",
            "DoRA" if args.use_dora else "LoRA",
            len(target_modules),
            modules_to_save,
        )
        peft_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            modules_to_save=modules_to_save or None,
            use_dora=args.use_dora,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model.enable_input_require_grads()
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
    else:
        if args.freeze_vision:
            frozen = freeze_vision_parameters(model)
            logger.info("Full FT: congelats %.2fM paràmetres de visió.", frozen / 1e6)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info(
            "Full FT: entrenant %.2fB / %.2fB paràmetres (%.1f%%).",
            trainable / 1e9,
            total / 1e9,
            100.0 * trainable / max(1, total),
        )

    data_files: dict[str, str] = {"train": str(train_file)}
    has_val = val_file.is_file()
    if has_val:
        data_files["validation"] = str(val_file)

    raw_datasets = load_dataset("json", data_files=data_files)
    train_ds = raw_datasets["train"]
    eval_ds = raw_datasets["validation"] if has_val else None

    # Limitem eval_ds durant l'entrenament si és molt gran per no alentir els checkpoints
    if eval_ds is not None and len(eval_ds) > 2000:
        eval_ds = eval_ds.shuffle(seed=args.seed).select(range(2000))

    collator = Gemma4AudioDataCollator(
        processor=processor,
        audio_special_token_ids=audio_special_ids,
        enable_thinking=args.enable_thinking,
    )

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "bf16": True,
        "tf32": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "remove_unused_columns": False,  # Imprescindible perquè audio_path/prompt/text arribin al collator!
        "dataloader_num_workers": args.dataloader_num_workers,
        "dataloader_pin_memory": True,
        "logging_steps": args.logging_steps,
        "eval_strategy": "steps" if eval_ds is not None else "no",
        "eval_steps": args.eval_steps if eval_ds is not None else None,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 3,
        "load_best_model_at_end": eval_ds is not None,
        "metric_for_best_model": "eval_loss" if eval_ds is not None else None,
        "greater_is_better": False if eval_ds is not None else None,
        "ddp_find_unused_parameters": (args.mode == "full" and args.deepspeed is None),
        "deepspeed": args.deepspeed,
        "report_to": args.report_to,
        "seed": args.seed,
    }
    # Transformers v5 va eliminar `warmup_ratio` i ara accepta un float (< 1.0) directament a `warmup_steps`
    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = args.warmup_ratio
    else:
        ta_kwargs["warmup_steps"] = args.warmup_ratio

    # Filtra qualsevol clau eliminada en versions futures de Transformers
    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_params}
    training_args = TrainingArguments(**ta_kwargs)

    callbacks: list[TrainerCallback] = []
    if eval_ds is not None and args.wer_eval_samples > 0:
        # Prioritzem mostres amb puntuació normal (no ParlamentParla minúscules) per al seguiment WER
        non_norm = [ex for ex in eval_ds if not ex.get("is_normalized", False)]
        pool = non_norm if len(non_norm) >= args.wer_eval_samples else list(eval_ds)
        wer_subset = pool[: args.wer_eval_samples]
        callbacks.append(
            CatalanWERCallback(
                processor=processor,
                eval_samples=wer_subset,
                enable_thinking=args.enable_thinking,
            )
        )

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "data_collator": collator,
        "callbacks": callbacks,
    }
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = processor

    trainer = Trainer(**trainer_kwargs)

    logger.info("Iniciant l'entrenament...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Desat de l'adaptador o model complet
    final_adapter_dir = args.output_dir / ("lora_adapter" if args.mode == "lora" else "final_model")
    trainer.save_model(str(final_adapter_dir))
    if trainer.is_world_process_zero():
        processor.save_pretrained(str(final_adapter_dir))
        logger.info("Checkpoint desat a: %s", final_adapter_dir)

    # Si estem en mode LoRA i --merge-on-save, fusionem a un checkpoint standalone per a Foresight
    if args.mode == "lora" and args.merge_on_save and trainer.is_world_process_zero():
        merged_dir = args.output_dir / "merged_foresight_model"
        logger.info("Fusionant LoRA + embed_audio dins d'un model standalone a %s...", merged_dir)
        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        merged_model = unwrapped.merge_and_unload()
        merged_model.config.use_cache = True
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
        processor.save_pretrained(str(merged_dir))
        safe_meta = {
            k: v
            for k, v in vars(args).items()
            if "token" not in k.lower() and "secret" not in k.lower() and "key" not in k.lower()
        }
        with (merged_dir / "training_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(safe_meta, f, indent=2, default=str, ensure_ascii=False)
        logger.info("Model fusionat llest per desplegar a Foresight: %s", merged_dir.resolve())

    if torch.distributed.is_initialized():
        torch.distributed.barrier()


if __name__ == "__main__":
    main()
