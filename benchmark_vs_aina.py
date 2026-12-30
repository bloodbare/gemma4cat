#!/usr/bin/env python3
"""
benchmark_vs_aina.py
--------------------
Comparativa directa (head-to-head) sobre el mateix conjunt `test.jsonl` entre:
  1. Gemma 4 12B Català (`bloodbare/gemma-4-12B-it-ca`, PyTorch/H100 o MLX 4-bit al Mac, i opcionalment el Gemma 4 base)
  2. Projecte AINA `projecte-aina/stt_ca-es_conformer_transducer_large` (NVIDIA NeMo Conformer-Transducer ~120M)

Mètriques calculades (globals i desglossades per corpus: LaFrescat, FestCat, OpenSLR69, ParlamentParla, Common Voice):
  - WER i CER Normalitzats (minúscules, sense signes de puntuació -> comparació lèxica 100% justa amb NeMo,
    ja que el Conformer-Transducer d'AINA només genera minúscules sense puntuació).
  - WER i CER Ortogràfics (amb majúscules i puntuació sobre els corpus puntuats -> mesura l'avantatge
    directe de Gemma 4 per generar text llest per llegir a Foresight).
  - Velocitat i latència: RTFx (segons d'àudio processats per segon de còmput; més alt = més ràpid) i ms/clip.

Nota important d'entorns Python:
  `nemo_toolkit[asr]` sovint fixa `transformers<5.0`, mentre que Gemma 4 requereix `transformers>=5.10.1`.
  Per no trencar l'entorn de Gemma 4, aquest script permet executar `--run aina` en un `.venv-nemo`
  separat i `--run gemma` a l'entorn principal: quan tots dos fitxers de prediccions existeixen a
  `--out-dir`, imprimeix i desa automàticament la taula comparativa completa (`benchmark_report.md`)!
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "0")

import librosa
import numpy as np
from jiwer import cer, wer
from tqdm import tqdm


def normalize_for_wer(text: str) -> str:
    """Normalització lèxica justa (minúscules, sense puntuació externa, conservant `l·l` i apòstrofs)."""
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^\w\s'·]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_whitespace_only(text: str) -> str:
    """Mantingues majúscules i puntuació per avaluar qualitat ortogràfica real."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def load_test_samples(test_jsonl: Path, max_samples: int | None, seed: int = 42) -> list[dict[str, Any]]:
    """
    Carrega mostres de `test.jsonl` amb mostreig estratificat per font (`source`) si es limita
    `max_samples`, de manera que tots els corpus del test hi quedin ben representats.
    """
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with test_jsonl.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_sample_idx"] = idx
            by_src[row.get("source", "unknown")].append(row)

    if not max_samples:
        all_rows = [r for rows in by_src.values() for r in rows]
        all_rows.sort(key=lambda r: r["_sample_idx"])
        return all_rows

    total_avail = sum(len(v) for v in by_src.values())
    if total_avail <= max_samples:
        all_rows = [r for rows in by_src.values() for r in rows]
        all_rows.sort(key=lambda r: r["_sample_idx"])
        return all_rows

    # Repartiment proporcional estratificat per font
    selected: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    sources = sorted(by_src.keys())
    remaining_budget = max_samples
    for i, src in enumerate(sources):
        pool = by_src[src]
        if i == len(sources) - 1:
            quota = min(len(pool), remaining_budget)
        else:
            quota = min(len(pool), max(1, round(max_samples * len(pool) / total_avail)))
            quota = min(quota, remaining_budget)
        indices = rng.choice(len(pool), size=quota, replace=False)
        for ix in sorted(indices):
            selected.append(pool[int(ix)])
        remaining_budget -= quota

    return selected


def extract_nemo_text(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if hasattr(item, "text"):
        return str(item.text).strip()
    return str(item).strip()


def _apply_pytorch_nemo_compat_shims() -> None:
    """
    Compatibilitat de NVIDIA NeMo amb PyTorch 2.10+ (on `torch.jit.script` s'ha eliminat
    i `torch.load` activa `weights_only=True` per defecte sobre configs OmegaConf de `.nemo`).
    """
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    def _noop_jit_decorator(obj: Any = None, *args: Any, **kwargs: Any) -> Any:
        if obj is not None and callable(obj):
            return obj
        return lambda fn: fn

    if hasattr(torch, "jit"):
        for dec_name in ("script", "script_if_tracing", "ignore", "unused", "script_method"):
            if not hasattr(torch.jit, dec_name):
                setattr(torch.jit, dec_name, _noop_jit_decorator)
        if not hasattr(torch.jit, "is_scripting"):
            setattr(torch.jit, "is_scripting", lambda: False)
        if not hasattr(torch.jit, "is_tracing"):
            setattr(torch.jit, "is_tracing", lambda: False)
        if not hasattr(torch.jit, "ScriptModule"):
            setattr(torch.jit, "ScriptModule", torch.nn.Module)
        if not hasattr(torch.jit, "Attribute"):
            setattr(torch.jit, "Attribute", lambda val, _typ: val)


def run_aina_conformer(
    samples: list[dict[str, Any]],
    aina_model_id: str,
    batch_size: int,
    out_file: Path,
) -> None:
    try:
        import torch

        _apply_pytorch_nemo_compat_shims()
        import nemo.collections.asr as nemo_asr  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "No s'ha trobat `nemo_toolkit`. Per evitar conflictes de versió de `transformers` amb Gemma 4, "
            "instal·la'l en un venv separat:\n"
            "  python3 -m venv .venv-nemo && source .venv-nemo/bin/activate\n"
            "  pip install -U torch soundfile librosa jiwer tqdm 'nemo_toolkit[asr]'\n"
            "  python benchmark_vs_aina.py --run aina --test-jsonl ./data/gemma4_ca_audio/test.jsonl"
        ) from exc

    print(f"Carregant model AINA NeMo: {aina_model_id} ...")
    asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name=aina_model_id)
    if torch.cuda.is_available():
        asr_model = asr_model.cuda()
    asr_model.eval()

    # Desactivem el descodificador CUDA Graph NVRTC de NeMo per evitar `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`
    # quan `cuda-python` del venv és més nou que el driver NVIDIA del host Kubernetes.
    try:
        from omegaconf import open_dict  # type: ignore

        decoding_cfg = asr_model.cfg.decoding
        with open_dict(decoding_cfg):
            decoding_cfg.strategy = "greedy_batch"
            if "greedy" in decoding_cfg and decoding_cfg.greedy is not None:
                decoding_cfg.greedy.use_cuda_graph_decoder = False
                if "cuda_graphs_mode" in decoding_cfg.greedy:
                    decoding_cfg.greedy.cuda_graphs_mode = None
        asr_model.change_decoding_strategy(decoding_cfg)
    except Exception as exc:
        print(f"Avís: no s'ha pogut ajustar decoding_cfg de NeMo ({exc})")

    audio_paths = [s["audio_path"] for s in samples]

    # Warmup amb 1 clip per no comptar la compilació CUDA al temps d'inferència
    _ = asr_model.transcribe([audio_paths[0]], batch_size=1, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    preds: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with tqdm(total=len(samples), unit="clip", desc="AINA Conformer-Transducer") as pbar:
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            chunk_paths = [c["audio_path"] for c in chunk]
            t_batch = time.perf_counter()
            raw_out = asr_model.transcribe(chunk_paths, batch_size=len(chunk_paths), verbose=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t_batch

            # En RNN-T de NeMo 1.x `transcribe` pot retornar una tupla `(best_hyps, all_hyps)`
            if isinstance(raw_out, tuple):
                raw_out = raw_out[0]

            per_item_sec = dt / max(1, len(chunk))
            for sample, hyp_obj in zip(chunk, raw_out):
                preds.append(
                    {
                        "_sample_idx": sample["_sample_idx"],
                        "audio_path": sample["audio_path"],
                        "source": sample.get("source", "unknown"),
                        "duration": float(sample.get("duration", 0.0)),
                        "is_normalized": bool(sample.get("is_normalized", False)),
                        "reference": sample["text"],
                        "prediction": extract_nemo_text(hyp_obj),
                        "latency_sec": round(per_item_sec, 4),
                    }
                )
            pbar.update(len(chunk))

    total_wall = time.perf_counter() - t0
    save_predictions(out_file, aina_model_id, preds, total_wall)


def run_gemma4_pytorch(
    samples: list[dict[str, Any]],
    model_path: str,
    label_file: Path,
) -> None:
    import torch
    import transformers
    from transformers import AutoProcessor

    auto_cls = getattr(
        transformers,
        "AutoModelForMultimodalLM",
        getattr(transformers, "AutoModelForImageTextToText"),
    )
    target_device_map: str | dict[str, int] = "auto"
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 36.0:
            target_device_map = {"": 0}

    print(f"Carregant Gemma 4 (PyTorch): {model_path} ...")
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
        if hasattr(submodule, "_use_kernels"):
            submodule._use_kernels = False
    model.eval()
    device = next(model.parameters()).device

    def infer_one(sample: dict[str, Any]) -> str:
        waveform, _ = librosa.load(sample["audio_path"], sr=16_000, mono=True)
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
            prompt_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = processor(text=prompt_text, audio=waveform, return_tensors="pt")
        inputs = {
            k: v.to(device=device, dtype=torch.bfloat16)
            if torch.is_floating_point(v)
            else v.to(device=device)
            for k, v in inputs.items()
        }
        prompt_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        return processor.decode(out[0][prompt_len:], skip_special_tokens=True).strip()

    # Warmup
    _ = infer_one(samples[0])
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    preds: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for sample in tqdm(samples, desc=f"Gemma 4 ({Path(model_path).name})"):
        t_clip = time.perf_counter()
        hyp = infer_one(sample)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t_clip
        preds.append(
            {
                "_sample_idx": sample["_sample_idx"],
                "audio_path": sample["audio_path"],
                "source": sample.get("source", "unknown"),
                "duration": float(sample.get("duration", 0.0)),
                "is_normalized": bool(sample.get("is_normalized", False)),
                "reference": sample["text"],
                "prediction": hyp,
                "latency_sec": round(dt, 4),
            }
        )

    total_wall = time.perf_counter() - t0
    save_predictions(label_file, model_path, preds, total_wall)


def run_gemma4_mlx(
    samples: list[dict[str, Any]],
    model_path: str,
    label_file: Path,
) -> None:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    print(f"Carregant Gemma 4 (MLX): {model_path} ...")
    model, processor = load(model_path)

    def infer_one(sample: dict[str, Any]) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": sample["audio_path"]},
                    {"type": "text", "text": sample["prompt"]},
                ],
            }
        ]
        prompt = apply_chat_template(processor, model.config, messages, num_audios=1)
        out = generate(
            model,
            processor,
            prompt,
            audio=[sample["audio_path"]],
            max_tokens=256,
            temperature=0.0,
        )
        return out.text.strip() if hasattr(out, "text") else str(out).strip()

    _ = infer_one(samples[0])
    preds: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for sample in tqdm(samples, desc=f"Gemma 4 MLX ({Path(model_path).name})"):
        t_clip = time.perf_counter()
        hyp = infer_one(sample)
        dt = time.perf_counter() - t_clip
        preds.append(
            {
                "_sample_idx": sample["_sample_idx"],
                "audio_path": sample["audio_path"],
                "source": sample.get("source", "unknown"),
                "duration": float(sample.get("duration", 0.0)),
                "is_normalized": bool(sample.get("is_normalized", False)),
                "reference": sample["text"],
                "prediction": hyp,
                "latency_sec": round(dt, 4),
            }
        )

    total_wall = time.perf_counter() - t0
    save_predictions(label_file, model_path, preds, total_wall)


def save_predictions(path: Path, model_name: str, items: list[dict[str, Any]], wall_sec: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model_name,
        "total_wall_sec": round(wall_sec, 3),
        "num_samples": len(items),
        "items": items,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Prediccions desades a: {path}")


def compute_model_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    items = payload["items"]
    wall_sec = float(payload["total_wall_sec"])
    total_audio_sec = sum(float(x.get("duration", 0.0)) for x in items)

    refs_norm_all, hyps_norm_all = [], []
    refs_cased, hyps_cased = [], []
    by_src_refs: dict[str, list[str]] = defaultdict(list)
    by_src_hyps: dict[str, list[str]] = defaultdict(list)

    for x in items:
        rn = normalize_for_wer(x["reference"])
        hn = normalize_for_wer(x["prediction"])
        if not rn:
            continue
        refs_norm_all.append(rn)
        hyps_norm_all.append(hn)
        src = x.get("source", "unknown")
        by_src_refs[src].append(rn)
        by_src_hyps[src].append(hn)

        if not x.get("is_normalized", False):
            rc = normalize_whitespace_only(x["reference"])
            hc = normalize_whitespace_only(x["prediction"])
            if rc:
                refs_cased.append(rc)
                hyps_cased.append(hc)

    per_source = {}
    for src in sorted(by_src_refs):
        r, h = by_src_refs[src], by_src_hyps[src]
        per_source[src] = {
            "count": len(r),
            "wer_norm": round(wer(r, h) * 100.0, 2),
            "cer_norm": round(cer(r, h) * 100.0, 2),
        }

    return {
        "model_name": payload["model_name"],
        "num_samples": len(refs_norm_all),
        "total_audio_min": round(total_audio_sec / 60.0, 2),
        "wall_sec": round(wall_sec, 2),
        "rtfx": round(total_audio_sec / max(wall_sec, 1e-6), 2),
        "avg_latency_ms": round(1000.0 * wall_sec / max(1, len(items)), 1),
        "global_wer_norm": round(wer(refs_norm_all, hyps_norm_all) * 100.0, 2) if refs_norm_all else None,
        "global_cer_norm": round(cer(refs_norm_all, hyps_norm_all) * 100.0, 2) if refs_norm_all else None,
        "cased_wer_orthographic": round(wer(refs_cased, hyps_cased) * 100.0, 2) if refs_cased else None,
        "cased_cer_orthographic": round(cer(refs_cased, hyps_cased) * 100.0, 2) if refs_cased else None,
        "per_source": per_source,
    }


def render_comparison_report(out_dir: Path) -> None:
    pred_files = sorted(out_dir.glob("preds_*.json"))
    if not pred_files:
        print(f"No s'han trobat fitxers preds_*.json dins {out_dir}")
        return

    metrics_list = [
        compute_model_metrics(json.loads(pf.read_text(encoding="utf-8"))) for pf in pred_files
    ]

    lines: list[str] = []
    lines.append("# Comparativa ASR Català: Gemma 4 12B vs Projecte AINA Conformer-Transducer Large\n")
    lines.append("## 1. Resum Global\n")
    lines.append(
        "| Model | Clips | WER Norm. (%) ↓ | CER Norm. (%) ↓ | WER Ortogràfic* (%) ↓ | Latència mitjana (ms) | Velocitat (RTFx) ↑ |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for m in metrics_list:
        c_wer = f"{m['cased_wer_orthographic']:.2f}%" if m["cased_wer_orthographic"] is not None else "N/A"
        lines.append(
            f"| `{m['model_name']}` | {m['num_samples']} | **{m['global_wer_norm']:.2f}%** | **{m['global_cer_norm']:.2f}%** | "
            f"{c_wer} | {m['avg_latency_ms']:.1f} ms | {m['rtfx']:.1f}x |"
        )
    lines.append(
        "\n> *Nota: **WER Norm.** avalua exactitud lèxica en igualtat de condicions (minúscules sense puntuació). "
        "**WER Ortogràfic** exigeix majúscules i signes de puntuació correctes sobre els corpus puntuats.*\n"
    )

    all_sources = sorted({src for m in metrics_list for src in m["per_source"]})
    if all_sources:
        lines.append("## 2. WER Normalitzat desglossat per Corpus (%)\n")
        header = "| Corpus | Clips | " + " | ".join(f"`{m['model_name']}`" for m in metrics_list) + " |"
        sep = "|---|---:|" + "---:|" * len(metrics_list)
        lines.append(header)
        lines.append(sep)
        for src in all_sources:
            cnt = next((m["per_source"][src]["count"] for m in metrics_list if src in m["per_source"]), 0)
            row_cells = []
            for m in metrics_list:
                if src in m["per_source"]:
                    ps = m["per_source"][src]
                    row_cells.append(f"{ps['wer_norm']:.2f}% (CER {ps['cer_norm']:.2f}%)")
                else:
                    row_cells.append("—")
            lines.append(f"| `{src}` | {cnt} | " + " | ".join(row_cells) + " |")

    report_md = "\n".join(lines) + "\n"
    print("\n" + report_md)

    report_path = out_dir / "benchmark_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(metrics_list, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"📊 Informe comparatiu desat a: {report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara Gemma 4 12B Català vs projecte-aina/stt_ca-es_conformer_transducer_large."
    )
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=Path("./data/gemma4_ca_audio/test.jsonl"),
        help="Fitxer test.jsonl generat per prepare_data.py.",
    )
    parser.add_argument(
        "--run",
        choices=["all", "gemma", "gemma_base", "aina", "report"],
        default="all",
        help=(
            "Quin model executar: 'aina' (en el venv de NeMo), 'gemma' (el teu model fine-tuned), "
            "'gemma_base' (google/gemma-4-12B-it sense entrenar), 'all' (tots alhora) o 'report'."
        ),
    )
    parser.add_argument(
        "--gemma-model",
        type=str,
        default="./checkpoints/gemma-4-12B-it-ca-v2/merged_foresight_model",
        help="Ruta o repo HF del teu Gemma 4 12B entrenat (o repo MLX si --gemma-backend mlx).",
    )
    parser.add_argument(
        "--gemma-base-model",
        type=str,
        default="google/gemma-4-12B-it",
        help="Model base Gemma 4 original per mesurar la millora del fine-tuning.",
    )
    parser.add_argument(
        "--gemma-backend",
        choices=["pytorch", "mlx"],
        default="pytorch",
        help="Motor per executar Gemma 4 ('pytorch' a les H100 o 'mlx' al Mac).",
    )
    parser.add_argument(
        "--aina-model",
        type=str,
        default="projecte-aina/stt_ca-es_conformer_transducer_large",
        help="Model NeMo del Projecte AINA a Hugging Face.",
    )
    parser.add_argument("--aina-batch-size", type=int, default=32)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=600,
        help="Nombre de clips de test (mostreig estratificat proporcional per font).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./benchmark_results"),
        help="Carpeta on es desen les prediccions de cada model i l'informe Markdown comparatiu.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.run != "report":
        samples = load_test_samples(args.test_jsonl, args.max_samples, seed=args.seed)
        print(f"Seleccionats {len(samples)} clips de test estratificats per font.")

        if args.run in ("all", "aina"):
            run_aina_conformer(
                samples=samples,
                aina_model_id=args.aina_model,
                batch_size=args.aina_batch_size,
                out_file=args.out_dir / "preds_aina_conformer_large.json",
            )

        if args.run in ("all", "gemma"):
            runner = run_gemma4_mlx if args.gemma_backend == "mlx" else run_gemma4_pytorch
            runner(
                samples=samples,
                model_path=args.gemma_model,
                label_file=args.out_dir / "preds_gemma4_12b_ca_finetuned.json",
            )

        if args.run == "gemma_base":
            runner = run_gemma4_mlx if args.gemma_backend == "mlx" else run_gemma4_pytorch
            runner(
                samples=samples,
                model_path=args.gemma_base_model,
                label_file=args.out_dir / "preds_gemma4_12b_base.json",
            )

    render_comparison_report(args.out_dir)


if __name__ == "__main__":
    main()
