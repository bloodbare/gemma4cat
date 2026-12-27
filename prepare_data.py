#!/usr/bin/env python3
"""
prepare_data.py
---------------
Prepara, filtra i unifica corpus de veu en català (Projecte AINA + Mozilla Common Voice)
per fer fine-tuning multimodal d'àudio de Gemma 4 12B (`google/gemma-4-12B-it`).

Característiques clau per a Gemma 4 12B:
- Re-mostreja tot l'àudio a 16.000 Hz mono en format FLAC comprimit sense pèrdua (lectura ràpida des d'NVMe).
- Filtra clips fora de la finestra nativa de Gemma 4 (0.5 s <= durada <= 29.5 s; límit dur de Gemma 4 = 30 s).
- Normalitza l'ortografia catalana (Unicode NFC, punt volat `l·l`, apòstrofs, espais).
- Separa els prompts de transcripció amb puntuació/majúscules (Common Voice, 3CatParla) dels
  prompts normalitzats en minúscules sense puntuació (ParlamentParla v3), evitant que el model
  perdi les majúscules i la puntuació quan s'utilitza a Foresight.
- Suporta Common Voice tant des de directori local (Mozilla Data Collective `cv-corpus-*/ca`)
  com des de Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, Dataset, get_dataset_split_names, load_dataset
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("prepare_data")

TARGET_SR = 16_000
MIN_DURATION_SEC = 0.5
MAX_DURATION_SEC = 29.5  # Gemma 4 suporta fins a 30s (750 tokens d'àudio a 25 tok/s)

# Prompts variats en català per a transcripció estàndard (amb majúscules i puntuació)
CASED_ASR_PROMPTS = [
    "Transcriu aquest àudio en català.",
    "Transcriu amb precisió el que es diu en aquest àudio en català, mantenint la puntuació i les majúscules.",
    "Passa a text aquest tall de veu en català.",
    "Escolta l'àudio i escriu exactament el que s'hi diu en català.",
    "Fes la transcripció literal en català d'aquest fragment d'àudio.",
    "Què es diu exactament en aquest àudio? Respon només amb la transcripció en català.",
]

# Prompts específics per a corpus amb text normalitzat (minúscules sense puntuació, com ParlamentParla v3)
# Això evita que el model aprengui a ometre signes de puntuació en converses normals a Foresight.
NORMALIZED_ASR_PROMPTS = [
    "Transcriu aquest àudio en català en minúscules i sense signes de puntuació.",
    "Passa a text normalitzat (minúscules, sense puntuació) el que es diu en aquest àudio en català.",
    "Fes la transcripció fonètica-ortogràfica en minúscules i sense puntuació d'aquest tall de veu en català.",
]

TEXT_COLUMN_CANDIDATES = ("sentence", "text", "transcription", "transcript", "normalized_text")


def clean_catalan_text(text: str) -> str:
    """Neteja tipogràfica per al català preservant majúscules i puntuació genuïna."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    # Unifica variants del punt volat mal codificades (l•l, l∙l, l⋅l -> l·l)
    text = re.sub(r"([lL])[•∙⋅]([lL])", r"\1·\2", text)
    # Unifica apòstrofs tipogràfics i cometes simples a apòstrof estàndard
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    # Elimina etiquetes de soroll habituals en alguns corpus (<unk>, [soroll], etc.)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_lowercase_unpunctuated(text: str) -> bool:
    """Detecta si una transcripció està totalment en minúscules i sense puntuació final/interna."""
    has_upper = any(ch.isupper() for ch in text)
    has_punct = any(ch in ".,;:?!¡¿\"«»()" for ch in text)
    return (not has_upper) and (not has_punct)


def choose_prompt(text: str, rng: random.Random, force_normalized: bool = False) -> tuple[str, bool]:
    """Selecciona un prompt coherent amb l'estil ortogràfic de la transcripció."""
    norm = force_normalized or (len(text.split()) >= 4 and is_lowercase_unpunctuated(text))
    if norm:
        return rng.choice(NORMALIZED_ASR_PROMPTS), True
    return rng.choice(CASED_ASR_PROMPTS), False


def pick_text_column(column_names: Iterable[str]) -> str:
    cols = list(column_names)
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in cols:
            return candidate
    raise ValueError(f"No s'ha trobat cap columna de text coneguda dins: {cols}")


def save_resampled_flac(
    waveform: np.ndarray,
    orig_sr: int,
    dest_path: Path,
) -> float | None:
    """Converteix a mono 16kHz, valida durada/silenci i desa com a FLAC PCM_16."""
    if waveform is None or waveform.size == 0:
        return None

    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim > 1:
        # Converteix estèreo/multicanal a mono
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[-1]:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=-1)

    if orig_sr != TARGET_SR:
        res_type = "soxr_hq"
        try:
            arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=TARGET_SR, res_type=res_type)
        except Exception:
            arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=TARGET_SR)

    duration = float(arr.shape[0]) / float(TARGET_SR)
    if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
        return None

    # Descarta àudios corruptes (NaN/Inf) o completament muts
    if not np.isfinite(arr).all():
        return None
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-4:
        return None
    if peak > 1.0:
        arr = arr / peak * 0.99

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest_path), arr, TARGET_SR, format="FLAC", subtype="PCM_16")
    return round(duration, 3)


def make_clip_dest(clips_root: Path, source: str, unique_key: str) -> Path:
    digest = hashlib.sha1(f"{source}:{unique_key}".encode("utf-8")).hexdigest()
    shard = digest[:2]
    return clips_root / source / shard / f"{digest}.flac"


def _process_local_cv_row(task: tuple[str, str, str, str, int]) -> dict[str, Any] | None:
    """Worker paral·lel per a fitxers MP3/WAV locals de Common Voice."""
    clip_file, raw_text, source, clips_root_str, seed = task
    text = clean_catalan_text(raw_text)
    if len(text) < 2:
        return None

    dest_path = make_clip_dest(Path(clips_root_str), source, clip_file)
    try:
        if dest_path.exists():
            info = sf.info(str(dest_path))
            duration = round(float(info.duration), 3)
            if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
                return None
        else:
            waveform, sr = librosa.load(clip_file, sr=TARGET_SR, mono=True)
            duration = save_resampled_flac(waveform, sr, dest_path)
            if duration is None:
                return None
    except Exception:
        return None

    rng = random.Random(seed)
    prompt, is_norm = choose_prompt(text, rng, force_normalized=False)
    return {
        "audio_path": str(dest_path.resolve()),
        "prompt": prompt,
        "text": text,
        "duration": duration,
        "source": source,
        "is_normalized": is_norm,
    }


def process_local_common_voice(
    cv_dir: Path,
    clips_root: Path,
    num_workers: int,
    max_train_samples: int | None,
    use_validated_overflow: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """
    Llegeix un directori local de Mozilla Common Voice en català (ex: `cv-corpus-22.0-2025-*/ca`).
    Aprofita `train.tsv`, `dev.tsv`, `test.tsv` i, opcionalment, les mostres validades extra
    de `validated.tsv` que no apareixen ni a `dev.tsv` ni a `test.tsv` (evitant data leakage).
    """
    clips_dir = cv_dir / "clips"
    if not clips_dir.is_dir():
        raise FileNotFoundError(f"No s'ha trobat la carpeta 'clips/' dins {cv_dir}")

    def read_tsv(tsv_path: Path) -> list[tuple[str, str]]:
        if not tsv_path.is_file():
            return []
        rows: list[tuple[str, str]] = []
        with tsv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                path_val = (row.get("path") or "").strip()
                sent_val = (row.get("sentence") or "").strip()
                if path_val and sent_val:
                    rows.append((path_val, sent_val))
        return rows

    dev_rows = read_tsv(cv_dir / "dev.tsv")
    test_rows = read_tsv(cv_dir / "test.tsv")
    train_rows = read_tsv(cv_dir / "train.tsv")

    heldout_clips = {p for p, _ in dev_rows} | {p for p, _ in test_rows}
    if use_validated_overflow and (cv_dir / "validated.tsv").is_file():
        existing_train = {p for p, _ in train_rows}
        validated_rows = read_tsv(cv_dir / "validated.tsv")
        extra = [
            (p, s)
            for p, s in validated_rows
            if p not in heldout_clips and p not in existing_train
        ]
        logger.info(
            "Common Voice local: %d mostres a train.tsv + %d mostres validades addicionals.",
            len(train_rows),
            len(extra),
        )
        train_rows.extend(extra)

    if max_train_samples and len(train_rows) > max_train_samples:
        rng = random.Random(42)
        rng.shuffle(train_rows)
        train_rows = train_rows[:max_train_samples]

    results: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_map = [("train", train_rows), ("val", dev_rows), ("test", test_rows)]

    for split_name, rows in split_map:
        if not rows:
            continue
        tasks = [
            (str(clips_dir / rel_path), sentence, "common_voice_ca", str(clips_root), idx)
            for idx, (rel_path, sentence) in enumerate(rows)
        ]
        logger.info("Processant Common Voice local [%s]: %d clips...", split_name, len(tasks))
        kept: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=max(1, num_workers)) as pool:
            for item in tqdm(
                pool.map(_process_local_cv_row, tasks, chunksize=64),
                total=len(tasks),
                desc=f"CV local ({split_name})",
            ):
                if item is not None:
                    kept.append(item)
        results[split_name] = kept

    return results


def export_hf_split_to_records(
    ds: Dataset,
    source_name: str,
    clips_root: Path,
    force_normalized: bool = False,
    max_samples: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Converteix un split de Hugging Face `datasets` a FLAC 16kHz + registres JSONL."""
    text_col = pick_text_column(ds.column_names)
    if "audio" not in ds.column_names:
        raise ValueError(f"El dataset {source_name} no conté columna 'audio': {ds.column_names}")

    if max_samples is not None and len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    # Demanem a datasets que descodifiqui directament a 16kHz
    ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR, mono=True))

    records: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for idx, example in enumerate(tqdm(ds, total=len(ds), desc=f"{source_name}")):
        raw_text = example.get(text_col, "")
        text = clean_catalan_text(str(raw_text))
        if len(text) < 2:
            continue

        audio_obj = example.get("audio")
        if not audio_obj or "array" not in audio_obj:
            continue

        unique_id = (
            str(example.get("identifier") or example.get("segment_path") or example.get("path") or idx)
            + f"_{idx}"
        )
        dest_path = make_clip_dest(clips_root, source_name, unique_id)

        try:
            if dest_path.exists():
                info = sf.info(str(dest_path))
                duration = round(float(info.duration), 3)
                if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
                    continue
            else:
                duration = save_resampled_flac(
                    audio_obj["array"],
                    int(audio_obj.get("sampling_rate", TARGET_SR)),
                    dest_path,
                )
                if duration is None:
                    continue
        except Exception as exc:
            logger.debug("Clip descartat a %s (%s): %s", source_name, unique_id, exc)
            continue

        prompt, is_norm = choose_prompt(text, rng, force_normalized=force_normalized)
        records.append(
            {
                "audio_path": str(dest_path.resolve()),
                "prompt": prompt,
                "text": text,
                "duration": duration,
                "source": source_name,
                "is_normalized": is_norm,
            }
        )

    return records


def load_hf_common_voice(
    repo_id: str,
    config_name: str,
    clips_root: Path,
    max_train_samples: int | None,
    hf_token: str | None,
) -> dict[str, list[dict[str, Any]]]:
    """Carrega Common Voice des d'un repositori de Hugging Face (ex: `fsicoli/common_voice_22_0`)."""
    logger.info("Carregant Common Voice des de Hugging Face: %s (%s)", repo_id, config_name)
    avail_splits = get_dataset_split_names(repo_id, config_name, token=hf_token)

    split_mapping = {
        "train": "train" if "train" in avail_splits else None,
        "val": "validation" if "validation" in avail_splits else ("dev" if "dev" in avail_splits else None),
        "test": "test" if "test" in avail_splits else None,
    }

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for target_split, hf_split in split_mapping.items():
        if not hf_split:
            continue
        ds = load_dataset(repo_id, config_name, split=hf_split, token=hf_token)
        limit = max_train_samples if target_split == "train" else None
        out[target_split] = export_hf_split_to_records(
            ds,
            source_name="common_voice_ca",
            clips_root=clips_root,
            force_normalized=False,
            max_samples=limit,
        )
    return out


def load_aina_3catparla(
    clips_root: Path,
    max_train_samples: int | None,
    hf_token: str | None,
) -> dict[str, list[dict[str, Any]]]:
    """Carrega `projecte-aina/3catparla_asr` (~710h de ràdio i televisió en català de 3Cat)."""
    repo_id = "projecte-aina/3catparla_asr"
    logger.info("Carregant Projecte AINA 3CatParla: %s", repo_id)
    avail_splits = get_dataset_split_names(repo_id, token=hf_token)

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_candidates = {
        "train": ["train"],
        "val": ["validation", "dev"],
        "test": ["test"],
    }

    for target_split, candidates in split_candidates.items():
        chosen = next((s for s in candidates if s in avail_splits), None)
        if not chosen:
            continue
        ds = load_dataset(repo_id, split=chosen, token=hf_token)
        limit = max_train_samples if target_split == "train" else None
        out[target_split] = export_hf_split_to_records(
            ds,
            source_name="aina_3catparla",
            clips_root=clips_root,
            force_normalized=False,
            max_samples=limit,
        )
    return out


def load_aina_parlament_parla(
    clips_root: Path,
    include_other_quality: bool,
    max_train_samples: int | None,
    hf_token: str | None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Carrega `projecte-aina/parlament_parla_v3` (segments `_short`, que ja tenen < 30s).
    Nota: Les transcripcions de `parlament_parla_v3` estan normalitzades en minúscules sense puntuació,
    per tant s'etiqueten amb `force_normalized=True`.
    """
    repo_id = "projecte-aina/parlament_parla_v3"
    logger.info("Carregant Projecte AINA ParlamentParla v3: %s", repo_id)
    avail_splits = get_dataset_split_names(repo_id, token=hf_token)

    train_splits = ["clean_train_short"]
    if include_other_quality and "other_train_short" in avail_splits:
        train_splits.append("other_train_short")

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for sp in train_splits:
        if sp not in avail_splits:
            continue
        ds = load_dataset(repo_id, split=sp, token=hf_token)
        per_split_limit = (
            max_train_samples // len(train_splits) if max_train_samples is not None else None
        )
        out["train"].extend(
            export_hf_split_to_records(
                ds,
                source_name=f"aina_parlament_{sp}",
                clips_root=clips_root,
                force_normalized=True,
                max_samples=per_split_limit,
            )
        )

    if "clean_dev_short" in avail_splits:
        ds_val = load_dataset(repo_id, split="clean_dev_short", token=hf_token)
        out["val"] = export_hf_split_to_records(
            ds_val,
            source_name="aina_parlament_clean_dev_short",
            clips_root=clips_root,
            force_normalized=True,
            max_samples=2500,
        )

    if "clean_test_short" in avail_splits:
        ds_test = load_dataset(repo_id, split="clean_test_short", token=hf_token)
        out["test"] = export_hf_split_to_records(
            ds_test,
            source_name="aina_parlament_clean_test_short",
            clips_root=clips_root,
            force_normalized=True,
            max_samples=2500,
        )

    return out


def load_extra_understanding_jsonl(jsonl_path: Path, clips_root: Path) -> list[dict[str, Any]]:
    """
    Opcional: afegeix parells de comprensió oral / instruccions parlades en català
    perquè Gemma 4 no només faci ASR, sinó que també contesti o resumeixi àudio directament a Foresight.
    Format esperat per línia: {"audio_path": "...", "prompt": "...", "response": "..."}
    """
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            src_audio = Path(item["audio_path"])
            prompt = clean_catalan_text(item["prompt"])
            response = clean_catalan_text(item.get("response") or item.get("text") or "")
            if not src_audio.is_file() or not prompt or not response:
                continue

            dest_path = make_clip_dest(clips_root, "spoken_qa_ca", f"{src_audio}_{idx}")
            waveform, sr = librosa.load(str(src_audio), sr=TARGET_SR, mono=True)
            duration = save_resampled_flac(waveform, sr, dest_path)
            if duration is None:
                continue

            records.append(
                {
                    "audio_path": str(dest_path.resolve()),
                    "prompt": prompt,
                    "text": response,
                    "duration": duration,
                    "source": "spoken_understanding_ca",
                    "is_normalized": False,
                }
            )
    logger.info("Carregades %d mostres extra de comprensió d'àudio.", len(records))
    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize_split(name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    total_sec = sum(r["duration"] for r in records)
    by_source: dict[str, float] = {}
    for r in records:
        by_source[r["source"]] = by_source.get(r["source"], 0.0) + r["duration"]
    hours_by_source = {k: round(v / 3600.0, 2) for k, v in sorted(by_source.items())}
    summary = {
        "split": name,
        "num_samples": len(records),
        "total_hours": round(total_sec / 3600.0, 2),
        "hours_by_source": hours_by_source,
    }
    logger.info(
        "Split %-5s | %7d mostres | %7.2f hores | fonts: %s",
        name,
        summary["num_samples"],
        summary["total_hours"],
        hours_by_source,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepara dades d'àudio en català (Projecte AINA + Common Voice) per a Gemma 4 12B."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./data/gemma4_ca_audio"),
        help="Directori on es desaran els FLAC a 16kHz i els manifests train/val/test.jsonl.",
    )
    # Common Voice options
    parser.add_argument(
        "--cv-local-dir",
        type=Path,
        default=None,
        help="Ruta local a la carpeta 'ca/' de Common Voice descarregada de Mozilla Data Collective.",
    )
    parser.add_argument(
        "--cv-hf-dataset",
        type=str,
        default="fsicoli/common_voice_22_0",
        help="Repositori Hugging Face per a Common Voice si no es passa --cv-local-dir (posa '' per ometre).",
    )
    parser.add_argument(
        "--cv-hf-config",
        type=str,
        default="ca",
        help="Subconjunt d'idioma del dataset Common Voice a Hugging Face (per defecte: 'ca').",
    )
    # Projecte AINA toggles
    parser.add_argument(
        "--skip-3catparla",
        action="store_true",
        help="Omet la descàrrega de `projecte-aina/3catparla_asr`.",
    )
    parser.add_argument(
        "--skip-parlament",
        action="store_true",
        help="Omet la descàrrega de `projecte-aina/parlament_parla_v3`.",
    )
    parser.add_argument(
        "--parlament-include-other",
        action="store_true",
        help="Inclou també `other_train_short` de ParlamentParla v3 (més hores, qualitat acústica més variable).",
    )
    # Extra understanding data & caps
    parser.add_argument(
        "--extra-understanding-jsonl",
        type=Path,
        default=None,
        help="JSONL opcional amb instruccions/preguntes sobre àudio en català per reforçar comprensió oral.",
    )
    parser.add_argument(
        "--max-train-per-source",
        type=int,
        default=None,
        help="Límit opcional de mostres train per font (útil per fer un smoke test ràpid, ex: 2000).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(16, os.cpu_count() or 4),
        help="Nombre de processos CPU per al re-mostreig local a 16kHz FLAC.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="Token de Hugging Face (o variable d'entorn HF_TOKEN).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clips_root = args.output_dir / "clips"
    clips_root.mkdir(parents=True, exist_ok=True)

    merged: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # 1. Common Voice Català
    if args.cv_local_dir is not None:
        cv_data = process_local_common_voice(
            cv_dir=args.cv_local_dir,
            clips_root=clips_root,
            num_workers=args.num_workers,
            max_train_samples=args.max_train_per_source,
        )
        for k in merged:
            merged[k].extend(cv_data[k])
    elif args.cv_hf_dataset:
        try:
            cv_data = load_hf_common_voice(
                repo_id=args.cv_hf_dataset,
                config_name=args.cv_hf_config,
                clips_root=clips_root,
                max_train_samples=args.max_train_per_source,
                hf_token=args.hf_token,
            )
            for k in merged:
                merged[k].extend(cv_data[k])
        except Exception as exc:
            logger.warning(
                "No s'ha pogut carregar Common Voice des de HF (%s): %s. "
                "Consell: descarrega Common Voice Català de Mozilla Data Collective i passa --cv-local-dir.",
                args.cv_hf_dataset,
                exc,
            )

    # 2. Projecte AINA - 3CatParla ASR (amb majúscules i puntuació)
    if not args.skip_3catparla:
        cat3_data = load_aina_3catparla(
            clips_root=clips_root,
            max_train_samples=args.max_train_per_source,
            hf_token=args.hf_token,
        )
        for k in merged:
            merged[k].extend(cat3_data[k])

    # 3. Projecte AINA - ParlamentParla v3 (segments curts < 30s)
    if not args.skip_parlament:
        parl_data = load_aina_parlament_parla(
            clips_root=clips_root,
            include_other_quality=args.parlament_include_other,
            max_train_samples=args.max_train_per_source,
            hf_token=args.hf_token,
        )
        for k in merged:
            merged[k].extend(parl_data[k])

    # 4. Opcional: Dades extra de comprensió oral / Q&A d'àudio en català
    if args.extra_understanding_jsonl is not None:
        extra_records = load_extra_understanding_jsonl(args.extra_understanding_jsonl, clips_root)
        merged["train"].extend(extra_records)

    if not merged["train"]:
        raise RuntimeError(
            "No s'ha generat cap mostra d'entrenament! Revisa la connexió a HF o --cv-local-dir."
        )

    # Si les fonts activades no tenien split 'val', reservem un 2% de 'train'
    rng = random.Random(args.seed)
    rng.shuffle(merged["train"])
    if not merged["val"] and len(merged["train"]) > 100:
        val_size = min(2000, max(50, int(0.02 * len(merged["train"]))))
        merged["val"] = merged["train"][:val_size]
        merged["train"] = merged["train"][val_size:]

    stats = []
    for split_name in ("train", "val", "test"):
        if merged[split_name]:
            write_jsonl(merged[split_name], args.output_dir / f"{split_name}.jsonl")
            stats.append(summarize_split(split_name, merged[split_name]))

    with (args.output_dir / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    logger.info("Preparació completada! Manifests desats a: %s", args.output_dir.resolve())


if __name__ == "__main__":
    main()
