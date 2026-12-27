#!/usr/bin/env python3
"""
prepare_data.py
---------------
Prepara, filtra i unifica corpus públics de veu en català (Projecte AINA + Mozilla Common Voice)
per fer fine-tuning multimodal d'àudio de Gemma 4 12B (`google/gemma-4-12B-it`).

Corpus públics inclosos per defecte:
1. Mozilla Common Voice Català (`ca`):
   - Des de directori local (`--cv-local-dir`) descarregat de Mozilla Data Collective, O BÉ
   - Des de shards Parquet de Hugging Face (`fsicoli/common_voice_22_0`, subset `ca`), llegits
     shard a shard amb `Dataset.from_parquet` per esquivar `common_voice_22_0.py` a `datasets>=4.0`
     i descartant explícitament els splits `invalidated` i `other`.
2. Projecte AINA — Corpus amb majúscules i puntuació (Parquet natiu a HF):
   - `projecte-aina/LaFrescat` (multidialectal: central, nord-occidental, valencià, balear)
   - `projecte-aina/festcat_trimmed_denoised` (~23 h netejades)
   - `projecte-aina/openslr-slr69-ca-trimmed-denoised` (OpenSLR69 català netejat per AINA)
3. Projecte AINA — Corpus parlamentaris de gran volum:
   - `projecte-aina/parlament_parla_v3` (~1.060 h; segments curts `< 30s`)
   - Opcional (`--include-corts-valencianes`): `projecte-aina/corts_valencianes_asr_a` (~270 h valencià)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import random
import re
import shutil
import tarfile
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("prepare_data")

TARGET_SR = 16_000
MIN_DURATION_SEC = 0.5
MAX_DURATION_SEC = 29.5  # Gemma 4 suporta fins a 30s (750 tokens d'àudio a 25 tok/s)

CASED_ASR_PROMPTS = [
    "Transcriu aquest àudio en català.",
    "Transcriu amb precisió el que es diu en aquest àudio en català, mantenint la puntuació i les majúscules.",
    "Passa a text aquest tall de veu en català.",
    "Escolta l'àudio i escriu exactament el que s'hi diu en català.",
    "Fes la transcripció literal en català d'aquest fragment d'àudio.",
    "Què es diu exactament en aquest àudio? Respon només amb la transcripció en català.",
]

NORMALIZED_ASR_PROMPTS = [
    "Transcriu aquest àudio en català en minúscules i sense signes de puntuació.",
    "Passa a text normalitzat (minúscules, sense puntuació) el que es diu en aquest àudio en català.",
    "Fes la transcripció fonètica-ortogràfica en minúscules i sense puntuació d'aquest tall de veu en català.",
]

TEXT_COLUMN_CANDIDATES = (
    "sentence",
    "transcription",
    "text",
    "transcript",
    "normalized_text",
    "prompt",
)

AINA_CASED_PARQUET_DATASETS = [
    ("projecte-aina/LaFrescat", "aina_lafrescat"),
    ("projecte-aina/festcat_trimmed_denoised", "aina_festcat"),
    ("projecte-aina/openslr-slr69-ca-trimmed-denoised", "aina_openslr69"),
]


def clean_catalan_text(text: str) -> str:
    """Neteja tipogràfica per al català preservant majúscules i puntuació genuïna."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"([lL])[•∙⋅]([lL])", r"\1·\2", text)
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_lowercase_unpunctuated(text: str) -> bool:
    """Detecta si una transcripció està totalment en minúscules i sense puntuació."""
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


def decode_raw_audio_bytes_or_path(
    raw_bytes: bytes | None = None,
    file_path: str | None = None,
) -> tuple[np.ndarray, int] | None:
    """Descodifica àudio des de bytes o ruta sense dependre de `torchcodec`."""
    if raw_bytes:
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            return np.asarray(arr, dtype=np.float32), int(sr)
        except Exception:
            arr, sr = librosa.load(io.BytesIO(raw_bytes), sr=TARGET_SR, mono=True)
            return np.asarray(arr, dtype=np.float32), int(sr)

    if file_path and os.path.isfile(file_path):
        try:
            arr, sr = sf.read(file_path, dtype="float32", always_2d=False)
            return np.asarray(arr, dtype=np.float32), int(sr)
        except Exception:
            arr, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)
            return np.asarray(arr, dtype=np.float32), int(sr)

    return None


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
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[-1]:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=-1)

    if orig_sr != TARGET_SR:
        try:
            arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=TARGET_SR, res_type="soxr_hq")
        except Exception:
            arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=TARGET_SR)

    duration = float(arr.shape[0]) / float(TARGET_SR)
    if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
        return None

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


def make_clip_dest(
    clips_root: Path,
    source: str,
    split_name: str,
    unique_key: str,
    audio_fingerprint: bytes = b"",
) -> Path:
    """
    Construeix una ruta FLAC 100% lliure de col·lisions entre splits (`train`/`val`/`test`)
    combinant font, split, clau/transcripció i empremta binària de l'àudio.
    """
    h = hashlib.sha1()
    h.update(f"{source}:{split_name}:{unique_key}".encode("utf-8", errors="replace"))
    if audio_fingerprint:
        h.update(audio_fingerprint)
    digest = h.hexdigest()
    return clips_root / source / split_name / digest[:2] / f"{digest}.flac"


def _process_local_audio_row(task: tuple[str, str, str, str, str, int, bool]) -> dict[str, Any] | None:
    """Worker paral·lel per a fitxers d'àudio locals (Common Voice o 3CatParla local)."""
    clip_file, raw_text, source, split_name, clips_root_str, seed, force_norm = task
    text = clean_catalan_text(raw_text)
    if len(text) < 2:
        return None

    dest_path = make_clip_dest(Path(clips_root_str), source, split_name, f"{clip_file}:{text}")
    try:
        if dest_path.exists():
            info = sf.info(str(dest_path))
            duration = round(float(info.duration), 3)
            if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
                return None
        else:
            decoded = decode_raw_audio_bytes_or_path(file_path=clip_file)
            if decoded is None:
                return None
            waveform, sr = decoded
            duration = save_resampled_flac(waveform, sr, dest_path)
            if duration is None:
                return None
    except Exception:
        return None

    rng = random.Random(seed)
    prompt, is_norm = choose_prompt(text, rng, force_normalized=force_norm)
    return {
        "audio_path": str(dest_path.resolve()),
        "prompt": prompt,
        "text": text,
        "duration": duration,
        "source": source,
        "is_normalized": is_norm,
    }


def process_local_tsv_corpus(
    corpus_dir: Path,
    source_name: str,
    clips_root: Path,
    num_workers: int,
    max_train_samples: int | None,
    use_validated_overflow: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Llegeix un directori local amb format Common Voice / TSV (`train.tsv`, `dev.tsv`, `test.tsv` + `clips/`)."""
    clips_dir = corpus_dir / "clips"
    if not clips_dir.is_dir():
        clips_dir = corpus_dir

    def read_tsv(tsv_path: Path) -> list[tuple[str, str]]:
        if not tsv_path.is_file():
            return []
        rows: list[tuple[str, str]] = []
        with tsv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                path_val = (row.get("path") or row.get("segment_path") or row.get("audio_path") or "").strip()
                sent_val = (
                    row.get("sentence") or row.get("text") or row.get("transcription") or ""
                ).strip()
                if path_val and sent_val:
                    rows.append((path_val, sent_val))
        return rows

    dev_rows = read_tsv(corpus_dir / "dev.tsv") or read_tsv(corpus_dir / "validation.tsv")
    test_rows = read_tsv(corpus_dir / "test.tsv")
    train_rows = read_tsv(corpus_dir / "train.tsv")

    heldout_clips = {p for p, _ in dev_rows} | {p for p, _ in test_rows}
    if use_validated_overflow and (corpus_dir / "validated.tsv").is_file():
        existing_train = {p for p, _ in train_rows}
        validated_rows = read_tsv(corpus_dir / "validated.tsv")
        extra = [
            (p, s)
            for p, s in validated_rows
            if p not in heldout_clips and p not in existing_train
        ]
        logger.info(
            "%s local: %d mostres a train.tsv + %d mostres validades addicionals.",
            source_name,
            len(train_rows),
            len(extra),
        )
        train_rows.extend(extra)

    if max_train_samples and len(train_rows) > max_train_samples:
        rng = random.Random(42)
        rng.shuffle(train_rows)
        train_rows = train_rows[:max_train_samples]

    results: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for split_name, rows in (("train", train_rows), ("val", dev_rows), ("test", test_rows)):
        if not rows:
            continue
        tasks = [
            (
                str((clips_dir / rel_path) if not os.path.isabs(rel_path) else Path(rel_path)),
                sentence,
                source_name,
                split_name,
                str(clips_root),
                idx,
                False,
            )
            for idx, (rel_path, sentence) in enumerate(rows)
        ]
        logger.info("Processant %s [%s]: %d clips...", source_name, split_name, len(tasks))
        kept: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=max(1, num_workers)) as pool:
            for item in tqdm(
                pool.map(_process_local_audio_row, tasks, chunksize=64),
                total=len(tasks),
                desc=f"{source_name} ({split_name})",
            ):
                if item is not None:
                    kept.append(item)
        results[split_name] = kept

    return results


def export_hf_split_to_records(
    ds: Dataset,
    source_name: str,
    split_name: str,
    clips_root: Path,
    force_normalized: bool = False,
    max_samples: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Converteix un split de Hugging Face `datasets` a FLAC 16kHz + registres JSONL.
    Inclou `split_name`, transcripció i empremta binària de l'àudio al hash del fitxer per
    garantir zero col·lisions fins i tot quan `audio['path']` és `None` (com a FestCat Parquet).
    """
    text_col = pick_text_column(ds.column_names)
    if "audio" not in ds.column_names:
        raise ValueError(f"El dataset {source_name} no conté columna 'audio': {ds.column_names}")

    if max_samples is not None and len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception:
        pass

    records: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for idx, example in enumerate(tqdm(ds, total=len(ds), desc=f"{source_name} [{split_name}]")):
        if max_samples is not None and len(records) >= max_samples:
            break

        raw_text = example.get(text_col, "")
        text = clean_catalan_text(str(raw_text))
        if len(text) < 2:
            continue

        audio_obj = example.get("audio")
        if not audio_obj or not isinstance(audio_obj, dict):
            continue

        raw_bytes: bytes | None = audio_obj.get("bytes")
        audio_path_field: str | None = audio_obj.get("path")
        if raw_bytes:
            # Empremta ràpida sobre inici, mig i final dels bytes comprimits
            mid = len(raw_bytes) // 2
            fingerprint = raw_bytes[:512] + raw_bytes[max(0, mid - 256) : mid + 256] + raw_bytes[-512:]
        elif "array" in audio_obj and audio_obj["array"] is not None:
            arr_preview = np.asarray(audio_obj["array"], dtype=np.float32)
            fingerprint = arr_preview[:: max(1, arr_preview.size // 256)].tobytes()
        else:
            fingerprint = b""

        unique_id = (
            f"{example.get('identifier') or example.get('segment_path') or example.get('path') or audio_path_field or idx}"
            f":{idx}:{text}"
        )
        dest_path = make_clip_dest(clips_root, source_name, split_name, unique_id, fingerprint)

        try:
            if dest_path.exists():
                info = sf.info(str(dest_path))
                duration = round(float(info.duration), 3)
                if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
                    continue
            else:
                if "array" in audio_obj and audio_obj["array"] is not None:
                    waveform = np.asarray(audio_obj["array"], dtype=np.float32)
                    sr = int(audio_obj.get("sampling_rate", TARGET_SR))
                else:
                    decoded = decode_raw_audio_bytes_or_path(
                        raw_bytes=raw_bytes,
                        file_path=audio_path_field,
                    )
                    if decoded is None:
                        continue
                    waveform, sr = decoded

                duration = save_resampled_flac(waveform, sr, dest_path)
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


def load_hf_parquet_shards_direct(
    repo_id: str,
    source_name: str,
    clips_root: Path,
    config_subdir: str | None = None,
    force_normalized: bool = False,
    max_train_samples: int | None = None,
    hf_token: str | None = None,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """
    Carrega shards `.parquet` directament via `HfApi` + `Dataset.from_parquet`.
    Imprescindible per a repos com `fsicoli/common_voice_22_0` a `datasets>=4.0` (que tenen
    un `.py` antic a l'arrel però els fitxers `ca/train-*.parquet` ja convertits a `main`).
    A més, descarta explícitament splits `invalidated` i `other`, i atura la descàrrega de shards
    tan bon punt s'assoleix `max_train_samples`!
    """
    api = HfApi(token=hf_token)
    chosen_rev = "main"
    parquet_files: list[str] = []

    for rev in ("main", "refs/convert/parquet"):
        try:
            all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=rev)
        except Exception:
            continue
        candidates = [f for f in all_files if f.endswith(".parquet")]
        if config_subdir:
            prefix = f"{config_subdir.strip('/')}/"
            sub_matches = [
                f for f in candidates if f.startswith(prefix) or f"/{prefix}" in f
            ]
            if sub_matches:
                candidates = sub_matches
        if candidates:
            chosen_rev = rev
            parquet_files = sorted(candidates)
            break

    if not parquet_files:
        raise FileNotFoundError(
            f"No s'han trobat fitxers .parquet per a {repo_id} (config={config_subdir})"
        )

    train_shards: list[str] = []
    val_shards: list[str] = []
    test_shards: list[str] = []

    for pf in parquet_files:
        bname = os.path.basename(pf).lower()
        # Ignorem explícitament enregistraments rebutjats (`invalidated`) o sense validar (`other`)
        if bname.startswith(("invalidated", "other")):
            continue
        if bname.startswith("train") or "/train/" in pf.lower():
            train_shards.append(pf)
        elif bname.startswith(("validation", "dev", "valid")) or any(
            x in pf.lower() for x in ("/validation/", "/dev/")
        ):
            val_shards.append(pf)
        elif bname.startswith("test") or "/test/" in pf.lower():
            test_shards.append(pf)

    logger.info(
        "%s (%s, rev=%s): detectats %d shards train, %d val, %d test.",
        repo_id,
        config_subdir or "default",
        chosen_rev,
        len(train_shards),
        len(val_shards),
        len(test_shards),
    )

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # Barregem determinísticament l'ordre dels shards train per mostrejar parlants diversos si hi ha límit
    rng = random.Random(seed)
    shuffled_train = list(train_shards)
    rng.shuffle(shuffled_train)

    def collect_from_shards(shards: list[str], split_name: str, cap: int | None) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for shard_idx, rel_parquet in enumerate(shards):
            if cap is not None and len(collected) >= cap:
                break
            local_pq = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=rel_parquet,
                revision=chosen_rev,
                token=hf_token,
            )
            shard_ds = Dataset.from_parquet(str(local_pq))
            remaining = (cap - len(collected)) if cap is not None else None
            recs = export_hf_split_to_records(
                shard_ds,
                source_name=source_name,
                split_name=split_name,
                clips_root=clips_root,
                force_normalized=force_normalized,
                max_samples=remaining,
                seed=seed + shard_idx,
            )
            collected.extend(recs)
        return collected

    val_test_cap = min(2500, max_train_samples) if max_train_samples else 2500
    out["train"] = collect_from_shards(shuffled_train, "train", max_train_samples)
    out["val"] = collect_from_shards(val_shards, "val", val_test_cap)
    out["test"] = collect_from_shards(test_shards, "test", val_test_cap)
    return out


def load_hf_parquet_dataset_safe(
    repo_id: str,
    source_name: str,
    clips_root: Path,
    config_name: str | None = None,
    force_normalized: bool = False,
    max_train_samples: int | None = None,
    hf_token: str | None = None,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """
    Carrega un dataset Parquet de Hugging Face. Si `load_dataset` falla perquè el repo conserva un
    script `.py` antic (com `fsicoli/common_voice_22_0` a `datasets>=4.0`), fa fallback automàtic
    a la lectura directa dels shards `.parquet`!
    """
    logger.info("Carregant dataset HF: %s%s", repo_id, f" ({config_name})" if config_name else "")
    try:
        ds_dict = load_dataset(repo_id, config_name, token=hf_token)
    except Exception as exc:
        logger.info(
            "load_dataset estàndard ha fallat per a %s (%s); carregant shards .parquet directament...",
            repo_id,
            exc,
        )
        return load_hf_parquet_shards_direct(
            repo_id=repo_id,
            source_name=source_name,
            clips_root=clips_root,
            config_subdir=config_name,
            force_normalized=force_normalized,
            max_train_samples=max_train_samples,
            hf_token=hf_token,
            seed=seed,
        )

    if isinstance(ds_dict, Dataset):
        ds_dict = DatasetDict({"train": ds_dict})

    avail = list(ds_dict.keys())
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    val_key = next((s for s in ("validation", "dev", "valid") if s in avail), None)
    test_key = next((s for s in ("test", "eval") if s in avail), None)
    train_key = "train" if "train" in avail else (avail[0] if avail else None)

    if train_key:
        train_ds = ds_dict[train_key]
        if val_key is None and test_key is None and len(train_ds) >= 200:
            train_ds = train_ds.shuffle(seed=seed)
            holdout = min(250, max(30, int(0.03 * len(train_ds))))
            ds_val_sub = train_ds.select(range(holdout))
            ds_test_sub = train_ds.select(range(holdout, 2 * holdout))
            ds_train_sub = train_ds.select(range(2 * holdout, len(train_ds)))
            out["val"] = export_hf_split_to_records(
                ds_val_sub,
                source_name,
                "val",
                clips_root,
                force_normalized=force_normalized,
                seed=seed,
            )
            out["test"] = export_hf_split_to_records(
                ds_test_sub,
                source_name,
                "test",
                clips_root,
                force_normalized=force_normalized,
                seed=seed + 1,
            )
            out["train"] = export_hf_split_to_records(
                ds_train_sub,
                source_name,
                "train",
                clips_root,
                force_normalized=force_normalized,
                max_samples=max_train_samples,
                seed=seed + 2,
            )
            return out

        out["train"] = export_hf_split_to_records(
            train_ds,
            source_name,
            "train",
            clips_root,
            force_normalized=force_normalized,
            max_samples=max_train_samples,
            seed=seed,
        )

    val_cap = min(2500, max_train_samples) if max_train_samples else 2500
    if val_key:
        out["val"] = export_hf_split_to_records(
            ds_dict[val_key],
            source_name,
            "val",
            clips_root,
            force_normalized=force_normalized,
            max_samples=val_cap,
            seed=seed + 1,
        )
    if test_key:
        out["test"] = export_hf_split_to_records(
            ds_dict[test_key],
            source_name,
            "test",
            clips_root,
            force_normalized=force_normalized,
            max_samples=val_cap,
            seed=seed + 2,
        )

    return out


def _parse_aina_metadata_table(local_table_path: Path) -> tuple[dict[str, str], int]:
    """
    Llegeix un fitxer `.tsv` o `.csv` de ParlamentParla v3 / Corts Valencianes i indexa
    TOTS els camps de ruta i identificador (`segment_path`, `path`, `audio_path`, `wav`, `identifier`),
    tant per ruta completa com per `basename` i `stem`.
    """
    first_line = local_table_path.read_text(encoding="utf-8", errors="replace")[:2048].splitlines()[0]
    delimiter = "\t" if "\t" in first_line else ","

    mapping: dict[str, str] = {}
    num_rows = 0
    path_priority = ("segment_path", "path", "audio_path", "wav", "file", "identifier")
    text_priority = ("text", "sentence", "transcription", "transcript")

    with local_table_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            return mapping, 0

        key_cols = [c for c in path_priority if c in reader.fieldnames]
        if not key_cols:
            key_cols = [reader.fieldnames[0]]

        text_col = next((c for c in text_priority if c in reader.fieldnames), reader.fieldnames[-1])

        for row in reader:
            raw_t = (row.get(text_col) or "").strip()
            if not raw_t:
                continue
            added = False
            for kc in key_cols:
                raw_p = (row.get(kc) or "").strip()
                if not raw_p:
                    continue
                added = True
                base = os.path.basename(raw_p)
                stem = os.path.splitext(base)[0]
                mapping[raw_p] = raw_t
                mapping[base] = raw_t
                mapping[stem] = raw_t
            if added:
                num_rows += 1

    return mapping, num_rows


def _load_aina_tar_repo_split_direct(
    repo_id: str,
    split_keyword: str,
    target_split_name: str,
    source_name: str,
    clips_root: Path,
    force_normalized: bool,
    max_samples: int | None,
    hf_token: str | None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Carregador directe per a repositoris de Projecte AINA amb estructura `.csv`/`.tsv` + `.tar.gz`
    (`projecte-aina/parlament_parla_v3` i `projecte-aina/corts_valencianes_asr_a`).
    """
    api = HfApi(token=hf_token)
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")

    required_tokens = [tok for tok in split_keyword.lower().split("_") if tok]
    meta_candidates = [
        f
        for f in repo_files
        if f.lower().endswith((".csv", ".tsv"))
        and all(tok in os.path.basename(f).lower() for tok in required_tokens)
    ]
    tar_candidates = sorted(
        f
        for f in repo_files
        if f.lower().endswith((".tar.gz", ".tgz", ".tar"))
        and all(tok in f.lower() for tok in required_tokens)
    )

    if not meta_candidates or not tar_candidates:
        logger.warning(
            "No s'han trobat fitxers CSV/TSV (%d) o TAR (%d) per a '%s' dins %s.",
            len(meta_candidates),
            len(tar_candidates),
            split_keyword,
            repo_id,
        )
        return []

    transcript_map: dict[str, str] = {}
    total_meta_rows = 0
    for meta_rel in meta_candidates:
        local_meta = Path(
            hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=meta_rel, token=hf_token)
        )
        sub_map, n_rows = _parse_aina_metadata_table(local_meta)
        transcript_map.update(sub_map)
        total_meta_rows += n_rows

    logger.info(
        "%s [%s]: %d files de metadades indexades (%d claus); processant %d arxius tar...",
        repo_id,
        split_keyword,
        total_meta_rows,
        len(transcript_map),
        len(tar_candidates),
    )

    records: list[dict[str, Any]] = []
    unmatched_examples: list[str] = []
    rng = random.Random(seed)
    audio_exts = (".wav", ".flac", ".mp3", ".ogg")

    for tar_rel in tar_candidates:
        if max_samples is not None and len(records) >= max_samples:
            break

        local_tar = Path(
            hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=tar_rel, token=hf_token)
        )
        mode = "r:gz" if tar_rel.endswith((".tar.gz", ".tgz")) else "r:*"
        with tarfile.open(local_tar, mode) as tf:
            for member in tf:
                if max_samples is not None and len(records) >= max_samples:
                    break
                if not member.isfile() or not member.name.lower().endswith(audio_exts):
                    continue

                norm_member = member.name.lstrip("./")
                base = os.path.basename(norm_member)
                stem = os.path.splitext(base)[0]
                raw_text = (
                    transcript_map.get(norm_member)
                    or transcript_map.get(member.name)
                    or transcript_map.get(base)
                    or transcript_map.get(stem)
                )
                if not raw_text:
                    if len(unmatched_examples) < 3:
                        unmatched_examples.append(member.name)
                    continue

                text = clean_catalan_text(raw_text)
                if len(text) < 2:
                    continue

                dest_path = make_clip_dest(
                    clips_root,
                    source_name,
                    target_split_name,
                    f"{tar_rel}:{norm_member}:{text}",
                )
                try:
                    if dest_path.exists():
                        info = sf.info(str(dest_path))
                        duration = round(float(info.duration), 3)
                        if duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC:
                            continue
                    else:
                        extracted = tf.extractfile(member)
                        if extracted is None:
                            continue
                        raw_bytes = extracted.read()
                        decoded = decode_raw_audio_bytes_or_path(raw_bytes=raw_bytes)
                        if decoded is None:
                            continue
                        waveform, sr = decoded
                        duration = save_resampled_flac(waveform, sr, dest_path)
                        if duration is None:
                            continue
                except Exception:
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

    if not records and unmatched_examples:
        logger.warning(
            "%s [%s]: 0 coincidències als tar! Exemples de rutes dins el tar: %s",
            repo_id,
            split_keyword,
            unmatched_examples,
        )
    else:
        logger.info("%s [%s]: %d clips vàlids extrets.", repo_id, split_keyword, len(records))
    return records


def load_aina_tar_corpus(
    repo_id: str,
    prefix_label: str,
    train_splits: list[str],
    val_split: str,
    test_split: str,
    clips_root: Path,
    force_normalized: bool,
    max_train_samples: int | None,
    hf_token: str | None,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for sp in train_splits:
        per_split_limit = (
            max_train_samples // len(train_splits) if max_train_samples is not None else None
        )
        out["train"].extend(
            _load_aina_tar_repo_split_direct(
                repo_id=repo_id,
                split_keyword=sp,
                target_split_name="train",
                source_name=f"{prefix_label}_{sp}",
                clips_root=clips_root,
                force_normalized=force_normalized,
                max_samples=per_split_limit,
                hf_token=hf_token,
            )
        )

    val_cap = min(2500, max_train_samples) if max_train_samples else 2500
    out["val"] = _load_aina_tar_repo_split_direct(
        repo_id=repo_id,
        split_keyword=val_split,
        target_split_name="val",
        source_name=f"{prefix_label}_{val_split}",
        clips_root=clips_root,
        force_normalized=force_normalized,
        max_samples=val_cap,
        hf_token=hf_token,
    )
    out["test"] = _load_aina_tar_repo_split_direct(
        repo_id=repo_id,
        split_keyword=test_split,
        target_split_name="test",
        source_name=f"{prefix_label}_{test_split}",
        clips_root=clips_root,
        force_normalized=force_normalized,
        max_samples=val_cap,
        hf_token=hf_token,
    )
    return out


def load_extra_understanding_jsonl(jsonl_path: Path, clips_root: Path) -> list[dict[str, Any]]:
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

            dest_path = make_clip_dest(
                clips_root, "spoken_qa_ca", "train", f"{src_audio}:{idx}:{response}"
            )
            decoded = decode_raw_audio_bytes_or_path(file_path=str(src_audio))
            if decoded is None:
                continue
            waveform, sr = decoded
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
    counts_by_source: dict[str, int] = {}
    for r in records:
        src = r["source"]
        by_source[src] = by_source.get(src, 0.0) + r["duration"]
        counts_by_source[src] = counts_by_source.get(src, 0) + 1
    hours_by_source = {k: round(v / 3600.0, 2) for k, v in sorted(by_source.items())}
    summary = {
        "split": name,
        "num_samples": len(records),
        "total_hours": round(total_sec / 3600.0, 2),
        "counts_by_source": dict(sorted(counts_by_source.items())),
        "hours_by_source": hours_by_source,
    }
    logger.info(
        "Split %-5s | %7d mostres | %7.2f hores | mostres/font: %s",
        name,
        summary["num_samples"],
        summary["total_hours"],
        summary["counts_by_source"],
    )
    return summary


def merge_into(target: dict[str, list[dict[str, Any]]], addition: dict[str, list[dict[str, Any]]]) -> None:
    for k in ("train", "val", "test"):
        target[k].extend(addition.get(k, []))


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
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Esborra el directori --output-dir previ abans de començar (recomanat si regeneres les dades).",
    )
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
        help="Repositori Hugging Face Parquet per a Common Voice si no es passa --cv-local-dir ('' per ometre).",
    )
    parser.add_argument(
        "--cv-hf-config",
        type=str,
        default="ca",
        help="Configuració d'idioma del dataset Common Voice a Hugging Face (per defecte: 'ca').",
    )
    parser.add_argument(
        "--skip-aina-cased",
        action="store_true",
        help="Omet els corpus Parquet d'AINA amb puntuació (LaFrescat, FestCat, OpenSLR69).",
    )
    parser.add_argument(
        "--skip-parlament",
        action="store_true",
        help="Omet `projecte-aina/parlament_parla_v3`.",
    )
    parser.add_argument(
        "--parlament-include-other",
        action="store_true",
        help="Inclou també `other_train_short` de ParlamentParla v3.",
    )
    parser.add_argument(
        "--include-corts-valencianes",
        action="store_true",
        help="Inclou també `projecte-aina/corts_valencianes_asr_a` (~270h de valencià parlamentari).",
    )
    parser.add_argument(
        "--try-3catparla",
        action="store_true",
        help="Intenta descarregar `projecte-aina/3catparla_asr` (només si el teu HF_TOKEN hi té accés).",
    )
    parser.add_argument(
        "--local-3catparla-dir",
        type=Path,
        default=None,
        help="Ruta local opcional a 3CatParla si el tens descarregat en format TSV + clips.",
    )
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
        help=(
            "Límit opcional de mostres train per font (ex: 100000 per entrenar ~350h variades en ~3h a 8xH100, "
            "o omet-lo per descarregar les +2.000h completes)."
        ),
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
    if args.clean_output and args.output_dir.exists():
        logger.info("Esborrant directori previ %s (--clean-output)...", args.output_dir)
        shutil.rmtree(args.output_dir)

    clips_root = args.output_dir / "clips"
    clips_root.mkdir(parents=True, exist_ok=True)

    merged: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # 1. Mozilla Common Voice Català
    if args.cv_local_dir is not None:
        cv_data = process_local_tsv_corpus(
            corpus_dir=args.cv_local_dir,
            source_name="common_voice_ca",
            clips_root=clips_root,
            num_workers=args.num_workers,
            max_train_samples=args.max_train_per_source,
        )
        merge_into(merged, cv_data)
    elif args.cv_hf_dataset:
        try:
            cv_data = load_hf_parquet_dataset_safe(
                repo_id=args.cv_hf_dataset,
                config_name=args.cv_hf_config,
                source_name="common_voice_ca",
                clips_root=clips_root,
                force_normalized=False,
                max_train_samples=args.max_train_per_source,
                hf_token=args.hf_token,
                seed=args.seed,
            )
            merge_into(merged, cv_data)
        except Exception as exc:
            logger.warning(
                "No s'ha pogut carregar Common Voice des de HF (%s): %s. "
                "Pots passar una còpia local amb --cv-local-dir.",
                args.cv_hf_dataset,
                exc,
            )

    # 2. Projecte AINA — Corpus públics Parquet amb majúscules, puntuació i varietat dialectal
    if not args.skip_aina_cased:
        for repo_id, src_label in AINA_CASED_PARQUET_DATASETS:
            try:
                ds_records = load_hf_parquet_dataset_safe(
                    repo_id=repo_id,
                    source_name=src_label,
                    clips_root=clips_root,
                    force_normalized=False,
                    max_train_samples=args.max_train_per_source,
                    hf_token=args.hf_token,
                    seed=args.seed,
                )
                merge_into(merged, ds_records)
            except Exception as exc:
                logger.warning("S'omet %s per error d'accés/format: %s", repo_id, exc)

    # 3. Opcional: 3CatParla
    if args.local_3catparla_dir is not None:
        cat3_local = process_local_tsv_corpus(
            corpus_dir=args.local_3catparla_dir,
            source_name="aina_3catparla",
            clips_root=clips_root,
            num_workers=args.num_workers,
            max_train_samples=args.max_train_per_source,
            use_validated_overflow=False,
        )
        merge_into(merged, cat3_local)
    elif args.try_3catparla:
        try:
            cat3_hf = load_hf_parquet_dataset_safe(
                repo_id="projecte-aina/3catparla_asr",
                source_name="aina_3catparla",
                clips_root=clips_root,
                force_normalized=False,
                max_train_samples=args.max_train_per_source,
                hf_token=args.hf_token,
                seed=args.seed,
            )
            merge_into(merged, cat3_hf)
        except Exception as exc:
            logger.warning(
                "projecte-aina/3catparla_asr no és accessible públicament (%s). Continuant...",
                exc,
            )

    # 4. Projecte AINA — ParlamentParla v3 (~1.060 h)
    if not args.skip_parlament:
        try:
            parl_train_splits = ["clean_train_short"]
            if args.parlament_include_other:
                parl_train_splits.append("other_train_short")
            parl_data = load_aina_tar_corpus(
                repo_id="projecte-aina/parlament_parla_v3",
                prefix_label="aina_parlament",
                train_splits=parl_train_splits,
                val_split="clean_dev_short",
                test_split="clean_test_short",
                clips_root=clips_root,
                force_normalized=True,
                max_train_samples=args.max_train_per_source,
                hf_token=args.hf_token,
            )
            merge_into(merged, parl_data)
        except Exception as exc:
            logger.warning("Error carregant projecte-aina/parlament_parla_v3: %s", exc)

    # 5. Opcional: Projecte AINA — Corts Valencianes ASR (~270 h de valencià)
    if args.include_corts_valencianes:
        try:
            corts_data = load_aina_tar_corpus(
                repo_id="projecte-aina/corts_valencianes_asr_a",
                prefix_label="aina_corts_val",
                train_splits=["clean_train_corts_short"],
                val_split="clean_dev_corts_short",
                test_split="clean_test_corts_short",
                clips_root=clips_root,
                force_normalized=True,
                max_train_samples=args.max_train_per_source,
                hf_token=args.hf_token,
            )
            merge_into(merged, corts_data)
        except Exception as exc:
            logger.warning("Error carregant projecte-aina/corts_valencianes_asr_a: %s", exc)

    # 6. Opcional: Dades extra de comprensió oral / Q&A d'àudio en català
    if args.extra_understanding_jsonl is not None:
        extra_records = load_extra_understanding_jsonl(args.extra_understanding_jsonl, clips_root)
        merged["train"].extend(extra_records)

    if not merged["train"]:
        raise RuntimeError(
            "No s'ha generat cap mostra d'entrenament! Revisa la connexió a HF o --cv-local-dir."
        )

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
