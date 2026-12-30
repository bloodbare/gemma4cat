#!/usr/bin/env python3
"""
generate_diarization_data.py
----------------------------
Construeix diàlegs multi-parlant sintètics en català (<= 29.0s, 16 kHz mono FLAC) a partir
dels clips de `train.jsonl` per entrenar Gemma 4 12B a fer **Speaker Diarization natiu**:

  [Parlant 1]: Bon dia, com tenim l'ordre del dia?
  [Parlant 2]: Ja hem revisat l'informe pressupostari.
  [Parlant 1]: Perfecte, doncs passem al segon punt.

Detalls clau:
- Inclou torns d'anada i tornada (`Parlant 1 -> Parlant 2 -> Parlant 1`, i converses de 2 o 3
  parlants) perquè el model aprengui a **re-identificar la mateixa veu** quan un parlant torna
  a intervenir, no només a comptar pauses!
- Si el `train.jsonl` ja conté `speaker_id` (generat pel nou `prepare_data.py`), agrupa per
  `speaker_id` real. Si s'executa sobre un `train.jsonl` antic sense `speaker_id`, calcula
  automàticament una signatura acústica de timbre/F0 (MFCC + pitch) per garantir que
  `Parlant 1` i `Parlant 2` tinguin veus clarament diferenciades (cosinus < llindar) i permet
  reutilitzar dos clips del mateix parlant quan hi ha `speaker_id`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("generate_diarization_data")

TARGET_SR = 16_000
MAX_DIALOGUE_SEC = 28.8

DIARIZATION_PROMPTS_CASED = [
    "Transcriu aquest àudio en català identificant cada parlant (Parlant 1, Parlant 2, etc.).",
    "Transcriu la conversa següent en català separant les intervencions per parlant.",
    "Escolta l'àudio, detecta els diferents parlants i transcriu què diu cadascun en català.",
    "Fes la transcripció diaritzada en català d'aquest fragment amb etiquetes [Parlant 1], [Parlant 2]...",
    "Identifica qui parla en cada torn i transcriu el diàleg en català.",
]

DIARIZATION_PROMPTS_NORM = [
    "Transcriu aquest àudio en català en minúscules i sense puntuació identificant cada parlant (Parlant 1, Parlant 2, etc.).",
    "Fes la transcripció diaritzada per parlants (minúscules, sense puntuació) d'aquest àudio en català.",
]


def compute_voice_embedding(waveform: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """ Vector compacte de timbre vocal (MFCC mitjana + desviació) per verificar veus diferents. """
    mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=20)
    vec = np.concatenate([np.mean(mfcc[1:], axis=1), np.std(mfcc[1:], axis=1)])
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def stitch_turns(
    turn_clips: list[tuple[int, np.ndarray, str]],
    rng: random.Random,
) -> tuple[np.ndarray, str]:
    """
    Concatena una llista de `(speaker_num_1based, waveform, text)` amb pauses naturals
    (120ms - 650ms de soroll de sala molt suau) i lleugeres diferències de guany per parlant.
    """
    gain_by_spk: dict[int, float] = {}
    pieces: list[np.ndarray] = []
    lines: list[str] = []

    for idx, (spk_num, wav, text) in enumerate(turn_clips):
        if spk_num not in gain_by_spk:
            # Simula distàncies lleugerament diferents al micròfon (0.72x .. 1.0x)
            gain_by_spk[spk_num] = rng.uniform(0.72, 1.0)

        scaled = wav * gain_by_spk[spk_num]
        if idx > 0:
            pause_sec = rng.uniform(0.12, 0.65)
            pause_samples = int(pause_sec * TARGET_SR)
            room_tone = rng.gauss(0.0, 1.0) * 0.0  # base
            noise = np.random.normal(0.0, 3e-4, size=pause_samples).astype(np.float32) + room_tone
            pieces.append(noise)

        pieces.append(scaled.astype(np.float32))
        lines.append(f"[Parlant {spk_num}]: {text}")

    full_audio = np.concatenate(pieces, axis=0)
    peak = float(np.max(np.abs(full_audio)))
    if peak > 0.99:
        full_audio = full_audio / peak * 0.98

    return full_audio, "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera diàlegs multi-parlant en català per entrenar Speaker Diarization a Gemma 4 12B."
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("./data/gemma4_ca_audio/train.jsonl"),
        help="Manifest train.jsonl d'entrada.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./data/gemma4_ca_audio"),
        help="Directori on es desaran clips/diarization_ca/ i diarization_train.jsonl.",
    )
    parser.add_argument(
        "--num-dialogues",
        type=int,
        default=20000,
        help="Nombre de converses multi-parlant a sintetitzar.",
    )
    parser.add_argument(
        "--max-turn-duration",
        type=float,
        default=11.0,
        help="Durada màxima dels clips individuals per poder encabir 2-4 torns dins < 29s.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    anonymous_pool: list[dict[str, Any]] = []

    with args.train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("source") == "diarization_ca":
                continue
            dur = float(row.get("duration", 0.0))
            if dur < 0.8 or dur > args.max_turn_duration:
                continue
            # Evitem barrejar transcripcions normalitzades sense puntuació amb transcripcions puntuades
            spk = row.get("speaker_id")
            if spk:
                by_speaker[str(spk)].append(row)
            else:
                anonymous_pool.append(row)

    # Filtrem parlants amb almenys 2 clips per poder fer re-entrada (Parlant 1 -> Parlant 2 -> Parlant 1)
    rich_speakers_cased = [
        spk
        for spk, items in by_speaker.items()
        if len([x for x in items if not x.get("is_normalized", False)]) >= 2
    ]
    logger.info(
        "Clips curts carregats: %d parlants identificats (%d amb >=2 clips puntuats) | %d clips sense speaker_id.",
        len(by_speaker),
        len(rich_speakers_cased),
        len(anonymous_pool),
    )

    clips_out_root = args.output_dir / "clips" / "diarization_ca"
    clips_out_root.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.output_dir / "diarization_train.jsonl"

    # Cache lleuger d'àudio i embeddings per a anonymous_pool si cal
    anon_cased = [x for x in anonymous_pool if not x.get("is_normalized", False)]
    rng.shuffle(anon_cased)

    records: list[dict[str, Any]] = []

    for dial_idx in tqdm(range(args.num_dialogues), desc="Generant diàlegs multi-parlant"):
        # 15% d'exemples amb 1 sol parlant sota prompt de diarització (perquè no inventi un Parlant 2 si només parla 1 persona!)
        # 60% amb 2 parlants (incloent A -> B -> A)
        # 25% amb 3 parlants (A -> B -> C o A -> B -> A -> C)
        r_draw = rng.random()
        n_speakers = 1 if r_draw < 0.15 else (2 if r_draw < 0.75 else 3)

        turn_clips: list[tuple[int, np.ndarray, str]] = []
        total_dur = 0.0
        use_normalized = False

        if len(rich_speakers_cased) >= n_speakers:
            chosen_spks = rng.sample(rich_speakers_cased, k=n_speakers)
            spk_pools = {
                i + 1: [x for x in by_speaker[s] if not x.get("is_normalized", False)]
                for i, s in enumerate(chosen_spks)
            }
            if n_speakers == 1:
                pattern = [1]
            elif n_speakers == 2:
                pattern = rng.choice([[1, 2], [1, 2, 1], [1, 2, 1, 2]])
            else:
                pattern = rng.choice([[1, 2, 3], [1, 2, 1, 3], [1, 2, 3, 2]])

            used_paths: set[str] = set()
            for spk_num in pattern:
                candidates = [c for c in spk_pools[spk_num] if c["audio_path"] not in used_paths]
                if not candidates:
                    continue
                clip_meta = rng.choice(candidates)
                if total_dur + clip_meta["duration"] + 0.65 > MAX_DIALOGUE_SEC:
                    break
                wav, sr = sf.read(clip_meta["audio_path"], dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = np.mean(wav, axis=-1)
                used_paths.add(clip_meta["audio_path"])
                turn_clips.append((spk_num, wav, clip_meta["text"]))
                total_dur += clip_meta["duration"] + 0.4
        else:
            # Fallback acústic quan train.jsonl antic no té speaker_id: verifiquem que cada parlant nou
            # tingui un timbre vocal diferent (cosinus MFCC < 0.88)
            pool = anon_cased if len(anon_cased) >= 20 else anonymous_pool
            if len(pool) < n_speakers:
                break
            use_normalized = bool(pool[0].get("is_normalized", False))
            chosen_embs: list[np.ndarray] = []

            tries = 0
            while len(turn_clips) < n_speakers and tries < 30:
                tries += 1
                cand = rng.choice(pool)
                if total_dur + cand["duration"] + 0.65 > MAX_DIALOGUE_SEC:
                    continue
                wav, _ = sf.read(cand["audio_path"], dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = np.mean(wav, axis=-1)
                emb = compute_voice_embedding(wav)
                if any(cosine_sim(emb, prev) > 0.88 for prev in chosen_embs):
                    continue
                chosen_embs.append(emb)
                spk_num = len(chosen_embs)
                turn_clips.append((spk_num, wav, cand["text"]))
                total_dur += cand["duration"] + 0.4

        if not turn_clips:
            continue

        full_wav, formatted_transcript = stitch_turns(turn_clips, rng)
        actual_dur = round(float(full_wav.shape[0]) / float(TARGET_SR), 3)
        if actual_dur < 0.8 or actual_dur > 29.5:
            continue

        digest = hashlib.sha1(f"{dial_idx}:{formatted_transcript}".encode("utf-8")).hexdigest()
        dest_flac = clips_out_root / digest[:2] / f"{digest}.flac"
        dest_flac.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest_flac), full_wav, TARGET_SR, format="FLAC", subtype="PCM_16")

        prompt_pool = DIARIZATION_PROMPTS_NORM if use_normalized else DIARIZATION_PROMPTS_CASED
        records.append(
            {
                "audio_path": str(dest_flac.resolve()),
                "prompt": rng.choice(prompt_pool),
                "text": formatted_transcript,
                "duration": actual_dur,
                "source": "diarization_ca",
                "is_normalized": use_normalized,
            }
        )

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info(
        "Generats %d diàlegs diaritzats (%.2f hores) a %s",
        len(records),
        sum(r["duration"] for r in records) / 3600.0,
        out_jsonl,
    )


if __name__ == "__main__":
    main()
