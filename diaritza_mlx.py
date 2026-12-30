#!/usr/bin/env python3
"""
diaritza_mlx.py
---------------
Transcripció multi-parlant (ASR + Speaker Diarization) 100% local en català al Mac
amb `bloodbare/gemma-4-12B-it-ca-mlx-4bit`.

Admet enregistraments de qualsevol durada (5, 30 o 60+ minuts):
1. Detecta els torns de veu (VAD per energia espectral amb `librosa`), tallant segments > 24s en pauses
   internes perquè cada segment entri dins la finestra nativa (< 30s) de Gemma 4.
2. Extreu embeddings vocals per cada intervenció (`resemblyzer` d-vector neural si està instal·lat,
   o perfil acústic MFCC + F0 integrat amb `librosa` + clustering cosinus, 100% offline).
3. Manté les etiquetes `[Parlant 1]`, `[Parlant 2]`, `[Parlant 3]` consistents durant tot l'àudio.
4. Transcriu cada torn en català amb `bloodbare/gemma-4-12B-it-ca-mlx-4bit`.

Ús:
  python diaritza_mlx.py --audio reunio.wav --output-txt transcripcio.txt
  python diaritza_mlx.py --audio conversa.wav --num-speakers 2
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template

TARGET_SR = 16_000
MAX_SEG_SEC = 24.0
MIN_SEG_SEC = 0.6


def segment_speech_turns(
    waveform: np.ndarray,
    sr: int = TARGET_SR,
    top_db: float = 28.0,
    min_pause_sec: float = 0.45,
) -> list[tuple[int, int]]:
    """
    Detecta intervals de veu activa fusionant micro-pauses (< min_pause_sec) i dividint
    qualsevol intervenció llarga (> MAX_SEG_SEC) pel punt de menor energia intern.
    """
    raw_intervals = librosa.effects.split(waveform, top_db=top_db, frame_length=1024, hop_length=256)
    if len(raw_intervals) == 0:
        return [(0, min(len(waveform), int(MAX_SEG_SEC * sr)))]

    min_gap = int(min_pause_sec * sr)
    merged: list[list[int]] = [[int(raw_intervals[0][0]), int(raw_intervals[0][1])]]
    for start, end in raw_intervals[1:]:
        s, e = int(start), int(end)
        if s - merged[-1][1] < min_gap and (e - merged[-1][0]) <= int(MAX_SEG_SEC * sr):
            merged[-1][1] = e
        else:
            merged.append([s, e])

    max_len = int(MAX_SEG_SEC * sr)
    min_len = int(MIN_SEG_SEC * sr)
    final_segments: list[tuple[int, int]] = []

    for s, e in merged:
        while (e - s) > max_len:
            # Cerca el punt més silenciós entre el segon 14 i el segon 24 per tallar netament
            search_start = s + int(14.0 * sr)
            search_end = min(e, s + max_len)
            window = np.abs(waveform[search_start:search_end])
            if window.size > sr // 4:
                kernel = np.ones(sr // 10, dtype=np.float32) / (sr // 10)
                smooth = np.convolve(window, kernel, mode="valid")
                cut = search_start + int(np.argmin(smooth))
            else:
                cut = search_end
            if cut - s >= min_len:
                final_segments.append((s, cut))
            s = cut
        if (e - s) >= min_len:
            final_segments.append((s, e))

    return final_segments


def extract_speaker_embeddings(
    waveform: np.ndarray,
    segments: list[tuple[int, int]],
    sr: int = TARGET_SR,
) -> np.ndarray:
    """
    Extreu un vector d'identitat vocal L2-normalitzat per cada segment.
    Usa `resemblyzer` (d-vector neural) si està instal·lat; altrament usa un perfil acústic
    MFCC + F0 (pitch) que funciona 100% amb `librosa` sense models externs.
    """
    try:
        from resemblyzer import VoiceEncoder  # type: ignore

        encoder = VoiceEncoder("cpu", verbose=False)
        embs = []
        for s, e in segments:
            clip = waveform[s:e]
            embs.append(encoder.embed_utterance(clip))
        arr = np.vstack(embs).astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)
    except ImportError:
        pass

    embs = []
    for s, e in segments:
        clip = waveform[s:e]
        mfcc = librosa.feature.mfcc(y=clip, sr=sr, n_mfcc=24)
        # Ignorem c0 (volum absolut) per centrar-nos en el tracte vocal
        m_mean = np.mean(mfcc[1:], axis=1)
        m_std = np.std(mfcc[1:], axis=1)
        f0 = librosa.yin(clip, fmin=65, fmax=360, sr=sr)
        valid_f0 = f0[np.isfinite(f0) & (f0 > 70) & (f0 < 350)]
        f0_med = float(np.median(valid_f0)) / 200.0 if valid_f0.size > 0 else 0.75
        f0_iqr = (
            float(np.percentile(valid_f0, 75) - np.percentile(valid_f0, 25)) / 100.0
            if valid_f0.size > 2
            else 0.15
        )
        vec = np.concatenate([m_mean / 30.0, m_std / 20.0, np.array([f0_med * 2.5, f0_iqr])])
        vec = vec / max(float(np.linalg.norm(vec)), 1e-8)
        embs.append(vec.astype(np.float32))
    return np.vstack(embs)


def cluster_speakers(
    embeddings: np.ndarray,
    num_speakers: int | None = None,
    sim_threshold: float = 0.84,
) -> list[int]:
    """
    Assigna etiquetes `1, 2, ...` en ordre d'aparició cronològica (el primer parlant sempre és Parlant 1).
    """
    n = embeddings.shape[0]
    if n == 1 or num_speakers == 1:
        return [1] * n

    try:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import pdist

        dists = pdist(embeddings, metric="cosine")
        dists = np.nan_to_num(dists, nan=0.0, posinf=1.0, neginf=0.0)
        Z = linkage(dists, method="average")
        if num_speakers is not None:
            raw_labels = fcluster(Z, t=num_speakers, criterion="maxclust")
        else:
            raw_labels = fcluster(Z, t=max(0.05, 1.0 - sim_threshold), criterion="distance")
    except ImportError:
        # Fallback greedy centroid clustering sense scipy
        centroids: list[np.ndarray] = []
        counts: list[int] = []
        raw_labels_list: list[int] = []
        for emb in embeddings:
            if not centroids:
                centroids.append(emb.copy())
                counts.append(1)
                raw_labels_list.append(0)
                continue
            sims = [float(np.dot(emb, c)) for c in centroids]
            best_idx = int(np.argmax(sims))
            if (num_speakers is None and sims[best_idx] >= sim_threshold) or (
                num_speakers is not None and len(centroids) >= num_speakers
            ):
                c_new = (centroids[best_idx] * counts[best_idx] + emb) / (counts[best_idx] + 1)
                centroids[best_idx] = c_new / max(float(np.linalg.norm(c_new)), 1e-8)
                counts[best_idx] += 1
                raw_labels_list.append(best_idx)
            else:
                centroids.append(emb.copy())
                counts.append(1)
                raw_labels_list.append(len(centroids) - 1)
        raw_labels = np.array(raw_labels_list)

    # Re-indexem per ordre d'aparició: Parlant 1, Parlant 2, ...
    remap: dict[int, int] = {}
    ordered: list[int] = []
    for lbl in raw_labels:
        key = int(lbl)
        if key not in remap:
            remap[key] = len(remap) + 1
        ordered.append(remap[key])
    return ordered


def fmt_ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def extract_text(gen_result) -> str:
    return gen_result.text.strip() if hasattr(gen_result, "text") else str(gen_result).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ASR + Speaker Diarization en català amb Gemma 4 12B MLX."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="bloodbare/gemma-4-12B-it-ca-mlx-4bit",
        help="Model MLX local o de Hugging Face.",
    )
    parser.add_argument("--audio", type=Path, required=True, help="Fitxer d'àudio de la conversa/reunió.")
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Nombre exacte de parlants si es coneix (ex: 2); si s'omet, s'estima automàticament.",
    )
    parser.add_argument(
        "--sim-threshold",
        type=float,
        default=0.84,
        help="Llindar de similitud vocal quan --num-speakers és automàtic (puja'l a 0.88 per separar més veus).",
    )
    parser.add_argument("--output-txt", type=Path, default=None, help="Desa la transcripció en un fitxer .txt.")
    args = parser.parse_args()

    print(f"Carregant àudio {args.audio} ...")
    waveform, _ = librosa.load(str(args.audio), sr=TARGET_SR, mono=True)
    waveform = np.asarray(waveform, dtype=np.float32)

    segments = segment_speech_turns(waveform, sr=TARGET_SR)
    print(f"Detectades {len(segments)} intervencions de veu. Identificant parlants...")
    embeddings = extract_speaker_embeddings(waveform, segments, sr=TARGET_SR)
    speaker_ids = cluster_speakers(
        embeddings, num_speakers=args.num_speakers, sim_threshold=args.sim_threshold
    )
    print(f"Parlants detectats: {max(speaker_ids)}")

    print(f"Carregant model {args.model} ...")
    model, processor = load(args.model)

    transcript_lines: list[str] = []
    print("\n=== TRANSCRIPCIÓ DIARITZADA EN CATALÀ ===\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        for idx, ((s, e), spk) in enumerate(zip(segments, speaker_ids)):
            # Afegim 100ms de marge a banda i banda per no tallar consonants inicials/finals
            pad = int(0.10 * TARGET_SR)
            s_pad = max(0, s - pad)
            e_pad = min(len(waveform), e + pad)
            seg_wav = waveform[s_pad:e_pad]

            seg_file = tmp_root / f"seg_{idx:04d}.wav"
            sf.write(str(seg_file), seg_wav, TARGET_SR)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": str(seg_file)},
                        {"type": "text", "text": "Transcriu aquest àudio en català."},
                    ],
                }
            ]
            prompt = apply_chat_template(processor, model.config, messages, num_audios=1)
            out = generate(
                model,
                processor,
                prompt,
                audio=[str(seg_file)],
                max_tokens=256,
                temperature=0.0,
            )
            text = extract_text(out)
            if not text:
                continue

            ts_label = f"{fmt_ts(s / TARGET_SR)} - {fmt_ts(e / TARGET_SR)}"
            line = f"[Parlant {spk}] ({ts_label}): {text}"
            print(line)
            transcript_lines.append(line)

    full_diarized_text = "\n".join(transcript_lines)

    if args.output_txt is not None:
        args.output_txt.write_text(full_diarized_text + "\n", encoding="utf-8")
        print(f"\n📄 Desat a: {args.output_txt}")


if __name__ == "__main__":
    main()
