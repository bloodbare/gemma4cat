# Gemma 4 12B Català — Speech-to-Text (ASR) & Speaker Diarization

Pipeline complet per entrenar, avaluar i exportar a Apple MLX una versió de **`google/gemma-4-12B-it`** especialitzada en **Speech-to-Text (ASR)** i **detecció de parlants (Speaker Diarization)** en català, optimitzat per a **4x NVIDIA H100 (80 GB)** i desplegament local privat (Foresight / Apple Silicon).

---

## Arquitectura i recepta d'entrenament

El **Gemma 4 12B (`Gemma4UnifiedForConditionalGeneration`)** és *encoder-free*: projecta finestres de 40 ms d'ona crua a 16 kHz (`25 tokens/s`, màxim `30 s` per clip) directament a l'espai del LLM mitjançant `embed_audio` (`RMSNorm -> Linear`).

- **Mode `lora` (per defecte a `launch_4xh100.sh`)**: DoRA d'alt rang (`r=64, alpha=128`) a totes les capes lineals del LLM + descongelació al 100% de `embed_audio` (`modules_to_save=["embed_audio"]`), fusionant el resultat final a `merged_foresight_model`.
- **Mode `full`**: Full fine-tuning del tronc LLM + `embed_audio` amb la branca de visió congelada (usa `ds_zero2_full_4xh100.json` amb CPU optimizer offload per cabre folgadament en 4x H100 de 80 GB).

---

## 1. Instal·lació (al node amb 4x H100)

```bash
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
export HF_TOKEN="hf_..."
```

---

## 2. Preparació de dades ASR + Diarització

### 2.1 Corpus ASR (Projecte AINA + Common Voice Català)
`prepare_data.py` descarrega, neteja, extreu `speaker_id` i re-mostreja tot l'àudio a **FLAC 16 kHz mono** (`0.5s <= durada <= 29.5s`):
- **Projecte AINA (Parquet amb majúscules, puntuació i accents)**: `LaFrescat` (central, balear, valencià, nord-occidental), `festcat_trimmed_denoised` i `openslr-slr69-ca-trimmed-denoised`.
- **Projecte AINA (Parlamentari)**: `parlament_parla_v3` (~1.060 h, `clean_train_short`) i opcionalment `--include-corts-valencianes` (~270 h). S'etiqueten amb prompts explícits de text normalitzat per no perdre mai majúscules ni puntuació en l'ús estàndard.
- **Mozilla Common Voice (`ca`)**: suporta tant directori local (`--cv-local-dir`) com shards Parquet de Hugging Face.

```bash
python prepare_data.py \
  --clean-output \
  --max-train-per-source 100000 \
  --output-dir ./data/gemma4_ca_audio \
  --num-workers 32
```

### 2.2 Diàlegs multi-parlant per a Speaker Diarization natiu (`< 30s`)
`generate_diarization_data.py` sintetitza converses d'1, 2 i 3 parlants en català (`<= 28.8s`) amb pauses naturals, variació de distància al micròfon i torns d'anada i tornada (`Parlant 1 -> Parlant 2 -> Parlant 1`) perquè el model aprengui re-identificació vocal real:

```bash
python generate_diarization_data.py \
  --train-jsonl ./data/gemma4_ca_audio/train.jsonl \
  --output-dir ./data/gemma4_ca_audio \
  --num-dialogues 25000

cat ./data/gemma4_ca_audio/train.jsonl ./data/gemma4_ca_audio/diarization_train.jsonl \
  | shuf > ./data/gemma4_ca_audio/train_asr_diar.jsonl
mv ./data/gemma4_ca_audio/train_asr_diar.jsonl ./data/gemma4_ca_audio/train.jsonl
```

---

## 3. Entrenament a 4x H100 (80 GB) i Avaluació WER/CER

```bash
OUTPUT_DIR=./checkpoints/gemma-4-12B-it-ca-v3 MODE=lora bash launch_4xh100.sh

python eval_gemma4_cat.py \
  --model-path ./checkpoints/gemma-4-12B-it-ca-v3/merged_foresight_model \
  --test-jsonl ./data/gemma4_ca_audio/test.jsonl \
  --max-samples 600
```

---

## 4. Publicació a Hugging Face i conversió a Apple MLX (4-bit)

```bash
# 1. Pujar el model bfloat16 fusionat
python upload_to_hf.py \
  --repo-id bloodbare/gemma-4-12B-it-ca \
  --model-dir ./checkpoints/gemma-4-12B-it-ca-v3/merged_foresight_model

# 2. Convertir i quantitzar a 4 bits per a Apple MLX (preservant embed_audio)
python convert_to_mlx.py \
  --model ./checkpoints/gemma-4-12B-it-ca-v3/merged_foresight_model \
  --bits 4 \
  --group-size 64 \
  --upload-repo bloodbare/gemma-4-12B-it-ca-mlx-4bit
```

---

## 5. Ús en local al Mac (ASR i Diarització de reunions llargues)

```bash
# Transcripció d'un clip (< 30s)
python -m mlx_vlm.generate \
  --model bloodbare/gemma-4-12B-it-ca-mlx-4bit \
  --audio tall.wav \
  --prompt "Transcriu aquest àudio en català." \
  --max-tokens 256 --temp 0.0

# Transcripció diaritzada d'un clip multi-parlant (< 30s, model v3)
python -m mlx_vlm.generate \
  --model bloodbare/gemma-4-12B-it-ca-mlx-4bit \
  --audio conversa_curta.wav \
  --prompt "Transcriu aquest àudio en català identificant cada parlant (Parlant 1, Parlant 2, etc.)." \
  --max-tokens 384 --temp 0.0

# Reunions llargues (5 - 60+ minuts) amb seguiment consistent de parlants i timestamps
python diaritza_mlx.py \
  --audio reunio.wav \
  --output-txt transcripcio_diaritzada.txt
```
