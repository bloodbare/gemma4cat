# Gemma 4 12B Català (Speech-to-Text + Comprensió d'Àudio per a Foresight)

Pipeline complet per preparar dades de veu en català (**Projecte AINA** + **Mozilla Common Voice**) i fer fine-tuning multimodal d'àudio de **`google/gemma-4-12B-it`** en un node amb **8x NVIDIA H100 (80 GB)**.

## Per què el Gemma 4 12B base falla en àudio català i com ho corregim?

A diferència dels models petits (`gemma-4-E2B` / `E4B`, que porten un encoder acústic Conformer dedicat), el **Gemma 4 12B (`Gemma4UnifiedForConditionalGeneration`) és *encoder-free***:
1. Talla l'ona d'àudio (16 kHz mono) en finestres de 40 ms (`640` mostres = **25 tokens/segon**, màxim **30 segons** per clip).
2. Les projecta directament a l'espai del LLM mitjançant `embed_audio` (`RMSNorm -> Linear`).
3. Tota la descodificació fonètica i semàntica passa **dins les mateixes capes Transformer del LLM**.

Per tant:
- Fer un LoRA superficial només a `q_proj, v_proj` deixant `embed_audio` congelat es queda curt en català.
- Fer un Full Fine-Tuning agressiu només amb transcripció pura pot provocar *oblit catastròfic* de la capacitat conversacional i de seguiment d'instruccions a **Foresight**.
- **La recepta òptima (configurada per defecte a `launch_8xh100.sh`)**: **DoRA d'alt rang (`r=64, alpha=128`)** sobre totes les capes lineals de llenguatge + **descongelació completa de `embed_audio`** (`modules_to_save=["embed_audio"]`), fusionant el resultat al final en un checkpoint standalone (`merged_foresight_model`). També s'inclou el mode `--mode full` (amb la branca de visió congelada) per si vols entrenar tots els pesos aprofitant els 640 GB de VRAM de les 8 H100.

---

## 1. Instal·lació (al node amb 8x H100)

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install -U pip wheel packaging
pip install -r requirements.txt
pip install flash-attn --no-build-isolation

# Autentica't a Hugging Face (cal haver acceptat la llicència de google/gemma-4-12B-it)
export HF_TOKEN="hf_..."
```

---

## 2. Preparació de dades (Projecte AINA + Common Voice Català)

L'script `prepare_data.py` descarrega, neteja, filtra (`0.5s <= durada <= 29.5s`) i re-mostreja tot l'àudio a **FLAC 16 kHz mono** (evitant colls d'ampolla de CPU descodificant MP3 durant l'entrenament amb 8 H100):

- **Projecte AINA (Parquet públics amb majúscules, puntuació i accents dialectals)**:
  - `projecte-aina/LaFrescat` (central, nord-occidental, valencià i balear)
  - `projecte-aina/festcat_trimmed_denoised` (~23 hores netejades)
  - `projecte-aina/openslr-slr69-ca-trimmed-denoised` (OpenSLR69 català netejat)
- **Projecte AINA (`projecte-aina/parlament_parla_v3` i opcionalment `--include-corts-valencianes`)**: ~1.060 hores d'intervencions parlamentàries (`clean_train_short`, `< 30s`), descarregades en streaming directe des dels `.tar.gz` + `.csv`/`.tsv` (compatible amb `datasets` v3 i v4+ sense errors d'scripts `.py`). Com que les transcripcions parlamentàries estan en minúscules sense puntuació, l'script els assigna automàticament **prompts explícits de text normalitzat**, de manera que el model **mai perd les majúscules ni la puntuació** quan li parles normalment a Foresight.
  *(Nota: el repo `projecte-aina/3catparla_asr` és privat/restringit al Hub del BSC i retorna 404 sense permís intern; si en tens còpia local pots passar `--local-3catparla-dir` o `--try-3catparla`.)*
- **Mozilla Common Voice Català (`ca`)**: suporta tant la carpeta local descarregada de [Mozilla Data Collective](https://datacollective.mozillafoundation.org/) (`--cv-local-dir`, aprofitant també l'excedent validat de `validated.tsv` sense filtrar res de `dev`/`test`) com mirrors de Hugging Face (`--cv-hf-dataset fsicoli/common_voice_22_0`).

```bash
# Opció A: Amb Common Voice descarregat localment + Projecte AINA (3CatParla + ParlamentParla)
python prepare_data.py \
  --cv-local-dir /ruta/a/cv-corpus-22.0/ca \
  --output-dir ./data/gemma4_ca_audio \
  --num-workers 32

# Opció B: Tot directament des de Hugging Face
python prepare_data.py \
  --cv-hf-dataset fsicoli/common_voice_22_0 \
  --output-dir ./data/gemma4_ca_audio \
  --num-workers 32

# Opció C: Prova ràpida (smoke test) amb 2.000 mostres per font abans del run complet
python prepare_data.py \
  --max-train-per-source 2000 \
  --output-dir ./data/gemma4_ca_smoke
```

> **Consell per a Foresight (comprensió oral directa):** Si tens o generes un JSONL amb instruccions/preguntes sobre àudio (`{"audio_path": "...", "prompt": "Resumeix en català el que diu l'usuari", "response": "..."}`), passa'l amb `--extra-understanding-jsonl ./instruccions_veu.jsonl` per reforçar encara més la resposta directa a ordres de veu.

---

## 3. Entrenament a 8x H100 (DeepSpeed ZeRO-2)

```bash
chmod +x launch_8xh100.sh

# Recomanat: DoRA (r=64) + embed_audio entrenat al 100% + fusió automàtica final
MODE=lora bash launch_8xh100.sh

# Alternativa: Full Fine-Tuning del LLM + embed_audio (amb visió congelada)
MODE=full bash launch_8xh100.sh
```

En acabar en mode `lora`, trobaràs el model complet fusionat i llest per substituir el checkpoint actual de Foresight a:
`./checkpoints/gemma-4-12B-it-ca-lora/merged_foresight_model`

---

## 4. Avaluació WER/CER i prova interactiva

```bash
# Comparar WER/CER sobre el conjunt de test (desglossat per Common Voice, 3CatParla i ParlamentParla)
python eval_gemma4_cat.py \
  --model-path ./checkpoints/gemma-4-12B-it-ca-lora/merged_foresight_model \
  --test-jsonl ./data/gemma4_ca_audio/test.jsonl \
  --max-samples 500

# Provar comprensió oral directa (com a Foresight) amb un fitxer de veu propi
python eval_gemma4_cat.py \
  --model-path ./checkpoints/gemma-4-12B-it-ca-lora/merged_foresight_model \
  --audio-file ./exemple_veu.wav \
  --prompt "Escolta el que diu l'usuari i respon-li directament en català de forma clara i útil."
```
