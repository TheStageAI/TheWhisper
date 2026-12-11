# Table of Contents

- [Quality benchmarks](#quality-benchmarks)
  - [Run evaluation](#run-evaluation)
- [Performance benchmarks](#performance-benchmarks)

# Quality benchmarks

For evaluation, we report results from the [Hugging Face Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (**v1.18.2**, updated **9 December 2026**) using the leaderboard evaluation scripts in [`huggingface/open_asr_leaderboard/tree/main/thewhisper`](https://github.com/huggingface/open_asr_leaderboard/tree/main/thewhisper):

- **Metrics**: Word Error Rate (WER %; Character Error Rate CER % for Chinese) — lower is better
- **Decoding**: `num_beams=1` with `do_sample=False` (`XL` engine, 30-second window)

**Huggingface Open-ASR-Leaderboard (English)**

| Dataset | TheWhisper (`XL`) | openai/whisper-large-v3-turbo | nvidia/parakeet-tdt-0.6b-v3 | nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B | CohereLabs/cohere-transcribe-2.0 |
|---------|-------------------:|------------------------------:|----------------------------:|----------------------------------------------:|---------------------------------:|
| AMI-Cleaned | 7.01 | 13.88 | 9.42 | 7.78 | 6.52 |
| Earnings22-Cleaned-AA-chunked | 5.09 | 8.09 | 5.85 | 5.25 | 4.27 |
| Gigaspeech-Cleaned | 7.37 | 8.47 | 7.99 | 7.18 | 7.11 |
| SPGISpeech | 1.66 | 2.79 | 3.63 | 1.91 | 1.98 |
| URGENT24 | 8.62 | 13.69 | 11.52 | 10.94 | 6.77 |
| Voice Arena Monsoon | 3.31 | 4.77 | 4.14 | 3.63 | 2.75 |
| Voxpopuli-AA-Cleaned | 1.66 | 7.02 | 3.05 | 1.89 | 1.34 |
| Private (scripted) | 3.79 | 4.06 | 4.27 | 3.58 | 2.38 |
| Private (conversational) | 12.31 | 15.95 | 13.53 | 13.01 | 11.61 |
| **Mean WER** | **5.65** | 8.75 | 7.04 | 6.13 | **4.97** |
| **RTFx** | 1210.76 | 808.92 | 6321.90 | 472.62 | 8717.57 |

*(Note: `ibm-granite/granite-speech-3.3-2b`, `librispeech_clean/other`, and `tedlium` are no longer part of the v1.18.2 English leaderboard.)*

**Multilingual Open-ASR-Leaderboard (Per-Language Error Rate %)**

Per-language error rates from the Open ASR Multilingual Leaderboard (WER %, CER % for Chinese; English column shows the English Leaderboard average when toggled on):

| Language | TheWhisper (`XL`) | nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B | Qwen/Qwen3-ASR-1.7B-hf | hf-audio/omniasr-llm-7b-v2 | Reson8/Rumble-2-Flash | openai/whisper-large-v3-turbo |
|----------|-------------------:|----------------------------------------------:|-----------------------:|---------------------------:|----------------------:|------------------------------:|
| Chinese (CER) | 4.27 | 3.16 | **2.12** | 6.18 | 6.56 | 5.50 |
| German | 3.02 | **2.79** | 3.88 | 4.36 | 5.52 | 6.12 |
| French | 4.53 | **3.96** | 5.63 | 5.27 | 7.21 | 6.74 |
| Italian | **3.15** | 3.68 | 5.42 | 3.58 | 5.09 | 5.43 |
| Spanish | 2.85 | **2.82** | 3.70 | 3.38 | 3.73 | 3.85 |
| Portuguese | **3.62** | 4.08 | 6.16 | 5.18 | 6.46 | 4.62 |
| Hindi | **8.96** | 9.60 | 12.74 | 14.80 | 14.70 | 41.55 |
| Dutch | **4.11** | 5.88 | 7.89 | 4.38 | 6.78 | 5.69 |
| English | **5.65** | 6.13 | 6.15 | 9.51 | 6.60 | 8.75 |

**Multilingual Open-ASR-Leaderboard (Top 5 Distinct Open-Weight Models)**

Ranked by Mean ER across the 8 default multilingual languages (`8/8` coverage) and 9 languages including English (`9/9` coverage); `microsoft/Phi-4-multimodal-instruct` (`5/8`), `nvidia/canary-1b-v2` (`6/8`), and `nvidia/parakeet-tdt-0.6b-v3` (`6/8`) are unranked in v1.18.2 due to missing Chinese and Hindi results, and `CohereLabs/cohere-transcribe-2.0` (`8/9` w/ EN) is unranked due to missing Hindi.

| Model | 8-Lang Avg ER (Default) | 9-Lang Avg ER (w/ English) | RTFx |
|-------|------------------------:|---------------------------:|-----:|
| **TheStageAI/thewhisper-large-v3-turbo** | **4.31** | **4.46** | 1123.67 |
| nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B | 4.50 | 4.68 | 368.42 |
| Qwen/Qwen3-ASR-1.7B-hf | 5.94 | 5.97 | 400.60 |
| hf-audio/omniasr-llm-7b-v2 | 5.89 | 6.29 | 113.31 |
| Reson8/Rumble-2-Flash | 7.01 | 6.96 | 5094.88 |
| openai/whisper-large-v3-turbo | 9.94 | 9.81 | — |

**Noisy Audio Evaluation (MUSAN, Legacy Checkpoint):**

*(Measured on the previous checkpoint with synthetic MUSAN noise [6] added to the legacy 8-set English Clean baseline of `5.91` WER; not re-run for the current checkpoint.)*

| SNR Level (db) | TheWhisper | nvidia/parakeet-tdt-0.6b-v3 |
|-----------|-----------------|------------------------------|
| Clean | 5.91 | 6.34 |
| 10 | 6.99  | 7.12 |
| 5 | 8.20   | 8.23 |
| 0 | 11.10 | 11.66 |

## Run evaluation

To reproduce metrics on open asr (english and multilingual) run following commands:

```bash
pip install -r benchmark/requirements.txt
```

```bash
python run_evaluation.py \
    --model_name TheStageAI/thewhisper-large-v3-turbo \
    --mode XL \
    --task open_asr \
    --batch_size 64 \
```

Here ``--mode XL`` means that fp16 model engines will be used. Use ``--mode S`` for evaluation of int8 quantized model version.

Set ``--task multilingual_open_asr`` for multilingual evaluation.

---

# Performance benchmarks

Below we will use the following denotions for `TheWhisper` model variants:
- `S` refers to the quantized version of the model
- `XL` indicates the fp16 model accelerated using `qlip.compiler` developed by TheStageAI

Measurements:
- TTFT (Time To First Token, in seconds): The latency measured from start of inference to when the first token is produced.
- RTFx (Real-Time Factor): The ratio of audio transcription time to audio duration. We used 10 min audio as input.

## thewhisper-large-v3-turbo

### NVIDIA L40S

**Batch Size: 1**

| Model         | TTFT   | RTFx |
|:--------------|-------:|-----:|
| S             | 0.0119  | 149.08       |
| XL            | 0.0115  | 152.07       |
| torch_compile | 0.0464 | 81.15        |
| faster_whisper| 2.2240 | 118.18       |

**Batch Size: 32**

| Model         | TTFT   | RTFx |
|:--------------|-------:|-----:|
| S             | 0.3059  | 516.90       |
| XL            | 0.3101  | 518.06       |
| torch_compile | 1.508   | 345.25       |
| faster_whisper| 2.2234  | 174.27       |


---

### NVIDIA H100 80GB HBM3

**Batch Size: 1**

| Model         | TTFT   | RTFx |
|:--------------|-------:|-----:|
| S             | 0.0098  | 161.45       |
| XL            | 0.0093  | 164.61       |
| torch_compile | 0.0303  | 108.20       |
| faster_whisper| 1.81685 | 135.92       |

**Batch Size: 64**

| Model         | TTFT   | RTFx |
|:--------------|-------:|-----:|
| S             | 0.3175  | 2016.18       |
| XL            | 0.3206  | 1975.49       |
| torch_compile | 0.5993  |  637.36 |
| faster_whisper| 1.825   |  280.09 |


---

### NVIDIA GeForce RTX 4090

**Batch Size: 1**

| Model         | TTFT   | RTFx |
|:--------------|-------:|-----:|
| S             | 0.0123  | 159.85       |
| XL            | 0.0122  | 156.45       |
| torch_compile | 0.0566 | 69.61        |

**Batch Size: 24**

| Model         | TTFT   | RTFx |
|:--------------|-------:|-----:|
| S             | 0.2341  | 917.57       |
| XL            | 0.2237  | 925.53       |
| torch_compile | 1.3964  | 342.71       |

---

### NVIDIA GeForce RTX 5090

**Batch Size: 1**

| Model         | TTFT  | RTFx |
|:--------------|------:|-------------:|
| S             | 0.0213 | 208.22       |
| XL            | 0.0231 | 216.88       |
| torch_compile | 0.0427 | 193.85       |
| faster_whisper| 1.3008 | 126.30       |


**Batch Size: 32**

| Model         | TTFT   |    RTFx |
|:--------------|-------:|--------:|
| S             | 0.2135  | 1500.83 |
| XL            | 0.3791  | 1461.42 |
| torch_compile | 1.0602  |  637.36 |
| faster_whisper| 2.187   |  200.09 |

---

### Jetson-Thor

**Batch Size: 1**

| Model         | TTFT  | RTFx |
|:--------------|------:|-------------:|
| S             | 0.057  | 39.19        |
| XL            | 0.094  | 40.50        |
| torch_compile | 0.122  | 34.47        |

**Batch Size: 32**

| Model         | TTFT  |   RTFx |
|:--------------|------:|-------:|
| S             | 1.497  | 223.61 |
| XL            | 1.511  | 208.56 |
| torch_compile | 3.662  | 180.26 |
