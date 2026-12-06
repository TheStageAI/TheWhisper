# TheWhisper: High-Performance Speech-to-Text

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/🤗-Hugging%20Face%20Weights-yellow)](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo/)
[![NVIDIA](https://img.shields.io/badge/NVIDIA-GPU-green.svg)](#usage-deployment)
[![Apple Silicon](https://img.shields.io/badge/Apple-Silicon-black.svg)](#usage-deployment)


<img width="1420" height="939" alt="Frame 339234 (2)" src="https://github.com/user-attachments/assets/e4549998-9d83-4980-bf53-cd21d40e9bce" />



## 🚀 Overview

This repository aims to share and develop the most efficient speech-to-text and text-to-speech inference solution -with a strong focus on self-hosting, cloud hosting, and on-device inference across multiple devices. 

For the first release this repository provides **open-source transcription models** with **streaming inference support** and:
- Hugging Face open weights for whisper models with a flexible chunk size (original models have 30s)
- High-performance TheStage AI inference engines (NVIDIA GPU), 220 tok/s on L40s for whisper-large-v3 model
- Native Apple Neural Engine (ANE) execution on macOS / Apple Silicon via [TheStage Apple SDK](https://github.com/TheStageAI/AppleSDK) (`thestage_sdk`) with ultra-low power consumption and `THESTAGE_V5_5` streaming
- Local RestAPI with frontend examples using JS and Electron [see for details](electron_app/README.md)
- Electron demo app built by TheStage AI (Certified by Apple): [TheNotes for macOS](https://cdn.thestage.ai/production/cms_file_upload/1761746543-88b5430a-5897-4348-b031-8a1101352c72/The%20Notes.pkg)
- [Tutorial](https://app.thestage.ai/blog/Building-a-macOS-Note-Taker-app-on-Electron-with-TheWhisper?id=6) on building local note-taking app for macOS using  Electron and TheWhisper

https://github.com/user-attachments/assets/f4d3fe7b-e2c5-42ff-a5d0-fef6afd11684

It is optimized for **low-latency**, **low power usage**, and **scalable** streaming transcription. Ideal for real-time captioning, live meetings, voice interfaces, and edge deployments.

<!-- <details>
  <summary><strong>📖 Table of Contents</strong></summary> -->
## 📖 Table of Contents
- [✨ Features](#-features)
- [⚡ Quick Start](#-quick-start)
- [🛠️ Support Matrix](#%EF%B8%8F-support-matrix-and-system-requirements)
- [💡 Usage](#%EF%B8%8F-usage-and-deployment)
- [🖥️ Build On-Device Desktop Application for Apple](#-build-on-device-desktop-application-for-apple)
- [📊 Benchmarks](#-benchmarks)
- [🏢 Enterprise License Summary](#-enterprise-license-summary)
- [🧭 Development Status](#-development-status)
- [📝 Changelog](#-changelog-high-level)
- [🙌 Acknowledgements](#-acknowledgements)

<!-- </details> -->

---

## ✨ Features

- Open weights fine-tuned versions of Whisper models
- Fine-tuned models support inference with 10s, 15s, 20s and 30s
- Native Apple Neural Engine (ANE) runtime via [TheStage Apple SDK](https://github.com/TheStageAI/AppleSDK) on macOS and Apple Silicon (~2W power consumption, ~2GB RAM usage, no PyTorch/MLX needed)
- Optimized engines for NVIDIA GPUs through TheStage AI [ElasticModels](https://docs.thestage.ai/elastic_models/docs/source/index.html) (free for small orgs)
- Unified streaming Python API across NVIDIA and macOS (`THESTAGE_V5_5` + SmartTurn on Apple Silicon)
- Benchmarks: latency, memory, power, and ASR accuracy (OpenASR)
- Simple Python API, examples and [tutorial](https://app.thestage.ai/blog/Building-a-macOS-Note-Taker-app-on-Electron-with-TheWhisper?id=6) of deployment for MacOS desktop app with Electron and ReactJS

<img width="1547" height="877" alt="apple m2 whisper (4)" src="https://github.com/user-attachments/assets/9404cdc0-b120-4ba1-9c65-4d42089ba623" />
<img width="1547" height="877" alt="nvidia l40s (2)" src="https://cdn.thestage.ai/production/cms_file_upload/1770235593-c873f699-07af-497b-ac77-2f5b08e3f767/NVIDIA, H100 (2).png" />
<!-- <img width="1547" height="877" alt="nvidia l40s (2)" src="https://github.com/user-attachments/assets/7c318bb6-cbd6-42ce-b42f-096cd7a1070c" /> -->

For comprehensive performance and quality benchmarks see [benchmark/](benchmark/README.md).

---


## 📦 Quick start

### Clone the repository
```bash
git clone https://github.com/TheStageAI/TheWhisper.git
cd TheWhisper
```
### Install for Apple (macOS / Apple Silicon)

1. Build and install the `thestage_sdk` Python wheel from [TheStageAI/AppleSDK](https://github.com/TheStageAI/AppleSDK) (requires Xcode 16+ once to build the native helper):
```bash
git clone https://github.com/TheStageAI/AppleSDK.git
cd AppleSDK/bindings/python
pip install wheel
./scripts/build_wheel.sh
pip install dist/thestage_sdk-*.whl
cd ../../../TheWhisper
```

2. Install `thestage-speechkit` with Apple dependencies:
```bash
pip install .[apple]
```

3. Configure your [TheStage AI Platform](https://app.thestage.ai) API token (either via environment variable or `thestage` CLI):
```bash
export THESTAGE_API_TOKEN=<YOUR_API_TOKEN>
# or: pip install thestage && thestage config set -t <YOUR_API_TOKEN>
```

### Install for Nvidia
```bash
pip install .[nvidia]
```

### Install for Nvidia with TheStage AI optmized engines
```bash
pip install 'thestage-elastic-models[nvidia]==0.2.4.post0' --index-url https://thestage.jfrog.io/artifactory/api/pypi/pypi-thestage-ai-production/simple --extra-index-url https://pypi.nvidia.com --extra-index-url https://pypi.org/simple
pip install .[nvidia]
pip install thestage
```

### Install for Jetson-Thor with TheStage AI optmized engines

Make sure you have `tensorrt==10.13.3.9` installed on your jetson and run:

```bash
pip install thestage-elastic-models[thor]==0.2.4.post0 --extra-index-url https://thestage.jfrog.io/artifactory/api/pypi/pypi-thestage-ai-jetson-thor/simple -i https://pypi.jetson-ai-lab.io/sbsa/cu130/+simple/ --extra-index-url https://pypi.org
pip install .
pip install thestage
```


Then generate access token on [TheStage AI Platform](https://app.thestage.ai) in your profile and execute the following command:
```bash
thestage config set -t <YOUR_API_TOKEN>
```
-----

## 🏗️ Support Matrix and System Requirements

| **Feature** | **whisper-large-v3 (Nvidia)** | **whisper-large-v3-turbo (Nvidia)** | **whisper-large-v3-turbo (Apple SDK)** |
| --- | --- | --- | --- |
| Streaming | ✅ | ✅ | ✅ (`THESTAGE_V5_5`) |
| Accelerated | ✅ | ✅ | ✅ (ANE) |
| Word Timestamps | ✅ | ✅ | ✅ |
| Multilingual | ✅ | ✅ | ✅ |
| 10s Chunk Mode | ✅ | ✅ | ✅ (native SDK windowing + VAD cuts) |
| 15s Chunk Mode | ✅ | ✅ | — |
| 20s Chunk Mode | ✅ | ✅ | — |
| 30s Chunk Mode | ✅ | ✅ | — |

> **Note:** On Apple Silicon, `thestage_speechkit.apple.ASRPipeline` and `StreamingPipeline(..., platform='apple')` run on [TheStage Apple SDK](https://github.com/TheStageAI/AppleSDK) (`1.6.0`), which also supports `TheStageAI/Qwen3-ASR-0.6B` and `TheStageAI/parakeet-tdt-0.6b-v3` with the same API.

### Nvidia GPU Requirements

- **Supported GPUs:** RTX 4090, RTX 5090, L40s, H100, A100, Jetson-Thor
- **Operating System:** Ubuntu 20.04+
- **Minimum RAM:** 2.5 GB (5 GB recommended for large-v3 model)
- **CUDA Version:** 11.8 or higher
- **Driver Version:** 520.0 or higher
- **Python version**: 3.10-3.12

### Apple Silicon Requirements

- **Supported Chipsets:** M1, M1 Pro, M1 Max, M1 Ultra, M2, M2 Pro, M2 Max, M2 Ultra, M3, M3 Pro, M3 Max, M4, M4 Pro, M4 Max
- **Operating System:** macOS 15.0 (Sequoia) or later (iOS 18.0+ supported directly via [TheStage Apple SDK](https://github.com/TheStageAI/AppleSDK))
- **Build Toolchain:** Xcode 16+ (one-time build of the `thestage_sdk` native helper wheel)
- **Minimum RAM:** 2 GB (4 GB recommended)
- **Python version**: 3.10-3.12

---

## ▶️ Usage and Deployment

### Apple Usage

```python
from thestage_speechkit.apple import ASRPipeline

model = ASRPipeline(
    model='TheStageAI/thewhisper-large-v3-turbo',
    model_size='S',
    chunk_length_s=10,
)

# inference
result = model(
    "path_to_your_audio.wav",
    return_timestamps="word",
    generate_kwargs={"language": "en"},
)

print(result["text"])
```

### Apple Usage with Streaming

```python
from thestage_speechkit.streaming import StreamingPipeline, MicStream, FileStream, StdoutStream

streaming_pipe = StreamingPipeline(
    model='TheStageAI/thewhisper-large-v3-turbo',
    model_size='S',
    chunk_length_s=10,
    platform='apple',
    language='en',
)

mic_stream = MicStream(step_size_s=0.5)
output_stream = StdoutStream()

try:
    while True:
        chunk = mic_stream.next_chunk()
        if chunk is not None:
            approved_text, assumption = streaming_pipe(chunk)
            output_stream.write(approved_text, assumption)
        else:
            approved_text, assumption = streaming_pipe.flush()
            output_stream.write(approved_text, assumption)
            break
finally:
    mic_stream.close()
    output_stream.close()
    streaming_pipe.close()
```

### Nvidia Usage (HuggingFace Transfomers)

```python
import torch
from thestage_speechkit.nvidia import ASRPipeline

model = ASRPipeline(
    model='TheStageAI/thewhisper-large-v3-turbo',
    # allowed: 10s, 15s, 20s, 30s
    chunk_length_s=10,
    # optimized TheStage AI engines
    batch_size=32,
    device='cuda'
)

# inference
result = model(
    "path_to_your_audio.wav", 
    chunk_length_s=10,
    generate_kwargs={'do_sample': False, 'use_cache': True}
)

print(result["text"])
```

### Nvidia Usage (TheStage AI engines)

```python
import torch
from thestage_speechkit.nvidia import ASRPipeline

model = ASRPipeline(
    model='TheStageAI/thewhisper-large-v3-turbo',
    # allowed: 10s, 15s, 20s, 30s
    chunk_length_s=10,
    # optimized TheStage AI engines
    model_size='S',
    batch_size=32,
    device='cuda'
)

# inference
result = model(
    "path_to_your_audio.wav", 
    chunk_length_s=10,
    generate_kwargs={'do_sample': False, 'use_cache': True}
)

print(result["text"])
```
-----

## 💻 Build On-Device Desktop Application for Apple

You can build a macOS desktop app with real-time transcription. Find a simple ReactJS application here: **Link to React Frontend**
You can also download our app built using this backend here: [TheNotes for macOS](https://cdn.thestage.ai/production/cms_file_upload/1761693601-8ef0605f-a2e0-4bef-97c1-b61452e4f7dc/The%20Notes%20Package%20Oct%2028%202025.pkg)

-----

## 📊 Benchmarks

TheWhisper is a fine-tuned Whisper model that can process audio chunks of any size up to 30 seconds. Unlike the original Whisper models, it doesn't require padding audio with silence to reach 30 seconds. For quality benchmarks, we used the multilingual benchmarks [Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard#evaluate-a-model).

For comprehensive quality and performance benchmarks, including comparisons with other Whisper inference solutions, please refer to the [benchmark/](benchmark/README.md) directory.

<img width="1547" height="531" alt="vanilla whisper (1)" src="https://github.com/user-attachments/assets/f0c86e58-d834-4ac7-a06b-df3a7ae3e9e9" />
<img width="1547" height="458" alt="TheStage AI Whisper (1)" src="https://github.com/user-attachments/assets/17fb45a3-b33d-4c83-b843-69b0f0aa3f65" />

<img alt="Open ASR Leaderboard Benchmark" src="https://cdn.thestage.ai/production/cms_file_upload/1770139173-58663708-4644-44a7-8225-763c33a2c95b/SOTA on Multilingual Open ASR benchmark.png" />
<img alt="Multilingual Benchmark" src="https://cdn.thestage.ai/production/cms_file_upload/1770139254-33d3c626-158f-42ec-a7f2-3a4bbe44b382/Open ASR Leaderboard Benchmark.png" />

---

## 🏢 Enterprise License Summary

To get commercial license for bigger number of GPUs to use TheStage AI optimized engines please contact us here: [Service request](https://app.thestage.ai/contact)

| Platform                 | Engine Type               | Status     | License                                 |
|--------------------------|---------------------------|------------|-----------------------------------------|
| NVIDIA GPUs (CUDA)       | Pytorch HF Transformers | ✅ Stable  | Free                                    |
| macOS / Apple Silicon    | TheStage Apple SDK (ANE) | ✅ Stable  | Free / Seat-based via TheStage Platform |
| NVIDIA GPUs (CUDA)       | TheStage AI (Optimized) | ✅ Stable  | Free ≤ 4 GPUs/year for small orgs       |

----

## 🧭 Development Status

✅ OpenASR WER [benchmark](benchmark/README.md) for multiple chunk sizes

✅ Performance [benchmark](benchmark/README.md) for NVIDIA

✅ Support for L40S, H100, RTX 4090, RTX 5090

✅ Time-stamp support on Nvidia

✅ Nvidia Jetson support

☐ Streaming containers for Nvidia

☐ Ready-to-go containers for inference on Nvidia GPUs with OpenAI compatible API

☐ Speaker diarization and speaker identification

----

## 🙌 Acknowledgements

- **Silero VAD**: Used for voice activity detection in `thestage_speechkit/vad.py`. See [@snakers4](https://github.com/snakers4/silero-vad).
- **OpenAI Whisper**: Original Whisper model and pretrained checkpoints. See [@openai](https://github.com/openai/whisper).
- **Hugging Face Transformers**: Model, tokenizer, and inference utilities. See [@transformers](https://github.com/huggingface/transformers).
- **TheStage Apple SDK**: On-device Apple Neural Engine runtime and Python bindings (`thestage_sdk`). See [@TheStageAI/AppleSDK](https://github.com/TheStageAI/AppleSDK).
