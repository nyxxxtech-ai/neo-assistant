# 🤖 Neo — General-Purpose Voice Assistant

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Whisper](https://img.shields.io/badge/STT-faster--whisper-orange)](https://github.com/SYSTRAN/faster-whisper)
[![Piper](https://img.shields.io/badge/TTS-Piper-purple)](https://github.com/rhasspy/piper)

> A warm, fully conversational AI voice assistant — runs 100% locally on your GPU. No cloud. No subscriptions. Just you and Neo.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🎙️ **Audio** | Mumble / Mumla (Android compatible) via `pymumble_py3` |
| 🧠 **STT** | `faster-whisper` — `distil-medium.en` on CUDA float16 |
| 🗣️ **TTS** | Piper — `en_GB-jenny_dioco-medium` natural voice |
| 🤖 **LLM** | Local llama-server (9B model, adopts running Genesis stack) |
| 💬 **Persona** | Warm, concise, voice-optimised — no markdown, 1-2 sentences |
| 📝 **Transcripts** | Auto-saved JSON sessions to `data/transcripts/` |
| 🔇 **Smart silence** | Threshold-based VAD — stops cleanly after you finish speaking |

---

## 🏗️ Architecture

```
Android (Mumla)
      │  Mumble protocol
      ▼
 pymumble_py3  ──► faster-whisper (GPU) ──► LLM (llama-server)
                                                    │
                                              Piper TTS
                                                    │
                                         Audio back to Mumble
```

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/nyxxxtech-ai/neo-assistant
cd neo-assistant

# 2. Install deps (Genesis stack assumed running)
pip install -r requirements.txt

# 3. Edit config.yaml — set your LLM port, Mumble host, voice model path

# 4. Run
python neo_assistant.py
```

---

## ⚙️ Configuration (`config.yaml`)

```yaml
llm:
  server_port: 8080        # your llama-server port
  model_key: "9B"
  max_tokens: 60           # short = fast TTS

audio:
  mumble_host: "127.0.0.1"
  mumble_port: 64738
  whisper_model: "distil-medium.en"
  whisper_device: "cuda"

tts:
  voice_model: "~/piper_voices/en_GB-jenny_dioco-medium.onnx"
```

---

## 📋 Requirements

- Python 3.10+
- NVIDIA GPU (CUDA 12.x)
- Mumble server running locally
- llama-server running (Genesis stack)
- Piper voice model downloaded

```bash
pip install -r requirements.txt
```

---

## 🛑 Stopping Neo

Just say **"goodbye"**, **"exit"**, or **"quit"** — Neo will end the session cleanly.

---

## 📄 License

MIT © gurination1
