# VoiceDrop

> **Stop losing your tone, pauses, and nuance to Speech-to-Text.**  
> Hit a mouse side button (or hotkey), speak naturally at your own pace, and drag-and-drop (or `Ctrl+V`) the lightweight audio card straight into Gemini, ChatGPT, or any multimodal AI chat — with optional 100% offline local STT built in.

[中文文档](./README.md)

---

## Why VoiceDrop?

Most voice-for-AI utilities force a lossy **Audio → Text (ASR) → LLM** pipeline:
1. **Transcription mistakes** on jargon, code terms, and mixed languages.
2. **Awkward VAD cut-offs** whenever you pause 2 seconds to think.
3. **Zero tone or prosody** — emphasis, sarcasm, hesitation, and urgency vanish in plain text.

Modern multimodal AIs can listen directly to raw audio. **VoiceDrop** gives you a frictionless desktop floating orb to record and drop native audio straight into *any* browser or desktop AI chatbox — and switch back to local offline speech-to-text whenever you're in a text-only app.

---

## Highlights

- **Audio Mode (Zero-Model, Instant Startup)**
  - Toggle-to-record via mouse side button or custom global hotkey — pause and think as long as you want.
  - Compresses cleanly to lightweight MP3 (~8 KB/sec via `ffmpeg`, auto-fallback to WAV).
  - **Native Windows Shell Drag-and-Drop (`SHDoDragDrop`)** straight from the floating card into Chrome, Edge, Electron, or desktop apps.
  - Automatic **`CF_HDROP` file clipboard copy** so `Ctrl+V` works immediately in supported chatboxes.
  - Built-in inline playback (`▶`), one-click on-demand transcription, and auto-pruning (keeps latest 20 clips).
- **Text Mode (Optional, 100% Offline)**
  - Local SenseVoice ONNX + Silero VAD + custom hotword dictionary + optional OpenAI-compatible/Ollama polishing.
- **Ultra-Lightweight & Private**
  - Pure Python + Win32 native APIs. No Electron bloat, no accounts, no cloud lock-in.

---

## Quick Start (Windows 10 / 11)

### Option 1: Portable Release (Recommended)
Download `VoiceDrop-v1.0.0-win64.zip` from [Releases](https://github.com/weny7169-art/VoiceDrop/releases), unzip, and run `VoiceDrop.exe` (zero ML models required for Audio Mode).

### Option 2: Run from Source (Audio Mode Only)
```bash
pip install -r requirements.txt
python app.py
```
*(Optional: install `ffmpeg` on `PATH` for compact MP3 output; otherwise VoiceDrop saves WAV automatically.)*

### With Local Offline Text Mode
```bash
pip install -r requirements-stt.txt
cp config.example.json config.json
# Set your local SenseVoice & Silero VAD model paths in config.json
python app.py
```

---

## License

[MIT](./LICENSE)
