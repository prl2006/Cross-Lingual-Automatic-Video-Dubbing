
# Cross-Lingual Automatic Video Dubbing

A local, language- and topic-agnostic Python web application that transcribes foreign-language videos, translates them into English, synthesizes natural English narration, and aligns the audio back onto the original video.

## Features
- **Flexible Video Input:** Supports public video URLs via `yt-dlp` (up to 720p MP4) as well as local `.mp4` uploads.
- **Hardware-Aware ASR + VAD:** Uses `faster-whisper` (`CTranslate2`) with Silero Voice Activity Detection (`vad_filter=True`) to eliminate silence/music hallucinations, with automatic CUDA (`int8_float16`) and CPU (`int8`) fallback.
- **Decoupled Batch Translation:** Translates native transcripts into English in 15-line contextual batches via `GoogleTranslator`, backed by an automatic `MyMemoryTranslator` fallback with dynamic locale mapping (e.g., `ja` → `ja-JP`, `zh` → `zh-CN`).
- **Synchronized Neural TTS:** Synthesizes English speech asynchronously using `edge-tts` with adaptive speaking-rate estimation (`+0%`, `+10%`, `+20%`) and pitch-preserving FFmpeg `atempo` speed-fitting (up to `1.35x`) to prevent mid-word clipping.
- **Interactive Web UI:** Built with Gradio, displaying real-time progress, timestamped transcripts, model/voice selectors, optional domain context prompting, and pipeline diagnostics.

## Pipeline Architecture
1. **Video Acquisition:** Download via `yt-dlp` or load local upload.
2. **Audio Extraction:** Extract 16 kHz mono PCM WAV via FFmpeg (`imageio-ffmpeg`).
3. **ASR + Silero VAD:** Transcribe native speech with `faster-whisper`.
4. **Decoupled Batch NMT:** Translate to English via `GoogleTranslator` + `MyMemoryTranslator` fallback.
5. **Adaptive Neural TTS:** Generate English audio clips via `edge-tts`.
6. **Alignment & Muxing:** Align clips with `pydub` + FFmpeg `atempo`, then mux with the original video stream into `dubbed_video.mp4`.

## Tech Stack
- **ASR:** `faster-whisper`, `ctranslate2`
- **Translation:** `deep-translator` (`GoogleTranslator`, `MyMemoryTranslator`)
- **TTS:** `edge-tts`
- **Audio / Video Processing:** `imageio-ffmpeg`, `pydub`, `yt-dlp`
- **Web Interface:** `gradio`

## Installation & Quick Start
1. Clone the repository:
```bash
git clone [https://github.com/prl2006/Cross-Lingual-Automatic-Video-Dubbing.git](https://github.com/prl2006/Cross-Lingual-Automatic-Video-Dubbing.git)
cd Cross-Lingual-Automatic-Video-Dubbing
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
python app.py
```

4. Open `http://127.0.0.1:7860` in your browser.

## Future Enhancements
- Vocal separation (e.g., Demucs) to preserve original background music and sound effects.
- Multi-speaker diarization and zero-shot voice cloning (e.g., XTTS-v2 / F5-TTS).
- Downloadable `.srt` subtitle export and selectable multi-target output languages.
- Visual lip-synchronization for talking-head videos.
