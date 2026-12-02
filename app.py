import asyncio
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

if sys.platform == "win32":
    nvidia_dir = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    for sub in ("cublas/bin", "cudnn/bin"):
        dll_dir = nvidia_dir / sub
        if dll_dir.is_dir():
            os.add_dll_directory(str(dll_dir))
            os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")

import ctranslate2
import edge_tts
import gradio as gr
import imageio_ffmpeg
import yt_dlp
from deep_translator import GoogleTranslator, MyMemoryTranslator
from faster_whisper import WhisperModel
from pydub import AudioSegment

print("RUNNING APP:", Path(__file__).resolve())


# --------------------------------------------------
# CONFIGURATION & HARDWARE AUTO-DETECTION
# --------------------------------------------------

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
AudioSegment.converter = FFMPEG
AudioSegment.ffprobe = FFMPEG

DEFAULT_VOICE = "en-US-AriaNeural"
MODEL_SIZE = "medium"


def detect_default_hardware():
    try:
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "int8_float16"
    except Exception:
        pass
    return "cpu", "int8"


AUTO_DEVICE, AUTO_COMPUTE = detect_default_hardware()
DEVICE = os.getenv("WHISPER_DEVICE", AUTO_DEVICE)
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", AUTO_COMPUTE)

VOICE_OPTIONS = [
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-GB-SoniaNeural",
    "en-GB-RyanNeural",
    "en-AU-NatashaNeural",
]

MODEL_OPTIONS = [
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3-turbo",
]


# --------------------------------------------------
# FFMPEG HELPER
# --------------------------------------------------

def run_ffmpeg(args):
    command = [FFMPEG] + args

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg failed:\n" + result.stderr[-2500:]
        )


# --------------------------------------------------
# DOWNLOAD VIDEO FROM A URL
# --------------------------------------------------

def download_video(url, output_folder):
    if not url or not url.strip():
        raise ValueError("Please provide a video URL.")

    url = url.strip()

    output_template = str(
        Path(output_folder) / "source_video.%(ext)s"
    )

    options = {
        "format": "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 10,
        "fragment_retries": 10,
        "socket_timeout": 60,
        "source_address": "0.0.0.0",
        "ffmpeg_location": FFMPEG,
    }

    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            downloader.download([url])

    except Exception as error:
        raise RuntimeError(
            "Could not download the video. Check the URL and "
            "make sure the video is publicly accessible.\n\n"
            f"Details: {error}"
        ) from error

    candidates = [
        path for path in Path(output_folder).glob("source_video.*")
        if path.is_file()
        and not path.name.endswith((".part", ".ytdl"))
    ]

    if not candidates:
        raise RuntimeError(
            "The download finished, but no video file was found."
        )

    candidates.sort(
        key=lambda path: path.suffix.lower() != ".mp4"
    )

    return str(candidates[0])


# --------------------------------------------------
# EXTRACT AUDIO
# --------------------------------------------------

def extract_audio(video_path, audio_path):
    run_ffmpeg([
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(audio_path),
    ])


# --------------------------------------------------
# TRANSCRIBE (WITH VAD) AND BATCH-TRANSLATE TO ENGLISH
# --------------------------------------------------

def resolve_mymemory_lang(whisper_lang):
    """Maps a 2-letter Whisper language code (e.g. 'ja') to MyMemory's locale format (e.g. 'ja-JP')."""
    if not whisper_lang:
        return "auto"
    try:
        supported_codes = (
            MyMemoryTranslator(source="en-GB", target="en-GB")
            .get_supported_languages(as_dict=True)
            .values()
        )
        prefix = f"{whisper_lang.lower()}-"
        for code in supported_codes:
            if code.lower().startswith(prefix):
                return code
    except Exception:
        pass
    return "auto"


def transcribe_translate(
    audio_path,
    model_size,
    device,
    compute_type,
    context_prompt,
    progress,
):
    if device == "cpu" and compute_type in ("float16", "int8_float16"):
        compute_type = "int8"

    progress(0.15, desc=f"Loading Whisper ({model_size} on {device}/{compute_type})...")

    try:
        model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )
    except Exception as cuda_err:
        if device == "cuda":
            print(f"CUDA initialization failed ({cuda_err}), falling back to CPU int8...")
            device = "cpu"
            compute_type = "int8"
            model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
            )
        else:
            raise

    progress(0.25, desc="Transcribing speech with VAD...")

    clean_prompt = (context_prompt or "").strip() or None

    segments, info = model.transcribe(
        str(audio_path),
        task="transcribe",
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        initial_prompt=clean_prompt,
    )

    raw_segments = [
        {"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
        for s in segments
        if s.text.strip()
    ]

    if not raw_segments:
        raise RuntimeError(
            "No speech was detected. Try a different video or Whisper model."
        )

    # Skip translation if the source video is already in English
    if info.language == "en":
        return raw_segments, info, device, compute_type

    progress(0.32, desc="Translating transcript to English...")

    translated_segments = []
    batch_size = 15
    mymemory_lang = None

    for i in range(0, len(raw_segments), batch_size):
        batch = raw_segments[i : i + batch_size]
        joined_text = "\n".join(item["text"] for item in batch)
        translated_lines = None

        # Try GoogleTranslator first (1 request for the whole batch)
        try:
            result = GoogleTranslator(source="auto", target="en").translate(joined_text)
            lines = [line.strip() for line in result.splitlines() if line.strip()]
            if len(lines) == len(batch):
                translated_lines = lines
        except Exception as e:
            print(f"Google batch translation rate-limited: {e}")

        # Fallback: MyMemoryTranslator (auto-maps any Whisper language code)
        if translated_lines is None:
            print("Switching to MyMemoryTranslator fallback...")
            if mymemory_lang is None:
                mymemory_lang = resolve_mymemory_lang(info.language)
            fallback = MyMemoryTranslator(source=mymemory_lang, target="en-GB")
            translated_lines = []
            for item in batch:
                try:
                    translated_lines.append(fallback.translate(item["text"]))
                    time.sleep(0.3)
                except Exception as e2:
                    print(f"Fallback failed for {item['start']:.2f}s: {e2}")
                    translated_lines.append(item["text"])

        for item, en_text in zip(batch, translated_lines):
            translated_segments.append({
                "start": item["start"],
                "end": item["end"],
                "text": en_text,
            })

        time.sleep(0.5)

    return translated_segments, info, device, compute_type


# --------------------------------------------------
# GENERATE ENGLISH SPEECH (SINGLE EVENT LOOP)
# --------------------------------------------------

def estimate_speech_rate(text, slot_duration_sec):
    """Slightly increases speech speed if English word count is dense for the slot."""
    if slot_duration_sec <= 0:
        return "+0%"
    words = len(text.split())
    words_per_sec = words / slot_duration_sec
    if words_per_sec > 3.2:
        return "+20%"
    elif words_per_sec > 2.5:
        return "+10%"
    return "+0%"


async def synthesize_one(text, voice, rate, output_path, retries=3):
    for attempt in range(retries):
        try:
            communicator = edge_tts.Communicate(
                text=text,
                voice=voice,
                rate=rate,
            )
            await communicator.save(str(output_path))
            return
        except Exception:
            if attempt == retries - 1:
                raise
            await asyncio.sleep(1.0 * (attempt + 1))


async def _synthesize_all(segments, voice, work_dir, progress):
    audio_files = []
    total = len(segments)
    succeeded = 0

    for index, segment in enumerate(segments):
        output_path = Path(work_dir) / f"speech_{index:04d}.mp3"

        clean_text = re.sub(r"\[.*?\]|\(.*?\)", "", segment["text"])
        clean_text = re.sub(r"[^\x20-\x7E]", " ", clean_text).strip()

        if not re.search(r"[a-zA-Z0-9]", clean_text):
            print(f"Skipping non-speech segment {index}: {segment['text']!r}")
            audio_files.append(None)
            continue

        if index + 1 < total:
            slot_sec = max(0.5, segments[index + 1]["start"] - segment["start"])
        else:
            slot_sec = max(0.5, segment["end"] - segment["start"])

        rate = estimate_speech_rate(clean_text, slot_sec)

        try:
            await synthesize_one(clean_text, voice, rate, output_path)
            audio_files.append(str(output_path))
            succeeded += 1
        except Exception as e:
            print(f"Warning: edge-tts skipped segment {index} ({clean_text!r}): {e}")
            audio_files.append(None)

        progress(
            0.40 + 0.30 * ((index + 1) / total),
            desc=f"Generating English speech: {index + 1}/{total}",
        )

    if succeeded == 0:
        raise RuntimeError(
            "Edge TTS could not generate audio for any segment. "
            "Check your internet connection, disable any VPN, or try a different voice."
        )

    return audio_files


def synthesize_segments(segments, voice, work_dir, progress):
    return asyncio.run(
        _synthesize_all(segments, voice, work_dir, progress)
    )


# --------------------------------------------------
# ALIGN GENERATED SPEECH TO TIMESTAMPS (WITH ATEMPO)
# --------------------------------------------------

def speed_fit_audio(input_path, speed_factor, output_path):
    """Smoothly compresses audio duration using FFmpeg atempo without pitch distortion."""
    run_ffmpeg([
        "-y",
        "-i", str(input_path),
        "-filter:a", f"atempo={speed_factor:.3f}",
        "-ac", "1",
        "-ar", "24000",
        str(output_path),
    ])


def assemble_timeline(
    segments,
    audio_files,
    original_audio_path,
    output_audio_path,
    work_dir,
):
    original_audio = AudioSegment.from_file(
        str(original_audio_path)
    )

    total_duration = len(original_audio)

    timeline = AudioSegment.silent(
        duration=total_duration,
        frame_rate=24000,
    ).set_channels(1)

    for index, segment in enumerate(segments):
        if not audio_files[index]:
            continue

        start_ms = max(0, int(segment["start"] * 1000))

        if start_ms >= total_duration:
            continue

        if index + 1 < len(segments):
            next_start_ms = int(segments[index + 1]["start"] * 1000)
            hard_limit_ms = min(total_duration, next_start_ms + 150)
        else:
            hard_limit_ms = total_duration

        available_ms = hard_limit_ms - start_ms

        if available_ms <= 0:
            continue

        speech = AudioSegment.from_file(
            audio_files[index]
        ).set_channels(1)

        # Smoothly speed-fit overflowing clips with atempo (capped at 1.35x)
        if len(speech) > available_ms:
            speed_factor = min(len(speech) / available_ms, 1.35)
            fitted_path = Path(work_dir) / f"fitted_{index:04d}.wav"
            try:
                speed_fit_audio(audio_files[index], speed_factor, fitted_path)
                speech = AudioSegment.from_file(str(fitted_path)).set_channels(1)
            except Exception as e:
                print(f"atempo fallback for segment {index}: {e}")

        # Gentle fade-out only if still slightly over the 1.35x cap
        if len(speech) > available_ms:
            speech = speech[:available_ms].fade_out(min(60, available_ms))

        timeline = timeline.overlay(
            speech,
            position=start_ms,
        )

    timeline.export(
        str(output_audio_path),
        format="wav",
    )


# --------------------------------------------------
# COMBINE VIDEO AND DUBBED AUDIO
# --------------------------------------------------

def mux_video(video_path, audio_path, output_path):
    run_ffmpeg([
        "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(output_path),
    ])


# --------------------------------------------------
# MAIN VIDEO DUBBING PIPELINE
# --------------------------------------------------

def process_video(
    video_url,
    uploaded_video,
    voice,
    model_size,
    device,
    compute_type,
    context_prompt,
    progress=gr.Progress(),
):
    video_url = (video_url or "").strip()

    if not video_url and not uploaded_video:
        raise gr.Error(
            "Please paste a video URL or upload a video file."
        )

    source_type = "URL" if video_url else "upload"
    output_path = Path.cwd() / "dubbed_video.mp4"

    try:
        with tempfile.TemporaryDirectory(
            prefix="video_dubbing_"
        ) as temporary_folder:

            work_dir = Path(temporary_folder)

            # Step 1: Obtain the source video.
            progress(0.03, desc="Preparing the source video...")

            if source_type == "URL":
                video_path = download_video(video_url, work_dir)
            else:
                video_path = Path(uploaded_video)
                if not video_path.is_file():
                    raise RuntimeError(
                        "The uploaded video file could not be found."
                    )

            # Step 2: Extract speech audio.
            progress(0.10, desc="Extracting audio from video...")

            original_audio_path = work_dir / "original_audio.wav"
            extract_audio(video_path, original_audio_path)

            # Step 3: Transcribe and translate to English.
            segments, info, active_device, active_compute = transcribe_translate(
                original_audio_path,
                model_size,
                device,
                compute_type,
                context_prompt,
                progress,
            )
            print("TRANSCRIPTION & TRANSLATION COMPLETE")
            print("FIRST SEGMENT:", segments[0]["text"])

            # Step 4: Generate English speech.
            audio_files = synthesize_segments(
                segments,
                voice,
                work_dir,
                progress,
            )

            # Step 5: Place speech at its corresponding timestamps.
            progress(0.75, desc="Aligning English speech...")

            dubbed_audio_path = work_dir / "dubbed_audio.wav"
            assemble_timeline(
                segments,
                audio_files,
                original_audio_path,
                dubbed_audio_path,
                work_dir,
            )

            # Step 6: Combine the English audio with the video.
            progress(0.90, desc="Creating the dubbed video...")
            mux_video(video_path, dubbed_audio_path, output_path)

            transcript = "\n".join(
                f"[{item['start']:.2f}s - {item['end']:.2f}s] {item['text']}"
                for item in segments
            )

            info_text = (
                f"Source language detected: {info.language}\n"
                f"Language detection probability: {info.language_probability:.2f}\n"
                f"Speech segments processed: {len(segments)}\n"
                f"Selected voice: {voice}\n"
                f"Whisper model: {model_size}\n"
                f"Active device / compute: {active_device} ({active_compute})\n\n"
                "Notes:\n"
                "- Original audio track is replaced by the synthesized English narration.\n"
                "- VAD filtering is enabled to prevent silence/music hallucinations.\n"
                "- Batch translation with automatic fallback prevents rate-limit errors.\n"
                "- Overflowing lines are smoothly speed-fitted (up to 1.35x) via FFmpeg atempo.\n"
                "- Lip movements are not synchronized to the new speech."
            )

            progress(1.0, desc="Dubbing complete!")

            return str(output_path), transcript, info_text

    except gr.Error:
        raise

    except Exception as error:
        raise gr.Error(f"Dubbing failed:\n{error}") from error


# --------------------------------------------------
# GRADIO INTERFACE
# --------------------------------------------------

with gr.Blocks(title="Automatic Video Dubbing") as demo:

    gr.Markdown(
        """
        # 🎬 Cross-Lingual Automatic Video Dubbing

        Paste a supported public video URL or upload a video in any language.
        The application transcribes the speech with VAD, translates it into English,
        generates natural English narration, and syncs it with the video.
        """
    )

    with gr.Row():
        with gr.Column():
            video_url = gr.Textbox(
                label="Video URL",
                placeholder="Paste a supported video link here...",
                info="If both a URL and upload are provided, the URL takes priority.",
            )

            uploaded_video = gr.Video(
                label="Or upload a video",
                sources=["upload"],
                format="mp4",
            )

            voice = gr.Dropdown(
                choices=VOICE_OPTIONS,
                value=DEFAULT_VOICE,
                label="English dubbing voice",
            )

            model_size = gr.Dropdown(
                choices=MODEL_OPTIONS,
                value=MODEL_SIZE,
                label="Whisper model",
            )

            device = gr.Dropdown(
                choices=["cuda", "cpu"],
                value=DEVICE,
                label="Processing device",
            )

            compute_type = gr.Dropdown(
                choices=["float16", "int8_float16", "int8"],
                value=COMPUTE_TYPE,
                label="Compute type",
            )

            context_prompt = gr.Textbox(
                label="Topic / Context (Optional)",
                placeholder="Leave blank for general videos, or add domain keywords...",
                info="Optional hint to help Whisper recognize specialized terminology.",
            )

            start_button = gr.Button(
                "Generate Dubbed Video",
                variant="primary",
            )

        with gr.Column():
            output_video = gr.Video(
                label="English Dubbed Video",
            )

            transcript_output = gr.Textbox(
                label="Translated English Transcript",
                lines=12,
            )

            info_output = gr.Textbox(
                label="Processing Information",
                lines=10,
            )

    start_button.click(
        fn=process_video,
        inputs=[
            video_url,
            uploaded_video,
            voice,
            model_size,
            device,
            compute_type,
            context_prompt,
        ],
        outputs=[
            output_video,
            transcript_output,
            info_output,
        ],
    )


if __name__ == "__main__":
    demo.queue().launch()
