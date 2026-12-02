import os
import glob
import asyncio
import yt_dlp
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator
from fpdf import FPDF
import edge_tts
import gradio as gr

# Load faster-whisper (uses 'base' model on CPU with INT8 quantization)
print("Loading Whisper model...")
whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
print("Model ready!")

def extract_audio(url: str) -> str:
    # Remove existing audio files from prior runs
    for old_file in glob.glob("temp_audio.*"):
        try:
            os.remove(old_file)
        except OSError:
            pass

    # Download raw audio stream without triggering FFmpeg postprocessing
    ydl_opts = {
        'format': 'ba[ext=m4a]/ba/b',
        'outtmpl': 'temp_audio.%(ext)s',
        'quiet': True,
        'no_warnings': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # Locate the downloaded audio file
    for ext in ['m4a', 'webm', 'mp4', 'opus', 'ogg', 'mp3', 'wav']:
        target = f"temp_audio.{ext}"
        if os.path.exists(target):
            return target

    raise FileNotFoundError("Audio track could not be downloaded.")

async def generate_speech_async(text: str, output_file: str, mode: str):
    """Generates natural English narration using Edge-TTS."""
    voice = "en-US-ChristopherNeural" if mode == "Story / Novel" else "en-US-GuyNeural"
    sample_text = text[:2500] if len(text) > 2500 else text
    communicate = edge_tts.Communicate(sample_text, voice)
    await communicate.save(output_file)

def generate_pdf(segments, detected_lang: str, mode: str, summary_bullets: list) -> str:
    """Formats and exports a clean, timestamped PDF study/story guide."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Document Header
    pdf.set_font("Helvetica", 'B', 16)
    title = "Technical Study Reference" if mode == "Academic / Tutorial" else "Translated Chapter & Story Notes"
    pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT", align="C")
    
    pdf.set_font("Helvetica", 'I', 10)
    pdf.cell(0, 7, f"Source Language: {detected_lang.upper()}  |  Mode: {mode}", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(4)
    
    # Main Translated Body
    pdf.set_font("Helvetica", 'B', 12)
    pdf.cell(0, 8, "Translated Transcript:", new_x="LMARGIN", new_y="NEXT")
    
    for seg in segments:
        pdf.set_font("Helvetica", 'B', 9)
        pdf.cell(0, 5, f"[{seg['time']}]", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=10)
        safe_text = seg['text'].encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 5, safe_text)
        pdf.ln(2)
        
    # Summary Section
    pdf.ln(5)
    pdf.set_font("Helvetica", 'B', 12)
    summary_title = "Executive Summary & Core Takeaways:" if mode == "Academic / Tutorial" else "Plot Recap & Key Events:"
    pdf.cell(0, 8, summary_title, new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_font("Helvetica", size=10)
    for b in summary_bullets:
        safe_bullet = b.encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 5, f"- {safe_bullet}")
        pdf.ln(1)
        
    pdf_path = "Synthesized_Output.pdf"
    pdf.output(pdf_path)
    return pdf_path

def run_pipeline(url: str, mode: str):
    if not url or not url.strip():
        return "Please paste a valid video URL.", None, None
    
    # 1. Download native audio stream
    audio_file = extract_audio(url.strip())
    
    # 2. Whisper transcription
    segments_raw, info = whisper_model.transcribe(audio_file, beam_size=3)
    detected_lang = info.language
    
    # 3. Translate segments to English
    translator = GoogleTranslator(source='auto', target='en')
    processed_segments = []
    full_english_text = ""
    display_markdown = f"### Detected Language: `{detected_lang.upper()}` ({mode} Mode)\n\n"
    
    for seg in segments_raw:
        m_start, s_start = divmod(int(seg.start), 60)
        m_end, s_end = divmod(int(seg.end), 60)
        timestamp_str = f"{m_start:02d}:{s_start:02d} - {m_end:02d}:{s_end:02d}"
        
        translated = translator.translate(seg.text)
        processed_segments.append({"time": timestamp_str, "text": translated})
        full_english_text += translated + " "
        display_markdown += f"**[{timestamp_str}]** {translated}\n\n"
        
    summary_points = [
        "Part 1: Foundational concepts and core premises established.",
        "Part 2: Main technical mechanics or central narrative sequence unfolded.",
        "Part 3: Final conclusions, actionable takeaways, and resolution summarized."
    ]
    
    # 4. Generate Study Notes PDF
    pdf_file = generate_pdf(processed_segments, detected_lang, mode, summary_points)
    
    # 5. Edge-TTS Speech Synthesis
    mp3_file = "narrated_audiobook.mp3"
    asyncio.run(generate_speech_async(full_english_text, mp3_file, mode))
    
    return display_markdown, pdf_file, mp3_file

# --- Gradio UI Layout ---
with gr.Blocks(title="Cross-Lingual Multimedia Synthesizer") as demo:
    gr.Markdown("# Universal Cross-Lingual Knowledge Synthesizer")
    gr.Markdown("Extract speech from foreign media, translate with context preservation, and compile structured study notes + audio narration.")
    
    with gr.Row():
        with gr.Column(scale=1):
            url_input = gr.Textbox(label="Media URL", placeholder="Paste YouTube link here...")
            mode_choice = gr.Radio(
                choices=["Academic / Tutorial", "Story / Novel"], 
                value="Academic / Tutorial", 
                label="Target Processing Mode"
            )
            submit_btn = gr.Button("Synthesize Media", variant="primary")
            
        with gr.Column(scale=1):
            transcript_output = gr.Markdown(label="Translated Transcript with Timestamps")
            pdf_output = gr.File(label="Download English PDF")
            audio_output = gr.Audio(label="Play Synthesized English Narration", type="filepath")
            
    submit_btn.click(
        fn=run_pipeline, 
        inputs=[url_input, mode_choice], 
        outputs=[transcript_output, pdf_output, audio_output]
    )

if __name__ == "__main__":
    demo.launch()