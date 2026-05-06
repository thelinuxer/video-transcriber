#!/usr/bin/env python3
"""
Video Transcriber using Faster Whisper
Generates subtitles for videos in multiple languages
"""

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from faster_whisper import WhisperModel
import requests
try:
    import ctranslate2
    CTRANSLATE2_AVAILABLE = True
except ImportError:
    CTRANSLATE2_AVAILABLE = False

# inaSpeechSegmenter is imported lazily to control TensorFlow GPU usage
GENDER_DETECTION_AVAILABLE = None  # Will be set on first use


def format_timestamp(seconds):
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def get_gender_segments(video_path):
    """
    Run gender segmentation on video/audio file.
    Returns list of (label, start_time, end_time) tuples.
    Labels are 'male', 'female', 'music', 'noEnergy', etc.

    Note: Gender detection runs on CPU to preserve GPU memory for Whisper.
    """
    global GENDER_DETECTION_AVAILABLE

    # Force TensorFlow to use CPU BEFORE importing it
    # This preserves GPU memory for Whisper
    original_cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

    # Lazy import of inaSpeechSegmenter (which imports TensorFlow)
    if GENDER_DETECTION_AVAILABLE is None:
        try:
            from inaSpeechSegmenter import Segmenter as _Segmenter
            GENDER_DETECTION_AVAILABLE = True
        except ImportError:
            GENDER_DETECTION_AVAILABLE = False

    if not GENDER_DETECTION_AVAILABLE:
        print("Warning: inaSpeechSegmenter not available. Install with: pip install inaSpeechSegmenter")
        # Restore CUDA visibility
        if original_cuda_visible is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = original_cuda_visible
        else:
            del os.environ['CUDA_VISIBLE_DEVICES']
        return []

    print("Running gender detection (on CPU to preserve GPU memory for Whisper)...")
    from inaSpeechSegmenter import Segmenter
    segmenter = Segmenter()
    segments = segmenter(str(video_path))

    # Clear TensorFlow session and restore CUDA visibility for Whisper
    try:
        import tensorflow as tf
        tf.keras.backend.clear_session()
        import gc
        gc.collect()
    except Exception:
        pass

    # Restore CUDA visibility for Whisper
    if original_cuda_visible is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = original_cuda_visible
    else:
        del os.environ['CUDA_VISIBLE_DEVICES']

    return segments


def get_gender_for_segment(segment_start, segment_end, gender_segments):
    """
    Determine the dominant gender for a transcription segment.
    Returns 'male', 'female', or None if no speech detected.
    """
    if not gender_segments:
        return None

    male_overlap = 0.0
    female_overlap = 0.0

    for label, gs_start, gs_end in gender_segments:
        # Calculate overlap between transcription segment and gender segment
        overlap_start = max(segment_start, gs_start)
        overlap_end = min(segment_end, gs_end)
        overlap = max(0, overlap_end - overlap_start)

        if label == 'male':
            male_overlap += overlap
        elif label == 'female':
            female_overlap += overlap

    # Return dominant gender, or None if neither detected
    if male_overlap > female_overlap and male_overlap > 0:
        return 'male'
    elif female_overlap > male_overlap and female_overlap > 0:
        return 'female'
    elif male_overlap > 0:
        return 'male'
    elif female_overlap > 0:
        return 'female'
    return None


def format_text_with_color(text, gender, male_color, female_color):
    """Wrap text in font color tags based on gender."""
    if gender == 'male':
        return f'<font color="{male_color}">{text}</font>'
    elif gender == 'female':
        return f'<font color="{female_color}">{text}</font>'
    return text


def translate_with_ollama(text, source_lang, target_lang, ollama_model, ollama_url="http://localhost:11434"):
    """
    Translate text using a local Ollama model.

    Args:
        text: Text to translate
        source_lang: Source language name (e.g., 'Spanish', 'French')
        target_lang: Target language name (e.g., 'English', 'French')
        ollama_model: Ollama model name to use
        ollama_url: Ollama API URL

    Returns:
        Translated text or original text if translation fails
    """
    if not text.strip():
        return text

    prompt = f"""Translate the following text from {source_lang} to {target_lang}.
Only output the translation, nothing else. Do not add explanations or notes.

Text to translate:
{text}

Translation:"""

    try:
        response = requests.post(
            f"{ollama_url}/api/generate",
            json={
                "model": ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,  # Lower temperature for more consistent translations
                    "num_predict": len(text) * 3,  # Allow for expansion in translation
                }
            },
            timeout=60
        )
        response.raise_for_status()
        result = response.json()
        translated = result.get("response", "").strip()

        # Clean up common artifacts from LLM responses
        # Remove quotes if the entire response is quoted
        if translated.startswith('"') and translated.endswith('"'):
            translated = translated[1:-1]
        if translated.startswith("'") and translated.endswith("'"):
            translated = translated[1:-1]

        return translated if translated else text
    except Exception as e:
        print(f"Warning: Translation failed for segment: {e}")
        return text


def translate_segments_batch(segments_text, source_lang, target_lang, ollama_model, ollama_url="http://localhost:11434"):
    """
    Translate multiple segments in a batch for better context and efficiency.

    Args:
        segments_text: List of text segments to translate
        source_lang: Source language name
        target_lang: Target language name
        ollama_model: Ollama model name
        ollama_url: Ollama API URL

    Returns:
        List of translated texts
    """
    if not segments_text:
        return []

    # Process in batches of 10 segments for better context while avoiding context limits
    batch_size = 10
    translated_segments = []

    for i in range(0, len(segments_text), batch_size):
        batch = segments_text[i:i + batch_size]

        # Create numbered list for batch translation
        numbered_text = "\n".join([f"{j+1}. {text}" for j, text in enumerate(batch)])

        prompt = f"""Translate each numbered line from {source_lang} to {target_lang}.
Keep the same numbering. Only output the translations, nothing else.

{numbered_text}

Translations:"""

        try:
            response = requests.post(
                f"{ollama_url}/api/generate",
                json={
                    "model": ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "num_predict": len(numbered_text) * 3,
                    }
                },
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            response_text = result.get("response", "").strip()

            # Parse the numbered responses
            lines = response_text.split("\n")
            batch_translations = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # Remove numbering (e.g., "1. ", "1) ", "1: ")
                cleaned = re.sub(r'^\d+[\.\)\:]\s*', '', line)
                if cleaned:
                    batch_translations.append(cleaned)

            # If we got the right number of translations, use them
            if len(batch_translations) == len(batch):
                translated_segments.extend(batch_translations)
            else:
                # Fall back to individual translation
                print(f"Batch translation mismatch, falling back to individual translation for segments {i+1}-{i+len(batch)}")
                for text in batch:
                    translated_segments.append(
                        translate_with_ollama(text, source_lang, target_lang, ollama_model, ollama_url)
                    )
        except Exception as e:
            print(f"Warning: Batch translation failed, falling back to individual: {e}")
            for text in batch:
                translated_segments.append(
                    translate_with_ollama(text, source_lang, target_lang, ollama_model, ollama_url)
                )

        # Progress indicator for translation
        if (i + batch_size) % 50 == 0 or i + batch_size >= len(segments_text):
            print(f"Translated {min(i + batch_size, len(segments_text))}/{len(segments_text)} segments...")

    return translated_segments


# Language code to name mapping for better prompts
LANGUAGE_NAMES = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "pl": "Polish",
    "ru": "Russian", "ja": "Japanese", "ko": "Korean", "zh": "Chinese",
    "ar": "Arabic", "tr": "Turkish", "hi": "Hindi", "vi": "Vietnamese",
    "th": "Thai", "id": "Indonesian", "ms": "Malay", "sv": "Swedish",
    "da": "Danish", "no": "Norwegian", "fi": "Finnish", "cs": "Czech",
    "sk": "Slovak", "hu": "Hungarian", "ro": "Romanian", "bg": "Bulgarian",
    "uk": "Ukrainian", "he": "Hebrew", "el": "Greek", "ca": "Catalan",
}


def get_language_name(code):
    """Get full language name from code."""
    return LANGUAGE_NAMES.get(code, code.title())


HEX_COLOR_RE = re.compile(r'^#[0-9a-fA-F]{6}$')


def validate_hex_color(value):
    """argparse type for #RRGGBB hex colors."""
    if not HEX_COLOR_RE.match(value):
        raise argparse.ArgumentTypeError(
            f"Invalid hex color {value!r}; expected format '#RRGGBB'"
        )
    return value


def transcribe_video(video_path, output_path=None, model_size="large-v3",
                     language=None, target_language=None, device="cpu",
                     compute_type="int8", cache_dir=None, gender_colors=False,
                     male_color="#2ecc71", female_color="#e67e22",
                     ollama_model=None, ollama_url="http://localhost:11434"):
    """
    Transcribe video and generate SRT subtitle file

    Args:
        video_path: Path to video file
        output_path: Path to output SRT file (default: same as video with .srt extension)
        model_size: Whisper model size (tiny, base, small, medium, large-v3)
        language: Source language code (e.g., 'es', 'fr', 'de') or None for auto-detect
        target_language: Target language code for translation (e.g., 'en', 'fr'). If set, uses Ollama for translation
        device: 'cpu' or 'cuda'
        compute_type: Computation precision (int8, float16, float32)
        cache_dir: Directory containing pre-downloaded models (default: None)
        gender_colors: Enable gender-based coloring of subtitles
        male_color: Hex color for male speakers (default: #2ecc71 green)
        female_color: Hex color for female speakers (default: #e67e22 orange)
        ollama_model: Ollama model to use for translation (default: llama3.1:latest)
        ollama_url: Ollama API URL (default: http://localhost:11434)
    """
    video_path = Path(video_path)

    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        return False

    # Run gender detection if enabled
    gender_segments = []
    if gender_colors:
        gender_segments = get_gender_segments(video_path)
        if not GENDER_DETECTION_AVAILABLE:
            print("Error: Gender colors requested but inaSpeechSegmenter is not installed.")
            print("Install with: pip install inaSpeechSegmenter")
            return False
        if gender_segments:
            male_count = sum(1 for s in gender_segments if s[0] == 'male')
            female_count = sum(1 for s in gender_segments if s[0] == 'female')
            print(f"Gender detection complete: {male_count} male segments, {female_count} female segments")

    # Default output path
    if output_path is None:
        output_path = video_path.with_suffix('.srt')
    else:
        output_path = Path(output_path)

    # Set cache directory environment variable if provided
    if cache_dir:
        os.environ['HF_HOME'] = cache_dir
        os.environ['HUGGINGFACE_HUB_CACHE'] = cache_dir
        print(f"Using model cache: {cache_dir}")

    # Check GPU availability and adjust settings if needed
    if device == "cuda":
        if CTRANSLATE2_AVAILABLE:
            cuda_available = ctranslate2.get_cuda_device_count() > 0
            if not cuda_available:
                print("⚠️  Warning: CUDA device requested but no CUDA devices detected!")
                print("   To enable GPU support, you need to:")
                print("   1. Install CUDA Toolkit 12.x: sudo apt-get install nvidia-cuda-toolkit")
                print("   2. Or use CPU instead (remove --device cuda)")
                print("\n   Falling back to CPU for now...")
                device = "cpu"
                compute_type = "int8"
        else:
            print("⚠️  Warning: ctranslate2 not available for GPU check")
            print("   Attempting to use CUDA anyway...")

    print(f"Loading Whisper model: {model_size}")
    print(f"Device: {device}, Compute type: {compute_type}")

    if device == "cuda":
        print("🚀 Using GPU acceleration")
    else:
        print("💻 Using CPU (this will be slower)")

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as e:
        print(f"Error loading model: {e}")
        if "CUDA" in str(e):
            print("\n💡 GPU error detected. Try:")
            print("   1. Install CUDA toolkit: sudo apt-get install nvidia-cuda-toolkit")
            print("   2. Or use CPU mode (remove --device cuda)")
        return False

    print(f"Transcribing: {video_path}")
    if language:
        print(f"Source language: {language}")
    else:
        print("Source language: Auto-detect")
    if target_language:
        print(f"Target language: {target_language} (using Ollama: {ollama_model or 'llama3.1:latest'})")

    try:
        # Always transcribe (not translate) - we'll use Ollama for translation
        # Enable word_timestamps for more accurate timing
        segments, info = model.transcribe(
            str(video_path),
            language=language,
            task="transcribe",  # Always transcribe, never use Whisper's translate
            beam_size=5,
            word_timestamps=True,  # Enable word-level timestamps for better accuracy
            vad_filter=True,  # Voice activity detection
            vad_parameters=dict(
                min_silence_duration_ms=300,  # Reduced from 500ms for tighter segments
                speech_pad_ms=200,  # Padding around speech
                threshold=0.5,  # VAD threshold (higher = stricter)
            ),
            condition_on_previous_text=False,  # Prevents timestamp drift from context
        )

        detected_lang = info.language
        print(f"Detected language: {detected_lang} (probability: {info.language_probability:.2f})")

        # Collect all segments first (needed for batch translation)
        print("Processing segments...")
        segment_data = []
        for segment in segments:
            # Use word-level timestamps if available for more accurate boundaries
            if segment.words:
                # Use first word's start and last word's end for tighter timing
                start_time = segment.words[0].start
                end_time = segment.words[-1].end
            else:
                start_time = segment.start
                end_time = segment.end

            segment_data.append({
                'start': start_time,
                'end': end_time,
                'text': segment.text.strip()
            })

        print(f"Found {len(segment_data)} segments")

        # Translate if target language is specified and different from source
        if target_language and target_language != detected_lang:
            model_to_use = ollama_model or "llama3.1:latest"
            source_lang_name = get_language_name(detected_lang)
            target_lang_name = get_language_name(target_language)

            print(f"\nTranslating from {source_lang_name} to {target_lang_name}...")

            # Extract texts for batch translation
            texts = [seg['text'] for seg in segment_data]
            translated_texts = translate_segments_batch(
                texts, source_lang_name, target_lang_name, model_to_use, ollama_url
            )

            # Update segment data with translations
            for i, translated in enumerate(translated_texts):
                segment_data[i]['text'] = translated

            print("Translation complete!")

        # Generate SRT file
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, seg in enumerate(segment_data, start=1):
                # Write subtitle number
                f.write(f"{i}\n")

                # Write timestamp
                start_ts = format_timestamp(seg['start'])
                end_ts = format_timestamp(seg['end'])
                f.write(f"{start_ts} --> {end_ts}\n")

                # Get text and apply gender coloring if enabled
                text = seg['text']
                if gender_colors and gender_segments:
                    gender = get_gender_for_segment(seg['start'], seg['end'], gender_segments)
                    text = format_text_with_color(text, gender, male_color, female_color)

                # Write text
                f.write(f"{text}\n\n")

        print(f"\nSuccess! Subtitle file created: {output_path}")
        print(f"Total segments: {len(segment_data)}")
        return True

    except Exception as e:
        print(f"Error during transcription: {e}")
        return False


def main():
    # Default cache: $WHISPER_CACHE_DIR if set, else ~/.cache/whisper/models if it exists.
    # Falls back to None so faster-whisper uses its own default location.
    env_cache = os.environ.get('WHISPER_CACHE_DIR')
    if env_cache:
        default_cache = env_cache
    else:
        candidate = Path.home() / '.cache' / 'whisper' / 'models'
        default_cache = str(candidate) if candidate.exists() else None

    parser = argparse.ArgumentParser(
        description="Transcribe videos and generate subtitles using Whisper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-detect language and transcribe (no translation)
  python transcribe_video.py video.mp4

  # Transcribe and translate to English (auto-detects source language)
  python transcribe_video.py video.mp4 -t

  # Specify source language hint (improves accuracy)
  python transcribe_video.py video.mp4 -l es -t

  # Use a specific Ollama model for translation
  python transcribe_video.py video.mp4 -t --ollama-model qwen2.5:3b

  # Use different Whisper model size
  python transcribe_video.py video.mp4 --model medium

  # Custom output path
  python transcribe_video.py video.mp4 -o subtitles.srt

  # Use GPU
  python transcribe_video.py video.mp4 --device cuda --compute-type float16

  # Use custom cache directory
  python transcribe_video.py video.mp4 --cache-dir /path/to/models

  # Enable gender-based coloring (male=green, female=orange)
  python transcribe_video.py video.mp4 -g

  # Custom colors for gender
  python transcribe_video.py video.mp4 -g --male-color "#0000ff" --female-color "#ff00ff"

Supported languages: en, es, fr, de, it, pt, nl, pl, ru, ja, ko, zh, ar, tr, etc.
        """
    )

    parser.add_argument('video', help='Path to video file')
    parser.add_argument('-o', '--output', help='Output SRT file path')
    parser.add_argument('-m', '--model', default='large-v3',
                       choices=['tiny', 'base', 'small', 'medium', 'large-v3'],
                       help='Whisper model size (default: large-v3)')
    parser.add_argument('-l', '--language', help='Source language code (e.g., es, fr, de). Auto-detected if not specified')
    parser.add_argument('-t', '--translate', action='store_true',
                       help='Translate to English using Ollama (source language is auto-detected)')
    parser.add_argument('--ollama-model', default='llama3.1:latest',
                       help='Ollama model to use for translation (default: llama3.1:latest)')
    parser.add_argument('--ollama-url', default='http://localhost:11434',
                       help='Ollama API URL (default: http://localhost:11434)')
    parser.add_argument('--device', default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device to use (default: cpu)')
    parser.add_argument('--compute-type', default='int8',
                       choices=['int8', 'float16', 'float32'],
                       help='Compute precision (default: int8)')
    parser.add_argument('--cache-dir', default=default_cache,
                       help='Directory containing pre-downloaded models (default: OpenWebUI cache if available)')
    parser.add_argument('-g', '--gender-colors', action='store_true',
                       help='Enable gender-based coloring (male=green, female=orange)')
    parser.add_argument('--male-color', default='#2ecc71', type=validate_hex_color,
                       help='Hex color for male speakers (default: #2ecc71 green)')
    parser.add_argument('--female-color', default='#e67e22', type=validate_hex_color,
                       help='Hex color for female speakers (default: #e67e22 orange)')

    args = parser.parse_args()

    # If --translate is set, target language is English
    target_language = "en" if args.translate else None

    success = transcribe_video(
        video_path=args.video,
        output_path=args.output,
        model_size=args.model,
        language=args.language,
        target_language=target_language,
        device=args.device,
        compute_type=args.compute_type,
        cache_dir=args.cache_dir,
        gender_colors=args.gender_colors,
        male_color=args.male_color,
        female_color=args.female_color,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
