#!/usr/bin/env python3
"""
Video Transcriber using Faster Whisper
Generates subtitles for videos in multiple languages
"""

import argparse
import os
import sys
from pathlib import Path
from faster_whisper import WhisperModel
try:
    import ctranslate2
    CTRANSLATE2_AVAILABLE = True
except ImportError:
    CTRANSLATE2_AVAILABLE = False


def format_timestamp(seconds):
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def transcribe_video(video_path, output_path=None, model_size="large-v3",
                     language=None, task="transcribe", device="cpu",
                     compute_type="int8", cache_dir=None):
    """
    Transcribe video and generate SRT subtitle file

    Args:
        video_path: Path to video file
        output_path: Path to output SRT file (default: same as video with .srt extension)
        model_size: Whisper model size (tiny, base, small, medium, large-v3)
        language: Source language code (e.g., 'es', 'fr', 'de') or None for auto-detect
        task: 'transcribe' or 'translate' (translate converts to English)
        device: 'cpu' or 'cuda'
        compute_type: Computation precision (int8, float16, float32)
        cache_dir: Directory containing pre-downloaded models (default: None)
    """
    video_path = Path(video_path)

    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        return False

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
        print(f"Language: {language}")
    else:
        print("Language: Auto-detect")
    print(f"Task: {task}")

    try:
        segments, info = model.transcribe(
            str(video_path),
            language=language,
            task=task,
            beam_size=5,
            vad_filter=True,  # Voice activity detection
            vad_parameters=dict(min_silence_duration_ms=500)
        )

        print(f"Detected language: {info.language} (probability: {info.language_probability:.2f})")

        # Generate SRT file
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(segments, start=1):
                # Write subtitle number
                f.write(f"{i}\n")

                # Write timestamp
                start_time = format_timestamp(segment.start)
                end_time = format_timestamp(segment.end)
                f.write(f"{start_time} --> {end_time}\n")

                # Write text
                f.write(f"{segment.text.strip()}\n\n")

                # Progress indicator
                if i % 10 == 0:
                    print(f"Processed {i} segments...")

        print(f"\nSuccess! Subtitle file created: {output_path}")
        print(f"Total segments: {i}")
        return True

    except Exception as e:
        print(f"Error during transcription: {e}")
        return False


def main():
    # Default to OpenWebUI cache directory if it exists
    default_cache = '/home/atoulan/ollama_openui/data/cache/whisper/models'
    if not os.path.exists(default_cache):
        default_cache = None

    parser = argparse.ArgumentParser(
        description="Transcribe videos and generate subtitles using Whisper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-detect language and transcribe
  python transcribe_video.py video.mp4

  # Specify language
  python transcribe_video.py video.mp4 -l es

  # Translate to English
  python transcribe_video.py video.mp4 -l fr --task translate

  # Use different model size
  python transcribe_video.py video.mp4 --model medium

  # Custom output path
  python transcribe_video.py video.mp4 -o subtitles.srt

  # Use GPU
  python transcribe_video.py video.mp4 --device cuda --compute-type float16

  # Use custom cache directory
  python transcribe_video.py video.mp4 --cache-dir /path/to/models

Supported languages: en, es, fr, de, it, pt, nl, pl, ru, ja, ko, zh, ar, tr, etc.
        """
    )

    parser.add_argument('video', help='Path to video file')
    parser.add_argument('-o', '--output', help='Output SRT file path')
    parser.add_argument('-m', '--model', default='large-v3',
                       choices=['tiny', 'base', 'small', 'medium', 'large-v3'],
                       help='Whisper model size (default: large-v3)')
    parser.add_argument('-l', '--language', help='Source language code (e.g., es, fr, de)')
    parser.add_argument('--task', default='transcribe',
                       choices=['transcribe', 'translate'],
                       help='Task: transcribe (default) or translate to English')
    parser.add_argument('--device', default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device to use (default: cpu)')
    parser.add_argument('--compute-type', default='int8',
                       choices=['int8', 'float16', 'float32'],
                       help='Compute precision (default: int8)')
    parser.add_argument('--cache-dir', default=default_cache,
                       help='Directory containing pre-downloaded models (default: OpenWebUI cache if available)')

    args = parser.parse_args()

    success = transcribe_video(
        video_path=args.video,
        output_path=args.output,
        model_size=args.model,
        language=args.language,
        task=args.task,
        device=args.device,
        compute_type=args.compute_type,
        cache_dir=args.cache_dir
    )

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
