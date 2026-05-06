# Video Transcriber

Generate SRT subtitles for videos in 90+ languages using [faster-whisper](https://github.com/SYSTRAN/faster-whisper), with optional translation via a local [Ollama](https://ollama.com/) model and optional gender-based subtitle coloring via [inaSpeechSegmenter](https://github.com/ina-foss/inaSpeechSegmenter).

## Features

- **Transcription**: faster-whisper backend with VAD filtering and word-level timestamps for tight subtitle timing.
- **90+ languages**: auto-detect or specify the source language.
- **Local translation via Ollama**: translate subtitles to any target language using a local LLM (default target: English) — no cloud API calls.
- **Gender-based coloring**: optionally tint male/female speaker lines with custom hex colors (uses inaSpeechSegmenter).
- **Configurable model sizes**: tiny, base, small, medium, large-v3.
- **GPU acceleration**: optional CUDA support (10-20x faster than CPU).
- **Batch mode**: a helper script transcribes every video in a directory tree, skipping ones that already have an `.srt`.

## Requirements

- Python 3.9+
- `ffmpeg` on your `PATH`
- (Optional) An NVIDIA GPU with the CUDA toolkit installed — see [GPU_SETUP.md](GPU_SETUP.md)
- (Optional) A running [Ollama](https://ollama.com/) instance for translation
- (Optional) `inaSpeechSegmenter` (already in `requirements.txt`) for gender coloring

## Setup

The bundled `setup.sh` (idempotent; safe to re-run) handles system packages, the virtual environment, and Python dependencies. On Debian/Ubuntu it installs `python3-venv`, `python3-pip`, and `ffmpeg` via `apt`; on other distros it skips system packages and tells you what's missing.

```bash
./setup.sh                          # base install
./setup.sh --with-gpu               # also installs nvidia-cuda-toolkit
./setup.sh --with-ollama            # also installs Ollama and pulls llama3.1:latest
./setup.sh --with-gpu --with-ollama # everything
```

Or manually:

```bash
sudo apt-get install python3-venv python3-pip ffmpeg
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

To use a different default Ollama model with `--with-ollama`, set `OLLAMA_MODEL`:

```bash
OLLAMA_MODEL=qwen2.5:3b ./setup.sh --with-ollama
```

## Usage

Activate the virtual environment first (or use `./run_transcribe.sh`, which does it for you and also sets `LD_LIBRARY_PATH` for system CUDA libraries):

```bash
source venv/bin/activate
```

### Basic examples

```bash
# Auto-detect language and transcribe
python transcribe_video.py video.mp4

# Specify the source language (skips auto-detection, slightly faster + more accurate)
python transcribe_video.py video.mp4 -l es

# Transcribe and translate to English using a local Ollama model
python transcribe_video.py video.mp4 -t

# Use a specific Ollama model for translation
python transcribe_video.py video.mp4 -t --ollama-model qwen2.5:3b

# Use a smaller/faster Whisper model
python transcribe_video.py video.mp4 --model medium

# Custom output path
python transcribe_video.py video.mp4 -o my_subtitles.srt

# Use GPU for faster processing
python transcribe_video.py video.mp4 --device cuda --compute-type float16

# Color male speakers green and female speakers orange
python transcribe_video.py video.mp4 -g

# Custom gender colors
python transcribe_video.py video.mp4 -g --male-color "#0000ff" --female-color "#ff00ff"
```

### Batch mode

`batch_transcribe.sh` walks a directory recursively and transcribes every supported video file (`flv`, `mp4`, `avi`, `mkv`, `webm`, `mov`, `wmv`, `m4v`, `3gp`, `ogv`). Files that already have a sibling `.srt` are skipped.

```bash
./batch_transcribe.sh /path/to/videos --device cuda --compute-type float16
```

Any extra arguments after the directory are forwarded to `transcribe_video.py`.

### All command-line options

```
positional arguments:
  video                  Path to video file

options:
  -h, --help             Show help message and exit
  -o, --output PATH      Output SRT file path (default: <video>.srt)
  -m, --model SIZE       tiny | base | small | medium | large-v3 (default: large-v3)
  -l, --language CODE    Source language code (e.g. es, fr, de). Auto-detected if omitted
  -t, --translate        Translate to English using Ollama
  --ollama-model NAME    Ollama model for translation (default: llama3.1:latest)
  --ollama-url URL       Ollama API URL (default: http://localhost:11434)
  --device {cpu,cuda}    Device (default: cpu)
  --compute-type TYPE    int8 | float16 | float32 (default: int8)
  --cache-dir PATH       Pre-downloaded model cache directory
  -g, --gender-colors    Enable gender-based coloring (requires inaSpeechSegmenter)
  --male-color HEX       Hex color for male speakers (default: #2ecc71)
  --female-color HEX     Hex color for female speakers (default: #e67e22)
```

### Model cache location

By default, faster-whisper downloads models on first use to its standard Hugging Face cache. You can override the cache location in two ways:

1. `--cache-dir /path/to/models` on the command line
2. Set `WHISPER_CACHE_DIR` in your environment

If `~/.cache/whisper/models` exists, it's used as the default automatically.

## Supported languages

Whisper supports 90+ languages, including:

- **European**: English, Spanish, French, German, Italian, Portuguese, Dutch, Polish, Russian, Turkish, …
- **Asian**: Japanese, Korean, Chinese, Hindi, Thai, Vietnamese, Indonesian, Malay, …
- **Middle Eastern**: Arabic, Hebrew, Persian, …

Use ISO 639-1 codes (`en`, `es`, `fr`, `ar`, `ja`, …) with `-l`.

## Model sizes

| Model | Parameters | Relative speed | Accuracy | Disk |
|-------|-----------:|----------------|----------|-----:|
| tiny | 39M | Fastest | Lower | ~150 MB |
| base | 74M | Very fast | Good | ~290 MB |
| small | 244M | Fast | Better | ~950 MB |
| medium | 769M | Moderate | Very good | ~3 GB |
| large-v3 | 1550M | Slower | Best | ~6 GB |

## Output format

Standard SRT (SubRip), readable by every mainstream video player:

```
1
00:00:00,000 --> 00:00:03,500
This is the first subtitle

2
00:00:03,500 --> 00:00:07,200
This is the second subtitle
```

When `-g/--gender-colors` is set, each subtitle line is wrapped in `<font color="…">…</font>` tags. Most players honor these tags; some strip them (in which case you simply get plain subtitles).

## GPU support

If you have a CUDA-capable NVIDIA GPU, you can get a 10-20x speedup:

```bash
# One-time: install the CUDA toolkit
sudo apt-get install nvidia-cuda-toolkit

# Then use GPU mode
python transcribe_video.py video.mp4 --device cuda --compute-type float16
```

If `--device cuda` is requested but no CUDA device is detected, the script logs a warning and falls back to CPU. See [GPU_SETUP.md](GPU_SETUP.md) for a full setup guide.

## Translation

Translation runs locally through Ollama — nothing leaves your machine. Pass `-t` (translate to English) or pair it with `--ollama-model`/`--ollama-url`.

```bash
# Make sure Ollama is running and the model is pulled
ollama pull llama3.1:latest

# Translate a Spanish video into English subtitles
python transcribe_video.py video.mp4 -l es -t
```

Segments are translated in batches of 10 for context, with automatic fallback to per-segment translation if a batch response is malformed.

## Performance tips

1. Smaller models are dramatically faster: try `--model medium` or `--model small` first.
2. On NVIDIA hardware, `--device cuda --compute-type float16` is the best speed/quality balance.
3. Specify `-l <code>` if you know the language — it skips the detection pass.
4. VAD filtering is on by default and meaningfully improves both speed and timing accuracy.

## Troubleshooting

**`No module named 'faster_whisper'`**
You forgot to activate the venv: `source venv/bin/activate`.

**`ffmpeg not found`**
Install it: `sudo apt-get install ffmpeg`.

**Wrong language auto-detected**
Pass it explicitly with `-l`, e.g. `-l es`.

**`CUDA out of memory`**
Use a smaller `--model`, switch to `--compute-type int8`, or close other GPU workloads.

**GPU not detected**
See [GPU_SETUP.md](GPU_SETUP.md).

**Translation didn't run**
Confirm Ollama is reachable (`curl http://localhost:11434/api/tags`) and that the model in `--ollama-model` has been pulled.

## License

No license file is included; treat as all rights reserved unless you add one.
