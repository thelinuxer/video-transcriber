# Video Transcriber

Generate subtitles for videos in any language using the same Whisper model as your OpenWebUI setup.

## Features

- **Uses existing OpenWebUI models**: No need to re-download! Uses your OpenWebUI Whisper models by default
- **Multi-language support**: Transcribe videos in 90+ languages
- **Auto-detect language**: Automatically detects the spoken language
- **Translation**: Translate speech to English subtitles
- **SRT format**: Generates standard SRT subtitle files
- **Multiple model sizes**: Choose from tiny, base, small, medium, or large-v3
- **GPU acceleration**: Optional CUDA support for faster processing

## Setup

Run the setup script to create a virtual environment and install dependencies:

```bash
./setup.sh
```

Or manually:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

Activate the virtual environment first:

```bash
source venv/bin/activate
```

### Basic Examples

```bash
# Auto-detect language and transcribe
python transcribe_video.py video.mp4

# Transcribe Spanish video
python transcribe_video.py video.mp4 -l es

# Transcribe French video and translate to English
python transcribe_video.py video.mp4 -l fr --task translate

# Use a smaller/faster model
python transcribe_video.py video.mp4 --model medium

# Custom output path
python transcribe_video.py video.mp4 -o my_subtitles.srt

# Use GPU for faster processing
python transcribe_video.py video.mp4 --device cuda --compute-type float16
```

### Command Line Options

```
positional arguments:
  video                 Path to video file

optional arguments:
  -h, --help            Show help message
  -o, --output OUTPUT   Output SRT file path
  -m, --model MODEL     Model size: tiny, base, small, medium, large-v3 (default: large-v3)
  -l, --language LANG   Source language code (e.g., es, fr, de, ru, ja)
  --task TASK           transcribe (default) or translate (to English)
  --device DEVICE       cpu (default) or cuda
  --compute-type TYPE   int8 (default), float16, or float32
  --cache-dir PATH      Custom model cache directory (default: OpenWebUI cache)
```

## Supported Languages

The Whisper model supports 90+ languages including:

- **European**: English (en), Spanish (es), French (fr), German (de), Italian (it), Portuguese (pt), Dutch (nl), Polish (pl), Russian (ru), Turkish (tr)
- **Asian**: Japanese (ja), Korean (ko), Chinese (zh), Hindi (hi), Thai (th), Vietnamese (vi)
- **Middle Eastern**: Arabic (ar), Hebrew (he), Persian (fa)
- **And many more...**

## Model Sizes

| Model | Parameters | Speed | Accuracy | Disk Space |
|-------|-----------|-------|----------|------------|
| tiny | 39M | Fastest | Lower | ~150 MB |
| base | 74M | Very Fast | Good | ~290 MB |
| small | 244M | Fast | Better | ~950 MB |
| medium | 769M | Moderate | Very Good | ~3 GB |
| large-v3 | 1550M | Slower | Best | ~6 GB |

**Note**: By default, the script uses your existing OpenWebUI models (no download needed!). If you want to use a different cache location, use `--cache-dir /path/to/models`.

## Output Format

The script generates standard SRT (SubRip) subtitle files that can be used with any video player:

```
1
00:00:00,000 --> 00:00:03,500
This is the first subtitle

2
00:00:03,500 --> 00:00:07,200
This is the second subtitle
```

## Performance Tips

1. **Use smaller models** for faster processing: `--model medium` or `--model small`
2. **Use GPU** if available: `--device cuda --compute-type float16`
3. **Specify language** to skip auto-detection: `-l es`
4. The script uses voice activity detection (VAD) to improve accuracy and speed

## GPU Support

Your system has an RTX 4080 GPU! To use it for 10-20x faster transcription:

```bash
# Install CUDA toolkit (one-time setup)
sudo apt-get install nvidia-cuda-toolkit

# Then use GPU mode
python transcribe_video.py video.mp4 --device cuda --compute-type float16
```

See [GPU_SETUP.md](GPU_SETUP.md) for detailed instructions.

**Note**: The script automatically detects if GPU is unavailable and falls back to CPU mode.

## Troubleshooting

**Error: "No module named 'faster_whisper'"**
- Make sure you activated the virtual environment: `source venv/bin/activate`

**Error: "ffmpeg not found"**
- Install ffmpeg: `sudo apt-get install ffmpeg`

**Slow transcription**
- Try a smaller model: `--model medium` or `--model small`
- Enable GPU if available (see GPU Support section above)

**Wrong language detected**
- Specify the language explicitly: `-l es` (for Spanish)

**GPU not detected**
- See [GPU_SETUP.md](GPU_SETUP.md) for setup instructions
