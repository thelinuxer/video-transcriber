# GPU Setup Guide

Your system has an **NVIDIA GeForce RTX 4080** GPU, but currently the transcriber can only use CPU. To enable GPU acceleration (which is 10-20x faster), follow these steps:

## Quick Setup (Recommended)

Install the CUDA toolkit:

```bash
sudo apt-get update
sudo apt-get install nvidia-cuda-toolkit
```

After installation, test GPU detection:

```bash
source venv/bin/activate
python -c "import ctranslate2; print(f'CUDA devices: {ctranslate2.get_cuda_device_count()}')"
```

You should see: `CUDA devices: 1`

## Using GPU with the Transcriber

Once CUDA is installed, use the `--device cuda` flag:

```bash
source venv/bin/activate

# Use GPU with float16 precision (faster, uses less memory)
python transcribe_video.py video.mp4 --device cuda --compute-type float16

# Or with int8 (even faster, slight quality reduction)
python transcribe_video.py video.mp4 --device cuda --compute-type int8
```

## Current Status

- ✅ NVIDIA GPU detected (RTX 4080)
- ✅ NVIDIA driver installed (550.163.01, CUDA 12.4)
- ❌ CUDA toolkit not installed
- ✅ CTranslate2 installed (needs CUDA toolkit)
- ✅ Existing Whisper models found (using OpenWebUI cache)

## Performance Comparison

| Mode | Speed | Use Case |
|------|-------|----------|
| CPU (int8) | 1x (baseline) | When GPU not available |
| GPU (int8) | 10-15x faster | Maximum speed, slight quality tradeoff |
| GPU (float16) | 8-12x faster | Best balance of speed and quality |
| GPU (float32) | 5-8x faster | Highest quality, slower |

## Troubleshooting

### "CUDA device count: 0"
- CUDA toolkit is not installed
- Solution: `sudo apt-get install nvidia-cuda-toolkit`

### "CUDA failed with error"
- CUDA libraries not found
- Solution: Install full CUDA toolkit (see above)

### "RuntimeError: CUDA out of memory"
- GPU memory exhausted
- Solutions:
  1. Use a smaller model: `--model medium` or `--model small`
  2. Use int8 precision: `--compute-type int8`
  3. Close other GPU applications

### Still having issues?
The script will automatically fall back to CPU if GPU is unavailable. CPU mode works fine, it's just slower.

## Alternative: Using OpenWebUI Container (Advanced)

If you want to use OpenWebUI's environment directly:

1. First, ensure OpenWebUI container has GPU access (restart with `--gpus all`)
2. Copy your video into a shared directory
3. Run the transcription inside the container

Note: Currently your OpenWebUI container doesn't have proper GPU access configured.
