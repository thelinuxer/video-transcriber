# GPU Setup Guide

If you have a CUDA-capable NVIDIA GPU but the transcriber is only using CPU, follow these steps to enable GPU acceleration (which is 10-20x faster):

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

## Verifying Your Setup

Check each prerequisite:

```bash
# NVIDIA driver + GPU detected
nvidia-smi

# CUDA toolkit installed
nvcc --version

# CTranslate2 can see CUDA devices
source venv/bin/activate
python -c "import ctranslate2; print(f'CUDA devices: {ctranslate2.get_cuda_device_count()}')"
```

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

## Alternative: Using a Containerized Environment (Advanced)

If you want to run the transcriber inside an existing AI/ML container (e.g. OpenWebUI):

1. Ensure the container has GPU access (run with `--gpus all`)
2. Mount the video directory into the container
3. Run the transcription inside the container

The container must have its own CUDA-capable runtime configured.
