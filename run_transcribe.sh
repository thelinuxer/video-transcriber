#!/bin/bash
# Wrapper script to run transcriber with GPU support using system CUDA libraries

# Set CUDA library path from system installation
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"

# Activate virtual environment
source "$(dirname "$0")/venv/bin/activate"

# Run transcribe script with all arguments passed through
python "$(dirname "$0")/transcribe_video.py" "$@"
