#!/bin/bash
# Batch transcribe all video files in a directory recursively
# Usage: ./batch_transcribe.sh <directory> [additional args for transcriber]
# Example: ./batch_transcribe.sh '/path/to/videos/' --device cuda --task translate

set -e

if [ -z "$1" ]; then
    echo "Usage: $0 <directory> [additional transcriber args]"
    echo "Example: $0 '/path/to/videos' --device cuda --task translate"
    exit 1
fi

TARGET_DIR="$1"
shift  # Remove first argument, rest are passed to transcriber

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRANSCRIBE_SCRIPT="$SCRIPT_DIR/run_transcribe.sh"

if [ ! -f "$TRANSCRIBE_SCRIPT" ]; then
    echo "Error: run_transcribe.sh not found at $TRANSCRIBE_SCRIPT"
    exit 1
fi

# Video extensions to process
VIDEO_EXTENSIONS="flv|mp4|avi|mkv|webm|mov|wmv|m4v|3gp|ogv"

# Count files
total_files=$(find "$TARGET_DIR" -type f -regextype posix-extended -iregex ".*\.($VIDEO_EXTENSIONS)$" 2>/dev/null | wc -l)
echo "Found $total_files video files in $TARGET_DIR"

processed=0
skipped=0
failed=0

# Process each video file
find "$TARGET_DIR" -type f -regextype posix-extended -iregex ".*\.($VIDEO_EXTENSIONS)$" -print0 2>/dev/null | while IFS= read -r -d '' video_file; do
    # Get the base path without extension
    base_path="${video_file%.*}"
    srt_file="${base_path}.srt"

    # Skip if SRT already exists
    if [ -f "$srt_file" ]; then
        echo "SKIP: $video_file (SRT exists)"
        ((skipped++)) || true
        continue
    fi

    ((processed++)) || true
    echo ""
    echo "=========================================="
    echo "Processing [$processed/$total_files]: $video_file"
    echo "=========================================="

    if "$TRANSCRIBE_SCRIPT" "$video_file" "$@"; then
        echo "SUCCESS: $video_file"
    else
        echo "FAILED: $video_file"
        ((failed++)) || true
    fi
done

echo ""
echo "=========================================="
echo "Batch processing complete!"
echo "Total files: $total_files"
echo "=========================================="
