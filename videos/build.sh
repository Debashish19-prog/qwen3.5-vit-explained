#!/usr/bin/env bash
# Build imports_explained.mp4: voice -> silent animation -> narrated video.
# Needs: manim, ffmpeg, edge-tts, mutagen (see the end of this file).
set -euo pipefail
cd "$(dirname "$0")"

# 1. Voice clips + word timings (online, Microsoft Edge TTS). Skipped if already made;
#    delete audio/ after editing narration.py to regenerate.
[ -f audio/words.json ] || python make_voice.py

# 2. Silent 1080p30 render; also writes audio/timeline.json.
manim -qh --fps 30 --disable_caching imports_scene.py ImportsExplained
VIDEO=$(ls media/videos/imports_scene/*/ImportsExplained.mp4 | head -1)

# 3. Add the narration.
python mux.py "$VIDEO" imports_explained.mp4

# Install, either way:
#   apt:   sudo apt install libcairo2-dev libpango1.0-dev pkg-config ffmpeg
#          pip install manim edge-tts mutagen
#   conda: conda create -n video -c conda-forge python=3.12 manim ffmpeg
#          conda activate video && pip install edge-tts mutagen
