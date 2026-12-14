"""Lay each narration clip onto the silent manim render at the moment the
scene started its segment (audio/timeline.json), and write the final MP4.

Usage: python mux.py <silent_render.mp4> <output.mp4>     (needs ffmpeg on PATH)
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
video, out = sys.argv[1], sys.argv[2]
timeline = json.loads((HERE / "audio" / "timeline.json").read_text())

cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video]
filters, labels = [], []
for n, (key, start) in enumerate(timeline, start=1):
    cmd += ["-i", str(HERE / "audio" / f"{key}.mp3")]
    ms = int(round(start * 1000))
    filters.append(f"[{n}:a]adelay=delays={ms}:all=1[a{n}]")
    labels.append(f"[a{n}]")
filters.append(f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:dropout_transition=0[aout]")

cmd += ["-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out]
subprocess.run(cmd, check=True)
print("wrote", out)
