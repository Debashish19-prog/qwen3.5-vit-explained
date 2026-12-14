"""Generate one MP3 per narration segment with Microsoft Edge TTS (online).

Writes, into audio/:
  <key>.mp3        the spoken clip
  durations.json   clip length in seconds, per key
  words.json       [[start_seconds, word], ...] per key, so animations can
                   be timed to the moment a word is spoken

Needs: pip install edge-tts mutagen
"""
import asyncio
import json
from pathlib import Path

import edge_tts
from mutagen.mp3 import MP3

from narration import RATE, SEGMENTS, VOICE

OUT = Path(__file__).parent / "audio"


async def synth(key, text):
    path = OUT / f"{key}.mp3"
    words = []
    tts = edge_tts.Communicate(text, VOICE, rate=RATE, boundary="WordBoundary")
    with open(path, "wb") as f:
        async for chunk in tts.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                words.append([round(chunk["offset"] / 1e7, 3), chunk["text"]])  # offset is in 100 ns
    return round(MP3(path).info.length, 3), words


async def main():
    OUT.mkdir(exist_ok=True)
    durations, words = {}, {}
    for key, text in SEGMENTS.items():
        durations[key], words[key] = await synth(key, text)
        print(f"{key:8s} {durations[key]:5.2f}s  {len(words[key])} words")
    (OUT / "durations.json").write_text(json.dumps(durations, indent=1))
    (OUT / "words.json").write_text(json.dumps(words, indent=1))
    print(f"total {sum(durations.values()):.1f}s")


asyncio.run(main())
