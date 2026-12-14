# Qwen3.5 ViT, explained

An illustrated walk through the vision transformer (ViT) inside **Qwen3.5-0.8B**: how a photo becomes patches, tokens and position embeddings, and what one ViT block (LayerNorm, attention with RoPE, MLP) does to them. It's written in plain English, with step-by-step animations you can scrub through and a small 3D model of one block.

**Read it online:** [without narration](https://qwen3-5-vit-explained.kalitadebashish19-6d1.workers.dev/) · [with narration](https://qwen3-5-vit-explained.kalitadebashish19-6d1.workers.dev/voice-on)

## What's here

| Path | What it is |
|---|---|
| [`blog/index.html`](blog/index.html) | The blog post. Open it in a browser. Nine scrubbable animations, from pixels to the MLP; most use the model's real weights. |
| [`blog/audio/`](blog/audio/) | The voice-over: one MP3 per animation chapter (`fig5_3.mp3` is animation 5, chapter 3). |
| [`voiceover/`](voiceover/) | The voice-over script (`script.md`) and the tools that cut one long recording into the chapter clips (`tools/`). |
| [`blog/attention3d.html`](blog/attention3d.html) | The 3D block explorer, opened from the tab on the right of the blog. A small version of one ViT block (16 tokens, 12 numbers each, 3 heads, an MLP of 12 → 48 → 12) where every number is readable. Its weights are made up. |
| [`blog/viT.txt`](blog/viT.txt) | The draft text and animation notes behind the blog. |
| [`blog/matterhorn_448.jpg`](blog/matterhorn_448.jpg) | The photo used throughout, 448 × 448. |
| [`rope_visualizer.html`](rope_visualizer.html) | An interactive look at RoPE inside one ViT attention layer (784 patches, 12 heads, 64 dims). |
| [`jev.ipynb`](jev.ipynb) | A notebook that rebuilds the Qwen3.5 architecture from scratch at a small size (about 9M parameters): RMSNorm, SwiGLU, the vision encoder, full attention, MRoPE, Gated DeltaNet. |
| [`videos/`](videos/) | A narrated explainer video built with manim: the scene, the narration text and the build scripts. |

## Viewing the blog

The site is served by Cloudflare Workers from `blog/` (see `wrangler.jsonc`); every push to `main` redeploys it. The same page runs at `/` without the voice-over and at `/voice-on` with it (locally, add `?voice=on`).

To view it locally, open `blog/index.html` in a browser; `blog/attention3d.html` must stay next to it. The pages load fonts, KaTeX and three.js from public CDNs, so they need an internet connection.

## Building the video

```bash
cd videos
./build.sh
```

This needs manim, ffmpeg, edge-tts and mutagen; the install commands are at the end of [`videos/build.sh`](videos/build.sh). The narration clips in `videos/audio/` are already generated, so the voice step is skipped unless you delete them.

## Credits

- Photo: *the Matterhorn reflected in the Riffelsee*, by Dirk Beyer, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Matterhorn_Riffelsee_2005-06-11_(cropped).jpg); cropped and resized to 448 × 448. The same photo is embedded in `blog/index.html` and `blog/attention3d.html`. Anyone reusing it must credit it and share it under the same licence.
- The 3D explorer is inspired by Brendan Bycroft's [LLM Visualization](https://bbycroft.net/llm).
- Model: [Qwen3.5-0.8B](https://huggingface.co/Qwen) by the Qwen team.
