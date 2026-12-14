import json, sys, time
import mlx_whisper
src, out = sys.argv[1], sys.argv[2]
prompt = ("A narrated walk through a vision transformer: the photo, pixels, patches, tokens, RGB, "
          "448, 784, 1536, 768, 3072, LayerNorm, mu, sigma, gamma, beta, W Q, W K, W V, RoPE, "
          "omega, theta, T2, T143, softmax, GELU, MLP, bilinear interpolation, residual.")
t = time.time()
r = mlx_whisper.transcribe(src, path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                           language="en", word_timestamps=True, initial_prompt=prompt,
                           condition_on_previous_text=False, verbose=False)
words = [dict(w=x["word"], s=round(x["start"], 3), e=round(x["end"], 3), p=round(x.get("probability", 0), 3))
         for seg in r["segments"] for x in seg.get("words", [])]
json.dump(dict(text=r["text"], segments=[dict(s=s["start"], e=s["end"], t=s["text"]) for s in r["segments"]], words=words),
          open(out, "w"), indent=0)
print(f"done in {time.time()-t:.0f}s: {len(r['segments'])} segments, {len(words)} words")
