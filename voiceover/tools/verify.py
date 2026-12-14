import json, sys, glob, os
import mlx_whisper
prompt = ("A narrated walk through a vision transformer: patches, tokens, pixels, 448, 784, 1536, 768, 3072, "
          "LayerNorm, mu, sigma, gamma, beta, W Q, W K, W V, RoPE, omega, theta, T2, T143, softmax, GELU.")
out = {}
for f in sorted(glob.glob(sys.argv[1] + "/*.mp3")):
    r = mlx_whisper.transcribe(f, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="en",
                               initial_prompt=prompt, condition_on_previous_text=False, verbose=None)
    out[os.path.basename(f)[:-4]] = r["text"].strip()
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("verified", len(out), "clips")
