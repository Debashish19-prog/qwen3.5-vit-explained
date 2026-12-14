"""Run the real Qwen3.5-0.8B on one photo with different ViT patch sizes.
Patch-embedding weights for a new size p are made from the trained 16x16 ones with
FlexiViT's PI-resize (Beyer et al. 2023): w_p = pinv(B^T) w_16, B = bilinear resize 16x16 -> pxp.
Everything after the patch embedding (position table, 2D RoPE, 12 blocks, 2x2 merger, LLM)
already works from the grid size, so it is unchanged."""
import sys, json, time, statistics
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MID, dev = "Qwen/Qwen3.5-0.8B", "mps"
proc = AutoProcessor.from_pretrained(MID)
model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.float32, device_map=dev).eval()
tok = proc.tokenizer
vis = model.model.visual
pe = vis.patch_embed
W16 = pe.proj.weight.detach().cpu().double().clone()      # (768, 3, 2, 16, 16)
b16 = pe.proj.bias.detach().cpu().clone()
photo = Image.open(sys.argv[1]).convert("RGB")
assert photo.size == (448, 448)

def to_tensor(img):
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
    return (x - 0.5) / 0.5                                 # (3, H, W) in [-1, 1]

def patchify(x, p, m=2, T=2):
    C, H, W = x.shape; gh, gw = H // p, W // p
    v = x.unsqueeze(0).repeat(T, 1, 1, 1).reshape(T, C, gh // m, m, p, gw // m, m, p)
    v = v.permute(2, 5, 3, 6, 1, 0, 4, 7)                  # 2x2 blocks, then (C, T, p, p)
    return v.reshape(gh * gw, C * T * p * p).contiguous(), (gh, gw)

def resize_matrix(src, dst):
    eye = torch.eye(src * src, dtype=torch.float64).reshape(src * src, 1, src, src)
    out = F.interpolate(eye, size=(dst, dst), mode="bilinear", align_corners=False, antialias=dst < src)
    return out.reshape(src * src, dst * dst).T             # B: (dst^2, src^2)

def set_patch_size(p):
    if p == 16:
        W = W16
    else:
        B = resize_matrix(16, p)
        W = (W16.reshape(-1, 256) @ torch.linalg.pinv(B.T).T).reshape(768, 3, 2, p, p)
    conv = nn.Conv3d(3, 768, (2, p, p), stride=(2, p, p), bias=True)
    conv.weight.data = W.float(); conv.bias.data = b16.clone()
    pe.proj = conv.to(dev); pe.patch_size = p

def chat(q):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

def inputs(q, pv, grid):
    n = grid[0] * grid[1] // 4
    text = chat(q).replace("<|image_pad|>", "<|image_pad|>" * n)
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    mm = (ids == model.config.image_token_id).long()
    return dict(input_ids=ids.to(dev), attention_mask=torch.ones_like(ids).to(dev), mm_token_type_ids=mm.to(dev),
                pixel_values=pv.to(dev), image_grid_thw=torch.tensor([[1, *grid]]).to(dev))

@torch.no_grad()
def answer(q, pv, grid, n=70):
    d = inputs(q, pv, grid)
    out = model.generate(**d, max_new_tokens=n, do_sample=False)
    return tok.decode(out[0, d["input_ids"].shape[1]:], skip_special_tokens=True).strip()

@torch.no_grad()
def prob(q, target, pv, grid):
    d = inputs(q, pv, grid)
    t = tok(target, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
    d["input_ids"] = torch.cat([d["input_ids"], t], 1); d["attention_mask"] = torch.ones_like(d["input_ids"])
    d["mm_token_type_ids"] = torch.cat([d["mm_token_type_ids"], torch.zeros_like(t)], 1)
    logits = model(**d).logits[0, -t.shape[1] - 1:-1].float()
    lp = torch.log_softmax(logits, -1).gather(1, t[0][:, None]).sum().item()
    top = tok.decode(logits[0].argmax().item())
    return float(np.exp(lp)), top

@torch.no_grad()
def vit_ms(pv, grid, reps=5):
    pv, g = pv.to(dev), torch.tensor([[1, *grid]]).to(dev)
    vis(pv, grid_thw=g); torch.mps.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); vis(pv, grid_thw=g); torch.mps.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)

# --- check our patchify against the real processor at p = 16 ---
ref = proc(text=[chat("x")], images=[photo], return_tensors="pt")
mine, grid = patchify(to_tensor(photo), 16)
mi = inputs("x", mine, grid)
print("keys from processor:", sorted(ref.keys()))
print("ids match processor:", torch.equal(mi["input_ids"].cpu(), ref["input_ids"]),
      "| mm ids match:", torch.equal(mi["mm_token_type_ids"].cpu(), ref["mm_token_type_ids"].long()), flush=True)
print("patchify matches processor:", torch.allclose(mine, ref["pixel_values"], atol=1e-6), tuple(mine.shape), grid, flush=True)

QS = {"country": ("Which country was this photo taken in? Answer with one word.", "Switzerland"),
      "mountain": ("What is the name of this mountain? Answer with one word.", "Matterhorn")}
DESC = "Describe this image in one sentence."

def run(label, kind, p, img):
    set_patch_size(p)
    pv, grid = patchify(to_tensor(img), p)
    r = dict(label=label, kind=kind, patch=p, image=img.size[0], grid=list(grid), patches=grid[0] * grid[1],
             llm_tokens=grid[0] * grid[1] // 4, vit_ms=round(vit_ms(pv, grid), 1))
    for k, (q, tgt) in QS.items():
        pa, top = prob(q, tgt, pv, grid); pb, _ = prob(q, " " + tgt, pv, grid)
        r[f"p_{k}"] = round(pa + pb, 4); r[f"top_{k}"] = top
        r[f"ans_{k}"] = answer(q, pv, grid, 8)
    t0 = time.perf_counter(); r["describe"] = answer(DESC, pv, grid); r["describe_s"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(r, ensure_ascii=False), flush=True)
    return r

rows = []
for p in [8, 14, 16, 28, 32, 56, 112]:
    rows.append(run(f"patch {p}x{p}", "patch", p, photo))
for s in [896, 224]:
    rows.append(run(f"photo {s}x{s}, patch 16x16", "resize", 16, photo.resize((s, s), Image.BICUBIC)))
json.dump(rows, open("patch_sweep.json", "w"), ensure_ascii=False, indent=1)
