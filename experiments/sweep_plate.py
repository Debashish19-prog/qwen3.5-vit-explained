"""Second photo: an NYPD truck with a readable plate (8241 15).
Part 1: the normal model (processor path, 16x16) answers two questions in full.
Part 2: the same model at other patch sizes (PI-resized patch embedding, as in patch_sweep.py)."""
import sys, json, re, time, statistics
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MID, dev = "Qwen/Qwen3.5-0.8B", "mps"
TRUTH = "824115"                                   # big digits 8241 + small 15, read from the full-size photo
proc = AutoProcessor.from_pretrained(MID)
model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.float32, device_map=dev).eval()
tok, vis = proc.tokenizer, model.model.visual
pe = vis.patch_embed
W16 = pe.proj.weight.detach().cpu().double().clone(); b16 = pe.proj.bias.detach().cpu().clone()
photo = Image.open(sys.argv[1]).convert("RGB"); assert photo.size == (448, 448)
eos = model.generation_config.eos_token_id; eos = [eos] if isinstance(eos, int) else eos

def chat(q):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    return proc.apply_chat_template(m, add_generation_prompt=True, tokenize=False, enable_thinking=False)

def gen(d, n):
    with torch.no_grad():
        out = model.generate(**d, max_new_tokens=n, do_sample=False)
    new = out[0, d["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip(), len(new), new[-1].item() in eos

def plate_score(ans):
    """best match of the true plate inside the answer: share of the 6 characters right (edit distance)"""
    a = re.sub(r"[^0-9A-Z]", "", ans.upper()); t = TRUTH
    prev = [0] * (len(a) + 1)                       # Sellers: free start/end in the answer
    for i, c in enumerate(t, 1):
        cur = [i] + [0] * len(a)
        for j, x in enumerate(a, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (c != x))
        prev = cur
    return round(max(0, 1 - min(prev) / len(t)), 3)

# ---------- part 1: normal model ----------
TEST1 = ["Describe this image.", "What is written on the number plate?"]
part1 = []
for q in TEST1:
    text = chat(q)
    d = proc(text=[text], images=[photo], return_tensors="pt").to(dev)
    a, n, fin = gen(d, 600)
    part1.append(dict(question=q, chat_text=text, answer=a, answer_tokens=n, finished=fin))
    print(json.dumps(part1[-1], ensure_ascii=False)[:400], flush=True)

# ---------- part 2: patch sizes ----------
def to_tensor(img):
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
    return (x - 0.5) / 0.5
def patchify(x, p, m=2, T=2):
    C, H, W = x.shape; gh, gw = H // p, W // p
    v = x.unsqueeze(0).repeat(T, 1, 1, 1).reshape(T, C, gh // m, m, p, gw // m, m, p).permute(2, 5, 3, 6, 1, 0, 4, 7)
    return v.reshape(gh * gw, C * T * p * p).contiguous(), (gh, gw)
def resize_matrix(src, dst):
    eye = torch.eye(src * src, dtype=torch.float64).reshape(src * src, 1, src, src)
    return F.interpolate(eye, size=(dst, dst), mode="bilinear", align_corners=False, antialias=dst < src).reshape(src * src, dst * dst).T
def set_patch_size(p):
    W = W16 if p == 16 else (W16.reshape(-1, 256) @ torch.linalg.pinv(resize_matrix(16, p).T).T).reshape(768, 3, 2, p, p)
    conv = nn.Conv3d(3, 768, (2, p, p), stride=(2, p, p), bias=True); conv.weight.data = W.float(); conv.bias.data = b16.clone()
    pe.proj = conv.to(dev); pe.patch_size = p
def inputs(q, pv, grid):
    text = chat(q).replace("<|image_pad|>", "<|image_pad|>" * (grid[0] * grid[1] // 4))
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    return dict(input_ids=ids.to(dev), attention_mask=torch.ones_like(ids).to(dev),
                mm_token_type_ids=(ids == model.config.image_token_id).long().to(dev),
                pixel_values=pv.to(dev), image_grid_thw=torch.tensor([[1, *grid]]).to(dev))
@torch.no_grad()
def vit_ms(pv, grid, reps=5):
    pv, g = pv.to(dev), torch.tensor([[1, *grid]]).to(dev); vis(pv, grid_thw=g); torch.mps.synchronize(); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); vis(pv, grid_thw=g); torch.mps.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)

# same check as before: our 16x16 path == the processor's
ref = proc(text=[chat("x")], images=[photo], return_tensors="pt"); mine, _ = patchify(to_tensor(photo), 16)
print("patchify matches processor:", torch.allclose(mine, ref["pixel_values"], atol=1e-6), flush=True)

DESC, PLATE = "Describe this image in one sentence.", "What is written on the number plate?"
rows = []
for p in [8, 14, 16, 28, 32, 56, 112]:
    set_patch_size(p); pv, grid = patchify(to_tensor(photo), p)
    r = dict(patch=p, grid=list(grid), patches=grid[0] * grid[1], llm_tokens=grid[0] * grid[1] // 4, vit_ms=round(vit_ms(pv, grid), 1))
    r["plate"], _, _ = gen(inputs(PLATE, pv, grid), 60); r["plate_score"] = plate_score(r["plate"])
    r["describe"], _, _ = gen(inputs(DESC, pv, grid), 80)
    rows.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
set_patch_size(16)
json.dump(dict(photo="nypd_448.jpg", truth="8241 15", part1=part1, sweep=rows), open("plate_sweep.json", "w"), ensure_ascii=False, indent=1)
