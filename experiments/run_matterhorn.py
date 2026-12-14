import sys, time, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MID = "Qwen/Qwen3.5-0.8B"
img = Image.open(sys.argv[1]).convert("RGB")
dtype = torch.float32
t0 = time.time()
proc = AutoProcessor.from_pretrained(MID)
model = AutoModelForImageTextToText.from_pretrained(MID, dtype=dtype, device_map="mps")
model.eval()
print(f"loaded in {time.time()-t0:.1f}s | {type(model).__name__} | dtype {dtype}", flush=True)

prompts = ["Describe this image.",
           "Where was this photo taken? Answer in one sentence.",
           "Name the mountain in this photo."]
for q in prompts:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    try:
        text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inp = proc(text=[text], images=[img], return_tensors="pt").to("mps")
    if q == prompts[0]:
        print("pixel_values", tuple(inp["pixel_values"].shape), "| image_grid_thw", inp["image_grid_thw"].tolist(),
              "| image tokens in prompt", int((inp["input_ids"] == model.config.image_token_id).sum()), flush=True)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=160, do_sample=False)
    ans = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    print(f"\nQ: {q}\nA ({time.time()-t0:.1f}s): {ans.strip()}", flush=True)
