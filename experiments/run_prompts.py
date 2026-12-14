"""Ask the real Qwen3.5-0.8B three questions about one photo and save the exact prompts and answers."""
import sys, json, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MID = "Qwen/Qwen3.5-0.8B"
img = Image.open(sys.argv[1]).convert("RGB")
proc = AutoProcessor.from_pretrained(MID)
model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.float32, device_map="mps").eval()
QUESTIONS = ["Describe this image.",
             "Where was this photo taken? Answer in one sentence.",
             "Name the mountain in this photo."]
rows = []
for q in QUESTIONS:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    inp = proc(text=[text], images=[img], return_tensors="pt").to("mps")
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=600, do_sample=False)
    new = out[0, inp["input_ids"].shape[1]:]
    eos = new[-1].item() in ([model.generation_config.eos_token_id] if isinstance(model.generation_config.eos_token_id, int) else model.generation_config.eos_token_id)
    rows.append(dict(question=q, chat_text=text, answer=proc.decode(new, skip_special_tokens=True).strip(),
                     answer_tokens=len(new), finished=bool(eos)))
    print(json.dumps(rows[-1], ensure_ascii=False)[:300], flush=True)
json.dump(rows, open("prompts_answers.json", "w"), ensure_ascii=False, indent=1)
