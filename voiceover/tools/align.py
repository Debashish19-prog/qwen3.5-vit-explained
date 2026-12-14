"""Align the voiceover script (62 clips) to Whisper's word timestamps.

Usage: python align.py clips.json words.json plan.json
Writes plan.json: one entry per clip with start/end (seconds), coverage, extra words, the
transcript inside the span, and a flag when the clip needs a human look.
"""
import json, re, sys
from difflib import SequenceMatcher
import numpy as np

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(n):
    if n < 20: return [ONES[n]]
    if n < 100: return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    if n < 1000: return [ONES[n // 100], "hundred"] + (num_words(n % 100) if n % 100 else [])
    if n < 1_000_000: return num_words(n // 1000) + ["thousand"] + (num_words(n % 1000) if n % 1000 else [])
    return [str(n)]


SAME = {"mew": "mu", "myu": "mu", "mju": "mu", "tee": "t", "tea": "t", "colour": "color", "colours": "colors",
        "neighbours": "neighbors", "jello": "gelu", "jelu": "gelu", "gellu": "gelu", "ok": "okay",
        "thetas": "theta", "omegas": "omega", "rope": "rope"}


def tokens(text):
    t = text.lower().replace("×", " times ").replace("−", " minus ").replace("’", "'")
    t = re.sub(r"(\d),(\d)", r"\1\2", t)              # 1,536 -> 1536
    t = t.replace("'", "")
    t = re.sub(r"([a-z])(\d)", r"\1 \2", t)            # t143 -> t 143
    t = re.sub(r"(\d)([a-z])", r"\1 \2", t)
    out = []
    for w in re.findall(r"[a-z]+|\d+", t):
        if w.isdigit():
            out += num_words(int(w))
        else:
            out.append(SAME.get(w, w))
    return out


def sim(a, b):
    if a == b: return 1.0
    if len(a) < 4 or len(b) < 4: return 0.0
    r = SequenceMatcher(None, a, b).ratio()
    return r if r >= 0.75 else 0.0


def align(S, T, gs=1.0, gt=0.4):
    """Global over script S, free leading/trailing transcript T. Returns list of (i, j, sim)."""
    sv, tv = sorted(set(S)), sorted(set(T))
    si, ti = {w: k for k, w in enumerate(sv)}, {w: k for k, w in enumerate(tv)}
    M = np.array([[sim(a, b) for b in tv] for a in sv])
    Sid, Tid = np.array([si[w] for w in S]), np.array([ti[w] for w in T])
    n, m = len(S), len(T)
    idx = np.arange(m + 1, dtype=float)
    H = np.zeros(m + 1)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)       # 0 diag, 1 up, 2 left
    for i in range(1, n + 1):
        row = M[Sid[i - 1]][Tid]                         # similarity of script token i-1 to every transcript token
        score = np.where(row > 0, 2 * row, -1.0)
        A = np.empty(m + 1)
        A[0] = H[0] - gs
        diag = H[:-1] + score
        up = H[1:] - gs
        A[1:] = np.maximum(diag, up)
        p = np.zeros(m + 1, dtype=np.int8)
        p[1:] = np.where(diag >= up, 0, 1)
        p[0] = 1
        Hn = np.maximum.accumulate(A + gt * idx) - gt * idx
        left = Hn > A + 1e-9
        p[left] = 2
        ptr[i] = p
        H = Hn
    j = int(np.argmax(H)); i = n
    pairs = []
    while i > 0:
        p = ptr[i, j] if j > 0 else 1
        if p == 0:
            s = M[Sid[i - 1], Tid[j - 1]]
            if s > 0: pairs.append((i - 1, j - 1, float(s)))
            i -= 1; j -= 1
        elif p == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def coverage(ctoks, ttoks):
    """Fraction of clip tokens found, in order, in a transcript slice."""
    if not ttoks: return 0.0
    sm = SequenceMatcher(None, ctoks, ttoks, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(ctoks)


def main(clips_p, words_p, out_p):
    clips = json.load(open(clips_p))
    words = json.load(open(words_p))["words"]
    # script tokens with clip index
    S, Sclip = [], []
    for k, c in enumerate(clips):
        tk = tokens(c["text"]); S += tk; Sclip += [k] * len(tk)
    # transcript tokens with word index
    T, Tword = [], []
    for wi, w in enumerate(words):
        tk = tokens(w["w"]); T += tk; Tword += [wi] * len(tk)
    pairs = align(S, T)
    per = {k: [] for k in range(len(clips))}
    for i, j, s in pairs: per[Sclip[i]].append(j)

    plan, prev_end_tok = [], -1
    for k, c in enumerate(clips):
        ctoks = tokens(c["text"])
        js = sorted(per[k])
        e = dict(id=c["id"], script=c["text"], anim_s=c["anim_s"])
        if not js:
            e.update(found=False, flag="not found in the recording"); plan.append(e); continue
        a, b = js[0], js[-1]
        # prefer the last take: latest start position whose slice still covers the clip
        best = a
        lo = prev_end_tok + 1
        head = ctoks[:2]
        for st in range(lo, b + 1):
            if all(sim(x, y) > 0 for x, y in zip(head, T[st:st + len(head)])) and st > best:
                if coverage(ctoks, T[st:b + 1]) >= 0.85:
                    best = st
        a = best
        cov = coverage(ctoks, T[a:b + 1])
        extra = (b - a + 1) - len(ctoks)
        w0, w1 = Tword[a], Tword[b]
        e.update(found=True, w0=w0, w1=w1, start=words[w0]["s"], end=words[w1]["e"],
                 coverage=round(cov, 3), extra_tokens=extra, dropped_retake=round(words[w0]["s"] - words[Tword[js[0]]]["s"], 2),
                 heard="".join(words[x]["w"] for x in range(w0, w1 + 1)).strip())
        flags = []
        if cov < 0.9: flags.append(f"only {cov:.0%} of the words found")
        if extra > 3: flags.append(f"{extra} extra words (a retake inside?)")
        if flags: e["flag"] = "; ".join(flags)
        plan.append(e)
        prev_end_tok = b
    json.dump(plan, open(out_p, "w"), indent=1, ensure_ascii=False)
    # report
    print(f"script tokens {len(S)}, transcript tokens {len(T)}, matched {len(pairs)}")
    for e in plan:
        if e.get("found"):
            mark = "  !! " + e["flag"] if e.get("flag") else ""
            rt = f"  (skipped {e['dropped_retake']:.1f}s of earlier take)" if e["dropped_retake"] > 0.05 else ""
            print(f"{e['id']:8s} {e['start']:7.2f}-{e['end']:7.2f}  {e['end']-e['start']:5.1f}s  cov {e['coverage']:.2f}{rt}{mark}")
        else:
            print(f"{e['id']:8s} NOT FOUND")


if __name__ == "__main__":
    main(*sys.argv[1:4])
