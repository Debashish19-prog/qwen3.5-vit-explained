"""Cut the full take into one file per clip, using plan.json from align.py.

Usage: python cut.py voiceover.wav plan.json words.json wav_dir mp3_dir
- high-pass 80 Hz, stationary noise reduction (profile from the quietest stretch of the first 6 s)
- each clip is bounded by its neighbouring words, then trimmed to the speech with a short lead-in and tail
- pauses longer than 1.6 s inside a clip are shortened to 1.0 s
- one loudness gain for the whole take (about -16 LUFS on speech) with a soft peak limit at -1 dBFS
"""
import json, subprocess, sys, os
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt
import noisereduce as nr, pyloudnorm as pyln, imageio_ffmpeg

FR = 0.01  # analysis frame, seconds


def frames_db(x, sr):
    n = int(sr * FR); k = len(x) // n
    r = np.sqrt(np.mean(x[:k * n].reshape(k, n) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(r)


def runs(mask):
    """(start, end) frame runs where mask is True."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def main(src, plan_p, words_p, wav_dir, mp3_dir):
    x, sr = sf.read(src, dtype="float32")
    plan = json.load(open(plan_p)); words = json.load(open(words_p))["words"]
    x = sosfiltfilt(butter(4, 80, "hp", fs=sr, output="sos"), x).astype(np.float32)

    # noise profile: quietest 1.5 s window in the first 6 s
    db = frames_db(x[: sr * 6], sr)
    w = int(1.5 / FR)
    i0 = int(np.argmin(np.convolve(db, np.ones(w) / w, "valid")))
    noise = x[int(i0 * FR * sr): int((i0 * FR + 1.5) * sr)]
    x = nr.reduce_noise(y=x, sr=sr, y_noise=noise, stationary=True, prop_decrease=0.85).astype(np.float32)

    db = frames_db(x, sr)
    floor = np.percentile(db, 10); speech = np.percentile(db, 95)
    thr = max(floor + 12, speech - 38)
    print(f"noise floor {floor:.1f} dB, speech {speech:.1f} dB, silence threshold {thr:.1f} dB")
    voiced = db > thr

    dur = len(x) / sr

    def longest_gap(a, b, near):
        """Longest silent run (>= 0.2 s) inside [a, b] seconds; ties go to the one nearest `near`."""
        fa, fb = max(0, int(a / FR)), min(len(voiced), int(b / FR))
        best = None
        for s0, s1 in runs(~voiced[fa:fb]):
            g0, g1 = (fa + s0) * FR, (fa + s1) * FR
            if g1 - g0 < 0.2: continue
            key = (round(g1 - g0, 1), -abs((g0 + g1) / 2 - near))
            if best is None or key > best[0]: best = (key, g0, g1)
        return (best[1], best[2]) if best else None

    segs, warn = [], {}
    for k, c in enumerate(plan):
        if not c.get("found"): segs.append(None); continue
        w0, w1 = words[c["w0"]], words[c["w1"]]
        # The cut between two clips is the longest pause between the previous clip's last matched
        # word and this clip's first matched word. Unmatched words in between (an ad-libbed
        # "in total", a misheard "W V") go with whichever side of that pause they are on.
        pc = plan[k - 1] if k > 0 and plan[k - 1].get("found") else None
        nc = plan[k + 1] if k + 1 < len(plan) and plan[k + 1].get("found") else None
        prev = words[pc["w1"]] if pc else dict(s=0.0, e=0.0)
        nxt = words[nc["w0"]] if nc else dict(s=dur, e=dur)
        g = longest_gap(prev["s"], w0["e"], w0["s"])
        if g: a = max(g[0], g[1] - 0.10)
        else: a = (prev["e"] + w0["s"]) / 2; warn[c["id"]] = "no clear pause before it"
        g = longest_gap(w1["s"], nxt["e"], w1["e"])
        if g: b = min(g[1], g[0] + 0.25)
        else: b = (w1["e"] + nxt["s"]) / 2; warn[c["id"]] = warn.get(c["id"], "") + " no clear pause after it"
        # words left out between this clip and the next (a false start?) are worth a look
        lost = [w["w"].strip() for w in words[c["w1"] + 1:(nc["w0"] if nc else len(words))] if w["s"] >= b - 0.05 and w["e"] <= (nxt["s"] + 0.3)]
        if lost and nc: warn[c["id"]] = warn.get(c["id"], "") + f" words dropped after it: {' '.join(lost)}"
        y = x[int(a * sr): int(b * sr)].copy()
        # shorten long pauses inside the clip
        vd = frames_db(y, sr) > thr
        cut, last = [], 0
        for s0, s1 in runs(~vd):
            if s0 == 0 or s1 >= len(vd): continue           # leading/trailing silence handled by trim
            if (s1 - s0) * FR > 1.6:
                keep = int(1.0 / FR); m0 = s0 + keep // 2; m1 = s1 - keep // 2
                cut.append((int(m0 * FR * sr), int(m1 * FR * sr)))
        if cut:
            parts, pos, xf = [], 0, int(0.02 * sr)
            for c0, c1 in cut:
                parts.append(y[pos:c0]); pos = c1
            parts.append(y[pos:])
            out = parts[0]
            for p in parts[1:]:
                ramp = np.linspace(0, 1, xf, dtype=np.float32)
                out = np.r_[out[:-xf], out[-xf:] * (1 - ramp) + p[:xf] * ramp, p[xf:]]
            y = out
        segs.append(dict(y=y, a=a, b=b, shortened=round(float(sum(c1 - c0 for c0, c1 in cut)) / sr, 2)))

    # one gain for everything, measured on the clips themselves
    meter = pyln.Meter(sr)
    allspeech = np.concatenate([s["y"] for s in segs if s])
    gain = 10 ** ((-16.0 - meter.integrated_loudness(allspeech)) / 20)
    T, K = 0.7, 0.19                                    # soft limit: never above 0.89 (-1 dBFS)
    lim = lambda v: np.where(np.abs(v) > T, np.sign(v) * (T + K * np.tanh((np.abs(v) - T) / K)), v)
    os.makedirs(wav_dir, exist_ok=True); os.makedirs(mp3_dir, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    report = []
    for c, s in zip(plan, segs):
        if not s: report.append(dict(id=c["id"], missing=True)); continue
        y = lim(s["y"] * gain).astype(np.float32)
        fi, fo = int(0.01 * sr), int(0.04 * sr)
        y[:fi] *= np.linspace(0, 1, fi); y[-fo:] *= np.linspace(1, 0, fo)
        wp = os.path.join(wav_dir, c["id"] + ".wav")
        sf.write(wp, y, sr, subtype="PCM_16")
        subprocess.run([ff, "-v", "error", "-y", "-i", wp, "-ac", "1", "-c:a", "libmp3lame", "-q:a", "4",
                        os.path.join(mp3_dir, c["id"] + ".mp3")], check=True)
        report.append(dict(id=c["id"], dur=round(len(y) / sr, 2), anim_s=c["anim_s"], src=[round(float(s["a"]), 2), round(float(s["b"]), 2)],
                           shortened=s["shortened"], peak_db=round(float(20 * np.log10(np.abs(y).max() + 1e-9)), 1),
                           warn=warn.get(c["id"], "")))
    json.dump(report, open(os.path.join(os.path.dirname(plan_p), "cut_report.json"), "w"), indent=1)
    print(f"gain {20*np.log10(gain):+.1f} dB; wrote {sum(1 for s in segs if s)} clips, "
          f"total {sum(r.get('dur', 0) for r in report):.0f} s")
    for r in report:
        if r.get("missing"): print(f"{r['id']:8s} MISSING"); continue
        extra = f"  (pauses shortened by {r['shortened']}s)" if r["shortened"] else ""
        w = f"  !! {r['warn'].strip()}" if r["warn"] else ""
        print(f"{r['id']:8s} {r['src'][0]:7.2f}-{r['src'][1]:7.2f}  {r['dur']:5.1f}s  (animation {r['anim_s']:4.1f}s)  peak {r['peak_db']:5.1f} dB{extra}{w}")


if __name__ == "__main__":
    main(*sys.argv[1:6])
