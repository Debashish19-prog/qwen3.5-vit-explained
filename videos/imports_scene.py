"""3Blue1Brown-style explainer for the four import lines of jev.ipynb.

Render (silent):  manim -qh --fps 30 imports_scene.py ImportsExplained
Then mux.py adds the narration, using audio/timeline.json written by this scene.

Sync: each narration clip is a "segment". self.seg(key) starts one, and
self.cue(word) waits until that word is spoken (timings from audio/words.json),
so animations land on the words that describe them. No LaTeX is needed.
"""
import json
from pathlib import Path

import numpy as np
from manim import *

HERE = Path(__file__).parent
DUR = json.loads((HERE / "audio" / "durations.json").read_text())
WORDS = json.loads((HERE / "audio" / "words.json").read_text())
GAP = 0.6  # silence after each clip

config.background_color = "#0B0B0E"

MONO = "DejaVu Sans Mono"
SANS = "Lato"
C_BLUE, C_TEAL, C_GREEN = "#58C4DD", "#5CD0B3", "#83C167"
C_YELLOW, C_ORANGE, C_RED, C_PINK = "#F4D345", "#FF862F", "#FC6255", "#D147BD"
C_GREY = "#8A8A8A"
KW = C_ORANGE  # python keywords in code

LINES = [
    f'<span foreground="{KW}">import</span> torch',
    f'<span foreground="{KW}">import</span> torch.nn <span foreground="{KW}">as</span> <span foreground="{C_BLUE}">nn</span>',
    f'<span foreground="{KW}">import</span> torch.nn.functional <span foreground="{KW}">as</span> <span foreground="{C_GREEN}">F</span>',
    f'<span foreground="{KW}">from</span> dataclasses <span foreground="{KW}">import</span> <span foreground="{C_YELLOW}">dataclass</span>',
]


def mono(s, size=30, color=WHITE, **kw):
    return Text(s, font=MONO, font_size=size, color=color, **kw)


def sans(s, size=30, color=WHITE, **kw):
    return Text(s, font=SANS, font_size=size, color=color, **kw)


def fit(mob, max_width):
    if mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    return mob


def grid(values, cell=0.9, color=C_BLUE, size=34):
    cells, nums = VGroup(), VGroup()
    for r, row in enumerate(values):
        for c, v in enumerate(row):
            sq = Square(cell, stroke_color=color, stroke_width=3, fill_color=color, fill_opacity=0.12)
            sq.move_to(RIGHT * c * cell + DOWN * r * cell)
            cells.add(sq)
            nums.add(mono(str(v), size).move_to(sq))
    return VGroup(cells, nums)


def slab(color, rows=5, cols=16, cw=0.3):
    return VGroup(*[
        Rectangle(width=cw, height=cw, stroke_width=1.5, stroke_color=color,
                  fill_color=color, fill_opacity=0.25).move_to(RIGHT * c * cw + DOWN * r * cw)
        for r in range(rows) for c in range(cols)
    ])


def gpu_box(center, w=3.0, h=2.4):
    box = RoundedRectangle(corner_radius=0.15, width=w, height=h, stroke_color=C_GREEN, stroke_width=4)
    pins = VGroup()
    for side in (LEFT, RIGHT):
        for k in np.linspace(-0.35, 0.35, 5):
            p = box.get_edge_center(side) + UP * k * h
            pins.add(Line(p, p + side * 0.18, stroke_color=C_GREEN, stroke_width=3))
    label = mono("GPU", 30, C_GREEN).next_to(box.get_top(), DOWN, buff=0.15)
    return VGroup(box, pins, label).move_to(center)


class ImportsExplained(Scene):
    # ---------- narration sync ----------
    def seg(self, key):
        self.end_seg()
        self.key, self.t0, self.word_i = key, self.renderer.time, 0
        self.timeline.append([key, round(self.t0, 3)])

    def cue(self, word, lead=0.15):
        words = WORDS[self.key]
        for i in range(self.word_i, len(words)):
            if words[i][1].strip(".,:;?!'").lower() == word.lower():
                self.word_i = i + 1
                dt = self.t0 + words[i][0] - lead - self.renderer.time
                if dt > 1 / config.frame_rate:
                    self.wait(dt)
                return
        raise ValueError(f"cue {word!r} not found in segment {self.key!r} after word {self.word_i}")

    def end_seg(self):
        if getattr(self, "key", None):
            dt = self.t0 + DUR[self.key] + GAP - self.renderer.time
            if dt > 1 / config.frame_rate:
                self.wait(dt)

    # ---------- helpers ----------
    def focus(self, i):
        anims = [l.animate.set_opacity(1 if j == i else 0.3) for j, l in enumerate(self.code)]
        target = SurroundingRectangle(self.code[i], color=C_YELLOW, buff=0.07, stroke_width=2)
        if self.hl is None:
            self.hl = target
            anims.append(Create(target))
        else:
            anims.append(Transform(self.hl, target))
        return anims

    def section_title(self, left, right, color):
        t = VGroup(mono(left, 34, color), Text("→", font="DejaVu Sans", font_size=34, color=C_GREY),
                   sans(right, 34)).arrange(RIGHT, buff=0.25)
        return t.to_corner(UR, buff=0.5)

    def clear_content(self, run_time=0.5, keep=()):
        keep = {self.code, self.hl, *keep}
        rest = [m for m in self.mobjects if m not in keep]
        if rest:
            self.play(*[FadeOut(m) for m in rest], run_time=run_time)

    # ---------- the video ----------
    def construct(self):
        self.timeline, self.key, self.hl = [], None, None
        self.code = VGroup(*[MarkupText(l, font=MONO, font_size=40) for l in LINES])
        self.code.arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(DOWN * 0.3)

        self.intro()
        self.part_torch()
        self.part_nn()
        self.part_functional()
        self.part_dataclass()
        self.outro()

        (HERE / "audio" / "timeline.json").write_text(json.dumps(self.timeline, indent=1))

    def intro(self):
        self.seg("intro")
        title = sans("Four lines before any model", 46, C_YELLOW).to_edge(UP, buff=0.9)
        self.play(Write(title), run_time=1.4)
        self.cue("These")
        self.play(LaggedStart(*[FadeIn(l, shift=RIGHT * 0.3) for l in self.code], lag_ratio=0.35), run_time=2.2)
        self.cue("one")
        self.play(FadeOut(title), self.code.animate.scale(0.55).to_corner(UL, buff=0.35), run_time=1.2)

    # ----- import torch -----
    def part_torch(self):
        self.seg("torch_1")
        sec = self.section_title("torch", "tensors", C_BLUE)
        self.play(*self.focus(0), FadeIn(sec, shift=DOWN * 0.2), run_time=0.8)

        self.cue("tensor")
        g = grid([[1, 2, 3], [4, 5, 6]]).move_to(LEFT * 1.5 + DOWN * 1.1)
        cells, nums = g
        name = mono("a =", 34).next_to(g, LEFT, buff=0.4)
        self.play(LaggedStart(*[Create(c) for c in cells], lag_ratio=0.1), FadeIn(name), run_time=1.0)
        self.play(LaggedStart(*[FadeIn(n, scale=0.5) for n in nums], lag_ratio=0.1), run_time=0.8)

        self.cue("two")
        b_rows = Brace(cells, RIGHT, color=C_GREY)
        t_rows = sans("2 rows", 26, C_GREY).next_to(b_rows, RIGHT)
        self.play(GrowFromCenter(b_rows), FadeIn(t_rows), run_time=0.6)
        self.cue("three")
        b_cols = Brace(cells, UP, color=C_GREY)
        t_cols = sans("3 columns", 26, C_GREY).next_to(b_cols, UP)
        self.play(GrowFromCenter(b_cols), FadeIn(t_cols), run_time=0.6)
        self.cue("shape")
        shape = mono("a.shape  →  (2, 3)", 30, C_YELLOW).next_to(g, DOWN, buff=0.5)
        self.play(Write(shape), run_time=1.0)

        # torch_2: maths on the whole grid
        self.seg("torch_2")
        self.play(FadeOut(VGroup(b_rows, t_rows, b_cols, t_cols, shape)), run_time=0.5)
        self.cue("Multiply")
        op = mono("b = a * 2", 30, C_YELLOW).next_to(g, DOWN, buff=0.5)
        self.play(FadeIn(op, shift=UP * 0.2), run_time=0.6)
        self.cue("doubles", lead=0.6)
        doubled = VGroup(*[mono(str(2 * v), 34).move_to(c) for v, c in zip([1, 2, 3, 4, 5, 6], cells)])
        self.play(Transform(nums, doubled), name.animate.become(mono("b =", 34).move_to(name)),
                  cells.animate.set_fill(C_YELLOW, 0.35), run_time=0.9)
        self.play(cells.animate.set_fill(C_BLUE, 0.12), run_time=0.4)

        self.cue("mean")
        op2 = mono("b.mean(dim=-1)", 30, C_YELLOW).move_to(op)
        self.play(Transform(op, op2), run_time=0.6)
        self.cue("collapses", lead=0.5)
        means = VGroup()
        for r, val in enumerate([4, 10]):
            sq = Square(0.9, stroke_color=C_YELLOW, stroke_width=3, fill_color=C_YELLOW, fill_opacity=0.15)
            sq.move_to(cells[3 * r + 2]).shift(RIGHT * 2.2)
            means.add(VGroup(sq, mono(str(val), 34).move_to(sq)))
        arrow = Arrow(cells.get_right() + RIGHT * 0.15, means.get_left() + LEFT * 0.15, buff=0, color=C_GREY)
        self.play(GrowArrow(arrow), *[
            ReplacementTransform(VGroup(*cells[3 * r:3 * r + 3], *nums[3 * r:3 * r + 3]).copy(), means[r])
            for r in range(2)], run_time=1.2)

        # torch_3: the real shape in the notebook, then the GPU
        self.seg("torch_3")
        self.play(FadeOut(VGroup(g, name, op, means, arrow)), run_time=0.5)
        self.cue("three")
        front, back = slab(C_BLUE), slab(C_TEAL).shift(UP * 0.35 + RIGHT * 0.35)
        tensor = VGroup(back, front).move_to(LEFT * 1.6 + DOWN * 1.3)
        code = mono("x = torch.randn(2, 5, 256)", 30, C_YELLOW).next_to(tensor, UP, buff=0.45)
        self.play(Write(code), run_time=1.0)
        self.cue("two")
        self.play(LaggedStart(FadeIn(back, shift=UP * 0.2), FadeIn(front, shift=UP * 0.2), lag_ratio=0.4), run_time=0.9)
        t_seq = sans("2 sequences", 24, C_GREY).next_to(back, RIGHT, buff=0.3).align_to(back, UP)
        self.play(FadeIn(t_seq), run_time=0.4)
        self.cue("five")
        b_tok = Brace(front, LEFT, color=C_GREY)
        t_tok = sans("5 tokens", 24, C_GREY).next_to(b_tok, LEFT)
        rows = [VGroup(*front[16 * r:16 * r + 16]) for r in range(5)]
        self.play(GrowFromCenter(b_tok), FadeIn(t_tok),
                  LaggedStart(*[Indicate(r, color=C_YELLOW, scale_factor=1.03) for r in rows], lag_ratio=0.15),
                  run_time=1.2)
        self.cue("hundred")
        b_dim = Brace(front, DOWN, color=C_GREY)
        t_dim = sans("256 numbers per token", 24, C_GREY).next_to(b_dim, DOWN)
        self.play(GrowFromCenter(b_dim), FadeIn(t_dim), run_time=0.7)

        self.cue("GPU", lead=0.8)
        gpu = gpu_box(RIGHT * 4.6 + DOWN * 1.0)
        self.play(FadeIn(gpu), FadeOut(VGroup(b_tok, t_tok, b_dim, t_dim, t_seq)), run_time=0.6)
        to_cuda = mono("x = x.to('cuda')", 26, C_GREEN).next_to(gpu, DOWN, buff=0.3)
        self.play(tensor.animate.scale(0.42).move_to(gpu[0].get_center() + DOWN * 0.2),
                  Transform(code, to_cuda), run_time=1.3)
        self.cue("parallel", lead=0.6)
        self.play(*[c.animate.set_fill(C_YELLOW, 0.9) for c in [*front, *back]], rate_func=there_and_back, run_time=1.0)

    # ----- import torch.nn as nn -----
    def part_nn(self):
        self.seg("nn_1")
        self.clear_content()
        sec = self.section_title("nn", "layers that learn", C_BLUE)
        self.play(*self.focus(1), FadeIn(sec, shift=DOWN * 0.2), run_time=0.8)

        self.cue("Linear")
        y0 = -1.0
        ins = VGroup(*[Circle(0.3, color=WHITE, stroke_width=3).move_to([-4.8, y0 + d, 0]) for d in (1.1, 0, -1.1)])
        outs = VGroup(*[Circle(0.3, color=WHITE, stroke_width=3).move_to([-1.6, y0 + d, 0]) for d in (0.55, -0.55)])
        code = mono("nn.Linear(3, 2)", 32, C_YELLOW).move_to([-3.2, 1.0, 0])
        self.play(Write(code), run_time=0.8)
        self.cue("connects")
        t_in = sans("3 inputs", 24, C_GREY).next_to(ins, DOWN, buff=0.3)
        t_out = sans("2 outputs", 24, C_GREY).next_to(outs, DOWN, buff=0.3).align_to(t_in, DOWN)
        self.play(LaggedStart(*[GrowFromCenter(c) for c in ins], lag_ratio=0.2), FadeIn(t_in), run_time=0.8)
        self.play(LaggedStart(*[GrowFromCenter(c) for c in outs], lag_ratio=0.2), FadeIn(t_out), run_time=0.7)

        self.cue("Every")
        lines = VGroup(*[Line(i.get_right(), o.get_left(), stroke_color=C_GREY, stroke_width=3)
                         for o in outs for i in ins])  # order: (out0: in0,in1,in2), (out1: ...)
        self.play(LaggedStart(*[Create(l) for l in lines], lag_ratio=0.15), run_time=1.0)
        self.cue("six", lead=0.9)
        colors = [C_BLUE, C_TEAL, C_GREEN, C_YELLOW, C_ORANGE, C_PINK]
        count = mono("0", 34).move_to([-3.2, -3.4, 0])
        self.add(count)
        for k, (l, col) in enumerate(zip(lines, colors)):
            self.play(l.animate.set_stroke(col, width=5),
                      Transform(count, mono(f"{k + 1} weight" + ("s" if k else ""), 34).move_to(count)), run_time=0.18)

        self.cue("stored")
        mat = VGroup()
        for o in range(2):
            for i in range(3):
                sq = Square(0.8, stroke_color=colors[3 * o + i], stroke_width=3,
                            fill_color=colors[3 * o + i], fill_opacity=0.5)
                mat.add(sq.move_to([2.2 + 0.8 * i, y0 + 0.4 - 0.8 * o, 0]))
        mat_name = mono("weight", 28).next_to(mat, UP, buff=0.3)
        mat_shape = mono("shape (2, 3)", 26, C_YELLOW).next_to(mat, DOWN, buff=0.3)
        mat_note = sans("rows = outputs, columns = inputs", 22, C_GREY).next_to(mat_shape, DOWN, buff=0.15)
        self.play(LaggedStart(*[ReplacementTransform(l.copy(), s) for l, s in zip(lines, mat)], lag_ratio=0.12),
                  FadeIn(mat_name), run_time=1.3)
        self.play(FadeIn(mat_shape), FadeIn(mat_note), run_time=0.5)

        # nn_2: data flows through, training nudges the weights
        self.seg("nn_2")
        self.play(FadeOut(count), run_time=0.3)
        self.cue("Push")
        xin = VGroup(*[mono(str(v), 28).move_to(c) for v, c in zip((1, 2, 3), ins)])
        self.play(FadeIn(xin, scale=0.5), run_time=0.5)
        self.play(*[ShowPassingFlash(l.copy().set_stroke(WHITE, width=8), time_width=0.5) for l in lines], run_time=0.9)
        yout = VGroup(*[mono(v, 22).move_to(c) for v, c in zip(("0.8", "-1.3"), outs)])
        self.play(FadeIn(yout, scale=0.5), run_time=0.4)

        self.cue("nudged")
        tag = sans("training nudges every weight", 26, C_YELLOW).move_to([-3.2, -3.4, 0])
        self.play(FadeIn(tag), run_time=0.4)
        rng = np.random.default_rng(3)
        for vals in (("1.1", "-0.9"), ("1.6", "-0.4"), ("2.0", "-0.1")):
            widths = rng.uniform(1.5, 9, size=6)
            self.play(*[l.animate.set_stroke(width=w) for l, w in zip(lines, widths)],
                      *[s.animate.set_fill(opacity=0.2 + 0.7 * (w - 1.5) / 7.5) for s, w in zip(mat, widths)],
                      Transform(yout, VGroup(*[mono(v, 22).move_to(c) for v, c in zip(vals, outs)])),
                      run_time=0.7)

        # nn_3: nn.Module, the container
        self.seg("nn_3")
        self.clear_content(0.4, keep=[sec])
        self.cue("Module")
        box = RoundedRectangle(corner_radius=0.2, width=7.0, height=3.9, stroke_color=C_BLUE, stroke_width=4)
        box.move_to([-2.4, -1.2, 0])
        head = mono("class SwiGLUMLP(nn.Module)", 26, C_BLUE).next_to(box.get_top(), DOWN, buff=0.3)
        self.play(Create(box), Write(head), run_time=1.0)
        self.cue("three")
        inner = VGroup()
        for s in ("gate_proj = nn.Linear(256, 896)", "up_proj   = nn.Linear(256, 896)", "down_proj = nn.Linear(896, 256)"):
            r = RoundedRectangle(corner_radius=0.1, width=6.2, height=0.7, stroke_color=C_GREY, stroke_width=2)
            inner.add(VGroup(r, fit(mono(s, 24), 5.8).move_to(r)))
        inner.arrange(DOWN, buff=0.2).next_to(head, DOWN, buff=0.3)
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.3) for b in inner], lag_ratio=0.3), run_time=1.2)
        self.cue("track")
        tracked = sans("tracks all 688,128 weights inside", 24, C_YELLOW).next_to(box, DOWN, buff=0.25)
        self.play(LaggedStart(*[Indicate(b[0], color=C_YELLOW) for b in inner], lag_ratio=0.2), FadeIn(tracked), run_time=1.2)

        module = VGroup(box, head, inner)
        self.cue("GPU", lead=0.5)
        gpu = gpu_box([4.6, 0.0, 0], w=2.8, h=2.2)
        self.play(FadeIn(gpu), run_time=0.4)
        to_gpu = mono("mlp.to('cuda')", 22, C_GREEN).next_to(gpu, LEFT, buff=0.3)
        self.play(module.animate.scale(0.3).move_to(gpu[0].get_center() + DOWN * 0.2),
                  FadeOut(tracked), FadeIn(to_gpu), run_time=1.0)
        self.cue("saving")
        page = Polygon([-0.6, 0.8, 0], [0.3, 0.8, 0], [0.6, 0.5, 0], [0.6, -0.8, 0], [-0.6, -0.8, 0],
                       stroke_color=WHITE, stroke_width=3).move_to([4.6, -2.4, 0])
        fname = mono("mlp.pt", 22).next_to(page, LEFT, buff=0.3)
        self.play(Create(page), FadeIn(fname), TransformFromCopy(module, module.copy().scale(0.45).move_to(page)),
                  run_time=1.0)

    # ----- import torch.nn.functional as F -----
    def part_functional(self):
        self.seg("f_1")
        self.clear_content()
        sec = self.section_title("F", "functions, no weights", C_GREEN)
        self.play(*self.focus(2), FadeIn(sec, shift=DOWN * 0.2), run_time=0.8)

        self.cue("functions", lead=0.4)
        box = RoundedRectangle(corner_radius=0.2, width=3.4, height=2.0, stroke_color=C_GREEN, stroke_width=4)
        box.move_to(DOWN * 1.1)
        name = mono("F.silu", 36, C_GREEN).move_to(box.get_center() + UP * 0.35)
        a_in = Arrow(box.get_left() + LEFT * 2.0, box.get_left(), buff=0.1, color=C_GREY)
        a_out = Arrow(box.get_right(), box.get_right() + RIGHT * 2.0, buff=0.1, color=C_GREY)
        self.play(Create(box), Write(name), GrowArrow(a_in), GrowArrow(a_out), run_time=1.0)
        self.cue("no")
        empty = sans("no weights inside", 24, C_GREY).move_to(box.get_center() + DOWN * 0.4)
        self.play(FadeIn(empty), run_time=0.5)
        self.cue("Numbers")
        xin = mono("[-2, 0, 2]", 28).next_to(a_in, LEFT, buff=0.2)
        self.play(FadeIn(xin, shift=RIGHT * 0.3), run_time=0.4)
        self.play(xin.animate.move_to(box).scale(0.3).set_opacity(0), run_time=0.6)
        self.cue("out", lead=0.4)
        yout = mono("[-0.24, 0.00, 1.76]", 28, C_YELLOW).next_to(a_out, RIGHT, buff=0.2)
        self.play(FadeIn(yout, shift=RIGHT * 0.4), Indicate(box, color=C_GREEN, scale_factor=1.05), run_time=0.6)

        # f_2: the silu curve
        self.seg("f_2")
        self.clear_content(0.3, keep=[sec])
        axes = Axes(x_range=[-4, 4, 1], y_range=[-1, 4, 1], x_length=7.5, y_length=4.0, tips=False,
                    axis_config={"include_numbers": False, "color": C_GREY}).move_to(DOWN * 1.2)
        silu = lambda z: z / (1 + np.exp(-z))
        ident = DashedVMobject(axes.plot(lambda z: z, x_range=[-1, 4], color=C_GREY), num_dashes=30)
        t_ident = mono("y = z", 22, C_GREY).next_to(axes.c2p(3.6, 3.6), LEFT, buff=0.15)
        graph = axes.plot(silu, x_range=[-4, 4], color=C_BLUE, stroke_width=5)
        label = mono("F.silu(z) = z · sigmoid(z)", 26, C_BLUE).next_to(axes, UP, buff=0.1).align_to(axes, LEFT)
        self.play(Create(axes), FadeIn(ident), FadeIn(t_ident), run_time=0.6)
        self.cue("bends")
        self.play(Create(graph), Write(label), run_time=1.1)
        self.cue("Negative")
        t = ValueTracker(-4)
        dot = always_redraw(lambda: Dot(axes.c2p(t.get_value(), silu(t.get_value())), color=C_YELLOW, radius=0.09))
        self.add(dot)
        neg = sans("squashed toward 0", 24, C_YELLOW).next_to(axes.c2p(-2.5, 0), UP, buff=0.5)
        self.play(t.animate.set_value(0), FadeIn(neg), run_time=2.3)
        self.cue("positive")
        pos = sans("almost unchanged", 24, C_YELLOW).next_to(axes.c2p(2.0, 2.0), RIGHT, buff=0.4)
        self.play(t.animate.set_value(4), FadeIn(pos), run_time=2.0)

        # f_3: softmax
        self.seg("f_3")
        self.remove(dot)
        self.clear_content(0.3, keep=[sec])
        base_y = -1.6
        scores, probs = [-2, 0, 2], [0.016, 0.117, 0.867]

        def bars(vals, scale, x0, color, fmt):
            g, labels = VGroup(), VGroup()
            for k, v in enumerate(vals):
                h = max(abs(v) * scale, 0.03)
                r = Rectangle(width=0.7, height=h, stroke_width=0, fill_color=color, fill_opacity=0.85)
                r.move_to([x0 + k * 1.0, base_y + (h / 2 if v >= 0 else -h / 2), 0])
                g.add(r)
                labels.add(mono(fmt(v), 22).next_to(r, UP if v >= 0 else DOWN, buff=0.1))
            return g, labels

        s_bars, s_lab = bars(scores, 0.6, -5.0, C_BLUE, lambda v: str(v))
        p_bars, p_lab = bars(probs, 3.0, 1.8, C_GREEN, lambda v: f"{v:.2f}")
        s_base = Line([-5.6, base_y, 0], [-2.4, base_y, 0], color=C_GREY)
        p_base = Line([1.2, base_y, 0], [4.4, base_y, 0], color=C_GREY)
        s_title = sans("scores", 26, C_GREY).move_to([-4.0, -3.4, 0])
        p_title = sans("probabilities", 26, C_GREY).move_to([2.8, -3.4, 0])
        self.cue("softmax")
        self.play(Create(s_base), LaggedStart(*[GrowFromEdge(b, DOWN if v >= 0 else UP) for b, v in zip(s_bars, scores)],
                                              lag_ratio=0.2), FadeIn(s_lab), FadeIn(s_title), run_time=1.0)
        self.cue("probabilities", lead=0.6)
        arrow = Arrow([-2.1, base_y + 0.3, 0], [0.9, base_y + 0.3, 0], color=C_GREY)
        f_name = mono("F.softmax", 26, C_GREEN).next_to(arrow, UP, buff=0.1)
        self.play(GrowArrow(arrow), Write(f_name), Create(p_base), FadeIn(p_title), run_time=0.7)
        self.play(TransformFromCopy(s_bars, p_bars), FadeIn(p_lab), run_time=1.0)
        self.cue("one")
        total = mono("sum = 1.00", 26, C_YELLOW).next_to(p_base, DOWN, buff=0.3)
        self.play(FadeIn(total), run_time=0.4)
        self.cue("biggest")
        self.play(Indicate(p_bars[2], color=C_YELLOW), Indicate(s_bars[2], color=C_YELLOW), run_time=1.0)

        # f_4: the rule, nn vs F
        self.seg("f_4")
        self.clear_content(0.4, keep=[sec])

        def card(x, head, color, l1, l2, code):
            box = RoundedRectangle(corner_radius=0.2, width=6.0, height=3.4, stroke_color=color, stroke_width=4)
            box.move_to([x, -1.3, 0])
            h = mono(head, 40, color)
            b1, b2 = sans(l1, 26), sans(l2, 26)
            c = fit(mono(code, 22, C_YELLOW), 5.4)
            body = VGroup(h, b1, b2, c).arrange(DOWN, buff=0.28).move_to(box)
            return VGroup(box, body)

        left = card(-3.3, "nn", C_BLUE, "has weights to learn", "create once, in __init__",
                    "self.up_proj = nn.Linear(256, 896)")
        right = card(3.3, "F", C_GREEN, "pure maths, no weights", "just call it, in forward", "y = F.silu(x)")
        self.cue("weights")
        self.play(FadeIn(left, shift=UP * 0.3), run_time=0.8)
        self.cue("pure")
        self.play(FadeIn(right, shift=UP * 0.3), run_time=0.8)

    # ----- from dataclasses import dataclass -----
    def part_dataclass(self):
        self.seg("dc_1")
        self.clear_content()
        sec = self.section_title("dataclass", "one box of settings", C_YELLOW)
        self.play(*self.focus(3), FadeIn(sec, shift=DOWN * 0.2), run_time=0.8)

        self.cue("Data")
        deco = mono("@dataclass", 28, C_YELLOW)
        cls = mono("class MiniQwenConfig:", 28)
        fields = VGroup(*[mono(s, 28, t2c={v: C_ORANGE}) for s, v in (
            ("hidden_size: int = 256", "256"), ("num_hidden_layers: int = 8", "8"),
            ("intermediate_size: int = 896", "896"), ("vocab_size: int = 512", "512"))])
        fields.arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        cfg = VGroup(deco, cls, fields).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        fields.shift(RIGHT * 0.6)
        cfg.move_to([-3.3, -1.2, 0])
        fit(cfg, 6.2)
        self.play(Write(deco), Write(cls), run_time=1.0)
        self.cue("named")
        self.play(LaggedStart(*[FadeIn(f, shift=RIGHT * 0.3) for f in fields], lag_ratio=0.25), run_time=1.2)
        self.cue("one", lead=0.3)
        frame = SurroundingRectangle(cfg, color=C_BLUE, buff=0.3, stroke_width=3)
        self.play(Create(frame), run_time=0.8)

        # dc_2: every layer reads from it; change one number
        self.seg("dc_2")
        hidden = fields[0]
        blocks = VGroup()
        for name, y, h in (("RMSNorm", 0.4, 0.9), ("SwiGLUMLP", -1.6, 1.3)):
            r = RoundedRectangle(corner_radius=0.15, width=2.0, height=h, stroke_color=C_TEAL, stroke_width=3,
                                 fill_color=C_TEAL, fill_opacity=0.12).move_to([3.8, y, 0])
            blocks.add(VGroup(r, sans(name, 26).move_to(r)))
        arrows = always_redraw(lambda: VGroup(*[
            Arrow(hidden.get_right() + RIGHT * 0.1, b[0].get_left(), buff=0.1, color=C_GREY, stroke_width=3)
            for b in blocks]))
        dims = VGroup(*[mono("hidden 256", 20, C_GREY).next_to(b, DOWN, buff=0.12) for b in blocks])
        self.cue("Every")
        self.play(LaggedStart(*[FadeIn(b) for b in blocks], lag_ratio=0.3), FadeIn(dims), run_time=0.8)
        self.play(Create(arrows), run_time=0.6)

        self.cue("Change")
        new_hidden = mono("hidden_size: int = 1024", 28, t2c={"1024": C_YELLOW})
        new_hidden.match_height(hidden).move_to(hidden, aligned_edge=LEFT)
        call = mono("MiniQwenConfig(hidden_size=1024)", 24, C_YELLOW).move_to([0, -3.6, 0])
        self.play(Transform(hidden, new_hidden), FadeIn(call), run_time=0.8)
        self.cue("network", lead=0.5)
        new_dims = VGroup(*[mono("hidden 1024", 20, C_YELLOW).next_to(b, DOWN, buff=0.12) for b in blocks])
        self.play(*[b[0].animate.stretch_to_fit_width(3.4) for b in blocks], Transform(dims, new_dims), run_time=1.0)

    def outro(self):
        self.seg("outro")
        for m in self.mobjects:
            m.clear_updaters()
        self.play(*[FadeOut(m) for m in self.mobjects if m not in (self.code,)], run_time=0.5)
        title = sans("Four lines, four jobs", 44, C_YELLOW).to_edge(UP, buff=0.6)
        ys = [1.4, 0.2, -1.0, -2.2]
        f = min(0.85 / 0.55, 6.0 / max(l.width for l in self.code))  # widest line fits left of the arrows
        anims = []
        for l, y in zip(self.code, ys):
            w = l.width * f
            anims.append(l.animate.set_opacity(1).scale(f).move_to([-6.3 + w / 2, y, 0]))
        self.play(FadeIn(title), *anims, run_time=1.2)

        roles = ["tensors: numbers with a shape", "layers with learnable weights",
                 "maths with no weights", "one box for every setting"]
        cues = ["Torch", "layers", "maths", "data"]
        for role, y, word in zip(roles, ys, cues):
            self.cue(word, lead=0.4)
            arrow = Text("→", font="DejaVu Sans", font_size=36, color=C_GREY).move_to([0.6, y, 0])
            r = sans(role, 32).next_to(arrow, RIGHT, buff=0.35)
            self.play(FadeIn(arrow), FadeIn(r, shift=LEFT * 0.2), run_time=0.6)

        self.cue("Next")
        nxt = sans("Next: building RMSNorm", 34, C_BLUE).move_to([0, -3.4, 0])
        self.play(Write(nxt), run_time=1.0)
        self.end_seg()
        self.key = None
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=1.0)
