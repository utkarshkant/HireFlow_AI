"""
Generates the HireFlow architecture diagram and a step-by-step workflow animation.

Outputs (written next to this script, in docs/):
    hireflow_architecture.png   static diagram (high resolution)
    hireflow_architecture.svg   static diagram (vector, scales to any size)
    hireflow_workflow.gif       animated walkthrough (plays anywhere, incl. GitHub/slides)
    hireflow_workflow.mp4       same animation as a video (smaller, sharper)

Run:   pip install matplotlib imageio imageio-ffmpeg
       python docs/make_architecture_animation.py

These libraries are only for this teaching asset, so they are not in requirements.txt.
To change the story, edit the STEPS list below.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from PIL import Image
import imageio.v2 as imageio

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

# Colour ramps: (fill, border, title text, subtitle text)
COLORS = {
    "gray":   ("#F1EFE8", "#5F5E5A", "#2C2C2A", "#5F5E5A"),
    "teal":   ("#E1F5EE", "#0F6E56", "#04342C", "#0F6E56"),
    "purple": ("#EEEDFE", "#534AB7", "#26215C", "#534AB7"),
}
HIGHLIGHT = "#EF9F27"   # amber = "this is happening now"
LINE = "#5F5E5A"

# name: (x, y, width, height, colour, title, subtitle)   -- y grows downward
BOXES = {
    "pdfs":    (50, 64, 150, 56, "gray", "Resume PDFs", "data/resumes"),
    "read":    (240, 64, 150, 56, "teal", "Read text", "Clean + label"),
    "bm25":    (440, 60, 190, 50, "teal", "Keyword index", "BM25: exact words"),
    "vec":     (440, 124, 190, 50, "teal", "Meaning index", "Pinecone: vectors"),
    "query":   (45, 260, 130, 56, "gray", "Search query", "Streamlit / CLI"),
    "find":    (197, 260, 130, 56, "teal", "Find matches", "Both indexes"),
    "judge":   (349, 260, 130, 56, "purple", "AI judge", "Gemini, 0-100"),
    "short":   (501, 260, 130, 56, "gray", "Shortlist", "Best first"),
    "memory":  (45, 336, 130, 44, "gray", "Memory", ""),
    "quality": (501, 336, 130, 44, "gray", "Quality check", ""),
}

# name: (points of the line, dashed?, arrowhead?)
EDGES = {
    "e1": ([(202, 92), (236, 92)], False, True),
    "e2": ([(392, 92), (414, 92), (414, 85), (436, 85)], False, True),
    "e3": ([(392, 92), (414, 92), (414, 149), (436, 149)], False, True),
    "e4": ([(535, 174), (535, 206), (262, 206), (262, 256)], True, True),
    "e5": ([(177, 288), (193, 288)], False, True),
    "e6": ([(329, 288), (345, 288)], False, True),
    "e7": ([(481, 288), (497, 288)], False, True),
    "e8": ([(110, 316), (110, 334)], True, False),
    "e9": ([(566, 316), (566, 334)], True, False),
}

ALL = list(BOXES)
# (boxes lit in this step, edges a dot travels along, caption title, caption text)
STEPS = [
    ([], [], "HireFlow: how it works",
     "Two phases: prepare the resumes once, then answer every search quickly."),
    (["pdfs"], [], "Step 1 · Resume PDFs",
     "We start with 50 resume PDFs stored in the data/resumes folder."),
    (["read"], ["e1"], "Step 2 · Read text  (ingestion.py)",
     "Pull the text out of each PDF and label it with a candidate ID and name."),
    (["bm25"], ["e2"], "Step 3 · Keyword index  (BM25)",
     "Remembers which exact words appear in which resume, like the index of a book."),
    (["vec"], ["e3"], "Step 4 · Meaning index  (Pinecone)",
     "Gemini turns each resume into 768 numbers that capture its meaning."),
    (["query"], [], "Step 5 · Search query  (Streamlit / CLI)",
     "A recruiter types a job title, a description and the required skills."),
    (["find", "bm25", "vec"], ["e5", "e4"], "Step 6 · Find matches  (hybrid search)",
     "Search both indexes and blend the scores: 60% keywords + 40% meaning."),
    (["judge"], ["e6"], "Step 7 · AI judge  (Gemini re-ranker)",
     "Gemini reads job + resume and returns a 0-100 fit score, strengths and gaps."),
    (["short"], ["e7"], "Step 8 · Shortlist",
     "Candidates are shown best first, each with the AI's reasons."),
    (["memory", "quality"], ["e8", "e9"], "Helpers  (Memory + RAGAS)",
     "Memory keeps your search history; the quality check grades results from 0 to 1."),
    (ALL, [], "The whole flow",
     "Read resumes → index by words and meaning → search both → AI judges → shortlist."),
]

FPS = 12
TRAVEL_FRAMES = 14   # frames for the dot to travel an arrow
HOLD_FRAMES = 26     # frames to pause on each step so it can be read


def build_figure():
    """Draw every element once and return handles so frames can restyle them"""
    fig = plt.figure(figsize=(13.6, 11.9), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 680)
    ax.set_ylim(550, -45)   # inverted y: same coordinates as a web/SVG layout
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(340, -18, "HireFlow architecture", ha="center", va="center",
            fontsize=24, weight="bold", color="#2C2C2A")

    for (x, y, w, h), label in [((30, 28, 620, 166), "Prepare once (indexing)"),
                                ((30, 218, 620, 180), "Answer every search")]:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=12",
                                    fill=False, ec="#B4B2A9", lw=1.2, ls=(0, (5, 4))))
        ax.text(x + 18, y + 18, label, fontsize=15, weight="bold", color="#444441", va="center")

    handles = {"boxes": {}, "edges": {}}
    for name, (x, y, w, h, c, title, sub) in BOXES.items():
        fill, edge, tcol, scol = COLORS[c]
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                              fc=fill, ec=edge, lw=1.2, zorder=3)
        ax.add_patch(rect)
        glow = FancyBboxPatch((x - 4, y - 4), w + 8, h + 8, boxstyle="round,pad=0,rounding_size=11",
                              fill=False, ec=HIGHLIGHT, lw=4, zorder=2, alpha=0)
        ax.add_patch(glow)
        texts = []
        if sub:
            texts.append(ax.text(x + w / 2, y + h / 2 - 9, title, ha="center", va="center",
                                 fontsize=16, weight="bold", color=tcol, zorder=4))
            texts.append(ax.text(x + w / 2, y + h / 2 + 11, sub, ha="center", va="center",
                                 fontsize=13, color=scol, zorder=4))
        else:
            texts.append(ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                                 fontsize=16, weight="bold", color=tcol, zorder=4))
        handles["boxes"][name] = (rect, glow, texts)

    for name, (pts, dashed, head) in EDGES.items():
        xs, ys = zip(*pts)
        artists = ax.plot(xs, ys, color=LINE, lw=1.6, ls=(0, (4, 3)) if dashed else "-", zorder=1)
        if head:
            artists.append(ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                                       arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.6,
                                                       mutation_scale=16, shrinkA=0, shrinkB=0)))
        handles["edges"][name] = artists

    # Caption panel
    ax.add_patch(FancyBboxPatch((30, 418), 620, 86, boxstyle="round,pad=0,rounding_size=12",
                                fc="#FAEEDA", ec=HIGHLIGHT, lw=1.2))
    handles["cap_title"] = ax.text(50, 442, "", fontsize=18, weight="bold", color="#633806", va="center")
    handles["cap_text"] = ax.text(50, 478, "", fontsize=15, color="#412402", va="center")

    ax.text(340, 528, "Gray = input / output    Teal = search code    Purple = Gemini AI    "
                      "Dashed = data flow / helpers", ha="center", va="center", fontsize=12, color="#5F5E5A")

    dots = [ax.add_patch(Circle((0, 0), 6, fc=HIGHLIGHT, ec="#854F0B", lw=1.2, zorder=6, visible=False))
            for _ in range(2)]
    handles["dots"] = dots
    return fig, handles


def point_along(pts, t):
    """Position at fraction t (0..1) of the way along a polyline"""
    pts = np.array(pts, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    target = t * seg.sum()
    for i, length in enumerate(seg):
        if target <= length or i == len(seg) - 1:
            f = 0 if length == 0 else min(target / length, 1)
            return pts[i] + f * (pts[i + 1] - pts[i])
        target -= length


def style(handles, visited, current, active_edges, title, text):
    """Dim what hasn't happened yet, show what has, and glow what's happening now"""
    for name, (rect, glow, texts) in handles["boxes"].items():
        seen = name in visited or name in current
        alpha = 1.0 if seen else 0.22
        rect.set_alpha(alpha)
        for t in texts:
            t.set_alpha(alpha)
        glow.set_alpha(1.0 if name in current else 0)
    for name, artists in handles["edges"].items():
        lit = name in active_edges
        for a in artists:
            a.set_alpha(1.0 if lit else 0.25)
            if hasattr(a, "arrow_patch") and a.arrow_patch is not None:
                a.arrow_patch.set_alpha(1.0 if lit else 0.25)
    handles["cap_title"].set_text(title)
    handles["cap_text"].set_text(text)


def grab(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def render_frames(fig, handles):
    frames, visited, used_edges = [], set(), set()
    for boxes, edges, title, text in STEPS:
        used_edges |= set(edges)
        # 1) the dot travels along this step's arrows
        if edges:
            style(handles, visited, set(), used_edges, title, text)
            for f in range(TRAVEL_FRAMES):
                t = (f + 1) / TRAVEL_FRAMES
                for dot, e in zip(handles["dots"], edges):
                    dot.center = point_along(EDGES[e][0], t)
                    dot.set_visible(True)
                frames.append(grab(fig))
            for dot in handles["dots"]:
                dot.set_visible(False)
        # 2) the step's boxes glow while the caption is read
        style(handles, visited, set(boxes), used_edges, title, text)
        frames.extend([grab(fig)] * HOLD_FRAMES)
        visited |= set(boxes)
    frames.extend([frames[-1]] * HOLD_FRAMES)   # linger on the final view
    return frames


def main():
    fig, handles = build_figure()

    # Static diagram: everything visible, summary caption, no highlight
    style(handles, set(ALL), set(), set(EDGES), STEPS[-1][2], STEPS[-1][3])
    fig.savefig(OUT / "hireflow_architecture.png", dpi=200, facecolor="white")
    fig.savefig(OUT / "hireflow_architecture.svg", facecolor="white")

    frames = render_frames(fig, handles)
    print(f"{len(frames)} frames, {len(frames) / FPS:.0f} seconds")

    # MP4 (H.264 needs even width/height)
    h, w = frames[0].shape[:2]
    even = [f[: h - h % 2, : w - w % 2] for f in frames]
    imageio.mimwrite(OUT / "hireflow_workflow.mp4", even, fps=FPS, codec="libx264",
                     quality=8, macro_block_size=1)

    # GIF: smaller size, repeated frames merged into longer durations to keep the file small
    small = [Image.fromarray(f).resize((900, int(900 * h / w)), Image.LANCZOS) for f in frames]
    merged, durations = [], []
    for img, raw in zip(small, frames):
        if merged and np.array_equal(raw, last_raw):
            durations[-1] += 1000 // FPS
        else:
            merged.append(img.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
            durations.append(1000 // FPS)
        last_raw = raw
    merged[0].save(OUT / "hireflow_workflow.gif", save_all=True, append_images=merged[1:],
                   duration=durations, loop=0, optimize=True)

    for name in ["hireflow_architecture.png", "hireflow_architecture.svg",
                 "hireflow_workflow.gif", "hireflow_workflow.mp4"]:
        print(f"{name:<28} {(OUT / name).stat().st_size / 1024:,.0f} KB")


if __name__ == "__main__":
    main()
