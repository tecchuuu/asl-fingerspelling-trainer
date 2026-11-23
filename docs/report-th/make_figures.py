"""Figures made for the Thai report (the rest come from results/figures).

  fig_landmarks   the 21 MediaPipe points, numbered, on one of my open-hand recordings
  fig_pipeline    the whole system, stage by stage, and where each stage runs
  fig_mlp         the MLP's layers, sizes and parameter counts
  fig_cnn         the comparison CNN's blocks, tensor shapes and parameter counts
  fig_examples    webcam samples the MLP got right
  fig_errors      webcam samples it got wrong, next to the dataset's typical hand for both letters

Run from the project root:  .venv\\Scripts\\python docs/report-th/make_figures.py
Labels stay in English: matplotlib doesn't shape Thai vowels and tone marks correctly.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluate_webcam import load_final, load_session  # noqa: E402
from src.models import CNN, MLP, count_params  # noqa: E402
from src.normalize import normalize  # noqa: E402

OUT = Path(__file__).resolve().parent / "fig"
BLUE = "#2e49ce"
INK = "#1f1f1f"
GREY = "#6b6b6b"
RED = "#c0392b"
LIGHT = "#eef1fb"
SERVER = "#fff4e0"

# MediaPipe's hand connections: palm, then each finger from its base
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
               (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def draw_hand(ax, pts, color=BLUE, numbers=False, title=None, title_color=INK):
    """pts: (21, 2) normalized x, y (y grows downwards, like the image)."""
    for a, b in CONNECTIONS:
        ax.plot(pts[[a, b], 0], pts[[a, b], 1], color=color, lw=2.2, solid_capstyle="round", zorder=1)
    ax.scatter(pts[:, 0], pts[:, 1], s=28 if not numbers else 70, color="white", edgecolor=INK, lw=1, zorder=2)
    if numbers:
        for i, (x, y) in enumerate(pts):
            ax.text(x, y, str(i), ha="center", va="center", fontsize=6.5, zorder=3)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    pad = 0.25
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].max() + pad, pts[:, 1].min() - pad)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9, color=title_color)


def typical_dataset_hand(letter):
    """The training sample closest to the letter's median shape (as in scripts/make_skeletons.py), not mirrored."""
    with np.load(config.PROCESSED_DIR / f"{letter}.npz") as d:
        hands = normalize(d["landmarks"][~d["enhanced"]]).reshape(-1, 21, 3)[:, :, :2]
    dist = np.linalg.norm((hands - np.median(hands, axis=0)).reshape(len(hands), -1), axis=1)
    return hands[np.argmin(dist)]


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ figures

def fig_landmarks():
    # A drawn open right hand, palm to the camera, in palm lengths (wrist at 0, point 9 at distance 1).
    # Real recordings have fingers crossing each other, which hides the numbers.
    hand = np.array([
        (0, 0),
        (-0.35, -0.15), (-0.65, -0.4), (-0.85, -0.65), (-1.0, -0.9),          # thumb
        (-0.35, -0.95), (-0.42, -1.35), (-0.46, -1.62), (-0.49, -1.88),       # index
        (-0.05, -1.0), (-0.06, -1.45), (-0.07, -1.75), (-0.08, -2.02),        # middle
        (0.25, -0.95), (0.3, -1.35), (0.33, -1.62), (0.36, -1.86),            # ring
        (0.5, -0.82), (0.62, -1.12), (0.7, -1.33), (0.77, -1.53),             # pinky
    ])
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    draw_hand(ax, hand, numbers=True)
    groups = {"wrist": [0], "thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12],
              "ring": [13, 14, 15, 16], "pinky": [17, 18, 19, 20]}
    for name, idx in groups.items():
        x, y = hand[idx[-1]]
        ax.annotate(name, (x, y), xytext=(0, 9 if name != "wrist" else -12), textcoords="offset points",
                    ha="center", fontsize=7.5, color=GREY)
    save(fig, "fig_landmarks")


def box(ax, x, y, w, h, text, face="white", edge=BLUE, size=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=face, ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", color=INK, linespacing=1.3)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.3, color=INK))


def fig_pipeline():
    # A U shape: the top row goes left to right, then down from the MLP, and the bottom row
    # comes back right to left, so the boxes can stay large enough to read on a page.
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.set_xlim(0, 8.2)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    w, h, gap = 1.75, 1.05, 0.3
    col = [0.1 + i * (w + gap) for i in range(4)]
    top, bottom = 2.75, 1.05
    stages = [  # text, note, browser?, x, y
        ("Webcam frame\n640 x 480", "any USB webcam", True, col[0], top),
        ("MediaPipe\nHand Landmarker", "pretrained: 21 points\n(x, y, z)", True, col[1], top),
        ("Normalize", "63 numbers: position,\nsize, aspect removed", False, col[2], top),
        ("MLP", "trained by me:\nprobability per class", False, col[3], top),
        ("Pinch guard", "thumb on index:\nnot \"other\"", False, col[3], bottom),
        ("Gate", "10 steady frames,\nconfidence 0.8 or more", True, col[2], bottom),
        ("Typed letter", "logged for progress", True, col[1], bottom),
    ]
    for i, (text, note, browser, x, y) in enumerate(stages):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=LIGHT if browser else SERVER, ec=BLUE, lw=1.5))
        ax.text(x + w / 2, y + h - 0.3, text, ha="center", va="center", fontsize=9.5, fontweight="bold",
                linespacing=1.15)
        ax.text(x + w / 2, y + 0.3, note, ha="center", va="center", fontsize=7.5, color=GREY, linespacing=1.2)
    for i in range(3):          # top row, left to right
        arrow(ax, col[i] + w + 0.04, top + h / 2, col[i + 1] - 0.04, top + h / 2)
    arrow(ax, col[3] + w / 2, top - 0.04, col[3] + w / 2, bottom + h + 0.04)   # MLP down to the guard
    for i in (3, 2):            # bottom row, right to left
        arrow(ax, col[i] - 0.04, bottom + h / 2, col[i - 1] + w + 0.04, bottom + h / 2)
    ax.add_patch(Rectangle((0.15, 0.3), 0.3, 0.2, fc=LIGHT, ec=BLUE, lw=1))
    ax.text(0.55, 0.4, "runs in the browser (JavaScript)", va="center", fontsize=8.5)
    ax.add_patch(Rectangle((3.6, 0.3), 0.3, 0.2, fc=SERVER, ec=BLUE, lw=1))
    ax.text(4.0, 0.4, "runs on the server (Python, FastAPI)", va="center", fontsize=8.5)
    save(fig, "fig_pipeline")


def fig_mlp():
    model = MLP(num_classes=config.NUM_CLASSES)
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    params = [sum(p.numel() for p in m.parameters()) for m in linears]
    assert count_params(model) == 52376 and params == [16384, 32896, 3096], params

    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    ax.set_xlim(0, 8.6)
    ax.set_ylim(0, 3.9)
    ax.axis("off")
    cols = [
        ("Input", "63", "21 landmarks\nx 3 coordinates", None),
        ("Hidden 1", "256", "Linear + ReLU\n+ Dropout 0.3", params[0]),
        ("Hidden 2", "128", "Linear + ReLU\n+ Dropout 0.3", params[1]),
        ("Output", "24", "Linear\n(logits)", params[2]),
        ("Softmax", "24", "probability\nper letter", None),
    ]
    heights = [1.3, 2.4, 1.75, 1.15, 1.15]
    xs = [0.25, 2.0, 3.75, 5.5, 7.25]
    w, base = 1.1, 0.75
    for (name, units, desc, p), hgt, x in zip(cols, heights, xs):
        y = base + (2.4 - hgt) / 2
        face = LIGHT if name not in ("Input", "Softmax") else "white"
        ax.add_patch(FancyBboxPatch((x, y), w, hgt, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=face, ec=BLUE, lw=1.5))
        ax.text(x + w / 2, y + hgt / 2 + 0.12, units, ha="center", va="center", fontsize=15, fontweight="bold",
                color=BLUE)
        unit = {"Input": "numbers", "Softmax": "probabilities"}.get(name, "units")
        ax.text(x + w / 2, y + hgt / 2 - 0.25, unit, ha="center", va="center", fontsize=7, color=GREY)
        ax.text(x + w / 2, base + 2.4 + 0.15, name, ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(x + w / 2, base - 0.1, desc, ha="center", va="top", fontsize=7.2, color=INK, linespacing=1.25)
        if p:
            ax.text(x - 0.33, base + 1.2 + 0.32, f"{p:,}\nparams", ha="center", va="center", fontsize=6.8,
                    color=GREY, linespacing=1.15)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, a + w + 0.04, base + 1.2 - 0.05, b - 0.04, base + 1.2 - 0.05)
    ax.text(8.6 / 2, 3.88, "Total: 52,376 trainable parameters (52,505 with the 25th \"other\" output)",
            ha="center", va="top", fontsize=8.5, color=INK)
    save(fig, "fig_mlp")


def fig_cnn():
    model = CNN()
    convs = [m for m in model.features if isinstance(m, torch.nn.Conv2d)]
    bns = [m for m in model.features if isinstance(m, torch.nn.BatchNorm2d)]
    block_params = [sum(p.numel() for p in c.parameters()) + sum(p.numel() for p in b.parameters())
                    for c, b in zip(convs, bns)]
    head = sum(p.numel() for p in model.head.parameters())
    assert count_params(model) == 96792, count_params(model)

    fig, ax = plt.subplots(figsize=(9.0, 2.9))
    ax.set_xlim(0, 9.0)
    ax.set_ylim(0, 2.9)
    ax.axis("off")
    items = [
        ("Hand crop", "3 x 64 x 64", "RGB pixels", None, "white"),
        ("Block 1", "32 x 32 x 32", "Conv 3x3, BatchNorm,\nReLU, MaxPool 2x2", block_params[0], LIGHT),
        ("Block 2", "64 x 16 x 16", "Conv 3x3, BatchNorm,\nReLU, MaxPool 2x2", block_params[1], LIGHT),
        ("Block 3", "128 x 8 x 8", "Conv 3x3, BatchNorm,\nReLU, MaxPool 2x2", block_params[2], LIGHT),
        ("Head", "128 then 24", "Global average pool,\nDropout 0.3, Linear", head, LIGHT),
    ]
    w, gap, y, h = 1.45, 0.35, 0.95, 1.0
    for i, (name, shape, desc, p, face) in enumerate(items):
        x = 0.1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=face, ec=BLUE,
                                    lw=1.4))
        ax.text(x + w / 2, y + h - 0.2, name, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x + w / 2, y + 0.38, shape, ha="center", va="center", fontsize=9.5, color=BLUE, fontweight="bold")
        ax.text(x + w / 2, y - 0.1, desc, ha="center", va="top", fontsize=6.9, linespacing=1.25)
        if p:
            ax.text(x + w / 2, y + h + 0.1, f"{p:,} params", ha="center", va="bottom", fontsize=7, color=GREY)
        if i:
            arrow(ax, x - gap + 0.03, y + h / 2, x - 0.03, y + h / 2)
    ax.text(4.5, 2.85, "Total: 96,792 trainable parameters", ha="center", va="top", fontsize=8.5)
    save(fig, "fig_cnn")


@torch.no_grad()
def session_predictions(session):
    features, _, labels = load_session(session)
    probs = torch.softmax(MLP_MODEL(torch.from_numpy(features).float()), 1).numpy()
    return features.reshape(-1, 21, 3)[:, :, :2], labels, probs


def fig_examples():
    hands, labels, probs = session_predictions("room-right")
    pred = probs.argmax(1)
    wanted = list("ABLVWY")
    fig, axes = plt.subplots(1, len(wanted), figsize=(9.0, 2.3))
    for ax, letter in zip(axes, wanted):
        k = config.LETTERS.index(letter)
        idx = np.flatnonzero((labels == k) & (pred == k))
        i = idx[np.argmax(probs[idx, k])]
        draw_hand(ax, hands[i], title=f"signed {letter}\npredicted {letter} ({probs[i, k]:.2f})")
    save(fig, "fig_examples")


def fig_errors():
    cases = [("Q", "P", ["room-right", "screen-right", "room-left"]),
             ("S", "E", ["room-right", "screen-right", "room-left"]),
             ("Y", "V", ["room-right", "screen-right", "room-left"]),
             ("T", "A", ["standard-asl"])]
    fig, axes = plt.subplots(len(cases), 3, figsize=(6.2, 8.4))
    for row, (true, wrong, sessions) in zip(axes, cases):
        found = None
        for s in sessions:
            hands, labels, probs = session_predictions(s)
            idx = np.flatnonzero((labels == config.LETTERS.index(true)) &
                                 (probs.argmax(1) == config.LETTERS.index(wrong)))
            if len(idx):
                i = idx[np.argmax(probs[idx, config.LETTERS.index(wrong)])]
                found = (hands[i], probs[i, config.LETTERS.index(wrong)], s)
                break
        hand, conf, s = found
        label = "my webcam, standard ASL T" if true == "T" else f"my webcam ({s})"
        draw_hand(row[0], hand, color=RED, title=f"{label}\nsigned {true}, predicted {wrong} ({conf:.2f})",
                  title_color=RED)
        draw_hand(row[1], typical_dataset_hand(true), title=f"dataset: typical {true}")
        draw_hand(row[2], typical_dataset_hand(wrong), title=f"dataset: typical {wrong}")
    fig.tight_layout(h_pad=1.6)
    save(fig, "fig_errors")


def fig_gamma():
    """The first 4 of the 8 examples in results/figures/gamma_recovered.png: the full strip is
    4 times taller than wide, too tall to sit on one page with its caption."""
    from PIL import Image
    im = Image.open(config.FIGURES_DIR / "gamma_recovered.png")
    w, h = im.size
    OUT.mkdir(exist_ok=True)
    im.crop((0, 0, w, h // 2)).save(OUT / "fig_gamma.png")
    print("saved fig_gamma")


if __name__ == "__main__":
    fig_gamma()
    MLP_MODEL = load_final("mlp")
    fig_landmarks()
    fig_pipeline()
    fig_mlp()
    fig_cnn()
    fig_examples()
    fig_errors()
