"""Draw the two concept figures (partitioning, nearest neighbor search) from a real classic k-d tree."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10})

PTS = {"A": (5.2, 4.6), "B": (2.4, 6.9), "C": (8.1, 2.3), "D": (1.3, 3.1),
       "E": (3.7, 8.6), "F": (6.6, 1.2), "G": (8.8, 7.4)}
BOX = (0, 0, 10, 10)
INK, ACC, MUTE = "#222222", "#C0392B", "#9A9A9A"


class Node:
    def __init__(self, name, axis, left=None, right=None):
        self.name, self.axis, self.left, self.right = name, axis, left, right
        self.p = PTS[name]


def build(names, depth=0):
    if not names:
        return None
    axis = depth % 2
    names = sorted(names, key=lambda k: PTS[k][axis])
    mid = len(names) // 2
    return Node(names[mid], axis, build(names[:mid], depth + 1), build(names[mid + 1:], depth + 1))


ROOT = build(list(PTS))


def draw_splits(ax, node, box, color_fn):
    if node is None:
        return
    x0, y0, x1, y1 = box
    px, py = node.p
    c, ls = color_fn(node)
    if node.axis == 0:
        ax.plot([px, px], [y0, y1], color=c, ls=ls, lw=1.4)
        draw_splits(ax, node.left, (x0, y0, px, y1), color_fn)
        draw_splits(ax, node.right, (px, y0, x1, y1), color_fn)
    else:
        ax.plot([x0, x1], [py, py], color=c, ls=ls, lw=1.4)
        draw_splits(ax, node.left, (x0, y0, x1, py), color_fn)
        draw_splits(ax, node.right, (x0, py, x1, y1), color_fn)


def layout(node, depth=0, pos=None, counter=None):
    if pos is None:
        pos, counter = {}, [0]
    if node is None:
        return pos
    layout(node.left, depth + 1, pos, counter)
    pos[node.name] = (counter[0], -depth); counter[0] += 1
    layout(node.right, depth + 1, pos, counter)
    return pos


def draw_tree(ax, style_fn, edge_fn):
    pos = layout(ROOT)
    def edges(n):
        for ch in (n.left, n.right):
            if ch:
                (x0, y0), (x1, y1) = pos[n.name], pos[ch.name]
                c, ls = edge_fn(n, ch)
                ax.plot([x0, x1], [y0, y1], color=c, ls=ls, lw=1.2, zorder=1)
                edges(ch)
    edges(ROOT)
    def nodes(n):
        if n is None:
            return
        fc, ec, tc = style_fn(n)
        x, y = pos[n.name]
        ax.add_patch(Circle((x, y), 0.32, fc=fc, ec=ec, lw=1.3, zorder=2))
        ax.text(x, y, n.name, ha="center", va="center", color=tc, zorder=3, fontsize=11)
        nodes(n.left); nodes(n.right)
    nodes(ROOT)
    for depth, lab in enumerate(["split on x", "split on y", "split on x"]):
        ax.text(-0.9, -depth, lab, ha="right", va="center", fontsize=9, color=MUTE, style="italic")
    ax.set_xlim(-3.2, 6.6); ax.set_ylim(-2.6, 0.6); ax.set_aspect("equal"); ax.axis("off")


def plane_axes(ax):
    ax.add_patch(Rectangle((0, 0), 10, 10, fill=False, ec=INK, lw=1))
    ax.set_xlim(-0.3, 10.3); ax.set_ylim(-0.3, 10.3); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("x"); ax.set_ylabel("y", rotation=0, labelpad=10)


def fig_partition():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    plane_axes(a1)
    draw_splits(a1, ROOT, BOX, lambda n: (INK if n.axis == 0 else "#4A6FA5", "-" if n.axis == 0 else "--"))
    for k, (x, y) in PTS.items():
        a1.plot(x, y, "o", color=INK, ms=6)
        a1.annotate(k, (x, y), xytext=(5, 5), textcoords="offset points", fontsize=11)
    draw_tree(a2, lambda n: ("white", INK, INK), lambda n, c: (INK, "-"))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_partition.png"), dpi=300)
    plt.close(fig)


QUERY = (7.6, 3.4)


def nn_trace():
    visited, pruned = [], []
    best = [None, float("inf")]
    def dist(p):
        return np.hypot(p[0] - QUERY[0], p[1] - QUERY[1])
    def rec(n):
        if n is None:
            return
        visited.append(n.name)
        d = dist(n.p)
        if d < best[1]:
            best[:] = [n.name, d]
        diff = QUERY[n.axis] - n.p[n.axis]
        first, second = (n.left, n.right) if diff < 0 else (n.right, n.left)
        rec(first)
        if abs(diff) < best[1]:
            rec(second)
        elif second is not None:
            stack = [second]
            while stack:
                s = stack.pop(); pruned.append(s.name)
                stack += [c for c in (s.left, s.right) if c]
    rec(ROOT)
    return visited, pruned, best


def fig_nn():
    visited, pruned, (bname, bdist) = nn_trace()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    plane_axes(a1)
    draw_splits(a1, ROOT, BOX, lambda n: (MUTE if n.name in pruned else INK, ":" if n.name in pruned else "-"))
    a1.add_patch(Circle(QUERY, bdist, fill=False, ec=ACC, ls="--", lw=1.3))
    for k, (x, y) in PTS.items():
        col = MUTE if k in pruned else INK
        a1.plot(x, y, "o", color=ACC if k == bname else col, ms=6)
        off = (6, -15) if k == bname else (5, 5)
        a1.annotate(k, (x, y), xytext=off, textcoords="offset points", fontsize=11, color=ACC if k == bname else col)
    a1.plot(*QUERY, marker="X", color=ACC, ms=9)
    a1.annotate("q", QUERY, xytext=(-16, 4), textcoords="offset points", color=ACC, fontsize=11)
    bx, by = PTS[bname]
    a1.plot([QUERY[0], bx], [QUERY[1], by], color=ACC, lw=1)
    def style(n):
        if n.name == bname:
            return (ACC, ACC, "white")
        if n.name in pruned:
            return ("white", MUTE, MUTE)
        return ("#EAEAEA", INK, INK)
    draw_tree(a2, style, lambda n, c: (MUTE, ":") if c.name in pruned else (INK, "-"))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_nn_search.png"), dpi=300)
    plt.close(fig)
    return visited, pruned, bname, bdist


if __name__ == "__main__":
    fig_partition()
    v, p, b, d = fig_nn()
    print("visited:", v, "pruned:", p, "best:", b, round(d, 3))
    def show(n, depth=0):
        if n:
            print("  " * depth, n.name, n.p, "xy"[n.axis]); show(n.left, depth + 1); show(n.right, depth + 1)
    show(ROOT)
