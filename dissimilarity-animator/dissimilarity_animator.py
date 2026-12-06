#!/usr/bin/env python3
"""
Dissimilarity for Nominal and Ordinal Variables - step-by-step animator.

Walks through:
  Step 1  input data (attribute types colour coded)
  Step 2  nominal attributes  -> simple matching  d = (p - m) / p
  Step 3  ordinal attributes  -> rank r, normalise z = (r - 1)/(M - 1), d = |z_i - z_j|
  Step 4  mixed attributes    -> Gower's coefficient (average of per-attribute d)

Usage
  python dissimilarity_animator.py                      # interactive window (Prev / Next / Play, arrow keys)
  python dissimilarity_animator.py --save-frames frames # save every frame + 4 key frames as PNG
  python dissimilarity_animator.py --gif demo.gif       # export the whole walk-through as a GIF
  python dissimilarity_animator.py --csv sample_data.csv --id Student \
        --nominal Branch,Hostel --ordinal "Grade=Low<Medium<High"
"""
import argparse
import csv
import io
import itertools
import os
import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.widgets import Button

COL_NOM = "#2E6FBA"     # nominal header
COL_ORD = "#E07B24"     # ordinal header
COL_DER = "#F3B47A"     # derived (rank / z) header
COL_OBJ = "#3A3A3A"
MATCH = "#CDEBD0"
MISMATCH = "#F6CACA"
ROW_HL = "#FFF6CC"
ORD_HL = "#FDE3CB"
NE = "\u2260"
MISSING = {"", "?", "na", "nan", "none"}
MAX_OBJECTS = 12

DEFAULT_OBJECTS = ["S1", "S2", "S3", "S4"]
DEFAULT_NOMINAL = {"Branch": ["CSE", "ECE", "CSE", "ME"],
                   "Hostel": ["A", "A", "B", "B"]}
DEFAULT_ORDINAL = {"Grade": (["High", "Low", "Medium", "High"], ["Low", "Medium", "High"])}


def is_missing(v):
    return v is None or str(v).strip().lower() in MISSING


def fmt(x):
    return "?" if x is None else f"{x:.2f}"


# ----------------------------------------------------------------- the maths
class Model:
    def __init__(self, objects, nominal, ordinal):
        self.objects = list(objects)
        self.n = len(self.objects)
        if self.n < 2:
            raise ValueError("Need at least two objects.")
        self.nom_names = list(nominal)
        self.nom = {k: list(v) for k, v in nominal.items()}
        self.ord_names = list(ordinal)
        self.ord_vals = {k: list(v[0]) for k, v in ordinal.items()}
        self.levels = {k: list(v[1]) for k, v in ordinal.items()}
        if not self.nom_names and not self.ord_names:
            raise ValueError("Give at least one nominal or ordinal attribute.")

        # Step 3a: replace each ordinal value by its rank, then map rank onto [0, 1]
        self.rank, self.z = {}, {}
        for a in self.ord_names:
            M = len(self.levels[a])
            r = []
            for v in self.ord_vals[a]:
                if is_missing(v):
                    r.append(None)
                elif v not in self.levels[a]:
                    raise ValueError(f"'{v}' is not one of the levels {self.levels[a]} for '{a}'.")
                else:
                    r.append(self.levels[a].index(v) + 1)
            self.rank[a] = r
            self.z[a] = [None if x is None else ((x - 1) / (M - 1) if M > 1 else 0.0) for x in r]

        self.pairs = list(itertools.combinations(range(self.n), 2))
        self.D_nom = self._matrix(lambda i, j: self.nominal_pair(i, j)[2]) if self.nom_names else None
        self.D_ord = self._matrix(lambda i, j: self.ordinal_pair(i, j)[0]) if self.ord_names else None
        self.D_mix = self._matrix(lambda i, j: self.gower_pair(i, j)[0])

    def _matrix(self, f):
        D = np.zeros((self.n, self.n))
        for i, j in self.pairs:
            d = f(i, j)
            D[i, j] = D[j, i] = np.nan if d is None else d
        return D

    def nominal_pair(self, i, j):
        """Simple matching. Returns (m, p, d, details). Attributes missing for i or j are skipped."""
        details, m, p = [], 0, 0
        for a in self.nom_names:
            vi, vj = self.nom[a][i], self.nom[a][j]
            if is_missing(vi) or is_missing(vj):
                details.append((a, None))
                continue
            p += 1
            same = vi == vj
            m += same
            details.append((a, same))
        d = None if p == 0 else (p - m) / p
        return m, p, d, details

    def ordinal_pair(self, i, j):
        """Mean of |z_i - z_j| over the ordinal attributes. Returns (d, details)."""
        details, diffs = [], []
        for a in self.ord_names:
            zi, zj = self.z[a][i], self.z[a][j]
            if zi is None or zj is None:
                details.append((a, None))
                continue
            diffs.append(abs(zi - zj))
            details.append((a, abs(zi - zj)))
        d = None if not diffs else sum(diffs) / len(diffs)
        return d, details

    def gower_pair(self, i, j):
        """Gower: d = sum(delta_f * d_f) / sum(delta_f). Returns (d, [(attr, type, d_f or None)])."""
        parts = []
        for a in self.nom_names:
            vi, vj = self.nom[a][i], self.nom[a][j]
            parts.append((a, "nom", None if is_missing(vi) or is_missing(vj) else float(vi != vj)))
        for a in self.ord_names:
            zi, zj = self.z[a][i], self.z[a][j]
            parts.append((a, "ord", None if zi is None or zj is None else abs(zi - zj)))
        used = [d for _, _, d in parts if d is not None]
        return (None if not used else sum(used) / len(used)), parts


# ------------------------------------------------------------------ frames
def build_frames(model):
    frames = [{"stage": "input"}]
    if model.nom_names:
        frames += [{"stage": "nominal", "k": k} for k in range(len(model.pairs))]
    if model.ord_names:
        frames.append({"stage": "ordinal_map"})
        frames += [{"stage": "ordinal", "k": k} for k in range(len(model.pairs))]
    frames += [{"stage": "mixed", "k": k} for k in range(len(model.pairs))]
    frames.append({"stage": "final"})
    return frames


def key_frame_indices(frames, model):
    """Four frames used as screenshots in the report."""
    def first(stage):
        return next(i for i, f in enumerate(frames) if f["stage"] == stage)

    keys = {"01_input": first("input")}
    if model.nom_names:
        # a nominal pair that has both a match and a mismatch, if one exists
        k_pick = len(model.pairs) - 1
        for k, (i, j) in enumerate(model.pairs):
            m, p, _, _ = model.nominal_pair(i, j)
            if 0 < m < p:
                k_pick = k
        keys["02_nominal"] = first("nominal") + k_pick
    if model.ord_names:
        keys["03_ordinal"] = first("ordinal_map")
    keys["04_gower"] = first("final")
    return keys


# --------------------------------------------------------------- rendering
class Renderer:
    STAGE_TITLES = {
        "input": "Step 1 · Input data",
        "nominal": "Step 2 · Nominal attributes → simple matching",
        "ordinal_map": "Step 3 · Ordinal attributes → rank and normalise",
        "ordinal": "Step 3 · Ordinal attributes → |zᵢ − zⱼ|",
        "mixed": "Step 4 · Mixed attributes → Gower's coefficient",
        "final": "Step 4 · Final dissimilarity matrix",
    }

    def __init__(self, model, frames, fig):
        self.m, self.frames, self.fig = model, frames, fig
        self.keep_axes = []          # button axes survive re-rendering

    def clear(self):
        for ax in list(self.fig.axes):
            if ax not in self.keep_axes:
                ax.remove()
        for t in list(self.fig.texts):
            t.remove()

    def render(self, idx):
        m, f = self.m, self.frames[idx]
        st = f["stage"]
        self.clear()
        fig = self.fig
        fig.text(0.03, 0.945, "Dissimilarity for Nominal & Ordinal Variables",
                 fontsize=11, color="#666666")
        fig.text(0.03, 0.895, self.STAGE_TITLES[st], fontsize=17, weight="bold", color="#1F3864")
        fig.text(0.97, 0.945, f"frame {idx + 1}/{len(self.frames)}", fontsize=10,
                 color="#888888", ha="right")

        ax_tab = fig.add_axes([0.03, 0.24, 0.47, 0.60])
        ax_right = fig.add_axes([0.58, 0.24, 0.36, 0.60])
        ax_txt = fig.add_axes([0.03, 0.07, 0.94, 0.12])

        pair = m.pairs[f["k"]] if "k" in f else None
        show_rank = st in ("ordinal_map", "ordinal", "mixed", "final")
        self.draw_table(ax_tab, st, pair, show_rank)

        if st == "input":
            self.draw_types_panel(ax_right)
            text = ("Nominal = categories with no order (only 'same' or 'different' makes sense).   "
                    "Ordinal = categories with a meaningful order"
                    + (f" ({' < '.join(m.levels[m.ord_names[0]])})" if m.ord_names else "") + ".\n"
                    "Goal: an n × n dissimilarity matrix where 0 = identical and 1 = completely different.")
        elif st == "nominal":
            i, j = pair
            mm, p, d, det = m.nominal_pair(i, j)
            self.draw_matrix(ax_right, m.D_nom, f["k"], pair, "Nominal dissimilarity  d = (p − m)/p")
            parts = ", ".join(f"{a}: {m.nom[a][i]} {'=' if s else '≠'} {m.nom[a][j]}"
                              + (" (match)" if s else " (mismatch)")
                              for a, s in det if s is not None)
            text = (f"{parts}\n"
                    f"d({m.objects[i]}, {m.objects[j]}) = (p − m) / p = ({p} − {mm}) / {p} = {fmt(d)}")
        elif st == "ordinal_map":
            self.draw_ordinal_map(ax_right)
            lines = []
            for a in m.ord_names:
                M = len(m.levels[a])
                maps = ", ".join(f"{lv}→{(r / (M - 1) if M > 1 else 0):.2f}" for r, lv in enumerate(m.levels[a]))
                lines.append(f"{a}: M = {M} levels,  z = (r − 1)/(M − 1):  {maps}")
            text = "Replace each value by its rank r, then squeeze the ranks into [0, 1].\n" + "\n".join(lines)
        elif st == "ordinal":
            i, j = pair
            d, det = m.ordinal_pair(i, j)
            self.draw_matrix(ax_right, m.D_ord, f["k"], pair, "Ordinal dissimilarity  d = |zᵢ − zⱼ|")
            bits = [f"|{fmt(m.z[a][i])} − {fmt(m.z[a][j])}| = {fmt(v)}" for a, v in det if v is not None]
            if len(bits) == 1:
                text = (f"{m.ord_names[0]}: {m.ord_vals[m.ord_names[0]][i]} vs {m.ord_vals[m.ord_names[0]][j]}\n"
                        f"d({m.objects[i]}, {m.objects[j]}) = {bits[0]}")
            else:
                text = (f"d({m.objects[i]}, {m.objects[j]}) = mean of  " + ",  ".join(bits) + f"  = {fmt(d)}")
        elif st == "mixed":
            i, j = pair
            d, parts = m.gower_pair(i, j)
            self.draw_matrix(ax_right, m.D_mix, f["k"], pair, "Gower dissimilarity (all attributes)")
            used = [x for x in parts if x[2] is not None]
            nums = " + ".join(f"{x[2]:.2f}" if x[1] == "ord" else f"{int(x[2])}" for x in used)
            names = ",  ".join(f"{a}: {('0' if v == 0 else '1') if t == 'nom' else f'{v:.2f}'}"
                               for a, t, v in used)
            text = (f"Per-attribute d⁽ᶠ⁾ →  {names}\n"
                    f"d({m.objects[i]}, {m.objects[j]}) = Σ d⁽ᶠ⁾ / Σ δ⁽ᶠ⁾"
                    f" = ({nums}) / {len(used)} = {fmt(d)}")
        else:  # final
            self.draw_matrix(ax_right, m.D_mix, len(m.pairs) - 1, None, "Gower dissimilarity (all attributes)")
            vals = [(m.D_mix[i, j], i, j) for i, j in m.pairs if not np.isnan(m.D_mix[i, j])]
            lo, hi = min(v for v, _, _ in vals), max(v for v, _, _ in vals)
            close = ", ".join(f"{m.objects[i]}–{m.objects[j]}" for v, i, j in vals if np.isclose(v, lo))
            far = ", ".join(f"{m.objects[i]}–{m.objects[j]}" for v, i, j in vals if np.isclose(v, hi))
            text = (f"Most similar: {close}  (d = {lo:.2f})        Most dissimilar: {far}  (d = {hi:.2f})\n"
                    "This matrix can now go straight into k-medoids, hierarchical clustering or k-NN.")

        ax_txt.set_axis_off()
        ax_txt.add_patch(FancyBboxPatch((0.005, 0.05), 0.99, 0.9, boxstyle="round,pad=0.01,rounding_size=0.02",
                                        transform=ax_txt.transAxes, fc="#F4F6FA", ec="#1F3864", lw=1.2, clip_on=False))
        ax_txt.text(0.02, 0.5, text, transform=ax_txt.transAxes, va="center", ha="left",
                    fontsize=11.5, family="DejaVu Sans", linespacing=1.5)

    # ---- pieces
    def table_columns(self, show_rank):
        m = self.m
        cols = [("Object", "obj", None)]
        cols += [(a, "nom", a) for a in m.nom_names]
        for a in m.ord_names:
            cols.append((a, "ord", a))
            if show_rank:
                cols += [("rank r", "rank", a), ("z", "z", a)]
        return cols

    def draw_table(self, ax, stage, pair, show_rank):
        m = self.m
        cols = self.table_columns(show_rank)
        nshow = min(m.n, MAX_OBJECTS)
        ax.set_xlim(0, len(cols))
        ax.set_ylim(nshow + 1.6, 0)
        ax.set_axis_off()
        head_col = {"obj": COL_OBJ, "nom": COL_NOM, "ord": COL_ORD, "rank": COL_DER, "z": COL_DER}
        type_lbl = {"nom": "nominal", "ord": "ordinal", "rank": "derived", "z": "derived"}
        for c, (name, kind, _) in enumerate(cols):
            ax.add_patch(Rectangle((c, 0.6), 1, 1, fc=head_col[kind], ec="white", lw=2))
            ax.text(c + 0.5, 1.1, name, ha="center", va="center", color="white", weight="bold", fontsize=11 if len(cols) <= 6 else 8.5)
            if kind in type_lbl:
                ax.text(c + 0.5, 0.35, type_lbl[kind], ha="center", va="center", fontsize=9,
                        style="italic", color=head_col[kind] if kind != "z" else COL_ORD)
        for r in range(nshow):
            y = r + 1.6
            in_pair = pair is not None and r in pair
            for c, (name, kind, a) in enumerate(cols):
                fc = ROW_HL if in_pair else ("white" if r % 2 == 0 else "#F7F7F7")
                if in_pair and kind == "nom" and stage in ("nominal", "mixed"):
                    i, j = pair
                    fc = MATCH if m.nom[a][i] == m.nom[a][j] else MISMATCH
                if in_pair and kind in ("ord", "z") and stage in ("ordinal", "mixed"):
                    fc = ORD_HL
                ax.add_patch(Rectangle((c, y), 1, 1, fc=fc, ec="#D0D0D0", lw=1))
                if kind == "obj":
                    s = m.objects[r]
                elif kind == "nom":
                    s = m.nom[a][r]
                elif kind == "ord":
                    s = m.ord_vals[a][r]
                elif kind == "rank":
                    s = "?" if m.rank[a][r] is None else str(m.rank[a][r])
                else:
                    s = fmt(m.z[a][r])
                s = "?" if is_missing(s) else s
                ax.text(c + 0.5, y + 0.5, s, ha="center", va="center", fontsize=12 if len(cols) <= 6 else 10,
                        weight="bold" if kind == "obj" or in_pair else "normal")
        if m.n > MAX_OBJECTS:
            ax.text(0, nshow + 1.6 + 0.05, f"(showing first {MAX_OBJECTS} of {m.n} objects)",
                    fontsize=9, va="top", color="#888888")

    def draw_types_panel(self, ax):
        m = self.m
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        y = 0.95
        ax.text(0, y, "Attribute types in this dataset", fontsize=13, weight="bold", va="top")
        y -= 0.13
        for a in m.nom_names:
            cats = sorted({v for v in m.nom[a] if not is_missing(v)})
            ax.add_patch(Rectangle((0, y - 0.06), 0.04, 0.06, fc=COL_NOM))
            ax.text(0.06, y - 0.03, f"{a} (nominal):  " + "   ".join(cats), va="center", fontsize=11)
            y -= 0.11
        for a in m.ord_names:
            ax.add_patch(Rectangle((0, y - 0.06), 0.04, 0.06, fc=COL_ORD))
            ax.text(0.06, y - 0.03, f"{a} (ordinal):  " + "  <  ".join(m.levels[a]), va="center", fontsize=11)
            y -= 0.11
        y -= 0.04
        ax.text(0, y, "Nominal: CSE vs ECE is just 'different' —\nno category is bigger or closer.",
                fontsize=10.5, va="top", color="#2E6FBA")
        y -= 0.17
        if m.ord_names:
            lv = m.levels[m.ord_names[0]]
            ax.text(0, y, f"Ordinal: {lv[0]} vs {lv[-1]} should count as\nmore different than {lv[0]} vs {lv[1]}.",
                    fontsize=10.5, va="top", color="#C0601A")

    def draw_matrix(self, ax, D, k_upto, pair, title):
        m = self.m
        n = min(m.n, MAX_OBJECTS)
        M = np.full((n, n), np.nan)
        np.fill_diagonal(M, 0.0)
        for k in range(k_upto + 1):
            i, j = m.pairs[k]
            if i < n and j < n:
                M[i, j] = M[j, i] = D[i, j]
        cmap = matplotlib.colormaps["Blues"].copy()
        cmap.set_bad("#EEEEEE")
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1.15)
        labels = m.objects[:n]
        ax.set_xticks(range(n), labels, fontsize=11)
        ax.set_yticks(range(n), labels, fontsize=11)
        ax.tick_params(length=0)
        ax.xaxis.tick_top()
        for s in ax.spines.values():
            s.set_visible(False)
        fs = 13 if n <= 6 else 9
        for i in range(n):
            for j in range(n):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=fs,
                            color="white" if M[i, j] > 0.6 else "black")
        if pair is not None:
            i, j = pair
            for (r, c) in ((i, j), (j, i)):
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="#D64545", lw=3))
        ax.set_title(title, fontsize=12.5, pad=28, weight="bold")

    def draw_ordinal_map(self, ax):
        m = self.m
        ax.set_xlim(-0.12, 1.12)
        ax.set_ylim(-0.6, len(m.ord_names) * 1.6 - 0.3)
        ax.set_axis_off()
        ax.set_title("Ranks mapped onto the interval [0, 1]", fontsize=12.5, weight="bold")
        for t, a in enumerate(m.ord_names):
            y0 = t * 1.6
            M = len(m.levels[a])
            ax.plot([0, 1], [y0, y0], color="#555555", lw=2)
            for r, lv in enumerate(m.levels[a]):
                x = r / (M - 1) if M > 1 else 0.5
                ax.plot([x, x], [y0 - 0.06, y0 + 0.06], color="#555555", lw=2)
                ax.text(x, y0 - 0.15, f"{lv}\nr = {r + 1}\nz = {x:.2f}", ha="center", va="top", fontsize=10)
            stack = {}
            for i in range(min(m.n, MAX_OBJECTS)):
                z = m.z[a][i]
                if z is None:
                    continue
                h = stack.get(z, 0)
                stack[z] = h + 1
                ax.scatter([z], [y0 + 0.22 + 0.22 * h], s=260, color=COL_ORD, zorder=3, ec="white", lw=1.5)
                ax.text(z, y0 + 0.22 + 0.22 * h, m.objects[i], ha="center", va="center", fontsize=8,
                        color="white", weight="bold", zorder=4)
            ax.text(-0.1, y0, a, ha="right", va="center", fontsize=11, weight="bold", color=COL_ORD)


# ------------------------------------------------------------------ export
def render_to_image(renderer, idx, dpi):
    from PIL import Image
    renderer.render(idx)
    buf = io.BytesIO()
    renderer.fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_frames(renderer, frames, model, outdir, dpi=150):
    os.makedirs(outdir, exist_ok=True)
    for idx in range(len(frames)):
        renderer.render(idx)
        renderer.fig.savefig(os.path.join(outdir, f"frame_{idx:03d}.png"), dpi=dpi)
    for name, idx in key_frame_indices(frames, model).items():
        renderer.render(idx)
        renderer.fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=dpi)
    print(f"Saved {len(frames)} frames + key frames to {outdir}/")


def save_gif(renderer, frames, path, dpi=70, ms=1100):
    imgs = [render_to_image(renderer, i, dpi) for i in range(len(frames))]
    durations = [ms] * len(imgs)
    durations[0] = durations[-1] = ms * 3
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=durations, loop=0)
    print(f"Saved GIF with {len(imgs)} frames to {path}")


# ------------------------------------------------------------- interactive
def run_interactive(renderer, frames):
    fig = renderer.fig
    state = {"i": 0, "timer": None}
    ax_prev = fig.add_axes([0.60, 0.012, 0.10, 0.045])
    ax_play = fig.add_axes([0.72, 0.012, 0.10, 0.045])
    ax_next = fig.add_axes([0.84, 0.012, 0.10, 0.045])
    renderer.keep_axes = [ax_prev, ax_play, ax_next]
    b_prev, b_play, b_next = Button(ax_prev, "◀ Prev"), Button(ax_play, "▶ Play"), Button(ax_next, "Next ▶")

    def show(i):
        state["i"] = max(0, min(len(frames) - 1, i))
        renderer.render(state["i"])
        fig.canvas.draw_idle()

    def tick():
        if state["i"] >= len(frames) - 1:
            toggle(None)
            return
        show(state["i"] + 1)

    def toggle(_):
        if state["timer"] is None:
            if state["i"] >= len(frames) - 1:
                show(0)
            state["timer"] = fig.canvas.new_timer(interval=1100)
            state["timer"].add_callback(tick)
            state["timer"].start()
            b_play.label.set_text("❚❚ Pause")
        else:
            state["timer"].stop()
            state["timer"] = None
            b_play.label.set_text("▶ Play")
        fig.canvas.draw_idle()

    def on_key(e):
        if e.key in ("right", "n"):
            show(state["i"] + 1)
        elif e.key in ("left", "p"):
            show(state["i"] - 1)
        elif e.key == " ":
            toggle(None)

    b_prev.on_clicked(lambda _: show(state["i"] - 1))
    b_next.on_clicked(lambda _: show(state["i"] + 1))
    b_play.on_clicked(toggle)
    fig.canvas.mpl_connect("key_press_event", on_key)
    show(0)
    plt.show()


# --------------------------------------------------------------------- CLI
def load_csv(path, id_col, nominal_cols, ordinal_specs):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError("CSV file is empty.")
    objects = [r[id_col].strip() for r in rows] if id_col else [f"O{k + 1}" for k in range(len(rows))]
    nominal = {c: [r[c].strip() for r in rows] for c in nominal_cols}
    ordinal = {}
    for spec in ordinal_specs:
        if "=" not in spec:
            raise ValueError(f"Ordinal spec '{spec}' should look like  Grade=Low<Medium<High")
        name, order = spec.split("=", 1)
        name = name.strip()
        ordinal[name] = ([r[name].strip() for r in rows], [s.strip() for s in order.split("<")])
    return objects, nominal, ordinal


def main(argv=None):
    ap = argparse.ArgumentParser(description="Step-by-step animator for nominal / ordinal dissimilarity.")
    ap.add_argument("--csv", help="CSV file with your own data (default: built-in 4-student example)")
    ap.add_argument("--id", help="column holding object names")
    ap.add_argument("--nominal", default="", help="comma-separated nominal columns, e.g. Branch,Hostel")
    ap.add_argument("--ordinal", action="append", default=[],
                    help='ordinal column with its order, e.g. "Grade=Low<Medium<High" (repeatable)')
    ap.add_argument("--save-frames", metavar="DIR", help="save every frame (and 4 key frames) as PNG")
    ap.add_argument("--gif", metavar="FILE", help="export the walk-through as an animated GIF")
    ap.add_argument("--print", action="store_true", help="print the dissimilarity matrices and exit")
    args = ap.parse_args(argv)

    if args.csv:
        nom_cols = [c.strip() for c in args.nominal.split(",") if c.strip()]
        objects, nominal, ordinal = load_csv(args.csv, args.id, nom_cols, args.ordinal)
    else:
        objects, nominal, ordinal = DEFAULT_OBJECTS, DEFAULT_NOMINAL, DEFAULT_ORDINAL

    model = Model(objects, nominal, ordinal)

    if args.print:
        np.set_printoptions(precision=3, suppress=True)
        for name, D in (("nominal", model.D_nom), ("ordinal", model.D_ord), ("gower", model.D_mix)):
            if D is not None:
                print(f"{name}:\n{D}\n")
        return

    headless = bool(args.save_frames or args.gif)
    if headless:
        matplotlib.use("Agg", force=True)
    fig = plt.figure(figsize=(14, 7.2), facecolor="white")
    frames = build_frames(model)
    renderer = Renderer(model, frames, fig)

    if args.save_frames:
        save_frames(renderer, frames, model, args.save_frames)
    if args.gif:
        save_gif(renderer, frames, args.gif)
    if not headless:
        run_interactive(renderer, frames)


if __name__ == "__main__":
    try:
        main()
    except ValueError as err:
        sys.exit(f"Error: {err}")
