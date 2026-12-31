"""Figures from toy data, result CSVs and per-query scores. No torch required.
save(fig, name) writes figs/name.png and figs/name.svg."""
import os, textwrap
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

# ---------------------------------------------------------------- style
INK, GOLD, GOLD_L, RED, GREY, BLUE, GREEN = "#2B2B2B", "#C9A227", "#F3E6B3", "#B03A2E", "#8A8A8A", "#3B5B7A", "#4F7F52"
GROUP_COL = {"known": BLUE, "near": GOLD, "far": RED}
GROUP_LAB = {"known": "known intents", "near": "hidden intents (near-OOS)", "far": "CLINC OOS (far-OOS)"}
SET_LAB = {"id": "known intents", "near_OOS": "hidden intents (near-OOS)", "far_OOS": "CLINC OOS (far-OOS)"}

def set_style():
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False, "savefig.bbox": "tight"})
set_style()

def save(fig, name, outdir="figs"):
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, name + ".png"), dpi=200); fig.savefig(os.path.join(outdir, name + ".svg"))
    return os.path.join(outdir, name + ".png")

def _auroc(known, other):                      # higher score = more out-of-scope; OOS is the positive class
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(known)), np.ones(len(other))]; return float(roc_auc_score(y, np.r_[known, other]))

# ---------------------------------------------------------------- A1. what a GP is (numpy only)
C_DATA, C_BAND, C_IND, C_NODATA = "#2F4B6E", "#8FB8D0", "#D1495B", "#F4F1EA"

def fig_gp_explainer(seed=3):
    """Left: exact GP. The band (±2 sd) is narrow where there are data and wide where there are none.
    Right: sparse GP. The data (grey) are summarised by 6 inducing points; each diamond sits on the prediction at its input, with its own ±2 sd bar (Titsias optimal q(u))."""
    rng = np.random.default_rng(seed); ell, sf2, sn2 = 1.0, 1.0, 0.03
    k = lambda a, b: sf2 * np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / ell ** 2)
    f = lambda x: np.sin(1.3 * x) + 0.3 * x
    x = np.sort(rng.uniform(0, 4.5, 18)); y = f(x) + rng.normal(0, np.sqrt(sn2), len(x)); xs = np.linspace(-1, 11, 400)
    Kxx, Ksx = k(x, x) + sn2 * np.eye(len(x)), k(xs, x)
    m = Ksx @ np.linalg.solve(Kxx, y); v = sf2 - np.einsum("ij,ji->i", Ksx, np.linalg.solve(Kxx, Ksx.T))
    z = np.linspace(0.4, 4.1, 6); Kzz = k(z, z) + 1e-6 * np.eye(len(z)); Kzx, Ksz = k(z, x), k(xs, z)
    Sig = np.linalg.inv(Kzz + Kzx @ Kzx.T / sn2); m_u = Kzz @ Sig @ Kzx @ y / sn2; S_u = Kzz @ Sig @ Kzz; sd_u = np.sqrt(np.maximum(np.diag(S_u), 0))
    ms = Ksz @ np.linalg.solve(Kzz, m_u); vs = sf2 - np.einsum("ij,jk,ik->i", Ksz, np.linalg.inv(Kzz), Ksz) + np.einsum("ij,jk,ik->i", Ksz, Sig, Ksz)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax in axs:
        ax.axvspan(x.max() + 0.3, 11, color=C_NODATA, zorder=0); ax.text(7.9, -2.9, "no training data here", ha="center", color=GREY, fontsize=10.5); ax.set_xlabel("input"); ax.set_ylim(-3.3, 4.3)
    def band(ax, mu, var):
        sd = np.sqrt(np.maximum(var, 0)); ax.fill_between(xs, mu - 2 * sd, mu + 2 * sd, color=C_BAND, alpha=0.55, lw=0); ax.plot(xs, mu, color=INK, lw=2.2); return sd
    sd = band(axs[0], m, v); axs[0].scatter(x, y, s=36, color=C_DATA, ec="white", lw=0.7, zorder=4)
    axs[0].annotate("narrow: sure", xy=(1.45, np.interp(1.45, xs, m) + 2 * np.interp(1.45, xs, sd)), xytext=(-0.6, 3.1), fontsize=10.5, fontweight="bold", arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
    mu9, s9 = np.interp(9.0, xs, m), np.interp(9.0, xs, sd)
    axs[0].annotate("", xy=(9.0, mu9 + 2 * s9), xytext=(9.0, mu9 - 2 * s9), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.6, shrinkA=0, shrinkB=0))
    axs[0].text(8.75, 0.9, "wide: unsure", fontsize=10.5, fontweight="bold", ha="right", va="center")
    axs[0].set_title("Gaussian process: uncertainty grows away from the data", fontsize=12); axs[0].set_ylabel("output")
    band(axs[1], ms, vs); axs[1].scatter(x, y, s=26, color="#B9B9B9", ec="white", lw=0.5, zorder=3)
    axs[1].vlines(z, -3.3, m_u, color=C_IND, alpha=0.35, lw=1.2, ls=":", zorder=2)
    axs[1].errorbar(z, m_u, yerr=2 * sd_u, fmt="D", ms=9, color=C_IND, mec="white", mew=1.4, ecolor=C_IND, elinewidth=2.2, capsize=4, zorder=5)
    axs[1].set_title("Sparse GP: 6 inducing points summarise the data", fontsize=12)
    from matplotlib.lines import Line2D
    axs[0].legend(handles=[Line2D([], [], marker="o", ls="", color=C_DATA, label="training data"), Line2D([], [], color=INK, lw=2.2, label="prediction"), plt.Rectangle((0, 0), 1, 1, fc=C_BAND, alpha=0.55, label="±2 sd (uncertainty)")], loc="lower left", fontsize=9.5)
    axs[1].legend(handles=[Line2D([], [], marker="o", ls="", color="#B9B9B9", label="training data (used to fit, then summarised)"), Line2D([], [], marker="D", ls="", color=C_IND, label="inducing points with ±2 sd"), Line2D([], [], color=INK, lw=2.2, label="prediction from the 6 points")], loc="upper left", fontsize=9.5)
    fig.tight_layout(); return fig

# ---------------------------------------------------------------- A2. two moons (needs utils.py, sklearn only)
def fig_two_moons():
    """Uncertainty of three models on two moons, on a shared 0-1 colour scale."""
    from sklearn.datasets import make_moons
    from matplotlib.lines import Line2D
    from utils import SoftmaxHead, MLPEnsemble, RFFGPHead
    Xtr, ytr = make_moons(600, noise=0.15, random_state=0); Xval, yval = make_moons(300, noise=0.15, random_state=1)
    heads = {"Softmax (linear)": SoftmaxHead(), "MLP ensemble (5)": MLPEnsemble(5, (32, 32), max_iter=500), "GP-style head (random features)": RFFGPHead(D=500)}
    gx, gy = np.meshgrid(np.linspace(-4, 6, 160), np.linspace(-5, 5, 160)); Gd = np.c_[gx.ravel(), gy.ravel()]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.1), sharey=True)
    for ax, (n, h) in zip(axs, heads.items()):
        h.fit(Xtr, ytr, Xval, yval)
        if n.startswith("GP"): u = h.predict(Gd)["epi"]; sub = "uncertainty = posterior variance"
        else: u = 2.0 * (1.0 - h.predict(Gd)["probs"].max(1)); sub = "uncertainty = 1 − confidence (rescaled)"
        im = ax.contourf(gx, gy, np.clip(u.reshape(gx.shape), 0, 1), levels=np.linspace(0, 1, 11), cmap="YlOrBr")
        ax.scatter(Xtr[:, 0], Xtr[:, 1], c=ytr, s=7, cmap="coolwarm", edgecolors="white", linewidths=0.25); ax.set_title(f"{n}\n{sub}", fontsize=11)
    fig.colorbar(im, ax=axs.tolist(), shrink=0.85, pad=0.02, label="uncertainty (darker = less sure)")
    axs[0].legend(handles=[Line2D([], [], marker="o", ls="", color="#3B4CC0", label="class 0"), Line2D([], [], marker="o", ls="", color="#B40426", label="class 1")], loc="lower left", fontsize=9, framealpha=0.9, frameon=True)
    return fig

# ---------------------------------------------------------------- architecture drawing helpers
def _box(ax, cx, cy, w, h, text, fc="white", ec=INK, lw=1.6, fs=10.5, ls="-", bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=tc)

def _arrow(ax, x0, y0, x1, y1, lw=1.8, color=INK, ms=14, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0))

def _canvas(w, h, figw):
    fig, ax = plt.subplots(figsize=(figw, figw * h / w)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); return fig, ax

# ---------------------------------------------------------------- A3. master pipeline, one box highlighted per question
PIPE = [("query", "Query\n(text)"), ("encoder", "Encoder\n(MiniLM)\nfrozen or\nfine-tuned"), ("block", "Extra block\n(optional)\nx + 0.9·ReLU(Wx)"), ("head", "Head\nsoftmax / GP /\ndeep GP"),
        ("ts", "Temperature\nscaling\n(fit on validation)"), ("score", "Uncertainty\nscore\n(entropy)"), ("decision", "Decision\nintent, or\nout-of-scope")]

def fig_pipeline(highlight=(), caption=None):
    """Model pipeline with the chosen boxes highlighted."""
    W, H = 16.2, 3.0; fig, ax = _canvas(W, H, 14); bw, bh, y = 1.85, 1.65, 1.55; xs = 1.15 + np.arange(len(PIPE)) * 2.32
    for (key, txt), x in zip(PIPE, xs):
        on = key in highlight or not highlight
        _box(ax, x, y, bw, bh, txt, fc=GOLD_L if (key in highlight) else "white", ec=GOLD if key in highlight else (INK if on else "#BBBBBB"),
             lw=3 if key in highlight else 1.5, tc=INK if on else "#9A9A9A", ls="--" if key == "block" else "-")
    for x0, x1 in zip(xs[:-1], xs[1:]): _arrow(ax, x0 + bw / 2 + 0.03, y, x1 - bw / 2 - 0.03, y, color=INK if not highlight else "#777777")
    if caption: ax.text(W / 2, 0.22, caption, ha="center", fontsize=12, color=INK)
    return fig

# ---------------------------------------------------------------- A4. the control: plain / block / sn
def fig_control_variants():
    W, H = 17.5, 6.0; fig, ax = _canvas(W, H, 14); ys = [4.7, 3.0, 1.3]; bh = 1.15
    rows = [("plain", None, "baseline"), ("block", "x + 0.9·ReLU( W x )", "adds the extra block only"), ("sn", "x + 0.9·ReLU( SN(W) x )", "adds the normalisation on top")]
    ax.text(4.9, 5.75, "encoder", ha="center", fontsize=11, color=GREY); ax.text(9.0, 5.75, "extra block", ha="center", fontsize=11, color=GREY)
    ax.text(12.4, 5.75, "classifier", ha="center", fontsize=11, color=GREY)
    for (name, blk, note), y in zip(rows, ys):
        _box(ax, 1.3, y, 2.0, bh, name, fc="#EEEEEE", bold=True, fs=13)
        _box(ax, 4.9, y, 3.0, bh, "MiniLM encoder\n+ mean pooling")
        if blk is None: _box(ax, 9.0, y, 3.4, bh, "(no block)", ec="#BBBBBB", ls="--", tc="#999999")
        else: _box(ax, 9.0, y, 3.4, bh, blk, fc=GOLD if name == "sn" else GOLD_L, ec=GOLD, lw=2.5, bold=(name == "sn"))
        _box(ax, 12.4, y, 2.2, bh, "Linear\nclassifier")
        _arrow(ax, 2.35, y, 3.35, y); _arrow(ax, 6.45, y, 7.25, y); _arrow(ax, 10.75, y, 11.25, y)
        ax.text(14.0, y, note, ha="left", va="center", fontsize=11, color=INK)
    ax.text(W / 2, 0.3, "block − plain isolates the block;  sn − block isolates the spectral normalisation  (SN = spectral norm on W)", ha="center", fontsize=11.5)
    return fig

# ---------------------------------------------------------------- A5. deep GP with a thick identity path
def fig_deepgp_identity(gp_part="≈ 1–1.5 % of\nthe skip path"):
    W, H = 15.5, 4.6; fig, ax = _canvas(W, H, 13); y = 1.55; bh = 1.3
    _box(ax, 1.4, y, 2.0, bh, "Input\n64-d PCA\nfeatures"); _box(ax, 6.4, y, 2.6, bh, "GP layer 1\n(hidden, 64-d)", fc=GOLD_L, ec=GOLD, lw=2.2)
    _box(ax, 11.4, y, 2.6, bh, "GP layer 2\n(class logits)", fc=GOLD_L, ec=GOLD, lw=2.2); _box(ax, 14.5, y, 1.9, bh, "softmax\n→ prediction")
    ax.plot([1.4, 1.4, 11.4], [y + bh / 2, 3.55, 3.55], color=GREY, lw=11, solid_capstyle="butt", solid_joinstyle="miter", zorder=1)
    _arrow(ax, 11.4, 3.55, 11.4, y + bh / 2 + 0.02, lw=11, ms=30, color=GREY)
    ax.text(6.4, 4.05, "identity (skip) path: the hidden layer's output is almost entirely its input", ha="center", fontsize=12, fontweight="bold")
    for x0, x1 in [(2.45, 5.0), (7.75, 10.05), (12.75, 13.5)]: _arrow(ax, x0, y, x1, y, lw=1.0, ms=11)
    ax.text(3.75, y + 0.2, f"GP correction\n{gp_part}", ha="center", fontsize=10.5, color=GOLD, fontweight="bold")
    ax.text(W / 2, 0.35, "the hidden layer collapses to the identity, so the 2-layer model behaves like the 1-layer GP", ha="center", fontsize=12)
    return fig

def fig_width_bottleneck():
    """Effect of a narrow hidden layer (32) on 64-d inputs."""
    W, H = 14, 4.2; fig, ax = _canvas(W, H, 12)
    for x0, widths, ttl, col, note in [(0.6, (64, 32, 64), "first run: hidden width 32", RED, "information bottleneck\n→ wrongly concluded \"depth hurts\""),
                                      (7.6, (64, 64, 64), "corrected: hidden width 64", GREEN, "no bottleneck\n→ depth makes no difference")]:
        ax.text(x0 + 2.8, 3.9, ttl, ha="center", fontsize=12.5, fontweight="bold", color=col)
        for i, wd in enumerate(widths):
            h = 2.2 * wd / 64; ax.add_patch(Rectangle((x0 + i * 2.5, 2.4 - h / 2 + 0.2), 1.0, h, fc=col, alpha=0.35, ec=col, lw=2)); ax.text(x0 + i * 2.5 + 0.5, 0.95, f"{wd}-d", ha="center", fontsize=11)
            if i < 2: _arrow(ax, x0 + i * 2.5 + 1.1, 2.6, x0 + (i + 1) * 2.5 - 0.1, 2.6, lw=1.4, ms=12)
        ax.text(x0 + 2.8, 0.35, note, ha="center", fontsize=11)
    return fig

# ---------------------------------------------------------------- results CSVs
OWN, GP, DGP, ENS = "Softmax+TS (own head)", "GP (Matern52)", "DGP (2 layers)", "Deep ensemble"
M_ENT = "AUROC[entropy]"

def load_all(folder="."):
    """One table of every run: columns draw, encoder (frozen / plain / sn / block), head, set, metrics. Reads the CSVs written by Notebooks D, E, F."""
    p = lambda n: os.path.join(folder, n)
    fr = pd.read_csv(p("results_gp_heads.csv")); fr["encoder"] = "frozen"
    parts = [fr, pd.read_csv(p("results_finetuned.csv")), pd.read_csv(p("results_control.csv")), pd.read_csv(p("results_ensemble.csv"))]
    allr = pd.concat(parts, ignore_index=True); allr["head"] = np.where(allr["head"].str.startswith("Deep ensemble"), ENS, allr["head"]); return allr

def series(allr, enc, head, set_name, metric=M_ENT):
    s = allr[(allr.encoder == enc) & (allr["head"] == head) & (allr.set == set_name)].groupby("draw")[metric].mean(); return s

def paired(allr, a, b, set_name, metric=M_ENT):
    d = (series(allr, a[0], a[1], set_name, metric) - series(allr, b[0], b[1], set_name, metric)).dropna(); return d.values

# ---------------------------------------------------------------- B1. waterfall: plain -> block -> sn
def fig_waterfall(allr, set_name="near_OOS", head=OWN, title="Own-head detection: plain → extra block → spectral normalisation"):
    names = [("plain", "plain\nencoder"), ("block", "+ extra block\n(no normalisation)"), ("sn", "+ spectral\nnormalisation")]
    S = [series(allr, e, head, set_name) for e, _ in names]; mu = [s.mean() for s in S]
    fig, ax = plt.subplots(figsize=(6.4, 4.2)); prev = None
    for i, (m, s) in enumerate(zip(mu, S)):
        if i == 0: ax.bar(i, m - (min(mu) - 0.012), bottom=min(mu) - 0.012, color=GREY, width=0.55)
        else:
            lo, hi = sorted([prev, m]); ax.bar(i, max(hi - lo, 0.0003), bottom=lo, color=GOLD if abs(m - prev) > 0.004 else GREY, width=0.55)
            ax.text(i, max(s.max(), hi) + 0.0018, f"{m - prev:+.3f}".replace("-0.000", "+0.000"), ha="center", fontweight="bold")
        ax.scatter(np.full(len(s), i) + np.linspace(-0.12, 0.12, len(s)), s.values, color=INK, s=14, zorder=3)
        if i == 0: ax.text(i, max(s.max(), m) + 0.0018, f"{m:.3f}", ha="center")
        prev = m
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in names]); ax.set_ylabel(f"{SET_LAB[set_name]} AUROC (own head)")
    ax.set_ylim(min(mu) - 0.012, max(max(x.max() for x in S), max(mu)) + 0.008); ax.set_title(title, fontsize=11.5)
    ax.text(0.99, 0.02, "dots = the 5 draws; axis truncated", transform=ax.transAxes, ha="right", fontsize=8.5, color=GREY); fig.tight_layout(); return fig

# ---------------------------------------------------------------- B2. forest plot of paired differences
FOREST = [("GP − own head (plain)", ("plain", GP), ("plain", OWN), BLUE), ("GP − own head (sn)", ("sn", GP), ("sn", OWN), BLUE),
          ("deep GP − GP (plain)", ("plain", DGP), ("plain", GP), GOLD), ("deep GP − GP (sn)", ("sn", DGP), ("sn", GP), GOLD),
          ("extra block − plain (own head)", ("block", OWN), ("plain", OWN), GREEN), ("spectral norm − block (own head)", ("sn", OWN), ("block", OWN), GREEN),
          ("ensemble − own head", ("plain", ENS), ("plain", OWN), RED), ("ensemble − GP", ("plain", ENS), ("plain", GP), RED)]

def fig_forest(allr, metric=M_ENT):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True); n = len(FOREST)
    for ax, s in zip(axs, ("near_OOS", "far_OOS")):
        for i, (lab, a, b, col) in enumerate(FOREST):
            d = paired(allr, a, b, s, metric); yy = n - 1 - i
            ax.scatter(d, yy + np.linspace(-0.12, 0.12, len(d)), color=col, s=26, alpha=0.9, zorder=3); ax.scatter([d.mean()], [yy], marker="D", s=70, color=col, ec=INK, zorder=4)
            ax.text(1.0, yy, f"{int((d > 0).sum())}/{len(d)}", transform=ax.get_yaxis_transform(), va="center", ha="right", fontsize=9, color=GREY)
        ax.margins(x=0.12); ax.axvline(0, color=INK, lw=1.2, ls=":"); ax.set_title(f"{SET_LAB[s]}: paired AUROC difference", fontsize=12); ax.set_xlabel("difference in AUROC  (right of 0 = first setting better)")
    axs[0].set_yticks(range(n)); axs[0].set_yticklabels([f[0] for f in FOREST][::-1]); axs[1].text(1.0, n - 0.25, "wins", transform=axs[1].get_yaxis_transform(), ha="right", fontsize=9, color=GREY)
    fig.tight_layout(); return fig

# ---------------------------------------------------------------- B3. staircase: representation matters more than the head
RAW_CFG, BASE_CFG, OWN_CFG = "raw, no PCA (384-d)", "baseline (normalized + PCA-64 whitened)", "own head (same encoder)"

def fig_staircase(allr, conf=None):
    """Near-OOS AUROC by encoder, for the softmax head and the GP head.
    The ensemble uses plain encoders and is drawn separately."""
    steps = [("frozen", "frozen\nMiniLM", "Softmax+TS", GP), ("plain", "fine-tuned", OWN, GP), ("block", "+ block", OWN, GP), ("sn", "+ block\n+ spectral norm", OWN, GP)]
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.5)); xe = len(steps) + 0.5
    for ax, s in zip(axs, ("near_OOS", "far_OOS")):
        for j, (lab, col, idx) in enumerate([("softmax / own head (entropy)", INK, 2), ("GP head (entropy)", GOLD, 3)]):
            xs, mus = [], []
            for i, st in enumerate(steps):
                v = series(allr, st[0], st[idx], s); xs.append(i); mus.append(v.mean()); ax.scatter(np.full(len(v), i) + (j - 0.5) * 0.14, v.values, color=col, s=12, alpha=0.5)
            ax.plot(xs, mus, "-o", color=col, lw=2.2, label=lab)
        if conf is not None:
            v = conf[(conf.config == RAW_CFG) & (conf.score == "Dempster-Shafer") & (conf.set == s)].groupby("draw")["value"].mean(); i = len(steps) - 1
            ax.scatter(np.full(len(v), i) + 0.2, v.values, color=GREEN, s=12, alpha=0.5); ax.scatter([i + 0.2], [v.mean()], marker="s", s=75, color=GREEN, ec=INK, zorder=4, label="GP (raw features) + Dempster-Shafer")
        v = series(allr, "plain", ENS, s); ax.axvline(len(steps) - 0.4, color=GREY, ls=":", lw=1)
        ax.scatter(np.full(len(v), xe), v.values, color=RED, s=12, alpha=0.5); ax.scatter([xe], [v.mean()], marker="D", s=80, color=RED, ec=INK, zorder=4, label="3-encoder ensemble (plain encoders)")
        ax.set_xticks(list(range(len(steps))) + [xe]); ax.set_xticklabels([st[1] for st in steps] + ["3 plain\nencoders"]); ax.set_xlim(-0.4, xe + 0.4)
        ax.set_title(f"{SET_LAB[s]}", fontsize=12); ax.set_ylabel("AUROC")
    axs[0].legend(fontsize=8.5, loc="lower right"); fig.tight_layout(); return fig

# ---------------------------------------------------------------- B4. the variance decomposition (opposing forces)
def fig_variance_parts(decomp, config):
    """decomp = results_variance_decomposition.csv; config = the string in its 'config' column, e.g. 'raw, no PCA (384-d)'."""
    d = decomp[decomp.config == config].groupby("set")[["conditional_part", "variational_part"]].mean().loc[["id", "near_OOS", "far_OOS"]]
    fig, ax = plt.subplots(figsize=(6.6, 4.4)); x = np.arange(3)
    ax.bar(x, d["variational_part"], color=BLUE, width=0.55, label="learned (variational) part"); ax.bar(x, d["conditional_part"], bottom=d["variational_part"], color=GOLD, width=0.55, label="conditional part (distance to inducing points)")
    for i, (v, c) in enumerate(zip(d["variational_part"], d["conditional_part"])):
        ax.text(i, v / 2, f"{v:.1f}", ha="center", color="white", fontweight="bold"); ax.text(i, v + c / 2, f"{c:.1f}", ha="center", va="center", fontsize=10); ax.text(i, v + c + 0.2, f"total {v + c:.1f}", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([SET_LAB[s].replace(" (", "\n(") for s in d.index]); ax.set_ylabel("GP latent-logit variance (mean)")
    ax.set_title("Two parts pull opposite ways; the bigger one wins", fontsize=12); ax.legend(fontsize=9, loc="upper right"); ax.set_ylim(0, (d.sum(1).max()) * 1.2); fig.tight_layout(); return fig

# ---------------------------------------------------------------- B5. available vs used: dumbbell
def fig_dumbbell(scores, highlight=()):
    """scores = {label: (near_AUROC, far_AUROC)}. Order is kept as given (top to bottom)."""
    labs = list(scores)[::-1]; fig, ax = plt.subplots(figsize=(9.2, 0.62 * len(labs) + 1.4))
    for i, l in enumerate(labs):
        if l in highlight: ax.axhspan(i - 0.42, i + 0.42, color=GOLD_L, alpha=0.6, zorder=0)
        n, f = scores[l]; ax.plot([n, f], [i, i], color="#CCCCCC", lw=3, zorder=1); ax.scatter([n], [i], color=GOLD, s=90, zorder=3, label="near-OOS" if i == 0 else None)
        ax.scatter([f], [i], color=RED, s=90, zorder=3, label="far-OOS" if i == 0 else None); ax.text(max(n, f) + 0.012, i, f"{n:.2f} / {f:.2f}", va="center", fontsize=9.5)
    ax.axvline(0.5, color=INK, ls=":", lw=1.2); ax.text(0.5, len(labs) - 0.4, "chance", ha="center", fontsize=9); ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs)
    for t in ax.get_yticklabels():
        if t.get_text() in highlight: t.set_fontweight("bold")
    ax.set_xlim(0, 1.12); ax.set_xlabel("detection AUROC (higher = better; below 0.5 = backwards)"); ax.legend(loc="lower left", fontsize=9); fig.tight_layout(); return fig

# ---------------------------------------------------------------- per-query scores: save / load (flat npz, no pickles)
def save_snaps(path, snaps, dist):
    """snaps[epoch][group][score] -> array; dist[group] -> array. Written flat so np.load needs no allow_pickle."""
    flat = {f"dist__{g}": np.asarray(v) for g, v in dist.items()}
    for ep, gs in snaps.items():
        for g, sc in gs.items():
            for k, v in sc.items(): flat[f"e{ep}__{g}__{k}"] = np.asarray(v)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True); np.savez(path, **flat)

def load_snaps(path):
    z = np.load(path); snaps, dist = {}, {}
    for key in z.files:
        parts = key.split("__")
        if parts[0] == "dist": dist[parts[1]] = z[key]
        else: snaps.setdefault(int(parts[0][1:]), {}).setdefault(parts[1], {})[parts[2]] = z[key]
    return snaps, dist

# ---------------------------------------------------------------- C1. mirror panel
def _hists(ax, data, xlabel, title, rng=None, bins=45):
    allv = np.concatenate([data[g] for g in data]); lo, hi = rng if rng else np.percentile(allv, [0.5, 99.5]); b = np.linspace(lo, hi, bins)
    for g in ("known", "near", "far"):
        ax.hist(np.clip(data[g], lo, hi), bins=b, density=True, alpha=0.55, color=GROUP_COL[g], label=GROUP_LAB[g])
    ax.set_xlabel(xlabel); ax.set_title(title, fontsize=12); ax.set_yticks([])

def fig_mirror(dist, scores, right_key="latent_var", right_label="GP latent-logit variance", epoch=None):
    """Distance to training queries (left) and GP variance (right) for the three query groups."""
    right = {g: scores[g][right_key] for g in dist}; a_near = _auroc(right["known"], right["near"])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    _hists(axs[0], dist, "distance to the 5 nearest training queries  (→ more novel)", "Distance to the training queries")
    _hists(axs[1], right, f"{right_label}  (→ more uncertain)", f"GP variance" + (" (order reversed)" if a_near < 0.5 else "") + (f", epoch {epoch}" if epoch is not None else ""))
    for ax, d in zip(axs, (dist, right)):
        ax.text(0.98, 0.97, f"AUROC near {_auroc(d['known'], d['near']):.2f}\nAUROC far  {_auroc(d['known'], d['far']):.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=10, family="monospace")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.02)); fig.tight_layout(rect=(0, 0.07, 1, 1)); return fig

def fig_filmstrip(snaps, key="latent_var", label="latent variance"):
    eps = sorted(snaps); allv = np.concatenate([snaps[e][g][key] for e in eps for g in snaps[eps[0]]]); rng = tuple(np.percentile(allv, [0.5, 99.5]))
    fig, axs = plt.subplots(1, len(eps), figsize=(3.4 * len(eps), 3.2), sharex=True, sharey=True)
    for ax, e in zip(np.atleast_1d(axs), eps):
        _hists(ax, {g: snaps[e][g][key] for g in snaps[e]}, label, f"epoch {e}" + (" (initialisation)" if e == 0 else "") + f"\nAUROC near {_auroc(snaps[e]['known'][key], snaps[e]['near'][key]):.2f}", rng=rng)
    np.atleast_1d(axs)[0].legend(fontsize=7); fig.tight_layout(); return fig

def fig_auroc_vs_epoch(snaps, dist=None, keys=("latent_var", "cond_var", "var_part", "entropy"), names=None):
    names = names or {"latent_var": "latent variance", "cond_var": "conditional part", "var_part": "learned (variational) part", "entropy": "entropy", "ds": "Dempster-Shafer"}
    eps = sorted(snaps); fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, g in zip(axs, ("near", "far")):
        for k in keys: ax.plot(eps, [_auroc(snaps[e]["known"][k], snaps[e][g][k]) for e in eps], "-o", lw=2, label=names.get(k, k))
        if dist is not None: ax.axhline(_auroc(dist["known"], dist[g]), color=INK, ls="--", lw=1.3, label="distance alone")
        ax.axhline(0.5, color=GREY, ls=":"); ax.set_title(f"{SET_LAB[g + '_OOS']}", fontsize=12); ax.set_xlabel("GP training epoch (0 = initialisation)"); ax.set_xticks(eps)
    axs[0].set_ylabel("detection AUROC"); axs[0].legend(fontsize=8); fig.tight_layout(); return fig

def fig_ft_epochs(trace):
    """trace[epoch] = {'near': {'dist': auroc, 'entropy': auroc or nan}, 'far': {...}}; epoch -1 = frozen encoder."""
    keys = sorted(trace, key=int); eps = [int(k) for k in keys]; fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for g, ls in (("near", "-"), ("far", "--")):
        for sc, col, lab in (("dist", GOLD, "distance alone"), ("entropy", INK, "classifier entropy")):
            ax.plot(eps, [trace[k][g][sc] for k in keys], ls, color=col, marker="o", lw=2, label=f"{lab} ({g})")
    ax.set_xticks(eps); ax.set_xticklabels(["frozen" if e == -1 else f"{e + 1}" for e in eps]); ax.set_xlabel("fine-tuning epoch"); ax.set_ylabel("detection AUROC")
    ax.set_title("The distance signal grows with fine-tuning", fontsize=12); ax.legend(fontsize=8); fig.tight_layout(); return fig

# ---------------------------------------------------------------- C2. reliability before / after temperature scaling
def fig_reliability_ts(P_raw, P_ts, y, T=None, name="GP head (frozen embeddings)"):
    from utils import reliability_curve, ece_top
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True)
    for ax, P, ttl in [(axs[0], P_raw, "before temperature scaling"), (axs[1], P_ts, "after temperature scaling")]:
        c, a = reliability_curve(P, y); ax.plot([0, 1], [0, 1], ":", color=INK); ax.plot(c, a, "-o", color=GOLD, lw=2.2)
        ax.set_title(f"{ttl}\nECE = {ece_top(P, y):.3f}", fontsize=12); ax.set_xlabel("confidence"); ax.set_aspect("equal")
    axs[0].set_ylabel("accuracy"); fig.suptitle(name + (f", fitted T = {T:.2f}" if T else ""), fontsize=11, y=1.02); fig.tight_layout(); return fig

# ---------------------------------------------------------------- C3. which score flags which query
def fig_query_heatmap(texts, groups, ranks, columns):
    """texts: list of query strings; groups: list of 'known'/'near'/'far'; ranks: (n, len(columns)) array in 0..1 (percentile of that score among all test queries)."""
    n = len(texts); fig, ax = plt.subplots(figsize=(1.2 * len(columns) + 6.5, 0.3 * n + 1.6))
    im = ax.imshow(ranks, aspect="auto", cmap="YlOrBr", vmin=0, vmax=1)
    ax.set_xticks(range(len(columns))); ax.set_xticklabels(columns, rotation=30, ha="right"); ax.set_yticks(range(n))
    ax.set_yticklabels([textwrap.shorten(t, 60, placeholder="…") for t in texts], fontsize=9)
    for tick, g in zip(ax.get_yticklabels(), groups): tick.set_color(GROUP_COL[g] if g != "near" else "#8A6D00")
    for i in range(1, n):
        if groups[i] != groups[i - 1]: ax.axhline(i - 0.5, color="white", lw=4)
    for s in ax.spines.values(): s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="how novel this score says the query is\n(percentile among all test queries)"); ax.set_title("Which score flags which query", fontsize=12); fig.tight_layout(); return fig


# ---------------------------------------------------------------- results table
SMF = "Softmax+TS (features)"
TABLE_ROWS = [
    ("Frozen MiniLM embeddings", [("Softmax + TS", "frozen", "Softmax+TS"), ("MLP-head ensemble", "frozen", "MLP ensemble"), ("GP", "frozen", GP), ("Deep GP", "frozen", DGP)]),
    ("Fine-tuned, plain encoder", [("Softmax on features", "plain", SMF), ("Own head", "plain", OWN), ("GP", "plain", GP), ("Deep GP", "plain", DGP)]),
    ("Fine-tuned + extra block (control: no normalisation)", [("Own head", "block", OWN), ("GP", "block", GP)]),
    ("Fine-tuned + extra block + spectral norm", [("Softmax on features", "sn", SMF), ("Own head", "sn", OWN), ("GP", "sn", GP), ("Deep GP", "sn", DGP)]),
    ("Ensemble of fine-tuned networks", [("3-encoder deep ensemble (plain encoders)", "plain", ENS)]),
]
SCORE_SECTION = "Other scores on the spectral-norm encoder (not heads: no accuracy, NLL or ECE)"
# 5-draw means: (accuracy, NLL, ECE, near AUROC, far AUROC); entropy unless stated
_S = {("Frozen MiniLM embeddings", "Softmax + TS"): (0.965, 0.125, 0.006, 0.922, 0.966), ("Frozen MiniLM embeddings", "MLP-head ensemble"): (0.965, 0.124, 0.005, 0.925, 0.969),
      ("Frozen MiniLM embeddings", "GP"): (0.948, 0.182, 0.012, 0.912, 0.952), ("Frozen MiniLM embeddings", "Deep GP"): (0.950, 0.182, 0.013, 0.910, 0.952),
      ("Fine-tuned, plain encoder", "Softmax on features"): (0.968, 0.124, 0.006, 0.939, 0.975), ("Fine-tuned, plain encoder", "Own head"): (0.968, 0.122, 0.006, 0.935, 0.977),
      ("Fine-tuned, plain encoder", "GP"): (0.966, 0.144, 0.007, 0.929, 0.971), ("Fine-tuned, plain encoder", "Deep GP"): (0.967, 0.145, 0.008, 0.931, 0.970),
      (TABLE_ROWS[2][0], "Own head"): (0.971, 0.110, 0.006, 0.945, 0.980), (TABLE_ROWS[2][0], "GP"): (0.969, 0.131, 0.007, 0.938, 0.973),
      ("Fine-tuned + extra block + spectral norm", "Softmax on features"): (0.970, 0.117, 0.005, 0.941, 0.975), ("Fine-tuned + extra block + spectral norm", "Own head"): (0.971, 0.112, 0.005, 0.945, 0.979),
      ("Fine-tuned + extra block + spectral norm", "GP"): (0.968, 0.138, 0.005, 0.934, 0.972), ("Fine-tuned + extra block + spectral norm", "Deep GP"): (0.970, 0.139, 0.007, 0.934, 0.972),
      ("Ensemble of fine-tuned networks", "3-encoder deep ensemble (plain encoders)"): (0.972, 0.110, 0.007, 0.943, 0.979),
      (SCORE_SECTION, "Distance alone (5 nearest training queries)"): (np.nan, np.nan, np.nan, 0.952, 0.984),
      (SCORE_SECTION, "GP on raw features + Dempster-Shafer"): (np.nan, np.nan, np.nan, 0.946, 0.980),
      (SCORE_SECTION, "GP on raw features + conditional variance"): (np.nan, np.nan, np.nan, 0.927, 0.979)}
SUMMARY_TABLE = pd.DataFrame([dict(section=k[0], label=k[1], acc=v[0], NLL=v[1], ECE=v[2], near=v[3], far=v[4]) for k, v in _S.items()])

def results_table(allr, conf=None, dist_auc=None):
    """Same layout as SUMMARY_TABLE, computed from the result CSVs (means over draws). conf = results_confirm.csv; dist_auc = (near, far) AUROC of the 5-NN distance."""
    rows = []
    for sec, items in TABLE_ROWS:
        for lab, enc, head in items:
            g = lambda st: allr[(allr.encoder == enc) & (allr["head"] == head) & (allr.set == st)]
            i = g("id"); rows.append(dict(section=sec, label=lab, acc=i["acc"].mean(), NLL=i["NLL"].mean(), ECE=i["ECE"].mean(), near=g("near_OOS")[M_ENT].mean(), far=g("far_OOS")[M_ENT].mean()))
    if conf is not None:
        m = lambda sc, st: float(conf[(conf.config == RAW_CFG) & (conf.score == sc) & (conf.set == st)]["value"].mean())
        if dist_auc is not None: rows.append(dict(section=SCORE_SECTION, label="Distance alone (5 nearest training queries)", acc=np.nan, NLL=np.nan, ECE=np.nan, near=dist_auc[0], far=dist_auc[1]))
        for lab, sc in (("GP on raw features + Dempster-Shafer", "Dempster-Shafer"), ("GP on raw features + conditional variance", "conditional variance")):
            rows.append(dict(section=SCORE_SECTION, label=lab, acc=np.nan, NLL=np.nan, ECE=np.nan, near=m(sc, "near_OOS"), far=m(sc, "far_OOS")))
    return pd.DataFrame(rows)

def compare_tables(a, b, tol=0.0015):
    """Rows of a and b (merged on section and label) whose numbers differ by more than tol (rounding to 3 decimals is about 0.0005)."""
    m = a.merge(b, on=["section", "label"], suffixes=("", "_ref"), how="inner"); bad = []
    for c in ("acc", "NLL", "ECE", "near", "far"):
        d = (m[c] - m[c + "_ref"]).abs(); bad += [(r.section, r.label, c, round(float(r[c]), 4), float(r[c + "_ref"])) for _, r in m[d > tol].iterrows()]
    return len(m), bad

def fig_results_table(tbl):
    cols = [("acc", "Accuracy ↑", 0.55), ("NLL", "NLL ↓", 0.645), ("ECE", "ECE ↓", 0.73), ("near", "Near-OOS\nAUROC ↑", 0.84), ("far", "Far-OOS\nAUROC ↑", 0.945)]
    secs = list(dict.fromkeys(tbl.section)); n = len(tbl) + len(secs); rh = 0.36; fig, ax = plt.subplots(figsize=(12.5, rh * (n + 3.2))); ax.set_xlim(0, 1); ax.set_ylim(0, n + 3.2); ax.axis("off")
    y = n + 2.6; ax.text(0.005, y, "Method", fontweight="bold", fontsize=12, va="center")
    for c, h, x in cols: ax.text(x, y, h, fontweight="bold", fontsize=11.5, ha="center", va="center")
    ax.plot([0, 1], [y - 0.6, y - 0.6], color=INK, lw=1.4); y -= 1.0
    for sec in secs:
        sub = tbl[tbl.section == sec]; ax.add_patch(Rectangle((0, y - 0.45), 1, 0.9, fc=GOLD_L, ec="none")); ax.text(0.005, y, sec, fontweight="bold", fontsize=11, va="center"); y -= 1.0
        is_score = sec == SCORE_SECTION
        best = {c: (sub[c].max() if c in ("near", "far") else None) for c, _, _ in cols}
        for _, r in sub.iterrows():
            ax.text(0.02, y, r.label, fontsize=11, va="center")
            for c, _, x in cols:
                v = r[c]; txt = "–" if pd.isna(v) else f"{v:.3f}"; bold = (c in ("near", "far") and not is_score and not pd.isna(v) and v >= best[c] - 1e-9)
                ax.text(x, y, txt, ha="center", va="center", fontsize=11, fontweight="bold" if bold else "normal", color=INK if not pd.isna(v) else GREY)
            y -= 1.0
    ax.plot([0, 1], [y + 0.55, y + 0.55], color=INK, lw=1.0)
    ax.text(0.005, y - 0.15, "Means over 5 random draws (30% of intents hidden per draw). Accuracy, NLL, ECE on known test queries; AUROC uses predictive entropy unless stated.\n"
            "Every head is temperature-scaled on validation queries of the kept intents. Bold = best in its group. Differences of about 0.005 AUROC or less are within the spread.\n"
            "The GP's latent-logit variance, used as a score, is below chance (AUROC 0.12 to 0.49) and is not shown.", fontsize=8.8, va="top", color="#444444")
    return fig

# ---------------------------------------------------------------- formulas (three appendix sheets, 6 formulas each)
def _formula_sheet(title, items, fig_h=7.4):
    """Name on the left, formula in the middle, a short note under the formula (so tall sums never touch the labels)."""
    fig, ax = plt.subplots(figsize=(12.5, fig_h)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.text(0.0, 0.99, title, fontsize=17, fontweight="bold", va="top")
    n = len(items); step = 0.88 / n
    for i, (name, tex, note) in enumerate(items):
        y = 0.88 - i * step - step / 2; ax.add_patch(Rectangle((0, y - step * 0.42), 0.004, step * 0.84, fc=GOLD, ec="none"))
        ax.text(0.015, y, textwrap.fill(name, 30), fontsize=12.5, fontweight="bold", va="center")
        ax.text(0.31, y + step * 0.06, tex, fontsize=15, va="center")
        if note: ax.text(0.31, y - step * 0.36, note, fontsize=10.5, va="center", color="#555555")
    return fig

def fig_formulas_metrics():
    return _formula_sheet("1 / 3   How we measure calibration and out-of-scope detection", [
        ("Temperature scaling", r"$p=\mathrm{softmax}(z/T),\quad T=\arg\min_T\ \mathrm{NLL}_{\mathrm{validation}}$", "the same fit for every method"),
        ("Predictive entropy (the out-of-scope score)", r"$H(p)=-\sum_{k=1}^{K}p_k\,\log p_k$", "higher = more out-of-scope"),
        ("Negative log-likelihood", r"$\mathrm{NLL}=-\frac{1}{N}\sum_{i=1}^{N}\log p(y_i\mid x_i)$", ""),
        ("Expected calibration error", r"$\mathrm{ECE}=\sum_{b=1}^{15}\frac{n_b}{N}\,\left|\,\mathrm{acc}_b-\mathrm{conf}_b\,\right|$", "15 equal-mass bins; conf = max probability"),
        ("Detection AUROC", r"$\mathrm{AUROC}=P\,(\,s(x_{\mathrm{OOS}})>s(x_{\mathrm{known}})\,)$", "0.5 = chance; below 0.5 = backwards"),
        ("FPR at 95% of known queries accepted", r"$\mathrm{FPR95}=\frac{\#\{x_{\mathrm{OOS}}:\ s(x)\leq s_{95}\}}{\#\{x_{\mathrm{OOS}}\}}$", "$s_{95}$ = 95th percentile of the known scores")])

def fig_formulas_heads():
    return _formula_sheet("2 / 3   The Gaussian-process heads", [
        ("Matérn-5/2 kernel", r"$k(x,x')=\sigma^2\left(1+\sqrt{5}\,r+\frac{5}{3}r^2\right)e^{-\sqrt{5}\,r},\quad r=\Vert (x-x')/\ell\Vert$", "one lengthscale per dimension"),
        ("Sparse variational GP head", r"$f_k\sim\mathcal{GP}(0,k),\quad q(u_k)=\mathcal{N}(m_k,S_k)$ at $M=200$ inducing points $Z$", "one GP per class k"),
        ("Predictive mean", r"$\mu_k(x)=k_{xZ}K_{ZZ}^{-1}m_k$", ""),
        ("Predictive variance = conditional + variational", r"$\sigma_k^2(x)=\left[k(x,x)-k_{xZ}K_{ZZ}^{-1}k_{Zx}\right]+\left[k_{xZ}K_{ZZ}^{-1}S_kK_{ZZ}^{-1}k_{Zx}\right]$", "1st bracket: conditional; 2nd: variational"),
        ("Training objective", r"$\mathrm{ELBO}=\sum_i\mathbb{E}_{q}\left[\log\,\mathrm{softmax}(f(x_i))_{y_i}\right]-\mathrm{KL}\,(q(u)\,\Vert\,p(u))$", "Monte Carlo: 3 samples train, 30 predict"),
        ("Deep GP (2 layers)", r"$h=x+g(x),\ g\sim\mathcal{GP}\quad\rightarrow\quad f=\mathcal{GP}(h)$", "identity mean in layer 1; sampled layer by layer")])

def fig_formulas_scores():
    return _formula_sheet("3 / 3   Scores, the extra block and the ensemble", [
        ("Extra block (plain) and spectral normalisation (sn)", r"$h=x+0.9\cdot\mathrm{ReLU}(Wx)\qquad \mathrm{sn}:\ W\leftarrow W/\sigma_{\max}(W)$", "non-identity part has Lipschitz constant < 1"),
        ("Dempster-Shafer score", r"$u(x)=\frac{K}{K+\sum_{k=1}^{K}\exp\,\mu_k(x)}$", "the score SNGP uses for distance-aware models"),
        ("Latent-variance score", r"$v(x)=\frac{1}{K}\sum_{k=1}^{K}\sigma_k^2(x)$", "mean over classes of the predictive variance"),
        ("Conditional-variance score", r"$c(x)=k(x,x)-k_{xZ}K_{ZZ}^{-1}k_{Zx}$", "small near the inducing points, large far from them"),
        ("Distance score", r"$d(x)=\frac{1}{5}\sum_{j=1}^{5}\Vert\,\phi(x)-\phi(x_{(j)})\,\Vert$", "5 nearest training queries; features normalised"),
        ("Deep ensemble", r"$p(y\mid x)=\frac{1}{3}\sum_{m=1}^{3}\mathrm{softmax}(z_m(x))$", "3 independently fine-tuned encoders; then temperature-scaled")])

def fig_formulas_models():           # kept for compatibility
    return fig_formulas_heads()