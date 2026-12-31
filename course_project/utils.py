import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

EPS = 1e-12

# ---------------- basic quantities ----------------
def entropy(P): return -(P * np.log(P + EPS)).sum(1)
def mutual_info(Pm):                       # Pm: (members, N, K); epistemic part of ensemble uncertainty
    return entropy(Pm.mean(0)) - np.mean([entropy(p) for p in Pm], 0)

def nll(P, y): return float(-np.log(P[np.arange(len(y)), y] + EPS).mean())

def ece_top(P, y, bins=15):                # equal-mass bins, top-label calibration
    conf = P.max(1); corr = (P.argmax(1) == y).astype(float)
    o = np.argsort(conf); conf, corr = conf[o], corr[o]
    return float(sum(len(c) / len(conf) * abs(conf[c].mean() - corr[c].mean())
                     for c in np.array_split(np.arange(len(conf)), bins)))

def risk_coverage(conf, correct):
    o = np.argsort(-conf); err = 1.0 - correct[o]; n = np.arange(1, len(conf) + 1)
    return n / len(conf), np.cumsum(err) / n

def aurc(conf, correct): return float(risk_coverage(conf, correct)[1].mean())
def acc_at_cov(conf, correct, cov):
    k = max(1, int(round(cov * len(conf)))); return float(correct[np.argsort(-conf)[:k]].mean())

def detection(unc_id, unc_ood):            # higher uncertainty = more OOD; OOD is the positive class
    y = np.r_[np.zeros(len(unc_id)), np.ones(len(unc_ood))]; s = np.r_[unc_id, unc_ood]
    thr = np.percentile(unc_id, 95)        # accept 95% of ID examples
    return dict(AUROC=float(roc_auc_score(y, s)), FPR95=float(np.mean(unc_ood <= thr)))

def paired_bootstrap(metric, p_a, p_b, y, n_boot=500, seed=0):
    rng = np.random.default_rng(seed); d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        d.append(metric(p_a[i], y[i]) - metric(p_b[i], y[i]))
    d = np.array(d); return round(d.mean(), 4), round(np.percentile(d, 2.5), 4), round(np.percentile(d, 97.5), 4)

# ---------------- heads (labels must be 0..K-1) ----------------
class SoftmaxHead:
    def __init__(self, C=10.0): self.C = C
    def fit(self, X, y, Xval=None, yval=None):
        self.m = LogisticRegression(C=self.C, max_iter=2000).fit(X, y); self.T = 1.0
        if Xval is not None:                                   # temperature scaling on validation data
            Z = self._z(Xval)
            self.T = minimize_scalar(lambda T: -np.log(softmax(Z / T, 1)[np.arange(len(yval)), yval] + EPS).mean(),
                                     bounds=(0.05, 20), method="bounded").x
        return self
    def _z(self, X):
        Z = self.m.decision_function(X); return np.c_[-Z, Z] if Z.ndim == 1 else Z
    def predict(self, X): return dict(probs=softmax(self._z(X) / self.T, 1), epi=None)

class MLPEnsemble:
    def __init__(self, n_members=5, hidden=(256,), alpha=1e-4, max_iter=60, seed=0):
        self.n, self.hidden, self.alpha, self.max_iter, self.seed = n_members, hidden, alpha, max_iter, seed
    def fit(self, X, y, Xval=None, yval=None):
        self.ms = [MLPClassifier(self.hidden, alpha=self.alpha, max_iter=self.max_iter,
                                 random_state=self.seed + i).fit(X, y) for i in range(self.n)]
        return self
    def predict(self, X):
        Pm = np.stack([m.predict_proba(X) for m in self.ms])
        return dict(probs=Pm.mean(0), epi=mutual_info(Pm) if self.n > 1 else None)

class RFFGPHead:
    """Approximate GP head: random Fourier features of an RBF kernel + logistic regression for the mean,
    and the Bayesian-linear-model posterior variance as a distance-aware (epistemic) score.
    A simplified, SNGP-flavoured head, NOT the published SNGP (no spectral norm, no end-to-end training)."""
    def __init__(self, D=1024, ell=None, C=10.0, noise=0.1, seed=0): self.D, self.ell, self.C, self.noise, self.seed = D, ell, C, noise, seed
    def _phi(self, X): return np.sqrt(2.0 / self.D) * np.cos(X @ self.W + self.b)
    def fit(self, X, y, Xval=None, yval=None):
        rng = np.random.default_rng(self.seed); n, d = X.shape
        if self.ell is None:                                    # median heuristic
            Xs = X[rng.choice(n, min(n, 500), replace=False)]
            dd = np.sqrt(((Xs[:, None] - Xs[None]) ** 2).sum(-1)); self.ell_ = float(np.median(dd[dd > 0]))
        else: self.ell_ = self.ell
        self.W = rng.standard_normal((d, self.D)) / self.ell_; self.b = rng.uniform(0, 2 * np.pi, self.D)
        Phi = self._phi(X)
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(Phi, y); self.T = 1.0
        self.Ainv = np.linalg.inv(np.eye(self.D) + Phi.T @ Phi / self.noise)
        if Xval is not None:
            Z = self._z(self._phi(Xval))
            self.T = minimize_scalar(lambda T: -np.log(softmax(Z / T, 1)[np.arange(len(yval)), yval] + EPS).mean(),
                                     bounds=(0.05, 20), method="bounded").x
        return self
    def _z(self, Phi):
        Z = self.m.decision_function(Phi); return np.c_[-Z, Z] if Z.ndim == 1 else Z
    def predict(self, X):
        Phi = self._phi(X)
        # epi = posterior variance of the function: small near training data, close to the prior (about 1) far away
        return dict(probs=softmax(self._z(Phi) / self.T, 1), epi=np.einsum("ij,jk,ik->i", Phi, self.Ainv, Phi))

# ---------------- evaluation ----------------
def evaluate_heads(heads, Xtr, ytr, Xval, yval, Xid, yid, ood=None):
    """ood: {name: (X, y_or_None)}. Returns (wide table, store of raw outputs)."""
    store, rows = {}, []
    for name, h in heads.items():
        h.fit(Xtr, ytr, Xval, yval); o_id = h.predict(Xid); store[name] = {"id": o_id}
        P = o_id["probs"]; corr = (P.argmax(1) == yid).astype(float); conf = P.max(1)
        rows.append(dict(head=name, set="id", acc=corr.mean(), NLL=nll(P, yid), ECE=ece_top(P, yid),
                         AURC=aurc(conf, corr), acc_at_90cov=acc_at_cov(conf, corr, 0.9)))
        for oname, (Xo, yo) in (ood or {}).items():
            o_o = h.predict(Xo); store[name][oname] = o_o; Po = o_o["probs"]
            row = dict(head=name, set=oname)
            if yo is not None:
                co = (Po.argmax(1) == yo).astype(float)
                row.update(acc=co.mean(), NLL=nll(Po, yo), ECE=ece_top(Po, yo), AURC=aurc(Po.max(1), co),
                           acc_at_90cov=acc_at_cov(Po.max(1), co, 0.9))
            scores = {"1-MSP": (1 - P.max(1), 1 - Po.max(1)), "entropy": (entropy(P), entropy(Po))}
            if o_id["epi"] is not None: scores["epistemic"] = (o_id["epi"], o_o["epi"])
            for sn, (a, b) in scores.items():
                d = detection(a, b); row[f"AUROC[{sn}]"] = d["AUROC"]; row[f"FPR95[{sn}]"] = d["FPR95"]
            rows.append(row)
    return pd.DataFrame(rows), store

# ---------------- figures ----------------
def _labeled(ys, sets): return [s for s in sets if ys.get(s) is not None]

def reliability_curve(P, y, bins=10):
    conf = P.max(1); corr = (P.argmax(1) == y).astype(float)
    idx = np.array_split(np.argsort(conf), bins)
    return np.array([conf[i].mean() for i in idx]), np.array([corr[i].mean() for i in idx])

def fig_reliability(store, ys, sets):
    lab = _labeled(ys, sets); fig, axs = plt.subplots(1, len(lab), figsize=(4.6 * len(lab), 4), squeeze=False)
    for ax, s in zip(axs[0], lab):
        ax.plot([0, 1], [0, 1], "k:")
        for h in store:
            c, a = reliability_curve(store[h][s]["probs"], ys[s]); ax.plot(c, a, marker="o", label=h)
        ax.set_title(f"Reliability: {s}"); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    axs[0][0].legend(fontsize=8); fig.tight_layout(); return fig

def fig_risk_coverage(store, ys, sets):
    lab = _labeled(ys, sets); fig, axs = plt.subplots(1, len(lab), figsize=(4.6 * len(lab), 4), squeeze=False)
    for ax, s in zip(axs[0], lab):
        for h in store:
            P = store[h][s]["probs"]; cov, risk = risk_coverage(P.max(1), (P.argmax(1) == ys[s]).astype(float))
            ax.plot(cov, risk, label=f"{h} (AURC {risk.mean():.3f})")
        ax.set_title(f"Risk-coverage: {s}"); ax.set_xlabel("coverage (fraction kept)"); ax.set_ylabel("error among kept")
        ax.legend(fontsize=7)
    fig.tight_layout(); return fig

def fig_hist(store, sets, score="entropy"):
    heads = list(store); fig, axs = plt.subplots(1, len(heads), figsize=(4.2 * len(heads), 3.6), squeeze=False)
    for ax, h in zip(axs[0], heads):
        for s in sets:
            o = store[h][s]; v = entropy(o["probs"]) if score == "entropy" else o["epi"]
            if v is not None: ax.hist(np.log10(np.asarray(v) + 1e-8), bins=40, alpha=0.5, density=True, label=s)
        ax.set_title(f"{h}: {score}"); ax.set_xlabel(f"log10 {score} (higher = less sure)")
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
    fig.tight_layout(); return fig

def fig_distance(store, Xs, ys, Xtr, k=5, nbins=8):
    """Confidence vs distance to the training data. Solid/dashed lines use LABELLED sets only, so confidence and
    accuracy are computed on the same points. The dotted grey line adds the unlabelled sets (e.g. out-of-scope)."""
    nn = NearestNeighbors(n_neighbors=k).fit(Xtr); sets = list(Xs)
    dist = {s: nn.kneighbors(Xs[s])[0].mean(1) for s in sets}
    edges = np.quantile(np.concatenate(list(dist.values())), np.linspace(0, 1, nbins + 1))[1:-1]
    lab = _labeled(ys, sets); heads = list(store)
    fig, axs = plt.subplots(1, len(heads), figsize=(4.2 * len(heads), 3.6), squeeze=False)
    def binned(d, v):
        b = np.digitize(d, edges); xs, m = [], []
        for i in range(nbins):
            if (b == i).any(): xs.append(d[b == i].mean()); m.append(v[b == i].mean())
        return xs, m
    for ax, h in zip(axs[0], heads):
        d_all = np.concatenate([dist[s] for s in sets]); c_all = np.concatenate([store[h][s]["probs"].max(1) for s in sets])
        ax.plot(*binned(d_all, c_all), ":", color="gray", marker="^", label="confidence (all points)")
        if lab:
            d_l = np.concatenate([dist[s] for s in lab])
            c_l = np.concatenate([store[h][s]["probs"].max(1) for s in lab])
            a_l = np.concatenate([(store[h][s]["probs"].argmax(1) == ys[s]) for s in lab]).astype(float)
            ax.plot(*binned(d_l, c_l), marker="o", label="confidence (labelled only)")
            ax.plot(*binned(d_l, a_l), "k--", marker="s", label="accuracy (labelled only)")
        ax.set_title(h); ax.set_xlabel(f"distance to {k} nearest training points"); ax.set_ylim(0, 1.02)
    axs[0][0].legend(fontsize=7); fig.tight_layout(); return fig


# ---------------- nearest-neighbour distance baseline for OOS detection ----------------
def knn_rows(Xtr, Xid, ood, ks=(5, 20)):
    """Score = mean distance to the k nearest TRAINING points (higher = more out-of-scope).
    ood: {name: (X, y_or_None)}. Returns rows in the same layout as evaluate_heads."""
    nn_ = NearestNeighbors(n_neighbors=max(ks)).fit(Xtr)
    d_id = nn_.kneighbors(Xid)[0]
    d_ood = {n: nn_.kneighbors(X)[0] for n, (X, _) in ood.items()}
    rows = []
    for k in ks:
        for n, d in d_ood.items():
            det = detection(d_id[:, :k].mean(1), d[:, :k].mean(1))
            rows.append({"head": f"kNN distance (k={k})", "set": n, "AUROC[knn]": det["AUROC"], "FPR95[knn]": det["FPR95"]})
    return pd.DataFrame(rows)


# ---------------- baseline that uses a network's OWN softmax head (logits) ----------------
def own_head_rows(Lval, yval, Lid, yid, ood_logits, name="Softmax+TS (own head)"):
    """Temperature scaling fitted on validation logits; rows in the same layout as evaluate_heads.
    ood_logits: {name: logits array}."""
    T = minimize_scalar(lambda T: -np.log(softmax(Lval / T, 1)[np.arange(len(yval)), yval] + EPS).mean(),
                        bounds=(0.05, 20), method="bounded").x
    P = softmax(Lid / T, 1); corr = (P.argmax(1) == yid).astype(float); conf = P.max(1)
    rows = [dict(head=name, set="id", acc=corr.mean(), NLL=nll(P, yid), ECE=ece_top(P, yid),
                 AURC=aurc(conf, corr), acc_at_90cov=acc_at_cov(conf, corr, 0.9))]
    for n, Lo in ood_logits.items():
        Po = softmax(Lo / T, 1); row = dict(head=name, set=n)
        for sn, (a, b) in {"1-MSP": (1 - conf, 1 - Po.max(1)), "entropy": (entropy(P), entropy(Po))}.items():
            d = detection(a, b); row[f"AUROC[{sn}]"] = d["AUROC"]; row[f"FPR95[{sn}]"] = d["FPR95"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------- deep ensemble of several fine-tuned networks (from their logits) ----------------
def ensemble_rows(mem, yval, yid, name="Deep ensemble+TS"):
    """mem: {'val','id','near','far'} -> list (one entry per ensemble member) of logits arrays.
    The ensemble predicts the mean of the members' softmax probabilities; a temperature is then fitted on the
    validation set and applied to that mean distribution (the same treatment the GP heads get).
    'epistemic' is the mutual information between the class and the member (disagreement), from the unscaled members."""
    def mean_probs(key): return np.mean([softmax(L, 1) for L in mem[key]], axis=0)
    def scaled(P, T): return softmax(np.log(P + EPS) / T, 1)
    Pval = mean_probs("val")
    T = minimize_scalar(lambda T: -np.log(scaled(Pval, T)[np.arange(len(yval)), yval] + EPS).mean(),
                        bounds=(0.05, 20), method="bounded").x
    P = scaled(mean_probs("id"), T); corr = (P.argmax(1) == yid).astype(float); conf = P.max(1)
    mi_id = mutual_info(np.stack([softmax(L, 1) for L in mem["id"]]))
    rows = [dict(head=name, set="id", acc=corr.mean(), NLL=nll(P, yid), ECE=ece_top(P, yid),
                 AURC=aurc(conf, corr), acc_at_90cov=acc_at_cov(conf, corr, 0.9))]
    for n in ["near", "far"]:
        Po = scaled(mean_probs(n), T); row = dict(head=name, set=n + "_OOS")
        mi_o = mutual_info(np.stack([softmax(L, 1) for L in mem[n]]))
        for sn, (a, b) in {"1-MSP": (1 - conf, 1 - Po.max(1)), "entropy": (entropy(P), entropy(Po)), "epistemic": (mi_id, mi_o)}.items():
            d = detection(a, b); row[f"AUROC[{sn}]"] = d["AUROC"]; row[f"FPR95[{sn}]"] = d["FPR95"]
        rows.append(row)
    return pd.DataFrame(rows)