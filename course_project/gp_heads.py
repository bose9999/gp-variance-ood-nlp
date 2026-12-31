"""Sparse variational GP and deep GP classification heads on frozen embeddings (PyTorch).

GPHead: one layer (optionally a sum of kernels). DeepGPHead: two layers.
Shared inducing points, diagonal whitened q, softmax likelihood estimated by Monte Carlo.
fit(X, y, Xval, yval); predict(X) -> dict(probs, epi), where epi is the mutual information."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import pdist
from scipy.special import softmax

DT = torch.float64
JIT = 1e-6

def _inv_softplus(x): return float(np.log(np.expm1(x)))

class Kernel(nn.Module):
    """ARD kernel: 'rbf', 'matern52', or a sum such as 'rbf+matern52'."""
    def __init__(self, d, kind="matern52", ell0=1.0, var0=1.0):
        super().__init__()
        self.parts = kind.split("+"); n = len(self.parts)
        for p in self.parts: assert p in ("rbf", "matern52"), f"unknown kernel {p}"
        self.log_ell = nn.ParameterList([nn.Parameter(torch.full((d,), float(np.log(ell0)), dtype=DT)) for _ in range(n)])
        self.log_var = nn.ParameterList([nn.Parameter(torch.full((), float(np.log(var0 / n)), dtype=DT)) for _ in range(n)])
    def forward(self, A, B):
        K = 0.0
        for p, le, lv in zip(self.parts, self.log_ell, self.log_var):
            ell = le.exp(); a, b = A / ell, B / ell
            r2 = ((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2.0 * a @ b.T).clamp_min(1e-12)
            if p == "rbf":
                k = torch.exp(-0.5 * r2)
            else:
                r = torch.sqrt(r2); s5 = 5.0 ** 0.5
                k = (1.0 + s5 * r + (5.0 / 3.0) * r2) * torch.exp(-s5 * r)
            K = K + lv.exp() * k
        return K
    def kdiag(self): return sum(lv.exp() for lv in self.log_var)

class GPLayer(nn.Module):
    def __init__(self, Z0, d_out, kind, mean_proj=None, qsd0=1.0, var0=1.0, ell0=None):
        super().__init__()
        M, d_in = Z0.shape; self.M, self.d_out = M, d_out
        self.Z = nn.Parameter(torch.as_tensor(Z0, dtype=DT).clone())
        self.kern = Kernel(d_in, kind, ell0=float(np.sqrt(d_in)) if ell0 is None else float(ell0), var0=var0)
        self.q_mu = nn.Parameter(torch.zeros(d_out, M, dtype=DT))
        self.q_raw = nn.Parameter(torch.full((d_out, M), _inv_softplus(qsd0), dtype=DT))
        W = torch.zeros(d_in, d_out, dtype=DT) if mean_proj is None else torch.as_tensor(mean_proj, dtype=DT)
        self.register_buffer("W", W)                       # mean function x @ W (identity skip for hidden layers)
    def moments(self, x):
        Kzz = self.kern(self.Z, self.Z) + JIT * torch.eye(self.M, dtype=DT)
        Lzz = torch.linalg.cholesky(Kzz)
        A = torch.linalg.solve_triangular(Lzz, self.kern(self.Z, x), upper=False)          # (M,B)
        s2 = F.softplus(self.q_raw) ** 2                                                    # (K,M)
        mean = A.T @ self.q_mu.T + x @ self.W                                               # (B,K)
        var = self.kern.kdiag() - (A ** 2).sum(0)[:, None] + (A ** 2).T @ s2.T              # (B,K)
        return mean, var.clamp_min(1e-9)
    def cond_var(self, x):
        """k(x,x) minus what the inducing points explain: small near the inducing points, large far from them.
        This is the part of the predictive variance that does not depend on the learned variational posterior."""
        Kzz = self.kern(self.Z, self.Z) + JIT * torch.eye(self.M, dtype=DT)
        A = torch.linalg.solve_triangular(torch.linalg.cholesky(Kzz), self.kern(self.Z, x), upper=False)
        return (self.kern.kdiag() - (A ** 2).sum(0)).clamp_min(0.0)
    def forward(self, x, sample=True):
        mean, var = self.moments(x)
        return mean + var.sqrt() * torch.randn_like(mean) if sample else mean
    def kl(self):
        s2 = F.softplus(self.q_raw) ** 2
        return 0.5 * (s2 + self.q_mu ** 2 - 1.0 - torch.log(s2 + 1e-12)).sum()

class DeepGPHead:
    def __init__(self, n_layers=2, kind="matern52", n_pca=64, hidden=32, M=200, epochs=40, bs=256, lr=0.01,
                 S_train=3, S_pred=30, last_var0=4.0, seed=0, verbose=False, post_ts=True, whiten=True, ell0=None,
                 callback=None, cb_epochs=(0, 5, 20, 40)):
        self.n_layers, self.kind, self.n_pca, self.hidden, self.M = n_layers, kind, n_pca, hidden, M
        self.epochs, self.bs, self.lr, self.S_train, self.S_pred = epochs, bs, lr, S_train, S_pred
        self.last_var0, self.seed, self.verbose, self.post_ts = last_var0, seed, verbose, post_ts
        self.callback, self.cb_epochs = callback, set(cb_epochs)   # callback(head, epoch) is called at the listed epochs (0 = initialisation, before training)
        self.whiten, self.ell0 = whiten, ell0         # whiten: PCA whitening on/off; ell0: None (sqrt of input dim), a number, or 'median'
    def _prep(self, X):
        Z = np.asarray(X, dtype=np.float64) if self.pca is None else self.pca.transform(X)
        return torch.as_tensor(Z, dtype=DT)
    def fit(self, X, y, Xval=None, yval=None):
        torch.manual_seed(self.seed)
        K = int(np.max(y)) + 1; N = len(X)
        if self.n_pca is None:                                 # no PCA: the kernel works directly on the features
            self.pca = None; Zin = np.asarray(X, dtype=np.float64)
        else:
            self.pca = PCA(min(self.n_pca, X.shape[1]), whiten=self.whiten, random_state=self.seed).fit(X); Zin = self.pca.transform(X)
        hid = min(self.hidden, Zin.shape[1]); M = min(self.M, N)
        layers, cur = [], Zin
        for i in range(self.n_layers):
            last = i == self.n_layers - 1
            d_in = cur.shape[1]; d_out = K if last else hid
            Z0 = KMeans(n_clusters=M, n_init=1, random_state=self.seed).fit(cur).cluster_centers_
            proj = None if last else np.eye(d_in, d_out)
            e0 = None if self.ell0 is None else (float(np.median(pdist(Z0))) if self.ell0 == "median" else float(self.ell0))
            layers.append(GPLayer(Z0, d_out, self.kind, mean_proj=proj, qsd0=1.0 if last else 0.1,
                                  var0=self.last_var0 if last else 1.0, ell0=e0))
            if not last: cur = cur @ proj
        self.layers = nn.ModuleList(layers)
        Xt, yt = torch.as_tensor(Zin, dtype=DT), torch.as_tensor(np.asarray(y), dtype=torch.long)
        opt = torch.optim.Adam(self.layers.parameters(), lr=self.lr); self.history_ = []
        if self.callback is not None and 0 in self.cb_epochs: self.callback(self, 0)          # snapshot at initialisation
        for ep in range(self.epochs):
            perm = torch.randperm(N); tot = 0.0
            for i in range(0, N, self.bs):
                idx = perm[i:i + self.bs]; xb, yb = Xt[idx], yt[idx]; ll = 0.0
                for _ in range(self.S_train):
                    h = xb
                    for layer in self.layers: h = layer(h, sample=True)
                    ll = ll + F.log_softmax(h, dim=-1).gather(1, yb[:, None]).sum()
                ll = ll / self.S_train * (N / len(idx))                       # unbiased estimate of the full-data term
                kl = sum(layer.kl() for layer in self.layers)
                loss = -(ll - kl) / N                                         # negative ELBO per data point
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
            self.history_.append(tot / N)
            if self.callback is not None and (ep + 1) in self.cb_epochs: self.callback(self, ep + 1)   # snapshot after epoch ep+1
            if self.verbose and (ep % 5 == 0 or ep == self.epochs - 1): print(f"  epoch {ep}: -ELBO/N = {self.history_[-1]:.4f}")
        self.T_ = 1.0                                         # temperature fitted on validation data (like Softmax+TS)
        if self.post_ts and Xval is not None and yval is not None:
            P = self._predict_raw(Xval)["probs"]; yv = np.asarray(yval)
            def _nll(T):
                Q = softmax(np.log(P + 1e-12) / T, axis=1)
                return -np.log(Q[np.arange(len(yv)), yv] + 1e-12).mean()
            self.T_ = float(minimize_scalar(_nll, bounds=(0.05, 20), method="bounded").x)
        return self
    @torch.no_grad()
    def _predict_raw(self, X, chunk=1024):
        Xz = self._prep(X); probs, epi = [], []
        H = lambda p: -(p * torch.log(p + 1e-12)).sum(-1)
        for i in range(0, len(Xz), chunk):
            xb = Xz[i:i + chunk]; Ps = []
            for _ in range(self.S_pred):
                h = xb
                for layer in self.layers: h = layer(h, sample=True)
                Ps.append(torch.softmax(h, -1))
            Ps = torch.stack(Ps); mean = Ps.mean(0)
            probs.append(mean.numpy()); epi.append((H(mean) - H(Ps).mean(0)).numpy())
        return dict(probs=np.concatenate(probs), epi=np.concatenate(epi))
    def predict(self, X):
        out = self._predict_raw(X)
        if getattr(self, "T_", 1.0) != 1.0:
            out["probs"] = softmax(np.log(out["probs"] + 1e-12) / self.T_, axis=1)
        return out
    @torch.no_grad()
    def extra_scores(self, X, chunk=1024):
        """1-layer heads only; higher means more uncertain.
        latent_var: predictive variance of the logits. ds: Dempster-Shafer. neg_max_logit. cond_var: conditional part."""
        if self.n_layers != 1: return None
        Xz = self._prep(X); lv, ds, nm, cv = [], [], [], []
        for i in range(0, len(Xz), chunk):
            mean, var = self.layers[0].moments(Xz[i:i + chunk]); K = mean.shape[1]
            lse = torch.logsumexp(mean, dim=1)
            cv.append(self.layers[0].cond_var(Xz[i:i + chunk]).numpy())
            lv.append(var.mean(1).numpy()); ds.append(torch.sigmoid(float(np.log(K)) - lse).numpy()); nm.append((-mean.max(1).values).numpy())
        return dict(latent_var=np.concatenate(lv), ds=np.concatenate(ds), neg_max_logit=np.concatenate(nm), cond_var=np.concatenate(cv))
    @torch.no_grad()
    def hidden_layer_report(self, X):
        """How much does the hidden GP layer add on top of its identity skip path? (about 0 means it is not being used)"""
        if self.n_layers < 2: return None
        layer = self.layers[0]; x = self._prep(X); mean, var = layer.moments(x); skip = x @ layer.W
        return dict(gp_contribution_rel=float((mean - skip).norm() / skip.norm()),
                    hidden_sd_mean=float(var.sqrt().mean()), kernel_ell_mean=float(layer.kern.log_ell[0].exp().mean()))

class GPHead(DeepGPHead):
    def __init__(self, kind="matern52", **kw): super().__init__(n_layers=1, kind=kind, **kw)

def smoke_test(seed=0):
    """Tiny end-to-end check (seconds): fits GP and DGP heads on synthetic blobs and prints sanity numbers."""
    rng = np.random.default_rng(seed); K, D, n = 5, 20, 1500
    cent = rng.standard_normal((K, D)) * 2.0
    y = rng.integers(0, K, n); X = cent[y] + rng.standard_normal((n, D))
    yt = rng.integers(0, K, 400); Xt = cent[yt] + rng.standard_normal((400, D)); Xfar = rng.standard_normal((400, D)) * 6
    for name, h in [("GP (matern52)", GPHead("matern52", n_pca=10, M=30, epochs=8)),
                    ("GP (rbf+matern52)", GPHead("rbf+matern52", n_pca=10, M=30, epochs=8)),
                    ("DGP (2 layers)", DeepGPHead(2, "matern52", n_pca=10, hidden=6, M=30, epochs=8))]:
        h.fit(X, y); o = h.predict(Xt); f = h.predict(Xfar)
        print(f"{name:18s} acc={np.mean(o['probs'].argmax(1) == yt):.3f}  rows sum to 1: {np.allclose(o['probs'].sum(1), 1)}  "
              f"mean epi in-dist={o['epi'].mean():.3f} far={f['epi'].mean():.3f}  final -ELBO/N={h.history_[-1]:.3f}")
    print("Expected: accuracy well above 0.2 (chance), epistemic uncertainty larger for the far points.")