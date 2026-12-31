"""Fine-tune a small transformer encoder as an intent classifier and extract features and logits.

sn=False: mean-pooled output -> linear classifier.
sn=True: adds a residual block with a spectrally normalised layer (only this block is constrained)."""
import math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
_TOK = {}

def tokenize(texts, max_len=64, model_name=MODEL):
    if model_name not in _TOK: _TOK[model_name] = AutoTokenizer.from_pretrained(model_name)
    enc = _TOK[model_name](list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]

class Classifier(nn.Module):
    def __init__(self, n_classes, sn=False, model_name=MODEL, alpha=0.9, plain_block=False):
        super().__init__()
        self.enc = AutoModel.from_pretrained(model_name)
        d = self.enc.config.hidden_size; self.sn, self.alpha = sn, alpha
        self.has_block = sn or plain_block                              # plain_block=True is the control: same block, NO normalisation
        if sn: self.block = nn.utils.parametrizations.spectral_norm(nn.Linear(d, d))
        elif plain_block: self.block = nn.Linear(d, d)
        self.fc = nn.Linear(d, n_classes)
    def features(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype); x = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        if self.has_block:
            with torch.autocast(device_type=DEV, enabled=False):          # keep the spectral-norm block in float32
                x = x.float(); x = x + self.alpha * F.relu(self.block(x))
        return x
    def forward(self, ids, mask): return self.fc(self.features(ids, mask))

@torch.no_grad()
def _batched(model, ids, mask, fn, bs=256):
    model.eval(); out = []
    for i in range(0, len(ids), bs):
        with torch.autocast(device_type=DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
            out.append(fn(ids[i:i + bs].to(DEV), mask[i:i + bs].to(DEV)).float().cpu())
    return torch.cat(out)

def _accuracy(model, ids, mask, y):
    return float((_batched(model, ids, mask, model.forward).argmax(1) == y).float().mean())

def finetune(train_texts, train_y, val_texts, val_y, n_classes, sn=False, epochs=4, bs=32, max_len=64,
             lr_enc=5e-5, lr_head=1e-3, seed=0, verbose=True, plain_block=False, on_epoch=None):
    """Returns (best-validation model, history, peak GPU memory in GiB or None).
    on_epoch(model, ep) is an optional logging hook (ep = -1 before training)."""
    torch.manual_seed(seed); np.random.seed(seed)
    Xi, Xm = tokenize(train_texts, max_len); Vi, Vm = tokenize(val_texts, max_len)
    y = torch.as_tensor(np.asarray(train_y), dtype=torch.long); yv = torch.as_tensor(np.asarray(val_y), dtype=torch.long)
    model = Classifier(n_classes, sn=sn, plain_block=plain_block).to(DEV)
    head_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": lr_enc}, {"params": head_params, "lr": lr_head}], weight_decay=0.01)
    N = len(y); steps = epochs * math.ceil(N / bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    best_acc, best_state, hist = -1.0, None, []
    if DEV == "cuda": torch.cuda.reset_peak_memory_stats()
    if on_epoch is not None: on_epoch(model, -1)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N); tot = 0.0; t0 = time.time()
        for i in range(0, N, bs):
            idx = perm[i:i + bs]; ids, mask, yb = Xi[idx].to(DEV), Xm[idx].to(DEV), y[idx].to(DEV)
            with torch.autocast(device_type=DEV, dtype=torch.float16, enabled=(DEV == "cuda")):
                logits = model(ids, mask)
            loss = F.cross_entropy(logits.float(), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss) * len(idx)
        acc = _accuracy(model, Vi, Vm, yv)
        hist.append(dict(epoch=ep, train_loss=tot / N, val_acc=acc, seconds=time.time() - t0))
        if on_epoch is not None: on_epoch(model, ep)
        if verbose: print(f"  epoch {ep}: train loss {tot / N:.4f} | val acc {acc:.4f} | {time.time() - t0:.0f}s")
        if acc > best_acc: best_acc, best_state = acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV == "cuda" else None
    return model, hist, peak

def extract(model, texts, max_len=64, normalize=True):
    """Features (the input of the classifier layer) and logits for a list of texts, as float64 numpy arrays."""
    ids, mask = tokenize(texts, max_len)
    feats = _batched(model, ids, mask, model.features).double().numpy()
    logits = _batched(model, ids, mask, model.forward).double().numpy()
    if normalize: feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    return feats, logits

def save_checkpoint(model, path): torch.save(model.state_dict(), path)
def load_classifier(path, sn=False, plain_block=False):
    """Rebuild a fine-tuned classifier from a saved checkpoint (the number of classes is read from the weights)."""
    state = torch.load(path, map_location="cpu")
    model = Classifier(state["fc.weight"].shape[0], sn=sn, plain_block=plain_block)
    model.load_state_dict(state); return model.to(DEV)
def free_gpu():
    if torch.cuda.is_available(): torch.cuda.empty_cache()