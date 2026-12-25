"""Lectura lineal de la capa 12 ajustada en los 18 cuentos de entrenamiento y evaluada en
los dos no vistos (val, test), sin ventanas compartidas. Ridge (alpha=1) cerrado, float64.

Objetivos: B = FFD, TFD, FC, RR en sign·log1p + indicador "fijada", sobre todas las palabras;
           A = FFD, FPRT, TFD en ms, sobre palabras con alguna medida no nula.
Uso: python lectura_lineal.py salida.json [modelos...]
"""
import json, sys, time
from collections import defaultdict
import numpy as np, torch
sys.path.insert(0, "scripts")
import probing_reading_time as P
from transformers import AutoModel, AutoTokenizer
CK = "checkpoints/"
MODELS = {"base": "microsoft/mdeberta-v3-base", "exp1": CK + "exp1_baseline_v3_50ep",
          "exp2": CK + "exp2_scanpath_v3", "exp3": CK + "exp3_fixprops_4_v3",
          "exp4": CK + "exp4_fixprops_11_v3", "exp5": CK + "exp5_balanced_loss_v3",
          "exp6": CK + "exp6_fixprops4_balanced_v3", "exp7": CK + "exp7_random_scanpath",
          "exp8": "result/exp8_fixprops4_linear", "exp9": "result/exp9_fixprops4_mlp64"}
D = "cuda"; slog = lambda a: np.sign(a) * np.log1p(np.abs(a))
t0 = time.time()

def stats(path):
    """Por ventana única: palabras y, por palabra, n, Σy, Σy² (B sobre todas, A sobre fijadas)."""
    s, M = P.load_eye_data(path); a = [M.index(t) for t in ("FFD", "FPRT", "TFD")]; b = [M.index(t) for t in ("FFD", "TFD", "FC", "RR")]
    out = []
    for key, sl in P.group_windows(s).items():
        n = len(key[3]); fp = np.stack([np.asarray(x["fixprops"], np.float32)[:n] for x in sl]).astype(np.float64)  # (suj, pal, 11)
        fix = (fp[:, :, a] != 0).any(2)
        B = np.concatenate([slog(fp[:, :, b]), fix[..., None]], 2); A = fp[:, :, a] * fix[..., None]
        out.append((list(key[3]), key[0], np.full(n, len(sl), float), B.sum(0), (B**2).sum(0), fix.sum(0).astype(float), A.sum(0), (A**2).sum(0)))
    return out

DATA = {k: stats(f"data/{k}.json") for k in ("train", "val", "test")}
print({k: (len(v), len({x[1] for x in v})) for k, v in DATA.items()}, f"{time.time()-t0:.0f}s", flush=True)

def encode(tok, m, W, bs=64):
    """Capa 12, media de subtokens por palabra; devuelve X y qué palabras sobreviven al truncado."""
    order = sorted(range(len(W)), key=lambda i: len(W[i][0])); X = [None] * len(W); keep = [None] * len(W)
    with torch.no_grad():
        for k in range(0, len(order), bs):
            ids = order[k:k + bs]
            enc = tok([W[i][0] for i in ids], is_split_into_words=True, truncation=True, max_length=128, padding=True, return_tensors="pt")
            h = m(input_ids=enc["input_ids"].to(D), attention_mask=enc["attention_mask"].to(D)).last_hidden_state.double()
            for j, i in enumerate(ids):
                w = np.array([-1 if x is None else x for x in enc.word_ids(j)]); p = np.where(w >= 0)[0]
                u, inv, c = np.unique(w[p], return_inverse=True, return_counts=True)
                s = torch.zeros(len(u), h.shape[-1], device=D, dtype=torch.double).index_add_(0, torch.tensor(inv, device=D), h[j, torch.tensor(p, device=D)])
                X[i] = s / torch.tensor(c, device=D)[:, None]; keep[i] = u
    return torch.cat(X), keep

def pack(W, keep, o):
    f = lambda j: torch.tensor(np.concatenate([x[j][k] for x, k in zip(W, keep)]), device=D)
    return f(o), f(o + 1), f(o + 2)

def ridge(X, n, sy, alpha=1.0):
    N = n.sum(); mx = (n[:, None] * X).sum(0) / N; my = sy.sum(0) / N; Z = X - mx
    G = (Z * n[:, None]).T @ Z; G.diagonal().add_(alpha)
    return mx, my, torch.linalg.solve(G, Z.T @ (sy - n[:, None] * my))

def r2(X, n, sy, syy, W):
    mx, my, C = W; p = (X - mx) @ C + my; N = n.sum()
    sse = (syy - 2 * p * sy + n[:, None] * p**2).sum(0); m = sy.sum(0) / N
    return (100 * (1 - sse / (syy.sum(0) - N * m**2))).cpu().numpy()

res = {}
for name in sys.argv[2:] or MODELS:
    t = time.time(); tok = AutoTokenizer.from_pretrained(MODELS[name]); m = AutoModel.from_pretrained(MODELS[name], dtype=torch.float32).to(D).eval()
    enc = {k: encode(tok, m, v) for k, v in DATA.items()}; del m; r = {}
    ev = {"val": ["val"], "test": ["test"], "val+test": ["val", "test"]}
    for lab, o in (("B", 2), ("A", 5)):
        pk = {k: pack(DATA[k], enc[k][1], o) for k in DATA}; W = ridge(enc["train"][0], *pk["train"][:2])
        r[lab + "|train"] = r2(enc["train"][0], *pk["train"], W).tolist()
        for e, ks in ev.items():
            r[f"{lab}|{e}"] = r2(torch.cat([enc[k][0] for k in ks]), *[torch.cat([pk[k][q] for k in ks]) for q in range(3)], W).tolist()
    res[name] = r; del enc; torch.cuda.empty_cache()
    print("##", name, f"{time.time()-t:.0f}s", {k: np.round(v, 2).tolist() for k, v in r.items()}, flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
print("FIN")
