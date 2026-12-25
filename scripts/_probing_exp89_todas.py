"""Análisis complementarios del Cap. 8 (post hoc), Ridge cerrado en float64 en GPU.

A. Protocolo original (palabras con alguna medida no nula, ms) con MSE por partición,
   para la comparación pareada entre modelos; columnas 0-2 en ms y 3-5 en sign·log1p.
B. Mismas particiones y Ridge, pero sobre TODAS las palabras (incluidas las no fijadas),
   como las ve la rama de medidas, en escala sign·log1p; más el indicador "fijada".
C. Cabezas entrenadas de exp3/exp8/exp9 aplicadas a texto sin enmascarar: R² por medida.
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "scripts")
import probing_reading_time as P
from safetensors import safe_open
from sklearn.model_selection import KFold
from transformers import AutoModel, AutoTokenizer
import torch.nn as nn

CK = "checkpoints/"
MODELS = {"base": "microsoft/mdeberta-v3-base", "exp1": CK + "exp1_baseline_v3_50ep",
          "exp2": CK + "exp2_scanpath_v3", "exp3": CK + "exp3_fixprops_4_v3",
          "exp4": CK + "exp4_fixprops_11_v3", "exp5": CK + "exp5_balanced_loss_v3",
          "exp6": CK + "exp6_fixprops4_balanced_v3", "exp7": CK + "exp7_random_scanpath",
          "exp8": "result/exp8_fixprops4_linear", "exp9": "result/exp9_fixprops4_mlp64"}
SEL = sys.argv[2:] or list(MODELS)
MODELS = {k: MODELS[k] for k in SEL}
HEAD_M = ("FFD", "TFD", "FC", "RR")
slog = lambda a: np.sign(a) * np.log1p(np.abs(a))
D = "cuda"

def load_groups():
    out = []
    for f in ("data/val.json", "data/test.json"):
        s, meas = P.load_eye_data(f)
        out += list(P.group_windows(s).items())
    return out, meas

GROUPS, MEAS = load_groups()

def encode(path):
    tok = AutoTokenizer.from_pretrained(path); m = AutoModel.from_pretrained(path).to(D).eval()
    E, first, wids = [], [], []
    with torch.no_grad():
        for key, _ in GROUPS:
            enc = tok(list(key[3]), is_split_into_words=True, truncation=True, max_length=128, return_tensors="pt")
            w = enc.word_ids(0)
            hs = torch.stack(m(input_ids=enc["input_ids"].to(D), attention_mask=enc["attention_mask"].to(D),
                               output_hidden_states=True).hidden_states)[:, 0].float()         # (13, seq, H)
            pos = [(i, x) for i, x in enumerate(w) if x is not None]
            u = sorted({x for _, x in pos}); ix = {x: j for j, x in enumerate(u)}
            I = torch.tensor([i for i, _ in pos], device=D); J = torch.tensor([ix[x] for _, x in pos], device=D)
            s = torch.zeros(13, len(u), hs.shape[-1], device=D).index_add_(1, J, hs[:, I])
            E.append(s / torch.bincount(J, minlength=len(u)).view(1, -1, 1))
            f = torch.tensor([next(i for i, x in pos if x == v) for v in u], device=D)
            first.append(hs[-1, f]); wids.append(u)
    return torch.cat(E, 1), torch.cat(first, 0), wids

def observations(wids):
    idx, Y, off = [], [], 0
    for (key, sl), u in zip(GROUPS, wids):
        for s in sl:
            fp = np.asarray(s["fixprops"], dtype=np.float32)
            keep = [j for j, w in enumerate(u) if w < fp.shape[0]]
            idx.append(np.array(keep) + off); Y.append(fp[[u[j] for j in keep]])
        off += len(u)
    return np.concatenate(idx), np.concatenate(Y).astype(np.float64)

def cv(E, idx, Y, alpha=1.0):
    """MSE (10 particiones × objetivo) de Ridge con intercepto; mismos folds que el original."""
    X = E[idx].double(); Y = torch.tensor(Y, device=D); n = len(X)
    c = X.mean(0); X = X - c
    S = []
    for _, te in KFold(10, shuffle=True, random_state=42).split(np.zeros(n)):
        te = torch.tensor(te, device=D); x, y = X[te], Y[te]
        S.append((te, len(te), x.sum(0), y.sum(0), x.T @ x, x.T @ y))
    N, sx, sy, xx, xy = (sum(s[k] for s in S) for k in range(1, 6))
    out = []
    for te, m, a, b, g, h in S:
        k = N - m; mx, my = (sx - a) / k, (sy - b) / k
        G = xx - g - k * torch.outer(mx, mx); H = xy - h - k * torch.outer(mx, my)
        G.diagonal().add_(alpha); W = torch.linalg.solve(G, H)
        out.append((((X[te] - mx) @ W + my - Y[te]) ** 2).mean(0))
    return torch.stack(out).cpu().numpy()

def head(path):
    with safe_open(path + "/model.safetensors", "pt") as f:
        sd = {k[len("fixprop_head."):]: f.get_tensor(k).float() for k in f.keys() if k.startswith("fixprop_head.")}
    if "weight" in sd: h = nn.Linear(768, 4)
    elif "6.weight" in sd: h = nn.Sequential(nn.Linear(768, 512), nn.GELU(), nn.Identity(), nn.Linear(512, 256), nn.GELU(), nn.Identity(), nn.Linear(256, 4))
    else: h = nn.Sequential(nn.Linear(768, 64), nn.GELU(), nn.Identity(), nn.Linear(64, 4))
    h.load_state_dict(sd); return h.to(D).eval()

res = {}
for name, path in MODELS.items():
    E, F, wids = encode(path); idx, Y = observations(wids)
    cols = [MEAS.index(t) for t in P.TARGETS]; fix = (Y[:, cols] != 0).any(1)
    A_y = np.hstack([Y[fix][:, cols], slog(Y[fix][:, cols])])   # ms | sign·log1p
    B_y = np.column_stack([slog(Y[:, [MEAS.index(m) for m in HEAD_M]]), fix.astype(float)])
    r = {"n_fijadas": int(fix.sum()), "n_todas": int(len(Y)), "A_var": A_y.var(0).tolist(), "B_var": B_y.var(0).tolist(),
         "A_fold": [], "B_fold": []}
    for l in range(13):
        r["A_fold"].append(cv(E[l], idx[fix], A_y).tolist()); r["B_fold"].append(cv(E[l], idx, B_y).tolist())
    if name in ("exp3", "exp6", "exp8", "exp9"):
        with torch.no_grad(): pr = head(path)(F).cpu().numpy().astype(np.float64)[idx]
        for k, mask in (("todas", np.ones(len(Y), bool)), ("fijadas", fix)):
            y = B_y[mask][:, :4]; e = ((pr[mask] - y) ** 2).mean(0)
            r["C_" + k] = {"mse": e.tolist(), "var": y.var(0).tolist(), "r2": (1 - e / y.var(0)).tolist()}
    res[name] = r
    a = 100 * (1 - np.array(r["A_fold"]).mean(1) / A_y.var(0)); b = 100 * (1 - np.array(r["B_fold"]).mean(1) / B_y.var(0))
    print(f"## {name} fijadas {r['n_fijadas']} todas {r['n_todas']}")
    print("  A (ms, fijadas) L12", a[12].round(3), "máx", a.max(0).round(3), "capa", a.argmax(0))
    print("  B (log, todas; FFD TFD FC RR fijada) L12", b[12].round(3), "máx", b.max(0).round(3), "capa", b.argmax(0))
    for k in ("C_todas", "C_fijadas"):
        if k in r: print(f"  {k} R2 %", (100 * np.array(r[k]["r2"])).round(2), "mse medio %.4f" % np.mean(r[k]["mse"]))
    sys.stdout.flush()
json.dump(res, open(sys.argv[1], "w"))
print("FIN")
