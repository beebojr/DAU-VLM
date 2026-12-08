"""TRAIN only: probe capacity variants now that TRAIN has 30,991 candidates (K19 tuned on far fewer).
Out-of-fold AUROC per layer for PCA 64 / 128 / 256 and C 0.01 / 0.1.  python code/v3_probe_variants.py"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.simplefilter("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import k21_eval as E  # noqa: E402
t0 = time.time()
R = E.INNOV / "K21_outputs"
parts = {p: E.load_part(R / p) for p in ("train_k20set", "train_new")}
rows = E.K20E.load(E.INNOV / "K20_outputs")[0]
stored = {r["key"]: r["lab"] for r in rows if r["lab"] is not None}
T, J = E.build(parts, stored)
for p in parts.values():
    p["hid"].clear()
W = T["wrong"].astype(int); folds = E._folds(W, T["group"])
res = {}
for li in (1, 2):
    X = T["H"][:, li, :].astype(np.float32)
    for k, C in ((64, 0.01), (128, 0.01), (256, 0.01), (128, 0.1), (256, 0.1)):
        oof = np.zeros(len(W))
        for a, b in folds:
            m = make_pipeline(StandardScaler(), PCA(k, random_state=E.E19.SEED), LogisticRegression(C=C, max_iter=5000))
            oof[b] = m.fit(X[a], W[a]).decision_function(X[b])
        au = E.E19.auc(oof, W.astype(bool)); res[f"L{E.LAYERS[li]} PCA{k} C{C}"] = au
        print(f"layer {E.LAYERS[li]} PCA {k} C {C}: AUROC {au:.4f}  {time.time() - t0:.0f}s", flush=True)
    del X
json.dump(res, open(E.INNOV / "V3_explore" / "probe_variants.json", "w"), indent=1)
