"""Build K11: picture-quality features for the E4 detector (pre-declared in docs/E_SERIES_PREDECLARATION.md).

CPU only, no model, no internet. Input: the A-OKVQA val dataset `beebojr/aokvqa-val` (as K07-K09).
Output: /kaggle/working/k11_quality.csv (545 items x 4 conditions) and a zip of it.

  python notebooks/build_k11_quality_notebook.py   ->  notebooks/K11_quality_features_kaggle.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
QUALITY = '''import numpy as np


def quality_features(img):
    """Five numbers from the picture alone (no model). Pre-declared for E4."""
    a = np.asarray(img.convert("RGB"), dtype=np.float64)
    g = a @ np.array([0.299, 0.587, 0.114])
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    lv = float(lap.var()); gv = float(g.var())
    grey = float(np.all(a == 128.0, axis=2).mean())
    return {"log_lap_var": float(np.log(lv + 1e-6)), "mean_grey": float(g.mean()), "std_grey": float(g.std()),
            "sharp_per_contrast": float(np.log((lv + 1e-6) / (gv + 1e-6))), "grey128_share": grey}
'''


def build():
    nb = nbf.v4.new_notebook()
    stress = (ROOT / "code" / "stress_images.py").read_text()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# K11 — picture-quality features for the E4 detector\n\n"
            "**Why.** E3 showed that the guarantee holds on blurred pictures if the system knows which pictures are "
            "degraded. K11 measures five simple numbers from each picture (sharpness, brightness, contrast, share of flat "
            "grey pixels) so a detector can be trained without the ideal labels. Rules: `docs/E_SERIES_PREDECLARATION.md`, E4.\n\n"
            "**Run settings.** Accelerator **None (CPU)**. Internet **off** is fine. **Add Input → dataset "
            "`beebojr/aokvqa-val`**. Expected time: a few minutes. Download `k11_outputs.zip` from the Output tab."),
        nbf.v4.new_code_cell("%%writefile /kaggle/working/stress_images.py\n" + stress),
        nbf.v4.new_code_cell("%%writefile /kaggle/working/quality.py\n" + QUALITY),
        nbf.v4.new_code_cell(
            "import sys, glob, csv, time, zipfile\nsys.path.insert(0, '/kaggle/working')\n"
            "from datasets import load_from_disk\nfrom stress_images import degrade, CONDITIONS\nfrom quality import quality_features\n"
            "cands = sorted(glob.glob('/kaggle/input/**/aokvqa_val', recursive=True))\n"
            "ds = load_from_disk(cands[0]); print('dataset:', cands[0], len(ds)); assert len(ds) == 1145, len(ds)\n"
            "ITEMS = list(range(600, 1145)); t0 = time.time(); rows = []\n"
            "for n, i in enumerate(ITEMS, 1):\n"
            "    img = ds[i]['image']\n"
            "    for cond in ('clean',) + tuple(CONDITIONS):\n"
            "        x = img if cond == 'clean' else degrade(img, cond, i)\n"
            "        rows.append({'item': i, 'condition': cond, **quality_features(x)})\n"
            "    if n % 50 == 0: print(f'{n}/{len(ITEMS)}  {time.time() - t0:.0f}s', flush=True)\n"
            "out = '/kaggle/working/k11_quality.csv'\n"
            "with open(out, 'w', newline='') as fh:\n"
            "    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)\n"
            "with zipfile.ZipFile('/kaggle/working/k11_outputs.zip', 'w') as z: z.write(out, 'k11_quality.csv')\n"
            "assert len(rows) == 545 * 4\nprint('K11_OK', len(rows), 'rows')"),
    ]
    path = ROOT / "notebooks" / "K11_quality_features_kaggle.ipynb"
    nbf.write(nb, path)
    return path, QUALITY


if __name__ == "__main__":
    print(build()[0])
