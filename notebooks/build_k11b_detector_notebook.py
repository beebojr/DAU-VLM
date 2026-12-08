"""Build K11b: E8 picture-quality features at several edit strengths (CPU only, no model).
Pre-declared in docs/E_SERIES_PREDECLARATION.md (E8). Output: k11b_quality.csv + least_sharp_contact_sheet.png.

  python notebooks/build_k11b_detector_notebook.py  ->  notebooks/K11b_detector_robustness_kaggle.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# K11b — detector that does not memorise our edits (E8)\n\n"
            "**Why.** K11's detector scored ~100% because it learned our exact edits. K11b measures the same kind of "
            "numbers (no exact-grey feature) on every picture at **13 versions**: clean, 6 training strengths and 6 held-out "
            "strengths (K09's exact edits are held out). It also saves a contact sheet of the 30 least sharp clean pictures "
            "for a human look. Rules: `docs/E_SERIES_PREDECLARATION.md`, E8.\n\n"
            "**Run settings.** Accelerator **None (CPU)**. **Add Input → dataset `beebojr/aokvqa-val`**. Expected 15–40 min "
            "*(est.)*. Download `k11b_outputs.zip` from the Output tab. Marker at the end: `K11B_OK`."),
        nbf.v4.new_code_cell("%%writefile /kaggle/working/stress_images.py\n" + (ROOT / "code/stress_images.py").read_text()),
        nbf.v4.new_code_cell("%%writefile /kaggle/working/quality_v2.py\n" + (ROOT / "code/quality_v2.py").read_text()),
        nbf.v4.new_code_cell(
            "import sys, glob, csv, time, zipfile, numpy as np\nsys.path.insert(0, '/kaggle/working')\n"
            "from datasets import load_from_disk\nfrom quality_v2 import EDITS, edit, features, FEATURES\n"
            "cands = sorted(glob.glob('/kaggle/input/**/aokvqa_val', recursive=True))\n"
            "assert cands, 'add the dataset beebojr/aokvqa-val as an input'\n"
            "ds = load_from_disk(cands[0]); print('dataset:', cands[0], len(ds)); assert len(ds) == 1145, len(ds)\n"
            "ITEMS = list(range(600, 1145)); rows = []; t0 = time.time()\n"
            "for n, i in enumerate(ITEMS, 1):\n"
            "    img = ds[i]['image'].convert('RGB')\n"
            "    for tag in EDITS:\n"
            "        rows.append({'item': i, 'tag': tag, 'class': EDITS[tag][0], **features(edit(img, tag, i))})\n"
            "    if n % 25 == 0: print(f'{n}/{len(ITEMS)}  {(time.time() - t0) / 60:.1f} min', flush=True)\n"
            "out = '/kaggle/working/k11b_quality.csv'\n"
            "with open(out, 'w', newline='') as fh:\n"
            "    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)\n"
            "assert len(rows) == 545 * len(EDITS)\nprint('FEATURES_DONE', len(rows))"),
        nbf.v4.new_code_cell(
            "# E8-H3: contact sheet of the 30 least sharp clean pictures (for a human look; no labels exist)\n"
            "from PIL import Image, ImageDraw\n"
            "clean = sorted([r for r in rows if r['tag'] == 'clean'], key=lambda r: r['log_lap_var'])[:30]\n"
            "W, H = 6, 5; T = 220; sheet = Image.new('RGB', (W * T, H * (T + 18)), 'white'); d = ImageDraw.Draw(sheet)\n"
            "for k, r in enumerate(clean):\n"
            "    im = ds[r['item']]['image'].convert('RGB'); im.thumbnail((T, T))\n"
            "    x, y = (k % W) * T, (k // W) * (T + 18); sheet.paste(im, (x, y))\n"
            "    d.text((x + 3, y + T + 2), f\"item {r['item']}  sharp {r['log_lap_var']:.2f}\", fill='black')\n"
            "sheet.save('/kaggle/working/least_sharp_contact_sheet.png')\n"
            "with zipfile.ZipFile('/kaggle/working/k11b_outputs.zip', 'w') as z:\n"
            "    z.write(out, 'k11b_quality.csv'); z.write('/kaggle/working/least_sharp_contact_sheet.png', 'least_sharp_contact_sheet.png')\n"
            "print('K11B_OK')"),
    ]
    path = ROOT / "notebooks" / "K11b_detector_robustness_kaggle.ipynb"
    nbf.write(nb, path)
    return path


if __name__ == "__main__":
    print(build())
