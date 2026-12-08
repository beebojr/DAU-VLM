# DAU-VLM: Decision-Aware Uncertainty for Vision-Language Models

Code for the bachelor thesis *Decision-Aware Uncertainty for Vision-Language Models* (German International University, 2027).

DAU-VLM is a decision layer around a frozen vision-language model, Qwen2.5-VL-7B-Instruct. It never changes the model's weights. For each question about an image, it chooses one of three actions:

- answer the question;
- ask the user for a new photograph;
- stay silent.

It keeps the share of wrong answers among the answered questions within a limit fixed in advance (20%). The limit is certified with Learn then Test.

## Repository layout

| Folder | Contents |
| --- | --- |
| `code/` | CPU analysis code. Each script reads saved model outputs and recomputes the numbers of one experiment. `test_*.py` are unit tests for the analysis code. |
| `notebooks/` | `build_*.py` scripts that generate the Kaggle notebooks (GPU runs on 2 x T4), and `sim_*_cpu.py` scripts that test each notebook's logic on the CPU before a GPU run. |

No model outputs, images or feature files are included, because they are too large and some come from datasets with their own licences.

## Where each thesis experiment lives

| Thesis experiment | Main scripts |
| --- | --- |
| 1. Baseline reproduction (VSE, ReCoVERR) and judge check | `k06_vse_rep.py`, `vse.py`, `reproduce_all.py`, `hand_check_eval.py` |
| 2. Uncertainty signals and the combined score | `signals.py`, `nli.py`, `decision_policy.py`, `run_decision.py`, `ece_eval.py` |
| 3-4. Certified cutoff and cascade | `innov_eval.py`, `innov_eval2.py`, `innov_eval3.py` |
| 5. Cheaper third actions | `run_decision.py`, `innov_eval4.py` |
| 6. Damaged images | `stress_images.py`, `stress_eval.py` |
| 7. Cause-first retake | `k14_eval.py`, `k14_breakdown.py`, `review_analyses.py` (certified-cutoff run) |
| 8. Fewer requests (stricter detector, cost-aware rule) | `quality_v2.py`, `detector_v2.py`, `freeze_detector.py`, `a2_eval.py`, `c_eval.py` |
| 9. Real photographs (VizWiz) | `vizwiz_eval.py`, `g2_eval.py`, `k18_eval.py`, `ql_eval.py`, `k19_eval.py` |
| 10-13. DAU-VLM v1 to v4 | `k20_eval.py`, `k21_eval.py`, `k22_eval.py`, `k25_eval.py`, `k25_freeze_cutoff.py`, `k25_descriptive.py` |
| 14. Calibration and ambiguous questions | `cal_amb_eval.py` |
| 15. What uncertainty cannot decide | `cannot_decide_eval.py`, `cannot_decide_figure.py` |

Each script's first lines give its command line, for example:

```
python code/k25_eval.py <out_dir> <K25_qwen_root> <K24_checker_root> <K25_checker_root>
```

Every test was written down before its data existed, and each never-used test set was scored once. The scripts name these pre-declaration documents (`docs/...`); they are not part of this repository and are available from the author on request.

## Setup

```
python -m venv .venv
.venv\Scripts\activate        # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The analysis scripts need only the CPU. The GPU notebooks were run on Kaggle (2 x NVIDIA T4, 16 GB each). To rebuild a notebook, run its builder, for example `python notebooks/build_k25_qwen_notebooks.py`.

## Data

- A-OKVQA: https://allenai.org/project/a-okvqa/home
- VizWiz-VQA and VizWiz quality labels: https://vizwiz.org/
- Models: Qwen2.5-VL-7B-Instruct and Qwen2.5-VL-3B-Instruct (answering), Idefics3-8B-Llama3 (checker), Flan-T5 and Mistral-7B (answer judging), all from the Hugging Face Hub.

## Licence

MIT (see `LICENSE`). The datasets and models keep their own licences.
