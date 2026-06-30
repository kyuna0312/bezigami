# Notebooks — heavy GPU work (Kaggle / Colab)

Local GPU is a **GTX 1650 (4GB)** — fine for diffvg at 384–512px and light SD 1.5,
but too small for SDXL anime models or any fine-tuning. Run those here instead.

Per plan.md (§7), free options:
- **Kaggle** — ~30 GPU hrs/week, P100/T4 (16GB).
- **Colab** — T4 free tier.

Notebooks:
- `01_mode_a_diffvg.ipynb` ✅ — build GPU diffvg, fetch weights, run Mode A at
  high stroke counts (1500+), watch the draw inline. Clones the repo and reuses
  `scripts/build_diffvg.sh` + `scripts/fetch_lineart_weights.sh`.
- `02_lineart_backends.ipynb` — compare Anime2Sketch vs AniLines extraction.
- `03_mode_b.ipynb` ✅ — (Phase 3) text → anime diffusion (diffusers SD 1.5) →
  line → diffvg → replay. Reuses `run_mode_b.py`; first run downloads the model.

Keep notebooks thin: import from the `senga` package, don't fork logic into cells.
