# Notebooks — heavy GPU work (Kaggle / Colab)

Local GPU is a **GTX 1650 (4GB)** — fine for diffvg at 384–512px and light SD 1.5,
but too small for SDXL anime models or any fine-tuning. Run those here instead.

Per plan.md (§7), free options:
- **Kaggle** — ~30 GPU hrs/week, P100/T4 (16GB).
- **Colab** — T4 free tier.

Planned notebooks:
- `01_mode_a_diffvg.ipynb` — run the Mode A pipeline at higher stroke counts / resolution.
- `02_lineart_backends.ipynb` — compare Anime2Sketch vs AniLines extraction.
- `03_mode_b_scaffold.ipynb` — (Phase 3) text → anime diffusion → line → diffvg.

Keep notebooks thin: import from the `senga` package, don't fork logic into cells.
