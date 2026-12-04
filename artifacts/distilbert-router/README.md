# DistilBERT Router Artifacts

This directory stores the pre-computed evaluation report (`eval_report.json`) used by the Streamlit dashboard.

Model weights (`router_weights.pt`) are gitignored due to file size. To generate local trained weights and tokenizer files, run:

```bash
python -m src.router_model.train --max-samples 1400 --epochs 3 --freeze-layers 2
```
