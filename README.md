# ⚡ Smart LLM Router

**A PyTorch DistilBERT complexity-aware LLM routing gateway** that inspects every incoming prompt in ~21 ms on CPU and routes simple requests to a fast, low-cost model while escalating complex reasoning, math, code, and system-design prompts to a frontier LLM.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-DistilBERT-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-OpenAI--Compatible-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🎯 Why Smart LLM Router?

Sending every user query to a frontier model wastes 50–80% of your token budget and adds unnecessary latency on routine tasks (factoid QA, translation, classification, grammar fixes). **Smart LLM Router** puts a fine-tuned, temperature-calibrated DistilBERT classifier in front of your LLM backends:

- **54.4% lower token cost** vs. Always-Frontier on a 30-query production workload
- **1.87× faster average end-to-end latency** (`1,820 ms` vs. `3,406 ms`)
- **99.49% quality retention** (`0.51%` estimated drop vs. Always-Frontier)
- **98.04% held-out accuracy / 0.9994 ROC-AUC** with post-hoc **L-BFGS Temperature Scaling** (`ECE: 0.0174 → 0.0144`)
- **Zero-API-key Demo Mode** out of the box, plus plug-and-play support for **Google Gemini (Interactions API)**, **OpenAI**, **Groq**, **OpenRouter**, and **Local Ollama**

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Client / OpenAI SDK] -->|POST /v1/chat/completions| B[FastAPI Gateway]
    B --> C[PyTorch DistilBERT Router\nCLS + Mean Pooling + Temp Scaling]
    C -->|P_complex < threshold| D[Fast Small Model\nFlash-Lite / Qwen 3B / GPT-4o-mini]
    C -->|P_complex >= threshold| E[Strong Frontier Model\nGemini 4 / GPT-4o / Claude / Llama 70B]
    D --> F[Response + Observability Headers\nX-Router-Tier, X-Router-Cost-Savings-Pct]
    E --> F
    F --> G[Live Telemetry & Streamlit Dashboard]
```

---

## 📊 Verified Results

### 1. Held-Out Classifier Evaluation (`204` test prompts)

Trained on `1,360` stratified prompts (`952 train / 204 val / 204 test`) sourced from **Dolly-15k**, **SQuAD**, **GSM8K**, **MMLU** (Formal Logic, Machine Learning, College Math, Abstract Algebra, Computer Security, College Physics), and curated routing examples.

| Metric | Value |
| :--- | :---: |
| **Encoder** | `distilbert-base-uncased` (66.96M total / 28.95M trainable params) |
| **Held-Out Accuracy** | **98.04%** |
| **Precision / Recall / F1** | **100.0% / 96.08% / 98.00%** |
| **ROC-AUC / PR-AUC** | **0.9994 / 0.9994** |
| **Calibration (Temp `T = 0.85`)** | Test ECE reduced `0.0174 → 0.0144` |
| **Median CPU Inference** | **25.94 ms** |

### 2. 30-Query Production Workload Benchmark (`67% Simple / 33% Complex`, `threshold = 0.55`)

| Metric | Always-Frontier | Smart LLM Router | Impact |
| :--- | :---: | :---: | :---: |
| **Total Workload Cost** | `$0.041185` | `$0.018794` | **-54.4% cost** |
| **Average Latency** | `3,406.3 ms` | `1,819.8 ms` | **1.87× faster** |
| **Routing Accuracy** | — | `96.7%` (63.3% Fast / 36.7% Strong) | **29/30 optimal** |
| **Median Router Overhead** | `0 ms` | `21.03 ms` | Sub-25 ms CPU |
| **Est. Quality Retention** | `100.0%` | `99.49%` | **-0.51% drop** |

---

## ✨ Key Features

- **Calibrated PyTorch Neural Router (`src/router_model/`)**: Custom `QueryDifficultyClassifier` combining `[CLS]` and attention-masked mean pooling, optional bottom-layer freezing for fast CPU fine-tuning, and post-hoc L-BFGS temperature scaling (`Guo et al., 2017`).
- **Drop-In OpenAI-Compatible Gateway (`src/gateway/`)**: FastAPI server exposing `/v1/chat/completions`, `/v1/route`, `/v1/compare`, `/v1/metrics`, `/v1/model-info`, and `/health` with routing observability headers (`X-Router-Tier`, `X-Router-Model`, `X-Router-Complexity`, `X-Router-Overhead-Ms`, `X-Router-Cost-Savings-Pct`).
- **Multi-Provider Backend Factory (`src/providers/`)**: Works offline in realistic **Demo Mode**, or switches seamlessly to **Google Gemini**, **OpenAI**, **Groq**, **OpenRouter**, or **Local Ollama + Cloud Hybrid** via `.env`.
- **4-Tab Streamlit + Plotly Dashboard (`ui/app.py`)**:
  1. **Live Side-by-Side Demo** — Compare Smart Router vs. Always-Frontier with a live complexity gauge and session telemetry.
  2. **30-Query Benchmark** — One-click production workload benchmark with cost, latency, and score separation charts.
  3. **PyTorch Model & Calibration** — Cost-vs-Quality Pareto frontier, temperature-scaled reliability diagram, training curve, and confusion matrix.
  4. **OpenAI-Compatible Gateway** — Copy-paste REST & Python SDK snippets.

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/SNOWG04/smart-llm-router.git
cd smart-llm-router

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment (Optional)

Without API keys, the router automatically runs in realistic **Demo Mode**. To enable live cloud or local LLM calls:

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY, OPENAI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, or OLLAMA_BASE_URL
```

### 3. Train the PyTorch DistilBERT Router (Optional — Falls Back Gracefully)

```bash
python -m src.router_model.train --max-samples 1400 --epochs 3 --freeze-layers 2
```

This saves the fine-tuned weights, tokenizer, temperature scalar, and `eval_report.json` to `artifacts/distilbert-router/`.

### 4. Launch the Interactive Dashboard

```bash
streamlit run ui/app.py
```

### 5. Run the OpenAI-Compatible FastAPI Gateway

```bash
uvicorn src.gateway.app:app --host 127.0.0.1 --port 8000 --reload
```

Use any standard OpenAI Python client against the gateway:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-router")

response = client.chat.completions.create(
    model="smart-router",  # or force "fast" / "strong"
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(response.model, "->", response.choices[0].message.content)
```

Or inspect routing decisions directly (`POST /v1/route`):

```bash
curl -X POST http://127.0.0.1:8000/v1/route \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Prove by induction that the sum of the first n odd integers is n^2.", "threshold": 0.55}'
```

---

## 🧪 Running Tests

```bash
python -m pytest tests -v
```

---

## 📁 Project Structure

```text
smart-llm-router/
├── src/
│   ├── config.py                  # Model pricing catalog, latency profiles & Pydantic settings
│   ├── router_model/
│   │   ├── dataset.py             # Multi-source complexity dataset builder (Dolly, SQuAD, GSM8K, MMLU)
│   │   ├── model.py               # QueryDifficultyClassifier (DistilBERT + Temp Scaling + ECE)
│   │   ├── train.py               # PyTorch training, calibration & Pareto sweep CLI
│   │   └── predictor.py           # Sub-25ms CPU inference wrapper + heuristic fallback
│   ├── providers/
│   │   ├── base.py                # Abstract provider interface & unified LLMResponse
│   │   ├── demo_provider.py       # Zero-key realistic latency/cost simulator
│   │   ├── gemini_provider.py     # Google GenAI Interactions API backend
│   │   ├── openai_compat.py       # OpenAI, Groq, OpenRouter & Ollama backends
│   │   └── factory.py             # Provider resolution & instantiation
│   ├── gateway/
│   │   ├── app.py                 # FastAPI OpenAI-compatible server + observability headers
│   │   ├── router_service.py      # Routing orchestration & side-by-side comparison service
│   │   └── metrics.py             # Thread-safe live telemetry tracker
│   └── evaluation/
│       └── benchmark.py           # 30-query production workload benchmark suite
├── ui/
│   └── app.py                     # 4-tab Streamlit + Plotly live demo dashboard
├── tests/                         # Pytest suite for router model, gateway & benchmark
├── artifacts/distilbert-router/   # Pre-computed eval_report.json & local training output dir
├── .env.example                   # Provider & threshold configuration template
└── requirements.txt               # Python dependencies
```

---

## 📄 License

Distributed under the [MIT License](LICENSE).
