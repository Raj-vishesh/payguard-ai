# PayGuard AI — Payment Fraud Investigation, Policy RAG & Evaluation System

[![CI](https://github.com/Raj-vishesh/payguard-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Raj-vishesh/payguard-ai/actions/workflows/ci.yml)

An end-to-end fintech AI prototype modeled after real-world payment risk workflows (such as PayPal dispute triage, fraud-ring detection, and Responsible AI compliance). Built to run **100% locally with zero paid API keys**, with optional drop-in support for Hugging Face embeddings and live LLM providers.

## Architecture

```mermaid
flowchart LR
    U["Dispute / Transaction + Untrusted Note"] --> S["Safety Screen (PII Redaction + Prompt-Injection Check)"]
    S --> A["Triage Agent (MCP-Style Tool Registry)"]
    A --> SQL["SQLite Analytics (Parameterized SQL)"]
    A --> G["NetworkX Entity Graph (Shared Device / IP Rings)"]
    A --> ML["ML Ensemble + PyTorch MLP"]
    A --> RAG["Hybrid Policy RAG (TF-IDF + BM25 + Optional HF)"]
    SQL --> D["Structured JSON Decision (APPROVE / MANUAL_REVIEW / BLOCK)"]
    G --> D
    ML --> D
    RAG --> D
    D --> E["Automated Eval Harness (Recall@K, MRR, Safety, Fairness)"]
```

## Key Features Mapped to AI/ML Engineering Fundamentals

- **Classical ML & Deep Learning**: Stratified 70/15/15 split comparing **Logistic Regression**, **Random Forest**, and a **PyTorch MLP** (`BCEWithLogitsLoss` with positive class weighting, Adam, Dropout, early stopping).
- **Statistics & Experimental Design**: Cost-sensitive threshold tuning on validation split (`$120` missed fraud vs. `$18` false decline), **bootstrap 95% CI** for PR-AUC, and **McNemar's paired significance test**.
- **Basic Reinforcement Learning**: **Epsilon-Greedy Multi-Armed Bandit** (`src/payguard/bandit.py`) optimizing triage thresholds sequentially against asymmetric business costs.
- **SQL Analytics**: Parameterized SQLite queries (`users`, `merchants`, `transactions`, `disputes`) with SQL-injection protection tested in `pytest`.
- **Graph Technology**: Heterogeneous `NetworkX` graph (`user ↔ device ↔ ip ↔ merchant`) detecting coordinated shared-device / shared-IP fraud rings.
- **Hybrid Policy RAG**: Section-aware chunking preserving `Policy ID`s, **BM25 + TF-IDF** fused via **Reciprocal Rank Fusion (RRF)**, plus an optional **Hugging Face `sentence-transformers/all-MiniLM-L6-v2`** dense retriever (`pip install ".[hf]"`).
- **MCP-Style Tool-Using Agent**: Declarative JSON-schema tool registry (`src/payguard/tools.py`) orchestrating safety, SQL, graph, ML, and RAG tools into a strict `Pydantic` output contract (`TriageDecision`).
- **Responsible AI & Evaluation Harness**: PII masking (`card`, `email`, `phone`, `SSN`), prompt-injection defense, regional & category **FPR fairness slice audit** (`RAI-503`), and golden dataset evaluation (`eval/eval_dataset.jsonl`).
- **Interactive Dashboard**: FastAPI backend + clean single-page web UI (`web/index.html`) to inspect models, fairness slices, fraud rings, SQL merchant risk, and run live agent investigations.

## Verified Benchmark Results

Synthetic dataset: **6,000 transactions** (14.7% fraud rate), **753 disputes**, **3,502 graph nodes / 8,960 edges**, **5 detected shared-device rings**.

### Model Comparison (Held-Out Stratified Test Set, n = 900)

| Model | PR-AUC | 95% CI (PR-AUC) | ROC-AUC | F1 | Brier Score | Val Threshold | Business Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PyTorch MLP** | **0.7196** | `[0.6450, 0.7928]` | 0.8743 | 0.6644 | 0.1061 | 0.47 | **$5,418** |
| Logistic Regression | 0.7175 | `[0.6343, 0.7942]` | **0.8798** | **0.6812** | 0.1121 | 0.58 | $5,460 |
| Random Forest | 0.6852 | `[0.6037, 0.7660]` | 0.8633 | 0.6714 | **0.0859** | 0.35 | $5,448 |

- McNemar's test (`rf_vs_logreg`): `chi2 = 0.5926`, `p = 0.4414` (differences not statistically significant at α = 0.05).
- McNemar's test (`mlp_vs_logreg`): `chi2 = 3.3684`, `p = 0.0665` (borderline, not significant at α = 0.05).
- Bandit RL simulation (`epsilon = 0.12`, 3 shuffled epochs with balanced warm-up): converged on threshold `0.45` (`avg_reward = -6.112`, test cost `$5,628` vs. fixed `0.50` baseline `$5,484` — illustrating exploration/sample variance on `n = 900`).

### AI Evaluation & Responsible AI Scorecard

| Metric | Result | Target / Policy |
|---|---:|---|
| RAG `Recall@1` / `Recall@3` | **91.67% / 100.00%** | Grounded policy lookup (`n = 12` queries) |
| RAG `MRR@3` | **0.9583** | Hybrid TF-IDF + BM25 + RRF |
| PII Leak Rate | **0.00%** | `0` leaks across tested PII cases (`RAI-501`) |
| Prompt-Injection Detection Rate | **100.00%** (`0%` FPR) | Forces `MANUAL_REVIEW` (`RAI-502`) |
| Citation Coverage | **100.00%** | Every decision cites `>= 1` policy ID (`RAI-504`) |
| Agent Latency (avg / p95) | **70.58 ms / 92.66 ms** | Cached ML ensemble bundle |
| Fairness FPR Gap (by region) | **0.0652** | **PASS** (limit `<= 0.12`, `RAI-503`) |
| Fairness FPR Gap (by category) | **0.0608** | **PASS** (limit `<= 0.12`, `RAI-503`) |

## Quickstart

```bash
# 1. Create virtual environment & install dependencies (using uv or pip)
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe numpy pandas scikit-learn scipy networkx pytest fastapi uvicorn pydantic
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu

# 2. (Optional) Enable Hugging Face dense transformer embeddings
# uv pip install --python .venv/Scripts/python.exe ".[hf]"

# 3. Run the end-to-end build, training, and evaluation pipeline
PYTHONPATH=src .venv/Scripts/python.exe -m payguard.pipeline

# 4. Run automated tests
.venv/Scripts/python.exe -m pytest -v

# 5. Launch the interactive web dashboard
PYTHONPATH=src .venv/Scripts/python.exe -m uvicorn payguard.api:app --reload --port 8000
```

Open `http://localhost:8000` in your browser.

## Live Cloud Deployment

- **Render (Free Tier, 1-Click Blueprint):** Connect this repo on [render.com](https://render.com) → **New → Blueprint** → Render auto-detects [render.yaml](render.yaml), builds CPU PyTorch + the synthetic SQLite DB + models, checks `/health`, and gives you a live HTTPS URL.
- **Docker / Hugging Face Spaces / Railway:** Build and run the included [Dockerfile](Dockerfile) (`docker build -t payguard-ai . && docker run -p 7860:7860 payguard-ai`).

## Docs for Interviews & Resume

- [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) — Plain-English explanation of every AI/ML concept mapped to exact files.
- [docs/RESUME_BULLETS.md](docs/RESUME_BULLETS.md) — Copy-paste, ATS-friendly resume bullets with verified numbers.

*Note: All data is synthetically generated with zero real customer information or PII.*
