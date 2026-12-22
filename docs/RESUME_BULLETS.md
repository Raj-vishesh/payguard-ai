# Tailored Resume Section for PayPal AI/ML Internship

Copy and paste the block below directly into the **Projects** section of your resume. Every metric is verified directly from running the pipeline in this repository.

---

## Option A — High-Impact (Recommended, 4 crisp bullets)

**PayGuard AI — Payment Fraud Investigation, Policy RAG & AI Evaluation System** | *Python, PyTorch, Scikit-learn, SQL, NetworkX, FastAPI*
- Engineered an end-to-end payment dispute triage system on 6,000 synthetic transactions (14.7% fraud), training and comparing Logistic Regression, Random Forest, and a class-weighted **PyTorch MLP** (0.7196 PR-AUC, 0.8743 ROC-AUC, lowest business cost) using stratified splits, cost-sensitive threshold tuning, bootstrap 95% CIs, and McNemar's test.
- Built a **NetworkX** entity graph (3,502 nodes, 8,960 edges) detecting 5 shared-device fraud rings alongside parameterized **SQLite** risk analytics queries (verified safe against SQL injection).
- Designed a **hybrid RAG** policy engine (BM25 + TF-IDF with Reciprocal Rank Fusion and optional Hugging Face `all-MiniLM-L6-v2` embeddings) and an **MCP-style tool-using agent** achieving 100% Recall@3 (0.958 MRR@3), 100% citation coverage, and 70.6 ms avg latency.
- Implemented a **Responsible AI & evaluation harness** covering PII redaction (0% leak rate), prompt-injection defense (100% catch rate), regional/category fairness audits (0.065 FPR gap vs. 0.12 limit), and an epsilon-greedy bandit RL threshold experiment, backed by automated `pytest` tests and a live FastAPI dashboard.

---

## Option B — Ultra-Compact (3 bullets, for 1-page resumes)

**PayGuard AI — Fraud Triage Agent, Hybrid RAG & Responsible AI Suite** | *Python, PyTorch, SQL, NetworkX, FastAPI*
- Built a payment fraud scoring pipeline (Logistic Regression, Random Forest, **PyTorch MLP**) achieving 0.7196 PR-AUC / 0.8743 ROC-AUC with bootstrap 95% CIs, McNemar's test, an epsilon-greedy bandit RL threshold experiment, and parameterized **SQLite** + **NetworkX** graph fraud-ring analytics (3,502 nodes, 5 rings detected).
- Developed an **MCP-style tool-using agent** and **hybrid RAG** retriever (BM25 + TF-IDF + RRF, Hugging Face-ready) reaching 100% Recall@3, 0.958 MRR@3, 100% policy citation coverage, and 70.6 ms avg latency.
- Created an automated **evaluation & Responsible AI suite** verifying 0% PII leak rate, 100% prompt-injection catch rate, and regional fairness parity (0.065 FPR gap ≤ 0.12), with full `pytest` coverage and a live FastAPI dashboard.

---

## Skills Line Update (only keep what you can briefly explain from `INTERVIEW_GUIDE.md`!)
- **Languages & Data**: Python, SQL (SQLite), Pandas, NumPy, SciPy
- **ML / DL / AI**: PyTorch, Scikit-learn, RAG (BM25, TF-IDF, RRF), Hugging Face (`sentence-transformers` integration), LLM Agents & MCP-style Tool Calling, Multi-Armed Bandits (basic RL)
- **Graph & Engineering**: NetworkX, FastAPI, Pydantic, Pytest, Git, Responsible AI (PII redaction, prompt-injection defense, fairness auditing)
