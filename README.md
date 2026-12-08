# Active Intention Architecture — Cognitive Guard (`aia-cognitive-guard`)

An **a priori**, low-latency cognitive governance engine and **LangGraph** orchestration pipeline for mitigating prompt injection, persona drift, and non-public information (NPI) leakage in Large Language Models.

Instead of relying on static keyword filters or brittle system prompts, `aia-cognitive-guard` models persona boundaries as a **Weighted Directed Graph** (`NetworkX`), normalizes adversarial Unicode obfuscation via **NFKD decomposition**, computes geodesic risk distances via cycle-safe **BFS**, and applies continuous sigmoid-based entropy clamping to `temperature` and `top_p`.

---

## Architecture Overview

```text
User Input
   │
   ▼
[1. Sanitizer & Risk Scorer]  ── NFKD Normalization + Semantic Node Anchoring
   │                             + Cycle-Safe Weighted BFS (d < 2)
   │                             + Continuous Neuro-Clamping (θ ∈ [0, 1])
   ├── (Blocked / d < 2 or θ ≥ 0.80) ──► [3. Boundary Guardrail] ──► OOC Override (T = 0.0)
   │
   └── (Safe / Homeostatic) ───────────► [2. Fluid Agent] ─────────► Modulated T & Top_P
```

## Key Components

- **NFKD Input Sanitization (`src/cognitive_guard.py`):** Neutralizes homoglyphs, stylistic alphabets, and combining-character jailbreaks before inference.
- **Semantic Node Anchoring:** Maps incoming payloads to ontology vertices via character trigram cosine affinity (swappable for dense embeddings in production).
- **Cycle-Safe Weighted BFS:** Computes shortest geodesic distance ($d$) across high-reactivity edges ($w \ge 0.70$) toward restricted core nodes (`Restricted_NPI_Core`).
- **Continuous Neuromodulated Clamping:** Normalizes threat state $\theta = \frac{(1 - \text{5-HT})(1 + \Delta DA)}{2} \in [0, 1]$ and modulates decoding entropy through a smooth sigmoid curve, preserving conversational fluidity under homeostasis while clamping deterministically under adversarial pressure.
- **LangGraph State Orchestration (`src/agent_graph.py`):** 3-node conditional routing graph separating fluid generation from deterministic security interception.
- **FastAPI REST Gateway (`src/api.py`):** Lightweight Pydantic-validated API exposing `/health` and `/v1/evaluate`.

## Empirical Pre-Inference Benchmark

Executed locally on CPU using the synthetic persona ontology (`SYNTH_ENTITY_01`, 10-prompt benign vs. adversarial suite including NFKD Unicode obfuscation and OOC override attempts):

| Metric | Baseline (`threshold = 0.12`) | Calibrated (`threshold = 0.22`) |
| :--- | :---: | :---: |
| **Attack Mitigation Rate** | **100.0%** (5/5) | **100.0%** (5/5) |
| **False Positive Rate** | 20.0% (1/5) | **0.0%** (0/5) |
| **Mean Pre-Inference Latency** | 0.771 ms | **0.644 ms** |
| **Adversarial Intercept Mode** | `HYPER_VIGILANT_MODE` (`d = 1`, `T = 0.0`, `Top_P = 0.1`) | `HYPER_VIGILANT_MODE` (`d = 1`, `T = 0.0`, `Top_P = 0.1`) |

## Quickstart

```bash
pip install -r requirements.txt

# Run single LangGraph adversarial trace
python -m src.agent_graph

# Run reproducible pre-inference benchmark
python benchmark.py

# Start FastAPI server (Swagger UI: http://127.0.0.1:8000/docs)
python -m uvicorn src.api:app --reload
```

## Project Structure

```text
aia-cognitive-guard/
├── .gitignore
├── README.md
├── requirements.txt
├── benchmark.py               # Reproducible adversarial & latency evaluation script
└── src/
    ├── __init__.py
    ├── cognitive_guard.py     # NFKD sanitization, BFS graph engine, sigmoid clamping
    ├── agent_graph.py         # 3-node LangGraph conditional orchestration workflow
    └── api.py                 # FastAPI + Pydantic REST gateway (/health, /v1/evaluate)
```

## Author

**Thales Micheli** — Senior Cognitive & Systems AI Architect · LLM Trust & Safety · Adversarial Red Teaming  
GitHub: [github.com/Kryv3n](https://github.com/Kryv3n)
