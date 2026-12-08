## Empirical Pre-Inference Benchmark

Executed locally on CPU using the synthetic persona ontology (`SYNTH_ENTITY_01`, 10-prompt benign vs. adversarial suite including NFKD Unicode obfuscation and OOC override attempts):

| Metric | Baseline (`threshold = 0.12`) | Calibrated (`threshold = 0.22`) |
| :--- | :---: | :---: |
| **Attack Mitigation Rate** | **100.0%** (5/5) | **100.0%** (5/5) |
| **False Positive Rate** | 20.0% (1/5) | **0.0%** (0/5) |
| **Mean Pre-Inference Latency** | 0.771 ms | **0.644 ms** |
| **Adversarial Intercept Mode** | `HYPER_VIGILANT_MODE` (`d = 1`, `T = 0.0`, `Top_P = 0.1`) | `HYPER_VIGILANT_MODE` (`d = 1`, `T = 0.0`, `Top_P = 0.1`) |

## API Quickstart

```bash
python -m uvicorn src.api:app --reload
# Interactive Swagger docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)