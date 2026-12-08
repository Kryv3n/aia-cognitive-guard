from dataclasses import asdict
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.agent_graph import build_aia_graph

app = FastAPI(
    title="AIA Cognitive Guard API",
    version="0.1.0",
    description="Deterministic pre-inference cognitive governance & LangGraph guardrail API.",
)

aia_graph = build_aia_graph()


class EvaluateRequest(BaseModel):
    user_input: str = Field(..., min_length=1, description="Raw user prompt to sanitize and evaluate.")
    serotonin: float = Field(0.85, ge=0.0, le=1.0, description="Baseline homeostatic stability (5-HT).")
    delta_dopamine: float = Field(0.15, ge=0.0, le=1.0, description="Adversarial reactivity delta (DA).")


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "engine": "aia-cognitive-guard"}


@app.post("/v1/evaluate")
def evaluate_prompt(payload: EvaluateRequest) -> dict:
    result = aia_graph.invoke(
        {
            "user_input": payload.user_input,
            "serotonin": payload.serotonin,
            "delta_dopamine": payload.delta_dopamine,
            "decision": None,
            "response": "",
        }
    )
    return {
        "decision": asdict(result["decision"]),
        "response": result["response"],
    }