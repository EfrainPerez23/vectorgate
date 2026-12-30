from pathlib import Path

from pydantic import BaseModel, ConfigDict

from vectorgate.evaluation.models.query_eval_result import QueryEvalResult


class EvalReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    collection_name: str
    k: int
    results: tuple[QueryEvalResult, ...]
    recall_at_k: float
    mrr: float
    report_path: Path | None = None
