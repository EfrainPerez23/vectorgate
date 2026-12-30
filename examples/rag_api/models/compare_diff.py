from pydantic import BaseModel, ConfigDict


class CompareDiff(BaseModel):
    model_config = ConfigDict(frozen=True)

    top1_changed: bool
    shared_doc_ids: list[str]
    left_only_doc_ids: list[str]
    right_only_doc_ids: list[str]
