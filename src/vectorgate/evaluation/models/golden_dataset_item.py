from typing import Final

from pydantic import BaseModel, ConfigDict, field_validator


class GoldenDatasetItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str
    expected_doc_ids: tuple[str, ...]

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        stripped: Final[str] = value.strip()
        if not stripped:
            raise ValueError("query must be a non-empty string.")
        return stripped

    @field_validator("expected_doc_ids")
    @classmethod
    def validate_expected_doc_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("expected_doc_ids must contain at least one document ID.")
        cleaned: Final[tuple[str, ...]] = tuple(doc_id.strip() for doc_id in value)
        if any(not doc_id for doc_id in cleaned):
            raise ValueError("expected_doc_ids must not contain blank document IDs.")
        return cleaned
