from pydantic import BaseModel, ConfigDict


class PruneResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias_name: str
    keep: int
    deleted_collections: tuple[str, ...] = ()
    protected_collections: tuple[str, ...] = ()
    kept_collections: tuple[str, ...] = ()
