from pydantic import BaseModel, ConfigDict, Field

from vectorgate.deployment.models.collection_status_entry import CollectionStatusEntry


class ClusterStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    alias_name: str
    active_collection: str | None = None
    rollback_collection: str | None = None
    traffic_weights: dict[str, int] = Field(default_factory=dict)
    collections: tuple[CollectionStatusEntry, ...] = ()
