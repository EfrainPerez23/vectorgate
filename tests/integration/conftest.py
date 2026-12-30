from typing import Final

from pytest import Item, mark

from examples.cloud_smoke.run_cloud_smoke import is_cloud_smoke_configured

CLOUD_INTEGRATION_FILENAME: Final[str] = "test_cloud_smoke_integration.py"


def pytest_collection_modifyitems(items: list[Item]) -> None:
    if not is_cloud_smoke_configured():
        return

    skip_local: Final = mark.skip(
        reason=(
            "Skipping local Docker Qdrant integration test while remote "
            "Qdrant Cloud credentials (QDRANT_URL + QDRANT_API_KEY) are active."
        )
    )
    for item in items:
        if item.path.name != CLOUD_INTEGRATION_FILENAME:
            item.add_marker(skip_local)
