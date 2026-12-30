from collections.abc import Callable
from pathlib import Path
from subprocess import run
from sys import argv, executable
from sys import exit as sys_exit
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Final
from urllib.error import URLError
from urllib.request import Request, urlopen

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from vectorgate.config import VectorGateConfig, load_config
from vectorgate.config.services.dotenv_loader import load_dotenv_if_present
from vectorgate.deployment import ALIASES_STATE_KEY
from vectorgate.embeddings import EmbeddingProvider, get_embedding_provider
from vectorgate.evaluation import EVALUATIONS_STATE_KEY
from vectorgate.storage import JsonStateStore
from vectorgate.vectorstores import VectorStoreFactory, VectorStoreProvider

DEMO_ALIAS: Final[str] = "prod_rag"
DEMO_COLLECTIONS: Final[tuple[str, ...]] = ("docs_v1", "docs_v2-bad", "docs_v2-good")
DEMO_DOCS_DIR: Final[Path] = Path("docs")
DEMO_DATASET_PATH: Final[Path] = Path("evals/golden_dataset.json")
DEMO_PROBE_QUERY: Final[str] = "How do I rotate the database credentials?"
HEALTH_TIMEOUT_SECONDS: Final[float] = 3.0
V2_GOOD_MARKER: Final[str] = (
    "[v2-good release] Automated zero-downtime credential rotation enabled."
)
_DEGRADED_DOC_CONTENT: Final[str] = (
    "# Placeholder Notes\n\n"
    "This file contains unrelated office lunch menu notes: sandwiches, soup, and salad.\n"
)


def prepare_demo_corpora(source_docs: Path, workspace: Path) -> tuple[Path, Path]:
    v2_bad_dir: Final[Path] = workspace / "docs_v2_bad"
    v2_good_dir: Final[Path] = workspace / "docs_v2_good"
    v2_bad_dir.mkdir(parents=True, exist_ok=True)
    v2_good_dir.mkdir(parents=True, exist_ok=True)

    (v2_bad_dir / "unrelated-notes.md").write_text(
        _DEGRADED_DOC_CONTENT, encoding="utf-8"
    )

    for doc_file in sorted(source_docs.glob("*.md")):
        original: Final[str] = doc_file.read_text(encoding="utf-8")
        upgraded: Final[str] = f"{V2_GOOD_MARKER}\n\n{original}"
        (v2_good_dir / doc_file.name).write_text(upgraded, encoding="utf-8")

    return v2_bad_dir, v2_good_dir


def verify_live_retrieval(
    *,
    v1_snapshot: str,
    after_blocked_snapshot: str,
    after_v2_good_snapshot: str,
    after_rollback_snapshot: str,
) -> None:
    if after_blocked_snapshot != v1_snapshot:
        raise AssertionError(
            "Expected live retrieval to remain unchanged on v1 after v2-bad was blocked."
        )
    if (
        after_v2_good_snapshot == v1_snapshot
        or V2_GOOD_MARKER not in after_v2_good_snapshot
    ):
        raise AssertionError(
            "Expected live retrieval to update with v2-good content after promotion."
        )
    if after_rollback_snapshot != v1_snapshot:
        raise AssertionError(
            "Expected live retrieval to revert to original v1 content after rollback."
        )


def check_qdrant_health(qdrant_url: str, api_key: str | None = None) -> None:
    health_url: Final[str] = f"{qdrant_url.rstrip('/')}/healthz"
    headers: Final[dict[str, str]] = {"api-key": api_key} if api_key else {}
    request: Final[Request] = Request(health_url, headers=headers)
    try:
        with urlopen(request, timeout=HEALTH_TIMEOUT_SECONDS) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"Qdrant at {qdrant_url} returned HTTP {response.status}. "
                    "Start local Qdrant with `make up`."
                )
    except (URLError, OSError) as exc:
        raise RuntimeError(
            f"Qdrant is unreachable at {qdrant_url} ({exc}). "
            "Start local Qdrant with `make up` before running `make demo`."
        ) from exc


def reset_demo_state(
    vector_store: VectorStoreProvider,
    state_path: Path | str,
    config: VectorGateConfig | None = None,
) -> None:
    if vector_store.capabilities.native_aliases:
        existing_aliases: Final[dict[str, str]] = vector_store.list_aliases()
        if DEMO_ALIAS in existing_aliases:
            vector_store.delete_alias(DEMO_ALIAS)

    for collection_name in DEMO_COLLECTIONS:
        if vector_store.collection_exists(collection_name):
            vector_store.delete_collection(collection_name)

    store: Final[JsonStateStore] = JsonStateStore(state_path, storage_config=config)
    try:
        raw_state = store.load()
    except ValueError:
        return
    if not raw_state:
        return

    aliases_map = raw_state.get(ALIASES_STATE_KEY)
    if isinstance(aliases_map, dict):
        aliases_map.pop(DEMO_ALIAS, None)

    evals_map = raw_state.get(EVALUATIONS_STATE_KEY)
    if isinstance(evals_map, dict):
        for collection_name in DEMO_COLLECTIONS:
            evals_map.pop(collection_name, None)

    store.save(raw_state)


def query_live_alias(
    *,
    vector_store: VectorStoreProvider,
    config: VectorGateConfig,
    alias_name: str = DEMO_ALIAS,
    query: str = DEMO_PROBE_QUERY,
    embedding_provider: EmbeddingProvider | None = None,
) -> str:
    provider: Final[EmbeddingProvider] = embedding_provider or get_embedding_provider(
        config
    )
    query_vector = provider.embed_queries([query])[0]
    target_collection: str | None = None
    if vector_store.capabilities.native_aliases:
        target_collection = vector_store.resolve_alias(alias_name) or alias_name
    else:
        store: Final[JsonStateStore] = JsonStateStore(
            config.state_path, storage_config=config
        )
        raw_state = store.load()
        aliases_map = raw_state.get(ALIASES_STATE_KEY, {})
        if isinstance(aliases_map, dict):
            alias_entry = aliases_map.get(alias_name)
            if isinstance(alias_entry, dict):
                active = alias_entry.get("active_collection")
                if isinstance(active, str) and active.strip():
                    target_collection = active
    if not target_collection:
        raise RuntimeError(
            f"Alias '{alias_name}' does not resolve to an active collection."
        )
    hits = vector_store.search(
        collection_name=target_collection,
        query_vector=query_vector,
        limit=1,
    )
    if not hits:
        raise RuntimeError(
            f"Live query against alias '{alias_name}' returned no points."
        )
    payload = hits[0].payload or {}
    return str(payload.get("text", ""))


def _default_cli_runner(args: list[str]) -> int:
    cli_bin: Final[Path] = Path(executable).with_name("vectorgate")
    command: Final[str] = str(cli_bin) if cli_bin.exists() else "vectorgate"
    prefix_args: Final[list[str]] = ["--local"] if "--local" in argv[1:] else []
    completed = run([command, *prefix_args, *args], check=False)
    return completed.returncode


def _run_and_assert_step(
    *,
    cli_runner: Callable[[list[str]], int],
    args: list[str],
    expected_exit_code: int,
    console: Console,
) -> None:
    cmd_display: Final[str] = "vectorgate " + " ".join(args)
    console.print(f"[bold cyan]$ {cmd_display}[/bold cyan]")
    actual: Final[int] = cli_runner(args)
    if actual != expected_exit_code:
        raise RuntimeError(
            f"Command '{cmd_display}' exited with {actual}, expected {expected_exit_code}."
        )


def _print_phase(console: Console, title: str) -> None:
    console.print()
    console.print(Panel(f"[bold]{title}[/bold]", border_style="blue"))


def _print_live_snippet(console: Console, label: str, text: str) -> None:
    first_line: Final[str] = text.strip().splitlines()[0] if text.strip() else "<empty>"
    console.print(
        f"[bold magenta]Live query ({label}):[/bold magenta] {escape(first_line)}",
        soft_wrap=True,
    )


def run_demo(
    *,
    config: VectorGateConfig | None = None,
    cli_runner: Callable[[list[str]], int] | None = None,
    console: Console | None = None,
) -> int:
    active_config: Final[VectorGateConfig] = config or load_config()
    runner: Final[Callable[[list[str]], int]] = cli_runner or _default_cli_runner
    out: Final[Console] = console or Console()
    start_time: Final[float] = perf_counter()

    if active_config.vector_store.provider == "qdrant":
        api_key: Final[str | None] = (
            active_config.qdrant.api_key.get_secret_value()
            if active_config.qdrant.api_key is not None
            else None
        )
        try:
            check_qdrant_health(active_config.qdrant.url, api_key=api_key)
        except RuntimeError as exc:
            out.print(f"[bold red]Error:[/bold red] {exc}")
            return 1

    vector_store: Final[VectorStoreProvider] = VectorStoreFactory(
        active_config
    ).create()
    reset_demo_state(
        vector_store=vector_store,
        state_path=active_config.state_path,
        config=active_config,
    )
    embedding_provider: Final[EmbeddingProvider] = get_embedding_provider(active_config)

    with TemporaryDirectory(prefix="vectorgate-demo-") as tmp_dir:
        v2_bad_dir, v2_good_dir = prepare_demo_corpora(DEMO_DOCS_DIR, Path(tmp_dir))

        _print_phase(out, "Phase 1: Build, Eval (PASS), and Promote v1 (Blue)")
        _run_and_assert_step(
            cli_runner=runner,
            args=["build", "--docs", str(DEMO_DOCS_DIR), "--version", "v1"],
            expected_exit_code=0,
            console=out,
        )
        _run_and_assert_step(
            cli_runner=runner,
            args=[
                "eval",
                "--collection",
                "docs_v1",
                "--dataset",
                str(DEMO_DATASET_PATH),
            ],
            expected_exit_code=0,
            console=out,
        )
        _run_and_assert_step(
            cli_runner=runner,
            args=["promote", "--alias", DEMO_ALIAS, "--to", "docs_v1"],
            expected_exit_code=0,
            console=out,
        )
        v1_snapshot = query_live_alias(
            vector_store=vector_store,
            config=active_config,
            embedding_provider=embedding_provider,
        )
        _print_live_snippet(out, "after v1 promote", v1_snapshot)

        _print_phase(
            out, "Phase 2: Build Degraded v2-bad, Eval (FAIL), and Block Promote"
        )
        _run_and_assert_step(
            cli_runner=runner,
            args=["build", "--docs", str(v2_bad_dir), "--version", "v2-bad"],
            expected_exit_code=0,
            console=out,
        )
        _run_and_assert_step(
            cli_runner=runner,
            args=[
                "eval",
                "--collection",
                "docs_v2-bad",
                "--dataset",
                str(DEMO_DATASET_PATH),
            ],
            expected_exit_code=1,
            console=out,
        )
        _run_and_assert_step(
            cli_runner=runner,
            args=["promote", "--alias", DEMO_ALIAS, "--to", "docs_v2-bad"],
            expected_exit_code=1,
            console=out,
        )
        after_blocked_snapshot = query_live_alias(
            vector_store=vector_store,
            config=active_config,
            embedding_provider=embedding_provider,
        )
        _print_live_snippet(out, "after v2-bad blocked", after_blocked_snapshot)

        _print_phase(
            out, "Phase 3: Build Upgraded v2-good, Eval (PASS), and Atomic Switch"
        )
        _run_and_assert_step(
            cli_runner=runner,
            args=["build", "--docs", str(v2_good_dir), "--version", "v2-good"],
            expected_exit_code=0,
            console=out,
        )
        _run_and_assert_step(
            cli_runner=runner,
            args=[
                "eval",
                "--collection",
                "docs_v2-good",
                "--dataset",
                str(DEMO_DATASET_PATH),
            ],
            expected_exit_code=0,
            console=out,
        )
        _run_and_assert_step(
            cli_runner=runner,
            args=["promote", "--alias", DEMO_ALIAS, "--to", "docs_v2-good"],
            expected_exit_code=0,
            console=out,
        )
        after_v2_good_snapshot = query_live_alias(
            vector_store=vector_store,
            config=active_config,
            embedding_provider=embedding_provider,
        )
        _print_live_snippet(out, "after v2-good promote", after_v2_good_snapshot)

        _print_phase(out, "Phase 4: Instant Rollback to v1 and Final Status")
        _run_and_assert_step(
            cli_runner=runner,
            args=["rollback", "--alias", DEMO_ALIAS],
            expected_exit_code=0,
            console=out,
        )
        after_rollback_snapshot = query_live_alias(
            vector_store=vector_store,
            config=active_config,
            embedding_provider=embedding_provider,
        )
        _print_live_snippet(out, "after rollback", after_rollback_snapshot)
        _run_and_assert_step(
            cli_runner=runner,
            args=["status", "--alias", DEMO_ALIAS],
            expected_exit_code=0,
            console=out,
        )

    verify_live_retrieval(
        v1_snapshot=v1_snapshot,
        after_blocked_snapshot=after_blocked_snapshot,
        after_v2_good_snapshot=after_v2_good_snapshot,
        after_rollback_snapshot=after_rollback_snapshot,
    )

    elapsed: Final[float] = perf_counter() - start_time
    out.print(
        Panel(
            f"[bold green]Demo completed in {elapsed:.1f}s[/bold green] — "
            "live retrieval verified: v1 -> unchanged (blocked) -> v2-good -> reverted to v1.",
            border_style="green",
        )
    )
    return 0


if __name__ == "__main__":
    if "--local" not in argv[1:]:
        load_dotenv_if_present()
    sys_exit(run_demo())
