"""Server-side runner catalog injection for release runs.

A candidate catalog must drive the server itself, not only pytest's
local resolution: the release run writes the catalog as the server's
custom ``built-in-backend`` source and waits until the stored document's
canonical hash equals the candidate's. Only then may models deploy —
otherwise the run would silently select runners from the built-in
catalog and produce a PASS that proves nothing about the candidate.
"""

import json
import time

from e2e.utils.catalog_plan import (
    RUNNER_KIND,
    catalog_sha256,
)

# The PUT replaces the whole source configuration; the official refresh
# cadence is parked at 0 so no background refresh can swap the document
# mid-run.
INJECTION_TIMEOUT = 180
INJECTION_INTERVAL = 3


class CatalogInjectionError(RuntimeError):
    """The candidate catalog could not be made effective on the server."""


def inject_runner_catalog(
    client,
    content: str,
    expected_sha256: str,
    timeout: int = INJECTION_TIMEOUT,
    interval: int = INJECTION_INTERVAL,
) -> dict:
    """Make the server serve exactly the candidate runner catalog.

    Args:
        client: GPUStack API client of the release server.
        content: Candidate catalog JSON text.
        expected_sha256: Canonical SHA256 the server content must reach.
        timeout: How long to wait for the stored document to match.
        interval: Poll interval in seconds.

    Returns:
        Evidence dict for the manifest provenance block.

    Raises:
        CatalogInjectionError: The document never matched (or the write
            failed); the caller must stop before model deployment.
    """
    body = {
        "remote_enabled": True,
        "custom": {"source_type": "file", "content": content},
        "official": {"auto_update_hours": 0},
    }
    try:
        client.put_ota_source(RUNNER_KIND, body)
    except Exception as exc:
        raise CatalogInjectionError(f"PUT {RUNNER_KIND} failed: {exc}") from exc

    deadline = time.monotonic() + timeout
    last = None
    while True:
        try:
            config = client.get_ota_source(RUNNER_KIND)
        except Exception as exc:
            raise CatalogInjectionError(f"GET {RUNNER_KIND} failed: {exc}") from exc
        custom = (config or {}).get("custom") or {}
        server_content = custom.get("content") or ""
        last = {
            "delivery": "custom-runner-source",
            "expected_sha256": expected_sha256,
            "server_sha256": "",
            "entry_count": 0,
        }
        if server_content:
            try:
                entries = json.loads(server_content)
            except json.JSONDecodeError:
                entries = None
            if isinstance(entries, list):
                actual = catalog_sha256(entries)
                last["server_sha256"] = actual
                last["entry_count"] = len(entries)
                if actual == expected_sha256:
                    return last
        if time.monotonic() >= deadline:
            raise CatalogInjectionError(
                f"Server runner catalog did not reach the candidate hash "
                f"within {timeout}s: expected {expected_sha256}, "
                f"last seen {last}"
            )
        time.sleep(min(interval, max(deadline - time.monotonic(), 0.001)))
