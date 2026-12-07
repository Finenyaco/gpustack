# Test Plan: Monitoring Backend API for the v2.4 Monitoring Experience

Status: Designed
Type: Feature

## Summary
GPUStack issue #6693 asks for a better monitoring experience in v2.4.
A companion plan covers the Native UI layer (localization and focused
dashboards). This plan covers the backend layer of the same issue: the
monitoring API surface that the Native UI consumes. Four areas are in
scope. S2-backend: the curated chart declarations in
`gpustack/assets/monitoring-queries.yaml` and the Grafana deep-link
redirects. S3-backend: deployment-to-GPU/host association through
`GET /models/{id}/resource-metrics`. S4-backend: consistent coverage
across the model, worker, GPU and benchmark endpoints. Cross-cutting:
the semantic invariants the UI relies on, such as missing-never-zero
and tenant authorization. Coverage runs at two levels: the existing
pytest layer with a mocked Prometheus boundary, and a live e2e lane
against a real instance with Prometheus and a deployed model.

Source: <https://github.com/gpustack/gpustack/issues/6693>
Companion plan: `specs/6693-monitoring-ui-localization-dashboards.md`

## Motivation
### Why this needs testing
The Native UI scenarios of issue #6693 stand on backend contracts.
The focused dashboard can only curate metrics that the API delivers
with stable keys and honest status semantics. The related-resources
view is only useful if the deployment association returns exactly the
GPUs and hosts that run the deployment, degraded but truthful on
vGPU partitions. Consistent coverage fails silently when one module
validates windows differently or fills gaps with zeros. The risk
belongs to the end user who operates deployments, and to the UI
that renders these responses. Success is measurable: every endpoint
keeps its declared contract under a mocked Prometheus, and the same
contracts hold on a live instance with real traffic.

### Out of scope
- Localization of UI strings. Chart `description` fields in
  `monitoring-queries.yaml` are developer documentation, not
  translation keys. Covered by the companion UI plan.
- Grafana dashboard content and Grafana's own UI. Only the outbound
  redirect contract is checked.
- Worker-side metric collection, version mappings and unit
  conversion. Covered by `tests/worker/`.
- Benchmark-internal monitoring semantics (phase bounds, archive
  replay), except the PD key parity case.

## Risk analysis
- Cross-tenant association leak → a deployment's resource-metrics
  returns GPUs or instances of another org; a data leak, the worst
  outcome.
- Zero-filled gaps → missing engine metrics render as zero load;
  operators trust a flat line and miss an outage.
- Wrong deployment association → the related-resources view shows a
  neighbor workload's GPU; every decision made from it is wrong.
- Deep-link drift → the Grafana redirect loses the resource identity
  or the time window; the escape hatch from the focused dashboard
  breaks.
- Coverage drift across modules → one endpoint family accepts a
  window another rejects, or one module invents a status value;
  the UI cannot render consistently.
- Silent status collapse → `unsupported` rendered as `no_data`
  hides a capability limit (vGPU, engine gap) as missing data.

## Test strategy
Two levels. The primary level is the existing pytest suite:
`tests/monitoring/` mirrors the collectors, `tests/routes/` covers
the HTTP boundary, both with Prometheus mocked at the client
boundary — no network, no database, no GPU. Several cases extend or
guard existing tests rather than adding new ones; the case text
names the anchor. The second level is a live e2e lane in the
repository's pytest e2e framework: a real GPUStack instance with
Prometheus, Grafana and at least one deployed model producing
traffic. In this working copy the framework's directory is present
but not tracked upstream; its committed location is an open
question below. The e2e lane proves the contracts that mocks cannot:
real scrape identity, real association after scheduling, and real
redirect targets. Exploratory testing stays around vGPU degradation
and PD role behavior on real hardware.

## Test-case inventory

### TC1 — Curated chart declarations resolve completely
Every chart under `charts:` in `monitoring-queries.yaml` resolves
its metric keys to declared metrics with valid profiles. Metrics
marked `derived_in_ui` are never evaluated server-side. Oracle:
`get_query_config()` validation plus chart-to-metric resolution;
unknown references fail closed. Level: unit. Extends
`tests/monitoring/test_config.py`.

### TC2 — Section selection returns only the requested family
`GET /models/{id}/metrics?section=llm|pd` returns only that
section's metric keys. Full-window summaries keep all four
statistics regardless of the `statistic` parameter. Level: unit
route test, extending `tests/routes/test_model_metrics_endpoint.py`.

### TC3 — Model Grafana deep-link carries identity and time window
`GET /models/{id}/dashboard` with explicit `start`/`end` 302s to
the configured dashboard UID with `from`/`to` matching the requested
bounds. Unconfigured Grafana settings yield a 4xx, never a redirect.
A foreign model is rejected before any redirect. Level: unit.
Guards `tests/routes/test_model_dashboard_route.py`.

### TC4 — Worker and GPU deep-links carry slot and time window
`/workers/{id}/monitoring-dashboard` and
`/gpu-devices/{id}/monitoring-dashboard` 302 with `var-worker_name`,
the inventory GPU slot and exact `from`/`to`. Ambiguous GPU identity
fails with a 4xx. An unreadable cluster name is never leaked into
the URL. Level: unit. Guards
`tests/monitoring/test_resources.py::test_grafana_redirect_preserves_time_and_legacy_inventory_slot`.

### TC5 — Resource-metrics associates exactly the deployment's devices
`GET /models/{id}/resource-metrics` returns history only for the
devices and workers hosting the deployment's authorized instances.
Unrelated workers and GPUs are never queried. Level: unit. Guards
`tests/monitoring/test_resources.py::test_associations_include_distributed_gpu_and_exclude_other_worker`.

### TC6 — vGPU partition degradation stays explicit
On partitioned GPUs, member gaps stay missing with named gaps.
Parent sensors are not queried. No zero-fill and no ordinal
fallback. Level: unit. Guards
`tests/monitoring/test_hardware.py::test_partition_parent_sensors_are_not_queried_or_returned`
and `test_all_devices_keeps_missing_and_partition_members_without_claiming_zero`.

### TC7 — Device selection contract is validated before Prometheus
An invalid or foreign `device_id` is rejected before any Prometheus
call. `all_devices=true` queries every authorized GPU in bounded
batches; the query count does not grow with the device count.
Conflicting selection is rejected. Level: unit.

### TC8 — Cross-tenant placements are excluded from associations
Placements on workers not visible to the caller are excluded from
association metadata and allocation counts. A read-only member
cannot enumerate deployments through the resource endpoints.
Level: unit route test.

### TC9 — Live: association follows scheduling
On a live instance, a deployment with traffic returns GPU and host
series whose timestamps lie inside the requested window. After
scaling the deployment to a second worker, the association includes
the new worker's GPU within one scrape interval. Level: e2e live.

### TC10 — Deployment endpoint family shares one guard
`/metrics`, `/resource-metrics`, `/monitoring-capabilities` and
`/dashboard` on a model all require a user principal and the org
owner role. A SYSTEM principal is rejected. Capabilities never
expose global storage contents. Level: unit route test.

### TC11 — Window validation is consistent per module
Model endpoints enforce the 5-minute minimum fixed range. Worker
and GPU fixed ranges accept 1 ms to 7 days. Invalid ranges fail
before any Prometheus call. Capabilities advertise the minimum that
matches the UI time editor. Level: unit.

### TC12 — Status semantics are consistent and honest
`no_data` and `unsupported` stay distinct across model, worker and
GPU responses. A supported metric without observations stays
`no_data`, never zero. Declared engine gaps (for example the SGLang
prefill histogram, Ascend Mooncake transfer counters) stay
`unsupported`. Level: unit.

### TC13 — Deployment and Benchmark PD keys are identical
Model and benchmark runtime responses expose the same PD metric
keys with role-qualified series. A missing role is never filled by
substituting the other role. Level: unit. Guards
`tests/monitoring/test_pd_handoff.py`.

### TC14 — Live: every module's endpoint answers on real data
On a live instance with a deployed model, the deployment metrics,
resource-metrics, worker metrics and GPU metrics endpoints each
return 200 with the declared response envelope. Level: e2e live.

### TC15 — Missing never becomes zero
An engine that does not export a metric yields a missing series or
`no_data`. With Prometheus unavailable, responses keep named gaps
and real snapshots. No endpoint fabricates a zero. Level: unit.

### TC16 — Histogram +Inf censoring is honest
A quantile that would estimate inside the `+Inf` bucket returns
`value: null` with a `lower_bound`; trend points are null with
matching `lower_bounds`. Avg stays independent of the censored
quantile. Level: unit. Guards
`tests/monitoring/test_histogram_bounds.py`.

### TC17 — Ingress metrics stay Avg-only and service-scoped
A role or instance filter cannot relabel service-wide ingress
series. Duplicate scrapes are deduplicated before durations and
counts are summed. Only `avg` is exposed. Level: unit. Guards
`tests/monitoring/test_ingress.py`.

### TC18 — Authorization invariant sweep
Every monitoring route rejects non-user principals, foreign-org
reads and worker-runtime allowlist confusion. Invalid identifiers
fail before any database or Prometheus access. Level: unit route
test. Guards `tests/routes/test_metrics_authorization.py`.

### TC19 — Live: history is not attributed across identities
After a model is deleted, its monitoring endpoints return 404 or
`no_data`, never stale series. After a redeploy, the new instance
identity does not inherit the old instance's history. Level: e2e
live.

### TC20 — Live: Grafana deep-link resolves
On a configured live instance, following `/models/{id}/dashboard`
yields a 302 whose Location carries the dashboard UID and the
selected `from`/`to`. The link reaches Grafana. Grafana's own UI
is out of scope. Level: e2e live.

## Acceptance criteria
1. TC1–TC8, TC10–TC13, TC15–TC18 pass at the unit level with
   Prometheus mocked at the client boundary.
2. No unit case requires network, a real database or a real GPU.
3. TC9, TC14, TC19, TC20 pass on the live e2e instance.
4. Every monitoring endpoint in scope rejects unauthorized callers
   before touching Prometheus (TC8, TC10, TC18).
5. No case in the suite asserts a zero where the source data is
   missing (TC6, TC12, TC15).

## Boundaries
- **Always:** filter every query by the authorized tenant context;
  reject invalid input before Prometheus; keep missing data missing;
  mock at the Prometheus client boundary in the unit level; follow
  the repo's async test conventions.
- **Ask first:** adding the Grafana content layer; changing the
  shared e2e instance configuration; adding scenarios beyond issue
  #6693; touching worker-side collection or version mappings.
- **Never:** submit arbitrary PromQL from a test through the API;
  zero-fill missing observations; commit real secrets or instance
  credentials; assert Grafana's own UI; edit released migrations to
  add monitoring columns.

## Automation Plan
> TODO — completed by `my-plan`.

## Execution Plan
> TODO — completed by `my-plan`.

## Open Questions
1. The curated core metric list for the focused dashboard is not
   defined yet. When the UI lands it, confirm that every curated
   key is declared in `monitoring-queries.yaml`; TC1 then pins the
   exact set.
2. The e2e lane needs a live instance with Prometheus and Grafana.
   Confirm whether it targets the shared instance used by the UI
   pilot or a CI-provided one.
3. The pytest e2e framework's directory exists in this working copy
   but is not tracked upstream on `main`. Confirm its committed
   location before automation, the same decision the companion UI
   plan carries for its own pilot.
4. vGPU hardware is not available to the unit level. Decide whether
   exploratory vGPU coverage runs on the shared instance or stays
   a manual checklist.
5. Several unit cases guard existing tests. At automation time,
   decide case by case whether to extend the anchored file or add a
   new module beside it.
