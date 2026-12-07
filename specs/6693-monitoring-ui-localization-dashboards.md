# Test Plan: Monitoring UI Localization and Focused Dashboards (v2.4)

Status: Designed
Type: Feature

## Summary
GPUStack issue #6693 asks for a better monitoring experience in v2.4.
This plan covers the two Native UI scenarios selected for this round:
S1, Chinese and English localization of the monitoring views, and
S2, focused Native UI dashboards with a curated core metric set and a
kept Grafana deep-link. Coverage is at the e2e-ui layer only.
The feature is not implemented yet; the issue is open on the v2.4.0
milestone. These cases are forward-looking and will fail until the
UI lands them.

Source: <https://github.com/gpustack/gpustack/issues/6693>

## Motivation
### Why this needs testing
The Native UI monitoring views are English-only today. Customers in
China need a full Chinese experience. A curated Native UI dashboard
must show exactly the core metrics, and it must keep a working link
to Grafana for deeper analysis. The risk belongs to the end user who
operates deployments. Success is measurable: every visible string on
monitoring views matches the selected locale, and the focused
dashboard contains exactly the declared core cards plus a working
Grafana link.

### Out of scope
- Backend API and query semantics, already covered by
  `tests/monitoring/` and `tests/routes/`. Deferred; the user will
  confirm this layer separately.
- Grafana dashboard content and Grafana's own UI. Grafana is an
  external product; only the outbound link is checked.
- Scenarios S3 (related resource metrics) and S4 (consistent
  coverage) from issue #6693. Deferred; the user will confirm them
  separately.
- Metric data correctness. The e2e-ui layer checks rendering, not
  Prometheus values.

## Risk analysis
- Partial localization → a monitoring page mixes Chinese and English
  strings; the worst visible defect for the target customers.
- Raw i18n keys rendered → a missing translation ships as
  `monitoring.chart.ttft` instead of a title.
- Curated set drift → the focused dashboard silently adds or loses a
  core card; users stop trusting it against Grafana.
- Broken Grafana link → the escape hatch for deeper analysis loses
  the resource or the time window, so users must rebuild the query.
- Locale switch leaks → after switching to English, some charts keep
  Chinese strings because they were rendered before the switch.

## Test strategy
One level: e2e-ui. The local e2e-ui pilot in this repository uses the
`e2e` framework with `@e2e-dev/web`, a CDP-attached Chrome, and a live
GPUStack instance with at least one deployed model producing metrics.
The pilot directory is currently local-only and gitignored; see Open
Questions. The deterministic lane (locator-only, zero model calls) is
the primary lane; the pilot showed locator-only tests are stable and
complete in seconds. Agent-tagged tests stay optional and exploratory.
All locale assertions are deterministic text checks against the UI
project's locale files.

## Test-case inventory

### TC1 — Deployment monitoring renders fully in Chinese
Open a deployment's Monitoring view with the UI in zh-CN. Oracle:
every chart title, axis label, filter label, and empty-state string
on the view is Chinese; no English string and no raw i18n key is
visible. Level: e2e-ui deterministic.

### TC2 — Deployment monitoring renders fully in English
The same view with the UI in en-US. Oracle: all strings are English;
no Chinese string and no raw i18n key is visible. Level: e2e-ui
deterministic.

### TC3 — Worker and GPU detail monitoring follow the locale
Open a Worker detail view and a GPU detail view in both locales.
Oracle: the monitoring sections follow the selected locale, same
rules as TC1/TC2. Level: e2e-ui deterministic.

### TC4 — Locale switch re-renders loaded charts
Load a monitoring view in zh-CN, then switch the UI to en-US without
restarting. Oracle: every previously rendered chart re-renders in
English; no stale Chinese string remains. Level: e2e-ui deterministic.

### TC5 — Focused dashboard shows exactly the curated core set
Open the focused monitoring view for a deployment. Oracle: the
rendered cards match the declared curated core metric list exactly,
one card each, no extra Grafana-only card. The list is pinned from
the UI implementation once it lands (see Open Questions). Level:
e2e-ui deterministic.

### TC6 — Grafana deep-link keeps resource and time window
From the focused dashboard, follow the Grafana link. Oracle: the
link navigates to the Grafana dashboard for the same resource and
carries the selected time window in its parameters. Level: e2e-ui
deterministic.

### TC7 — Empty and unsupported states are localized
On a curated card with no data (for example a fresh deployment
without traffic), the empty or unsupported state renders in the
selected locale and never as a raw key or a zero. Level: e2e-ui
deterministic.

## Acceptance criteria
1. TC1 through TC4 pass: no monitoring view leaks the other locale
   or a raw i18n key, in both directions.
2. TC5 passes: the focused dashboard's cards equal the declared
   curated set, no more and no fewer.
3. TC6 passes: the Grafana link opens the matching dashboard with
   the same time window.
4. TC7 passes: no-data states render localized, never as raw keys.
5. All cases run in the deterministic lane with zero model calls.

## Boundaries
- **Always:** verify both zh-CN and en-US for every monitoring view
  under test; check for raw i18n keys; run against a live instance
  with a deployed model that produces metrics; keep secrets in the
  framework credentials block.
- **Ask first:** adding scenarios S3/S4; adding the backend API or
  Grafana layers; changing configuration of the shared test
  instance; adding new credentials.
- **Never:** commit real secrets; submit arbitrary PromQL from the
  UI; test Grafana's own interface; assert Prometheus data
  correctness from the e2e-ui layer; edit the UI project from this
  repository.

## Automation Plan
> TODO — completed by `my-plan`.

## Execution Plan
> TODO — completed by `my-plan`.

## Open Questions
1. The curated core metric list for TC5 is not defined yet. Pin it
   from the UI implementation when issue #6693 lands, then freeze
   the expected card list in the test.
2. Locale file locations and stable selectors live in the separate
   UI project. Confirm the exact expected strings and selectors at
   automation time.
3. The e2e-ui pilot directory in this repository is gitignored and
   uncommitted. Decide where the automated cases live before
   automation: un-ignore and commit the e2e-ui directory, or place
   the tests elsewhere under version control.
4. The pilot runs against a shared instance (192.168.50.17). Confirm
   whether these cases target that instance or a CI-provided one.
5. Deferred scope reminder: the backend API layer, the Grafana
   layer, and scenarios S3/S4 await the user's confirmation. Raise
   this again when the e2e-ui lane is done.
