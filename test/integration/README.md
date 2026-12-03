# Sandbox integration tests (vantage6 5.x)

These tests run the algorithm end-to-end on a real vantage6 5.x network: a
`v6 sandbox` on Kubernetes, one session dataframe per node built from the
CSVs in `test/gaussian/` by a data-extraction step, and `glm` tasks whose
results are compared against a centralised statsmodels fit on the same rows.

## What is covered

- the sandbox comes up, every node is online at the HQ, and the HQ, chart
  and client versions match;
- the algorithm image builds, runs, and is present in the cluster;
- a session dataframe is created per node (the extraction task's runs);
- a `glm` central task completes with exactly one result, and its coefficients
  **and** standard errors match a pooled statsmodels fit on the three
  per-node CSVs (rel 1e-5, bounded by the algorithm's 6-significant-digit
  final output), with `num_observations` equal to the total row count;
- invalid input (unknown family, unknown column) fails the task.

## Prerequisites

Docker, kind, kubectl, helm, and a vantage6 5.x CLI (`v6` on the PATH, or
set `VANTAGE6_CLI`). The project environment provides the CLI:
`uv sync --frozen --group integration` installs `vantage6` 5.1.x, whose `v6`
is used by default.

## Running

Create a cluster once (the existing cluster works too, as long as it has the
four port mappings and the `local-storage` StorageClass):

    test/integration/setup-kind.sh            # creates kind cluster v6sandbox

Then:

    uv sync --frozen --group integration
    uv run pytest test/integration -q -rs                          # skips without a cluster
    REQUIRE_INTEGRATION_TESTS=1 uv run pytest test/integration -q -rs   # must not skip

A run creates and removes the sandbox `ci-test` (override with
`VANTAGE6_SANDBOX_NAME`); nothing of another sandbox's is touched, and after
a run nothing named `vantage6-<name>-` is left in the cluster. Without a
reachable cluster the tests skip locally and fail when `CI` or
`REQUIRE_INTEGRATION_TESTS` is set.

`uv run pytest test/test.py -v` (the unit tests, MockNetwork) is unaffected.
Note that a bare `uv run pytest` collects nothing on the base revision
(`test.py` does not match pytest's default file pattern); with these tests
present it collects `test/integration`, which skips without a cluster.

## Headless login

The 5.x client logs in through Keycloak's device flow and opens the
verification URL with `webbrowser.open()`, which honours `$BROWSER`. The
suite points `BROWSER` at a wrapper around `device_login_approver.py` that
approves the login by scraping Keycloak's forms (set `VANTAGE6_BROWSER` to
use your own).

## Work-arounds for vantage6 5.1.0 bugs

Each is marked in the code with the version it is for:

- `v6 sandbox new --add-dataset` raises `IndexError` — the datasets are
  attached to the node configs directly after `new`;
- `sandbox new --extra-node-config` is merged at the top level instead of
  under `node`, so it has no effect on the node policies — the policy is
  merged under `node` directly;
- the node config file is the helm values file baked into the pod at install
  time — the node releases are reinstalled after the configs are edited;
- dataset labels become part of Kubernetes PV/PVC names, so they must be
  lowercase RFC 1123;
- uwsgi sizes a table by `RLIMIT_NOFILE` — `setup-kind.sh` caps containerd in
  the kind node at 1048576;
- the charts default to the moving `:uluru` image tag — the four infra images
  and the chart are pinned to the CLI's version.
