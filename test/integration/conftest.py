"""
Fixtures for the sandbox integration tests on vantage6 5.x.

The network is a `v6 sandbox` on Kubernetes (not `v6 dev create-demo-network`
on Docker): the API URL and credentials come from the sandbox configuration
(Keycloak), the dataset reaches the algorithm through a session and a
data-extraction step, and tasks use the 5.x payload shape (`method=`,
`arguments=`, `databases=[...]`, `session=`).

Prerequisites (see README.md in this directory): Docker, a reachable
Kubernetes cluster, `kubectl`, `helm`, `kind` when the cluster is a kind
cluster, and a vantage6 5.x CLI (`v6` on the PATH or $VANTAGE6_CLI).
Kubernetes context and namespace come from $VANTAGE6_K8S_CONTEXT /
$VANTAGE6_K8S_NAMESPACE (defaults: the current kubectl context, namespace
"default").
"""

import json
import os
import pytest
from datetime import datetime, timezone
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from pathlib import Path

import docker

# The sandbox this suite creates and tears down. Only this sandbox's own
# files are ever removed — never another sandbox's, and never a developer's
# own configuration.
SANDBOX_NAME = os.environ.get("VANTAGE6_SANDBOX_NAME", "ci-test")

# NodePorts the sandbox exposes on localhost (vantage6.common.globals.Ports)
SANDBOX_PORTS = {"ui": 30760, "hq": 30761, "store": 30762, "auth": 30764}

# The algorithm package and image under test.
PKG_NAME = "v6-glm-py"

# One CSV per node: the upstream gaussian unit-test data, split as the node
# files a.csv / b.csv / c.csv.
NODE_DATASETS = {
    1: Path(__file__).parent.parent / "gaussian" / "a.csv",
    2: Path(__file__).parent.parent / "gaussian" / "b.csv",
    3: Path(__file__).parent.parent / "gaussian" / "c.csv",
}

REPO_ROOT = Path(__file__).resolve().parents[2]

# Environment variables that indicate a continuous integration environment;
# 'CI' is set by GitHub Actions and most other providers.
CI_ENVIRONMENT_VARIABLES = ("CI", "REQUIRE_INTEGRATION_TESTS")

SANDBOX_NAME_RE = re.compile(r"^[a-z0-9]([a-z0-9-]{0,14}[a-z0-9])?$")


def _running_in_ci():
    """Determine whether the tests are run in a CI environment."""
    return any(
        os.environ.get(variable, "").strip().lower() in ("1", "true", "yes")
        for variable in CI_ENVIRONMENT_VARIABLES
    )


def _skip_or_fail(reason):
    """Skip when run locally, but fail in a continuous integration environment.

    Infrastructure that cannot be set up on a developer's machine — Docker,
    a Kubernetes cluster or the vantage6 5.x CLI, for instance — is a reason
    to skip the integration tests. In continuous integration the same
    situation means the tests verify nothing whilst the run still reports
    success, which is why it is an error there.
    """
    if _running_in_ci():
        pytest.fail(reason, pytrace=False)
    pytest.skip(reason)


def _run(cmd, timeout=300):
    """Run a command, returning the CompletedProcess; raises on timeout."""
    return subprocess.run(cmd, timeout=timeout, capture_output=True, text=True)


def _validate_sandbox_name(name: str) -> None:
    """Validate the sandbox name once; clean-up is refused for anything else."""
    if not SANDBOX_NAME_RE.match(name):
        pytest.fail(
            f"Invalid sandbox name {name!r}: must match {SANDBOX_NAME_RE.pattern}",
            pytrace=False,
        )


INFRA_IMAGE_REGISTRY = os.environ.get(
    "VANTAGE6_INFRA_IMAGE_REGISTRY", "ghcr.io/vantage6/infrastructure"
)


def _browser_hook() -> None:
    """Make the device-flow login headless via the BROWSER environment variable.

    The 5.x client opens Keycloak's verification URL with webbrowser.open(),
    which honours $BROWSER. BROWSER is replaced with a wrapper script (a
    single executable path whose shebang is this suite's own interpreter, so
    `requests` is present) that approves the login by scraping Keycloak's
    forms. Set VANTAGE6_BROWSER to use your own browser hook instead.
    """
    if os.environ.get("VANTAGE6_BROWSER"):
        os.environ["BROWSER"] = os.environ["VANTAGE6_BROWSER"]
        return
    wrapper_dir = Path(tempfile.mkdtemp(prefix="v6-browser-"))
    shutil.copy(
        Path(__file__).parent / "device_login_approver.py",
        wrapper_dir / "device_login_approver.py",
    )
    wrapper = wrapper_dir / "browser-approve"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.path.insert(0, {str(wrapper_dir)!r})\n"
        "from device_login_approver import main\n"
        "sys.exit(main(sys.argv[1]))\n"
    )
    wrapper.chmod(0o755)
    os.environ["BROWSER"] = str(wrapper)


def _infra_image_args(chart_version: str) -> list:
    """Pin the hub infra images to the same version as the chart and CLI.

    The charts default to the moving `:uluru` tag with imagePullPolicy
    Always, so without explicit tags the hub can silently run a newer server
    than the CLI/client, whose token audience check the older client does
    not satisfy.
    """
    v = chart_version
    return [
        "--hq-image",
        f"{INFRA_IMAGE_REGISTRY}/hq:{v}",
        "--store-image",
        f"{INFRA_IMAGE_REGISTRY}/algorithm-store:{v}",
        "--ui-image",
        f"{INFRA_IMAGE_REGISTRY}/ui:{v}",
        "--node-image",
        f"{INFRA_IMAGE_REGISTRY}/node:{v}",
    ]


def _kind_node_container(context: str) -> str:
    """The Docker container of a kind cluster's (single) node."""
    cluster = context[len("kind-") :]
    result = _run(["kind", "get", "nodes", "--name", cluster], timeout=60)
    if result.returncode != 0 or not result.stdout.strip():
        _skip_or_fail(f"Cannot list kind nodes of cluster {cluster}: {result.stderr}")
    return result.stdout.splitlines()[0].strip()


def _check_kind_fd_limit(k8s: dict) -> None:
    """Gate on the file-descriptor limit inside a kind node.

    uwsgi allocates 8 bytes per possible file descriptor, so when the host's
    fs.nr_open is 2^31 every pod inherits RLIMIT_NOFILE = 2^31 and one uwsgi
    worker balloons to ~16 GiB (OOMKilled). Cap containerd in the kind node
    (systemd drop-in LimitNOFILE=1048576 on containerd.service, restart
    containerd) before running the suite — setup-kind.sh does this.
    """
    if not k8s["context"].startswith("kind-"):
        return
    node_container = _kind_node_container(k8s["context"])
    result = _run(
        [
            "docker",
            "exec",
            node_container,
            "sh",
            "-c",
            "grep 'Max open files' /proc/$(pgrep -f '^/usr/local/bin/containerd$' | head -1)/limits",
        ],
        timeout=60,
    )
    if result.returncode != 0:
        _skip_or_fail(
            f"Cannot read containerd's fd limit in kind node {node_container}: {result.stderr}"
        )
    soft = result.stdout.split()[3]
    if int(soft) > 1048576:
        _skip_or_fail(
            f"containerd in kind node {node_container} has RLIMIT_NOFILE={soft}; pods inherit it and the "
            "HQ uwsgi worker balloons to ~16 GiB (OOMKilled). Cap it with a systemd drop-in "
            "'/etc/systemd/system/containerd.service.d/limitnofile.conf' containing '[Service]\\n"
            "LimitNOFILE=1048576' inside the kind node, then 'systemctl daemon-reload && systemctl restart "
            "containerd' — setup-kind.sh does this."
        )


def _collect_volume_paths(name: str) -> set:
    """Absolute volume paths the sandbox's own config files refer to.

    Reads the hub config, every YAML under ~/.config/vantage6/dev/<name>/ and
    the node configs ~/.config/vantage6/node/<name>-node-*.sandbox.yaml, and
    collects the values of `volumePath`, `volumeHostPath` and `hostPath`.
    Only absolute paths under ~/.config/vantage6 or ~/.cache/vantage6 are
    accepted, so config file content can never point the clean-up elsewhere.
    """
    config_root = Path.home() / ".config" / "vantage6"
    cache_root = Path.home() / ".cache" / "vantage6"
    files = [config_root / "hub" / f"{name}.sandbox.yaml"]
    dev_dir = config_root / "dev" / name
    if dev_dir.is_dir():
        files += sorted(dev_dir.rglob("*.yaml"))
    files += sorted((config_root / "node").glob(f"{name}-node-*.sandbox.yaml"))
    paths = set()
    for config_file in files:
        try:
            text = config_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            match = re.match(
                r"\s*(?:volumePath|volumeHostPath|hostPath):\s*[\"']?(.+?)[\"']?\s*$",
                line,
            )
            if not match:
                continue
            path = Path(match.group(1))
            if path.is_absolute() and (
                str(path).startswith(str(config_root))
                or str(path).startswith(str(cache_root))
            ):
                paths.add(str(path))
    return paths


def _prepare_kind_node_dirs(paths: set, context: str) -> None:
    """Create volume paths inside a kind node container.

    The sandbox charts mount host-side directories as hostPath volumes on
    the named Kubernetes node. On a kind cluster that node is a Docker
    container, so the paths must exist inside the container or every pod
    fails to mount.
    """
    if not context.startswith("kind-") or not paths:
        return
    node_container = _kind_node_container(context)
    for path in sorted(paths):
        result = _run(
            ["docker", "exec", node_container, "mkdir", "-p", path], timeout=60
        )
        if result.returncode != 0:
            _skip_or_fail(
                f"Could not create volume path {path} in kind node {node_container}: {result.stderr}"
            )


class _DirWatchThread(threading.Thread):
    """Create the sandbox's volume paths in the kind node while `sandbox new` runs.

    `v6 sandbox new` writes the config and installs the hub in one command;
    the hub's local PVs need their directories inside the kind node before
    the pods mount them, so this thread collects the paths from the config
    files every 2 seconds and creates them. An error in the thread fails the
    fixture.
    """

    def __init__(self, name: str, context: str):
        super().__init__(daemon=True)
        self.name = name
        self.context = context
        self.error = None
        self._stop = threading.Event()

    def run(self):
        try:
            while not self._stop.is_set():
                _prepare_kind_node_dirs(_collect_volume_paths(self.name), self.context)
                self._stop.wait(2)
        except Exception as e:  # noqa: BLE001 - surfaced in the fixture
            self.error = e

    def stop(self):
        self._stop.set()


def _attach_datasets_to_nodes(name: str, k8s: dict) -> None:
    """Attach one CSV per node to the sandbox nodes.

    `v6 sandbox new --add-dataset` is broken in CLI 5.1.0 (click yields a
    tuple of pairs, start.py indexes it as a flat pair -> IndexError), so the
    datasets are attached after `new` by copying each CSV into the node data
    directory and adding a fileBased entry to that node's config. The label
    becomes part of Kubernetes PV/PVC names on a 5.x sandbox, so it must be a
    lowercase RFC 1123 subdomain.
    """
    import yaml

    label = "database"
    config_root = Path.home() / ".config" / "vantage6"
    attached = 0
    for node_config in sorted(
        (config_root / "node").glob(f"{name}-node-*.sandbox.yaml")
    ):
        match = re.search(r"-node-(\d+)", node_config.name)
        if not match or int(match.group(1)) not in NODE_DATASETS:
            continue
        node_number = int(match.group(1))
        src = NODE_DATASETS[node_number]
        cfg = yaml.safe_load(node_config.read_text(encoding="utf-8"))
        file_based = cfg["node"]["databases"]["fileBased"]
        names = {d["name"] for d in file_based}
        if label in names or not src.exists():
            continue
        data_dir = (
            Path(file_based[0]["volumePath"])
            if file_based
            else config_root / "dev" / name / "node"
        )
        dest = data_dir / f"{label}_node_{node_number}.csv"
        shutil.copy(src, dest)
        file_based.append(
            {
                "name": label,
                "uri": str(dest),
                "type": "csv",
                "volumePath": str(data_dir),
                "originalName": dest.name,
            }
        )
        node_config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        attached += 1
        if k8s["context"].startswith("kind-"):
            node_container = _kind_node_container(k8s["context"])
            _run(
                ["docker", "exec", node_container, "mkdir", "-p", str(data_dir)],
                timeout=60,
            )
            # `docker cp file container:dest` copies INTO dest when dest already
            # exists as a directory, so remove any existing dest first, then
            # copy straight to the final path
            _run(["docker", "exec", node_container, "rm", "-rf", str(dest)], timeout=60)
            cp = _run(
                ["docker", "cp", str(src), f"{node_container}:{dest}"], timeout=60
            )
            if cp.returncode != 0:
                _skip_or_fail(
                    f"Could not copy {src} into kind node {node_container}: {cp.stderr}"
                )
    print(f"Attached {attached} dataset file(s) to the sandbox nodes")
    _prepare_kind_node_dirs(_collect_volume_paths(name), k8s["context"])


def _apply_node_policy(name: str, algorithm_image: str, tmp_dir: Path) -> None:
    """Merge the allowed-algorithms policy into every node config file.

    `sandbox new --extra-node-config` has no effect on the node policies in
    CLI 5.1.0 (the extra file is merged at the top level instead of under
    `node`), so the policy is written to a temporary file and merged under
    the `node` key here, before the nodes are (re)started.
    """
    import yaml

    policy = {
        "policies": {
            "allowed_algorithms": [
                "^hello-world$",
                f"^{algorithm_image}$",
                # the published data-extraction algorithm that builds the session dataframes
                r"^ghcr\.io/vantage6/algorithm/extract-basics",
            ],
            "require_algorithm_pull": False,
        }
    }
    policy_file = tmp_dir / "node-policies.yaml"
    policy_file.write_text(yaml.safe_dump(policy), encoding="utf-8")
    extra = yaml.safe_load(policy_file.read_text(encoding="utf-8")) or {}
    if "node" not in extra:
        extra = {"node": extra}
    config_root = Path.home() / ".config" / "vantage6" / "node"
    for node_config in sorted(config_root.glob(f"{name}-node-*.sandbox.yaml")):
        cfg = yaml.safe_load(node_config.read_text(encoding="utf-8"))
        node_section = cfg.setdefault("node", {})
        for key, value in extra["node"].items():
            if isinstance(value, dict) and isinstance(node_section.get(key), dict):
                node_section[key].update(value)
            else:
                node_section[key] = value
        node_config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _restart_sandbox_nodes(
    cli: str, name: str, ctx_args: list, chart_version: str, k8s: dict
) -> None:
    """Reinstall the sandbox node releases from their edited config files.

    `sandbox new` starts the nodes before the datasets and policy can be
    attached, and a running node never re-reads its config (the config file
    is the helm values file baked into the pod at install time). Each node is
    stopped and started again so its pod is recreated with them.
    """
    config_root = Path.home() / ".config" / "vantage6" / "node"
    for node_config in sorted(config_root.glob(f"{name}-node-*.sandbox.yaml")):
        node_name = node_config.stem.removesuffix(".sandbox")
        stop = _run(
            [cli, "node", "stop", "-n", node_name, "--user", "--sandbox"] + ctx_args,
            timeout=600,
        )
        print(
            f"node stop {node_name}: rc={stop.returncode} {stop.stdout[-200:]} {stop.stderr[-200:]}"
        )
        start = _run(
            [
                cli,
                "node",
                "start",
                "-n",
                node_name,
                "--user",
                "--sandbox",
                "--chart-version",
                chart_version,
            ]
            + ctx_args,
            timeout=900,
        )
        if start.returncode != 0:
            _skip_or_fail(
                f"Failed to restart node {node_name}:\nSTDOUT: {start.stdout}\nSTDERR: {start.stderr}"
            )
        print(f"node {node_name} restarted with attached dataset and policy")


def v6_cli() -> str:
    """Locate a vantage6 5.x CLI and verify it supports `v6 sandbox`."""
    cli = os.environ.get("VANTAGE6_CLI") or shutil.which("v6")
    if not cli:
        _skip_or_fail(
            "No vantage6 5.x CLI found. Set VANTAGE6_CLI to a 5.x `v6` binary or put one on the PATH."
        )
    result = _run([cli, "sandbox", "--help"], timeout=30)
    if result.returncode != 0 or "sandbox" not in result.stdout:
        _skip_or_fail(
            f"The v6 CLI at {cli} does not support `v6 sandbox`; a vantage6 5.x CLI is required."
        )
    return cli


def v6_chart_version(cli: str) -> str:
    """Pin the sandbox helm chart to the CLI's own vantage6 version.

    The CLI does not pass --chart-version by itself and would pull the
    latest chart, whose values schema can require settings that the sandbox
    configuration of an older CLI does not provide. The CLI version is read
    from the interpreter in the CLI binary's shebang.
    """
    override = os.environ.get("VANTAGE6_CHART_VERSION")
    if override:
        return override
    try:
        shebang = Path(cli).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        python = shebang.removeprefix("#!").strip()
        result = _run(
            [
                python,
                "-c",
                "from importlib.metadata import version; print(version('vantage6'))",
            ],
            timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired, IndexError):
        pass
    _skip_or_fail(
        "Cannot determine the vantage6 version of the CLI; set VANTAGE6_CHART_VERSION explicitly."
    )


def k8s_config() -> dict:
    """Resolve the Kubernetes context and namespace, and check reachability."""
    context = os.environ.get("VANTAGE6_K8S_CONTEXT")
    if not context:
        result = _run(["kubectl", "config", "current-context"], timeout=30)
        context = result.stdout.strip() if result.returncode == 0 else ""
    if not context:
        _skip_or_fail(
            "No Kubernetes context. Set VANTAGE6_K8S_CONTEXT or create a local cluster first."
        )
    namespace = os.environ.get("VANTAGE6_K8S_NAMESPACE", "default")
    for binary, hint in (("kubectl", "install kubectl"), ("helm", "install helm")):
        if not shutil.which(binary):
            _skip_or_fail(
                f"{binary} not found in PATH ({hint}). The v6 sandbox needs it."
            )
    result = _run(["kubectl", "get", "nodes", "--context", context], timeout=60)
    if result.returncode != 0:
        _skip_or_fail(
            f"Kubernetes cluster not reachable via context {context}: {result.stderr.strip()}"
        )
    return {"context": context, "namespace": namespace}


def _sync_kubernetes_config(k8s: dict) -> None:
    """Align the CLI's saved k8s settings with the context under test.

    The 5.1.0 CLI interactively asks which context to use when its saved
    setting differs from the current one, and hangs a non-interactive run, so
    write the current context, namespace and node into its config file first.
    """
    import yaml

    config_file = Path.home() / ".config" / "vantage6" / "kubernetes_config.yaml"
    settings = {}
    if config_file.exists():
        settings = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
    result = _run(
        [
            "kubectl",
            "get",
            "nodes",
            "--context",
            k8s["context"],
            "-o",
            "jsonpath={.items[0].metadata.name}",
        ],
        timeout=60,
    )
    node = result.stdout.strip() if result.returncode == 0 else ""
    settings.update(
        {
            "context": k8s["context"],
            "namespace": k8s["namespace"],
            "k8s_node": node,
        }
    )
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def _task_namespace(name: str) -> str:
    """The task namespace from the first node config of this sandbox."""
    import yaml

    config_root = Path.home() / ".config" / "vantage6" / "node"
    for node_config in sorted(config_root.glob(f"{name}-node-*.sandbox.yaml")):
        cfg = yaml.safe_load(node_config.read_text(encoding="utf-8"))
        ns = (cfg.get("node") or {}).get("taskNamespace")
        if ns:
            return ns
    return "vantage6-tasks"


def _cleanup_sandbox(name: str, k8s: dict, since: float) -> None:
    """Remove everything this sandbox's own name created.

    - in the kind node: the sandbox's dev and log directories (fixed roots
      plus the validated name, never config file content);
    - in the sandbox namespace: every job, pod, secret, pvc and pv whose
      name starts with `vantage6-<name>-`;
    - in the task namespace: the jobs and pods created at or after `since`
      (the sandbox ports are fixed, so only one sandbox runs on a cluster at
      a time and everything created there during the session is this suite's
      own);
    - on the host: the node config files.
    """
    _validate_sandbox_name(name)
    ctx = ["--context", k8s["context"]]
    ns = k8s["namespace"]
    prefix = f"vantage6-{name}-"
    for resource in ("job", "pod", "secret", "pvc"):
        result = _run(
            ["kubectl", "get", resource, "-n", ns] + ctx + ["-o", "name"], timeout=60
        )
        for line in result.stdout.splitlines():
            if line.split("/")[-1].startswith(prefix):
                _run(
                    ["kubectl", "delete", resource, line.split("/")[-1], "-n", ns]
                    + ctx
                    + ["--grace-period=0"],
                    timeout=120,
                )
    result = _run(["kubectl", "get", "pv", "-o", "name"] + ctx, timeout=60)
    for line in result.stdout.splitlines():
        if line.split("/")[-1].startswith(prefix):
            _run(
                ["kubectl", "delete", "pv", line.split("/")[-1]]
                + ctx
                + ["--grace-period=0"],
                timeout=120,
            )
    task_ns = _task_namespace(name)
    for resource in ("job", "pod"):
        result = _run(
            ["kubectl", "get", resource, "-n", task_ns] + ctx + ["-o", "json"],
            timeout=60,
        )
        if result.returncode != 0:
            continue
        for item in json.loads(result.stdout).get("items", []):
            created = item.get("metadata", {}).get("creationTimestamp", "")
            if (
                created
                # creationTimestamp is UTC; parse it as such regardless of
                # the host's local timezone
                and datetime.strptime(created[:19], "%Y-%m-%dT%H:%M:%S")
                .replace(tzinfo=timezone.utc)
                .timestamp()
                >= since - 5
            ):
                _run(
                    [
                        "kubectl",
                        "delete",
                        resource,
                        item["metadata"]["name"],
                        "-n",
                        task_ns,
                    ]
                    + ctx
                    + ["--grace-period=0"],
                    timeout=120,
                )
    if k8s["context"].startswith("kind-"):
        node_container = _kind_node_container(k8s["context"])
        home = str(Path.home())
        _run(
            [
                "docker",
                "exec",
                node_container,
                "rm",
                "-rf",
                f"{home}/.config/vantage6/dev/{name}",
                f"{home}/.cache/vantage6/log/hub/{name}",
            ],
            timeout=120,
        )
    for node_config in sorted(
        (Path.home() / ".config" / "vantage6" / "node").glob(
            f"{name}-node-*.sandbox.yaml"
        )
    ):
        node_config.unlink()
    hub_config = Path.home() / ".config" / "vantage6" / "hub" / f"{name}.sandbox.yaml"
    if hub_config.exists():
        hub_config.unlink()


def _assert_nothing_left(name: str, k8s: dict) -> None:
    """Fail the run if anything of this sandbox is left behind."""
    _validate_sandbox_name(name)
    ctx = ["--context", k8s["context"]]
    prefix = f"vantage6-{name}-"
    for resource in ("job", "pod", "secret", "pvc"):
        result = _run(
            ["kubectl", "get", resource, "-n", k8s["namespace"]] + ctx + ["-o", "name"],
            timeout=60,
        )
        left = [
            line
            for line in result.stdout.splitlines()
            if line.split("/")[-1].startswith(prefix)
        ]
        assert not left, f"Leftover {resource} objects of sandbox {name}: {left}"
    result = _run(["kubectl", "get", "pv", "-o", "name"] + ctx, timeout=60)
    left = [
        line
        for line in result.stdout.splitlines()
        if line.split("/")[-1].startswith(prefix)
    ]
    assert not left, f"Leftover PVs of sandbox {name}: {left}"
    if k8s["context"].startswith("kind-"):
        node_container = _kind_node_container(k8s["context"])
        home = str(Path.home())
        result = _run(
            [
                "docker",
                "exec",
                node_container,
                "sh",
                "-c",
                f"ls -d {home}/.config/vantage6/dev/{name} {home}/.cache/vantage6/log/hub/{name} 2>/dev/null",
            ],
            timeout=60,
        )
        assert (
            not result.stdout.strip()
        ), f"Sandbox directories still in kind node: {result.stdout}"


@pytest.fixture(scope="session")
def docker_client():
    """Get the Docker client; skip/fail when Docker is unavailable."""
    try:
        client = docker.from_env()
        client.ping()
        return client
    except docker.errors.DockerException:
        _skip_or_fail("Docker not available")


@pytest.fixture(scope="session")
def algorithm_image(docker_client):
    """Build the algorithm Docker image and load it into a kind cluster."""
    image_tag = f"{PKG_NAME}:ci-test"
    k8s = k8s_config()

    print(f"Building algorithm image from {REPO_ROOT}...")
    build_result = _run(
        [
            "docker",
            "build",
            "-t",
            image_tag,
            "--build-arg",
            f"PKG_NAME={PKG_NAME}",
            str(REPO_ROOT),
        ],
        timeout=600,
    )
    if build_result.returncode != 0:
        _skip_or_fail(
            f"Algorithm image build failed:\nSTDOUT: {build_result.stdout}\nSTDERR: {build_result.stderr}"
        )
    inspect_result = _run(["docker", "inspect", image_tag], timeout=60)
    if inspect_result.returncode != 0:
        _skip_or_fail(f"Built image {image_tag} not found by docker inspect")
    image_info = json.loads(inspect_result.stdout)[0]

    # The Kubernetes cluster cannot see the local Docker daemon's images;
    # load the image into a kind cluster. Other cluster types need the
    # image pushed to a registry the cluster can pull from.
    if k8s["context"].startswith("kind-"):
        if not shutil.which("kind"):
            _skip_or_fail(
                "The test cluster is a kind cluster but the `kind` binary is not on the PATH"
            )
        load_result = _run(
            [
                "kind",
                "load",
                "docker-image",
                image_tag,
                "--name",
                k8s["context"][len("kind-") :],
            ],
            timeout=600,
        )
        if load_result.returncode != 0:
            _skip_or_fail(
                f"Failed to load {image_tag} into kind cluster: {load_result.stderr}"
            )
    else:
        _skip_or_fail(
            f"Cluster context {k8s['context']} is not a kind cluster; the suite can only load local images "
            "into kind. Push the image to a registry the cluster pulls from, or run a kind cluster."
        )
    print(f"Built and loaded algorithm image: {image_tag}")
    return {"tag": image_tag, "id": image_info.get("Id")}


@pytest.fixture(scope="session")
def vantage6_network_session(docker_client, algorithm_image, tmp_path_factory):
    """Create the v6 sandbox for the session, and clean up before and after."""
    _validate_sandbox_name(SANDBOX_NAME)
    cli = v6_cli()
    chart_version = v6_chart_version(cli)
    k8s = k8s_config()
    _sync_kubernetes_config(k8s)
    ctx_args = ["--context", k8s["context"], "--namespace", k8s["namespace"]]
    chart_args = ["--chart-version", chart_version]
    new_args_extra = _infra_image_args(chart_version)

    session_started = time.time()
    network_info = {
        "status": "not_started",
        "name": SANDBOX_NAME,
        "context": k8s["context"],
        "namespace": k8s["namespace"],
    }

    # A fresh sandbox must not reuse an earlier sandbox's databases: remove
    # this sandbox's own leftovers before the run as well.
    print(f"Cleaning up any existing sandbox '{SANDBOX_NAME}'...")
    _cleanup_sandbox(SANDBOX_NAME, k8s, since=0)
    _run(["v6", "sandbox", "remove", "-n", SANDBOX_NAME] + ctx_args, timeout=600)
    time.sleep(5)

    _browser_hook()
    _check_kind_fd_limit(k8s)

    try:
        # `sandbox new` writes the config and installs the hub in one command;
        # the hub's local PVs need their directories inside the kind node, so
        # create them while `new` runs
        watcher = (
            _DirWatchThread(SANDBOX_NAME, k8s["context"])
            if k8s["context"].startswith("kind-")
            else None
        )
        if watcher:
            watcher.start()
        new_args = (
            ["v6", "sandbox", "new", "-n", SANDBOX_NAME, "--num-nodes", "3"]
            + ctx_args
            + chart_args
            + new_args_extra
        )
        print(f"Creating sandbox '{SANDBOX_NAME}' (chart {chart_version})...")
        new_result = _run(new_args, timeout=1800)
        if watcher:
            watcher.stop()
            watcher.join(timeout=30)
            if watcher.error:
                _skip_or_fail(
                    f"Could not prepare kind node directories: {watcher.error}"
                )
        if new_result.returncode != 0:
            _skip_or_fail(
                f"Failed to create sandbox:\nSTDOUT: {new_result.stdout}\nSTDERR: {new_result.stderr}"
            )

        # attach one CSV per node and the allowed-algorithms policy to the node
        # configs, then reinstall the node releases so they pick both up
        _attach_datasets_to_nodes(SANDBOX_NAME, k8s)
        _apply_node_policy(
            SANDBOX_NAME, algorithm_image["tag"], tmp_path_factory.mktemp("policy")
        )
        _restart_sandbox_nodes(cli, SANDBOX_NAME, ctx_args, chart_version, k8s)

        network_info["status"] = "running"
        print(f"Sandbox '{SANDBOX_NAME}' started")
        yield network_info
    except subprocess.TimeoutExpired as e:
        _skip_or_fail(f"Timeout setting up the v6 sandbox: {e}")
    except Exception as e:
        _skip_or_fail(f"Unexpected error setting up the v6 sandbox: {e}")
    finally:
        print(f"Cleaning up sandbox '{SANDBOX_NAME}'...")
        _run(["v6", "sandbox", "stop", "-n", SANDBOX_NAME] + ctx_args, timeout=600)
        _run(["v6", "sandbox", "remove", "-n", SANDBOX_NAME] + ctx_args, timeout=600)
        _cleanup_sandbox(SANDBOX_NAME, k8s, since=session_started)
        _assert_nothing_left(SANDBOX_NAME, k8s)
        print(f"Sandbox '{SANDBOX_NAME}' removed; nothing left behind")


@pytest.fixture(scope="session")
def sandbox_urls(vantage6_network_session) -> dict:
    """API URLs of the running sandbox, from its own configuration file."""
    import yaml

    config_path = (
        Path.home()
        / ".config"
        / "vantage6"
        / "hub"
        / f"{vantage6_network_session['name']}.sandbox.yaml"
    )
    urls = {key: f"http://localhost:{port}" for key, port in SANDBOX_PORTS.items()}
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        external = data.get("global", {}).get("urls", {}).get("external", {})
        for key in urls:
            if external.get(key):
                urls[key] = external[key]
    except OSError as e:
        print(f"Could not read {config_path} ({e}); using default sandbox ports")
    urls["hq_api"] = f"{urls['hq']}/hq"
    return urls


def _new_client(sandbox_urls) -> object:
    from vantage6.client import Client

    return Client(
        hq_url=sandbox_urls["hq_api"],
        auth_url=sandbox_urls["auth"],
        auth_client="public_client",
        log_level="WARN",
    )


@pytest.fixture(scope="session")
def admin_client(vantage6_network_session, sandbox_urls):
    """A user client authenticated as the sandbox admin user (device flow)."""
    client = _new_client(sandbox_urls)
    client.authenticate()
    assert getattr(
        client, "_access_token", None
    ), "Admin client should have a token after authentication"
    return client


@pytest.fixture(scope="session")
def authentication(vantage6_network_session, sandbox_urls):
    """Authenticate a user client against the sandbox, non-interactively."""
    client = _new_client(sandbox_urls)
    client.authenticate()
    assert getattr(
        client, "_access_token", None
    ), "Client should have a token after authentication"
    return client


@pytest.fixture(scope="session")
def nodes_online(authentication, vantage6_network_session):
    """Wait until every node of the collaboration is online at the HQ."""
    collaboration_id = authentication.collaboration.list()["data"][0]["id"]
    org_count = len(
        authentication.organization.list(collaboration=collaboration_id)["data"]
    )
    deadline = time.time() + 600
    while time.time() < deadline:
        nodes = authentication.node.list(collaboration=collaboration_id, is_online=True)
        online = nodes["data"] if isinstance(nodes, dict) else nodes
        if len(online) >= org_count:
            return online
        time.sleep(15)
    pytest.fail(f"Only {len(online)} of {org_count} nodes online at the HQ after 600s")


def _select_algorithm_store(client):
    """Point the client at the sandbox's algorithm store (5.1.0 requires
    client.store.set(id) before algorithm-store requests)."""
    stores = client.store.list()
    if isinstance(stores, dict):
        stores = stores.get("data", [])
    if not stores:
        _skip_or_fail("No algorithm store found in the sandbox")
    return client.store.set(stores[0]["id"])


@pytest.fixture(scope="session")
def algorithm_in_store(admin_client, algorithm_image, vantage6_network_session):
    """Register the algorithm under test in the sandbox store, local image."""
    store_json_path = REPO_ROOT / "algorithm_store.json"
    try:
        store_json = json.loads(store_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        _skip_or_fail(f"Cannot read {store_json_path}: {e}")
    store_json["image"] = algorithm_image["tag"]
    create_kwargs = {
        key: store_json[key]
        for key in (
            "name",
            "description",
            "image",
            "partitioning",
            "vantage6_version",
            "code_url",
            "functions",
            "documentation_url",
        )
        if key in store_json
    }
    _select_algorithm_store(admin_client)
    created = admin_client.algorithm.create(**create_kwargs)
    print(f"Registered algorithm in sandbox store: {created.get('id')}")
    return created


@pytest.fixture(scope="session")
def extraction_algorithm_in_store(admin_client, vantage6_network_session):
    """Register the published CSV extraction algorithm in the sandbox store."""
    extraction_store_json = {
        "name": "v6-extract-basics-py",
        "description": "Basic data extraction algorithms (CSV, Excel, Parquet, SQL, SPARQL)",
        "image": "ghcr.io/vantage6/algorithm/extract-basics",
        "partitioning": "horizontal",
        "vantage6_version": "5.0.0",
        "code_url": "https://github.com/vantage6/v6-extract-basics-py",
        "functions": [
            {
                "name": "read_csv",
                "step_type": "data_extraction",
                "arguments": [],
                "ui_visualizations": [],
            }
        ],
    }
    _select_algorithm_store(admin_client)
    created = admin_client.algorithm.create(**extraction_store_json)
    print(f"Registered extraction algorithm in sandbox store: {created.get('id')}")
    return created


@pytest.fixture(scope="session")
def session_with_dataframes(
    authentication,
    nodes_online,
    algorithm_in_store,
    extraction_algorithm_in_store,
    vantage6_network_session,
):
    """Create a session and one dataframe via a data-extraction step."""
    client = authentication
    collaboration_id = client.collaboration.list()["data"][0]["id"]
    session = client.session.create(
        scope="collaboration",
        collaboration=collaboration_id,
        name=f"{SANDBOX_NAME}-test-session",
    )
    session_id = session["id"] if isinstance(session, dict) else session.id

    dataframe = client.dataframe.create(
        label="database",
        image=extraction_algorithm_in_store["image"],
        method="read_csv",
        arguments={},
        session=session_id,
    )
    extraction_task_id = (dataframe.get("last_session_task") or {}).get("id")
    if extraction_task_id:
        wait_for_task(client, extraction_task_id, vantage6_network_session)
        runs = client.run.list(task=extraction_task_id)
        runs = runs["data"] if isinstance(runs, dict) else runs
        failed = [r for r in runs if str(r.get("status", "")) in ("failed", "crashed")]
        if failed:
            logs = "; ".join(str(r.get("log", ""))[-200:] for r in failed[:2])
            _skip_or_fail(
                f"Data-extraction task {extraction_task_id} failed on {len(failed)} node(s): {logs}"
            )
    dataframes = client.session.dataframes(session_id)
    if isinstance(dataframes, dict):
        dataframes = dataframes.get("data", [])
    if not dataframes:
        _skip_or_fail(f"No dataframes created in session {session_id}")
    dataframe_ids = [df["id"] for df in dataframes]
    if isinstance(dataframe, dict) and dataframe.get("id") is not None:
        dataframe_ids = [dataframe["id"]]
    print(f"Session {session_id} has {len(dataframe_ids)} dataframe(s)")
    return {
        "session_id": session_id,
        "collaboration_id": collaboration_id,
        "extraction_task_id": extraction_task_id,
        "dataframe_ids": dataframe_ids,
        "databases": [{"type": "dataframe", "dataframe_id": i} for i in dataframe_ids],
    }


@pytest.fixture(scope="session")
def algorithm_image_name(algorithm_image):
    """The algorithm image tag for testing."""
    return algorithm_image["tag"]


def wait_for_task(client, task_id, network_info, timeout=600):
    """Wait for a task to finish, re-authenticating when the token expires.

    On timeout, fail and print the status of every run of the task and of
    its sub-tasks.
    """
    deadline = time.time() + timeout
    polls = 0
    while time.time() < deadline:
        polls += 1
        # re-run the device flow proactively every ~4 minutes: the token
        # expires during long tasks and the client's own refresh stops working
        # after repeated 401s
        if polls % 16 == 0:
            try:
                client.authenticate()
            except Exception as e:
                print(f"Re-authentication failed: {e}")
        try:
            task = client.task.get(task_id)
        except Exception:
            try:
                client.authenticate()
            except Exception:
                pass
            time.sleep(15)
            continue
        status = str(task.get("status", "")) if isinstance(task, dict) else ""
        if status in ("completed", "failed", "crashed"):
            return task
        time.sleep(15)

    # timeout: report every run of the task and its sub-tasks
    report = []
    try:
        children = client.task.list(parent=task_id)
        children = children["data"] if isinstance(children, dict) else children
        tasks = [client.task.get(task_id)] + list(children)
        for t in tasks:
            runs = client.run.list(task=t["id"])
            runs = runs["data"] if isinstance(runs, dict) else runs
            for r in runs:
                org = r.get("organization")
                report.append(
                    f"task {t['id']} ({t.get('method')}) run {r.get('id')} org {org} status {r.get('status')}"
                )
    except Exception as e:
        report.append(f"could not collect run statuses: {e}")
    pytest.fail(
        f"Task {task_id} did not finish within {timeout}s:\n" + "\n".join(report),
        pytrace=False,
    )


@pytest.fixture(scope="session")
def wait_task():
    """The wait_for_task helper as a fixture (no imports between test modules)."""
    return wait_for_task
