"""
Sandbox integration tests: the v6 sandbox (Kubernetes) set-up, node
readiness, version consistency, the algorithm image, and one session with
dataframes. The algorithm-specific task tests live in
test_algorithm_integration.py.
"""

import json
import subprocess
import time

import pytest


def _run(cmd, timeout=120):
    return subprocess.run(cmd, timeout=timeout, capture_output=True, text=True)


def _pods(network_info):
    """The pods in the sandbox namespace as a list of dicts."""
    result = _run(
        [
            "kubectl",
            "get",
            "pods",
            "-n",
            network_info["namespace"],
            "-o",
            "json",
            "--context",
            network_info["context"],
        ],
        timeout=60,
    )
    if result.returncode != 0:
        return []
    return json.loads(result.stdout).get("items", [])


@pytest.mark.integration
class TestVantage6Sandbox:
    """The v6 sandbox: set-up, node readiness and version consistency."""

    def test_sandbox_setup(self, vantage6_network_session):
        """The sandbox reports running."""
        assert vantage6_network_session["status"] == "running"

    def test_all_nodes_online(self, authentication, nodes_online):
        """Every node of the collaboration is online at the HQ."""
        collaboration_id = authentication.collaboration.list()["data"][0]["id"]
        org_count = len(
            authentication.organization.list(collaboration=collaboration_id)["data"]
        )
        assert (
            len(nodes_online) == org_count
        ), f"{len(nodes_online)} of {org_count} nodes online"

    def test_versions_match(self, vantage6_network_session, sandbox_urls):
        """The HQ, the chart and the installed client have the same version."""
        import requests

        from conftest import v6_chart_version, v6_cli

        cli = v6_cli()
        chart_version = v6_chart_version(cli)
        hq_version = requests.get(
            f"{sandbox_urls['hq_api']}/version", timeout=30
        ).json()["version"]
        from importlib.metadata import version

        client_version = version("vantage6")
        assert (
            hq_version == chart_version == client_version
        ), f"version mismatch: HQ {hq_version}, chart {chart_version}, client {client_version}"

    def test_pod_health_status(self, vantage6_network_session):
        """All hub and node pods are running and ready."""
        # node pods can still be Pending right after the suite restarted them
        # with the attached datasets; wait for them to settle
        deadline = time.time() + 300
        while True:
            pods = _pods(vantage6_network_session)
            service_pods = [
                p for p in pods if "keycloak-operator" not in p["metadata"]["name"]
            ]
            assert service_pods, "No service pods found"
            problems = []
            for pod in service_pods:
                name = pod["metadata"]["name"]
                status = pod.get("status", {})
                phase = status.get("phase")
                # job pods (e.g. the Keycloak realm import) finish with Succeeded
                if phase not in ("Running", "Succeeded"):
                    problems.append(f"Pod {name} is not running: {phase}")
                elif phase == "Running":
                    for container_status in status.get("containerStatuses", []):
                        if not container_status.get("ready"):
                            problems.append(
                                f"Pod {name} has an unready container: {container_status.get('state')}"
                            )
            if not problems or time.time() >= deadline:
                assert not problems, "; ".join(problems)
                break
            time.sleep(10)


@pytest.mark.integration
class TestAlgorithmImage:
    """The algorithm Docker image: build, instantiation, presence in the cluster."""

    def test_algorithm_image_exists(self, algorithm_image, docker_client):
        """The algorithm image was built successfully."""
        assert algorithm_image["tag"] == "v6-glm-py:ci-test"
        image = docker_client.images.get(algorithm_image["tag"])
        assert image.id == algorithm_image["id"]

    def test_algorithm_image_can_run(self, algorithm_image, docker_client):
        """The algorithm image can be instantiated."""
        container = docker_client.containers.create(
            algorithm_image["tag"], command=["python", "--version"]
        )
        container.remove()

    def test_algorithm_image_loaded_in_cluster(
        self, algorithm_image, vantage6_network_session
    ):
        """The image is present in the kind cluster."""
        context = vantage6_network_session["context"]
        if not context.startswith("kind-"):
            pytest.skip("Image-in-cluster check only applies to kind clusters")
        from conftest import _kind_node_container

        node_container = _kind_node_container(context)
        result = _run(
            ["docker", "exec", node_container, "crictl", "images"], timeout=60
        )
        if result.returncode != 0:
            pytest.skip("crictl not available in the kind node container")
        # crictl lists REPOSITORY and TAG as separate columns
        repo, _, tag = algorithm_image["tag"].partition(":")
        found = any(repo in line and tag in line for line in result.stdout.splitlines())
        assert found, f"Image {algorithm_image['tag']} not found in the cluster"


@pytest.mark.integration
class TestSessionAndTask:
    """Session dataframes and one full algorithm task on 5.x."""

    def test_session_dataframes_per_node(self, session_with_dataframes, authentication):
        """A session dataframe exists and its extraction ran on every node."""
        org_ids = [
            o["id"]
            for o in authentication.organization.list(
                collaboration=session_with_dataframes["collaboration_id"]
            )["data"]
        ]
        assert session_with_dataframes[
            "dataframe_ids"
        ], "No session dataframe was created"
        runs = authentication.run.list(
            task=session_with_dataframes["extraction_task_id"]
        )
        runs = runs["data"] if isinstance(runs, dict) else runs
        completed = [r for r in runs if str(r.get("status", "")) == "completed"]
        assert len(completed) >= len(org_ids), (
            f"Extraction completed on {len(completed)} of {len(org_ids)} organization(s): "
            f"{[(r.get('organization'), r.get('status')) for r in runs]}"
        )

    def test_algorithm_task_completes(
        self,
        authentication,
        session_with_dataframes,
        algorithm_image_name,
        vantage6_network_session,
        wait_task,
    ):
        """One central task completes on the session dataframe."""
        from vantage6.common.enum import TaskStatus

        collaboration_id = session_with_dataframes["collaboration_id"]
        # one central run on one organization, as the unit tests do
        org_ids = [
            o["id"]
            for o in authentication.organization.list(collaboration=collaboration_id)[
                "data"
            ]
        ]
        arguments = {
            "family": "gaussian",
            "outcome_variable": "Volume",
            "predictor_variables": ["Girth"],
            "formula": None,
            "categorical_predictors": None,
            "category_reference_values": None,
            "survival_sensor_column": None,
            "tolerance_level": 1e-8,
            "max_iterations": 25,
            "organizations_to_include": None,
            "link_function": None,
        }
        task = authentication.task.create(
            organizations=[org_ids[0]],
            name="integration-test-task",
            image=algorithm_image_name,
            description="Integration test task",
            method="glm",
            arguments=arguments,
            session=session_with_dataframes["session_id"],
            collaboration=collaboration_id,
            databases=session_with_dataframes["databases"],
            action="central_compute",
        )
        result = wait_task(authentication, task["id"], vantage6_network_session)
        assert result["status"] != TaskStatus.FAILED, f"Task {task['id']} failed"
        results = authentication.result.from_task(task["id"])
        payload = results["data"] if isinstance(results, dict) else results
        assert len(payload) == 1, f"Expected exactly one result, got {len(payload)}"
        assert (
            payload[0].get("result") is not None
        ), f"Task {task['id']} returned no result"
        print(f"Task {task['id']} (glm) completed with one result")
