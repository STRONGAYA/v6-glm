"""
Algorithm integration tests for v6-glm-py on a vantage6 5.x sandbox.

Dispatches real ``glm`` central tasks through the sandbox and validates the
federated fit against a centralised statsmodels fit on the same rows (the
three per-node CSVs concatenated), plus negative cases that must fail.
"""

import json

import pandas as pd
import pytest
import statsmodels.api as sm


from pathlib import Path

GAUSSIAN_DIR = Path(__file__).parent.parent / "gaussian"

BASE_KWARGS = {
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


def _dispatch(
    authentication, session_with_dataframes, algorithm_image_name, kwargs, name
):
    collaboration_id = session_with_dataframes["collaboration_id"]
    org_ids = [
        o["id"]
        for o in authentication.organization.list(collaboration=collaboration_id)[
            "data"
        ]
    ]
    # one central run on one organization, as the unit tests do
    return authentication.task.create(
        organizations=[org_ids[0]],
        name=name,
        image=algorithm_image_name,
        description=f"GLM integration test: {name}",
        method="glm",
        arguments=kwargs,
        session=session_with_dataframes["session_id"],
        collaboration=collaboration_id,
        databases=session_with_dataframes["databases"],
        action="central_compute",
    )


def _extract_result(client, task_id, vantage6_network_session, wait_task):
    """Wait for the task and return its deserialised result payload."""
    task = wait_task(client, task_id, vantage6_network_session)
    assert (
        str(task.get("status")) == "completed"
    ), f"Task {task_id} status: {task.get('status')}"
    results = client.result.from_task(task_id)
    payload = results["data"] if isinstance(results, dict) else results
    assert len(payload) == 1, f"Expected exactly one result, got {len(payload)}"
    return json.loads(payload[0]["result"])


def _pooled_gaussian_reference():
    """Centralised statsmodels fit on all rows the nodes collectively hold."""
    df = pd.concat(
        [pd.read_csv(GAUSSIAN_DIR / f"{n}.csv") for n in ("a", "b", "c")],
        ignore_index=True,
    )
    X = sm.add_constant(df[["Girth"]])
    fit = sm.GLM(df["Volume"], X, family=sm.families.Gaussian()).fit()
    return {"Intercept": fit.params["const"], "Girth": fit.params["Girth"]}, {
        "Intercept": fit.bse["const"],
        "Girth": fit.bse["Girth"],
    }


@pytest.mark.integration
class TestGLMAlgorithmIntegration:
    def test_gaussian_matches_centralised_fit(
        self,
        authentication,
        session_with_dataframes,
        algorithm_image_name,
        vantage6_network_session,
        wait_task,
    ):
        """The federated gaussian fit matches a pooled statsmodels fit.

        The algorithm reports its final output to 6 significant digits
        (SIGNIFICANT_DIGITS_FINAL_OUTPUT in constants.py), which bounds the
        comparison; the rel=1e-5 tolerance follows from that and is not wider.
        """
        task = _dispatch(
            authentication,
            session_with_dataframes,
            algorithm_image_name,
            dict(BASE_KWARGS),
            "gaussian_standard",
        )
        result = _extract_result(
            authentication, task["id"], vantage6_network_session, wait_task
        )

        assert result["details"]["converged"] is True
        num_obs = result["details"]["num_observations"]
        assert num_obs == 62, f"Expected 62 observations (3 node CSVs), got {num_obs}"
        beta = result["coefficients"]["beta"]
        std_error = result["coefficients"]["std_error"]
        expected_beta, expected_se = _pooled_gaussian_reference()
        for term in expected_beta:
            assert term in beta, f"Missing coefficient {term}: {beta}"
            assert beta[term] == pytest.approx(
                expected_beta[term], rel=1e-5
            ), f"beta {term}: federated {beta[term]} vs centralised {expected_beta[term]}"
            assert std_error[term] == pytest.approx(
                expected_se[term], rel=1e-5
            ), f"std_error {term}: federated {std_error[term]} vs centralised {expected_se[term]}"
        print(
            f"Gaussian fit matches the centralised fit: beta={beta}, std_error={std_error}"
        )

    @pytest.mark.parametrize(
        "kwargs,name",
        [
            ({**BASE_KWARGS, "family": "not_a_family"}, "unknown_family"),
            (
                {**BASE_KWARGS, "predictor_variables": ["NoSuchColumn"]},
                "nonexistent_predictor",
            ),
        ],
    )
    def test_invalid_input_fails(
        self,
        authentication,
        session_with_dataframes,
        algorithm_image_name,
        vantage6_network_session,
        wait_task,
        kwargs,
        name,
    ):
        """Bad input (unknown family, unknown column) must fail the task."""
        task = _dispatch(
            authentication, session_with_dataframes, algorithm_image_name, kwargs, name
        )
        finished = wait_task(authentication, task["id"], vantage6_network_session)
        assert (
            str(finished.get("status")) == "failed"
        ), f"Task for {name} should have failed, got {finished.get('status')}"
