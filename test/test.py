"""
Run pytest to test the GLM algorithm locally using MockNetwork.

    uv sync --group dev
    uv run pytest test/test.py -v
"""

import os
import re
import pytest

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pathlib import Path
from copy import deepcopy

from vantage6.algorithm.mock.network import MockNetwork
from vantage6.algorithm.tools.exceptions import (
    UserInputError,
    PrivacyThresholdViolation,
    NodePermissionException,
    DataError,
    AlgorithmExecutionError,
)

current_path = Path(__file__).parent
DATABASE_LABEL = "Database"


def _load_family_dfs(family: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not (current_path / family / "a.csv").exists():
        raise FileNotFoundError(f"Data files not found for family {family}!")
    return (
        pd.read_csv(current_path / family / "a.csv"),
        pd.read_csv(current_path / family / "b.csv"),
        pd.read_csv(current_path / family / "c.csv"),
    )


def get_mock_network(
    family: str,
    dfs: list[pd.DataFrame] | None = None,
) -> tuple[MockNetwork, object, list[dict], list[int]]:
    if dfs is None:
        dfs = list(_load_family_dfs(family))
    network = MockNetwork(
        datasets=[
            {DATABASE_LABEL: {"database": dfs[0]}},
            {DATABASE_LABEL: {"database": dfs[1]}},
            {DATABASE_LABEL: {"database": dfs[2]}},
        ],
        module_name="v6-glm-py",
    )
    client = network.user_client
    databases = [{"type": "dataframe", "dataframe_id": network.hq.dataframes[0]["id"]}]
    org_ids = [organization["id"] for organization in client.organization.list()]
    return network, client, databases, org_ids


def get_mock_network_poisson(dfs: list[pd.DataFrame] | None = None):
    return get_mock_network("poisson", dfs)


def get_mock_network_binomial(dfs: list[pd.DataFrame] | None = None):
    return get_mock_network("binomial", dfs)


def get_mock_network_gaussian():
    return get_mock_network("gaussian")


def get_mock_network_survival():
    return get_mock_network("survival")


def test_central_1_iteration():
    _, client, databases, org_ids = get_mock_network_poisson()
    central_task = client.task.create(
        method="glm",
        arguments={
            "outcome_variable": "num_awards",
            "predictor_variables": ["prog", "math"],
            "family": "poisson",
            "max_iterations": 1,
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    details = results[0]["details"]
    assert details["converged"] == False
    assert details["iterations"] == 1
    assert details["dispersion"] == 1
    assert details["is_dispersion_estimated"] == False
    assert details["num_observations"] == 200
    assert details["num_variables"] == 4


def test_central_until_convergence_poisson(assert_almost_equal: callable):
    """Test the GLM algorithm with Poisson family until convergence"""
    _, client, databases, org_ids = get_mock_network_poisson()
    central_task = client.task.create(
        method="glm",
        arguments={
            "outcome_variable": "num_awards",
            "predictor_variables": ["prog", "math"],
            "family": "poisson",
            "category_reference_values": {"prog": "General"},
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    coefficients = results[0]["coefficients"]
    details = results[0]["details"]
    assert_almost_equal(coefficients["beta"]["Intercept"], -5.24712)
    assert_almost_equal(coefficients["beta"]["prog[T.Academic]"], 1.08385)
    assert_almost_equal(coefficients["beta"]["prog[T.Vocational]"], 0.36980)
    assert_almost_equal(coefficients["beta"]["math"], 0.07015)
    assert_almost_equal(coefficients["p_value"]["Intercept"], 1.6013e-15)
    assert_almost_equal(coefficients["p_value"]["prog[T.Academic]"], 0.002483)
    assert_almost_equal(coefficients["p_value"]["prog[T.Vocational]"], 0.4018)
    assert_almost_equal(coefficients["p_value"]["math"], 3.62500e-11)
    assert_almost_equal(coefficients["std_error"]["Intercept"], 0.6584)
    assert_almost_equal(coefficients["std_error"]["prog[T.Academic]"], 0.3583)
    assert_almost_equal(coefficients["std_error"]["prog[T.Vocational]"], 0.44107)
    assert_almost_equal(coefficients["std_error"]["math"], 0.010599)
    assert_almost_equal(coefficients["z_value"]["Intercept"], -7.96887)
    assert_almost_equal(coefficients["z_value"]["prog[T.Academic]"], 3.025401)
    assert_almost_equal(coefficients["z_value"]["prog[T.Vocational]"], 0.83844)
    assert_almost_equal(coefficients["z_value"]["math"], 6.6186)

    assert details["converged"] == True
    assert details["iterations"] == 5
    assert details["dispersion"] == 1
    assert details["is_dispersion_estimated"] == False
    assert_almost_equal(details["deviance"], 189.4496)
    assert_almost_equal(details["null_deviance"], 287.67223)
    assert details["num_observations"] == 200
    assert details["num_variables"] == 4


def test_central_binomial_missing_categorical_reference_values(
    assert_almost_equal: callable,
):
    df_a, df_b, df_c = _load_family_dfs("binomial")
    df_a = df_a.loc[df_a["rank"] != 4].reset_index(drop=True)
    _, client, databases, org_ids = get_mock_network_binomial([df_a, df_b, df_c])

    central_task = client.task.create(
        method="glm",
        arguments={
            "outcome_variable": "admit",
            "predictor_variables": ["gre", "gpa", "rank"],
            "family": "binomial",
            "categorical_predictors": ["rank"],
            "category_reference_values": {"rank": 1},
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    coefficients = results[0]["coefficients"]
    details = results[0]["details"]

    assert_almost_equal(coefficients["beta"]["Intercept"], -3.89)
    assert_almost_equal(coefficients["beta"]["gre"], 0.00232)
    assert_almost_equal(coefficients["beta"]["gpa"], 0.765)
    assert_almost_equal(coefficients["beta"]["rank[T.2]"], -0.677)
    assert_almost_equal(coefficients["beta"]["rank[T.3]"], -1.34)
    assert_almost_equal(coefficients["beta"]["rank[T.4]"], -1.57)

    assert_almost_equal(coefficients["std_error"]["Intercept"], 1.15)
    assert_almost_equal(coefficients["std_error"]["gre"], 0.00113)
    assert_almost_equal(coefficients["std_error"]["gpa"], 0.337)
    assert_almost_equal(coefficients["std_error"]["rank[T.2]"], 0.316)
    assert_almost_equal(coefficients["std_error"]["rank[T.3]"], 0.345)
    assert_almost_equal(coefficients["std_error"]["rank[T.4]"], 0.476)

    assert_almost_equal(coefficients["z_value"]["Intercept"], -3.39)
    assert_almost_equal(coefficients["z_value"]["gre"], 2.06)
    assert_almost_equal(coefficients["z_value"]["gpa"], 2.27)
    assert_almost_equal(coefficients["z_value"]["rank[T.2]"], -2.14)
    assert_almost_equal(coefficients["z_value"]["rank[T.3]"], -3.87)
    assert_almost_equal(coefficients["z_value"]["rank[T.4]"], -3.30)

    assert_almost_equal(coefficients["p_value"]["Intercept"], 0.000698)
    assert_almost_equal(coefficients["p_value"]["gre"], 0.0390)
    assert_almost_equal(coefficients["p_value"]["gpa"], 0.0231)
    assert_almost_equal(coefficients["p_value"]["rank[T.2]"], 0.0323)
    assert_almost_equal(coefficients["p_value"]["rank[T.3]"], 0.000107)
    assert_almost_equal(coefficients["p_value"]["rank[T.4]"], 0.000953)

    assert details["converged"] == True
    assert details["iterations"] == 4
    assert_almost_equal(details["dispersion"], 1.00)
    assert details["is_dispersion_estimated"] == False
    assert_almost_equal(details["deviance"], 439)
    assert_almost_equal(details["null_deviance"], 478)
    assert details["num_observations"] == 379
    assert details["num_variables"] == 6


def test_central_until_convergence_gaussian(assert_almost_equal: callable):
    _, client, databases, org_ids = get_mock_network_gaussian()
    central_task = client.task.create(
        method="glm",
        arguments={
            "outcome_variable": "Volume",
            "predictor_variables": ["Girth"],
            "family": "gaussian",
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    coefficients = results[0]["coefficients"]
    assert_almost_equal(coefficients["beta"]["Intercept"], -36.94346)
    assert_almost_equal(coefficients["beta"]["Girth"], 5.0658564)
    assert_almost_equal(coefficients["p_value"]["Intercept"], 4.86364e-23)
    assert_almost_equal(coefficients["p_value"]["Girth"], 2.229553e-37)
    assert_almost_equal(coefficients["std_error"]["Intercept"], 2.339522)
    assert_almost_equal(coefficients["std_error"]["Girth"], 0.171981)
    assert_almost_equal(coefficients["z_value"]["Intercept"], -15.7910)
    assert_almost_equal(coefficients["z_value"]["Girth"], 29.45576)
    details = results[0]["details"]
    assert details["converged"] == True
    assert_almost_equal(details["deviance"], 1048.6051)
    assert_almost_equal(details["dispersion"], 17.47675)
    assert details["is_dispersion_estimated"] == True
    assert details["iterations"] == 2
    assert_almost_equal(details["null_deviance"], 16212.1677)
    assert details["num_observations"] == 62
    assert details["num_variables"] == 2


def test_central_until_convergence_binomial(assert_almost_equal: callable):
    _, client, databases, org_ids = get_mock_network_binomial()
    central_task = client.task.create(
        method="glm",
        arguments={
            "outcome_variable": "admit",
            "predictor_variables": ["gre", "gpa", "rank"],
            "family": "binomial",
            "categorical_predictors": ["rank"],
            "category_reference_values": {"rank": 1},
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    coefficients = results[0]["coefficients"]
    assert_almost_equal(coefficients["beta"]["Intercept"], -3.989979)
    assert_almost_equal(coefficients["beta"]["gre"], 0.002264)
    assert_almost_equal(coefficients["beta"]["gpa"], 0.804038)
    assert_almost_equal(coefficients["beta"]["rank[T.2]"], -0.675442)
    assert_almost_equal(coefficients["beta"]["rank[T.3]"], -1.340204)
    assert_almost_equal(coefficients["beta"]["rank[T.4]"], -1.551464)
    assert_almost_equal(coefficients["p_value"]["Intercept"], 0.000465027)
    assert_almost_equal(coefficients["p_value"]["gre"], 0.038465)
    assert_almost_equal(coefficients["p_value"]["gpa"], 0.01538789)
    assert_almost_equal(coefficients["p_value"]["rank[T.2]"], 0.032828)
    assert_almost_equal(coefficients["p_value"]["rank[T.3]"], 0.00010394)
    assert_almost_equal(coefficients["p_value"]["rank[T.4]"], 0.00020471)
    assert_almost_equal(coefficients["std_error"]["Intercept"], 1.139950)
    assert_almost_equal(coefficients["std_error"]["gre"], 0.00109399)
    assert_almost_equal(coefficients["std_error"]["gpa"], 0.331819)
    assert_almost_equal(coefficients["std_error"]["rank[T.2]"], 0.31648)
    assert_almost_equal(coefficients["std_error"]["rank[T.3]"], 0.34530)
    assert_almost_equal(coefficients["std_error"]["rank[T.4]"], 0.41783)
    assert_almost_equal(coefficients["z_value"]["Intercept"], -3.500)
    assert_almost_equal(coefficients["z_value"]["gre"], 2.069863)
    assert_almost_equal(coefficients["z_value"]["gpa"], 2.423)
    assert_almost_equal(coefficients["z_value"]["rank[T.2]"], -2.13417)
    assert_almost_equal(coefficients["z_value"]["rank[T.3]"], -3.88120)
    assert_almost_equal(coefficients["z_value"]["rank[T.4]"], -3.71313)

    details = results[0]["details"]
    assert details["converged"] == True
    assert_almost_equal(details["deviance"], 458.51749)
    assert details["dispersion"] == 1
    assert details["is_dispersion_estimated"] == False
    assert details["iterations"] == 4
    assert_almost_equal(details["null_deviance"], 499.9765)
    assert details["num_observations"] == 400
    assert details["num_variables"] == 6


@pytest.mark.filterwarnings("ignore:The Log link function:UserWarning")
def test_central_until_convergence_binomial_rr(assert_almost_equal: callable):
    """Log-link (relative risk) binomial must match a pooled statsmodels Log-link fit"""
    df_a, df_b, df_c = _load_family_dfs("binomial")
    _, client, databases, org_ids = get_mock_network_binomial([df_a, df_b, df_c])
    central_task = client.task.create(
        method="glm",
        arguments={
            "outcome_variable": "admit",
            "predictor_variables": ["gre", "gpa", "rank"],
            "family": "binomial",
            "categorical_predictors": ["rank"],
            "category_reference_values": {"rank": 1},
            "link_function": "log",
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    coefficients = results[0]["coefficients"]
    details = results[0]["details"]

    # pooled reference: statsmodels on the same rows, binomial with log link
    pooled = pd.concat([df_a, df_b, df_c], ignore_index=True)
    reference = smf.glm(
        "admit ~ gre + gpa + C(rank, Treatment(reference=1))",
        data=pooled,
        family=sm.families.Binomial(sm.families.links.Log()),
    ).fit()

    def simplify(name: str) -> str:
        return name.replace("C(rank, Treatment(reference=1))[T.", "rank[T.")

    for name, ref_beta in reference.params.items():
        np.testing.assert_allclose(
            float(coefficients["beta"][simplify(name)]), float(ref_beta), rtol=1e-4
        )
    for name, ref_bse in reference.bse.items():
        np.testing.assert_allclose(
            float(coefficients["std_error"][simplify(name)]),
            float(ref_bse),
            rtol=1e-4,
        )

    # reference values from the pooled statsmodels fit
    assert_almost_equal(coefficients["beta"]["Intercept"], -3.011994)
    assert_almost_equal(coefficients["beta"]["rank[T.2]"], -0.320824)
    assert_almost_equal(coefficients["beta"]["rank[T.3]"], -0.767611)
    assert_almost_equal(coefficients["beta"]["rank[T.4]"], -0.954941)

    assert details["converged"] == True
    assert details["dispersion"] == 1
    assert details["is_dispersion_estimated"] == False
    assert_almost_equal(details["deviance"], 460.0214)
    assert_almost_equal(details["null_deviance"], 499.9765)


def test_central_binomial_with_formula(assert_almost_equal: callable):
    _, client, databases, org_ids = get_mock_network_binomial()
    central_task = client.task.create(
        method="glm",
        arguments={
            "formula": "admit ~ gre + gpa + I(rank == 3)",
            "family": "binomial",
            "categorical_predictors": ["rank"],
            "category_reference_values": {"rank": 1},
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    coefficients = results[0]["coefficients"]
    assert_almost_equal(coefficients["beta"]["Intercept"], -5.03136)
    assert_almost_equal(coefficients["beta"]["gre"], 0.0024847)
    assert_almost_equal(coefficients["beta"]["gpa"], 0.8674160)
    assert_almost_equal(coefficients["beta"]["I(rank == 3)"], -0.65508)
    assert_almost_equal(coefficients["p_value"]["Intercept"], 4.085592e-06)
    assert_almost_equal(coefficients["p_value"]["gre"], 0.02005)
    assert_almost_equal(coefficients["p_value"]["gpa"], 0.00770)
    assert_almost_equal(coefficients["p_value"]["I(rank == 3)"], 0.01118)
    assert_almost_equal(coefficients["std_error"]["Intercept"], 1.092117)
    assert_almost_equal(coefficients["std_error"]["gre"], 0.0010685)
    assert_almost_equal(coefficients["std_error"]["gpa"], 0.3255194)
    assert_almost_equal(coefficients["std_error"]["I(rank == 3)"], 0.258222)
    assert_almost_equal(coefficients["z_value"]["Intercept"], -4.60698)
    assert_almost_equal(coefficients["z_value"]["gre"], 2.32533)
    assert_almost_equal(coefficients["z_value"]["gpa"], 2.66471)
    assert_almost_equal(coefficients["z_value"]["I(rank == 3)"], -2.5368)

    details = results[0]["details"]
    assert details["converged"] == True
    assert_almost_equal(details["deviance"], 473.571245172)
    assert details["dispersion"] == 1
    assert details["is_dispersion_estimated"] == False
    assert details["iterations"] == 4
    assert_almost_equal(details["null_deviance"], 499.9765)
    assert details["num_observations"] == 400
    assert details["num_variables"] == 4


def test_central_binomial_with_formula_2(assert_almost_equal: callable):
    _, client, databases, org_ids = get_mock_network_binomial()
    central_task = client.task.create(
        method="glm",
        arguments={
            "formula": "admit ~ rank + I(log(gre) + gpa)",
            "family": "binomial",
            "categorical_predictors": ["rank"],
            "category_reference_values": {"rank": 1},
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    coefficients = results[0]["coefficients"]
    assert_almost_equal(coefficients["beta"]["Intercept"], -9.10991938)
    assert_almost_equal(coefficients["beta"]["I(log(gre) + gpa)"], 0.942246)
    assert_almost_equal(coefficients["beta"]["rank[T.2]"], -0.67615)
    assert_almost_equal(coefficients["beta"]["rank[T.3]"], -1.35706)
    assert_almost_equal(coefficients["beta"]["rank[T.4]"], -1.55692)

    details = results[0]["details"]
    assert_almost_equal(details["deviance"], 458.8201015594518)
    assert details["iterations"] == 4
    assert_almost_equal(details["null_deviance"], 499.9765)
    assert details["num_observations"] == 400
    assert details["num_variables"] == 5


def test_central_survival(assert_almost_equal: callable):
    _, client, databases, org_ids = get_mock_network_survival()
    central_task = client.task.create(
        method="glm",
        arguments={
            "outcome_variable": "status",
            "predictor_variables": ["sex", "age"],
            "family": "survival",
            "survival_sensor_column": "survival_sensor_column",
            "categorical_predictors": ["sex"],
            "category_reference_values": {"sex": 0},
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    coefficients = results[0]["coefficients"]
    assert_almost_equal(coefficients["beta"]["Intercept"], -1.29697)
    assert_almost_equal(coefficients["beta"]["age"], 0.0102645)
    assert_almost_equal(coefficients["beta"]["sex[T.1]"], 0.0215628)
    assert_almost_equal(coefficients["p_value"]["Intercept"], 3.6631e-05)
    assert_almost_equal(coefficients["p_value"]["age"], 0.14887)
    assert_almost_equal(coefficients["p_value"]["sex[T.1]"], 0.8594638)
    assert_almost_equal(coefficients["std_error"]["Intercept"], 0.31420694)
    assert_almost_equal(coefficients["std_error"]["age"], 0.007110791)
    assert_almost_equal(coefficients["std_error"]["sex[T.1]"], 0.121785)
    assert_almost_equal(coefficients["z_value"]["Intercept"], -4.1277603)
    assert_almost_equal(coefficients["z_value"]["age"], 1.4435127068)
    assert_almost_equal(coefficients["z_value"]["sex[T.1]"], 0.177056648)

    details = results[0]["details"]
    assert details["converged"] == True
    assert_almost_equal(details["deviance"], 407.594184)
    assert details["dispersion"] == 1
    assert details["is_dispersion_estimated"] == False
    assert details["iterations"] == 9
    assert_almost_equal(details["null_deviance"], 380.052351)
    assert details["num_observations"] == 1000
    assert details["num_variables"] == 3


def test_wrong_user_input():
    _, client, databases, org_ids = get_mock_network_poisson()
    arguments = {
        "outcome_variable": "num_awards",
        "predictor_variables": ["prog", "math"],
        "family": "poisson",
        "category_reference_values": {"prog": "General"},
    }
    task_kwargs = {
        "method": "glm",
        "organizations": [org_ids[0]],
        "databases": databases,
    }

    with pytest.raises((UserInputError, SystemExit)):
        wrong_arguments = deepcopy(arguments)
        wrong_arguments["family"] = "non-existing-family"
        client.task.create(arguments=wrong_arguments, **task_kwargs)

    with pytest.raises((UserInputError, SystemExit)):
        wrong_arguments = deepcopy(arguments)
        wrong_arguments.pop("predictor_variables")
        wrong_arguments.pop("outcome_variable")
        client.task.create(arguments=wrong_arguments, **task_kwargs)

    os.environ["GLM_ALLOWED_COLUMNS"] = "bla,bla2"
    with pytest.raises((NodePermissionException, SystemExit)):
        client.task.create(arguments=arguments, **task_kwargs)
    os.environ["GLM_ALLOWED_COLUMNS"] = "prog,math,num_awards"
    client.task.create(arguments=arguments, **task_kwargs)
    del os.environ["GLM_ALLOWED_COLUMNS"]

    os.environ["GLM_DISALLOWED_COLUMNS"] = "prog"
    with pytest.raises((NodePermissionException, SystemExit)):
        client.task.create(arguments=arguments, **task_kwargs)
    os.environ["GLM_DISALLOWED_COLUMNS"] = "bla,bla2"
    client.task.create(arguments=arguments, **task_kwargs)
    del os.environ["GLM_DISALLOWED_COLUMNS"]

    with pytest.raises((UserInputError, SystemExit)):
        survival_arguments = deepcopy(arguments)
        survival_arguments["family"] = "survival"
        client.task.create(arguments=survival_arguments, **task_kwargs)

    df_a, df_b, df_c = _load_family_dfs("poisson")
    _, client, databases, org_ids = get_mock_network_poisson([df_a.head(3), df_b, df_c])
    with pytest.raises((PrivacyThresholdViolation, SystemExit)):
        client.task.create(arguments=arguments, **task_kwargs)

    df_a = deepcopy(df_a)
    df_a["prog"] = None
    _, client, databases, org_ids = get_mock_network_poisson([df_a, df_b, df_c])
    with pytest.raises((PrivacyThresholdViolation, SystemExit)):
        client.task.create(arguments=arguments, **task_kwargs)

    many_var_df = deepcopy(df_a)
    for col in range(20):
        many_var_df[f"col_{col}"] = 1
    _, client, databases, org_ids = get_mock_network_poisson(
        [many_var_df, many_var_df, many_var_df]
    )
    with pytest.raises((PrivacyThresholdViolation, SystemExit)):
        extra_arguments = deepcopy(arguments)
        extra_arguments["predictor_variables"].extend(
            [f"col_{col}" for col in range(20)]
        )
        client.task.create(arguments=extra_arguments, **task_kwargs)

    df_a, df_b, _ = _load_family_dfs("poisson")
    network = MockNetwork(
        datasets=[
            {DATABASE_LABEL: {"database": df_a}},
            {DATABASE_LABEL: {"database": df_b}},
        ],
        module_name="v6-glm-py",
    )
    client = network.user_client
    databases = [{"type": "dataframe", "dataframe_id": network.hq.dataframes[0]["id"]}]
    org_ids = [organization["id"] for organization in client.organization.list()]
    with pytest.raises((UserInputError, SystemExit)):
        client.task.create(
            method="glm",
            arguments=arguments,
            organizations=[org_ids[0]],
            databases=databases,
        )


def assert_raised(excinfo, expected_exception):
    """Assert that the expected exception was raised.

    MockNetwork wraps exceptions raised in the algorithm code in
    SystemExit(1); the original exception is then available as __context__.
    """
    if isinstance(excinfo.value, SystemExit):
        context = excinfo.value.__context__
        assert isinstance(
            context, expected_exception
        ), f"Expected {expected_exception.__name__} in __context__, got {context!r}"
    else:
        assert isinstance(excinfo.value, expected_exception)


def test_family_name_is_case_insensitive(assert_almost_equal: callable):
    """A capitalised family name should behave the same as lowercase"""
    _, client, databases, org_ids = get_mock_network_poisson()
    central_task = client.task.create(
        method="glm",
        arguments={
            "outcome_variable": "num_awards",
            "predictor_variables": ["prog", "math"],
            "family": "Poisson",
            "category_reference_values": {"prog": "General"},
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    coefficients = results[0]["coefficients"]
    details = results[0]["details"]
    assert_almost_equal(coefficients["beta"]["Intercept"], -5.24712)
    assert_almost_equal(coefficients["beta"]["math"], 0.07015)
    assert details["converged"] == True


def test_invalid_max_iterations_and_tolerance():
    """max_iterations < 1 and tolerance_level <= 0 must raise UserInputError"""
    _, client, databases, org_ids = get_mock_network_poisson()
    arguments = {
        "outcome_variable": "num_awards",
        "predictor_variables": ["prog", "math"],
        "family": "poisson",
    }
    task_kwargs = {
        "method": "glm",
        "organizations": [org_ids[0]],
        "databases": databases,
    }

    with pytest.raises((UserInputError, SystemExit)) as excinfo:
        wrong_arguments = deepcopy(arguments)
        wrong_arguments["max_iterations"] = 0
        client.task.create(arguments=wrong_arguments, **task_kwargs)
    assert_raised(excinfo, UserInputError)

    with pytest.raises((UserInputError, SystemExit)) as excinfo:
        wrong_arguments = deepcopy(arguments)
        wrong_arguments["tolerance_level"] = 0
        client.task.create(arguments=wrong_arguments, **task_kwargs)
    assert_raised(excinfo, UserInputError)

    with pytest.raises((UserInputError, SystemExit)) as excinfo:
        wrong_arguments = deepcopy(arguments)
        wrong_arguments["tolerance_level"] = -1e-8
        client.task.create(arguments=wrong_arguments, **task_kwargs)
    assert_raised(excinfo, UserInputError)


def test_survival_requires_sensor_column_regardless_of_case():
    """family='SURVIVAL' without survival_sensor_column must raise UserInputError"""
    _, client, databases, org_ids = get_mock_network_survival()
    arguments = {
        "outcome_variable": "status",
        "predictor_variables": ["sex", "age"],
        "family": "SURVIVAL",
    }
    with pytest.raises((UserInputError, SystemExit)) as excinfo:
        client.task.create(
            method="glm",
            arguments=arguments,
            organizations=[org_ids[0]],
            databases=databases,
        )
    assert_raised(excinfo, UserInputError)


def test_binomial_rejects_outcome_outside_unit_interval():
    """Binomial outcomes must be 0/1 or proportions in [0, 1]"""
    df_a, df_b, df_c = _load_family_dfs("binomial")
    df_a = deepcopy(df_a)
    df_a.loc[df_a.index[0], "admit"] = 2
    _, client, databases, org_ids = get_mock_network_binomial([df_a, df_b, df_c])
    arguments = {
        "outcome_variable": "admit",
        "predictor_variables": ["gre", "gpa"],
        "family": "binomial",
    }
    with pytest.raises((DataError, SystemExit)) as excinfo:
        client.task.create(
            method="glm",
            arguments=arguments,
            organizations=[org_ids[0]],
            databases=databases,
        )
    assert_raised(excinfo, DataError)


def test_binomial_log_link_rejects_proportions():
    """With the log link, proportions are not allowed - only 0/1"""
    df_a, df_b, df_c = _load_family_dfs("binomial")
    df_a = deepcopy(df_a)
    df_a["admit"] = df_a["admit"].astype(float)
    df_a.loc[df_a.index[0], "admit"] = 0.5
    _, client, databases, org_ids = get_mock_network_binomial([df_a, df_b, df_c])
    arguments = {
        "outcome_variable": "admit",
        "predictor_variables": ["gre", "gpa"],
        "family": "binomial",
        "link_function": "log",
    }
    with pytest.raises((DataError, SystemExit)) as excinfo:
        client.task.create(
            method="glm",
            arguments=arguments,
            organizations=[org_ids[0]],
            databases=databases,
        )
    assert_raised(excinfo, DataError)


def test_poisson_rejects_non_integer_and_negative_outcomes():
    """Poisson outcomes must be non-negative integers"""
    df_a, df_b, df_c = _load_family_dfs("poisson")
    arguments = {
        "outcome_variable": "num_awards",
        "predictor_variables": ["prog", "math"],
        "family": "poisson",
    }

    for bad_value in (0.5, -1):
        df_a_bad = deepcopy(df_a)
        df_a_bad["num_awards"] = df_a_bad["num_awards"].astype(float)
        df_a_bad.loc[df_a_bad.index[0], "num_awards"] = bad_value
        _, client, databases, org_ids = get_mock_network_poisson([df_a_bad, df_b, df_c])
        with pytest.raises((DataError, SystemExit)) as excinfo:
            client.task.create(
                method="glm",
                arguments=arguments,
                organizations=[org_ids[0]],
                databases=databases,
            )
        assert_raised(excinfo, DataError)


def test_collinear_predictors_raise_clear_error():
    """A singular design matrix must raise a clear error, not a raw LinAlgError"""
    df_a, df_b, df_c = _load_family_dfs("poisson")
    dfs = []
    for df in (df_a, df_b, df_c):
        df = deepcopy(df)
        df["math2"] = 2 * df["math"]
        dfs.append(df)
    _, client, databases, org_ids = get_mock_network_poisson(dfs)
    arguments = {
        "outcome_variable": "num_awards",
        "predictor_variables": ["math", "math2"],
        "family": "poisson",
    }
    with pytest.raises((AlgorithmExecutionError, SystemExit)) as excinfo:
        client.task.create(
            method="glm",
            arguments=arguments,
            organizations=[org_ids[0]],
            databases=databases,
        )
    assert_raised(excinfo, AlgorithmExecutionError)


def test_perfect_fit_converges_without_division_by_zero(assert_almost_equal: callable):
    """A perfect fit (deviance exactly 0) must converge, not raise ZeroDivisionError"""
    dfs = []
    for df in _load_family_dfs("gaussian"):
        df = deepcopy(df)
        df["Volume"] = 2 * df["Girth"] + 1
        dfs.append(df)
    _, client, databases, org_ids = get_mock_network("gaussian", dfs)
    central_task = client.task.create(
        method="glm",
        arguments={
            "outcome_variable": "Volume",
            "predictor_variables": ["Girth"],
            "family": "gaussian",
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))

    coefficients = results[0]["coefficients"]
    details = results[0]["details"]
    assert details["converged"] == True
    assert_almost_equal(details["deviance"], 0)
    assert_almost_equal(coefficients["beta"]["Intercept"], 1.0)
    assert_almost_equal(coefficients["beta"]["Girth"], 2.0)


def test_negative_final_deviance_raises_error(monkeypatch):
    """A negative or non-finite final deviance must raise a clear error, not be
    reported as a converged result (e.g. log link driving mu outside (0, 1))"""
    import importlib

    central = importlib.import_module("v6-glm-py.central")
    _, client, databases, org_ids = get_mock_network_binomial()
    real_compute_deviance = central.compute_total_deviance

    def fake_compute_deviance(partials):
        result = real_compute_deviance(partials)
        result["new"] = -1.0
        return result

    monkeypatch.setattr(central, "compute_total_deviance", fake_compute_deviance)
    arguments = {
        "outcome_variable": "admit",
        "predictor_variables": ["gre", "gpa"],
        "family": "binomial",
        "max_iterations": 1,
    }
    with pytest.raises((AlgorithmExecutionError, SystemExit)) as excinfo:
        client.task.create(
            method="glm",
            arguments=arguments,
            organizations=[org_ids[0]],
            databases=databases,
        )
    assert_raised(excinfo, AlgorithmExecutionError)


def test_get_categorical_levels_unions_forced_and_string_columns():
    """String columns are detected even when categorical_predictors is set,
    and missing values are excluded from the reported levels"""
    df = pd.DataFrame(
        {
            "y": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "group": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
            "city": ["a", "b", "a", "b", "a", "b", "a", None, "a", "b", "a", "b"],
        }
    )
    _, client, databases, org_ids = get_mock_network("poisson", [df, df, df])
    task = client.task.create(
        method="get_categorical_levels",
        arguments={
            "columns": ["y", "group", "city"],
            "categorical_predictors": ["group"],
        },
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(task.get("id"))

    levels = results[0]
    assert set(levels["group"]) == {1, 2}
    # the string column is included despite categorical_predictors being set,
    # and the missing value is not reported as a level
    assert set(levels["city"]) == {"a", "b"}


def assert_matches_pooled_statsmodels(coefficients, pooled, formula, family):
    """Compare federated coefficients against a pooled statsmodels fit on the
    same rows (rtol 1e-4)"""
    families = {
        "binomial": sm.families.Binomial(),
        "poisson": sm.families.Poisson(),
        "gaussian": sm.families.Gaussian(),
    }
    reference = smf.glm(formula, data=pooled, family=families[family]).fit()

    def simplify(name: str) -> str:
        name = re.sub(
            r"C\(([^,]+), Treatment\(reference=[^\)]+\)\)\[([^\]]+)\]",
            r"\1[\2]",
            name,
        )
        return re.sub(r"C\(([^,\)]+)\)\[([^\]]+)\]", r"\1[\2]", name)

    for name, ref_beta in reference.params.items():
        np.testing.assert_allclose(
            float(coefficients["beta"][simplify(name)]), float(ref_beta), rtol=1e-4
        )


BINOMIAL_FORMULA = "admit ~ gre + gpa + C(rank, Treatment(reference=1))"
BINOMIAL_ARGUMENTS = {
    "outcome_variable": "admit",
    "predictor_variables": ["gre", "gpa", "rank"],
    "family": "binomial",
    "categorical_predictors": ["rank"],
    "category_reference_values": {"rank": 1},
}


def run_binomial(dfs):
    _, client, databases, org_ids = get_mock_network_binomial(dfs)
    central_task = client.task.create(
        method="glm",
        arguments=BINOMIAL_ARGUMENTS,
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))
    return results[0]


def test_node_lacking_a_middle_level():
    """A node without one of the levels must not distort the global fit"""
    df_a, df_b, df_c = _load_family_dfs("binomial")
    df_a = df_a.loc[df_a["rank"] != 3].reset_index(drop=True)
    result = run_binomial([df_a, df_b, df_c])
    assert result["details"]["converged"] == True
    pooled = pd.concat([df_a, df_b, df_c], ignore_index=True)
    assert_matches_pooled_statsmodels(
        result["coefficients"], pooled, BINOMIAL_FORMULA, "binomial"
    )


def test_last_node_lacking_a_level():
    """The last node lacking a level must not crash the computation"""
    df_a, df_b, df_c = _load_family_dfs("binomial")
    df_c = df_c.loc[df_c["rank"] != 4].reset_index(drop=True)
    result = run_binomial([df_a, df_b, df_c])
    assert result["details"]["converged"] == True
    pooled = pd.concat([df_a, df_b, df_c], ignore_index=True)
    assert_matches_pooled_statsmodels(
        result["coefficients"], pooled, BINOMIAL_FORMULA, "binomial"
    )


def test_node_lacking_the_reference_level():
    """A node without the reference level must build the same design columns"""
    df_a, df_b, df_c = _load_family_dfs("binomial")
    df_a = df_a.loc[df_a["rank"] != 1].reset_index(drop=True)
    result = run_binomial([df_a, df_b, df_c])
    assert result["details"]["converged"] == True
    pooled = pd.concat([df_a, df_b, df_c], ignore_index=True)
    assert_matches_pooled_statsmodels(
        result["coefficients"], pooled, BINOMIAL_FORMULA, "binomial"
    )


def test_string_column_with_categorical_predictors_set():
    """A string column must be harmonised across nodes even when
    categorical_predictors is set (it used to be ignored then)"""
    rng = np.random.default_rng(42)
    n = 300
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "y": (rng.poisson(np.exp(0.3 * x)) > 0).astype(int),
            "grp": rng.integers(1, 4, size=n),
            "city": rng.choice(["a", "b", "c"], size=n),
            "x": x,
        }
    )
    df_a, df_b, df_c = df.iloc[0::3], df.iloc[1::3], df.iloc[2::3]
    # node b lacks city level "c"
    df_b = df_b.loc[df_b["city"] != "c"].reset_index(drop=True)
    dfs = [df_a.reset_index(drop=True), df_b, df_c.reset_index(drop=True)]
    _, client, databases, org_ids = get_mock_network("poisson", dfs)
    arguments = {
        "outcome_variable": "y",
        "predictor_variables": ["grp", "city", "x"],
        "family": "poisson",
        "categorical_predictors": ["grp"],
    }
    central_task = client.task.create(
        method="glm",
        arguments=arguments,
        organizations=[org_ids[0]],
        databases=databases,
    )
    results = client.wait_for_results(central_task.get("id"))
    result = results[0]
    assert result["details"]["converged"] == True
    pooled = pd.concat(dfs, ignore_index=True)
    assert_matches_pooled_statsmodels(
        result["coefficients"],
        pooled,
        "y ~ C(grp) + C(city) + x",
        "poisson",
    )
