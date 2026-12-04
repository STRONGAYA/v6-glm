"""
The guard functions of the GLM algorithm, separated from the maths and the
vantage6 orchestration.

Everything in this module is a plain function that either returns None or
raises; none of them log values or counts. The partials, the data manager and
central call into these functions.
"""

import numpy as np
import pandas as pd
from formulaic import Formula

from vantage6.algorithm.tools.util import get_env_var
from vantage6.algorithm.tools.exceptions import (
    PrivacyThresholdViolation,
    NodePermissionException,
    DataError,
    AlgorithmExecutionError,
)

from .constants import (
    DEFAULT_MINIMUM_ROWS,
    DEFAULT_MIN_ROWS_PER_CATEGORY,
    DEFAULT_MAX_PCT_PARAMS_VS_OBS,
    ENVVAR_ALLOWED_COLUMNS,
    ENVVAR_DISALLOWED_COLUMNS,
    ENVVAR_MINIMUM_ROWS,
    ENVVAR_MIN_ROWS_PER_CATEGORY,
    ENVVAR_MAX_PCT_PARAMS_OVER_OBS,
)


def check_num_variables_vs_observations(df: pd.DataFrame, num_variables: int) -> None:
    """
    Check that the privacy threshold is not violated.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe containing the data.
    num_variables : int
        The number of variables in the model.

    Raises
    ------
    PrivacyThresholdViolation
        If the privacy threshold is violated.
    """
    # before returning the data, check that the model has limited risks of
    # overfitting. If too many variables are used, there is a chance the data
    # will be reproducible. This is a security measure to prevent data leakage.
    max_pct_vars_vs_obs = get_env_var(
        ENVVAR_MAX_PCT_PARAMS_OVER_OBS, DEFAULT_MAX_PCT_PARAMS_VS_OBS, as_type="int"
    )
    if num_variables * 100 / len(df) > max_pct_vars_vs_obs:
        raise PrivacyThresholdViolation(
            "Number of variables is too high compared to the number of observations. "
            f"This is not allowed to be more than {max_pct_vars_vs_obs}% but is "
            f"{num_variables * 100 / len(df)}%."
        )


def check_min_rows_per_category(
    df: pd.DataFrame, categorical_columns: list[str]
) -> None:
    """
    Check the privacy of the categorical columns - i.e. are there categories
    with too few values to share them?

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe containing the data.
    categorical_columns : list[str]
        The categorical columns to check.

    Raises
    ------
    PrivacyThresholdViolation
        If a category has too few matches to share that it exists.
    """
    min_rows = get_env_var(
        ENVVAR_MIN_ROWS_PER_CATEGORY,
        DEFAULT_MIN_ROWS_PER_CATEGORY,
        as_type="int",
    )

    for col in categorical_columns:
        for unique_value in df[col].unique():
            if pd.isna(unique_value):
                continue
            if df[col].value_counts()[unique_value] < min_rows:
                raise PrivacyThresholdViolation(
                    f"The column {col} has a category with too few matches to share "
                    "that it exists."
                )


def check_dataframe_min_rows_and_columns(df: pd.DataFrame, formula: str) -> None:
    """
    Do privacy checks on the data after initializing the GLMDataManager.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe containing the data.
    formula : str
        The formula to use for the GLM.

    Raises
    ------
    PrivacyThresholdViolation
        If the data contains too few rows or a column has too few non-null
        values.
    NodePermissionException
        If a requested column is not allowed by the node administrator.
    """
    # check if dataframe is long enough
    min_rows = get_env_var(
        ENVVAR_MINIMUM_ROWS, default=DEFAULT_MINIMUM_ROWS, as_type="int"
    )
    if len(df) < min_rows:
        raise PrivacyThresholdViolation(
            f"Data contains less than {min_rows} rows. Refusing to "
            "handle this computation, as it may lead to privacy issues."
        )

    # check which columns the formula needs. These require some additional checks
    columns_used = Formula(formula).required_variables

    # check that a column has at least required number of non-null values
    for col in columns_used:
        if df[col].count() < min_rows:
            raise PrivacyThresholdViolation(
                f"Column {col} contains less than {min_rows} non-null values. "
                "Refusing to handle this computation, as it may lead to privacy "
                "issues."
            )

    # Check if requested columns are allowed to be used for GLM by node admin
    allowed_columns = get_env_var(ENVVAR_ALLOWED_COLUMNS)
    if allowed_columns:
        allowed_columns = allowed_columns.split(",")
        for col in columns_used:
            if col not in allowed_columns:
                raise NodePermissionException(
                    f"The node administrator does not allow '{col}' to be requested"
                    " in this algorithm computation. Please contact the node "
                    "administrator for more information."
                )
    non_allowed_collumns = get_env_var(ENVVAR_DISALLOWED_COLUMNS)
    if non_allowed_collumns:
        non_allowed_collumns = non_allowed_collumns.split(",")
        for col in columns_used:
            if col in non_allowed_collumns:
                raise NodePermissionException(
                    f"The node administrator does not allow '{col}' to be requested"
                    " in this algorithm computation. Please contact the node "
                    "administrator for more information."
                )


def check_outcome(y: pd.Series, family_str: str, link_function: str | None) -> None:
    """
    Check that the outcome variable is valid for the chosen family.

    Parameters
    ----------
    y : pd.Series
        The response variable.
    family_str : str
        The family of the GLM (e.g., 'gaussian', 'binomial').
    link_function : str | None
        The link function to use for binomial family.

    Raises
    ------
    DataError
        If the outcome variable contains values that are impossible for the
        chosen family. The offending values are not included in the error
        message.
    """
    # missing values are out of scope here; only check the present values
    y = y.squeeze().dropna()

    from .common import Family

    if family_str == Family.BINOMIAL.value:
        if link_function == "log":
            # relative risks require binary outcomes
            if not set(y.unique()).issubset({0, 1}):
                raise DataError(
                    "For binomial family with log link_function (relative "
                    "risks), the response variable must contain only 0s and 1s."
                )
        elif not ((y >= 0) & (y <= 1)).all():
            raise DataError(
                "For binomial family, the response variable must contain only "
                "0s and 1s or proportions between 0 and 1."
            )
    elif family_str == Family.POISSON.value:
        if not ((y >= 0) & (y == np.floor(y))).all():
            raise DataError(
                "For poisson family, the response variable must contain only "
                "non-negative integers."
            )


def check_partial_results(results: list[dict], required_keys: list[str]) -> None:
    """
    Check that each of the partial results contains complete data

    Parameters
    ----------
    results : list[dict]
        The partial results from the nodes.
    required_keys : list[str]
        The keys each result must contain.

    Raises
    ------
    AlgorithmExecutionError
        If a result is missing or incomplete.
    """
    for result in results:
        if result is None:
            raise AlgorithmExecutionError(
                "At least one of the nodes returned invalid result. Please check the "
                "logs."
            )
        for key in required_keys:
            if key not in result:
                raise AlgorithmExecutionError(
                    "At least one of the nodes returned incomplete result. Please check"
                    " the logs."
                )
