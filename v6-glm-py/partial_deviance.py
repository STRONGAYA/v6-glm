import pandas as pd

from vantage6.common import info
from vantage6.algorithm.decorator.action import federated
from vantage6.algorithm.decorator.data import dataframe

from .common import GLMDataManager
from .glm_logic import compute_local_deviances


@federated
@dataframe(1)
def compute_local_deviance(
    df: pd.DataFrame,
    formula: str,
    family: str,
    is_first_iteration: bool,
    global_average_outcome_var: float,
    beta_coefficients: list[int],
    beta_coefficients_previous: list[int] | None = None,
    categorical_predictors: list[str] | None = None,
    survival_sensor_column: str | None = None,
    categorical_levels: dict | None = None,
    link_function: str | None = None,
) -> dict:
    """
    Compute the local deviance for a GLM model given the beta coefficients of the global
    model.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe containing the data.
    formula : str
        The formula specifying the model.
    family : str
        The family of the GLM (e.g., 'gaussian', 'binomial').
    is_first_iteration : bool
        Whether this is the first iteration of the model.
    global_average_outcome_var : float
        The global average of the response variable.
    beta_coefficients : list[int]
        The beta coefficients of the current model.
    beta_coefficients_previous : list[int]
        The beta coefficients of the previous model.
    categorical_predictors : list[str] | None
        Predictor variables that should be treated as categorical.
    survival_sensor_column : str | None
        An optional parameter for additional model specifications.
    categorical_levels : dict | None
        The categorical levels for the categorical predictors.
    link_function : str, optional
        The link function to use. For binomial family, can be 'logit' (default)
        or 'log' for relative risks.

    Returns
    -------
    dict
        The computed deviance values.
    """
    info("Computing local deviance")

    data_mgr = GLMDataManager(
        df,
        formula,
        family,
        categorical_predictors,
        survival_sensor_column,
        categorical_levels,
        link_function=link_function,
    )

    return compute_local_deviances(
        data_mgr,
        is_first_iteration,
        global_average_outcome_var,
        beta_coefficients,
        beta_coefficients_previous,
    )
