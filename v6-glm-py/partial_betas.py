import pandas as pd

from vantage6.common import info
from vantage6.algorithm.tools.util import get_env_var
from vantage6.algorithm.decorator.action import federated
from vantage6.algorithm.decorator.data import dataframe
from vantage6.algorithm.tools.exceptions import PrivacyThresholdViolation

from .common import GLMDataManager
from .glm_logic import compute_irls_matrices
from .constants import ENVVAR_MAX_PCT_PARAMS_OVER_OBS, DEFAULT_MAX_PCT_PARAMS_VS_OBS


@federated
@dataframe(1)
def compute_local_betas(
    df: pd.DataFrame,
    formula: str,
    family: str,
    is_first_iteration: bool,
    beta_coefficients: dict[str, float] | None = None,
    categorical_predictors: list[str] | None = None,
    survival_sensor_column: str = None,
    categorical_levels: dict | None = None,
    link_function: str | None = None,
) -> dict:
    """
    Compute beta coefficients for a GLM model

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
    beta_coefficients : dict[str, float] | None
        The beta coefficients. These must be provided if is_first_iteration is False.
    categorical_predictors : list[str] | None
        Predictor variables that should be treated as categorical.
    survival_sensor_column : str, optional
        An optional parameter for additional model specifications.
    categorical_levels : dict | None
        The categorical levels for the categorical predictors.
    link_function : str, optional
        The link function to use. For binomial family, can be 'logit' (default)
        or 'log' for relative risks.

    Returns
    -------
    dict
        The computed beta coefficients.
    """
    info("Started function to compute beta coefficients")

    # convert input dicts to pandas
    if beta_coefficients is not None:
        beta_coefficients = pd.Series(beta_coefficients)

    data_mgr = GLMDataManager(
        df,
        formula,
        family,
        categorical_predictors,
        survival_sensor_column,
        categorical_levels,
        link_function=link_function,
    )

    info("Computing beta coefficients")
    matrices = compute_irls_matrices(data_mgr, is_first_iteration, beta_coefficients)

    _check_privacy(df, matrices["num_variables"])

    return {
        "XTX": matrices["XTX"].to_dict(),
        "XTz": matrices["XTz"].to_dict(),
        "dispersion": matrices["dispersion"],
        "num_observations": len(df),
        "num_variables": matrices["num_variables"],
        "sum_y": float(data_mgr.y.sum().iloc[0]),
    }


def _check_privacy(df: pd.DataFrame, num_variables: int):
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
    # before returning the data, check that the model has limited risks of overfitting.
    # If too many variables are used, there is a chance the data will be reproducible.
    # This is a security measure to prevent data leakage.
    max_pct_vars_vs_obs = get_env_var(
        ENVVAR_MAX_PCT_PARAMS_OVER_OBS, DEFAULT_MAX_PCT_PARAMS_VS_OBS, as_type="int"
    )
    if num_variables * 100 / len(df) > max_pct_vars_vs_obs:
        raise PrivacyThresholdViolation(
            "Number of variables is too high compared to the number of observations. "
            f"This is not allowed to be more than {max_pct_vars_vs_obs}% but is "
            f"{num_variables * 100 / len(df)}%."
        )
