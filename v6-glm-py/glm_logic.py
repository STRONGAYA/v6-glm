"""
The maths of the GLM algorithm, separated from the vantage6 orchestration.

Everything in this module is a plain function over numpy/pandas objects: no
client, no subtasks, no logging. The decorated entry points in central.py
and partial_*.py call into these functions, so the numerics can be read (and
tested) on their own.
"""

from functools import reduce

import numpy as np
import pandas as pd

from vantage6.algorithm.tools.exceptions import AlgorithmExecutionError

from .common import Family, cast_to_pandas


def compute_irls_matrices(
    data_mgr,
    is_first_iteration: bool,
    beta_coefficients: pd.Series | None,
) -> dict:
    """
    Compute one IRLS step's matrices on a node.

    Parameters
    ----------
    data_mgr : GLMDataManager
        The data manager holding y, X and the family.
    is_first_iteration : bool
        Whether this is the first iteration of the model.
    beta_coefficients : pd.Series | None
        The beta coefficients. These must be provided if is_first_iteration
        is False.

    Returns
    -------
    dict
        XTX and XTz as DataFrames, the dispersion (None for non-Gaussian
        families) and the number of variables in the model.
    """
    y_column_names = data_mgr.y.columns

    eta = data_mgr.compute_eta(is_first_iteration, beta_coefficients)

    mu = data_mgr.compute_mu(eta, y_column_names)
    varg = data_mgr.family.variance(mu)
    varg = cast_to_pandas(varg, columns=y_column_names)

    # mu.eta(eta) in R: the derivative of the inverse link function, computed
    # the same way for every family. For the binomial family with log link
    # this is mu (exp(eta)), not mu * (1 - mu) as the logit link uses
    gprime = data_mgr.family.link.inverse_deriv(eta)
    gprime = cast_to_pandas(gprime, columns=y_column_names)

    # compute Z matrix and dispersion matrix
    y_minus_mu = data_mgr.y.sub(mu, axis=0)

    z = eta + (y_minus_mu / gprime)

    W = gprime**2 / varg

    if data_mgr.family_str == Family.GAUSSIAN.value:
        dispersion_matrix = W * (y_minus_mu / gprime) ** 2
        dispersion = float(dispersion_matrix.sum().iloc[0])
    else:
        # For non-Gaussian families, the dispersion is not estimated so we
        # don't need to share any information about it.
        dispersion = None

    XT_dot_X_times_W = data_mgr.X.T.dot(data_mgr.X.mul(W.iloc[:, 0], axis=0))
    XT_dot_W_times_z = data_mgr.X.T.dot(W * z)
    return {
        "XTX": XT_dot_X_times_W,
        "XTz": XT_dot_W_times_z,
        "dispersion": dispersion,
        "num_variables": len(data_mgr.X.columns),
    }


def compute_local_deviances(
    data_mgr,
    is_first_iteration: bool,
    global_average_outcome_var: float,
    beta_coefficients: dict | pd.Series,
    beta_coefficients_previous: dict | pd.Series | None,
) -> dict:
    """
    Compute the local deviance for a GLM model given the beta coefficients of
    the global model.

    Parameters
    ----------
    data_mgr : GLMDataManager
        The data manager holding y, X and the family.
    is_first_iteration : bool
        Whether this is the first iteration of the model.
    global_average_outcome_var : float
        The global average of the response variable.
    beta_coefficients : dict | pd.Series
        The beta coefficients of the current model.
    beta_coefficients_previous : dict | pd.Series | None
        The beta coefficients of the previous model.

    Returns
    -------
    dict
        The deviance_old, deviance_new and deviance_null values.
    """
    beta_coefficients = pd.Series(beta_coefficients)
    beta_coefficients_previous = pd.Series(beta_coefficients_previous)

    # update mu and compute deviance, then compute eta
    eta_old = data_mgr.compute_eta(is_first_iteration, beta_coefficients_previous)
    if is_first_iteration:
        data_mgr.set_mu_start()
        deviance_old = 0
    else:
        mu_old = data_mgr.compute_mu(eta_old)
        deviance_old = data_mgr.compute_deviance(mu_old)

    # update beta coefficients
    eta_new = data_mgr.compute_eta(is_first_iteration=False, betas=beta_coefficients)
    mu_new = data_mgr.compute_mu(eta_new)

    deviance_new = data_mgr.compute_deviance(mu_new)
    deviance_null = data_mgr.compute_deviance(global_average_outcome_var)

    return {
        "deviance_old": float(deviance_old),
        "deviance_new": float(deviance_new),
        "deviance_null": float(deviance_null),
    }


def compute_central_betas(
    partial_betas: list[dict],
    family: str,
) -> dict:
    """
    Compute the central beta coefficients from the partial beta coefficients

    Parameters
    ----------
    partial_betas : list[dict]
        The partial beta coefficients from the nodes
    family : str
        The family of the GLM

    Returns
    -------
    dict
        A dictionary containing the central beta coefficients and related
        metadata
    """
    total_observations = sum([partial["num_observations"] for partial in partial_betas])
    sum_observations = sum([partial["sum_y"] for partial in partial_betas])

    y_average = sum_observations / total_observations

    XTX_sum = reduce(
        lambda x, y: x + y, [pd.DataFrame(partial["XTX"]) for partial in partial_betas]
    )
    XTz_sum = reduce(
        lambda x, y: x + y, [pd.DataFrame(partial["XTz"]) for partial in partial_betas]
    )
    dispersion_sum = sum(
        [
            partial["dispersion"]
            for partial in partial_betas
            if partial["dispersion"] is not None
        ]
    )
    num_observations = sum([partial["num_observations"] for partial in partial_betas])
    # TODO is this always correct? What if one of the categorical predictors has
    # different levels between parties?
    num_variables = partial_betas[0]["num_variables"]

    if family == Family.GAUSSIAN.value:
        dispersion = dispersion_sum / (num_observations - num_variables)
        is_dispersion_estimated = True
    else:
        dispersion = 1
        is_dispersion_estimated = False

    XTX_np = XTX_sum.to_numpy()
    XTz_np = XTz_sum.to_numpy()

    try:
        beta_estimates = np.linalg.solve(XTX_np, XTz_np).flatten()
        std_error_betas = np.sqrt(np.diag(np.linalg.inv(XTX_np) * dispersion))
    except np.linalg.LinAlgError:
        raise AlgorithmExecutionError(
            "The design matrix is singular, which usually means the predictor "
            "variables are collinear. Please remove collinear predictor variables."
        )

    # add the indices back to the beta estimates
    indices = pd.DataFrame(partial_betas[0]["XTX"]).index
    beta_estimates = pd.Series(beta_estimates, index=indices)
    std_error_betas = pd.Series(std_error_betas, index=indices)

    return {
        "beta_estimates": beta_estimates.to_dict(),
        "std_error_betas": std_error_betas.to_dict(),
        "dispersion": dispersion,
        "is_dispersion_estimated": is_dispersion_estimated,
        "num_observations": num_observations,
        "num_variables": num_variables,
        "y_average": y_average,
    }


def compute_total_deviance(partial_deviances: list[dict]) -> dict:
    """
    Compute the total deviance from the partial deviances

    Parameters
    ----------
    partial_deviances : list[dict]
        The partial deviances from the nodes

    Returns
    -------
    dict
        A dictionary containing the total deviance for the null, old, and new
        models
    """
    total_deviance_null = sum(
        [partial["deviance_null"] for partial in partial_deviances]
    )
    total_deviance_old = sum([partial["deviance_old"] for partial in partial_deviances])
    total_deviance_new = sum([partial["deviance_new"] for partial in partial_deviances])
    return {
        "null": total_deviance_null,
        "old": total_deviance_old,
        "new": total_deviance_new,
    }


def has_converged(deviance: dict, tolerance_level: float) -> bool:
    """
    Check convergence using R's criterion |dev - dev_old| / (|dev| + 0.1),
    which also removes the division by zero when the deviance is exactly 0
    (perfect fit)

    Parameters
    ----------
    deviance : dict
        The total deviance with "old" and "new" keys
    tolerance_level : float
        The tolerance level for the convergence of the algorithm

    Returns
    -------
    bool
        Whether the algorithm has converged
    """
    convergence_criterion = abs(deviance["old"] - deviance["new"]) / (
        abs(deviance["new"]) + 0.1
    )
    return deviance["new"] == 0 or convergence_criterion < tolerance_level
