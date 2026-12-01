import pandas as pd

from vantage6.algorithm.tools.util import get_env_var
from vantage6.algorithm.decorator.action import federated
from vantage6.algorithm.decorator.data import dataframe
from vantage6.algorithm.tools.exceptions import PrivacyThresholdViolation

from .constants import ENVVAR_MIN_ROWS_PER_CATEGORY, DEFAULT_MIN_ROWS_PER_CATEGORY


@federated
@dataframe(1)
def get_categorical_levels(
    df: pd.DataFrame,
    columns: list[str],
    categorical_predictors: list[str] | None,
) -> dict:
    """
    Get the categorical levels for the categorical predictors

    Parameters
    ----------
    columns : list[str]
        The columns used in the computation. Part of these will be categorical and those
        will be used to return the categorical levels of
    categorical_predictors : list[str] | None
        Columns that may not appear categorical but are to be treated as such.

    Returns
    -------
    dict
        A dictionary containing the categorical levels for the categorical predictors
    """
    # check which columns are categorical - i.e. combine the columns forced to be
    # categorical with the string/categorical columns of the dataframe. String
    # detection must work on pandas 2 (object dtype) and pandas 3 (str dtype)
    categorical_columns = sorted(
        set(categorical_predictors or [])
        | {
            col
            for col in columns
            if pd.api.types.is_string_dtype(df[col].dtype)
            or isinstance(df[col].dtype, pd.CategoricalDtype)
        }
    )

    _check_privacy(df, categorical_columns)

    # get the categorical levels, excluding missing values
    return {
        col: [value for value in df[col].unique().tolist() if not pd.isna(value)]
        for col in categorical_columns
    }


def _check_privacy(df: pd.DataFrame, categorical_columns: list[str]) -> None:
    """
    Check the privacy of the categorical columns - i.e. are there categories with too
    few values to share them?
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
