import pandas as pd

from vantage6.algorithm.decorator.action import federated
from vantage6.algorithm.decorator.data import dataframe

from .privacy_guards import check_min_rows_per_category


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

    check_min_rows_per_category(df, categorical_columns)

    # get the categorical levels, excluding missing values
    return {
        col: [value for value in df[col].unique().tolist() if not pd.isna(value)]
        for col in categorical_columns
    }
