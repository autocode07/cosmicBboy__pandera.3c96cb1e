"""Validate Pandas Data Structures."""

import inspect
import sys
import warnings
import pandas as pd
import wrapt

from collections import OrderedDict
from enum import Enum
from functools import partial
from scipy import stats


class SchemaInitError(Exception):
    pass


class SchemaError(Exception):
    pass


class PandasDtype(Enum):
    Bool = "bool"
    DateTime = "datetime64[ns]"
    Category = "category"
    Float = "float64"
    Int = "int64"
    Object = "object"
    String = "object"
    Timedelta = "timedelta64[ns]"


Bool = PandasDtype.Bool
DateTime = PandasDtype.DateTime
Category = PandasDtype.Category
Float = PandasDtype.Float
Int = PandasDtype.Int
Object = PandasDtype.Object
String = PandasDtype.String
Timedelta = PandasDtype.Timedelta

N_FAILURE_CASES = 10


class Check(object):

    def __init__(self, fn, element_wise=False, error=None, n_failure_cases=
        10, groupby=None, groups=None):
        """Check object applies function element-wise or series-wise

        :param callable fn: A function to check series schema. If element_wise
            is True, then callable signature should be: x -> bool where x is a
            scalar element in the column. Otherwise, signature is expected
            to be: pd.Series -> bool|pd.Series[bool].
        :param element_wise: Whether or not to apply validator in an
            element-wise fashion. If bool, assumes that all checks should be
            applied to the column element-wise. If list, should be the same
            number of elements as checks.
        :type element_wise: bool|list[bool]
        :param str error: custom error message if series fails validation
            check.
        :type str error:
        :param n_failure_cases: report the top n failure cases. If None, then
            report all failure cases.
        :param groupby: Only applies to Column Checks. If a string or list of
            strings is provided, then these columns are used to group the
            Column Series by `groupby`. If a callable is passed, the expected
            signature is DataFrame -> DataFrameGroupby. The function has access
            to the entire dataframe, but the Column.name is selected from this
            DataFrameGroupby object so that a SeriesGroupBy object is passed
            into `fn`.

            Specifying this argument changes the `fn` signature to:

            dict[str|tuple[str], Series] -> bool|pd.Series[bool]

            Where specific groups can be obtained from the input dict.
        :type groupby: str|list[str]|callable|None
        :param groups: The dict input to the `fn` callable will be constrained
            to the groups specified by `groups`.
        :type groups: str|list[str]|None
        """
        self.fn = fn
        self.element_wise = element_wise
        self.error = error
        self.n_failure_cases = n_failure_cases
        self.groupby = groupby
        self.groups = groups
        
        # Normalize groupby to list if it's a string
        if isinstance(self.groupby, str):
            self.groupby = [self.groupby]

    @staticmethod
    def _check_groupby(column_name, df):
        """Checks if a groupby can be performed on a column in a dataframe.

        :param str column_name: The column to be checked if it can be used in a
            groupby
        :param pd.DataFrame df: The dataframe to be checked

        """
        return column_name in df.columns

    @property
    def error_message(self):
        return self.error

    def vectorized_error_message(self, parent_schema, check_index,
        failure_cases):
        """Constructs an error message when an element-wise validator fails.

        :param parent_schema: The schema object that is being checked and that
            was inherited from the parent class.
        :param check_index: The validator that failed.
        :param failure_cases: The failure cases encountered by the element-wise
            validator.

        """
        if self.error is not None:
            return self.error
        
        failure_cases_str = self._format_failure_cases(failure_cases)
        schema_name = getattr(parent_schema, '_name', 'series')
        return f"<Check {check_index}> failure cases:\n{failure_cases_str}"

    def generic_error_message(self, parent_schema, check_index):
        """Constructs an error message when a check validator fails.

        :param parent_schema: The schema object that is being checked and that
            was inherited from the parent class.
        :param check_index: The validator that failed.

        """
        if self.error is not None:
            return self.error
        
        schema_name = getattr(parent_schema, '_name', 'series')
        return f"<Check {check_index}> failed for {schema_name}"

    def _format_failure_cases(self, failure_cases):
        """Constructs readable error messages for vectorized_error_message.

        :param failure_cases: The failure cases encountered by the element-wise
            validator.

        """
        if isinstance(failure_cases, pd.Series):
            if self.n_failure_cases is not None:
                failure_cases = failure_cases.head(self.n_failure_cases)
            return str(failure_cases.to_dict())
        return str(failure_cases)

    def prepare_input(self, series, dataframe):
        """Used by Column.__call__ to prepare series/SeriesGroupBy input.

        :param pd.Series series: One-dimensional ndarray with axis labels
            (including time series).
        :param pd.DataFrame dataframe: Two-dimensional size-mutable,
            potentially heterogeneous tabular data structure with labeled axes
            (rows and columns)
        :return: a check_obj dictionary of pd.Series to be used by `_check_fn`
            and `_vectorized_series_check`

        """
        if self.groupby is None:
            return series
        
        # Reconstruct the full dataframe for groupby operations
        full_df = dataframe.copy()
        full_df[series.name] = series
        
        if callable(self.groupby):
            # If groupby is a callable, apply it to the dataframe
            grouped = self.groupby(full_df)
            grouped_series = grouped[series.name]
        else:
            # If groupby is a list of column names
            grouped_series = full_df.groupby(self.groupby)[series.name]
        
        # Convert to dictionary format expected by check functions
        check_obj = {}
        for name, group in grouped_series:
            check_obj[name] = group
        
        # Filter to specified groups if provided
        if self.groups is not None:
            check_obj = {k: v for k, v in check_obj.items() if k in self.groups}
        
        return check_obj

    def _vectorized_series_check(self, parent_schema, check_index, check_obj):
        """Perform a vectorized check on a series.

        :param parent_schema: The schema object that is being checked and that
            was inherited from the parent class.
        :param check_index: The validator to check the series for
        :param dict check_obj: a dictionary of pd.Series to be used by
            `_check_fn` and `_vectorized_series_check`

        """
        if isinstance(check_obj, dict):
            # Grouped case - apply function to each group
            results = []
            for group_name, group_series in check_obj.items():
                if self.element_wise:
                    group_result = group_series.apply(self.fn)
                    if not group_result.all():
                        failure_cases = group_series[~group_result]
                        raise SchemaError(
                            self.vectorized_error_message(
                                parent_schema, check_index, failure_cases))
                    results.append(True)
                else:
                    group_result = self.fn(group_series)
                    if isinstance(group_result, pd.Series):
                        if not group_result.all():
                            failure_cases = group_series[~group_result]
                            raise SchemaError(
                                self.vectorized_error_message(
                                    parent_schema, check_index, failure_cases))
                        results.append(True)
                    else:
                        if not group_result:
                            raise SchemaError(
                                self.generic_error_message(parent_schema, check_index))
                        results.append(group_result)
            return all(results)
        else:
            # Single series case
            if self.element_wise:
                result = check_obj.apply(self.fn)
                if isinstance(result, pd.Series):
                    if not result.all():
                        failure_cases = check_obj[~result]
                        raise SchemaError(
                            self.vectorized_error_message(
                                parent_schema, check_index, failure_cases))
                    return True
                return result
            else:
                result = self.fn(check_obj)
                if isinstance(result, pd.Series):
                    if not result.all():
                        failure_cases = check_obj[~result]
                        raise SchemaError(
                            self.vectorized_error_message(
                                parent_schema, check_index, failure_cases))
                    return True
                elif not result:
                    raise SchemaError(
                        self.generic_error_message(parent_schema, check_index))
                return result

    def __call__(self, parent_schema, check_index, check_obj):
        return self._vectorized_series_check(parent_schema, check_index, check_obj)


class Hypothesis(Check):
    """Extends Check to perform a hypothesis test on a Column, potentially
    grouped by another column
    """

    def __init__(self, test, relationship, groupby=None, groups=None,
                 test_kwargs=None, relationship_kwargs=None):
        """Initialises hypothesis to perform a hypothesis test on a Column.

            Can function on a single column or be grouped by another column.

        :param callable test: A function to check a series schema.
        :param relationship: Represents what relationship conditions are
            imposed on the hypothesis test. A function or lambda function can
            be supplied. If a string is provided, a lambda function will be
            returned from Hypothesis.relationships. Available relationships
            are: "greater_than", "less_than", "not_equal"
        :type relationship: str|callable
        :param groupby: If a string or list of strings is provided, then these
            columns are used to group the Column Series by `groupby`. If a
            callable is passed, the expected signature is
            DataFrame -> DataFrameGroupby. The function has access to the
            entire dataframe, but the Column.name is selected from this
            DataFrameGroupby object so that a SeriesGroupBy object is passed
            into `fn`.

            Specifying this argument changes the `fn` signature to:
            dict[str|tuple[str], Series] -> bool|pd.Series[bool]

            Where specific groups can be obtained from the input dict.
        :type groupby: str|list[str]|callable|None
        :param groups: The dict input to the `fn` callable will be constrained
            to the groups specified by `groups`.
        :type groups: str|list[str]|None
        :param dict test_kwargs: Key Word arguments to be supplied to the test.
        :param dict relationship_kwargs: Key Word arguments to be supplied to
            the relationship function. e.g. `alpha` could be used to specify a
            threshold in a t-test.
        """
        self.test = partial(test, **{} if test_kwargs is None else test_kwargs)
        self.relationship = partial(self.relationships(relationship),
                                    **relationship_kwargs)
        super(Hypothesis, self).__init__(
            self._check_fn, element_wise=False, groupby=groupby, groups=groups)

    @staticmethod
    def relationships(relationship):
        """Impose a relationship on a supplied Test function.

        :param relationship: Represents what relationship conditions are
            imposed on the hypothesis test. A function or lambda function can
            be supplied. If a string is provided, a lambda function will be
            returned from Hypothesis.relationships. Available relationships
            are: "greater_than", "less_than", "not_equal"
        :type relationship: str|callable

        """
        if isinstance(relationship, str):
            try:
                relationship = {
                    "greater_than": (lambda stat, pvalue, alpha:
                                     stat > 0 and pvalue / 2 < alpha),
                    "less_than": (lambda stat, pvalue, alpha:
                                  stat < 0 and pvalue / 2 < alpha),
                    "not_equal": (lambda stat, pvalue, alpha:
                                  pvalue < alpha),
                }[relationship]
            except SchemaError:
                raise SchemaError(
                    "The relationship %s isn't a built in method"
                    % relationship
                )
        elif not callable(relationship):
            raise ValueError(
                "expected relationship to be str or callable, found %s" % type(
                    relationship)
            )
        return relationship

    def _check_fn(self, check_obj):
        """Creates a function fn which is checked via the Check parent class.

        :param dict check_obj: a dictionary of pd.Series to be used by
            `_check_fn` and `_vectorized_series_check`

        """
        if self.groupby is None:
            # one-sample case where no groupby argument supplied, apply to
            # entire column
            return self.relationship(*self.test(check_obj))
        else:
            return self.relationship(*self.test(*[check_obj.get(g)
                                                  for g in self.groups]))

    @classmethod
    def two_sample_ttest(cls, groupby, groups, relationship, alpha=None,
                         relationship_kwargs=None, equal_var=True,
                         test_kwargs=None):
        """Calculate a T-test for the means of two Columns.

        This reuses the scipy.stats.ttest_ind to perfom a two-sided test for
        the null hypothesis that 2 independent samples have identical average
        (expected) values. This test assumes that the populations have
        identical variances by default.

        :param groupby: If a string or list of strings is provided, then these
            columns are used to group the Column Series by `groupby`. If a
            callable is passed, the expected signature is
            DataFrame -> DataFrameGroupby. The function has access to the
            entire dataframe, but the Column.name is selected from this
            DataFrameGroupby object so that a SeriesGroupBy object is passed
            into `fn`.

            Specifying this argument changes the `fn` signature to:
            dict[str|tuple[str], Series] -> bool|pd.Series[bool]

            Where specific groups can be obtained from the input dict.
        :type groupby: str|list[str]|callable|None
        :param groups: The dict input to the `fn` callable will be constrained
            to the groups specified by `groups`.
        :type groups: str|list[str]|None
        :param relationship: Represents what relationship conditions are
            imposed on the hypothesis test. A function or lambda function can
            be supplied. If a string is provided, a lambda function will be
            returned from Hypothesis.relationships. Available relationships
            are: "greater_than", "less_than", "not_equal"
        :type relationship: str|callable
        :param alpha: (Default value = None) The significance level; the
            probability of rejecting the null hypothesis when it is true. For
            example, a significance level of 0.05 indicates a 5% risk of
            concluding that a difference exists when there is no actual
            difference.
        :param dict relationship_kwargs: (Default value = None) Key Word
            arguments to be supplied to the relationship function. e.g. `alpha`
            could be used to specify a threshold in a t-test.
        :param equal_var: (Default value = True) If True (default), perform a
            standard independent 2 sample test that assumes equal population
            variances. If False, perform Welch's t-test, which does not
            assume equal population variance
        :param dict test_kwargs: (Default value = None) Key Word arguments to
            be supplied to the test.

        """
        if len(groups) != 2:
            raise SchemaError(
                "The two sample ttest only works when len(groups)=2, but "
                "len(%s)= %s" % (groups, len(groups))
            )

        if relationship_kwargs is None:
            relationship_kwargs = {}
        if test_kwargs is None:
            test_kwargs = {}
        # handle alpha as an argument on it's own or in relationship_kwargs:
        if alpha is not None:
            if "alpha" in relationship_kwargs:
                raise SchemaError(
                    "it is ambiguous to specify alpha in the function"
                    "signature and relationship_kwargs"
                )
            relationship_kwargs["alpha"] = alpha
        else:
            relationship_kwargs = relationship_kwargs

        # handle equal_var as an argument on it's own or in test_kwargs:
        if equal_var is not None:
            if "equal_var" in test_kwargs:
                raise SchemaError(
                    "equal_var has been set in both the function signature and"
                    "test_kwargs, it should be specified only once"
                )
            test_kwargs["equal_var"] = equal_var
        else:
            test_kwargs = test_kwargs

        return cls(
            test=stats.ttest_ind,
            relationship=relationship,
            groupby=groupby,
            groups=groups,
            test_kwargs=test_kwargs,
            relationship_kwargs=relationship_kwargs
        )


class DataFrameSchema(object):
    """A light-weight pandas DataFrame validator."""

    def __init__(
            self, columns, index=None, transformer=None, coerce=False,
            strict=False):
        """A light-weight pandas DataFrame validator.

        :param columns: a dict where keys are column names and values are
            Column objects specifying the datatypes and properties of a
            particular column.
        :type columns: dict[str -> Column]
        :param index: specify the datatypes and properties of the index.
        :type index: Index
        :param transformer: a callable with signature:
            pandas.DataFrame -> pandas.DataFrame. If specified, calling
            `validate` will verify properties of the columns and return the
            transformed dataframe object.
        :type transformer: callable
        :param coerce: whether or not to coerce all of the columns on
            validation.
        :type coerce: bool
        :param strict: whether or not to accept columns in the dataframe that
            aren't in the DataFrame Schema.
        :type strict: bool
        """
        self.index = index
        self.columns = columns
        self.transformer = transformer
        self.coerce = coerce
        self.strict = strict
        self._validate_schema()

    def _validate_schema(self):

        for column_name, column in self.columns.items():
            for check in column._checks:
                if check.groupby is None or callable(check.groupby):
                    continue
                nonexistent_groupby_columns = [
                    c for c in check.groupby if c not in self.columns]
                if nonexistent_groupby_columns:
                    raise SchemaInitError(
                        "groupby argument %s in Check for Column %s not "
                        "specified in the DataFrameSchema." %
                        (nonexistent_groupby_columns, column_name))

    def validate(self, dataframe):
        """Check if all columns in a dataframe have a column in the Schema.

        :param pd.DataFrame dataframe: the dataframe to be validated.

        """
        if self.strict:
            for column in dataframe:
                if column not in self.columns:
                    raise SchemaError(
                        "column '%s' not in DataFrameSchema %s" %
                        (column, self.columns)
                    )

        for c, col in self.columns.items():
            if c not in dataframe and col.required:
                raise SchemaError(
                    "column '%s' not in dataframe\n%s" %
                    (c, dataframe.head()))

            # coercing logic
            if col.coerce or self.coerce:
                dataframe[c] = col.coerce_dtype(dataframe[c])

        schema_elements = [
            col.set_name(col_name) for col_name, col in self.columns.items()
            if col.required or col_name in dataframe
        ]
        if self.index is not None:
            schema_elements += [self.index]
        assert all(s(dataframe) for s in schema_elements)
        if self.transformer is not None:
            dataframe = self.transformer(dataframe)
        return dataframe


class SeriesSchemaBase(object):
    """Base series validator object."""

    def __init__(self, pandas_dtype, checks=None, nullable=False,
                 allow_duplicates=True, name=None):
        """Initialize series schema base object.

        :param pandas_dtype: datatype of the column. If a string is specified,
            then assumes one of the valid pandas string values:
            http://pandas.pydata.org/pandas-docs/stable/basics.html#dtypes
        :type pandas_dtype: str|PandasDtype
        :param checks: If element_wise is True, then callable signature should
            be:
            x -> x where x is a scalar element in the column. Otherwise,
            x is assumed to be a pandas.Series object.
        :type checks: callable
        :param nullable: Whether or not column can contain null values.
        :type nullable: bool
        :param allow_duplicates:
        :type allow_duplicates: bool
        """
        self._pandas_dtype = pandas_dtype
        self._nullable = nullable
        self._allow_duplicates = allow_duplicates
        if checks is None:
            checks = []
        if isinstance(checks, Check):
            checks = [checks]
        self._checks = checks
        self._name = name

        for check in self._checks:
            if check.groupby is not None and not isinstance(self, Column):
                raise SchemaInitError(
                    "Can only use `groupby` with a pandera.Column, found %s" %
                    type(self))

    def __call__(self, series, dataframe=None):
        """Validate a series."""
        if series.name != self._name:
            raise SchemaError(
                "Expected %s to have name '%s', found '%s'" %
                (type(self), self._name, series.name))
        expected_dtype = _dtype = self._pandas_dtype if \
            isinstance(self._pandas_dtype, str) else self._pandas_dtype.value
        if self._nullable:
            series = series.dropna()
            if dataframe is not None:
                dataframe = dataframe.loc[series.index]
            if _dtype in ["int_", "int8", "int16", "int32", "int64", "uint8",
                          "uint16", "uint32", "uint64"]:
                _series = series.astype(_dtype)
                if (_series != series).any():
                    # in case where dtype is meant to be int, make sure that
                    # casting to int results in the same values.
                    raise SchemaError(
                        "after dropping null values, expected values in "
                        "series '%s' to be int, found: %s" %
                        (series.name, set(series)))
                series = _series
        else:
            nulls = series.isnull()
            if nulls.sum() > 0:
                if series.dtype != _dtype:
                    raise SchemaError(
                        "expected series '%s' to have type %s, got %s and "
                        "non-nullable series contains null values: %s" %
                        (series.name, self._pandas_dtype.value, series.dtype,
                         series[nulls].head(N_FAILURE_CASES).to_dict()))
                else:
                    raise SchemaError(
                        "non-nullable series '%s' contains null values: %s" %
                        (series.name,
                         series[nulls].head(N_FAILURE_CASES).to_dict()))

        # Check if the series contains duplicate values
        if not self._allow_duplicates:
            duplicates = series.duplicated()
            if any(duplicates):
                raise SchemaError(
                    "series '%s' contains duplicate values: %s" %
                    (series.name,
                     series[duplicates].head(N_FAILURE_CASES).to_dict()))

        if series.dtype != _dtype:
            raise SchemaError(
                "expected series '%s' to have type %s, got %s" %
                (series.name, expected_dtype, series.dtype))

        return all(
            check_or_hypothesis(self, check_index,
                                check_or_hypothesis.prepare_input(series,
                                                                  dataframe))
            for check_index, check_or_hypothesis in enumerate(self._checks))


class SeriesSchema(SeriesSchemaBase):

    def __init__(self, pandas_dtype, checks=None, nullable=False,
                 allow_duplicates=True, name=None):
        """Initialize series schema object.

        :param pandas_dtype: datatype of the column. If a string is specified,
            then assumes one of the valid pandas string values:
            http://pandas.pydata.org/pandas-docs/stable/basics.html#dtypes
        :type pandas_dtype: str|PandasDtype
        :param checks: If element_wise is True, then callable signature should
            be:
            x -> x where x is a scalar element in the column. Otherwise,
            x is assumed to be a pandas.Series object.
        :type checks: callable
        :param nullable: Whether or not column can contain null values.
        :type nullable: bool
        :param allow_duplicates:
        :type allow_duplicates: bool
        """
        super(SeriesSchema, self).__init__(
            pandas_dtype, checks, nullable, allow_duplicates, name)

    def validate(self, series):
        """Check if all values in a series have a corresponding column in the
            DataFrameSchema

        :param pd.Series series: One-dimensional ndarray with axis labels
            (including time series).

        """
        if not isinstance(series, pd.Series):
            raise TypeError("expected %s, got %s" % (pd.Series, type(series)))
        if super(SeriesSchema, self).__call__(series):
            return series
        raise SchemaError()


class Index(SeriesSchemaBase):

    def __init__(self, pandas_dtype, checks=None, nullable=False,
                 allow_duplicates=True, name=None):
        super(Index, self).__init__(
            pandas_dtype, checks, nullable, allow_duplicates, name)

    def __call__(self, df):
        return super(Index, self).__call__(pd.Series(df.index))

    def __repr__(self):
        if self._name is None:
            return "<Schema Index>"
        return "<Schema Index: '%s'>" % self._name


class Column(SeriesSchemaBase):

    def __init__(
            self, pandas_dtype, checks=None, nullable=False,
            allow_duplicates=True,
            coerce=False, required=True):
        """Initialize column validator object.

        :param pandas_dtype: datatype of the column. If a string is specified,
            then assumes one of the valid pandas string values:
            http://pandas.pydata.org/pandas-docs/stable/basics.html#dtypes
        :type pandas_dtype: str|PandasDtype
        :param checks: if element_wise is True, then callable signature should
            be: x -> bool where x is a scalar element in the column. Otherwise,
            x is assumed to be a pandas.Series object.
        :type checks: callable
        :param nullable: Whether or not column can contain null values.
        :type nullable: bool
        :param allow_duplicates: Whether or not to coerce the column to the
            specified pandas_dtype before validation
        :type allow_duplicates: bool
        :param coerce: If True, when schema.validate is called the column will
            be coerced into the specified dtype.
        :type coerce:  bool
        :param required: Whether or not column is allowed to be missing
        :type required:  bool
        """
        super(Column, self).__init__(
            pandas_dtype, checks, nullable, allow_duplicates)
        self.coerce = coerce
        self.required = required

    def set_name(self, name):
        """Used to set or modify the name of a column object.

        :param str name: the name of the column object

        """
        self._name = name
        return self

    def coerce_dtype(self, series):
        """Coerce the type of a pd.Series by the type specified in the Column
            object's self._pandas_dtype

        :param pd.Series series: One-dimensional ndarray with axis labels
            (including time series).

        """
        _dtype = str if self._pandas_dtype is String \
            else self._pandas_dtype.value
        return series.astype(_dtype)

    def __call__(self, df):
        if self._name is None:
            raise RuntimeError(
                "need to `set_name` of column before calling it.")
        return super(Column, self).__call__(
            df[self._name], df.drop(self._name, axis=1))

    def __repr__(self):
        if isinstance(self._pandas_dtype, PandasDtype):
            dtype = self._pandas_dtype.value
        else:
            dtype = self._pandas_dtype
        return "<Schema Column: '%s' type=%s>" % (self._name, dtype)


def _get_fn_argnames(fn):
    if sys.version_info.major >= 3:
        arg_spec_args = inspect.getfullargspec(fn).args
    else:
        arg_spec_args = inspect.getargspec(fn).args

    if inspect.ismethod(fn) and arg_spec_args[0] == "self":
        # don't include "self" argument
        arg_spec_args = arg_spec_args[1:]
    return arg_spec_args


def check_input(schema, obj_getter=None):
    """Validate function argument when function is called.

    This is a decorator function that validates the schema of a dataframe
    argument in a function. Note that if a transformer is specified by the
    schema, the decorator will return the transformed dataframe, which will be
    passed into the decorated function.

    :param schema: dataframe/series schema object
    :type schema: DataFrameSchema|SeriesSchema
    :param obj_getter:  (Default value = None) if int, obj_getter refers to the
        the index of the pandas dataframe/series to be validated in the args
        part of the function signature. If str, obj_getter refers to the
        argument name of the pandas dataframe/series in the function signature.
        This works even if the series/dataframe is passed in as a positional
        argument when the function is called. If None, assumes that the
        dataframe/series is the first argument of the decorated function
    :type obj_getter: int|str|None
    """

    @wrapt.decorator
    def _wrapper(fn, instance, args, kwargs):
        args = list(args)
        if isinstance(obj_getter, int):
            args[obj_getter] = schema.validate(args[obj_getter])
        elif isinstance(obj_getter, str):
            if obj_getter in kwargs:
                kwargs[obj_getter] = schema.validate(kwargs[obj_getter])
            else:
                arg_spec_args = _get_fn_argnames(fn)
                args_dict = OrderedDict(
                    zip(arg_spec_args, args))
                args_dict[obj_getter] = schema.validate(args_dict[obj_getter])
                args = list(args_dict.values())
        elif obj_getter is None:
            try:
                args[0] = schema.validate(args[0])
            except SchemaError as e:
                raise SchemaError(
                    "error in check_input decorator of function '%s': %s" %
                    (fn.__name__, e))
        else:
            raise ValueError(
                "obj_getter is unrecognized type: %s" % type(obj_getter))
        return fn(*args, **kwargs)

    return _wrapper


def check_output(schema, obj_getter=None):
    """Validate function output.

    Similar to input validator, but validates the output of the decorated
    function. Note that the `transformer` function supplied to the
    DataFrameSchema will not have an effect in the check_output schema
    validator.

    :param schema: dataframe/series schema object
    :type schema: DataFrameSchema|SeriesSchema
    :param obj_getter:  (Default value = None) if int, assumes that the output
        of the decorated function is a list-like object, where obj_getter is
        the index of the pandas data dataframe/series to be validated. If str,
        expects that the output is a dict-like object, and obj_getter is the
        key pointing to the dataframe/series to be validated. If a callable is
        supplied, it expects the output of decorated function and should return
        the dataframe/series to be validated.
    :type obj_getter: int|str|callable|None
    """

    @wrapt.decorator
    def _wrapper(fn, instance, args, kwargs):
        if schema.transformer is not None:
            warnings.warn(
                "The schema transformer function has no effect in a "
                "check_output decorator. Please perform the necessary "
                "transformations in the '%s' function instead." % fn.__name__)
        out = fn(*args, **kwargs)
        if obj_getter is None:
            obj = out
        elif isinstance(obj_getter, (int, str)):
            obj = out[obj_getter]
        elif callable(obj_getter):
            obj = obj_getter(out)
        else:
            raise ValueError(
                "obj_getter is unrecognized type: %s" % type(obj_getter))
        try:
            schema.validate(obj)
        except SchemaError as e:
            raise SchemaError(
                "error in check_output decorator of function '%s': %s" %
                (fn.__name__, e))

        return out

    return _wrapper
