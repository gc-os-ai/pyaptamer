"""Register of the tags used in pyaptamer.

Each tag is one class. Its fields in ``_tags`` can be read by code. The meaning,
the allowed values and the default are in its docstring.

The class name is the tag name with ``:`` written as ``__``.

This module only describes tags. To set a tag on an object, add it to the
``_tags`` dict of that class. A new tag must be added here.
"""

# tag classes are named after the tags, not in CapWords
# ruff: noqa: N801

__all__ = ["OBJECT_TAG_REGISTER"]

import inspect
import sys

from skbase.base import BaseObject


class _BaseTag(BaseObject):
    """Base class for all tags."""

    _tags = {
        "object_type": "tag",
        "tag_name": "fill_this_in",  # name of the tag used in _tags
        "parent_type": "object",  # object_type the tag applies to
        "tag_type": "str",  # type of the tag value
        "short_descr": "describe the tag here",  # at most 80 characters
    }


# Tags for all objects
# --------------------


class object_type(_BaseTag):
    """Kind of object.

    - String name: ``"object_type"``
    - Values: str, in pyaptamer ``"transformer"``, ``"estimator"`` or ``"tag"``
    - Default: set by the base class

    The shared tests use it to find the classes they test.
    """

    _tags = {
        "tag_name": "object_type",
        "parent_type": "object",
        "tag_type": "str",
        "short_descr": "kind of object",
    }


class authors(_BaseTag):
    """Authors of the object.

    - String name: ``"authors"``
    - Values: list of str, GitHub user names
    - Default: not set
    """

    _tags = {
        "tag_name": "authors",
        "parent_type": "object",
        "tag_type": "list",
        "short_descr": "GitHub user names of the authors",
    }


class maintainers(_BaseTag):
    """Maintainers of the object.

    - String name: ``"maintainers"``
    - Values: list of str, GitHub user names
    - Default: not set
    """

    _tags = {
        "tag_name": "maintainers",
        "parent_type": "object",
        "tag_type": "list",
        "short_descr": "GitHub user names of the maintainers",
    }


# Tags for transformers
# ---------------------


class capability__y(_BaseTag):
    """Whether the transformer uses target values.

    - String name: ``"capability:y"``
    - Values: bool
    - Default: ``False``

    If ``True``, the transformer uses ``y`` passed to ``fit``.
    If ``False``, it ignores ``y``. ``BaseTransform`` does not check this tag.
    """

    _tags = {
        "tag_name": "capability:y",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "does the transformer use y in fit?",
    }


class capability__multivariate(_BaseTag):
    """Whether the transformer accepts more than one column.

    - String name: ``"capability:multivariate"``
    - Values: bool
    - Default: ``False``

    If ``False``, ``fit`` and ``transform`` raise on more than one column, so
    ``_fit`` and ``_transform`` receive exactly one.
    If ``True``, they may receive several columns. The tag does not say how
    many, in which order, or what they hold.
    """

    _tags = {
        "tag_name": "capability:multivariate",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "can the transformer handle more than one column?",
    }


class output_type(_BaseTag):
    """Declared type of the values in the output of ``transform``.

    - String name: ``"output_type"``
    - Values: ``"numeric"`` or ``"str"``
    - Default: ``"numeric"``

    ``BaseTransform`` does not check the output against this tag.
    """

    _tags = {
        "tag_name": "output_type",
        "parent_type": "transformer",
        "tag_type": "str",
        "short_descr": "declared type of the output values",
    }


class property__fit_is_empty(_BaseTag):
    """Whether ``fit`` learns nothing from the data.

    - String name: ``"property:fit_is_empty"``
    - Values: bool
    - Default: ``False``

    If ``True``, ``fit`` checks the input but does not call ``_fit``.
    ``fit`` must still be called before ``transform``.
    """

    _tags = {
        "tag_name": "property:fit_is_empty",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "does fit skip learning from the data?",
    }


class property__elementwise(_BaseTag):
    """Whether the transformer works on one cell at a time.

    - String name: ``"property:elementwise"``
    - Values: bool
    - Default: ``False``

    If ``True``, the default ``_transform`` applies ``_transform_element`` to
    every cell of the input.
    """

    _tags = {
        "tag_name": "property:elementwise",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "does the transformer work cell by cell?",
    }


class property__replaces_index(_BaseTag):
    """Whether the output has a new index, unrelated to the input rows.

    - String name: ``"property:replaces_index"``
    - Values: bool
    - Default: ``False``

    For example, ``MotifCounts`` returns one row per motif.
    """

    _tags = {
        "tag_name": "property:replaces_index",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "is the input index replaced by a new one?",
    }


# Tags for pipelines
# ------------------


class col_params(_BaseTag):
    """Names of the parameters that hold column names.

    - String name: ``"col_params"``
    - Values: list of str, names of constructor parameters
    - Default: ``[]``

    Used only by subclasses of ``BasePipelineDelegator``, whose ``object_type``
    is ``"estimator"``. Only the columns named by these parameters reach the
    inner pipeline.
    """

    _tags = {
        "tag_name": "col_params",
        "parent_type": "estimator",
        "tag_type": "list",
        "short_descr": "parameters that hold the names of the input columns",
    }


# all tag classes defined in this module
OBJECT_TAG_REGISTER = [
    cls
    for _, cls in inspect.getmembers(sys.modules[__name__], inspect.isclass)
    if issubclass(cls, _BaseTag) and cls is not _BaseTag
]
