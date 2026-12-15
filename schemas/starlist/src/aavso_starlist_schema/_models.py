"""The pydantic models of a starlist: `StarItem`, `StarList`, `StarListSet`.

The models are always those of the current schema generation. Reading data
of an older generation is done by `StarListSet`, with the code in `_upgrade`.
"""

import json
from collections.abc import Mapping
from enum import StrEnum
from types import UnionType
from typing import Annotated, Union, get_args, get_origin

import numpy as np
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError, to_jsonable_python

from . import _upgrade
from ._upgrade import (
    _MIGRATIONS,
    MigrationResultError,
    _prune_and_materialize,
    _supported_generation,
    _to_plain,
    _version_pattern,
    upgrade,
)


class AAVSOFilters(StrEnum):
    """
    Photometric filters a smart telescope may report.

    Values are AAVSO filter names. The list is restricted to the filters
    such telescopes actually use so that typos and unknown codes are
    rejected by the schema.
    """
    TG = "TG"
    TR = "TR"
    TB = "TB"
    L3 = "L3"
    L4 = "L4"
    B = "B"
    V = "V"
    R = "R"
    I = "I"  # noqa: E741 - AAVSO filter name (Cousins I), not an ambiguous identifier
    SG = "SG"
    SR = "SR"
    SI = "SI"
    CR = "CR"
    CV = "CV"


def _type_name(annotation):
    """
    Render a field annotation the way it is written in the source.

    Parameters
    ----------
    annotation : type or typing special form
        The ``annotation`` of a pydantic ``FieldInfo``.

    Returns
    -------
    str
        ``Annotated[...]`` wrappers are dropped, a union is written with
        ``|``, ``NoneType`` is ``None``, and a generic names its parameters,
        so ``list[StarItem]`` is ``list[StarItem]`` and ``dict[key, value]``
        names both of its parameters. Any other type, such as an enum or a
        model class, is its ``__name__``, or its ``str()`` if it has none.
    """
    origin = get_origin(annotation)
    if origin is Annotated:
        return _type_name(get_args(annotation)[0])
    if origin is Union or origin is UnionType:
        return " | ".join(_type_name(arg) for arg in get_args(annotation))
    if origin is not None:
        params = ", ".join(_type_name(arg) for arg in get_args(annotation))
        return f"{_type_name(origin)}[{params}]"
    if annotation is type(None):
        return "None"
    return getattr(annotation, "__name__", str(annotation))


class PrettyPrintMixin:
    """
    Mixin to render a pydantic model's fields as a markdown table.

    Expects every field to define ``title``, ``description``, ``examples``
    and a ``unit`` entry in ``json_schema_extra``.
    """
    @classmethod
    def markdown_table(cls):
        """
        Generate a markdown table of the model fields for the AAVSO starlist schema.
        """
        rows = ["| Title | JSON Field | Type | Unit | Description | Examples |"]
        rows.append("| --- | --- | --- | --- | --- | --- |")
        for name, field_info in cls.model_fields.items():
            # Escape the pipe in a union such as ``int | None`` so it does not
            # split the cell.
            type_name = _type_name(field_info.annotation).replace("|", r"\|")
            # The example is written as it would appear in a JSON file: enum
            # members as their value, None as null, strings in double quotes.
            example = json.dumps(to_jsonable_python(field_info.examples[0]), ensure_ascii=False)
            example = example.replace("|", r"\|")
            row = (
                f"| {field_info.title} | {name} | {type_name} "
                f"| {field_info.json_schema_extra['unit']} "
                f"| {field_info.description} | {example} |"
            )
            rows.append(row)

        return "\n".join(rows)


class GenerateInstanceFromExamplesMixin:
    """
    Mixin to generate an instance of the class from the examples in the schema.
    """
    @classmethod
    def from_examples(cls):
        """
        Generate an instance of the class from the examples in the schema.
        """
        example_data = {name: field_info.examples[0] for name, field_info in cls.model_fields.items()}
        return cls(**example_data)


def _is_missing(value):
    """
    Tell whether a table entry means "no value".

    Parameters
    ----------
    value : object
        One entry of an `astropy.table.Table` column, as indexing a row gives it.

    Returns
    -------
    bool
        True if ``value`` is masked or a NaN, the two ways a table marks a
        missing number; False for anything else, including a string.
    """
    if value is np.ma.masked:
        return True
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        # Not a number (a string, say), or an array cell with no single truth
        # value: either way it is a value, not a gap.
        return False


def _reject_bool_and_str(value):
    """
    Refuse a boolean, string or bytes where a number is required.

    Pydantic's lax mode reads ``true`` as 1 and ``"1000"`` as 1000 in a
    numeric field, while JSON Schema's ``type: number`` and ``type: integer``
    reject both. Run before the number is validated, this makes the models
    refuse what the schema refuses and nothing more: an int in a float field,
    ``3.0`` in an int field, numpy scalars, ``Decimal`` and ``Fraction`` are
    still read as before.

    Parameters
    ----------
    value : object
        The raw input to a numeric field.

    Returns
    -------
    object
        ``value`` unchanged, for the number validation that follows.

    Raises
    ------
    pydantic_core.PydanticCustomError
        Of type ``number_type``, if ``value`` is a bool, a str or bytes, or
        a numpy wrapper of one (a numpy scalar or a zero-dimensional array
        of dtype kind ``b``, ``U``, ``S`` or ``V``), which lax mode would
        also read as a number; pydantic reports it as a ``ValidationError``
        at the field.
    """
    if isinstance(value, np.generic) or (isinstance(value, np.ndarray) and value.ndim == 0):
        dtype_kind = value.dtype.kind
    else:
        dtype_kind = None
    if isinstance(value, bool) or dtype_kind == "b":
        kind = "a boolean"
    elif isinstance(value, str) or dtype_kind == "U":
        kind = "a string"
    elif isinstance(value, (bytes, bytearray)) or dtype_kind in ("S", "V"):
        kind = "bytes"
    else:
        return value
    raise PydanticCustomError(
        "number_type", "Input should be a number, not {kind}", {"kind": kind}
    )


# Goes after the Field(...) in the Annotated[...] of every numeric field, so
# it refuses what JSON Schema's number and integer types refuse (see
# _reject_bool_and_str). It must come after the Field: placed before it, as in
# Annotated[Annotated[float, _NUMBER_ONLY], Field(ge=0)], pydantic can no
# longer apply ge and the like to the number and fails at validation time.
_NUMBER_ONLY = BeforeValidator(_reject_bool_and_str)

# The form of obs_time, enforced by the model and stated in the JSON schema
# alike: a date, an uppercase T or a space, a time with an optional fraction
# of up to 6 digits, and an optional uppercase Z or +00:00. No other offset
# is allowed, so the time is always UTC.
# [0-9] rather than \d, which some regex engines read as any Unicode digit.
# The pattern is the whole rule: it matches February 30 and year 0000, and
# the models add no rule to the JSON schema's.
_OBS_TIME_PATTERN = (
    r"^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])"
    r"[T ]([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]"
    r"(\.[0-9]{1,6})?(Z|\+00:00)?$"
)


class StarItem(BaseModel, PrettyPrintMixin, GenerateInstanceFromExamplesMixin):
    """
    Definition of individual entries in an AAVSO star list.
    """
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    x: Annotated[
        float,
        Field(
            ge=0,
            le=32767,
            title="X-coordinate",
            description=(
                "X-coordinate of the star center (in pixel coordinates), "
                "with 0 at the center of the first pixel."
            ),
            json_schema_extra=dict(unit="pixel"),
            examples=[1206.78]
        ),
        _NUMBER_ONLY,
    ]
    y: Annotated[
        float,
        Field(
            ge=0,
            le=32767,
            title="Y-coordinate",
            description=(
                "Y-coordinate of the star center (in pixel coordinates), "
                "with 0 at the center of the first pixel."
            ),
            json_schema_extra=dict(unit="pixel"),
            examples=[620.10]
        ),
        _NUMBER_ONLY,
    ]
    ra: Annotated[
        float,
        Field(
            ge=0,
            lt=360,
            title="Right Ascension",
            description=(
                "Right Ascension of the star (in decimal degrees), in the "
                "ICRS reference frame"
            ),
            json_schema_extra=dict(unit="degree"),
            examples=[212.56789]
        ),
        _NUMBER_ONLY,
    ]
    dec: Annotated[
        float,
        Field(
            ge=-90,
            le=90,
            title="Declination",
            description=(
                "Declination of the star (in decimal degrees), in the "
                "ICRS reference frame"
            ),
            json_schema_extra=dict(unit="degree"),
            examples=[-12.12345]
        ),
        _NUMBER_ONLY,
    ]
    tot_count: Annotated[
        float,
        Field(
            ge=0,
            title="Star Count",
            description="Total integrated counts of the star, background-subtracted.",
            json_schema_extra=dict(unit="adu"),
            examples=[156700.4]
        ),
        _NUMBER_ONLY,
    ]
    count_err: Annotated[
        float,
        Field(
            gt=0,
            title="Count Error",
            description=(
                "Error in the total integrated counts of the star, "
                "greater than 0."
            ),
            json_schema_extra=dict(unit="adu"),
            examples=[15300.1]
        ),
        _NUMBER_ONLY,
    ]
    bkgd_count: Annotated[
        float,
        Field(
            title="Background counts",
            description="Background count level per pixel in the vicinity of the star.",
            json_schema_extra=dict(unit="adu"),
            examples=[1209.45]
        ),
        _NUMBER_ONLY,
    ]
    peak_count: Annotated[
        float,
        Field(
            ge=0,
            title="Peak Counts",
            description=(
                "Largest single-pixel value, before background or bias "
                "subtraction, among the pixels that contribute to this star "
                "list's `tot_count`, in the same pixel values as "
                "`largest_usable_adu_value`"
            ),
            json_schema_extra=dict(unit="adu"),
            examples=[31454.963]
        ),
        _NUMBER_ONLY,
    ]
    fwhm: Annotated[
        float | None,
        Field(
            gt=0,
            title="Star FWHM",
            description=(
                "Full width at half maximum of this star's image. "
                "None if not available."
            ),
            json_schema_extra=dict(unit="pixel"),
            examples=[3.4]
        ),
        _NUMBER_ONLY,
    ] = None


class StarList(BaseModel, PrettyPrintMixin, GenerateInstanceFromExamplesMixin):
    """
    Definition of the header section of an AAVSO star list schema.
    """
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    obs_time: Annotated[
        str,
        Field(
            max_length=63,
            pattern=_OBS_TIME_PATTERN,
            title="Observation Start Time",
            json_schema_extra=dict(
                unit=None,
                scale="UTC",
            ),
            description=(
                "UTC time at start of observation as an ISO 8601 date and "
                "time, `YYYY-MM-DDTHH:MM:SS` with an optional fraction of up "
                "to 6 digits and an optional `Z` or `+00:00` (a space may "
                "replace the `T`), such as 2021-06-15T03:45:00 or "
                "2021-06-15T03:45:00Z. No other offset is allowed. The pattern "
                "checks the form only: it also matches a date that does "
                "not exist, such as February 30."
            ),
            examples=["2021-06-15T03:45:00"]
        ),
    ]
    site_lat: Annotated[
        float,
        Field(
            ge=-90,
            le=90,
            title="Site Latitude",
            description="Latitude of the observing site, positive north",
            json_schema_extra=dict(unit="degree"),
            examples=[-41.56896]
        ),
        _NUMBER_ONLY,
    ]
    site_lon: Annotated[
        float,
        Field(
            ge=-180,
            le=180,
            title="Site Longitude",
            description="Longitude of the observing site, positive east",
            json_schema_extra=dict(unit="degree"),
            examples=[-71.23841]
        ),
        _NUMBER_ONLY,
    ]
    site_elev: Annotated[
        float,
        Field(
            ge=-500,
            le=9000,
            title="Site Elevation",
            description=(
                "Observer's elevation above mean sea level, from -500 to "
                "9000, a sanity range"
            ),
            json_schema_extra=dict(unit="meter"),
            examples=[211.0]
        ),
        _NUMBER_ONLY,
    ]
    observer: Annotated[
        str,
        Field(
            max_length=7,
            pattern=r"^[A-Z]{2,7}$",
            title="Observer Code",
            description="AAVSO observer code: 2 to 7 uppercase letters, as issued by AAVSO",
            json_schema_extra=dict(unit="none"),
            examples=["MMU"]
        )
    ]
    filter: Annotated[
        AAVSOFilters,
        Field(
            title="Filter",
            description="Filter used for the observation, from https://www.aavso.org/filters",
            json_schema_extra=dict(unit="none"),
            examples=[AAVSOFilters.TG]
        )
    ]
    block_filter: Annotated[
        str,
        Field(
            max_length=31,
            title="Blocking Filter",
            description="Name of blocking filter used on telescope",
            json_schema_extra=dict(unit="none"),
            examples=["UV+IR"]
        )
    ]
    exposure: Annotated[
        float,
        Field(
            gt=0,
            title="Exposure Time",
            description="Effective duration of exposure, greater than 0",
            json_schema_extra=dict(unit="second"),
            examples=[30.0]
        ),
        _NUMBER_ONLY,
    ]
    tel_manufac: Annotated[
        str,
        Field(
            min_length=1,
            max_length=31,
            title="Telescope Manufacturer",
            description="Name of the telescope manufacturer, not empty",
            json_schema_extra=dict(unit="none"),
            examples=["Celestron"]
        )
    ]
    width : Annotated[
        int,
        Field(
            gt=0,
            le=32767,
            title="Image Width",
            description="Width of the image in pixels",
            json_schema_extra=dict(unit="pixel"),
            examples=[2048]
        ),
        _NUMBER_ONLY,
    ]
    height: Annotated[
        int,
        Field(
            gt=0,
            le=32767,
            title="Image Height",
            description="Height of the image in pixels",
            json_schema_extra=dict(unit="pixel"),
            examples=[1024]
        ),
        _NUMBER_ONLY,
    ]
    stack: Annotated[
        int | None,
        Field(
            ge=1,
            le=32767,
            title="Number of images",
            description=(
                "Number of images stacked to create this image, 1 or more. "
                "None if not applicable."
            ),
            json_schema_extra=dict(unit="none"),
            examples=[3]
        ),
        _NUMBER_ONLY,
    ] = None
    tel_model: Annotated[
        str,
        Field(
            min_length=1,
            max_length=31,
            title="Telescope Model",
            description="Model of the telescope, not empty",
            json_schema_extra=dict(unit="none"),
            examples=["Origin 1"]
        )
    ]
    tel_firmware: Annotated[
        str,
        Field(
            max_length=31,
            title="Telescope Firmware",
            description="Firmware version of the telescope",
            json_schema_extra=dict(unit="none"),
            examples=["20240817.01"]
        )
    ]
    adc_depth: Annotated[
        int,
        Field(
            ge=0,
            le=64,
            title="A/D Converter Bit Depth",
            description="Bit depth of the analog-to-digital converter",
            json_schema_extra=dict(unit="bit"),
            examples=[14]
        ),
        _NUMBER_ONLY,
    ]
    largest_usable_adu_value: Annotated[
        int,
        Field(
            gt=0,
            le=2_147_483_647,
            title="Largest Usable ADU Value",
            description=(
                "Largest usable pixel value in adu, greater than 0, in the "
                "pixel values the counts in this star list were measured from"
            ),
            json_schema_extra=dict(unit="adu"),
            examples=[41000]
        ),
        _NUMBER_ONLY,
    ]
    egain: Annotated[
        float,
        Field(
            gt=0,
            title="System gain",
            description=(
                "Gain in e-/adu of the pixel values the counts in this star "
                "list were measured from, greater than 0"
            ),
            json_schema_extra=dict(unit="e-/adu"),
            examples=[1.2]
        ),
        _NUMBER_ONLY,
    ]
    bias: Annotated[
        float | None,
        Field(
            ge=0,
            title="Bias Level",
            description=(
                "Bias (offset) level of this frame in adu: the value "
                "`bkgd_count` would hold with no photon arrivals and no dark "
                "current, in the pixel values the counts in this star list "
                "were measured from. None if not available."
            ),
            json_schema_extra=dict(unit="adu"),
            examples=[1000.0]
        ),
        _NUMBER_ONLY,
    ] = None
    fwhm: Annotated[
        float,
        Field(
            gt=0,
            title="Typical FWHM",
            description="Typical full width at half maximum of the stars in this image",
            json_schema_extra=dict(unit="pixel"),
            examples=[3.5]
        ),
        _NUMBER_ONLY,
    ]
    refframe: Annotated[
        str,
        Field(
            max_length=15,
            pattern=r"^ICRS$",
            title="Coordinate Reference Frame",
            description=(
                "Reference frame of the star coordinates `ra` and `dec`; "
                "must be `ICRS`, the only frame accepted"
            ),
            json_schema_extra=dict(unit="none"),
            examples=["ICRS"]
        )
    ]
    photometry_software: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=63)]],
        Field(
            fail_fast=True,
            min_length=1,
            max_length=100,
            title="Photometry Software",
            description=(
                "Software used to produce this photometry, one entry per "
                "package, each written as `<name> <version>`."
            ),
            json_schema_extra=dict(unit="none"),
            examples=[["bandaid 1.2.3", "browser-photometry 4.5.6"]]
        )
    ]
    absolute_focus: Annotated[
        float | None,
        Field(
            title="Absolute Focus Position",
            description=(
                "Absolute focus position of the telescope, in the focuser's "
                "native units. None if not available."
            ),
            json_schema_extra=dict(unit="none"),
            examples=[1823.0]
        ),
        _NUMBER_ONLY,
    ] = None
    staritems: Annotated[
        list[StarItem],
        Field(
            fail_fast=True,
            max_length=100_000,
            title="Star Items",
            description="List of stars detected in the image",
            json_schema_extra=dict(unit="none"),
            examples=[[]]
        )
    ]

    @classmethod
    def from_table(cls, table, metadata=None):
        """
        Create a StarList object from a `astropy.table.Table` object.

        Parameters
        ----------
        table : `astropy.table.Table`
            The input table containing one row per star item. Columns of
            optional `StarItem` fields, such as ``fwhm``, may be omitted. When
            such a column is present it is read and validated like any other:
            a masked or NaN entry reads as None, and every other entry must
            be a valid value for the field. A NaN in a required column is not
            a valid value and is rejected. Of ``table.meta`` only the keys
            that are `StarList` fields are used; other keys, such as FITS
            header cards, are ignored.

        metadata : dict, optional
            Additional metadata to use in the StarList object.
            If not provided, the metadata from the table will be used.
            If both are provided, the metadata from this argument will
            take precedence. Optional fields may be omitted and take their
            default. It is passed through unfiltered, so a key that is not a
            `StarList` field is rejected by validation.

        Raises
        ------
        ValueError
            If the table lacks a required star item column, or the metadata
            lacks a required field.
        pydantic.ValidationError
            If a value is not valid for its field, or ``metadata`` holds a key
            that is not a field.

        Returns
        -------
        StarList
            An instance of the StarList class.
        """
        # First create the star items from the table rows. Only the required
        # star item fields must be columns; an optional one, such as the
        # per-star fwhm, is read when its column is present and a masked or
        # NaN entry in it (the table's ways of saying "no value") reads as
        # None, which is the only "no value" JSON can carry.
        required_columns = {
            name for name, field in StarItem.model_fields.items() if field.is_required()
        }
        if missing_columns := required_columns - set(table.colnames):
            raise ValueError(f"Missing columns in table: {', '.join(sorted(missing_columns))}")
        columns = [name for name in StarItem.model_fields if name in table.colnames]
        star_items = []
        for row in table:
            values = {}
            for key in columns:
                value = row[key]
                if key not in required_columns and _is_missing(value):
                    value = None
                values[key] = value
            star_items.append(StarItem(**values))

        # Construct metadata, with any passed in to the metadata argument
        # taking precedence over metadata in the table. Only the StarList
        # fields are taken from the table's metadata, which may carry
        # anything (FITS header cards, say); the metadata argument is the
        # caller's own and passes unfiltered, so a misspelled key is reported.
        final_meta = {key: value for key, value in table.meta.items() if key in cls.model_fields}
        if metadata:
            final_meta.update(metadata)

        final_meta["staritems"] = star_items

        # Only required fields must be present; a field with a default, such
        # as ``stack``, takes its default when it is missing.
        required = {name for name, field in cls.model_fields.items() if field.is_required()}
        if missing_keys := required - set(final_meta.keys()):
            raise ValueError(f"Missing keys in metadata: {', '.join(sorted(missing_keys))}")

        # Create the StarList object
        return cls.model_validate(final_meta)

    def to_table(self):
        """
        Create an astropy table from a starlist.

        Returns
        -------

        `astropy.table.Table`
            A table with one column per `StarItem` field, including the
            optional ones, and one star item per row; with no star items the
            columns are empty. The column of an optional field in which any
            star item has None is a float `astropy.table.MaskedColumn`, masked
            where the value is None, so that `from_table` reads it back as
            None. The remaining information from the starlist is stored in
            the table metadata as plain JSON types (an enum member becomes
            its string value), so the table can be written to ECSV.

        """
        # Imported here because only this method needs astropy, and importing
        # it would double the time it takes to import the package.
        from astropy.table import MaskedColumn, Table

        table_dict = {col: [] for col in StarItem.model_fields}
        for star in self.staritems:
            for col in table_dict:
                table_dict[col].append(getattr(star, col))

        # An optional column with a None in it becomes a masked column, masked
        # where the value is None, so that from_table reads the None back. The
        # data under the mask is NaN rather than a number that could pass for
        # a measurement if the mask is ever dropped: from_table reads NaN back
        # as None, and np.asarray(column) shows the gap for what it is. This
        # assumes optional star item fields are numbers, as fwhm is.
        for col, values in table_dict.items():
            if not StarItem.model_fields[col].is_required() and any(
                value is None for value in values
            ):
                table_dict[col] = MaskedColumn(
                    [np.nan if value is None else value for value in values],
                    mask=[value is None for value in values],
                )

        table_meta = self.model_dump(mode="json")
        table_meta.pop("staritems")

        return Table(table_dict, meta=table_meta)


class StarListSet(BaseModel, PrettyPrintMixin, GenerateInstanceFromExamplesMixin):
    """
    Class to hold a list for which each entry is a star list.
    """
    # Make the generated JSON schema state its own version.
    model_config = ConfigDict(extra="forbid", json_schema_extra={"version": _upgrade.SCHEMA_VERSION})

    # Put the version here because this is the file we expect manufacturers
    # to submit.
    schema_version: Annotated[
        str,
        Field(
            title="Starlist Schema Version",
            description=(
                "The version of this schema that the file was written "
                "against, assigned by AAVSO"
            ),
            json_schema_extra=dict(unit="none"),
            examples=[_upgrade.SCHEMA_VERSION],
            pattern=_version_pattern(),
        )
    ]
    star_lists: Annotated[
        list[StarList],
        Field(
            fail_fast=True,
            max_length=1000,
            title="Star List Set",
            description="List of star lists; at most 1000.",
            json_schema_extra=dict(unit="none"),
            examples=[[]]
        )
    ]

    @model_validator(mode="wrap")
    @classmethod
    def _read_older_versions(cls, data, handler):
        """
        Validate data from an older schema version as given, then upgrade it.

        This runs for ``model_validate``, ``model_validate_json`` and the
        constructor, so every way of creating a `StarListSet` reads files of
        an older generation that has a migration (none has yet: 1.0.0 is the
        oldest version this package reads). Data from an older generation
        goes through three steps:

        1. With `_prune_and_materialize`, read an instance of a frozen
           model of the data's own generation as a dict of its fields, drop
           the keys that generation's frozen model does not define, at every
           level, without reading their values, and read one-shot iterators
           and list-like containers (deques, arrays and the like) under list
           fields into lists, one level only and once, so a generator is
           read only once; then validate the data, otherwise as given,
           against that frozen model. Every value the first migration sees
           has so been validated by the schema of the file's own generation.
        2. Convert the data to plain JSON data with `_to_plain` and upgrade
           it to the current version with `upgrade`.
        3. Validate the result against this model.

        Data already in the current generation only gets step 3, stamped with
        `SCHEMA_VERSION` if it states an older version of that generation.
        Data without a ``schema_version`` also only gets step 3, which
        reports the missing field like any other.

        Parameters
        ----------
        data : object
            The raw input to validation; only a mapping is checked for its
            version.
        handler : callable
            Pydantic's validator for this model.

        Returns
        -------
        StarListSet
            The validated model, at the current schema version.

        Raises
        ------
        pydantic.ValidationError
            If the data is not valid for the schema version it states, or a
            migration refuses it because the current generation cannot hold a
            value in it (a `ValueError` from the migration, which pydantic
            wraps).
        MigrationResultError
            If older data was valid as written but the upgraded data is not
            valid; this is a bug in a migration.
        NewerSchemaVersionError, UnsupportedSchemaVersionError
            If the data's schema version is newer than, or cannot be migrated
            to, `SCHEMA_VERSION`. Like `MigrationResultError`, these are not
            wrapped in a ``pydantic.ValidationError``.

        Warns
        -----
        SchemaMigrationWarning
            If the data was written against an older schema and was upgraded.
        """
        if isinstance(data, Mapping):
            data = dict(data)
        if not isinstance(data, dict) or "schema_version" not in data:
            return handler(data)
        generation = _supported_generation(data)
        if generation not in _MIGRATIONS:
            # Already in the current generation: restamp an older version so
            # the model always states the version it conforms to.
            return handler({**data, "schema_version": _upgrade.SCHEMA_VERSION})

        # Drop keys the file's own frozen model does not define unread (it
        # ignores them, and no migration may use a value no schema validated)
        # and read one-shot iterators under list fields once, before both
        # steps: a generator read by the frozen model would reach the
        # migrations empty. Validate the data otherwise as given, so a
        # datetime in a string field is still refused. Upgrade the plain
        # input, not the validated model, so the upgraded data holds what the
        # file holds, not the model's defaults.
        frozen = _MIGRATIONS[generation].model
        data = _prune_and_materialize(data, frozen)
        frozen.model_validate(data)
        upgraded = upgrade(_to_plain(data))
        try:
            return handler(upgraded)
        except ValidationError as error:
            raise MigrationResultError(
                f"A file valid for schema generation {generation!r} was not valid "
                f"after being upgraded to {_upgrade.SCHEMA_VERSION!r}. This is a bug in "
                f"aavso-starlist-schema, not in the file: {error}"
            ) from error
