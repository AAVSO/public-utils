"""The schema version, and upgrading older starlist data to it.

This module holds the version constants, the errors and the warning about
versions, the code that works out which version a piece of data states, and
`upgrade`, which takes data of an older generation to the current one. It
does not import the models: a function that needs a model is given it.
"""

import copy
import re
import warnings
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import UnionType
from typing import Annotated, NamedTuple, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import PydanticSerializationError, to_jsonable_python

# Version of the *schema* (the contract manufacturers write files against). This is
# deliberately independent of the package version: bump it whenever the
# generated schema under data/ changes. The archive test
# fails if the generated schema changes without bumping this constant.
SCHEMA_VERSION = "1.0.0"

# Every released schema version from 1.0.0 on, oldest first; add each new
# SCHEMA_VERSION here. Listed in the code, rather than read from the archive
# folders, so the versions this reader accepts never depend on the filesystem.
# The archive test fails if this differs from the archived versions.
_RELEASED_VERSIONS = ("1.0.0",)

# SCHEMA_VERSION and _RELEASED_VERSIONS are defined here and nowhere else. The
# other modules of the package read them as _upgrade.SCHEMA_VERSION rather
# than importing the names, so there is one value to change, or to patch in a
# test, and no copies that could disagree with it.

# Reference schema files (a shipped deliverable) live inside the package, both
# in the source tree and in an installed wheel.
DATA_DIR = Path(__file__).parent / "data"


class SchemaVersionError(Exception):
    """
    Base class for problems with the schema version of a starlist file.

    Notes
    -----
    Deliberately not a `ValueError`, so that callers who catch validation
    errors do not silently swallow a version problem.
    """


class NewerSchemaVersionError(SchemaVersionError):
    """The file was written against a newer schema than this reader supports."""


class UnsupportedSchemaVersionError(SchemaVersionError):
    """The schema version is missing, null, unparseable, before 1.0.0 or never released, or has no migration path."""


class MigrationResultError(SchemaVersionError):
    """
    A file valid for its own schema version was not valid after being upgraded.

    Notes
    -----
    This points at a bug in a migration, not at the file: the file passed
    validation against the schema it was written for. The underlying
    ``pydantic.ValidationError`` is available as ``__cause__``.
    """


class SchemaMigrationWarning(UserWarning):
    """A starlist file was written against an older schema and was upgraded."""


# No leading zeros, so each version has exactly one spelling.
_STRICT_SEMVER = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")

# Files written before the schema had versions carry the hatch-vcs package
# version, e.g. 0.1.dev66+g6f57c4d02 or 0.0.1.dev451+gde1568f (possibly with a
# .dYYYYMMDD suffix). Recognized only to refuse them with the same message as
# any other version before 1.0.0.
_PACKAGE_VERSION_BEFORE_1 = re.compile(r"0\.[01](\.\d+)?\.dev\d+(\+.*)?")

# Said for every version before 1.0.0. The README gives the install line for
# that tag.
_BEFORE_1 = (
    "File has schema_version {version!r}; this package reads schema 1.0.0 and "
    "later only. Released versions before 1.0.0 were last read at the tag "
    "starlist-last-pre-1.0 (commit 78179ca) of AAVSO/public-utils; see the "
    "README."
)


def _parse_semver(version):
    """
    Parse a strict ``X.Y.Z`` version string.

    Parameters
    ----------
    version : str
        The value found in a file's ``schema_version`` field.

    Returns
    -------
    tuple of int or None
        ``(major, minor, patch)``, or ``None`` if ``version`` has extra
        components, such as the package version ``0.1.dev66+g6f57c4d02``.
    """
    match = _STRICT_SEMVER.fullmatch(version)
    return tuple(int(part) for part in match.groups()) if match else None


def _generation(version):
    """
    Determine the generation a schema version belongs to.

    A generation is a set of versions that need no migration between them:
    ``"x"`` for ``x.y.z`` with ``x >= 1``, and ``"0.y"`` for ``0.y.z``.

    Parameters
    ----------
    version : object
        The ``schema_version`` value from a file.

    Returns
    -------
    str
        The generation name.

    Raises
    ------
    UnsupportedSchemaVersionError
        If ``version`` is not a string, or is a string that is not ``X.Y.Z``.
        A package version such as ``0.1.dev66+g6f57c4d02``, which files
        carried before the schema had versions, is refused as a version
        before 1.0.0.
    """
    if not isinstance(version, str):
        raise UnsupportedSchemaVersionError(
            f"schema_version must be a string, got {type(version).__name__}: {version!r}"
        )
    parsed = _parse_semver(version)
    if parsed is None:
        if _PACKAGE_VERSION_BEFORE_1.fullmatch(version):
            raise UnsupportedSchemaVersionError(_BEFORE_1.format(version=version))
        raise UnsupportedSchemaVersionError(
            f"Cannot interpret schema_version {version!r}; expected X.Y.Z"
        )
    if parsed[0] == 0:
        return f"0.{parsed[1]}"
    return str(parsed[0])


class _Migration(NamedTuple):
    """
    One step of the migration chain, taking a file one generation forward.

    A migration function is called only by `upgrade`, on a deep copy of the
    input, so it may modify its argument in place and return it, or return a
    new dict. It need not set ``schema_version``: `upgrade` stamps the target
    version on the result. The first migration sees the version the file
    states, each later one the target of the step before. Nothing
    is validated between migrations. A migration raises `ValueError`, naming
    the field, for data the target generation cannot hold; through
    `StarListSet` pydantic reports that as a ``ValidationError``, so it reads
    as a problem with the file, which it is.

    The argument is always a ``dict``, but what is inside depends on how
    `upgrade` was reached:

    - From ``StarListSet.model_validate_json``, ``model_validate`` or the
      constructor, plain JSON data: dicts, lists, strings, numbers, booleans
      and ``None``. Instances of the frozen models of the file's own
      generation are replaced by dicts of their fields, keys the frozen
      ``model`` of that generation does not define are dropped, unread, and
      one-shot iterators and list-like containers (deques, arrays and the
      like) under list fields are read into lists, one level only (see
      `_prune_and_materialize`); the input is then validated against that
      frozen ``model``, every other value as given, so every value the
      first migration sees was validated by the schema of the file's own
      generation, and each later one sees what the migration before it
      produced. Then it is converted by `_to_plain`: lists are copied,
      other mappings become dicts, enum members their values.
    - From `upgrade` called directly, anything at all: nothing has been
      validated or converted.

    Attributes
    ----------
    model : type
        The frozen ``StarListSet`` model of the generation being left, used to
        validate a file against the schema it was written for.
    target : str
        The schema version the migrated data conforms to.
    func : callable
        Takes the raw dict, a copy it may modify, and returns the migrated
        dict. Frozen once released.
    summary : str
        What changed, for the migration warning.
    """
    model: type[BaseModel]
    target: str
    func: Callable[[dict], dict]
    summary: str


# Keyed by the generation a file is in; the value takes it to the next generation.
# Each breaking change adds an entry here, keyed by the generation being left,
# with a frozen copy of that generation's models in its own _aavso_starlist_*.py
# and its migration function above. Empty until the first breaking change after
# 1.0.0: the steps from the versions before 1.0.0 were removed, see the README.
_MIGRATIONS: dict[str, _Migration] = {}


def _released_versions():
    """
    List the schema versions that have been released.

    Returns
    -------
    frozenset of tuple of int
        ``(major, minor, patch)`` of every version in ``_RELEASED_VERSIONS``,
        plus ``SCHEMA_VERSION`` itself.
    """
    return frozenset(
        _parse_semver(version) for version in (*_RELEASED_VERSIONS, SCHEMA_VERSION)
    )


def _version_pattern():
    """
    Build a regex matching the versions the current model accepts.

    Used as the ``pattern`` of the ``schema_version`` field, so the generated
    schema admits exactly the versions this reader takes without upgrading:
    the released versions of the current generation, up to `SCHEMA_VERSION`.

    Returns
    -------
    str
        Anchored regex listing each version, e.g. ``^(1\\.0\\.0|1\\.0\\.1)$``.
    """
    current_generation = _generation(SCHEMA_VERSION)
    versions = [
        ".".join(str(part) for part in version)
        for version in sorted(_released_versions())
        if _generation(".".join(str(part) for part in version)) == current_generation
    ]
    return "^(" + "|".join(re.escape(version) for version in versions) + ")$"


def _supported_generation(data):
    """
    Determine the generation of raw starlist-set data, if this reader handles it.

    Parameters
    ----------
    data : dict
        The starlist set as read from JSON, before any validation.

    Returns
    -------
    str
        The current generation, or an older one that has a migration.

    Raises
    ------
    NewerSchemaVersionError
        If the file was written against a newer schema than this reader.
    UnsupportedSchemaVersionError
        If the version is missing, null, cannot be interpreted, is before
        1.0.0, was never released, or has no migration path.
    """
    if "schema_version" not in data:
        raise UnsupportedSchemaVersionError("There is no schema_version")
    original = data["schema_version"]
    if original is None:
        raise UnsupportedSchemaVersionError("schema_version is null")

    generation = _generation(original)
    parsed = _parse_semver(original)
    # Any newer version is refused, even in the current generation: this reader
    # cannot know what changed, and a newer version of its own generation (a
    # minor or a patch) may add fields it would silently drop.
    if parsed > _parse_semver(SCHEMA_VERSION):
        raise NewerSchemaVersionError(
            f"File has schema_version {original!r}, newer than the "
            f"{SCHEMA_VERSION!r} this reader supports; upgrade the "
            "aavso-starlist-schema package."
        )
    if generation != _generation(SCHEMA_VERSION) and generation not in _MIGRATIONS:
        if parsed < (1, 0, 0):
            raise UnsupportedSchemaVersionError(_BEFORE_1.format(version=original))
        raise UnsupportedSchemaVersionError(
            f"File has schema_version {original!r}, for which there is no "
            f"migration to the {SCHEMA_VERSION!r} this reader supports."
        )
    # A version this reader has a path from must be one that was actually
    # released.
    if parsed not in _released_versions():
        raise UnsupportedSchemaVersionError(
            f"File has schema_version {original!r}, which was never released; "
            f"see the archived versions under {DATA_DIR.parent.name}/{DATA_DIR.name}/."
        )
    return generation


def _to_plain(value):
    """
    Convert data built in Python to the plain form JSON text would give.

    Parameters
    ----------
    value : object
        Raw starlist-set data, or any value inside it.

    Returns
    -------
    object
        A new structure of dicts, lists, strings, numbers, booleans and
        ``None``: every mapping becomes a dict, every list a new list, and
        every other value is serialized by pydantic, so a model instance
        becomes a dict of its fields, an enum member its value and a
        datetime an ISO 8601 string. A value of a type pydantic cannot
        serialize is passed on as given.

    Notes
    -----
    Only a ``list`` is converted item by item, not every list-like value
    (see `_is_sequence_like`): by the time this runs, `_prune_and_materialize`
    has read the value under every list field into a list and the frozen
    model has validated the rest, so an iterable left anywhere else is a
    value pydantic read as a scalar, such as a float subclass that defines
    ``__iter__``, and must stay one.
    """
    if isinstance(value, Mapping):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    try:
        return to_jsonable_python(value)
    except PydanticSerializationError:
        return value


def _is_sequence_like(value):
    """
    Tell whether a pydantic list field would read a value as a list.

    Parameters
    ----------
    value : object
        Raw starlist-set data, or any value inside it.

    Returns
    -------
    bool
        True for an iterable that is not a string, bytes, mapping, model
        instance or zero-dimensional array: a list, tuple, deque, set,
        generator or array of one or more dimensions, for example.
    """
    if isinstance(value, (str, bytes, bytearray, Mapping, BaseModel)):
        return False
    if getattr(value, "ndim", 1) == 0:
        return False
    return isinstance(value, Iterable)


def _list_item_type(annotation):
    """
    Find the item type of a list field's annotation.

    Parameters
    ----------
    annotation : type or typing special form
        The ``annotation`` of a pydantic ``FieldInfo``.

    Returns
    -------
    type or typing special form or None
        The item type of ``annotation`` if it is a list, with ``Annotated``
        wrappers dropped from both the list and its item, so
        ``list[StarItem]``, ``list[StarItem] | None`` and
        ``Optional[list[StarItem]]`` all give ``StarItem``; ``object`` for a
        bare ``list`` or ``typing.List``. None if ``annotation`` is not a
        list, or is a union of more than one list type.
    """
    origin = get_origin(annotation)
    if origin is Annotated:
        return _list_item_type(get_args(annotation)[0])
    if origin is Union or origin is UnionType:
        found = [
            item for item in map(_list_item_type, get_args(annotation)) if item is not None
        ]
        return found[0] if len(found) == 1 else None
    if annotation is list:
        return object
    if origin is list:
        if not get_args(annotation):
            return object
        item = get_args(annotation)[0]
        while get_origin(item) is Annotated:
            item = get_args(item)[0]
        return item
    return None


def _prune_and_materialize(record, model):
    """
    Keep the keys a frozen model defines, reading one-shot iterators in lists.

    Parameters
    ----------
    record : object
        Raw starlist-set data from a file of a generation before the current
        one, or a star list or star item inside it.
    model : type
        The frozen model of ``record`` in the file's own generation: the
        ``StarListSet`` of `_MIGRATIONS` for the file's generation, or a
        model nested in it (its ``StarList`` or ``StarItem``).

    Returns
    -------
    object
        If ``record`` is an instance of ``model`` (a record of the file's own
        generation built in Python), the fields it was given as a dict from
        ``model_dump`` (without serializer warnings, which a wrong value
        would raise, and without the fields left at their defaults, so it
        upgrades like the same data given as a dict), pruned like any
        mapping below, so it is validated: the frozen models do not
        revalidate their own instances, and one changed after it was built
        could hold anything. If ``record`` is anything else that is not a
        mapping, ``record`` as given: an instance
        of another model or a wrong value is left for validation to reject.
        If it is a mapping, a dict of its keys in their original order,
        where:

        - a key ``model`` does not define is dropped without its value being
          read, unless ``model`` forbids extra keys, when it is kept as given
          so the frozen validation rejects it. A model that ignores the key
          ignores its value, and nothing downstream may use a value no schema
          validated; reading it could also fail or never finish (a closed
          file, an endless generator);
        - under a field that is a list of models (``star_lists``,
          ``staritems``), a list-like value (see `_is_sequence_like`) is read
          into a list, each item passed through this function with the
          nested model;
        - under any other list field (``photometry_software``), a list-like
          value is read into a list, one level only: its items are kept as
          given, so validation reports a wrong item at its index, and an
          item is never iterated (a closed file, an endless generator, the
          list itself);
        - every other value, including one under a scalar field, is kept as
          given, so validation reports a wrong value where it is.

        A one-shot iterator under a list field is so read once, before the
        frozen validation, and the migrations get the same items. The
        list-like value under a list field is itself read in full, as
        ``validate_as_written`` with the frozen model would read it: an
        endless iterator there never finishes, and an error its iteration
        raises propagates as raised, not as a validation error.
    """
    if isinstance(record, model):
        record = record.model_dump(warnings=False, exclude_unset=True)
    if not isinstance(record, Mapping):
        return record
    forbids_extra = model.model_config.get("extra") == "forbid"
    kept = {}
    for key, value in record.items():
        field = model.model_fields.get(key)
        if field is None:
            if forbids_extra:
                kept[key] = value
            continue
        item_type = _list_item_type(field.annotation)
        if item_type is None or not _is_sequence_like(value):
            kept[key] = value
        elif isinstance(item_type, type) and issubclass(item_type, BaseModel):
            kept[key] = [_prune_and_materialize(item, item_type) for item in value]
        else:
            kept[key] = list(value)
    return kept


def upgrade(data):
    """
    Upgrade raw starlist-set data to the current schema version.

    The data is transformed as a plain dict and is not validated, neither
    before nor after; see `validate_as_written` and `StarListSet`. The
    migrations work on a deep copy of ``data``, so they may modify it in
    place; the values inside are passed to them as given, not converted to
    plain dicts and lists, as `StarListSet` does before calling this (see
    `_Migration`).

    Parameters
    ----------
    data : dict
        The starlist set as read from JSON, before any validation.

    Returns
    -------
    dict
        A deep copy of ``data`` stamped with `SCHEMA_VERSION`, upgraded first
        if it is from an older generation. The result shares nothing with the
        input, which is never modified.

    Raises
    ------
    NewerSchemaVersionError
        If the file was written against a newer schema than this reader.
    UnsupportedSchemaVersionError
        If the version is missing, null, cannot be interpreted, is before
        1.0.0, was never released, or has no migration path.
    ValueError
        If a migration refuses the data because the target generation cannot
        hold it; the message names the field.

    Warns
    -----
    SchemaMigrationWarning
        Once, if the data had to be migrated.
    """
    generation = _supported_generation(data)
    original = data["schema_version"]
    current_generation = _generation(SCHEMA_VERSION)

    # Always a copy, so the result never shares anything with the input.
    upgraded = copy.deepcopy(data)
    if generation == current_generation:
        # Needs no migration, only the stamp of the version it now conforms
        # to; that changes nothing unless the file stated an older version.
        upgraded["schema_version"] = SCHEMA_VERSION
        return upgraded

    summaries = []
    while generation != current_generation:
        if generation not in _MIGRATIONS:
            raise UnsupportedSchemaVersionError(
                f"There is no migration out of schema generation {generation!r} "
                f"toward {SCHEMA_VERSION!r}. This is a gap in the migration chain "
                "of aavso-starlist-schema, not a problem with the file."
            )
        step = _MIGRATIONS[generation]
        upgraded = step.func(upgraded)
        # Stamp each step's result, so the next step sees the version it
        # migrates from.
        upgraded["schema_version"] = step.target
        summaries.append(f"{step.target}: {step.summary}")
        generation = _generation(step.target)
    # Now in the current generation, so the data conforms to the current
    # version, which may be later than the last step's target.
    upgraded["schema_version"] = SCHEMA_VERSION

    warnings.warn(
        f"Starlist file schema_version was {original!r}; upgraded to "
        f"{upgraded['schema_version']!r} ({'; '.join(summaries)}).",
        SchemaMigrationWarning,
        stacklevel=2,
    )
    return upgraded
