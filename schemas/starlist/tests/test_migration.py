"""
Tests of schema version handling and of the machinery that upgrades a file
from an older generation.

The package has no migration of its own: versions before 1.0.0 are refused,
and the first breaking change after 1.0.0 has not happened. The tests that
need an older generation use the made-up one in ``_helpers.py``, registered
by the ``older_generation`` fixture.
"""

import copy
import datetime
import io
import json
import re
import warnings
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import List  # noqa: UP035 -- the bare typing.List is tested

import numpy as np
import pytest
from _helpers import (
    OLDER_GENERATION,
    OLDER_SUMMARY,
    OLDER_VERSION,
    OlderStarList,
    OlderStarListSet,
    current_data,
    drop_notes,
    older_data,
)
from pydantic import BaseModel, ConfigDict, ValidationError

from aavso_starlist_schema import (
    SCHEMA_VERSION,
    AAVSOFilters,
    MigrationResultError,
    NewerSchemaVersionError,
    SchemaMigrationWarning,
    StarListSet,
    UnsupportedSchemaVersionError,
    upgrade,
    validate_as_written,
)
from aavso_starlist_schema._upgrade import (
    _MIGRATIONS,
    _RELEASED_VERSIONS,
    _generation,
    _Migration,
    _parse_semver,
    _prune_and_materialize,
)

# One directory per migration step, named <old generation>_to_<new generation>,
# holding a before.json / after.json pair. There is none until the first
# breaking change after 1.0.0.
MIGRATION_DATA = Path(__file__).parent / "data" / "migrations"

# What files written before 1.0.0 state as their version: released versions
# of the removed generations, and the package versions and placeholders that
# files carried before the schema had versions of its own.
VERSIONS_BEFORE_1 = [
    "0.4.1",
    "0.2.0",
    "0.1.dev66+g6f57c4d02",
    "0.0.1.dev451+gde1568f",
    "0.0.0",
]

# Every way of reading raw starlist-set data.
ENTRY_POINTS = [
    pytest.param(upgrade, id="upgrade"),
    pytest.param(validate_as_written, id="validate_as_written"),
    pytest.param(StarListSet.model_validate, id="model_validate"),
    pytest.param(
        lambda data: StarListSet.model_validate_json(json.dumps(data)),
        id="model_validate_json",
    ),
    pytest.param(lambda data: StarListSet(**data), id="constructor"),
]


@pytest.mark.parametrize("read", ENTRY_POINTS)
@pytest.mark.parametrize("version", VERSIONS_BEFORE_1)
def test_version_before_1_0_0_is_refused(version, read):
    # Every kind of version a file from before 1.0.0 states is refused by
    # every entry point with the same message, which names the version and
    # the last commit that read such files.
    data = current_data()
    data["schema_version"] = version

    with pytest.raises(UnsupportedSchemaVersionError) as excinfo:
        read(data)

    message = str(excinfo.value)
    assert repr(version) in message
    assert "reads schema 1.0.0 and later only" in message
    assert "78179ca" in message


@pytest.mark.parametrize("read", ENTRY_POINTS[1:])
def test_missing_schema_version_is_an_ordinary_missing_field(read):
    # Data without a schema_version is not taken for an old file and
    # upgraded: the model reports the missing field like any other.
    data = current_data()
    del data["schema_version"]

    with pytest.raises(ValidationError) as excinfo:
        read(data)

    (error,) = excinfo.value.errors()
    assert error["type"] == "missing"
    assert error["loc"] == ("schema_version",)


def test_upgrade_refuses_data_without_a_schema_version():
    # upgrade() does not validate, so it cannot report a missing field the
    # way the model does; it refuses the data as having no version to
    # upgrade from.
    data = current_data()
    del data["schema_version"]

    with pytest.raises(UnsupportedSchemaVersionError, match="no schema_version"):
        upgrade(data)


def _before_after_pair(generation):
    """
    Load the before/after sample files for the migration out of a generation.

    Parameters
    ----------
    generation : str
        The generation being left, a key of ``_MIGRATIONS``.

    Returns
    -------
    tuple of dict
        The parsed ``before.json`` and ``after.json`` from
        ``tests/data/migrations/<generation>_to_<target>/``.
    """
    target_generation = _generation(_MIGRATIONS[generation].target)
    directory = MIGRATION_DATA / f"{generation}_to_{target_generation}"
    return (
        json.loads((directory / "before.json").read_text()),
        json.loads((directory / "after.json").read_text()),
    )


@pytest.mark.parametrize("generation", _MIGRATIONS)
def test_each_migration_step_matches_its_before_after_pair(generation):
    # Every migration needs a before/after pair; a missing directory fails
    # here. While no migration is registered this has no cases, and pytest
    # reports it as skipped; the same goes for the two tests below.
    before, after = _before_after_pair(generation)
    step = _MIGRATIONS[generation]

    result = step.func(copy.deepcopy(before))
    result["schema_version"] = step.target

    assert result == after


@pytest.mark.parametrize("generation", _MIGRATIONS)
def test_before_and_after_files_are_valid_for_their_own_generation(generation):
    # A migration must be tested against data that really conforms to the
    # schemas on both sides of it: before.json to the frozen model of the
    # generation being left, after.json to the model of the generation reached.
    before, after = _before_after_pair(generation)

    assert isinstance(validate_as_written(before), _MIGRATIONS[generation].model)
    validate_as_written(after)


@pytest.mark.parametrize("generation", _MIGRATIONS)
def test_before_files_upgrade_to_a_valid_current_file(generation):
    # A file of a generation with a migration must stay readable however
    # many generations later.
    before, _ = _before_after_pair(generation)

    with pytest.warns(SchemaMigrationWarning):
        upgraded = upgrade(before)

    assert StarListSet.model_validate(upgraded).schema_version == SCHEMA_VERSION


def test_migration_chain_reaches_current_generation():
    # Following the migrations from the generation of any released version
    # must end at the generation of SCHEMA_VERSION, with no gap and no cycle.
    # This fails when a breaking bump lands without its migration. Every
    # registered migration must be on such a path, and none may start from
    # the current generation. (While 1.0.0 is the only generation, the table
    # is empty and there is nothing to follow.)
    current = _generation(SCHEMA_VERSION)
    on_a_path = set()
    for version in _RELEASED_VERSIONS:
        generation = _generation(version)
        seen = set()
        while generation != current:
            assert generation not in seen, f"migration cycle at {generation!r}"
            seen.add(generation)
            assert generation in _MIGRATIONS, (
                f"no migration out of generation {generation!r}; every new generation "
                "needs a _MIGRATIONS entry and a before/after pair, see 'Changing "
                "the schema' in README.md"
            )
            target = _MIGRATIONS[generation].target
            assert _parse_semver(target) is not None
            generation = _generation(target)
        on_a_path |= seen

    assert current not in _MIGRATIONS
    assert on_a_path == set(_MIGRATIONS)


def test_current_version_is_returned_as_an_equal_copy_without_warning():
    # Data already at the current version comes back silently as an equal
    # copy that shares nothing with the input.
    data = current_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = upgrade(data)

    assert result == data
    assert result is not data
    assert result["star_lists"] is not data["star_lists"]


def test_older_version_of_current_generation_is_restamped(mocker):
    # A file from an older version of the current generation needs no
    # migration, but comes out stating the current version, silently and
    # without the input being modified. Simulate a patch bump.
    major, minor, patch = SCHEMA_VERSION.split(".")
    patched = f"{major}.{minor}.{int(patch) + 1}"
    data = {"schema_version": SCHEMA_VERSION, "star_lists": []}
    mocker.patch("aavso_starlist_schema._upgrade.SCHEMA_VERSION", patched)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = upgrade(data)

    assert result == {"schema_version": patched, "star_lists": []}
    assert data["schema_version"] == SCHEMA_VERSION
    assert result["star_lists"] is not data["star_lists"]


def test_model_restamps_older_version_of_current_generation(mocker):
    # The model's validator restamps an older version of the current
    # generation. Simulate a patch bump and call the validator with a
    # pass-through handler, since the field pattern is fixed at import.
    major, minor, patch = SCHEMA_VERSION.split(".")
    patched = f"{major}.{minor}.{int(patch) + 1}"
    mocker.patch("aavso_starlist_schema._upgrade.SCHEMA_VERSION", patched)
    mocker.patch("aavso_starlist_schema._upgrade._RELEASED_VERSIONS", (SCHEMA_VERSION, patched))

    result = StarListSet._read_older_versions(
        {"schema_version": SCHEMA_VERSION, "star_lists": []}, lambda data: data
    )

    assert result["schema_version"] == patched


def test_newer_version_raises(next_generation_version):
    # Any version newer than the current one, even a patch bump in the same
    # generation, is an error telling the user to upgrade the package, not a
    # validation error: this reader cannot know what changed, and a newer
    # version of its own generation may add fields it would silently drop.
    major, minor, patch = SCHEMA_VERSION.split(".")
    next_patch = f"{major}.{minor}.{int(patch) + 1}"
    for version in ["9.0.0", next_generation_version, next_patch]:
        with pytest.raises(NewerSchemaVersionError, match=re.escape(version)):
            upgrade({"schema_version": version, "star_lists": []})


@pytest.mark.parametrize(
    "version",
    [
        "banana",
        2,
        ["1.0.0"],
        "1.0",
        None,
        "1.0.0rc1",
        "1.0.0.dev1",
        # Leading zeros: not a second spelling of a version.
        "1.0.00",
        "01.0.0",
        "1.00.0",
    ],
)
def test_unsupported_versions_raise(version):
    # Non-strings, an explicit null, and strings that are not X.Y.Z are
    # rejected as uninterpretable.
    with pytest.raises(UnsupportedSchemaVersionError):
        upgrade({"schema_version": version, "star_lists": []})


def test_version_errors_are_not_value_errors():
    # Callers catching ValueError for validation problems must not swallow a
    # version problem.
    assert not issubclass(NewerSchemaVersionError, ValueError)
    assert not issubclass(UnsupportedSchemaVersionError, ValueError)


def test_model_validate_json_current_round_trip():
    # A current-version file is a plain parse: no warning, equal object.
    original = StarListSet.model_validate(current_data())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert StarListSet.model_validate_json(original.model_dump_json()) == original


def test_model_rejects_newer_version_in_current_generation():
    # The model does not read a newer file of its own generation and ignore
    # the fields it does not know.
    major, minor, patch = SCHEMA_VERSION.split(".")
    with pytest.raises(NewerSchemaVersionError):
        StarListSet(schema_version=f"{major}.{minor}.{int(patch) + 1}", star_lists=[])


def test_model_raises_version_errors_unwrapped(next_generation_version):
    # Version problems surface from the model as SchemaVersionErrors, not
    # wrapped in a pydantic ValidationError.
    with pytest.raises(NewerSchemaVersionError):
        StarListSet.model_validate_json(
            json.dumps({"schema_version": next_generation_version, "star_lists": []})
        )
    with pytest.raises(UnsupportedSchemaVersionError):
        StarListSet(schema_version="banana", star_lists=[])


def test_version_that_was_never_released_raises(mocker):
    # A version at or below the current one that has no archive in the data folder
    # was never released, so no file can legitimately carry it. Simulate two
    # patch bumps where the first was skipped.
    major, minor, patch = (int(part) for part in SCHEMA_VERSION.split("."))
    skipped = f"{major}.{minor}.{patch + 1}"
    mocker.patch("aavso_starlist_schema._upgrade.SCHEMA_VERSION", f"{major}.{minor}.{patch + 2}")

    with pytest.raises(UnsupportedSchemaVersionError, match="never released"):
        StarListSet.model_validate({"schema_version": skipped, "star_lists": []})

    # The archived version is still accepted by the version check.
    upgrade({"schema_version": SCHEMA_VERSION, "star_lists": []})


def test_generation_left_without_a_migration_is_refused(mocker, next_generation_version):
    # A breaking bump whose migration out of the generation being left has
    # not been written must refuse a file of that generation by saying so.
    # Simulate a bump to the next generation with nothing registered.
    mocker.patch("aavso_starlist_schema._upgrade.SCHEMA_VERSION", next_generation_version)
    data = {"schema_version": SCHEMA_VERSION, "star_lists": []}

    with pytest.raises(UnsupportedSchemaVersionError, match="there is no migration to"):
        upgrade(data)
    with pytest.raises(UnsupportedSchemaVersionError, match="there is no migration to"):
        validate_as_written(data)


@pytest.mark.usefixtures("older_generation")
def test_older_file_is_upgraded_with_one_warning():
    # A file of an older generation is upgraded to the current version with
    # exactly one warning, which names both versions and what changed; the
    # result is a new dict and the caller's data is untouched.
    data = older_data()
    snapshot = copy.deepcopy(data)

    with pytest.warns(SchemaMigrationWarning) as record:
        result = upgrade(data)

    assert len(record) == 1
    message = str(record[0].message)
    assert repr(OLDER_VERSION) in message
    assert repr(SCHEMA_VERSION) in message
    assert OLDER_SUMMARY in message
    assert result == current_data()
    assert data == snapshot
    assert result is not data


@pytest.mark.usefixtures("older_generation")
@pytest.mark.parametrize("read", ENTRY_POINTS[2:])
def test_every_way_of_creating_a_model_upgrades_an_older_file(read):
    # The upgrade runs for every way of creating a StarListSet, not just from
    # JSON text, and gives the model the same file written at the current
    # version gives.
    with pytest.warns(SchemaMigrationWarning):
        result = read(older_data())

    assert result == StarListSet.model_validate(current_data())
    assert result.schema_version == SCHEMA_VERSION


@pytest.mark.usefixtures("older_generation")
def test_model_applies_version_handling_to_any_mapping(next_generation_version):
    # A mapping that is not a dict gets the same version handling as a dict:
    # an older one is upgraded and a newer one is refused.
    with pytest.warns(SchemaMigrationWarning):
        upgraded = StarListSet.model_validate(MappingProxyType(older_data()))
    assert upgraded.schema_version == SCHEMA_VERSION

    newer = MappingProxyType(
        {"schema_version": next_generation_version, "star_lists": []}
    )
    with pytest.raises(NewerSchemaVersionError):
        StarListSet.model_validate(newer)


@pytest.mark.usefixtures("older_generation")
def test_upgraded_file_is_stamped_with_a_later_patch_version(mocker):
    # After a patch bump the last migration target is older than SCHEMA_VERSION;
    # an upgraded file must still come out at the current version.
    major, minor, patch = SCHEMA_VERSION.split(".")
    patched = f"{major}.{minor}.{int(patch) + 1}"
    mocker.patch("aavso_starlist_schema._upgrade.SCHEMA_VERSION", patched)

    with pytest.warns(SchemaMigrationWarning, match=re.escape(patched)):
        result = upgrade(older_data())

    assert result["schema_version"] == patched


def _two_step_chain(mocker, complete):
    """
    Register a made-up generation 0.8 that migrates to the made-up 0.9.

    Parameters
    ----------
    mocker : pytest_mock.MockerFixture
        Undoes the registration after the test.
    complete : bool
        Whether to register the step out of 0.9 as well. Without it the
        chain has a gap.

    Returns
    -------
    list
        The ``schema_version`` each step received, filled in as they run.
    """
    seen = []

    def _record_version(data):
        """
        Record the version a made-up migration step receives.

        Parameters
        ----------
        data : dict
            Raw starlist-set data.

        Returns
        -------
        dict
            ``data`` unchanged.
        """
        seen.append(data.get("schema_version"))
        return data

    steps = {"0.8": _Migration(OlderStarListSet, OLDER_VERSION, _record_version, "first")}
    if complete:
        steps[OLDER_GENERATION] = _Migration(
            OlderStarListSet, SCHEMA_VERSION, _record_version, "second"
        )
    mocker.patch.dict(_MIGRATIONS, steps)
    mocker.patch(
        "aavso_starlist_schema._upgrade._RELEASED_VERSIONS", ("0.8.0", OLDER_VERSION, SCHEMA_VERSION)
    )
    return seen


def test_each_migration_step_receives_data_stamped_with_its_source_version(mocker):
    # In a multi-hop upgrade, each step must see data stamped with the version
    # the previous step produced, not the original file's version, and the
    # warning names every step.
    seen = _two_step_chain(mocker, complete=True)

    with pytest.warns(SchemaMigrationWarning, match="first.*second"):
        result = upgrade({"schema_version": "0.8.0", "star_lists": []})

    assert seen == ["0.8.0", OLDER_VERSION]
    assert result["schema_version"] == SCHEMA_VERSION


def test_gap_in_migration_chain_names_the_generation_without_a_migration(mocker):
    # A chain that stops short of the current generation must say where, not
    # fail with a bare KeyError: here 0.8 migrates to 0.9, which has nowhere
    # to go.
    _two_step_chain(mocker, complete=False)
    expected = f"no migration out of schema generation {OLDER_GENERATION!r}"
    data = {"schema_version": "0.8.0", "star_lists": []}

    with pytest.raises(UnsupportedSchemaVersionError, match=expected):
        upgrade(data)
    with pytest.raises(UnsupportedSchemaVersionError, match=expected):
        StarListSet.model_validate(data)


@pytest.mark.usefixtures("older_generation")
def test_validate_as_written_uses_the_model_of_the_files_own_generation():
    # An older file is checked against the frozen model of its generation and
    # a current file against the live model; neither is upgraded, so nothing
    # warns, and the older file keeps its version and its notes.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        older = validate_as_written(older_data())
        current = validate_as_written(current_data())

    assert type(older) is OlderStarListSet
    assert older.schema_version == OLDER_VERSION
    assert older.star_lists[0].notes == ["first night"]
    assert type(current) is StarListSet


@pytest.mark.usefixtures("older_generation")
def test_file_invalid_as_written_is_a_validation_error():
    # An older file that does not match the schema of its own generation is
    # the file's problem: an ordinary ValidationError, raised before any
    # upgrade.
    data = older_data()
    del data["star_lists"][0]["observer"]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValidationError):
            validate_as_written(data)
        with pytest.raises(ValidationError):
            StarListSet.model_validate(data)


def test_invalid_migration_result_is_a_distinct_error(older_generation, mocker):
    # A file valid as written whose upgraded form is invalid means a migration
    # is wrong. That is reported as MigrationResultError, not as a
    # ValidationError blaming the file.
    def _broken_migration(data):
        """
        Stand in for a buggy migration by dropping a required field.

        Parameters
        ----------
        data : dict
            Raw starlist-set data.

        Returns
        -------
        dict
            ``data`` without its ``star_lists``.
        """
        del data["star_lists"]
        return data

    broken = older_generation._replace(func=_broken_migration)
    mocker.patch.dict(_MIGRATIONS, {OLDER_GENERATION: broken})

    with pytest.warns(SchemaMigrationWarning):
        with pytest.raises(MigrationResultError) as excinfo:
            StarListSet.model_validate(older_data())

    assert not isinstance(excinfo.value, ValueError)
    assert isinstance(excinfo.value.__cause__, ValidationError)


@pytest.mark.usefixtures("older_generation")
def test_data_a_migration_refuses_is_a_validation_error_through_the_model():
    # A migration raises ValueError, naming the field, for data the current
    # schema cannot hold. upgrade() lets it through; through the model it
    # reads as a problem with the file, a ValidationError, not as a bug in
    # the package.
    data = older_data()
    data["star_lists"][0]["notes"] = ["cannot be upgraded"]

    with pytest.raises(ValueError, match=re.escape("star_lists[0].notes")):
        upgrade(data)
    with pytest.raises(ValidationError, match=re.escape("star_lists[0].notes")):
        StarListSet.model_validate(data)


class _Mapping(Mapping):
    """
    A minimal mapping that is not a dict, as code calling the model might pass.

    Unlike ``MappingProxyType`` it can be deep-copied, so `upgrade` accepts it
    when called directly.

    Parameters
    ----------
    data : dict
        The items to expose.
    """

    def __init__(self, data):
        self._data = dict(data)

    def __getitem__(self, key):
        """
        Look up a key.

        Parameters
        ----------
        key : str
            The key.

        Returns
        -------
        object
            Its value.
        """
        return self._data[key]

    def __iter__(self):
        """
        Iterate over the keys.

        Returns
        -------
        iterator
            The keys.
        """
        return iter(self._data)

    def __len__(self):
        """
        Count the keys.

        Returns
        -------
        int
            The number of keys.
        """
        return len(self._data)


class _IterableFloat(float):
    """A float that is also iterable, as a scalar from some library might be."""

    def __iter__(self):
        """
        Iterate over nothing.

        Returns
        -------
        iterator
            An empty iterator.
        """
        return iter(())


def _unreadable():
    """
    Build a generator that fails if anything reads it.

    Returns
    -------
    generator
        A generator whose first ``next`` raises ``AssertionError``.
    """
    raise AssertionError("a value that must not be read was read")
    yield  # makes this a generator; never reached


def _closed_file():
    """
    Build a closed text file, which raises ``ValueError`` if iterated.

    Returns
    -------
    io.StringIO
        A closed ``StringIO``.
    """
    closed = io.StringIO("notes")
    closed.close()
    return closed


def _self_referential():
    """
    Build a list that holds itself as its second item.

    Returns
    -------
    list
        ``["a", <the list itself>]``.
    """
    looped = ["a"]
    looped.append(looped)
    return looped


def _older_python_data(shape):
    """
    Build an older star list set as code might, in a shape JSON cannot give.

    Parameters
    ----------
    shape : str
        ``"instances"`` for instances of the frozen ``OlderStarList``,
        ``"tuple"`` for a tuple of star lists, ``"deque"`` and ``"ndarray"``
        for those containers of star lists, ``"mapping"`` for star lists that
        are mappings but not dicts, ``"generator"`` for star items given as a
        generator inside a deque of star lists, ``"enum"`` for an enum member
        as ``filter``, or ``"iterable float"`` for a float that defines
        ``__iter__`` as ``exposure``.

    Returns
    -------
    dict
        `older_data`, with its star lists in that shape.
    """
    data = older_data()
    star_lists = data["star_lists"]
    if shape == "instances":
        data["star_lists"] = [OlderStarList.model_validate(item) for item in star_lists]
    elif shape == "tuple":
        data["star_lists"] = tuple(star_lists)
    elif shape == "deque":
        data["star_lists"] = deque(star_lists)
    elif shape == "ndarray":
        data["star_lists"] = np.array(star_lists, dtype=object)
    elif shape == "mapping":
        data["star_lists"] = [_Mapping(item) for item in star_lists]
    elif shape == "generator":
        for star_list in star_lists:
            star_list["staritems"] = (item for item in star_list["staritems"])
        data["star_lists"] = deque(star_lists)
    elif shape == "enum":
        for star_list in star_lists:
            star_list["filter"] = AAVSOFilters(star_list["filter"])
    elif shape == "iterable float":
        for star_list in star_lists:
            star_list["exposure"] = _IterableFloat(star_list["exposure"])
    return data


def _assert_plain(value):
    """
    Check that a value is made only of the types JSON text parses into.

    Parameters
    ----------
    value : object
        The value to check, recursively.
    """
    if type(value) is dict:
        for key, item in value.items():
            assert type(key) is str, f"key {key!r} is a {type(key).__name__}"
            _assert_plain(item)
    elif type(value) is list:
        for item in value:
            _assert_plain(item)
    else:
        assert type(value) in (str, int, float, bool, type(None)), (
            f"{value!r} is a {type(value).__name__}"
        )


def _record_arguments(mocker, step):
    """
    Make a registered migration record the argument it receives.

    Parameters
    ----------
    mocker : pytest_mock.MockerFixture
        Undoes the change after the test.
    step : aavso_starlist_schema._upgrade._Migration
        The registered step of the made-up older generation.

    Returns
    -------
    list
        A deep copy of each argument the migration received, filled in as
        it runs.
    """
    seen = []

    def _record_then_migrate(data):
        """
        Record the argument, then run the real migration on it.

        Parameters
        ----------
        data : dict
            Raw starlist-set data.

        Returns
        -------
        dict
            The result of the real migration.
        """
        seen.append(copy.deepcopy(data))
        return step.func(data)

    mocker.patch.dict(
        _MIGRATIONS, {OLDER_GENERATION: step._replace(func=_record_then_migrate)}
    )
    return seen


@pytest.mark.parametrize(
    "shape",
    ["instances", "tuple", "deque", "ndarray", "mapping", "generator", "enum", "iterable float"],
)
def test_migration_reached_through_the_model_sees_only_plain_data(
    shape, older_generation, mocker
):
    # Data the frozen model accepts in a shape JSON cannot give (model
    # instances, list-like containers, a one-shot generator, other mappings,
    # enum members, a float that can be iterated) is converted to plain data
    # before migrating, so the migration sees what JSON text would give and
    # the file upgrades like the same file read from JSON, instead of being
    # rejected by the current model as a migration bug.
    seen = _record_arguments(mocker, older_generation)

    with pytest.warns(SchemaMigrationWarning):
        result = StarListSet.model_validate(_older_python_data(shape))

    (argument,) = seen
    _assert_plain(argument)
    assert argument == older_data()
    assert result == StarListSet.model_validate(current_data())


def test_upgrade_called_directly_passes_values_through_unconverted(mocker):
    # upgrade() itself is a pure dict transform: it copies the data but does
    # not convert what is inside, so a migration called that way may see
    # tuples, other mappings, model instances and enum members.
    seen = []

    def _record_argument(data):
        """
        Record the argument a stand-in migration receives.

        Parameters
        ----------
        data : dict
            Raw starlist-set data.

        Returns
        -------
        dict
            ``data`` unchanged.
        """
        seen.append(dict(data))
        return data

    step = _Migration(OlderStarListSet, SCHEMA_VERSION, _record_argument, "recorded")
    mocker.patch.dict(_MIGRATIONS, {OLDER_GENERATION: step})
    mocker.patch(
        "aavso_starlist_schema._upgrade._RELEASED_VERSIONS", (OLDER_VERSION, SCHEMA_VERSION)
    )
    star_list = _older_python_data("instances")["star_lists"][0]
    data = {
        "schema_version": OLDER_VERSION,
        "star_lists": (star_list, _Mapping({"a": 1})),
        "filter": AAVSOFilters(star_list.filter),
    }

    with pytest.warns(SchemaMigrationWarning):
        upgrade(data)

    (received,) = seen
    assert type(received["star_lists"]) is tuple
    assert type(received["star_lists"][0]) is OlderStarList
    assert type(received["star_lists"][1]) is _Mapping
    assert type(received["filter"]) is AAVSOFilters


def test_keys_the_frozen_model_ignores_do_not_reach_the_migration(
    older_generation, mocker
):
    # A key the frozen model of the file's generation does not define is
    # dropped at every level before anything reads its value: that model
    # ignores it, no schema validated it, so no migration may use it, and
    # reading it could only fail (a closed file) or never finish (an endless
    # generator). Each value here fails if read.
    seen = _record_arguments(mocker, older_generation)
    data = older_data()
    data["pipeline"] = _unreadable()
    data["star_lists"][0]["instrument_notes"] = _closed_file()
    data["star_lists"][0]["staritems"][0]["flag"] = _unreadable()

    with pytest.warns(SchemaMigrationWarning):
        result = StarListSet.model_validate(data)

    assert seen == [older_data()]
    assert result == StarListSet.model_validate(current_data())


@pytest.mark.usefixtures("older_generation")
def test_older_file_with_a_datetime_in_a_string_field_is_rejected():
    # The data is validated against the frozen model as given, not as a
    # converted copy in which a datetime has already become a string, so a
    # datetime as obs_time is refused there as not a string.
    data = older_data()
    data["star_lists"][0]["obs_time"] = datetime.datetime(2021, 6, 15, 3, 45)

    with pytest.raises(ValidationError) as excinfo:
        StarListSet.model_validate(data)

    error = excinfo.value.errors()[0]
    assert error["type"] == "string_type"
    assert error["loc"] == ("star_lists", 0, "obs_time")


@pytest.mark.usefixtures("older_generation")
@pytest.mark.parametrize("make_value", [_unreadable, _closed_file], ids=["generator", "closed"])
def test_wrong_value_under_a_scalar_field_is_reported_where_it_is(make_value):
    # A value under a scalar field is validated as given, not read first, so
    # a closed file or a generator as observer is reported by pydantic as
    # not a string at its own location, rather than iterated.
    data = older_data()
    data["star_lists"][0]["observer"] = make_value()

    with pytest.raises(ValidationError) as excinfo:
        StarListSet.model_validate(data)

    error = excinfo.value.errors()[0]
    assert error["type"] == "string_type"
    assert error["loc"] == ("star_lists", 0, "observer")


@pytest.mark.usefixtures("older_generation")
@pytest.mark.parametrize(
    "make_item", [_unreadable, _closed_file, _self_referential],
    ids=["generator", "closed", "self-referential"],
)
def test_wrong_item_of_a_list_of_strings_is_reported_at_its_index(make_item):
    # A list of plain values, here the notes of the made-up generation, is
    # read one level only, so an item that is not a string (a generator, a
    # closed file, the list itself) is reported by pydantic as string_type
    # at its index and is never iterated.
    data = older_data()
    item = make_item()
    data["star_lists"][0]["notes"] = item if isinstance(item, list) else ["ok", item]

    with pytest.raises(ValidationError) as excinfo:
        StarListSet.model_validate(data)

    error = excinfo.value.errors()[0]
    assert error["type"] == "string_type"
    assert error["loc"] == ("star_lists", 0, "notes", 1)


@pytest.mark.usefixtures("older_generation")
def test_changed_frozen_instance_of_the_files_generation_is_validated():
    # Pydantic models do not revalidate their own instances, so a frozen
    # star list changed after it was built is read as its fields and
    # validated like a dict: an int as observer is reported as string_type
    # at the field, not accepted and then reported as a package bug
    # (MigrationResultError) when the current model refuses it.
    data = _older_python_data("instances")
    data["star_lists"][0].observer = 12345

    with pytest.raises(ValidationError) as excinfo:
        StarListSet.model_validate(data)

    error = excinfo.value.errors()[0]
    assert error["type"] == "string_type"
    assert error["loc"] == ("star_lists", 0, "observer")


@pytest.mark.usefixtures("older_generation")
def test_frozen_instance_upgrades_with_the_fields_a_dict_would_set():
    # A frozen star list built without its optional fields upgrades with the
    # same fields set as the same data given as a dict: the defaults the
    # frozen model filled in are not read as values the file holds.
    data = older_data()
    optional = {"bias", "absolute_focus", "stack"}
    for name in optional:
        del data["star_lists"][0][name]
    instance = OlderStarList.model_validate(data["star_lists"][0])

    with pytest.warns(SchemaMigrationWarning):
        from_dict = StarListSet.model_validate(data)
    with pytest.warns(SchemaMigrationWarning):
        from_instance = StarListSet.model_validate({**data, "star_lists": [instance]})

    fields_set = from_instance.star_lists[0].model_fields_set
    assert fields_set == from_dict.star_lists[0].model_fields_set
    assert not fields_set & optional


class _Inner(BaseModel):
    """
    A throwaway nested model for the pruning test, ignoring extra keys.
    """
    value: int


class _InnerForbidding(BaseModel):
    """
    A throwaway nested model for the pruning test, forbidding extra keys.
    """
    model_config = ConfigDict(extra="forbid")
    value: int


class _OuterForbidding(BaseModel):
    """
    A throwaway model that forbids extra keys, as a frozen 1.0.0 model would.
    """
    model_config = ConfigDict(extra="forbid")
    items: list[_InnerForbidding]


class _OuterIgnoring(BaseModel):
    """
    A throwaway model that ignores extra keys.
    """
    items: list[_Inner] | None = None


def test_pruning_keeps_unknown_keys_for_a_model_that_forbids_them():
    # A frozen model that forbids extra keys (as a frozen copy of the 1.0.0
    # models would) must see them to reject them, so the pruning keeps them,
    # unread, at every level that forbids them, and validation then rejects
    # them where they are; a model that ignores them gets them dropped,
    # unread. Each level follows its own model's config, and a list of
    # models given as a generator is read into a list.
    unread_outer, unread_inner = _unreadable(), _unreadable()
    data = {"items": (item for item in [{"value": 1, "xi": unread_inner}]),
            "extra": unread_outer}
    kept = _prune_and_materialize(data, _OuterForbidding)
    assert list(kept) == ["items", "extra"]
    assert kept["extra"] is unread_outer
    assert kept["items"] == [{"value": 1, "xi": unread_inner}]
    assert kept["items"][0]["xi"] is unread_inner

    with pytest.raises(ValidationError) as excinfo:
        _OuterForbidding.model_validate(kept)
    errors = {error["loc"]: error["type"] for error in excinfo.value.errors()}
    assert errors == {("items", 0, "xi"): "extra_forbidden", ("extra",): "extra_forbidden"}

    data = {"items": (item for item in [{"value": 1, "extra": _unreadable()}]),
            "extra": _unreadable()}
    assert _prune_and_materialize(data, _OuterIgnoring) == {"items": [{"value": 1}]}


class _BareList(BaseModel):
    """
    A throwaway model with a list field annotated as bare ``typing.List``.
    """
    names: List  # noqa: UP006 -- the bare typing.List is what is tested


def test_pruning_reads_a_bare_typing_list_field():
    # A field annotated as bare typing.List has no item type; the pruning
    # reads a generator under it into a list like any other list field.
    kept = _prune_and_materialize({"names": (name for name in ["a", "b"])}, _BareList)
    assert kept == {"names": ["a", "b"]}


def test_made_up_migration_drops_the_notes():
    # The made-up migration the tests above rely on does what they assume:
    # applied to the made-up older data and restamped, it gives the current
    # data.
    result = drop_notes(older_data())
    result["schema_version"] = SCHEMA_VERSION

    assert result == current_data()
