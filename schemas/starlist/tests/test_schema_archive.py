"""
Every schema version is archived unchanged under
``src/aavso_starlist_schema/data/v<version>/``; that directory is the record of what each version looked like. The current reference
files must match the archive for ``SCHEMA_VERSION``, so changing the schema
without bumping the version fails here. CI separately rejects a pull request
that modifies or deletes an archived file.

The frozen models of earlier generations are held to the same archive, so a
frozen model cannot change either. There is none yet: versions before 1.0.0
were removed, and the first frozen module comes with the first breaking
change after 1.0.0.
"""

import importlib
import json
import re
from pathlib import Path

import pytest

import aavso_starlist_schema
from aavso_starlist_schema import (
    DATA_DIR,
    SCHEMA_VERSION,
    StarListSet,
)
from aavso_starlist_schema._upgrade import (
    _MIGRATIONS,
    _RELEASED_VERSIONS,
    _generation,
    _parse_semver,
)

REFERENCE_FILES = ("schema_definition.json", "schema_definition.md")


def archived_versions():
    """
    Find every archived schema version under ``DATA_DIR``.

    Returns
    -------
    list of tuple
        ``(version, directory)`` pairs, where ``version`` is a tuple of ints
        parsed from the ``v<version>/`` directory name. Sorted oldest
        first, so the last entry is the newest archive.
    """
    found = []
    for directory in DATA_DIR.glob("v*"):
        if directory.is_dir():
            version = _parse_semver(directory.name[1:])
            assert version is not None, f"{DATA_DIR.name}/{directory.name} is not named v<X.Y.Z>"
            found.append((version, directory))
    return sorted(found)


@pytest.mark.parametrize("name", REFERENCE_FILES)
def test_current_schema_matches_its_archive(name):
    # The generated reference file must be identical to the archived copy for
    # SCHEMA_VERSION, so a schema change without a version bump fails here.
    archived = DATA_DIR / f"v{SCHEMA_VERSION}" / name
    assert archived.is_file(), (
        f"No archive for schema version {SCHEMA_VERSION}; run `uv run poe archive`."
    )
    assert (DATA_DIR / name).read_text() == archived.read_text(), (
        f"The reference {name} differs from the archived {SCHEMA_VERSION} schema. If the "
        "schema changed, bump SCHEMA_VERSION, then run `uv run poe generate` "
        "and `uv run poe archive`."
    )


def test_archives_are_complete_and_state_their_version():
    # Every archive directory holds both reference files, and the JSON's version
    # key matches the directory name.
    for _, directory in archived_versions():
        for name in REFERENCE_FILES:
            assert (directory / name).is_file(), f"{directory.name} is missing {name}"
        schema = json.loads((directory / "schema_definition.json").read_text())
        assert schema["version"] == directory.name[1:]


def test_current_version_is_the_newest_archived():
    # Guards against lowering SCHEMA_VERSION, or forgetting to bump it past an
    # archive that already exists.
    newest, _ = max(archived_versions())
    assert newest == _parse_semver(SCHEMA_VERSION)


def _generation_archive(generation):
    """
    Find the archived JSON schema that a generation's frozen model must match.

    Parameters
    ----------
    generation : str
        The generation of a frozen model, such as ``"1"``, which may still
        be the current one.

    Returns
    -------
    pathlib.Path
        The file from the newest ``v<version>/`` under ``DATA_DIR`` whose
        version is in ``generation``.
    """
    in_generation = [
        (version, directory)
        for version, directory in archived_versions()
        if _generation(directory.name[1:]) == generation
    ]
    assert in_generation, f"no v<version>/ archive in generation {generation!r}"
    _, directory = max(in_generation)
    return directory / "schema_definition.json"


# A frozen module is named for its generation: _aavso_starlist_v1 for 1.
FROZEN_PREFIX = "_aavso_starlist_v"


def _frozen_module_name(generation):
    """
    Name the module that holds the frozen models of a generation.

    Parameters
    ----------
    generation : str
        A generation such as ``"1"``.

    Returns
    -------
    str
        The module's full name, e.g.
        ``"aavso_starlist_schema._aavso_starlist_v1"`` for ``"1"``.
    """
    return f"aavso_starlist_schema.{FROZEN_PREFIX}{generation}"


def frozen_generations():
    """
    Find the frozen model modules in the ``aavso_starlist_schema`` package.

    This looks at the files, not at ``_MIGRATIONS``, so a frozen module is
    checked as soon as it exists, before its migration is registered.

    Returns
    -------
    list of str
        The generation of each ``_aavso_starlist_v*.py`` module, sorted.
        Empty until the first breaking change after 1.0.0.
    """
    package_dir = Path(aavso_starlist_schema.__file__).parent
    generations = []
    for path in package_dir.glob(FROZEN_PREFIX + "*.py"):
        generation = path.stem.removeprefix(FROZEN_PREFIX)
        assert re.fullmatch(r"[1-9]\d*", generation), (
            f"{path.name} is not named for a generation, like {FROZEN_PREFIX}1.py"
        )
        generations.append(generation)
    return sorted(generations)


@pytest.mark.parametrize("generation", frozen_generations())
def test_frozen_model_matches_its_archive(generation):
    # While there is no frozen module this has no cases, and pytest reports
    # it as skipped; it starts to run with the first frozen module.
    # The frozen model of a generation must generate exactly the newest
    # archived schema of that generation. This is what keeps a frozen model
    # frozen: any edit to it, or to code it shares with the live models, fails
    # here. Frozen modules are found by file name, so a new copy is checked
    # while its generation is still the current one, before the version bump.
    frozen = importlib.import_module(_frozen_module_name(generation)).StarListSet
    generated = json.dumps(frozen.model_json_schema(), indent=2)

    assert generated == _generation_archive(generation).read_text()


@pytest.mark.parametrize("generation", _MIGRATIONS)
def test_migration_validates_with_its_frozen_model(generation):
    # While no migration is registered this has no cases, and pytest reports
    # it as skipped; it starts to run with the first migration.
    # Each migration validates a file against the frozen StarListSet of the
    # generation it starts from, so that model is the one checked against the
    # archive above. A frozen module that is not registered yet is fine.
    module = importlib.import_module(_frozen_module_name(generation))

    assert _MIGRATIONS[generation].model is module.StarListSet


def test_released_versions_match_the_archives():
    # The reader takes its list of released versions from a constant rather
    # than the filesystem, so the constant must name exactly the archived
    # versions, oldest first.
    archived = [directory.name[1:] for _, directory in archived_versions()]

    assert list(_RELEASED_VERSIONS) == archived, (
        "_RELEASED_VERSIONS in aavso_starlist_schema/_upgrade.py must list exactly the "
        f"versions archived under {DATA_DIR.name}/, oldest first."
    )


@pytest.mark.parametrize(
    "directory",
    [
        directory
        for _, directory in archived_versions()
        if _generation(directory.name[1:]) == _generation(SCHEMA_VERSION)
    ],
    ids=lambda directory: directory.name,
)
def test_archived_version_of_current_generation_is_read_as_current(directory):
    # Every released version of the current generation is read without
    # migration, so without a warning (pytest treats an unexpected
    # SchemaMigrationWarning as an error), and the object states the current
    # version, so a file written from it is labelled with the schema it
    # conforms to.
    star_list_set = StarListSet.model_validate(
        {"schema_version": directory.name[1:], "star_lists": []}
    )

    assert star_list_set.schema_version == SCHEMA_VERSION
