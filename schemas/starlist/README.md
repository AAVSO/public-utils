# AAVSO Starlist Schema

## Version note

Version 1.0.0 of the schema will be released shortly. It will be a breaking change from the current schema ([details here](https://github.com/AAVSO/public-utils/pull/21)). We recommend waiting until 1.0 is released before using the schema in production code.

## Schema description for humans
There is a [human-readable description of the schema](https://github.com/AAVSO/public-utils/blob/main/schemas/starlist/src/aavso_starlist_schema/data/schema_definition.md) available. In brief, a star file contains a single StarListSet, corresponding to one or more images, which contains one or more `StarList`s. Each StarList contains one or more `StarItem`s, which describe the stars in the image, along with metadata about the image and star list.

## Schema description for computers
The JSON schemas that can be used to validate starlists in a number of programming languages are in the [schema definition folder](https://github.com/AAVSO/public-utils/tree/main/schemas/starlist/src/aavso_starlist_schema/data). Each released version from 1.0.0 on is archived in its own `v<version>/` folder (for example `v1.0.0/schema_definition.json`); the current version is the one in the highest-numbered folder, and a duplicate of it is also at the top of the folder, called [`schema_definition.json`](https://github.com/AAVSO/public-utils/blob/main/schemas/starlist/src/aavso_starlist_schema/data/schema_definition.json).

## Schema tools for Python

### Installation

The package is not on PyPI; install it from this repository:

```bash
pip install "aavso-starlist-schema @ git+https://github.com/AAVSO/public-utils.git#subdirectory=schemas/starlist"
```

### Files written before schema 1.0.0

This package reads schema 1.0.0 and later. A file written before 1.0.0 (one
that states a version below 1.0.0, or a package version such as
`0.1.dev66+g6f57c4d02`) is refused with `UnsupportedSchemaVersionError`. A
file with no `schema_version` at all is refused with the usual pydantic
`ValidationError` for a missing field.

The last revision of this package that read those files, and upgraded them to
1.0.0, is tagged `starlist-last-pre-1.0` (commit `78179ca`). To read or
upgrade one, install that revision:

```bash
pip install "aavso-starlist-schema @ git+https://github.com/AAVSO/public-utils.git@starlist-last-pre-1.0#subdirectory=schemas/starlist"
```

The schema files of those versions are under `aavso_starlist_schema_data/` at
that commit too.

### Usage

#### From Python: Generate the schema

```python
from aavso_starlist_schema import generate_star_list_set_schema, generate_starlist_schema

# Schema for a StarListSet (the file manufacturers submit; this is what the
# reference file under src/aavso_starlist_schema/data/ and the command-line tool produce)
print(generate_star_list_set_schema())

# Schema for a single StarList
print(generate_starlist_schema())

# Save the schema to a file
with open("starlist_schema.json", "w") as f:
    f.write(generate_star_list_set_schema())
```

#### From python: Generate a markdown table describing the schema

```python
from aavso_starlist_schema import StarList, StarListSet

print(StarListSet.markdown_table())
print(StarList.markdown_table())
```

#### From python: Check that a starlist file is valid

```python
from aavso_starlist_schema import validate_file

# Validate the file and upgrade it to the current schema version if it is
# from an older generation (with a SchemaMigrationWarning); returns a
# StarListSet
star_list_set = validate_file("starlists.json")

# Validate the file against the schema of its own generation, without
# upgrading it; returns that generation's model, no warning (a file from an
# older release of the current generation is read as the current version).
# Only that generation's limits apply; see "Reading starlist files".
as_written = validate_file("starlists.json", as_written=True)
```

An invalid file raises the pydantic `ValidationError`, which names the field;
see [Reading starlist files](#reading-starlist-files) for the version errors.

#### From the command line

A console script is installed with the package:

```bash
# Validate a starlist file: prints "<file>: valid (schema version <version>)",
# plus a line describing the upgrade if the file is from an older version, and
# exits with status 0; for an invalid file prints the reason to stderr and
# exits with status 1
aavso-starlist-schema validate <file>

# Validate against the schema version the file states, without upgrading it;
# a file from an older release of the current generation is read as the
# current version; only the limits of its generation apply, so an older file
# may pass that the current schema would refuse
aavso-starlist-schema validate <file> --as-written

# Write the JSON schema to <path> with its suffix replaced by .json
aavso-starlist-schema write-schema <path>

# Write a markdown table to <path> with its suffix replaced by .md
aavso-starlist-schema write-schema <path> --markdown
```

`validate` only reads its file, which is used exactly as given (no suffix is
added). `write-schema` refuses to overwrite a file that already exists unless
`--force` is given, so neither command can damage a starlist file by mistake.
Run `aavso-starlist-schema --help` for the details.

### Reference schema files

The reference schema files under `src/aavso_starlist_schema/data/` are **autogenerated** and should not be
edited by hand. Regenerate them after changing the schema:

```bash
uv run poe generate
```

The pre-commit hook described under Development does this automatically.

### Schema versioning

The schema has its own hand-maintained semantic version, `SCHEMA_VERSION` in
`src/aavso_starlist_schema/_upgrade.py`. It is deliberately **independent of the package
version** (which comes from git tags): the schema version identifies the
contract that starlist files are written against, so it only changes when the
schema itself changes.

`schema_version` is a required field of a starlist file (`StarListSet`). There
is no default: code that builds a `StarListSet` passes
`schema_version=SCHEMA_VERSION` explicitly (data without one is refused with
the usual pydantic `ValidationError` for a missing field). The generated
`schema_definition.json` also states its own version in a top-level
`version` key.

#### Version policy

| Change | Version bump |
| --- | --- |
| Description, a unit written another way with the same meaning, or other annotation only | patch |
| New optional field | minor |
| New required field, removal, changed meaning | major |

A *generation* is a set of versions that need no migration between them: a
reader reads any released version of its own generation up to its own version,
and refuses newer ones. The generations are `1` for 1.y.z (the current one),
then `2` for 2.y.z and so on. Crossing a generation boundary requires a
migration. Versions before 1.0.0 are not read; see
[Files written before schema 1.0.0](#files-written-before-schema-100).

The models forbid keys they do not define (`additionalProperties:
false` in the schema), reject infinity and NaN in every float field,
require `stack` to be 1 or more or `null`, and cap the length of each string
field and the number of star items (see `schema_definition.json` for the
limits).

The models also require `observer` to be an AAVSO observer code of
2 to 7 uppercase letters; refuse a boolean, a string or bytes (such as `true`
or `"1000"`) in every numeric field, as JSON Schema's `number` and `integer`
types do; require `obs_time` to be a date and time of the ISO 8601 form
`YYYY-MM-DDTHH:MM:SS`, with an optional fraction of up to 6 digits and an
optional `Z` or `+00:00` (a space may replace the `T`; the time is UTC with
or without the `Z` or `+00:00`; any other offset, such as `+05:30` or
`-00:00`, a lowercase `t` or `z`, a date alone, the basic or week-date forms,
month 13 and hour 24 are refused), checked by a
`pattern` the JSON schema states too; cap
`tel_manufac` and `tel_model` at 31 characters; put an upper bound on
`width`, `height` and `stack` (32767), `adc_depth` (64),
`largest_usable_adu_value` (2147483647) and each star's `x` and `y` (32767,
the largest `width` and `height`); allow at most 1000 star lists
in a file and 100 `photometry_software` entries in a star list; require
`exposure`, `egain`, `largest_usable_adu_value` and each star's `count_err`
to be greater than 0; limit `site_elev` to -500 to 9000 meters; require
`tel_manufac` and `tel_model` to be non-empty; and accept only `ICRS` as
`refframe`, the frame `ra` and `dec` are in. `site_lat` is positive north and
`site_lon` positive east.

The models add no rule to those in `schema_definition.json`, and JSON
Schema cannot state every rule. Software that receives star lists must
check these two itself:

- A star must lie within its image. Pixel coordinates have 0 at the center
  of the first pixel and may not be negative, so `x` is from 0 to its star
  list's `width` minus 0.5 and `y` from 0 to its `height` minus 0.5. The
  schema and the models check only that each is at most 32767.
- The date in `obs_time` must exist. The pattern checks the form only, so
  a day that does not exist in its month, such as February 30, and year
  0000, which Python's `datetime` cannot hold, pass both the schema and
  the models.

The patterns for `obs_time`, `observer`, `refframe` and `schema_version`
are ECMA-262 regular expressions, as JSON Schema specifies, in which `$`
matches only at the very end of the value. A validator whose regular
expressions let `$` also match before a final newline, such as one built
on Python's `re`, accepts one trailing newline (`"MMU\n"`) in these
fields; the models refuse it, as the schema does.

Every generation that is left behind keeps a *frozen* copy of its models
in its own module in the package folder (`_aavso_starlist_v1.py` for generation 1, once there is a
2.0.0), so that an old file can still be validated against the schema it was
written for. There is no frozen module yet: 1.0.0 is the oldest version this
package reads.
The live models in `src/aavso_starlist_schema/_models.py` are always the current generation.

Every schema version from 1.0.0 on is archived unchanged in a `v<version>/`
folder under `src/aavso_starlist_schema/data/` (for example `v1.0.0/`). The
`schema_definition.*` files directly under it are always the current schema; the archive is the record of what each version looked like. The tests
require the current files to match the archive for `SCHEMA_VERSION`, so a
schema change without a version bump fails `pytest`, and CI rejects a pull
request that modifies or deletes an archived file. The tests also require each
frozen model to generate exactly the newest archived schema of its generation,
which is what keeps it frozen.

#### Changing the schema

First decide, from the policy above, whether the change starts a new
generation. A breaking change is a major bump (1.y.z → 2.0.0) and starts a
new generation, while a new optional field is a minor bump (1.0.0 → 1.1.0)
and stays in the same one, so a major bump always means a migration is
needed.

The steps are listed in the order they are done. The ones marked *new
generation only* are for a breaking change (1 → 2). Any other change (a minor
or patch bump) skips them: it only changes the models, bumps the version,
generates, archives and runs the tests.

No breaking change has been made since 1.0.0, so the package holds no frozen
module, no migration and no sample files yet. The ones for the versions
before 1.0.0 can be seen at the tag `starlist-last-pre-1.0`, the last commit
that had them.

1. *New generation only.* Before touching the live models, make a frozen copy
   of the models of the generation being left, in a new module named for it
   in `src/aavso_starlist_schema/`, e.g. `_aavso_starlist_v1.py`, made when leaving generation 1. Copy
   `AAVSOFilters`, `StarItem`, `StarList` and `StarListSet` with their fields
   only: no mixins, no methods, no validators that upgrade. Replace anything
   computed from `SCHEMA_VERSION` (the `version` key and the `schema_version`
   examples and pattern) with the literal value. The module must not import
   from the rest of `aavso_starlist_schema`. Check the copy straight away with
   `uv run pytest -k test_frozen_model_matches_its_archive`: the test finds
   every `_aavso_starlist_v*.py` module by its name, registered or not, and
   passes once the copy generates the same schema as the newest archive of its
   generation, which before the version bump is the current schema.
2. Change the live models in `src/aavso_starlist_schema/_models.py`. In
   `src/aavso_starlist_schema/_upgrade.py`, bump `SCHEMA_VERSION` following
   the policy above and add the new version to `_RELEASED_VERSIONS` just
   below it.
3. Run `uv run poe generate` to regenerate the reference schema files.
4. Run `uv run poe archive` to copy them to their `v<SCHEMA_VERSION>/` archive.
5. *New generation only.* Write a migration function from the old generation
   to the new one, and register it in `_MIGRATIONS` in
   `src/aavso_starlist_schema/_upgrade.py` together with the frozen `StarListSet`.
   A migration fills in what the new generation requires, repairs values
   that have an honest reading in it, and raises `ValueError`, naming the
   field, for a file it cannot repair. A migration is never edited once
   released. It
   takes a dict and returns the migrated dict; `upgrade()` stamps the target
   version on the result. It is given a deep copy, so it may modify its
   argument in place. Through `model_validate_json`, `model_validate` and the
   constructor, the dict holds only plain JSON data (dicts, lists, strings,
   numbers, booleans and `None`): data built in Python is converted once the
   frozen model has accepted it. The first migration receives only the keys
   that the frozen model of the file's own generation defines, so every value
   it sees was validated, and each later one what the migration before it
   produced. `upgrade()` called directly validates and converts nothing. The
   `_Migration` docstring has the details.
6. *New generation only.* Add a `before.json`/`after.json` pair of sample
   files under
   `tests/data/migrations/<old generation>_to_<new generation>/`, e.g.
   `1_to_2`. `before.json` must be valid for
   the frozen model of the old generation and `after.json` for the new one.
7. Run `uv run pytest`. It treats an unexpected `SchemaMigrationWarning` as an
   error, so a test that reads a file of an older generation must expect the
   warning with `pytest.warns(SchemaMigrationWarning)`; after a breaking bump
   that includes any test written when that generation was current.

A breaking bump without its migration leaves the files of the generation
being left with no path to the current one, so every test that reads such a
file fails with an `UnsupportedSchemaVersionError`. Look first at
`test_migration_chain_reaches_current_generation`, which names the missing
migration. A migration without its sample files fails
`test_each_migration_step_matches_its_before_after_pair`.

#### Reading starlist files

Use the standard pydantic methods. `StarListSet.model_validate_json(text)`,
`StarListSet.model_validate(data)` and the constructor all read data of an
older generation that has a migration. There is none yet, since 1.0.0 is the
oldest version this package reads, so for now every file gets only step 3
below; the first two steps apply once a breaking change leaves generation 1
behind. A file from an older generation goes through three steps:

1. It is validated against the frozen model of its own generation: is this
   file valid for the schema version it states? Keys that frozen model does
   not define are dropped first, at every level, without their values being
   read, if that model ignores them; a model that forbids them, as the 1.0.0
   models do, refuses a file with such a key in step 1. Nothing
   downstream may use a value no schema validated, even under a key a later
   generation defines.
   One-shot iterators such as generators and list-like containers (deques,
   arrays and the like) under list fields are first read, once, into lists;
   under a list of plain values such as `photometry_software` only that one
   level is read, and its items are validated as given. A model instance of
   the file's own generation is read as its fields and validated like a
   dict. Everything else is validated as given.
2. It is converted to plain JSON data (lists are copied, other mappings
   become dicts, model instances dicts of their fields, enum members their
   values; any other value is kept a scalar, even one that is iterable)
   and upgraded to the current schema version with `upgrade()`, as a plain
   dict, one generation at a time. Nothing is validated between migrations.
3. The result is validated against the current model.

A file already in the current generation only gets step 3.

```python
from pathlib import Path

from aavso_starlist_schema import StarListSet

star_list_set = StarListSet.model_validate_json(Path("starlists.json").read_text())
```

`validate_file(path)` is the file-level convenience: it reads and parses the
file and validates it the same way, or, with `as_written=True`, as
`validate_as_written` below does.

The first two steps are also available on their own:

- `validate_as_written(data)` takes the parsed dict and validates it against
  the schema of its own generation, without migrating it to a newer
  generation. It returns the validated model: a `StarListSet` for a current
  file (which states the current version), the frozen model for an older one.
- `upgrade(data)` takes the parsed dict and returns a dict in the current
  generation, stamped with the current version. The result is always a copy; the
  input is not modified. It does not validate, and it passes the values
  inside to the migrations as given, without converting them to plain data.

`validate_as_written` answers only whether a file is valid for the generation
of the version it claims. It does not apply anything a later generation
added. To hold every file to the current schema, read it with
`StarListSet.model_validate` or `validate_file(path)`, which upgrade it.

A file from an older version of the current generation needs no migration; it
is read without a warning, and the object states the current version.

Version handling applies to mappings and JSON input, not to `from_attributes`
validation.

A file from any newer version, even one in the same generation, is refused
with `NewerSchemaVersionError`: this version cannot know what changed, and a
newer version in the same generation (a minor or a patch) may add fields it
would silently drop. The `schema_version` pattern in the generated schema lists exactly
the versions that are read without upgrading.

When a file is upgraded, a `SchemaMigrationWarning` is issued naming the
original version, the new version and what changed. The upgraded object is
derived data; the submitted file remains the record.

A file that is not valid for the schema version it states fails step 1 with the
usual pydantic `ValidationError`; that is a problem with the file. For a file
of the current generation, validation stops at the first bad entry of a list
field, so it reports its first bad star item, star list or software entry
rather than all of them; a file of an older generation is checked against its
frozen model, which reports every bad entry. A file a migration refuses in
step 2, because the new generation cannot hold it, raises the same
`ValidationError`: the migration raises `ValueError` naming the field, and
`upgrade()` called directly raises that `ValueError` itself. The field
is named in the error message, not in pydantic's `loc` (which is empty), and
only the first such problem is reported. Either way it is not a
`MigrationResultError`, since the package is not at fault.

Three errors are specific to versioning. All derive from `SchemaVersionError`,
which is deliberately not a `ValueError`, so pydantic does not wrap them in a
`ValidationError`:

- `NewerSchemaVersionError`: the file was written against a newer schema than
  this version of the package understands. Upgrade the package.
- `UnsupportedSchemaVersionError`: the version cannot be understood, is
  before 1.0.0, was never released (it is not newer than this package's
  version and has no `v<version>/` archive), or there is no migration path
  from it.
- `MigrationResultError`: the file was valid for its own version (step 1) but
  the upgraded data was not valid (step 3). That is a bug in a migration in
  this package, not a problem with the file.

## Development

This project uses [uv](https://docs.astral.sh/uv/) and is versioned from git
tags via `hatch-vcs`. Project tasks are defined with
[poethepoet](https://poethepoet.natn.io/) in `pyproject.toml`. Run these
commands from `schemas/starlist`:

```bash
uv sync --extra dev      # create the environment and lockfile
uv run pytest            # run the tests
uv run poe               # list the available tasks
uv run poe generate      # regenerate the reference schema files
uv run pre-commit install # install the git pre-commit hook (once per clone)
```

The repo-level `.pre-commit-config.yaml` runs `poe generate` whenever the schema
module or the reference files are part of a commit. If that changes a file the
commit is rejected; `git add` the regenerated files and commit again. The hook
needs `uv` on your `PATH`.
