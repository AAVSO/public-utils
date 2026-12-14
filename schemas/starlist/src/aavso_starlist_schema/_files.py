"""Validating starlist files, writing the schema files, and the command line."""

import json
import sys
import warnings
from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError
from pydantic.alias_generators import to_snake

from ._models import StarItem, StarList, StarListSet
from ._upgrade import (
    _MIGRATIONS,
    MigrationResultError,
    NewerSchemaVersionError,
    SchemaMigrationWarning,
    UnsupportedSchemaVersionError,
    _supported_generation,
)


def validate_as_written(data):
    """
    Validate raw starlist-set data against the schema of its own generation.

    Parameters
    ----------
    data : dict
        The starlist set as read from JSON.

    Returns
    -------
    pydantic.BaseModel
        The validated data: a `StarListSet` if the data is in the current
        generation, otherwise an instance of the frozen model of its own
        generation.

    Raises
    ------
    pydantic.ValidationError
        If the data does not match the schema of its own generation, or has
        no ``schema_version``.
    NewerSchemaVersionError
        If the file was written against a newer schema than this reader.
    UnsupportedSchemaVersionError
        If the version is null, cannot be interpreted, is before 1.0.0, was
        never released, or has no migration path.

    Notes
    -----
    This answers "is this file valid for the schema it was written for?"
    without migrating it to a newer generation. A file from an older
    generation is checked against that generation's frozen model and returned
    as that model. A file in the current generation is checked against the
    current model and, like any `StarListSet`, states `SCHEMA_VERSION`, even
    if the file stated an older version of the generation.

    It does not apply anything a later generation added. To hold every file
    to the current schema, read it with ``StarListSet.model_validate`` or
    `validate_file`, which upgrade it.

    While 1.0.0 is the only generation this package reads there is no older
    generation, so the result is always a `StarListSet`.

    Data that is not a JSON object at all (a list, ``null``, a number), or
    that has no ``schema_version``, has no version to read, so it is handed
    to `StarListSet` for the same ``ValidationError`` that the default
    validation raises.
    """
    if not isinstance(data, Mapping) or "schema_version" not in data:
        return StarListSet.model_validate(data)
    generation = _supported_generation(data)
    if generation in _MIGRATIONS:
        return _MIGRATIONS[generation].model.model_validate(data)
    return StarListSet.model_validate(data)


def validate_file(path, as_written=False):
    """
    Validate a starlist file against the schema.

    This is the file-level convenience for a user who does not want to deal
    with pydantic: it reads the file, parses it and validates it the way
    `StarListSet` does, or, with ``as_written``, the way `validate_as_written`
    does.

    Parameters
    ----------
    path : str or pathlib.Path
        The starlist file, JSON text encoded as UTF-8, with or without a
        byte order mark.
    as_written : bool, optional
        If ``True``, validate the file against the schema of the version it
        states, without upgrading it; see `validate_as_written`. That does
        not apply anything a later generation added, so to hold every file
        to the current schema leave this ``False``. Default is ``False``: validate the file
        and upgrade it to the current schema version, as `StarListSet` does.

    Returns
    -------
    pydantic.BaseModel
        By default a `StarListSet` at the current schema version, upgraded if
        the file is from an older generation. With ``as_written=True``, what
        `validate_as_written` returns: a `StarListSet` if the file is in the
        current generation (a file from an older release of the current
        generation is read as the current version), otherwise an instance of
        the frozen model of its own generation, stating the file's own
        version.

    Raises
    ------
    FileNotFoundError
        If there is no file at ``path``.
    json.JSONDecodeError
        If the file is not valid JSON.
    pydantic.ValidationError
        If the file does not match the schema of its own generation, or has
        no ``schema_version``.
    MigrationResultError
        If the file was valid for its own generation but not after being
        upgraded; a bug in a migration, not in the file. Never raised with
        ``as_written=True``.
    NewerSchemaVersionError
        If the file was written against a newer schema than this reader.
    UnsupportedSchemaVersionError
        If the version is null, cannot be interpreted, is before 1.0.0, was
        never released, or has no migration path.

    Warns
    -----
    SchemaMigrationWarning
        If the file was written against an older schema and was upgraded.
        Never with ``as_written=True``.
    """
    # utf-8-sig is UTF-8 that also drops a leading byte order mark, which
    # Windows editors commonly write; RFC 8259 lets a JSON parser ignore it.
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if as_written:
        return validate_as_written(data)
    return StarListSet.model_validate(data)


def generate_starlist_schema():
    """
    Generate the JSON schema for a single `StarList`.

    Returns
    -------
    str
        The schema as indented JSON text.
    """
    return json.dumps(StarList.model_json_schema(), indent=2)


def generate_star_list_set_schema():
    """
    Generate the JSON schema for a `StarListSet`.

    This is the schema of the file manufacturers submit, and what the
    reference files under ``data/`` and the command line tool produce.

    Returns
    -------
    str
        The schema as indented JSON text.
    """
    return json.dumps(StarListSet.model_json_schema(), indent=2)


def _nice_name(name):
    """
    Turn a CamelCase class name into a title-case heading.

    Parameters
    ----------
    name : str
        A class name such as ``StarListSet``.

    Returns
    -------
    str
        Words separated by spaces, each capitalized: ``Star List Set``.
    """
    # Convert the name to snake case
    snake_name = to_snake(name)
    return snake_name.replace("_", " ").title()


def _generate_markdown():
    """
    Generate document with the container class, StarListSet, up at top,
    followed by the individual StarList StarItem classes.

    That reads a little better than the other way around.
    """
    return (
        "# " + _nice_name(StarListSet.__name__) + "\n\n" +
        StarListSet.markdown_table() + 3 * "\n\n" +
        "# " + _nice_name(StarList.__name__) + "\n\n" +
        StarList.markdown_table() + 3 * "\n\n" +
        "# " + _nice_name(StarItem.__name__) + "\n\n" +
        StarItem.markdown_table() +
        # Please please end with a single newline....many editors will add one
        # automatically, so it should be there.
        "\n"
    )


def _report_validation(path, as_written=False):
    """
    Validate a starlist file and report the result on the console.

    This is the ``validate`` command of the ``aavso-starlist-schema`` console
    script. It only reads the file; nothing is written.

    Parameters
    ----------
    path : str
        The starlist file, as given on the command line.
    as_written : bool, optional
        If ``True``, validate the file against the schema of the version it
        states, without upgrading it (see `validate_file`). Only the limits
        of that version's generation apply, so an older file may pass that
        the current schema would refuse.

    Raises
    ------
    SystemExit
        With status 1 if the file is missing, cannot be read (a directory, a
        permission problem), is not UTF-8 text, is not JSON, is not valid for
        its schema version or cannot be upgraded. The reason is written to
        stderr first, so a shell script can rely on the exit status alone.

    Notes
    -----
    On success one line goes to stdout, ``<path>: valid (schema version
    <version>)``, where ``<version>`` is the one the validated model states.
    If the file was upgraded, the `SchemaMigrationWarning` message follows on
    a second line, instead of being issued as a warning.
    """
    # Fire evaluates a command-line value that looks like a Python literal
    # before passing it on, so a file named 123, True or None arrives as an
    # int, a bool or None; make it a str again. (A float-looking name such
    # as 2024.10 is already 2024.1 by then; nothing to do about that here.)
    path = str(path)
    try:
        with warnings.catch_warnings(record=True) as caught:
            # Record the migration warning even where a warnings filter would
            # turn it into an error, for instance under pytest.
            warnings.simplefilter("always", SchemaMigrationWarning)
            model = validate_file(path, as_written=as_written)
    except FileNotFoundError:
        problem = "no such file"
    except OSError as error:
        # A directory, no read permission, and so on.
        problem = f"cannot read the file: {error.strerror}"
    except UnicodeDecodeError as error:
        # A ValueError like JSONDecodeError, but a sibling of it, not a
        # subclass: the file never reached the JSON parser.
        problem = f"not UTF-8 text: {error}"
    except json.JSONDecodeError as error:
        problem = f"not valid JSON: {error}"
    except ValidationError as error:
        problem = str(error)
    except MigrationResultError as error:
        problem = f"upgrading the file gave an invalid result: {error}"
    except NewerSchemaVersionError as error:
        problem = f"newer schema version: {error}"
    except UnsupportedSchemaVersionError as error:
        problem = f"unsupported schema version: {error}"
    else:
        print(f"{path}: valid (schema version {model.schema_version})")
        for warning in caught:
            if issubclass(warning.category, SchemaMigrationWarning):
                print(warning.message)
            else:
                # Not ours to report; let it through as the warning it was.
                warnings.warn_explicit(
                    warning.message, warning.category, warning.filename, warning.lineno
                )
        return

    print(f"{path}: invalid\n{problem}", file=sys.stderr)
    raise SystemExit(1)


def write_schema(filename, markdown=False, force=False):
    """
    Write the `StarListSet` schema to a file.

    This is the ``write-schema`` command of the ``aavso-starlist-schema``
    console script. To check a starlist file use the ``validate`` command
    instead; this command never reads the file it is given.

    Parameters
    ----------
    filename : str
        Output path; its suffix is replaced with ``.json`` or ``.md``.
    markdown : bool, optional
        If ``True``, write the markdown table instead of the JSON schema.
        Default is ``False``.
    force : bool, optional
        If ``True``, overwrite the output file if it already exists. Default
        is ``False``: an existing file is left alone and the command fails.

    Raises
    ------
    SystemExit
        With status 1 if the output file exists (a dangling symlink included)
        and ``force`` is ``False``, or if the file cannot be written: a
        directory at the output path, a missing parent directory, no write
        permission. The reason is written to stderr.
    """
    extension = ".md" if markdown else ".json"
    # Fire evaluates a command-line value that looks like a Python literal
    # before passing it on, so a path named 2024 or True arrives as an int or
    # a bool; make it a str again. (A float-looking name such as 2024.10 is
    # already 2024.1 by then; nothing to do about that here.) Then make sure
    # the path has the right suffix.
    p = Path(str(filename)).with_suffix(extension)

    if markdown:
        content = _generate_markdown()
    else:
        content = generate_star_list_set_schema()

    # Most likely the user meant `validate`, or forgot that the path is the
    # output: never write over a file that is there unless told to. Exclusive
    # creation ("x") leaves that check to the OS, so nothing can appear
    # between a check and the write, and a dangling symlink, which exists()
    # reports as absent, is refused rather than written through.
    #
    # The committed reference files are UTF-8 with LF line endings, and the
    # pre-commit hook regenerates them on any platform: fix both so the
    # output is byte-identical everywhere.
    try:
        with p.open("w" if force else "x", encoding="utf-8", newline="\n") as f:
            f.write(content)
    except FileExistsError:
        problem = "exists; not overwriting it (use --force to replace it)"
    except OSError as error:
        # A directory at the path, a missing parent, no write permission.
        problem = f"cannot write the file: {error.strerror}"
    else:
        return

    print(f"{p}: {problem}", file=sys.stderr)
    raise SystemExit(1)


def cli():
    """
    Run the ``aavso-starlist-schema`` console script.

    The script has two commands, ``validate <file>`` and ``write-schema
    <path>``; the first only reads its file and the second only writes to
    its path, so neither can be mistaken for the other. Argument parsing is
    handled by Fire, which is imported lazily so that importing the module
    does not require it.
    """
    import fire  # lazy import: keep `import aavso_starlist_schema` fire-free

    fire.Fire({"validate": _report_validation, "write-schema": write_schema})
