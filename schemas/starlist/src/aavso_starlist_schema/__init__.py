"""JSON-schema definition and generators for AAVSO smart-telescope starlists.

This package defines the pydantic models that describe an AAVSO Smart
Telescope starlist (``StarItem``, ``StarList``, ``StarListSet``), helpers to emit
the schema as JSON or as a markdown table, and a Fire-based command-line entry
point.

Everything meant for use from outside is imported from the package itself, as
in ``from aavso_starlist_schema import StarListSet``. The code is in three
modules, which are not themselves part of the interface:

- ``_models``: the models.
- ``_upgrade``: the schema version, and upgrading older data to it.
- ``_files``: validating files, writing the schema files, the command line.
"""

from ._files import (
    cli,
    generate_star_list_set_schema,
    generate_starlist_schema,
    validate_as_written,
    validate_file,
    write_schema,
)
from ._models import AAVSOFilters, StarItem, StarList, StarListSet
from ._upgrade import (
    DATA_DIR,
    SCHEMA_VERSION,
    MigrationResultError,
    NewerSchemaVersionError,
    SchemaMigrationWarning,
    SchemaVersionError,
    UnsupportedSchemaVersionError,
    upgrade,
)

try:
    from ._version import __version__  # written by hatch-vcs when the package is built
except ImportError:  # pragma: no cover - source tree without the generated file
    __version__ = "0.0.0"

__all__ = [
    "AAVSOFilters",
    "StarItem",
    "StarList",
    "StarListSet",
    "generate_starlist_schema",
    "generate_star_list_set_schema",
    "write_schema",
    "cli",
    "DATA_DIR",
    "SCHEMA_VERSION",
    "upgrade",
    "validate_as_written",
    "validate_file",
    "SchemaVersionError",
    "NewerSchemaVersionError",
    "UnsupportedSchemaVersionError",
    "MigrationResultError",
    "SchemaMigrationWarning",
]
