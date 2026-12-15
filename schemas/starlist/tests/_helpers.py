"""
Helpers shared by the test modules, which import them from here.

They live outside ``conftest.py`` because pytest advises against importing
from it; ``pythonpath = ["tests"]`` in ``pyproject.toml`` makes this module
importable under every import mode.
"""

import copy

from pydantic import BaseModel, ConfigDict

from aavso_starlist_schema import (
    SCHEMA_VERSION,
    StarItem,
    StarList,
)
from aavso_starlist_schema._models import (
    _type_name,
)

# The made-up older generation below stands in for a real one in the tests of
# the upgrade machinery, which has no real older generation to read: versions
# before 1.0.0 were removed, and the next breaking change has not happened.
OLDER_GENERATION = "0.9"
OLDER_VERSION = "0.9.0"
OLDER_SUMMARY = "the notes of every star list were dropped"


class OlderStarItem(StarItem):
    """
    A star item of the made-up older generation.

    The current fields, but, as older schemas did, it ignores keys it does
    not define.
    """
    model_config = ConfigDict(extra="ignore")


class OlderStarList(StarList):
    """
    A star list of the made-up older generation.

    The current fields plus ``notes``, a list of strings the current schema
    does not have; it ignores keys it does not define.
    """
    model_config = ConfigDict(extra="ignore")

    staritems: list[OlderStarItem]
    notes: list[str] = []


class OlderStarListSet(BaseModel):
    """
    The frozen model of the made-up older generation.

    It plays the part of a frozen ``StarListSet`` in an
    ``_aavso_starlist_*.py`` module; it ignores keys it does not define.
    """
    schema_version: str
    star_lists: list[OlderStarList]


def drop_notes(data):
    """
    Migrate data of the made-up older generation to the current schema.

    Parameters
    ----------
    data : dict
        Raw starlist-set data of the made-up generation, as plain JSON data.

    Returns
    -------
    dict
        ``data``, with ``notes`` removed from every star list.

    Raises
    ------
    ValueError
        If a star list's notes include ``"cannot be upgraded"``, standing in
        for data the current schema cannot hold.
    """
    for index, star_list in enumerate(data["star_lists"]):
        if "cannot be upgraded" in star_list.pop("notes", []):
            raise ValueError(f"star_lists[{index}].notes: cannot be upgraded")
    return data


def current_data():
    """
    Build raw data for a star list set at the current version.

    Returns
    -------
    dict
        One star list with one star item, both made of the models' example
        values, as ``json.loads`` would give them. (The examples of the
        models themselves hold no star lists and no star items.)
    """
    star_list = StarList.from_examples().model_dump(mode="json")
    star_list["staritems"] = [StarItem.from_examples().model_dump(mode="json")]
    return {"schema_version": SCHEMA_VERSION, "star_lists": [star_list]}


def older_data():
    """
    Build raw data for a star list set of the made-up older generation.

    Returns
    -------
    dict
        `current_data` stating ``OLDER_VERSION``, with ``notes`` on its star
        list. Upgrading it gives `current_data`.
    """
    data = current_data()
    data["schema_version"] = OLDER_VERSION
    data["star_lists"][0]["notes"] = ["first night"]
    return data


def float_fields(model):
    """
    Name the fields of a model whose type is float, optional or not.

    Parameters
    ----------
    model : type
        A pydantic model class.

    Returns
    -------
    tuple of str
        The names of the fields typed ``float`` or ``float | None``, in the
        order the model defines them.
    """
    return tuple(
        name
        for name, field in model.model_fields.items()
        if _type_name(field.annotation) in ("float", "float | None")
    )


def int_fields(model):
    """
    Name the fields of a model whose type is int, optional or not.

    Parameters
    ----------
    model : type
        A pydantic model class.

    Returns
    -------
    tuple of str
        The names of the fields typed ``int`` or ``int | None``, in the
        order the model defines them.
    """
    return tuple(
        name
        for name, field in model.model_fields.items()
        if _type_name(field.annotation) in ("int", "int | None")
    )


def flooded(data, path, entry, count):
    """
    Copy starlist-set data with one list field holding many copies of an entry.

    Parameters
    ----------
    data : dict
        Raw starlist-set data, which is not modified.
    path : tuple of str or int
        The keys and indexes leading from ``data`` to the list field, such as
        ``("star_lists", 0, "staritems")``.
    entry : object
        The entry to repeat, typically one that is not valid for the field.
    count : int
        How many times to repeat it.

    Returns
    -------
    dict
        A deep copy of ``data`` with the value at ``path`` replaced by a list
        of ``count`` references to ``entry``.
    """
    data = copy.deepcopy(data)
    parent = data
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = [entry] * count
    return data
