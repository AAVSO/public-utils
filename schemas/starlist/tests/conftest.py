import pytest
from _helpers import (
    OLDER_GENERATION,
    OLDER_SUMMARY,
    OLDER_VERSION,
    OlderStarListSet,
    drop_notes,
)

from aavso_starlist_schema import (
    SCHEMA_VERSION,
)
from aavso_starlist_schema._upgrade import (
    _MIGRATIONS,
    _RELEASED_VERSIONS,
    _Migration,
)


@pytest.fixture
def next_generation_version():
    """
    Compute the first version of the generation after ``SCHEMA_VERSION``'s.

    Returns
    -------
    str
        The next major version, so the tests stay correct as
        ``SCHEMA_VERSION`` moves.
    """
    major = int(SCHEMA_VERSION.split(".")[0])
    return f"{major + 1}.0.0"


@pytest.fixture
def older_generation(mocker):
    """
    Register the made-up older generation of ``_helpers`` for one test.

    The package has no migration of its own until the first breaking change
    after 1.0.0, so the tests of the upgrade machinery register this one:
    its version is released, and its migration leads to ``SCHEMA_VERSION``.

    Parameters
    ----------
    mocker : pytest_mock.MockerFixture
        Undoes the registration after the test.

    Returns
    -------
    aavso_starlist_schema._upgrade._Migration
        The registered migration step.
    """
    step = _Migration(OlderStarListSet, SCHEMA_VERSION, drop_notes, OLDER_SUMMARY)
    mocker.patch.dict(_MIGRATIONS, {OLDER_GENERATION: step})
    mocker.patch(
        "aavso_starlist_schema._upgrade._RELEASED_VERSIONS", (OLDER_VERSION, *_RELEASED_VERSIONS)
    )
    return step
