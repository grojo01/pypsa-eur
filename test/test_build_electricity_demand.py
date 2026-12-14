# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Tests for build_electricity_demand.py."""

import numpy as np
import pandas as pd
import pytest

from scripts.build_electricity_demand import (
    reindex_to_snapshots,
    scale_to_annual_totals_per_country,
)


def hours(year):
    return pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")


@pytest.fixture
def load():
    index = hours(2016).union(hours(2018))
    return pd.DataFrame({"DE": np.arange(len(index), dtype=float)}, index=index)


@pytest.mark.parametrize(
    "snapshot_year, fixed_year",
    [(2018, False), (2018, 2018), (2013, 2018), (2013, 2016), (2016, 2016)],
)
def test_reindex_to_snapshots(load, snapshot_year, fixed_year):
    snapshots = hours(snapshot_year)
    source_year = fixed_year or snapshot_year
    expected = load.loc[snapshots.map(lambda t: t.replace(year=source_year))]

    result = reindex_to_snapshots(load, snapshots, fixed_year)

    assert result.index.equals(snapshots)
    np.testing.assert_array_equal(result.values, expected.values)


def test_reindex_to_snapshots_leap_day_raises(load):
    with pytest.raises(ValueError, match="February 29"):
        reindex_to_snapshots(load, hours(2016), fixed_year=2018)


@pytest.mark.parametrize("drop_leap_day", [False, True])
def test_scale_to_annual_totals_per_country(drop_leap_day):
    index = hours(2016).union(hours(2018))
    if drop_leap_day:
        index = index[~((index.month == 2) & (index.day == 29))]
    load = pd.DataFrame(
        {"DE": np.arange(1, len(index) + 1, dtype=float), "FR": 1.0}, index=index
    )
    totals = pd.Series({"DE": 500.0, "PL": 150.0})

    result = scale_to_annual_totals_per_country(load, totals, drop_leap_day)

    annual = result.groupby(result.index.year).sum()
    np.testing.assert_allclose(annual["DE"], 500e6)
    pd.testing.assert_series_equal(result["FR"], load["FR"])
    for year in (2016, 2018):
        ratio = result.loc[str(year), "DE"] / load.loc[str(year), "DE"]
        np.testing.assert_allclose(ratio, ratio.iloc[0])


def test_scale_to_annual_totals_incomplete_year_raises(load):
    with pytest.raises(ValueError, match="complete snapshot years"):
        scale_to_annual_totals_per_country(load.iloc[:-1], pd.Series({"DE": 500.0}))


def test_scale_to_annual_totals_duplicate_country_raises(load):
    with pytest.raises(ValueError, match="more than once"):
        scale_to_annual_totals_per_country(
            load, pd.Series([500.0, 600.0], index=["DE", "DE"])
        )
