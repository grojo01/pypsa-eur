# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import pandas as pd
import pypsa
import pytest

from scripts.fixed_capacities import fix_capacities, get_capacities


def _network() -> pypsa.Network:
    n = pypsa.Network()
    n.add("Bus", ["DE0 0AC", "DE1 0AC", "AT0 0AC"], country=["DE", "DE", "AT"])
    n.add("Bus", "DE0 0AC battery", location="DE0 0AC", country="DE")
    n.add(
        "Generator",
        ["DE0 0AC onwind", "DE1 0AC onwind", "AT0 0AC onwind"],
        bus=["DE0 0AC", "DE1 0AC", "AT0 0AC"],
        carrier="onwind",
        p_nom=[100.0, 300.0, 0.0],
        p_nom_max=[1000.0, 3000.0, 500.0],
        p_nom_extendable=True,
    )
    n.add(
        "Generator",
        ["DE0 0AC solar", "DE1 0AC solar"],
        bus=["DE0 0AC", "DE1 0AC"],
        carrier="solar",
        p_nom_max=[1000.0, 3000.0],
        p_nom_extendable=True,
    )
    n.add(
        "Store",
        "DE0 0AC battery",
        bus="DE0 0AC battery",
        carrier="battery",
        e_nom_extendable=True,
    )
    return n


def _write(tmp_path, rows) -> str:
    fn = tmp_path / "capacities.csv"
    pd.DataFrame(
        rows, columns=["component", "country", "location", "carrier", "capacity"]
    ).to_csv(fn, index=False)
    return str(fn)


def test_location_row_fixes_one_asset(tmp_path):
    n = _network()
    fix_capacities(
        n, _write(tmp_path, [["Generator", "AT", "AT0 0AC", "onwind", 50.0]])
    )
    assert n.generators.at["AT0 0AC onwind", "p_nom"] == 50.0
    assert not n.generators.at["AT0 0AC onwind", "p_nom_extendable"]
    assert n.generators.at["DE0 0AC onwind", "p_nom_extendable"]


def test_store_is_found_by_bus_location(tmp_path):
    n = _network()
    fix_capacities(n, _write(tmp_path, [["Store", "DE", "DE0 0AC", "battery", 80.0]]))
    assert n.stores.at["DE0 0AC battery", "e_nom"] == 80.0
    assert not n.stores.at["DE0 0AC battery", "e_nom_extendable"]


def test_country_total_is_split_by_existing_capacity(tmp_path):
    n = _network()
    fix_capacities(n, _write(tmp_path, [["Generator", "DE", None, "onwind", 800.0]]))
    assert n.generators.p_nom["DE0 0AC onwind"] == pytest.approx(200.0)
    assert n.generators.p_nom["DE1 0AC onwind"] == pytest.approx(600.0)


def test_country_total_is_split_by_potential_without_existing_capacity(tmp_path):
    n = _network()
    fix_capacities(n, _write(tmp_path, [["Generator", "DE", None, "solar", 400.0]]))
    assert n.generators.p_nom["DE0 0AC solar"] == pytest.approx(100.0)
    assert n.generators.p_nom["DE1 0AC solar"] == pytest.approx(300.0)


@pytest.mark.parametrize(
    "rows, match",
    [
        ([["Generator", "AT", "AT0 0AC", "solar", 1.0]], "0 Generator"),
        ([["Generator", "FR", None, "onwind", 1.0]], "0 Generator"),
        (
            [
                ["Generator", "DE", None, "onwind", 1.0],
                ["Generator", "DE", "DE0 0AC", "onwind", 1.0],
            ],
            "more than one row",
        ),
        ([["Line", "DE", "DE0 0AC", "AC", 1.0]], "not supported"),
    ],
)
def test_rows_that_do_not_match_raise(tmp_path, rows, match):
    with pytest.raises(ValueError, match=match):
        fix_capacities(_network(), _write(tmp_path, rows))


def test_get_capacities_round_trip(tmp_path):
    solved = _network()
    solved.generators["p_nom_opt"] = [150.0, 350.0, 20.0, 0.0, 70.0]
    solved.stores["e_nom_opt"] = 90.0
    table = get_capacities(
        solved, {"Generator": solved.generators.index, "Store": solved.stores.index}
    )
    fn = tmp_path / "fleet.csv"
    table.to_csv(fn, index=False)

    n = _network()
    fix_capacities(n, str(fn))
    pd.testing.assert_series_equal(
        n.generators.p_nom, solved.generators.p_nom_opt, check_names=False
    )
    assert n.stores.at["DE0 0AC battery", "e_nom"] == 90.0
    assert not n.generators.p_nom_extendable.any()
