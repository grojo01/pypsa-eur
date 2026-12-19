# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""
Fix capacities of the composed network to values from a CSV file.

`electricity: fixed_capacities` points to a CSV with the columns
`component`, `country`, `location`, `carrier` and `capacity`. Each row sets
the capacity of the assets of one carrier and makes them non-extendable,
either of the one asset at bus `location` or, if `location` is empty, of all
assets in `country` as a total. Assets not listed keep their settings. A
fleet found by a capacity expansion can thus be run in another weather year,
and capacities from outside the model (e.g. per country) can be fed in.
`get_capacities` writes the optimal capacities of a solved network in this
format.
"""

import logging

import numpy as np
import pandas as pd
import pypsa

logger = logging.getLogger(__name__)

NOMINAL = {
    "Generator": "p_nom",
    "Link": "p_nom",
    "Store": "e_nom",
    "StorageUnit": "p_nom",
}
COLUMNS = ["component", "country", "location", "carrier", "capacity"]


def asset_locations(n: pypsa.Network, c: str) -> pd.DataFrame:
    """
    Location, country and carrier of every asset of component `c`.

    The location is the `location` of the asset's bus (``bus0`` for links),
    or the bus itself if it has no `location`; e.g. the AC bus for a battery
    store on its own battery bus.
    """
    static = n.c[c].static
    bus = static["bus0"] if c == "Link" else static["bus"]
    location = bus.map(n.buses.location).where(lambda s: s.fillna("") != "", bus)
    return pd.DataFrame(
        {
            "location": location,
            "country": location.map(n.buses.country),
            "carrier": static.carrier,
        }
    )


def distribute(static: pd.DataFrame, attr: str, total: float) -> pd.Series:
    """
    Split a country total between assets.

    The total is split in proportion to the capacity the assets have before
    the file is applied (power plants, estimated renewable capacities), else
    in proportion to their potential ``{attr}_max``. Both are independent
    of the weather year, so the same file gives the same fleet in every year.
    """
    if len(static) == 1:
        return pd.Series(total, static.index)
    for key in [attr, f"{attr}_max"]:
        weights = static[key].replace(np.inf, np.nan)
        if weights.notna().all() and weights.sum() > 0:
            return total * weights / weights.sum()
    raise ValueError(
        f"Cannot split {total} between {list(static.index)}: neither `{attr}` "
        f"nor `{attr}_max` gives weights. Give the capacity per location."
    )


def fix_capacities(n: pypsa.Network, fn: str) -> None:
    """
    Set the capacities listed in `fn` and make these assets non-extendable.

    Capacities are in MW (``p_nom``; links on the side of ``bus0``) and MWh
    for stores (``e_nom``). A row with `location` must match exactly one
    asset; a row without `location` matches all assets of the carrier in
    `country`, and its capacity is split between them by `distribute`. An
    asset matched by more than one row raises an error.
    """
    caps = pd.read_csv(fn)
    if missing := set(COLUMNS) - set(caps.columns):
        raise ValueError(
            f"fixed_capacities: columns {sorted(missing)} missing in {fn}."
        )
    if unknown := set(caps.component) - set(NOMINAL):
        raise ValueError(
            f"fixed_capacities: components {sorted(unknown)} not supported, "
            f"only {list(NOMINAL)}."
        )

    for c, rows in caps.groupby("component"):
        attr = NOMINAL[c]
        static = n.c[c].static
        assets = asset_locations(n, c)
        values = []
        for row in rows.itertuples():
            at_location = pd.notna(row.location) and row.location != ""
            match = assets.carrier == row.carrier
            match &= (
                assets.location == row.location
                if at_location
                else assets.country == row.country
            )
            i = assets.index[match]
            where = row.location if at_location else row.country
            if i.empty or (at_location and len(i) > 1):
                raise ValueError(
                    f"fixed_capacities: {len(i)} {c} with carrier '{row.carrier}' "
                    f"at '{where}', expected {'one' if at_location else 'at least one'}."
                )
            values.append(distribute(static.loc[i], attr, row.capacity))
        values = pd.concat(values)
        if values.index.duplicated().any():
            raise ValueError(
                f"fixed_capacities: {c} matched by more than one row: "
                f"{list(values.index[values.index.duplicated()].unique())}."
            )
        static.loc[values.index, attr] = values
        static.loc[values.index, f"{attr}_extendable"] = False
        logger.info(
            f"fixed_capacities: {len(values)} {c} fixed "
            f"({values.sum():.0f} {'MWh' if c == 'Store' else 'MW'})."
        )

    extendable = {
        c: sorted(n.c[c].static.carrier[n.c[c].static[f"{attr}_extendable"]].unique())
        for c, attr in NOMINAL.items()
    }
    logger.info(f"fixed_capacities: still extendable carriers: {extendable}.")


def get_capacities(n: pypsa.Network, assets: dict[str, pd.Index]) -> pd.DataFrame:
    """
    Optimal capacities of the given assets of a solved network, per location.

    `assets` maps a component to the names of its assets. The result has
    the columns of the `electricity: fixed_capacities` file.
    """
    tables = []
    for c, i in assets.items():
        table = asset_locations(n, c).loc[i]
        table["capacity"] = n.c[c].static.loc[i, f"{NOMINAL[c]}_opt"]
        tables.append(table.assign(component=c))
    return pd.concat(tables)[COLUMNS].reset_index(drop=True)
