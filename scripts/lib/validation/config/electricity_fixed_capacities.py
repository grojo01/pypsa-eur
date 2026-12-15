# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""
Fixed capacities from a file, added to the `electricity` schema as a soft-fork config update.

See docs in https://pypsa-eur.readthedocs.io/en/latest/validation_dev/#soft_fork_ext
"""

from pydantic import Field

from scripts.lib.validation.config._base import ConfigUpdater
from scripts.lib.validation.config._schema import ConfigSchema
from scripts.lib.validation.config.electricity import ElectricityConfig


class ElectricityFixedCapacitiesConfig(ElectricityConfig):
    """Configuration for `electricity` settings."""

    fixed_capacities: str | None = Field(
        None,
        description="Path to a CSV file with columns `component` (`Generator`, `Link`, `Store` or `StorageUnit`), `country` (two-letter code), `location` (bus), `carrier` and `capacity` (MW, for stores MWh, for links on the side of `bus0`). Each row sets the capacity of the assets of one carrier in `compose_network` and makes them non-extendable: of the asset at `location`, or, if `location` is empty, of all assets in `country`, split in proportion to their existing capacity or else their potential. Assets not listed keep their settings. The format is written by `get_capacities` in `scripts/fixed_capacities.py`.",
    )


class ElectricityFixedCapacitiesConfigUpdater(ConfigUpdater):
    # empty name writes into config/config.default.yaml, the file Snakemake reads
    name: str = ""
    docs_url: str | None = None

    def update(self) -> type[ConfigSchema]:
        return self._apply_updates(
            electricity=(
                ElectricityFixedCapacitiesConfig,
                Field(
                    default_factory=ElectricityFixedCapacitiesConfig,
                    description=self.base_config.model_fields[
                        "electricity"
                    ].description,
                ),
            )
        )
