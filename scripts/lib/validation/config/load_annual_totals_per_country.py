# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""
Annual load totals per country, added to the `load` schema as a soft-fork config update.

See docs in https://pypsa-eur.readthedocs.io/en/latest/validation_dev/#soft_fork_ext
"""

from typing import Self

from pydantic import Field, model_validator

from scripts.lib.validation.config._base import ConfigUpdater
from scripts.lib.validation.config._schema import ConfigSchema
from scripts.lib.validation.config.load import LoadConfig


class LoadAnnualTotalsPerCountryConfig(LoadConfig):
    """Configuration for `load` settings."""

    annual_totals_per_country: str | None = Field(
        None,
        description="Path to a CSV file with columns `country` (two-letter code) and `demand_TWh` (annual electricity demand in TWh). If set, the hourly load of each listed country is scaled so that it sums to `demand_TWh` in every snapshot year; the hourly profile is unchanged and countries not listed keep their load. Requires complete snapshot years and `scaling_factor` 1.",
    )

    @model_validator(mode="after")
    def check_scaling_factor(self) -> Self:
        if self.annual_totals_per_country is not None and self.scaling_factor != 1:
            raise ValueError(
                "load: `scaling_factor` must be 1 if `annual_totals_per_country` is set; "
                "the totals already fix the annual load."
            )
        return self


class LoadAnnualTotalsPerCountryConfigUpdater(ConfigUpdater):
    # empty name writes into config/config.default.yaml, the file Snakemake reads
    name: str = ""
    docs_url: str | None = None

    def update(self) -> type[ConfigSchema]:
        return self._apply_updates(
            load=(
                LoadAnnualTotalsPerCountryConfig,
                Field(
                    default_factory=LoadAnnualTotalsPerCountryConfig,
                    description=self.base_config.model_fields["load"].description,
                ),
            )
        )
