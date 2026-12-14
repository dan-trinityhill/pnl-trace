"""BASS production template definitions and validation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TemplateSpec:
    group: str
    name: str
    underlying: str
    hedge: str
    aliases: tuple[str, ...] = ()

    @property
    def assets(self) -> tuple[str, str]:
        return self.underlying, self.hedge

    @property
    def production_names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


# These names are production identifiers, not user-tunable strategy parameters.
BASS_TEMPLATES = (
    TemplateSpec("BASS FRANCE", "BASS_GATED FOAT/R", "FOAT", "R"),
    TemplateSpec("BASS ITALY", "BASS_GATED FBTP/R", "FBTP", "R"),
    TemplateSpec("BASS_GERMANY", "BASS_GATED FGBL/R", "FGBL", "R"),
    TemplateSpec("BASS_GERMANY", "BASS_GATED FGBM/R", "FGBM", "R"),
    TemplateSpec("BASS_GERMANY", "BASS_GATED FGBX/R", "FGBX", "R"),
    # The approved BASS_Gated_2_PRD UK comparison uses this alternate production label.
    TemplateSpec("BASS_UK", "BASS_GATED R/FBTP", "R", "FBTP", aliases=("BASS R/FBTP",)),
)

_BY_NAME = {name: spec for spec in BASS_TEMPLATES for name in spec.production_names}


def template_for_name(name: str) -> TemplateSpec:
    """Return the fixed BASS template represented by a production name."""
    try:
        return _BY_NAME[name]
    except KeyError as exc:
        raise ValueError(f"Unknown BASS template_name: {name!r}") from exc


def template_for_pair(underlying: str, hedge: str) -> TemplateSpec:
    """Resolve an Attila underlying/hedge pair to its production template."""
    matches = [
        spec for spec in BASS_TEMPLATES if spec.underlying == underlying and spec.hedge == hedge
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one BASS template for pair {underlying}/{hedge}, found {len(matches)}"
        )
    return matches[0]


def validate_template_fills(fills: pd.DataFrame, spec: TemplateSpec) -> None:
    """Reject fills whose production labels or legs do not match the template map."""
    if fills.empty:
        return
    groups = set(fills["template_group_name"].dropna().astype(str))
    names = set(fills["template_name"].dropna().astype(str))
    bases = set(fills["base"].dropna().astype(str))
    if groups != {spec.group}:
        raise ValueError(f"Unexpected template groups for {spec.name}: {sorted(groups)}")
    # Both labels trading on the same day may mean two concurrent runs. A single
    # simulated run cannot be compared to their combined position automatically.
    if len(names) != 1 or not names.issubset(spec.production_names):
        raise ValueError(f"Unexpected template names for {spec.name}: {sorted(names)}")
    if not bases.issubset(set(spec.assets)):
        raise ValueError(f"Unexpected instruments for {spec.name}: {sorted(bases)}")
