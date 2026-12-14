import pandas as pd
import pytest

from pnl_trace.bass import template_for_name, template_for_pair, validate_template_fills


def test_template_pair_resolves_production_name() -> None:
    assert template_for_pair("FBTP", "R").name == "BASS_GATED FBTP/R"
    assert template_for_name("BASS_GATED FGBM/R").group == "BASS_GERMANY"


def test_uk_alternate_production_name_is_scoped_to_the_uk_pair() -> None:
    spec = template_for_pair("R", "FBTP")
    assert template_for_name("BASS R/FBTP") == spec
    fills = pd.DataFrame(
        {
            "template_group_name": ["BASS_UK", "BASS_UK"],
            "template_name": ["BASS R/FBTP", "BASS_GATED R/FBTP"],
            "base": ["R", "FBTP"],
        }
    )
    validate_template_fills(fills.iloc[:1], spec)
    with pytest.raises(ValueError, match="Unexpected template names"):
        validate_template_fills(fills, spec)
    with pytest.raises(ValueError, match="Unexpected template groups"):
        validate_template_fills(fills.iloc[:1].assign(template_group_name="BASS ITALY"), spec)


def test_template_fill_validation_rejects_wrong_leg() -> None:
    spec = template_for_pair("FBTP", "R")
    fills = pd.DataFrame(
        {
            "template_group_name": ["BASS ITALY"],
            "template_name": ["BASS_GATED FBTP/R"],
            "base": ["FOAT"],
        }
    )
    with pytest.raises(ValueError, match="Unexpected instruments"):
        validate_template_fills(fills, spec)
