import pandas as pd
import pytest

from pnl_trace.exdiv import validate_exdiv_fills


def test_exdiv_validation_accepts_account_level_template() -> None:
    fills = pd.DataFrame(
        {
            "account_name": ["EXDIV", "EXDIV"],
            "template_name": ["FTSE_EXDIV_TRADE_v4_PRD 03-12"] * 2,
            "base": ["FT", "FDXM"],
        }
    )
    validate_exdiv_fills(fills)


def test_exdiv_validation_rejects_unexpected_leg() -> None:
    fills = pd.DataFrame({"account_name": ["EXDIV"], "base": ["ES"]})
    with pytest.raises(ValueError, match="Unexpected instruments"):
        validate_exdiv_fills(fills)
