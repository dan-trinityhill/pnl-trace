"""EXDIV production identifiers and fill validation."""

import pandas as pd

ACCOUNT_NAME = "EXDIV"
ASSETS = ("FT", "DAX", "FDXM", "FDXS")


def validate_exdiv_fills(fills: pd.DataFrame) -> None:
    """Reject production rows outside the EXDIV account or its four supported legs."""
    if fills.empty:
        return
    accounts = set(fills["account_name"].dropna().astype(str))
    if accounts != {ACCOUNT_NAME}:
        raise ValueError(f"Unexpected accounts in EXDIV fills: {sorted(accounts)}")
    bases = set(fills["base"].dropna().astype(str))
    if not bases.issubset(set(ASSETS)):
        raise ValueError(f"Unexpected instruments in EXDIV fills: {sorted(bases)}")
