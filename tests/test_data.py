import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from market_stress import data


def zipped(name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, text)
    return buffer.getvalue()


def test_french_adds_back_the_bill_rate_and_skips_text():
    text = (
        "Created using the 202610 CRSP database.\n\n,Mkt-RF,SMB,HML,RF\n"
        "20200102,    0.50,  0.1,  0.1,    0.01\n20200103,   -1.00,  0.1,  0.1,    0.01\n\n"
        "Copyright 2026\n"
    )
    out = data.parse_french(zipped("f.csv", text))
    assert out["equity_return"].tolist() == pytest.approx([0.51, -0.99])
    assert out.index[0] == pd.Timestamp("2020-01-02")


def test_treasury_is_sorted_and_tolerates_blanks():
    raw = b'Date,"3 Mo","10 Yr"\n01/03/2020,1.5,1.8\n01/02/2020,,1.9\n'
    out = data.parse_treasury(raw)
    assert out.index.is_monotonic_increasing
    assert np.isnan(out["tsy_3m"].iloc[0])


def cp_xml(names) -> str:
    series = "".join(
        f'<k:Series SERIES_NAME="{n}">'
        '<f:Obs OBS_STATUS="A" OBS_VALUE="5.1" TIME_PERIOD="2020-01-02"/>'
        '<f:Obs OBS_STATUS="ND" OBS_VALUE="-9999" TIME_PERIOD="2020-01-03"/></k:Series>'
        for n in names
    )
    return f'<r xmlns:k="k" xmlns:f="f">{series}</r>'


def test_fed_file_drops_missing_value_codes():
    out = data.parse_fed_cp(zipped("CP_data.xml", cp_xml([*data.CP_SERIES, "OTHER"])))
    assert set(out) == set(data.CP_SERIES.values())
    assert len(out) == 1 and (out == 5.1).all().all()


def test_fed_file_with_a_renamed_series_fails_loudly():
    with pytest.raises(ValueError, match="missing"):
        data.parse_fed_cp(zipped("CP_data.xml", cp_xml(["OTHER"])))


def test_align_carries_values_forward_only_a_few_days():
    days = pd.bdate_range("2020-01-01", periods=10)
    out = data.align(pd.DataFrame({"x": [1.0]}, index=days[:1]), days)
    assert out["x"].notna().sum() == 1 + data.MAX_STALE_DAYS
