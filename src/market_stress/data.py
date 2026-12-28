"""Download and align the raw inputs.

Everything comes from the original publisher. Files are cached under ``data/``,
which is git-ignored: the repository holds code and results, not source data.
"""

from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import requests

START_YEAR = 1997  # first year of the Fed's current commercial-paper series
MAX_STALE_DAYS = 5  # longest gap that may be filled with the last observation

FRENCH_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)
TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
FED_CP_URL = "https://www.federalreserve.gov/datadownload/Output.aspx?rel=CP&filetype=zip"
OFR_URL = "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv"

CP_SERIES = {
    "RIFSPPNAAD30_N.B": "cp_aa_nonfin_30d",
    "RIFSPPNA2P2D30_N.B": "cp_a2p2_nonfin_30d",
    "RIFSPPFAAD90_N.B": "cp_aa_fin_90d",
}


def _get(url: str) -> bytes:
    response = requests.get(url, timeout=120, headers={"User-Agent": "market-stress-regimes/0.1"})
    response.raise_for_status()
    return response.content


def parse_french(raw: bytes) -> pd.DataFrame:
    """Total market return in percent: the excess return plus the T-bill return."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        lines = archive.read(archive.namelist()[0]).decode("latin-1").splitlines()
    rows = [line.split(",") for line in lines if line[:8].strip().isdigit() and "," in line]
    index = pd.to_datetime([row[0].strip() for row in rows], format="%Y%m%d")
    values = [float(row[1]) + float(row[4]) for row in rows]
    return pd.DataFrame({"equity_return": values}, index=index)


def parse_treasury(raw: bytes) -> pd.DataFrame:
    table = pd.read_csv(io.BytesIO(raw))
    table.index = pd.to_datetime(table["Date"], format="%m/%d/%Y")
    out = table[["3 Mo", "10 Yr"]].apply(pd.to_numeric, errors="coerce")
    return out.set_axis(["tsy_3m", "tsy_10y"], axis=1).sort_index()


def parse_fed_cp(raw: bytes) -> pd.DataFrame:
    """Pull the needed series out of the Fed's (large) SDMX file by streaming it."""
    found: dict[str, dict[str, float]] = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive, archive.open("CP_data.xml") as handle:
        for _, element in ElementTree.iterparse(handle):
            if element.tag.rsplit("}", 1)[-1] != "Series":
                continue
            name = CP_SERIES.get(element.get("SERIES_NAME", ""))
            if name:
                found[name] = {
                    obs.get("TIME_PERIOD"): float(obs.get("OBS_VALUE"))
                    for obs in element
                    if obs.get("OBS_STATUS") == "A"
                }
            element.clear()
    missing = set(CP_SERIES.values()) - set(found)
    if missing:
        raise ValueError(f"Fed commercial-paper file is missing {sorted(missing)}")
    out = pd.DataFrame(found)
    out.index = pd.to_datetime(out.index)
    return out.sort_index()


def parse_ofr(raw: bytes) -> pd.DataFrame:
    table = pd.read_csv(io.BytesIO(raw), parse_dates=["Date"], index_col="Date")
    return table[["OFR FSI"]].set_axis(["ofr_fsi"], axis=1)


def _cached(path: Path, refresh: bool, build) -> pd.DataFrame:
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        build().to_csv(path, index_label="date")
    return pd.read_csv(path, parse_dates=["date"], index_col="date")


def _treasury_years() -> pd.DataFrame:
    urls = [TREASURY_URL.format(year=y) for y in range(START_YEAR, date.today().year + 1)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return pd.concat(parse_treasury(raw) for raw in pool.map(_get, urls))


def load_raw(data_dir: Path, refresh: bool = False) -> dict[str, pd.DataFrame]:
    builders = {
        "equity": lambda: parse_french(_get(FRENCH_URL)),
        "treasury": _treasury_years,
        "cp": lambda: parse_fed_cp(_get(FED_CP_URL)),
        "ofr": lambda: parse_ofr(_get(OFR_URL)),
    }
    with ThreadPoolExecutor(max_workers=len(builders)) as pool:
        jobs = {
            name: pool.submit(_cached, data_dir / f"{name}.csv", refresh, build)
            for name, build in builders.items()
        }
        return {name: job.result() for name, job in jobs.items()}


def align(series: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Put a table on the equity calendar, carrying values forward a few days at most."""
    union = series.index.union(days)
    return series.reindex(union).ffill(limit=MAX_STALE_DAYS).reindex(days)


def build_panel(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per US equity trading day covered by every source."""
    end = min(raw[name].index.max() for name in ("equity", "treasury", "cp"))
    equity = raw["equity"].loc[f"{START_YEAR}-01-01" : end]
    others = [align(raw[name], equity.index) for name in ("treasury", "cp", "ofr")]
    return pd.concat([equity, *others], axis=1)
