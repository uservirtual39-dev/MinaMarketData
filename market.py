"""Download UTC daily Binance USD-M data. Never infer missing observations."""
import argparse
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://data.binance.vision/data/futures/um/"
http = requests.Session()
http.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))


def fetch(key, cache):
    path = cache / key
    path.parent.mkdir(parents=True, exist_ok=True)
    resp = http.get(BASE + key + ".CHECKSUM", timeout=30)
    resp.raise_for_status()
    digest = resp.text.split()[0]
    raw = path.read_bytes() if path.exists() else b""
    if not raw or hashlib.sha256(raw).hexdigest() != digest:
        resp = http.get(BASE + key, timeout=60)
        resp.raise_for_status()
        raw = resp.content
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Checksum mismatch " + key)
        path.write_bytes(raw)
    with ZipFile(io.BytesIO(raw)) as z:
        name, = z.namelist()
        return pd.read_csv(io.BytesIO(z.read(name))), digest


def build(symbol, day, root="output"):
    if not re.fullmatch(r"[A-Z0-9]{2,30}USDT", symbol):
        raise ValueError("Expected uppercase USDT symbol")
    date = dt.date.fromisoformat(day)
    if date >= dt.datetime.now(dt.timezone.utc).date():
        raise ValueError("Only completed UTC dates")
    day = date.isoformat()
    folder = Path(root) / symbol / day
    folder.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(day, tz="UTC")
    keys = {
        "bars": f"daily/klines/{symbol}/15m/{symbol}-15m-{day}.zip",
        "oi": f"daily/metrics/{symbol}/{symbol}-metrics-{day}.zip",
        "funding": f"monthly/fundingRate/{symbol}/{symbol}-fundingRate-{day[:7]}.zip",
    }
    report = {}
    for kind, key in keys.items():
        dest = folder / (kind + ".parquet")
        dest.unlink(missing_ok=True)
        try:
            df, sha = fetch(key, Path(root) / ".cache")
        except requests.HTTPError as exc:
            if exc.response.status_code != 404:
                raise
            report[kind] = {"source": key, "status": "unavailable"}
            continue
        if kind == "oi":
            if not df.symbol.eq(symbol).all():
                raise ValueError("Symbol mismatch")
            df = df.rename(columns={"sum_open_interest": "oi_qty",
                                    "sum_open_interest_value": "oi_value"})
            df["utc"] = pd.to_datetime(df.create_time, utc=True)
            df = df[["utc", "oi_qty", "oi_value"]].copy()
        else:
            col = "open_time" if kind == "bars" else "calc_time"
            df["utc"] = pd.to_datetime(df[col], unit="ms", utc=True)
        df = df[(df.utc >= start) & (df.utc < start + pd.Timedelta(days=1))]
        df = df.sort_values("utc").reset_index(drop=True)
        if df.utc.duplicated().any():
            raise ValueError("Duplicate times in " + key)
        info = dict(source=key, sha256=sha, rows=len(df),
                    nulls=df.isna().sum().to_dict(), status="coverage_unverified")
        if kind != "funding":
            grid = pd.date_range(start, periods=96 if kind == "bars" else 288,
                                 freq="15min" if kind == "bars" else "5min")
            info["missing_slots"] = len(grid.difference(df.utc))
            info["off_grid"] = len(pd.Index(df.utc).difference(grid))
            info["status"] = "partial" if (info["missing_slots"] or info["off_grid"]
                                           or df.isna().any().any()) else "complete"
        df.to_parquet(dest, index=False)
        report[kind] = info
    (folder / "coverage.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("symbol")
    p.add_argument("day")
    args = p.parse_args()
    print(json.dumps(build(args.symbol, args.day), indent=2))
