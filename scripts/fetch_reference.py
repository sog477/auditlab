"""Fetch point-in-time reference data from baostock (free, no token).

Two products, cached under data/reference/:

1. ``status.npz`` -- per-stock daily ``tradestatus`` (1=traded, 0=suspended) and
   ``isST`` (1=ST/*ST) for every name that ever enters the point-in-time liquid
   universe.  This turns the course feather panel (which has no ST flag) into a
   panel with genuine historical ST truth instead of a price-behaviour proxy.

2. ``tail.npz`` -- forward-adjusted OHLC/amount for the *vacuum window*
   2026-10-17 .. today.  The course data release stops at 2026-10-16 and every
   submission in issue #10 was built on data ending there, so this window is
   untouched by the cohort and can serve as a one-shot blind test.

The liquid universe itself is computed from the feather panel with trailing
information only (no look-ahead), see ``pit_liquid_universe``.

Usage:
    python scripts/fetch_reference.py --feathers D:/Downloads/feathers --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "data", "reference")

MINUTE = 60.0


def load_amt(feathers: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    amt = pd.read_feather(os.path.join(feathers, "amt.feather"))
    close = pd.read_feather(os.path.join(feathers, "close.feather"))
    dates = pd.to_datetime(amt["date"]).to_numpy()
    codes = np.array([c for c in amt.columns if c != "date"])
    a = amt[codes.tolist()].to_numpy(np.float32)
    c = close[codes.tolist()].to_numpy(np.float32)
    return dates, codes, a, c


def pit_liquid_universe(dates, codes, amt, close, top_k: int = 2400) -> list[str]:
    """Union over month-ends of the top-k names by trailing 60d median amount.

    Only trailing information is used, so membership is point-in-time: a name
    enters the union only if it was already liquid *before* the decision date.
    """
    listed = np.isfinite(close)
    traded = np.isfinite(amt) & (amt > 0)
    ok = listed & traded
    a = np.where(ok, amt, np.nan)
    win = 60
    # trailing rolling median via pandas (nan-aware)
    df = pd.DataFrame(a)
    roll = df.rolling(win, min_periods=20).median().to_numpy()
    months = pd.Series(dates).dt.to_period("M").to_numpy()
    m_end = np.where(months[1:] != months[:-1])[0]
    keep: set[int] = set()
    for i in m_end:
        if i < win:
            continue
        row = roll[i]
        if not np.isfinite(row).any():
            continue
        idx = np.argsort(np.where(np.isfinite(row), row, -np.inf))[-top_k:]
        idx = idx[np.isfinite(row[idx])]
        keep.update(idx.tolist())
    keep = sorted(keep)
    return [codes[i] for i in keep]


def to_bs_code(code: str) -> str:
    num, suf = code.split(".")
    return ("sh." if suf.upper() == "SH" else "sz.") + num


def _bs_worker(chunk: list[str], fields: str, start: str, end: str, adjust: str):
    import baostock as bs

    bs.login()
    out: dict[str, list[list[str]]] = {}
    for bs_code in chunk:
        for attempt in range(3):
            try:
                rs = bs.query_history_k_data_plus(
                    bs_code, fields, start_date=start, end_date=end,
                    frequency="d", adjustflag=adjust,
                )
                if rs.error_code != "0":
                    time.sleep(0.5 * (attempt + 1))
                    continue
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                out[bs_code] = rows
                break
            except Exception:
                time.sleep(0.5 * (attempt + 1))
    bs.logout()
    return out


def fetch_many(codes: list[str], fields: str, start: str, end: str,
               adjust: str, workers: int, tag: str) -> dict[str, list[list[str]]]:
    os.makedirs(REF, exist_ok=True)
    cache = os.path.join(REF, f"raw_{tag}.json")
    if os.path.exists(cache):
        with open(cache, "r", encoding="utf-8") as fh:
            done = json.load(fh)
        print(f"[{tag}] cache hit: {len(done)} codes", flush=True)
        return done

    bs_codes = [to_bs_code(c) for c in codes]
    chunks = [bs_codes[i::workers] for i in range(workers)]
    result: dict[str, list[list[str]]] = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_bs_worker, ch, fields, start, end, adjust) for ch in chunks]
        for n, fut in enumerate(as_completed(futs), 1):
            part = fut.result()
            result.update(part)
            el = time.time() - t0
            print(f"[{tag}] worker {n}/{workers} done, {len(result)} codes, {el:.0f}s",
                  flush=True)
    with open(cache, "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    return result


def build_status(raw: dict, dates: np.ndarray, codes: list[str]) -> None:
    d_index = {pd.Timestamp(d).strftime("%Y-%m-%d"): i for i, d in enumerate(dates)}
    D, N = len(dates), len(codes)
    traded = np.zeros((D, N), np.int8)
    isst = np.zeros((D, N), np.int8)
    for j, code in enumerate(codes):
        rows = raw.get(to_bs_code(code), [])
        for r in rows:
            # fields: date,code,tradestatus,isST
            i = d_index.get(r[0])
            if i is None:
                continue
            traded[i, j] = 1 if r[2] == "1" else 0
            isst[i, j] = 1 if r[3] == "1" else 0
    np.savez_compressed(
        os.path.join(REF, "status.npz"),
        dates=dates.astype("datetime64[D]"),
        codes=np.array(codes),
        traded=traded,
        isst=isst,
    )
    cov = traded.sum(0) > 200
    print(f"status.npz: {D}x{N}, codes with >200 traded days: {int(cov.sum())}, "
          f"mean isST frac {isst.mean():.4f}", flush=True)


def build_tail(raw: dict, tag: str) -> None:
    recs = []
    for code, rows in raw.items():
        for r in rows:
            recs.append(r)
    if not recs:
        print("tail: no rows", flush=True)
        return
    df = pd.DataFrame(recs, columns=["date", "code", "open", "high", "low",
                                     "close", "amount"])
    for c in ["open", "high", "low", "close", "amount"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_parquet(os.path.join(REF, f"tail_{tag}.parquet"))
    print(f"tail_{tag}: {len(df)} rows, {df.code.nunique()} codes, "
          f"{df.date.min()}..{df.date.max()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feathers", default="D:/Downloads/feathers")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=1500)
    ap.add_argument("--stage", default="all",
                    choices=["universe", "status", "tail", "all"])
    args = ap.parse_args()
    os.makedirs(REF, exist_ok=True)

    dates, codes_arr, amt, close = load_amt(args.feathers)
    codes = pit_liquid_universe(dates, codes_arr, amt, close, args.top_k)
    print(f"PIT liquid universe union: {len(codes)} names", flush=True)
    with open(os.path.join(REF, "universe.json"), "w") as fh:
        json.dump({"codes": codes, "top_k": args.top_k,
                   "rule": "union over month-ends of top-k by trailing 60d median amount",
                   "data_end": str(pd.Timestamp(dates[-1]).date())}, fh, indent=1)

    if args.stage in ("status", "all"):
        raw = fetch_many(codes, "date,code,tradestatus,isST", "2020-01-01",
                         "2026-12-31", "3", args.workers, "status")
        build_status(raw, dates, codes)

    if args.stage in ("tail", "all"):
        raw = fetch_many(codes, "date,code,open,high,low,close,amount",
                         "2026-09-25", "2026-12-31", "2", args.workers, "tail")
        build_tail(raw, "tail")


if __name__ == "__main__":
    main()
