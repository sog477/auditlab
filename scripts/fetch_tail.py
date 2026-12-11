"""Fetch the vacuum window 2026-10-19 .. today from baostock.

The course data release stops at 2026-10-16.  Every submission in issue #10 was
built on data ending there, so this window is untouched by the cohort and can
serve as a one-shot blind test: freeze the strategy first, then open it once.

Produces ``data/reference/tail_panel.npz`` with wide arrays aligned to the
feather panel's code order (names missing from the tail get NaN).
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "data", "reference")


def to_bs(code: str) -> str:
    num, suf = code.split(".")
    return ("sh." if suf.upper() == "SH" else "sz.") + num


FIELDS = "date,code,open,high,low,close,volume,amount,tradestatus,isST,pctChg"


def _worker(codes, start, end, tag=""):
    """Fetch a list of codes, checkpointing every 50 names.

    baostock throttles hard and a long run gets stuck partway through, so the
    checkpoint file is what makes the fetch resumable: a stall costs only the
    names after the last one written, instead of the whole run.  ``flush`` on
    every write matters -- without it a killed process loses the buffer.
    """
    import baostock as bs
    import json as _json
    import os as _os

    ckpt = _os.path.join(REF, f"_ckpt_{tag}.json")
    out = {}
    if _os.path.exists(ckpt):
        with open(ckpt, encoding="utf-8") as fh:
            out = _json.load(fh)
        codes = [c for c in codes if c not in out]

    bs.login()
    for i, c in enumerate(codes, 1):
        try:
            rs = bs.query_history_k_data_plus(
                c, FIELDS, start_date=start, end_date=end,
                frequency="d", adjustflag="3")
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if rows:
                out[c] = rows
        except Exception:
            pass
        if i % 50 == 0:
            with open(ckpt, "w", encoding="utf-8") as fh:
                _json.dump(out, fh)
                fh.flush()
    bs.logout()
    with open(ckpt, "w", encoding="utf-8") as fh:
        _json.dump(out, fh)
        fh.flush()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-09-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--feathers", default="D:/Downloads/feathers")
    args = ap.parse_args()

    fe = pd.read_feather(os.path.join(args.feathers, "close.feather"))
    codes = [c for c in fe.columns if c != "date"]
    bs_codes = [to_bs(c) for c in codes]

    cache = os.path.join(REF, "raw_tail.json")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            res = json.load(fh)
        print(f"cache: {len(res)} codes")
    else:
        chunks = [bs_codes[i::args.workers] for i in range(args.workers)]
        res, t0 = {}, pd.Timestamp.now()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_worker, ch, args.start, args.end, str(i)): i
                    for i, ch in enumerate(chunks)}
            for f in as_completed(futs):
                part = f.result()
                res.update(part)
                print(f"worker {futs[f]}: {len(part)} its own, {len(res)} total "
                      f"{(pd.Timestamp.now()-t0).total_seconds():.0f}s", flush=True)
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump(res, fh)

    recs = []
    for bs_code, rows in res.items():
        for r in rows:
            recs.append(r)
    df = pd.DataFrame(recs, columns=["date", "code", "open", "high", "low",
                                     "close", "volume", "amount",
                                     "tradestatus", "isST", "pctChg"])
    for c in ["open", "high", "low", "close", "volume", "amount", "pctChg"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["isST"] = pd.to_numeric(df["isST"], errors="coerce").fillna(0)
    df["tradestatus"] = pd.to_numeric(df["tradestatus"], errors="coerce").fillna(0)
    df["date"] = pd.to_datetime(df["date"])

    def to_std(c):
        num, _ = c.split(".")
        return c

    df["std"] = df["code"].map(lambda c: c.split(".")[1].upper() + "." + c.split(".")[0] * 0 + c.split(".")[0])
    # baostock: sh.600000 -> 600000.SH
    df["code_std"] = [("sh." if c.startswith("sh.") else "sz.") + c[3:] for c in df["code"]]

    dates = sorted(df["date"].unique())
    idx = {d: i for i, d in enumerate(dates)}
    col = {c: j for j, c in enumerate(codes)}
    D, N = len(dates), len(codes)

    def grid(field):
        a = np.full((D, N), np.nan)
        for d, c, v in zip(df["date"], df["code_std"], df[field]):
            j = col.get(c)
            if j is None:
                continue
            a[idx[d], j] = v
        return a

    openp, high, low, close = grid("open"), grid("high"), grid("low"), grid("close")
    amount, isst = grid("amount"), grid("isST")
    np.savez_compressed(os.path.join(REF, "tail_panel.npz"),
                        dates=np.array([np.datetime64(d, "D") for d in dates]),
                        codes=np.array(codes),
                        open=openp, high=high, low=low, close=close,
                        amt=amount, is_st=isst)
    with open(os.path.join(REF, "tail_meta.json"), "w") as fh:
        json.dump({"start": str(dates[0]), "end": str(dates[-1]),
                   "n_dates": D, "n_codes": N,
                   "source": "baostock adjustflag=3 (unadjusted); frozen upstream"},
                  fh, indent=1)
    print(f"tail_panel.npz: {D} dates x {N} codes, {dates[0]}..{dates[-1]}")


if __name__ == "__main__":
    main()
