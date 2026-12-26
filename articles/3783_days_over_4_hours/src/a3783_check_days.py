"""3783 の確かめ（1）：1日ずつ365日を数えた値と、作り直し5通り。重いので、主な計算（a3783_days_over_4_hours.py）と分けて流す。"""
import json, time
from scene import *

REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
ONE = (LINE,)


def main():
    t0 = time.time(); out = {}; say = lambda n: print(n, round(time.time() - t0), round(time.process_time()), flush=True)
    c = collect(every=1, lines=ONE); v = c["count"][LINE][np.abs(c["mean"] - MID) <= HALF + 1e-9]
    out["daily"] = {**points(c), "band": redraw(c), "min": float(v.min()), "all_year_pct": float(100 * (v >= 364.9).mean()), "mean": float(v.mean())}; say("1日ずつ")
    rm = [{"seed": s, **points(collect(seed=s, lines=ONE))} for s in REMAKE]; say("作り直し")
    out["remake"] = {"runs": rm, "range": {k: [min(r[k] for r in rm), max(r[k] for r in rm)] for k in ("p10", "p50", "p90", "diff")}}
    json.dump(out, open(RES / "a3783_check_days.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "remake.csv", rm); say("done")


if __name__ == "__main__":
    main()
