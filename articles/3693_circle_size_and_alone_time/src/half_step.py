"""3693 の確かめ：1分刻みを30秒刻みに変えると、値と向きがどれだけ動くか（会300回）

1分あたりの割合が同じになるよう、30秒の割合を 1−√(1−1分の割合) に直す。1分刻みも同じ300回で数え直し、横に並べる。
"""
import csv
import numpy as np
from common import hold_party, met_count, circle_size, mean_band, ratio_band, FIELD_SEED, RES

RUNS_HALF = 300
CASES = {"共通の場": {}, "20人": dict(people=20), "80人": dict(people=80), "抜ける4%": dict(leave=.04), "抜ける16%": dict(leave=.16),
         "抜ける32%": dict(leave=.32), "抜ける64%": dict(leave=.64), "5分ごとに案内": dict(host=5), "2分ごとに案内": dict(host=2),
         "声をかける割合30%": dict(act=.3), "声をかける割合80%": dict(act=.8)}


def count(f, people=40, leave=.08, act=.5, host=None):
    """f=1 は1分刻み、f=2 は30秒刻み"""
    q = lambda p: 1 - (1 - p) ** (1 / f)
    more = dict(host_every=host * f, extra_seed=3696) if host else {}
    p = hold_party(seed=FIELD_SEED, people=people, minutes=90 * f, runs=RUNS_HALF, leave=q(leave), act=q(act), split_p=q(.3), **more)
    met = lambda least: met_count(p["together"], None, least)
    top = np.argsort(-p["alone"], 1, kind="stable")[:, :people // 10]; m = met(f)
    v = {"alone_pct": mean_band(p["alone"].mean(1) * 100 / (90 * f)), "circle": ratio_band(*circle_size(p)), "met_one_step": mean_band(met(1).mean(1)),
         "met_1min": mean_band(m.mean(1)), "met_4min": mean_band(met(4 * f).mean(1)), "met_5min": mean_band(met(5 * f).mean(1)),
         "top_tenth_gap": mean_band(np.take_along_axis(m, top, 1).mean(1) - m.mean(1))}
    return {k + s: x for k, b in v.items() for s, x in zip(("", "_low", "_high"), b)}


if __name__ == "__main__":
    rows = [{"case": n, "step_sec": 60 // f, **{k: f"{x:.6f}" for k, x in count(f, **kw).items()}} for n, kw in CASES.items() for f in (1, 2)]
    with open(RES / "half_step.csv", "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
