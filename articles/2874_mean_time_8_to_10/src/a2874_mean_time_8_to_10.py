"""2874 謎1つの平均の時間が8分から10分へ2割5分延びると、全部解ける組の割合は何割減るのか？（謎解きの催し）

謎6つ・解ける割合9割・ヒントなし・60分。同じ組・同じ乱数のまま、1つの平均の時間だけを変える。場の種2865（場面の乱数は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import (RES, DATA, LIMIT, TEAMS, make_field, own_time, can_solve, play, solved, all_done, per_run, mean_band, ratio_band, q_inv,
                    save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

R = lambda x, n=4: c.round_half_up(x, n)
SRC = "出典：作成者が置いた架空のデータ（記事2874、場の乱数の種 2865）"


def band(v, k=1.0):
    """催しごとの値 v の平均と、500回の散らばりから出した幅（k 倍して返す）"""
    m, lo, hi = mean_band(v)
    return {"mean": R(k * m), "lo": R(k * lo), "hi": R(k * hi)}


pct = lambda x: band(per_run(x), 100)                             # 割合（%）
dif = lambda a, b: band(per_run(a) - per_run(b), 100)             # 割合の差（ポイント。同じ催しどうし）
run8 = lambda v: [R(100 * q_inv(v, q)) for q in (.1, .9)]         # 1回の催しの10%点・90%点


def base(F, n=c.N, mean=c.MEAN, p=c.P, sp=c.SKILL_P, st=c.SKILL_T, sd=c.SD_T, limit=LIMIT):
    """順に解く催し（ヒントなし）で、時間内に全部解けたか"""
    return all_done(play(own_time(F, n, mean, st, sd), can_solve(F, n, p, sp), limit=limit), limit)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for x in rows:
            f.write(",".join(str(v) for v in x) + "\n")


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok, flush=True)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(out):
    with open(RES / "a2874_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


sg = lambda v, n=2: f"{R(v, n):+.{n}f}".replace("-", "−")
err = lambda bs: [[b["mean"] - b["lo"] for b in bs], [b["hi"] - b["mean"] for b in bs]]


def cut(b, a):
    """a から b へ、割合が何%減ったか（催しを束にした引き直しの幅つき）"""
    m, lo, hi = ratio_band(per_run(b), per_run(a))
    return {"mean": R(100 * (1 - m)), "lo": R(100 * (1 - hi)), "hi": R(100 * (1 - lo))}


SETS = (("main", "主な場", {}), ("p1", "どの謎も解ける（割合10割）", dict(p=1)), ("st0", "腕前が時間に効かない", dict(st=0)), ("sd0.3", "謎ごとのばらつき0.3", dict(sd=.3)),
        ("sd0.7", "謎ごとのばらつき0.7", dict(sd=.7)), ("limit50", "制限時間50分", dict(limit=50)), ("limit70", "制限時間70分", dict(limit=70)), ("limit80", "制限時間80分", dict(limit=80)))


def main():
    t0 = time.time(); out = start(); F = make_field(); keep = {}; out["settings"] = {}
    for k, name, kw in SETS:
        a, b = base(F, 6, 8., **kw), base(F, 6, 10., **kw); keep[k] = (a, b)
        out["settings"][k] = {"name": name, "mean8": pct(a), "mean10": pct(b), "drop_points": dif(a, b), "cut_pct": cut(b, a)}
    a, b = keep["main"]; pa, pb = per_run(a), per_run(b); S = can_solve(F, 6).all(1)
    out["main_runs"] = {"mean8_q10_q90": run8(pa), "mean10_q10_q90": run8(pb), "cut_q10_q90": run8(1 - pb / pa)}
    out["why_not_all"] = {"has_unsolvable_pct": pct(~S), **{f"only_time_over_mean{m}": pct(S & ~x) for m, x in ((8, a), (10, b))}}
    print("settings", round(time.time() - t0, 1), flush=True)
    ms = [6., 7., 8., 9., 10., 11., 12.]; by = {m: base(F, 6, m) for m in ms}
    out["by_mean"] = [{"mean_min": m, "total_min": 6 * m, "all": pct(by[m]), **({"cut_from_1min_shorter": cut(by[m], by[m - 1])} if m > 6 else {})} for m in ms]
    out["same_25pct_longer"] = []
    for m in (6., 7., 8., 9.):
        y = base(F, 6, 1.25 * m); out["same_25pct_longer"].append({"from": m, "to": 1.25 * m, "before": pct(by[m]), "after": pct(y), "cut_pct": cut(y, by[m])})
    x, y = base(F, 8, 6.), base(F, 8, 7.5); out["eight_6_to_7.5"] = {"before": pct(x), "after": pct(y), "cut_pct": cut(y, x)}
    tot = {m: own_time(F, 6, m).sum(1) for m in (8., 10.)}
    out["total_time_if_all_solvable"] = {f"mean{m:.0f}": {"mean": band(per_run(v)), "median": R(q_inv(v, .5)), "within60_pct": pct(v <= LIMIT)} for m, v in tot.items()}
    out["remake"] = []
    for sd in (286501, 286502, 286503):
        G = make_field(sd); out["remake"].append({"seed": sd, "cut_pct": cut(base(G, 6, 10.), base(G, 6, 8.))})
    dump(out)
    wcsv(RES / "by_setting.csv", ["setting", "mean8_pct", "mean10_pct", "drop_points", "cut_pct", "cut_lo", "cut_hi"],
         [[v["name"], v["mean8"]["mean"], v["mean10"]["mean"], v["drop_points"]["mean"], *v["cut_pct"].values()] for v in out["settings"].values()])
    wcsv(RES / "by_mean.csv", ["mean_min", "all_pct", "lo", "hi"], [[v["mean_min"], *v["all"].values()] for v in out["by_mean"]])
    wcsv(DATA / "events_all_solved.csv", ["event", "mean8", "mean10"], [[i + 1, int(round(p * TEAMS)), int(round(q * TEAMS))] for i, (p, q) in enumerate(zip(pa, pb))])

    fig, ax = plt.subplots(figsize=(8, 4.6)); y = [v["all"]["mean"] for v in out["by_mean"]]
    ax.plot(ms, y, "-", color=LIGHT, lw=2.4); ax.plot(ms, y, "o", color=GRAY, ms=6); ax.plot([8, 10], [y[2], y[4]], "o", color=ORANGE, ms=10)
    for m, v in zip(ms, y):
        ax.text(m + .08, v + 1.6, f"{R(v, 2):.2f}%", fontsize=9.5, color=ORANGE if m in (8, 10) else INK)
    ax.set_xlim(5.7, 12.8); ax.set_ylim(0, 66); ax.set_xticks(ms); ax.set_xticklabels([f"{m:.0f}分\n（計{6 * m:.0f}分）" for m in ms], fontsize=9.5)
    ax.set_xlabel("謎1つの平均の時間（かっこの中は6つの合計の平均）"); ax.set_ylabel("60分で全部解けた組の割合（%）"); ax.set_title("平均6分から7分では少ししか減らず、8分を超えると減りが大きい")
    save(fig, "a2874_by_mean.png", SRC + "。謎6つ・解ける割合9割・ヒントなし", y=-.03)

    fig, ax = plt.subplots(figsize=(8.4, 4.6)); it = sorted(out["settings"].items(), key=lambda t: t[1]["cut_pct"]["mean"]); v = [q["cut_pct"] for _, q in it]
    ax.barh(range(len(it)), [q["mean"] for q in v], color=[ORANGE if k == "main" else LIGHT for k, _ in it], xerr=err(v), error_kw=dict(ecolor=INK, lw=1))
    for i, q in enumerate(v):
        ax.text(q["hi"] + .7, i, f"{R(q['mean'], 1):.1f}%", va="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=.5), zorder=3)
    ax.axvline(25, color=GRAY, ls="--", lw=1, zorder=0); ax.text(25.5, -.95, "時間の延びと同じ25%", fontsize=8.5, color=GRAY, va="center")
    ax.set_yticks(range(len(it))); ax.set_yticklabels([q["name"] for _, q in it], fontsize=9.5); ax.set_ylim(-1.4, len(it) - .4); ax.set_xlim(0, 52)
    ax.set_xlabel("平均8分から10分にしたときの、全部解けた組の割合の減り（%）"); ax.set_title("同じ2割5分の延びでも、減り方は制限時間で大きく変わる")
    save(fig, "a2874_cut_by_setting.png", SRC + "。黒い線は催しを束にした引き直しの幅", y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.4)); bins = np.arange(0, 151, 2.5)
    for m, cl in ((8., BLUE), (10., ORANGE)):
        w = out["total_time_if_all_solvable"][f"mean{m:.0f}"]["within60_pct"]["mean"]
        ax.hist(tot[m], bins=bins, weights=np.full(len(tot[m]), 100 / len(tot[m])), histtype="stepfilled", color=cl, alpha=.45, label=f"1つの平均{m:.0f}分：60分までに{R(w, 1):.1f}%")
    ax.set_xlim(0, 150); top = ax.get_ylim()[1] * 1.12; ax.set_ylim(0, top); ax.axvline(60, color=INK, lw=1.4, ls="--"); ax.text(61.5, top * .94, "制限時間60分", fontsize=9.5); ax.legend(frameon=False, loc="center right")
    ax.set_xlabel("6つの時間の合計（分。どの謎も解けると置いたとき）"); ax.set_ylabel("組の割合（%、2.5分ごと）"); ax.set_title("合計の時間の山が、60分の線の方へ動く")
    save(fig, "a2874_total_time.png", SRC + "。50万組。150分を超える組は枠の外", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
