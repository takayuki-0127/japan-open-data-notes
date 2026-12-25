"""3600 組の全員が端やほかの敷物にぴったり付けて敷くと増える枚数のうち、半分の組だけがそうしたときに増えるのは何割なのか？（敷物の場所取り）

共通の場（場の種3597）の芝生1,000枚で、乱数 [3600, 0] が割合より小さい組だけが、付けて敷ける位置から同じ確率で1つ選んで満員まで敷く。
確かめ：付ける組の割合、横と縦の両方で付ける決まり、芝生の形、位置の刻み、場の作り直し5通り（付ける組の乱数は [3600, 101〜105]）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3600）"
REMAKE = [359701, 359702, 359703, 359704, 359705]
SHARES = (0, .1, .25, .5, .75, .9, 1)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])


def attach_one(r, f, share, sides=1, **kw):
    """f が share より小さい組だけが付けて敷く。sides=1 は横か縦のどちらか、2 は両方で付く位置から選ぶ。
    付けて敷ける位置がなければ、敷ける位置の全部から選ぶ。返り値：芝生と、付く位置がなかった組の数"""
    lawn = Lawn(**kw); none = 0
    for v, g in zip(r, f):
        s = lawn.free()
        if len(s) == 0:
            return lawn, none
        if g < share:
            t = lawn.touching(0, sides)
            if len(t):
                s = t
            else:
                none += 1
        lawn.pick(s, v)
    raise RuntimeError("乱数が足りない")


def attach(u, w, share, sides=1, **kw):
    out = [attach_one(r, f, share, sides, **kw) for r, f in zip(u, w)]
    return np.array([len(l.mats) for l, _ in out]), sum(k for _, k in out)


def pct(a, b):
    return tuple(100 * v for v in ratio_band(a, b))


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    u = draw_field(); w = np.random.default_rng([3600, 0]).random((RUNS, 200)); keep, rows = {}, []
    for sd in (1, 2):
        for s in SHARES:
            keep[sd, s], none = (keep[1, 0], 0) if sd == 2 and s == 0 else attach(u, w, s, sd); out[f"no_touching_spot_sides{sd}_{s}"] = none
        n0, n1 = keep[sd, 0], keep[sd, 1]
        for s in SHARES:
            n = keep[sd, s]; rows.append((sd, s, *mean_band(n), *mean_band(n - n0), *pct(n - n0, n1 - n0), int((n <= n0).sum())))
        print("sides", sd, round(time.time() - t0, 1), flush=True)
    rk = ("sides", "share", "mean", "low", "high", "gain", "gain_low", "gain_high", "of_all_pct", "of_all_low", "of_all_high", "runs_not_more"); out["shares"] = [dict(zip(rk, r)) for r in rows]
    n0, h, n1, h2 = keep[1, 0], keep[1, .5], keep[1, 1], keep[2, .5]
    out["main"] = {"none": mean_band(n0), "half": mean_band(h), "all": mean_band(n1), "gain_half": mean_band(h - n0), "gain_all": mean_band(n1 - n0), "half_of_all_pct": pct(h - n0, n1 - n0),
                   "last_half_pct": 100 - pct(h - n0, n1 - n0)[0], "last_tenth_pct": 100 - pct(keep[1, .9] - n0, n1 - n0)[0], "runs_half_not_more": int((h <= n0).sum()), "runs_all_not_more": int((n1 <= n0).sum()),
                   "both_half": mean_band(h2), "both_all_min": int(keep[2, 1].min()), "both_all_max": int(keep[2, 1].max()), "both_half_of_all_pct": pct(h2 - n0, keep[2, 1] - n0),
                   "both_last_tenth_pct": 100 - pct(keep[2, .9] - n0, keep[2, 1] - n0)[0], "both_90_mean": float(keep[2, .9].mean()), "both_half_max": int(h2.max())}
    # 付けて敷いた組の位置が、本当に付いているか：敷いた時点で、ふちか先に敷いた敷物と辺を接しているか
    bad = 0
    for i in range(50):
        for sd in (1, 2):
            m = attach_one(u[i], w[i], 1, sd)[0].mats
            for j, (x, y, _) in enumerate(m):
                p = np.array([q[:2] for q in m[:j]]).reshape(-1, 2); dx, dy = p[:, 0] - x, p[:, 1] - y
                a = x in (0, WIDTH - MAT) or bool(((abs(dx) == MAT) & (abs(dy) < MAT)).any()); b = y in (0, DEPTH - MAT) or bool(((abs(dy) == MAT) & (abs(dx) < MAT)).any())
                bad += not ((a or b) if sd == 1 else (a and b))
    out["touch_check_50runs_bad"] = bad

    ca = []
    for nm, runs, kw in (("芝生40m×15m", 300, dict(width=400, depth=150)), ("芝生20m×30m", 300, dict(width=200, depth=300)), ("刻み5cm", 200, dict(width=600, depth=400, sizes=((40, 40),)))):
        z = full_counts(u[:runs], **kw)
        for sd in (1, 2):
            a, b = (attach(u[:runs], w[:runs], s, sd, **kw)[0] for s in (.5, 1)); ca.append((nm, runs, sd, z.mean(), a.mean(), b.mean(), int(b.min()), int(b.max()), *pct(a - z, b - z)))
        print(nm, round(time.time() - t0, 1), flush=True)
    ck = ("case", "runs", "sides", "none", "half", "all", "all_min", "all_max", "of_all_pct", "of_all_low", "of_all_high"); out["cases"] = [dict(zip(ck, map(lambda v: v if isinstance(v, (str, int)) else float(v), r))) for r in ca]

    re = []
    for k in range(1, 6):
        uu = draw_field(REMAKE[k - 1]); ww = np.random.default_rng([3600, 100 + k]).random((RUNS, 200)); z = full_counts(uu); a, b = (attach(uu, ww, s)[0] for s in (.5, 1)); c, d = (attach(uu, ww, s, 2)[0] for s in (.5, 1))
        re.append((REMAKE[k - 1], z.mean(), a.mean(), b.mean(), pct(a - z, b - z)[0], c.mean(), d.mean(), pct(c - z, d - z)[0]))
    ek = ("seed", "none", "half", "all", "of_all_pct", "both_half", "both_all", "both_of_all_pct"); out["remake"] = {"rows": [dict(zip(ek, map(float, r))) for r in re], "range": {k: (float(min(c)), float(max(c))) for k, c in list(zip(ek, zip(*re)))[1:]}}
    print("remake", round(time.time() - t0, 1), flush=True)

    with open(RES / "a3600_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "shares.csv", rk, rows); wcsv(RES / "cases.csv", ck, ca); wcsv(RES / "remake.csv", ek, re)
    wcsv(DATA / "full_per_run.csv", ["run", "none", "half", "all", "half_both_sides", "all_both_sides"], [(i + 1, *(int(v[i]) for v in (n0, h, n1, h2, keep[2, 1]))) for i in range(RUNS)])
    pics = [("付けて敷く組なし", 0, 1), ("半分の組が付ける", .5, 1), ("全員が付ける", 1, 1)]; got1 = [attach_one(u[0], w[0], s, sd)[0].mats for _, s, sd in pics]
    wcsv(DATA / "run1_mats.csv", ["share", "order", "x_10cm", "y_10cm", "attached_group"], [(s, i + 1, x, y, int(w[0, i] < s)) for (_, s, _), m in zip(pics, got1) for i, (x, y, _) in enumerate(m)])

    # 図1：1回目の芝生3枚
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (t, s, _), m in zip(axes, pics, got1):
        for i, (x, y, _) in enumerate(m):
            ax.add_patch(Rectangle((x / 10, y / 10), 2, 2, fc=ORANGE if w[0, i] < s else BLUE, ec=INK, lw=.6))
        ax.add_patch(Rectangle((0, 0), 30, 20, fill=False, ec=INK, lw=1.4)); ax.set_xlim(-.3, 30.3); ax.set_ylim(-.3, 20.3); ax.set_aspect("equal"); ax.set_title(f"{t}：{len(m)}枚"); ax.set_xlabel("横（m）")
    axes[0].set_ylabel("縦（m）"); fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=q, ec=INK, lw=.6, label=l) for q, l in ((BLUE, "好きな所に敷いた組"), (ORANGE, "横か縦でぴったり付けて敷いた組"))], ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.09))
    save(fig, "a3600_run1.png", SRC + "。1回目の芝生が満員になったところ", y=-.1)

    # 図2：付ける組の割合と、増える分のうち何%か
    fig, ax = plt.subplots(figsize=(8.5, 4.8)); x = [100 * s for s in SHARES]
    ax.plot([0, 100], [0, 100], color=INK, ls=":", lw=1.5, label="割合のとおりに増えると見た線")
    for sd, ls, l, dx, dy in ((1, "-", "横か縦のどちらかで付ける（主）", -4.5, 5), (2, "--", "横と縦の両方で付ける", 5.5, -7)):
        r = [q for q in rows if q[0] == sd]; ax.plot(x, [q[8] for q in r], "o", ls=ls, color=ORANGE, ms=6, lw=2, label=l); ax.vlines(x, [q[9] for q in r], [q[10] for q in r], color=INK, lw=1.2, zorder=3)
        for a, q in zip(x, r):
            if a in (25, 50, 75, 90):
                ax.text(a + dx, q[8] + dy, f"{round_half_up(q[8], 1)}%", ha="center", va="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=.5), zorder=2.5)
    ax.set_xticks(x); ax.set_xlabel("付けて敷く組の割合（%）"); ax.set_ylabel("全員のときに増える枚数を100とした増え"); ax.set_ylim(-2, 108); ax.legend(frameon=False, loc="upper left")
    ax.set_title("半分の組では、増える分の半分に届かない")
    save(fig, "a3600_shares.png", SRC + "。1,000回。黒く短い縦線は幅")

    # 図3：満員の枚数
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); val = [("だれも\n付けない", n0, BLUE, {}), ("半分が付ける\n（横か縦）", h, ORANGE, {}), ("全員が付ける\n（横か縦）", n1, ORANGE, {}), ("半分が付ける\n（両方）", h2, "white", dict(ec=ORANGE, ls="--", lw=1.6)), ("全員が付ける\n（両方）", keep[2, 1], "white", dict(ec=ORANGE, ls="--", lw=1.6))]
    for i, (_, v, q, kw) in enumerate(val):
        m = mean_band(v); ax.bar(i, m[0], color=q, width=.6, **kw); ax.vlines(i, m[1], m[2], color=INK, lw=1.4); ax.text(i, m[0] + 3, f"{round_half_up(m[0], 2):g}枚", ha="center", fontsize=10)
    ax.axhline(n0.mean(), color=BLUE, lw=1, ls=":"); ax.set_xticks(range(5)); ax.set_xticklabels([v[0] for v in val]); ax.set_ylim(0, 168); ax.set_ylabel("満員になったときの枚数（平均）")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=BLUE, label="だれも付けない（点線はその高さ）"), Rectangle((0, 0), 1, 1, fc=ORANGE, label="横か縦のどちらかで付ける"), Rectangle((0, 0), 1, 1, fc="white", ec=ORANGE, ls="--", lw=1.6, label="横と縦の両方で付ける")], frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("両方で付ける決まりは、全員がそろって初めて150枚になる")
    save(fig, "a3600_counts.png", SRC + "。1,000回。芝生の辺が2mで割り切れるので、右端は150枚ちょうど（作りどおり）")
    print("done", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
