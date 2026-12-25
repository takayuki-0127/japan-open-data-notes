"""3598 どの組も50cmの通り道をあけて敷くとき、入る枚数は、通り道をとなりと共に使う場合と、組ごとに別に取る場合とで、あけないときより何%ずつ減るのか？（敷物の場所取り）

共通の場（場の種3597）の芝生1,000枚で、敷物どうしの間を50cm以上（共に使う）・1m以上（別に取る）あけて満員まで敷く。
確かめ：端のない芝生、ふちにもあける、間30cm、守る組が一部のとき（乱数 [3598, 0]）、芝生の形、位置の刻み、場の作り直し5通り。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3598）"
REMAKE = [359701, 359702, 359703, 359704, 359705]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])


def cut(n, n0):
    """n0 から n への減り（%）と幅"""
    r, lo, hi = ratio_band(n, n0)
    return 100 * (1 - r), 100 * (1 - hi), 100 * (1 - lo)


class WishLawn(Lawn):
    """大きさの番号1の組だけが、まわりに50cmの通り道をほしがる芝生。どちらかの組がほしがる2枚の間を50cm以上あける"""
    wish = 5

    def _change(self, x, y, k, d):
        for j, c in enumerate(self.cover):
            g = self.wish if j or k else 0
            c[max(0, y - MAT - g + 1):y + MAT + g, max(0, x - MAT - g + 1):x + MAT + g] += d


def wish_run(u, w, share):
    """w が share より小さい組だけが通り道をほしがる。ほしがる組が入らなくなっても、ほしがらない組が入るうちは続ける。
    返り値：枚数、うちほしがる組の枚数、乱数を使い切っても終わらなかった回の数"""
    out, wish, left = [], [], 0
    for r, f in zip(u, w):
        lawn = WishLawn(sizes=((MAT, MAT), (MAT, MAT)))
        for v, g in zip(r, f):
            k = int(g < share)
            if not lawn.pick(lawn.free(k), v, k) and len(lawn.free(0)) == 0:
                break
        else:
            left += 1
        out.append(len(lawn.mats)); wish.append(sum(m[2] for m in lawn.mats))
    return np.array(out), np.array(wish), left


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    u = draw_field(); lawns = {g: [fill(r, gap=g) for r in u] for g in (0, 5, 10)}; n = {g: np.array([len(l.mats) for l in v]) for g, v in lawns.items()}
    n[3] = full_counts(u, gap=3); n0 = n[0]
    exp = lambda g: 100 * (1 - (MAT / (MAT + g)) ** 2)
    neat = lambda g: ((WIDTH + g) // (MAT + g)) * ((DEPTH + g) // (MAT + g))
    name = {3: "間30cm（共に使う）", 5: "間50cm（共に使う）", 10: "間1m（別に取る）"}
    out["main"] = {"no_path": mean_band(n0)}
    for g in (3, 5, 10):
        c = cut(n[g], n0); out["main"][f"gap{g}"] = {"name": name[g], "full": mean_band(n[g]), "cut_pct": c, "cut_mats": mean_band(n0 - n[g]), "expected_cut_pct": exp(g),
            "expected_minus_cut": exp(g) - c[0], "neat_rows": neat(g), "sd": float(n[g].std(ddof=1)), "min": int(n[g].min()), "max": int(n[g].max()), "runs_not_fewer": int((n[g] >= n0).sum())}
    a = full_counts(u, sizes=((25, 25),), width=305, depth=205)
    # 敷いた敷物どうしの間が、横か縦のどちらかで決めた幅以上あいているか
    def tight(lawn):
        p = np.array([m[:2] for m in lawn.mats]); d = np.abs(p[:, None] - p[None]).max(2) - MAT; np.fill_diagonal(d, 999); return int(d.min())
    out["same_as_bigger_mats"] = {"runs_equal": int((a == n[5]).sum()), "smallest_gap_10cm": {g: min(tight(l) for l in lawns[g]) for g in (0, 5, 10)}}
    print("main", round(time.time() - t0, 1), flush=True)

    w0 = full_counts(u, wrap=True); rows = [("30m×20m（主）", "あけない", RUNS, *mean_band(n0), "", "", "")]
    for g in (3, 5, 10):
        rows.append(("30m×20m（主）", name[g], RUNS, *mean_band(n[g]), *cut(n[g], n0)))
    rows.append(("端のない芝生", "あけない", RUNS, *mean_band(w0), "", "", ""))
    for g in (3, 5, 10):
        m = full_counts(u, gap=g, wrap=True); rows.append(("端のない芝生", name[g], RUNS, *mean_band(m), *cut(m, w0)))
    for g in (5, 10):
        m = full_counts(u, gap=g, width=WIDTH - 10, depth=DEPTH - 10); rows.append(("ふちにも50cmあける", name[g], RUNS, *mean_band(m), *cut(m, n0)))
    for nm, kw, k in (("40m×15m", dict(width=400, depth=150), 1), ("20m×30m", dict(width=200, depth=300), 1), ("刻み5cm", dict(width=600, depth=400, sizes=((40, 40),)), 2)):
        b = full_counts(u[:300], **kw); rows.append((nm, "あけない", 300, *mean_band(b), "", "", ""))
        for g in (5, 10):
            m = full_counts(u[:300], gap=g * k, **kw); rows.append((nm, name[g], 300, *mean_band(m), *cut(m, b)))
    keys = ("lawn", "path", "runs", "mean", "low", "high", "cut_pct", "cut_low", "cut_high"); out["cases"] = [dict(zip(keys, r)) for r in rows]
    print("cases", round(time.time() - t0, 1), flush=True)

    w = np.random.default_rng([3598, 0]).random((RUNS, DRAW)); wr = [(0, *mean_band(n0), 0., 0., 0., 0., 0., 0., 0., 0)]
    for s in (.25, .5, .75):
        m, k, left = wish_run(u, w, s); wr.append((s, *mean_band(m), *cut(m, n0), *(100 * v for v in ratio_band(n0 - m, n0 - n[5])), 100 * k.sum() / m.sum(), left))
    wr.append((1, *mean_band(n[5]), *cut(n[5], n0), 100., 100., 100., 100., 0))
    keys = ("share", "mean", "low", "high", "cut_pct", "cut_low", "cut_high", "of_all_pct", "of_all_low", "of_all_high", "wish_mats_pct", "runs_unfinished"); out["some_groups"] = [dict(zip(keys, r)) for r in wr]
    m = wish_run(u[:100], w[:100], 1.1)[0]; out["wish_all_equals_gap5_100runs"] = bool((m == n[5][:100]).all())
    ws = []
    for k in range(1, 6):
        uu = draw_field(REMAKE[k - 1]); b = full_counts(uu); p, q = full_counts(uu, gap=5), full_counts(uu, gap=10)
        h = wish_run(uu, np.random.default_rng([3598, 100 + k]).random((RUNS, DRAW)), .5)[0]
        ws.append((REMAKE[k - 1], b.mean(), p.mean(), q.mean(), cut(p, b)[0], cut(q, b)[0], 100 * ratio_band(b - h, b - p)[0]))
    keys = ("seed", "no_path", "shared", "separate", "cut_shared", "cut_separate", "half_groups_of_all_pct")
    out["remake"] = {"rows": [dict(zip(keys, map(float, r))) for r in ws], "range": {k: (float(min(c)), float(max(c))) for k, c in zip(keys[1:], list(zip(*ws))[1:])}}
    print("some", round(time.time() - t0, 1), flush=True)

    with open(RES / "a3598_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "cases.csv", ["lawn", "path", "runs", "mean", "low", "high", "cut_pct", "cut_low", "cut_high"], rows)
    wcsv(RES / "some_groups.csv", ["share", "mean", "low", "high", "cut_pct", "cut_low", "cut_high", "of_all_pct", "of_all_low", "of_all_high", "wish_mats_pct", "runs_unfinished"], wr)
    wcsv(RES / "remake.csv", keys, ws)
    wcsv(DATA / "full_per_run.csv", ["run", "no_path", "path_30cm", "path_50cm_shared", "path_1m_separate"], [(i + 1, *(int(n[g][i]) for g in (0, 3, 5, 10))) for i in range(RUNS)])
    wcsv(DATA / "run1_mats.csv", ["path", "order", "x_10cm", "y_10cm"], [(t, i + 1, x, y) for g, t in ((0, "none"), (5, "shared"), (10, "separate")) for i, (x, y, _) in enumerate(lawns[g][0].mats)])

    sty = {0: dict(fc=BLUE, ec=INK), 5: dict(fc=ORANGE, ec=INK), 10: dict(fc="white", ec=ORANGE, hatch="////")}
    lab = {0: "あけない", 5: "50cmを共に使う", 10: "50cmずつ別に取る"}
    # 図1：1回目の芝生3枚
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, g in zip(axes, (0, 5, 10)):
        for x, y, _ in lawns[g][0].mats:
            ax.add_patch(Rectangle((x / 10, y / 10), 2, 2, lw=.6, **sty[g]))
        ax.add_patch(Rectangle((0, 0), 30, 20, fill=False, ec=INK, lw=1.4)); ax.set_xlim(-.3, 30.3); ax.set_ylim(-.3, 20.3); ax.set_aspect("equal")
        ax.set_title(f"{lab[g]}：{len(lawns[g][0].mats)}枚"); ax.set_xlabel("横（m）")
    axes[0].set_ylabel("縦（m）"); fig.legend(handles=[Rectangle((0, 0), 1, 1, lw=.8, label=lab[g], **sty[g]) for g in (0, 5, 10)], ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.09))
    save(fig, "a3598_run1.png", SRC + "。1回目の芝生が満員になったところ", y=-.1)

    # 図2：入る枚数の減り。広さの見込みとの差
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); d = {(r[0], r[1]): r for r in rows}
    for i, g in enumerate((5, 10)):
        r = d["30m×20m（主）", name[g]]; q = d["端のない芝生", name[g]]
        ax.bar(i - .2, r[6], .36, lw=1.4, **sty[g]); ax.bar(i + .2, q[6], .36, color=GREEN)
        for x, v in ((i - .2, r), (i + .2, q)):
            ax.vlines(x, v[7], v[8], color=INK, lw=1.4); ax.text(x, v[6] / 2, f"{round_half_up(v[6], 2)}%", ha="center", fontsize=10.5, bbox=dict(fc="white", ec="none", pad=1.5))
        ax.hlines(exp(g), i - .42, i + .42, color=INK, ls=":", lw=2); ax.text(i + .44, exp(g), f"{round_half_up(exp(g), 2)}%", va="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["50cmを共に使う", "50cmずつ別に取る"]); ax.set_xlim(-.6, 1.75); ax.set_ylim(0, 74); ax.set_ylabel("あけないときからの減り（%）")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, label="30m×20m・共に使う", **sty[5]), Rectangle((0, 0), 1, 1, label="30m×20m・別に取る", **sty[10]), Rectangle((0, 0), 1, 1, color=GREEN, label="端のない芝生"), plt.Line2D([], [], color=INK, ls=":", lw=2, label="広さからの見込み")], frameon=False, ncol=2, loc="upper left", fontsize=9.5)
    ax.set_title("30m×20mの減りは広さの見込みより小さく、端がなければほぼ見込みどおり")
    save(fig, "a3598_cut.png", SRC + "。1,000回。細い線は平均の幅")

    # 図3：守る組の割合と減り
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = [100 * r[0] for r in wr]; y = [r[4] for r in wr]
    ax.plot([0, 100], [0, y[-1]], color=INK, ls=":", lw=1.5, label="割合のとおりに減ると見た線"); ax.plot(x, y, "o-", color=ORANGE, ms=7, label="数えた減り（50cmを共に使う）"); ax.vlines(x, [r[5] for r in wr], [r[6] for r in wr], color=INK, lw=1.2, zorder=3)
    for a, b in list(zip(x, y))[1:]:
        ax.text(a - 1, b + 1.6, f"{round_half_up(b, 2)}%", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xlabel("50cmの通り道をほしがる組の割合（%）"); ax.set_ylabel("あけないときからの減り（%）"); ax.set_ylim(0, 41); ax.set_xlim(-3, 106); ax.legend(frameon=False, loc="lower right")
    ax.set_title("半分の組がほしがるだけで、全員のときの約6割が減る")
    save(fig, "a3598_some_groups.png", SRC + "。どちらかの組がほしがる2枚の間を50cmあける")
    print("done", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
