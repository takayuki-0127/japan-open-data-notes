"""3597 2m角の敷物がすき間なく150枚敷ける30m×20mの芝生に、来た組がでたらめな所へ敷いて動かさないと、何枚で新しい敷物が入らなくなるのか？（敷物の場所取り）

共通の場（場の種3597）の芝生1,000枚を満員まで敷き、入る枚数を数える。
確かめ：何か所か試して入らなければ帰る決まり（乱数 [3597, 1, 試す所]）、ふちの帯と内側、位置の刻み、芝生の形、端のない芝生、場の作り直し5通り。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3597）"
REMAKE = [359701, 359702, 359703, 359704, 359705]
TRIES = (10, 100, 1000, 10000, 20000, 100000)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])


def tries_full(u, tries, seed):
    """でたらめな位置を1組が tries か所まで試し、どこにも敷けなければ帰る。初めて帰る組が出たときの枚数。
    tries か所の中に敷ける位置が1つもない確率は (1−置ける割合)^tries（同じ所を2度試すこともある）"""
    rng = np.random.default_rng(seed); out = []
    for r in u:
        lawn = Lawn(); n = lawn.cover[0].size
        for v in r:
            spots = lawn.free(); p = len(spots) / n
            if rng.random() < (1 - p) ** tries or not lawn.pick(spots, v):
                break
        out.append(len(lawn.mats))
    return np.array(out)


def tries_by_hand(runs, tries, seed):
    """上と同じ決まりを、位置を1か所ずつ引いて、敷いてある敷物と1枚ずつ照らす素朴な作りで流す（照らし合わせ用）"""
    rng = np.random.default_rng(seed); out = []
    for _ in range(runs):
        mats = np.zeros((0, 2), int)
        while True:
            for _ in range(tries):
                p = np.array([rng.integers(0, WIDTH - MAT + 1), rng.integers(0, DEPTH - MAT + 1)])
                if not (np.abs(mats - p) < MAT).all(1).any():
                    mats = np.vstack([mats, p]); break
            else:
                break
        out.append(len(mats))
    return np.array(out)


def fill_by_hand(r):
    """満員までを、全部の位置と敷物を1枚ずつ照らし直す素朴な作りで流す（照らし合わせ用）"""
    yy, xx = np.divmod(np.arange((WIDTH - MAT + 1) * (DEPTH - MAT + 1)), WIDTH - MAT + 1); mats = []
    for v in r:
        ok = np.ones(len(xx), bool)
        for x, y in mats:
            ok &= (xx + MAT <= x) | (x + MAT <= xx) | (yy + MAT <= y) | (y + MAT <= yy)
        s = np.flatnonzero(ok)
        if len(s) == 0:
            return mats
        i = s[int(v * len(s))]; mats.append((int(xx[i]), int(yy[i])))


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    u = draw_field(); lawns = [fill(r) for r in u]; n = np.array([len(l.mats) for l in lawns])
    out["main"] = {"full": mean_band(n), "share_pct": tuple(100 * v / TILES for v in mean_band(n)), "gap_m2": 600 - 4 * n.mean(),
                   "gap_pct": 100 - 100 * n.mean() / TILES, "short_of_150": 150 - n.mean(),
                   "sd": float(n.std(ddof=1)), "q10": int(q_inv(n, .1)), "q90": int(q_inv(n, .9)), "min": int(n.min()), "max": int(n.max()),
                   "runs_reach_150": int((n >= TILES).sum()), "runs_80_to_85": int(((n >= 80) & (n <= 85)).sum())}
    # ふちから2mまでの帯と、その内側の、敷いた割合
    e, c = [], []
    for l in lawns:
        g = np.zeros((DEPTH, WIDTH), bool)
        for x, y, _ in l.mats:
            g[y:y + MAT, x:x + MAT] = True
        inn = g[20:-20, 20:-20]; c.append(100 * inn.mean()); e.append(100 * (g.sum() - inn.sum()) / (g.size - inn.size))
    e, c = np.array(e), np.array(c)
    out["edge"] = {"edge_pct": mean_band(e), "inner_pct": mean_band(c), "inner_minus_edge": mean_band(c - e),
                   "edge_area_pct": 100 * (1 - 160 * 260 / 60000), "runs_edge_not_lower": int((e >= c).sum())}
    out["by_hand"] = {"full_runs_1_to_3": [len(fill_by_hand(u[i])) for i in range(3)],
                      "same_places": all(fill_by_hand(u[i]) == [(x, y) for x, y, _ in lawns[i].mats] for i in range(3))}
    print("main", round(time.time() - t0, 1), flush=True)

    tr = []
    for t in TRIES:
        m = tries_full(u[:500], t, [FIELD_SEED, 1, t]); tr.append((t, *mean_band(m), float(m.std(ddof=1)), 100 * m.mean() / TILES))
    m = n[:500]; tr.append(("all", *mean_band(m), float(m.std(ddof=1)), 100 * m.mean() / TILES))
    out["tries"] = [dict(zip(("tries", "mean", "low", "high", "sd", "share_pct"), r)) for r in tr]
    out["tries_by_hand"] = {t: mean_band(tries_by_hand(500, t, [FIELD_SEED, 2, t])) for t in (10, 100)}
    print("tries", round(time.time() - t0, 1), flush=True)

    cases = [("主な場（10cm刻み・30m×20m）", RUNS, n)]
    for name, f in (("刻み20cm", 2), ("刻み5cm", .5), ("刻み2.5cm", .25)):
        cases.append((name, 300, full_counts(u[:300], sizes=((int(20 / f),) * 2,), width=int(300 / f), depth=int(200 / f))))
    for name, w, d in (("芝生40m×15m", 400, 150), ("芝生60m×10m", 600, 100)):
        cases.append((name, RUNS, full_counts(u, width=w, depth=d)))
    cases.append(("端のない芝生", RUNS, full_counts(u, wrap=True)))
    rows = [(a, k, *mean_band(m), 100 * m.mean() / TILES, int(m.min()), int(m.max())) for a, k, m in cases]
    out["cases"] = [dict(zip(("case", "runs", "mean", "low", "high", "share_pct", "min", "max"), r)) for r in rows]
    out["main_first_300"] = mean_band(n[:300])
    re = [(s, *mean_band(full_counts(draw_field(s)))) for s in REMAKE]
    out["remake"] = {"rows": re, "min": min(r[1] for r in re), "max": max(r[1] for r in re)}
    print("cases", round(time.time() - t0, 1), flush=True)

    with open(RES / "a3597_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "tries.csv", ["tries", "mean", "low", "high", "sd", "share_pct"], tr)
    wcsv(RES / "cases.csv", ["case", "runs", "mean", "low", "high", "share_pct", "min", "max"], rows)
    wcsv(RES / "remake.csv", ["seed", "mean", "low", "high"], re)
    wcsv(DATA / "full_per_run.csv", ["run", "full", "edge_pct", "inner_pct"], [(i + 1, int(n[i]), e[i], c[i]) for i in range(RUNS)])
    wcsv(DATA / "run1_mats.csv", ["order", "x_10cm", "y_10cm"], [(i + 1, x, y) for i, (x, y, _) in enumerate(lawns[0].mats)])

    # 図1：1回目の、満員の芝生
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for x, y, _ in lawns[0].mats:
        ax.add_patch(Rectangle((x / 10, y / 10), 2, 2, fc=BLUE, ec=INK, lw=.6))
    ax.add_patch(Rectangle((0, 0), 30, 20, fill=False, ec=INK, lw=1.5)); ax.set_xlim(-.3, 30.3); ax.set_ylim(-.3, 20.3); ax.set_aspect("equal")
    ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）"); ax.set_title(f"1回目の芝生は{n[0]}枚で満員になった（すき間なく敷けば150枚）")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=BLUE, ec=INK, lw=.6, label="2m角の敷物")], loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False)
    save(fig, "a3597_run1.png", SRC + "。白い所は、2m角がもう1枚も入らないすき間")

    # 図2：1,000回の満員の枚数
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); k = np.arange(n.min(), n.max() + 1)
    ax.bar(k, [(n == i).sum() for i in k], color=LIGHT, width=.85, label="1,000回の1回ずつ")
    ax.axvline(n.mean(), color=BLUE, lw=2, label=f"平均 {round_half_up(n.mean(), 2)}枚"); ax.axvline(TILES, color=INK, ls=":", lw=1.8, label="すき間なく敷いた150枚")
    ax.set_xlim(60, 155); ax.set_xlabel("満員になったときの枚数"); ax.set_ylabel("回の数"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.66, 1))
    ax.set_title("どの回も74〜92枚で満員になり、150枚には届かない")
    save(fig, "a3597_hist.png", SRC + "。芝生30m×20m、2m角、10cm刻み")

    # 図3：何か所試すかで変わる枚数
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); x = np.arange(len(tr)); y = np.array([r[1] for r in tr])
    ax.vlines(x, [r[2] for r in tr], [r[3] for r in tr], color=INK, lw=1.2, zorder=3)
    ax.plot(x[:-1], y[:-1], "o-", color=BLUE, mfc="white", ms=8, label="その数だけ試して、入らなければ帰る"); ax.plot(x[-1:], y[-1:], "o", color=BLUE, ms=9, label="入る所が全部分かる（主な場）")
    for a, b in zip(x, y):
        ax.text(a - (.12 if a == 0 else 0), b + 5, f"{round_half_up(b, 1)}枚", ha="center", fontsize=9.5)
    ax.axhline(TILES, color=INK, ls=":", lw=1.5, label="すき間なく敷いた150枚")
    ax.set_xticks(x); ax.set_xticklabels(["10か所", "100か所", "1,000か所", "1万か所", "2万か所", "10万か所", "全部"]); ax.set_ylim(0, 160); ax.set_xlim(-.6, 6.4)
    ax.set_xlabel("1組が試す所の数"); ax.set_ylabel("初めて敷けない組が出たときの枚数"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("「入らない」の決め方で、満員の枚数は大きく変わる")
    save(fig, "a3597_tries.png", SRC + "。はじめの500回の平均。縦の細い線は平均の幅（点より短い）")

    # 図4：決まりを変えた枚数
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); yy = np.arange(len(rows))[::-1]
    ax.barh(yy, [r[2] for r in rows], color=[BLUE] + [GRAY] * 5 + [GREEN], height=.62); ax.hlines(yy, [r[3] for r in rows], [r[4] for r in rows], color=INK, lw=1.5)
    for a, r in zip(yy, rows):
        ax.text(r[4] + 1.5, a, f"{round_half_up(r[2], 2)}枚", va="center", fontsize=9.5)
    ax.axvline(TILES, color=INK, ls=":", lw=1.5); ax.text(TILES - 1.5, yy[0], "150枚", ha="right", va="center", fontsize=9.5)
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 158); ax.set_xlabel("満員になったときの枚数（平均）")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=q, label=l) for q, l in ((BLUE, "主な場"), (GRAY, "刻み・形を変えた場"), (GREEN, "端のない芝生"))], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.45, -.14), fontsize=9.5)
    ax.set_title("刻みと形を変えても、80枚台にとどまる")
    save(fig, "a3597_cases.png", SRC + "。刻みを変えた3つは300回、ほかは1,000回。細い線は平均の幅", y=-.1)
    print("done", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
