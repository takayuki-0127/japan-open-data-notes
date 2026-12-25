"""3605 2.5m角の区画の線を引いて1区画に1枚ずつ敷くのと、線を引かずに好きに敷くのとで、150組が来るとき、
入る枚数が線ありで多いのは、3m角の組（4区画を使う）が何割より少ないときなのか？（敷物の場所取り）

2m角の組と3m角の組が、でたらめな順に来る。入らない組は帰り、次の組が来る。
線なし：2つの大きさの敷物を、入る位置の中からでたらめに敷く。線あり：2m角は空いた1区画、3m角は空いた2×2の区画に敷く。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from common import (Lawn, draw_field, field_check, rounded, round_half_up, mean_band, FIELD_EXPECTED, FIELD_SEED, RUNS, WIDTH, DEPTH,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, PURPLE)

NO = 3605
SEEDS = [FIELD_SEED, 359701, 359702, 359703, 359704, 359705]
GROUPS = 150
PLOT = 25                                       # 区画の1辺（1マス10cm。2.5m）
SHARES = [0, .04, .06, .08, .1, .12, .14, .16, .18, .2, .3, .4, .5]
REMAKE_SHARES = [.04, .06, .08, .1, .12, .14, .16, .18]
SRC = "出典：作成者が置いた架空のデータ（記事3605。共通の場の乱数の種 3597、来る順の乱数の種 3605）"


def order_big(k, groups, n_big, runs=RUNS):
    """groups 組のうち n_big 組が3m角。来る順はでたらめ。k=0 が主、1〜5 が作り直し"""
    w = np.random.default_rng([NO, 0 if k == 0 else 100 + k]).random((RUNS, groups))
    return (w.argsort(1) < n_big)[:runs]


def free_run(u, big, cell=1, **kw):
    """線なし。cell は1マス10cmを何等分するか。返り値：入った枚数・うち3m角・1回目の敷物"""
    n, n3, first = [], [], None
    for r, b in zip(u, big):
        lawn = Lawn(sizes=((20 * cell,) * 2, (30 * cell,) * 2), **kw)
        for v, k in zip(r, b):
            lawn.pick(lawn.free(int(k)), v, int(k))
        n.append(len(lawn.mats)); n3.append(sum(m[2] for m in lawn.mats))
        first = lawn.mats if first is None else first
    return np.array(n), np.array(n3), first


def line_run(u, big, cols=12, rows=8, corner=False):
    """線あり。corner=True なら、空いた区画のうち下の行の左から順に使う"""
    n, n3, first = [], [], None
    for r, b in zip(u, big):
        g = np.ones((rows, cols), bool); mats = []
        for v, k in zip(r, b):
            m = g[:-1, :-1] & g[1:, :-1] & g[:-1, 1:] & g[1:, 1:] if k else g
            f = np.flatnonzero(m)
            if len(f) == 0:
                continue
            y, x = divmod(int(f[0 if corner else int(v * len(f))]), m.shape[1]); s = 2 if k else 1
            g[y:y + s, x:x + s] = False; mats.append((x, y, int(k)))
        n.append(len(mats)); n3.append(sum(m[2] for m in mats))
        first = mats if first is None else first
    return np.array(n), np.array(n3), first


def area(n, n3):
    return 4 * n + 5 * n3                       # 2m角は4平方m、3m角は9平方m


def cross(shares, d):
    """差 d が正から0以下に変わる所を、となりの2点の間をまっすぐ結んで出す（%）。変わらなければ None"""
    for p, q, a, b in zip(shares, shares[1:], d, d[1:]):
        if a > 0 >= b:
            return 100 * (p + (q - p) * a / (a - b))
    return None


def r4(v):
    if isinstance(v, (list, tuple)):
        return [r4(i) for i in v]
    if isinstance(v, dict):
        return {k: r4(i) for k, i in v.items()}
    return round_half_up(v, 4) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, np.integer) else v)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join("" if v is None else str(v) for v in x.values()) + "\n")


def compare(u, big, corner=True):
    a, a3, am = line_run(u, big); b, b3, bm = free_run(u, big); aa, ba = area(a, a3), area(b, b3)
    d = {"lined": mean_band(a), "free": mean_band(b), "diff": mean_band(a - b), "lined_more_runs": int((a > b).sum()), "same_runs": int((a == b).sum()),
         "lined_m2": mean_band(aa), "free_m2": mean_band(ba), "diff_m2": mean_band(aa - ba), "lined_3m": float(a3.mean()), "free_3m": float(b3.mean())}
    if corner:
        c, c3, _ = line_run(u, big, corner=True)
        d |= {"corner": mean_band(c), "corner_diff": mean_band(c - b), "corner_m2": mean_band(area(c, c3)), "corner_diff_m2": mean_band(area(c, c3) - ba), "corner_3m": float(c3.mean())}
    return d, (a, b, am, bm)


def crossings(shares, table):
    return {name: cross(shares, [table[s][key][0] for s in shares]) for name, key in
            (("count", "diff"), ("m2", "diff_m2"), ("corner_count", "corner_diff"), ("corner_m2", "corner_diff_m2"))}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    u = draw_field(); tab, keep = {}, {}
    for s in SHARES:
        tab[s], keep[s] = compare(u, order_big(0, GROUPS, round(GROUPS * s)))
        print(s, tab[s]["diff"][0], tab[s]["diff_m2"][0], tab[s]["corner_diff"][0], flush=True)
    out["by_share"] = {f"{round(100 * s)}%": {"groups_3m": round(GROUPS * s)} | tab[s] for s in SHARES}
    out["crossing_pct"] = crossings(SHARES, tab)
    # 作り直し5通り
    re = []
    for k in range(1, 6):
        v = draw_field(SEEDS[k]); t = {s: compare(v, order_big(k, GROUPS, round(GROUPS * s)))[0] for s in REMAKE_SHARES}
        re.append((t, crossings(REMAKE_SHARES, t))); print("remake", k, re[-1][1], flush=True)
    out["remake"] = {"crossing_pct": {n: [min(c[n] for _, c in re), max(c[n] for _, c in re)] for n in out["crossing_pct"]},
                     "diff": {f"{round(100 * s)}%": [min(t[s]["diff"][0] for t, _ in re), max(t[s]["diff"][0] for t, _ in re)] for s in REMAKE_SHARES}}
    # 来る組の数（はじめの400回）
    out["by_groups"] = {}
    for g in (80, 100, 200, 300):
        e = {}
        for s in (.1, .2):
            big = order_big(0, g, round(g * s), 400); a, b = line_run(u[:400], big)[0], free_run(u[:400], big)[0]
            e[f"{round(100 * s)}%"] = {"lined": mean_band(a), "free": mean_band(b), "diff": mean_band(a - b)}
        out["by_groups"][str(g)] = e
    # 芝生の形40m×15m（区画は16×6で同じ96）と、刻み5cm（はじめの300回）
    out["by_setting"] = {}; sh = [.08, .12, .16, .2]
    for name, line, free in (("lawn_40x15", dict(cols=16, rows=6), dict(width=400, depth=150)), ("step_5cm", {}, dict(cell=2, width=600, depth=400))):
        e = {}
        for s in sh:
            big = order_big(0, GROUPS, round(GROUPS * s), 300); a, b = line_run(u[:300], big, **line)[0], free_run(u[:300], big, **free)[0]
            e[f"{round(100 * s)}%"] = {"lined": mean_band(a), "free": mean_band(b), "diff": mean_band(a - b)}
        e["crossing_pct"] = cross(sh, [e[f"{round(100 * s)}%"]["diff"][0] for s in sh]); out["by_setting"][name] = e
        print(name, e["crossing_pct"], flush=True)
    out = r4(out)
    with open(RES / "a3605_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = []
    for name, d in out["by_share"].items():
        x = {"share_3m": name}
        for k, v in d.items():
            x |= {k: v[0], k + "_low": v[1], k + "_high": v[2]} if isinstance(v, list) else {k: v}
        rows.append(x)
    wcsv(RES / "by_share.csv", rows)
    wcsv(RES / "remake.csv", [{"remake": k + 1} | {n + "_crossing_pct": r4(c[n]) for n in c} | {f"diff_{round(100 * s)}pct": r4(t[s]["diff"][0]) for s in REMAKE_SHARES}
                              | {f"diff_m2_{round(100 * s)}pct": r4(t[s]["diff_m2"][0]) for s in REMAKE_SHARES} for k, (t, c) in enumerate(re)])
    wcsv(DATA / "runs_at_16pct.csv", [{"run": i + 1, "lined": int(a), "free": int(b)} for i, (a, b) in enumerate(zip(*keep[.16][:2]))])

    # 図1：3m角の割合と、入る枚数・敷いた広さ
    x = [100 * s for s in SHARES]; fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, keys, yl, tt, cr, top in ((axes[0], ("free", "lined", "corner"), "入る枚数（枚）", "枚数で比べる", "count", 105),
                                      (axes[1], ("free_m2", "lined_m2", "corner_m2"), "敷いた広さ（平方m）", "敷いた広さで比べる", "m2", 420)):
        for key, c, ls, mk, lb in zip(keys, (BLUE, ORANGE, ORANGE), ("-", "-", "--"), ("o", "o", None), ("線なし", "線あり（区画はでたらめに選ぶ）", "線あり（隅の区画から順に使う）")):
            m = np.array([tab[s][key] for s in SHARES]); ax.plot(x, m[:, 0], color=c, ls=ls, marker=mk, ms=4, label=lb)
            ax.vlines(x, m[:, 1], m[:, 2], color=INK, lw=.8)
        v = out["crossing_pct"][cr]; ax.axvline(v, color=INK, ls=":", lw=1)
        ax.text(v + .8, top * .12, f"線なしと線あり（でたらめ）の\n入れかわり {round_half_up(v, 1)}%", fontsize=9)
        ax.set_xlim(-1, 52); ax.set_ylim(0, top); ax.set_xlabel("150組のうち、3m角の組の割合（%）"); ax.set_ylabel(yl); ax.set_title(tt)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, .22))
    fig.tight_layout(); save(fig, "a3605_count_and_area.png", SRC + "。1,000回の平均。縦の細い線は平均の95%の幅")

    # 図2：入れかわりの近く
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, yl, tt in ((axes[0], "diff", "線あり−線なし（枚）", "入る枚数の差"), (axes[1], "diff_m2", "線あり−線なし（平方m）", "敷いた広さの差")):
        for i, (t, _) in enumerate(re):
            ax.plot([100 * s for s in REMAKE_SHARES], [t[s][key][0] for s in REMAKE_SHARES], "o", color=GRAY, ms=4, label="作り直し5通り" if i == 0 else None)
        ss = [s for s in SHARES if .04 <= s <= .2]; m = np.array([tab[s][key] for s in ss]); xs = [100 * s for s in ss]
        ax.plot(xs, m[:, 0], "o-", color=ORANGE, ms=5, label="主な場"); ax.vlines(xs, m[:, 1], m[:, 2], color=INK, lw=1)
        ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(4, 21, 2)); ax.set_xlabel("3m角の組の割合（%）"); ax.set_ylabel(yl); ax.set_title(tt)
        ax.text(.02, .05, "0より下：線なしが多い", transform=ax.transAxes, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3605_near_crossing.png", SRC + "。線ありは区画をでたらめに選ぶ")

    # 図3：1回目の芝生（3m角16%）
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4)); am, bm = keep[.16][2:]
    for ax, mats, c, tt in ((axes[0], [(PLOT * x, PLOT * y, k) for x, y, k in am], ORANGE, "線あり"), (axes[1], bm, BLUE, "線なし")):
        ax.add_patch(Rectangle((0, 0), WIDTH, DEPTH, fc="white", ec=INK, lw=1.2))
        if tt == "線あり":
            ax.vlines(range(PLOT, WIDTH, PLOT), 0, DEPTH, color=GRAY, lw=.6); ax.hlines(range(PLOT, DEPTH, PLOT), 0, WIDTH, color=GRAY, lw=.6)
        for x0, y0, k in mats:
            ax.add_patch(Rectangle((x0, y0), 30 if k else 20, 30 if k else 20, fc=PURPLE if k else c, ec=INK, lw=.5))
        ax.set_xlim(-3, WIDTH + 3); ax.set_ylim(-3, DEPTH + 3); ax.set_aspect("equal"); ax.set_xticks(range(0, 301, 50), range(0, 31, 5)); ax.set_yticks(range(0, 201, 50), range(0, 21, 5))
        ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）"); n3 = sum(m[2] for m in mats)
        ax.set_title(f"{tt}：{len(mats)}枚（うち3m角 {n3}枚）", fontsize=12)
    fig.legend(handles=[Patch(fc=ORANGE, ec=INK, label="2m角（線あり）"), Patch(fc=BLUE, ec=INK, label="2m角（線なし）"), Patch(fc=PURPLE, ec=INK, label="3m角")],
               ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, .04), fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, 1)); save(fig, "a3605_lawn_from_above.png", SRC + "。1回目の芝生。150組のうち24組が3m角（16%）", y=-.05)


if __name__ == "__main__":
    main()
