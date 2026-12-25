"""3691 12か所のうち6卓が埋まった時点で、離れた卓から埋めるのと端の列から詰めて埋めるのとの、まわりの声の差（会場の話し声）

3m間隔で横4列・縦3行の12か所。同じ離れ方の卓が並んだときの選び方に、この場面の乱数（種3691）を使う。
"""
import csv, json, math
from common import *

SETTINGS = {"上げ方4割": {"slope": 0.4}, "上げ方6割": {"slope": 0.6}, "上げ始め50デシベル": {"start": 50.0},
            "はね返る声が2倍": {"even_at": EVEN_AT / 2 ** 0.5}, "はね返る声が半分": {"even_at": EVEN_AT * 2 ** 0.5},
            "卓の間1.7m": {"gap": 1.7}, "相手まで0.7m": {"listen": 0.7}, "部屋18m×12m": {"size": (18.0, 12.0)}}
BASE = dict(slope=SLOPE, start=START, even_at=EVEN_AT, gap=GAP, listen=LISTEN, size=SIZE)
REMAKE = (1, 2, 3, 4, 5)                             # 作り直し5通り：場の種 368101〜368105、場面の乱数の2つ目の数 101〜105
SRC = "出典：作成者が置いた架空の会場（乱数の種 3681）"


class Room:
    """1つの置き方の部屋2,000通り。k は作り直しの番号（0なら主な場）、kw で置き方を1つだけ変える"""
    def __init__(self, k=0, **kw):
        self.c = {**BASE, **kw}; self.k = k; self.u = draw_field(368100 + k if k else FIELD_SEED)

    def rng(self, article):
        return np.random.default_rng([article, 100 + self.k if self.k else 0])

    def lay(self, n, wider=0.0):
        return place_tables(self.u, n, self.c["gap"] + wider, self.c["size"])

    def run(self, xy, **kw):
        return settle(reach(xy, xy, self.c["even_at"]), **{"slope": self.c["slope"], "start": self.c["start"], **kw})

    def heard(self, a, v, line=LINE, listen=None):
        """部屋ごとの、聞こえる卓の割合（%）"""
        return heard(a, v, line, self.c["listen"] if listen is None else listen).mean(1) * 100


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def dump(path, out):
    with open(path, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def bands(d):
    """部屋ごとの値の列 → [平均, 幅の下, 幅の上]"""
    return {k: list(mean_band(x)) for k, x in d.items()}


def others(scene):
    """作り直し5通りと、置き方8通りの平均"""
    mean = lambda d: {k: float(np.mean(x)) for k, x in d.items()}
    re = {str(368100 + k): mean(scene(Room(k))) for k in REMAKE}
    keys = next(iter(re.values())).keys()
    return {"remake": re, "remake_span": {k: [min(r[k] for r in re.values()), max(r[k] for r in re.values())] for k in keys},
            "cases": {n: mean(scene(Room(**kw))) for n, kw in SETTINGS.items()}}


def num(x, nd=1):
    return f"{round_half_up(x, nd):,.{nd}f}"


def by_hand(xy, slope):
    """別の作り：1つの部屋を、卓を1つずつ足し算して解く。slope は卓ごとの上げ方。返り値：まわりの声・話し声"""
    n = len(xy); voice = [QUIET] * n
    for _ in range(80):
        around = []
        for i in range(n):
            s = 0.0
            for j in range(n):
                if j != i:
                    d2 = (xy[i][0] - xy[j][0]) ** 2 + (xy[i][1] - xy[j][1]) ** 2
                    s += 10 ** (voice[j] / 10) * (1 / d2 + 1 / EVEN_AT ** 2)
            around.append(10 * math.log10(s))
        voice = [min(QUIET + slope[i] * max(around[i] - START, 0), CAP) for i in range(n)]
    return around, voice


def err(ax, x, t, **kw):
    ax.errorbar(x, t[0], [[t[0] - t[1]], [t[2] - t[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3, **kw)

from itertools import combinations


def grid(r, s=3.0, rows=3, cols=4):
    """部屋の真ん中に合わせた、横4列・縦3行の場所。0〜2番が左の列、3〜5番が次の列"""
    W, H = r.c["size"]
    return np.array([[W / 2 + (i - (cols - 1) / 2) * s, H / 2 + (j - (rows - 1) / 2) * s] for i in range(cols) for j in range(rows)])


def order_far(p, n, choose):
    """左の角の卓から始め、もう埋まった卓からいちばん離れた卓を次に選ぶ。同じ離れ方の卓からは choose で1つ選ぶ"""
    done = [0]
    while len(done) < n:
        d = np.round(((p[:, None] - p[None, done]) ** 2).sum(2).min(1), 9); d[done] = -1; done.append(int(choose(np.flatnonzero(d == d.max()))))
    return done


def orders(r, p):
    rng = r.rng(3691)
    return np.array([order_far(p, 12, rng.choice) for _ in range(ROOMS)])


def scene(r):
    p = grid(r); far = orders(r, p); A = r.run(p[far[:, :6]]); B = r.run(p[:6][None])
    return {"far": A[0].mean(1), "end": np.full(ROOMS, B[0].mean()), "gap": B[0].mean() - A[0].mean(1), "far_heard": r.heard(*A), "end_heard": np.full(ROOMS, r.heard(*B)[0])}


def main():
    out = {"field_check": check()}; r = Room(); p = grid(r); far = orders(r, p); o = scene(r); out["main"] = bands(o)
    out["main"]["gap_ends"] = [float(o["gap"].min()), float(o["gap"].max())]; by = {}; hist = None
    for k in range(2, 13):
        A = r.run(p[far[:, :k]]); B = r.run(p[:k][None]); g = B[0].mean() - A[0].mean(1); S = np.array(list(combinations(range(12), k))); a = r.run(p[S])[0].mean(1)
        by[str(k)] = {"far": list(mean_band(A[0].mean(1))), "end": float(B[0].mean()), "gap": list(mean_band(g)), "gap_min": float(g.min()), "gap_max": float(g.max()), "ways": len(S), "all_min": float(a.min()), "all_median": float(q_inv(a, .5)), "all_max": float(a.max()),
                      "end_is_highest": bool(B[0].mean() >= a.max() - 1e-9), "ways_same_as_highest": int((a >= a.max() - 1e-9).sum()), "highest_one_table": float(max(A[0].max(), B[0].max())),
                      "heard": {f"{l:g}": [float(r.heard(*A, l).mean()), float(r.heard(*B, l)[0])] for l in (2., 3., 4.)}}
        if k == 6: hist = a; ways = S
    out["by_filled"] = by; out["limit_around"] = float(limit_around())
    lows = o["far"] <= hist.min() + 1e-9; out["far_reaches_lowest_pct"] = 100 * float(lows.mean()); out["far_different_values"] = int(len(np.unique(np.round(o["far"], 6)))); out["ways_below_far_mean"] = int((hist < out["main"]["far"][0]).sum())
    f0 = order_far(p, 12, lambda c: c[0]); out["smallest_number_first_gap"] = float(o["end"][0] - r.run(p[f0[:6]][None])[0].mean())
    out["no_raise_gap"] = list(mean_band(r.run(p[:6][None], slope=0.)[0].mean() - r.run(p[far[:, :6]], slope=0.)[0].mean(1)))
    rows = [i * 3 + j for j in range(3) for i in range(4)]; out["from_side_row"] = float(r.run(p[rows[:6]][None])[0].mean())
    jit = (np.random.default_rng([3691, 1]).random((ROOMS, 12, 2)) - .5) * .5; P = p[None] + jit
    out["shifted_gap"] = list(mean_band(r.run(P[:, :6])[0].mean(1) - r.run(np.take_along_axis(P, far[:, :6, None], 1))[0].mean(1)))
    out |= others(scene)
    worst = 0.0; A = r.run(p[far[:100, :6]])[0]
    for i in range(100):
        worst = max(worst, float(np.abs(np.array(by_hand(p[far[i, :6]].tolist(), [SLOPE] * 6)[0]) - A[i]).max()))
    worst = max(worst, float(np.abs(np.array(by_hand(p[:6].tolist(), [SLOPE] * 6)[0]) - r.run(p[:6][None])[0][0]).max()))
    out["by_hand"] = {"orders": 100, "around_gap_under_1e-8": worst < 1e-8}; assert worst < 1e-8
    dump(RES / "a3691_main.json", out)
    write_csv(RES / "by_filled.csv", [dict(filled=int(k), far=x["far"][0], end=x["end"], gap=x["gap"][0], gap_min=x["gap_min"], gap_max=x["gap_max"], ways=x["ways"], all_min=x["all_min"], all_median=x["all_median"], all_max=x["all_max"], far_heard_line2=x["heard"]["2"][0], end_heard_line2=x["heard"]["2"][1], far_heard=x["heard"]["3"][0], end_heard=x["heard"]["3"][1], far_heard_line4=x["heard"]["4"][0], end_heard_line4=x["heard"]["4"][1]) for k, x in by.items()])
    write_csv(RES / "cases.csv", [dict(name="主な場", **{k: out["main"][k][0] for k in o})] + [dict(name=k, **x) for k, x in out["cases"].items()] + [dict(name=f"作り直し（種 {k}）", **x) for k, x in out["remake"].items()])
    write_csv(DATA / "all_ways_6.csv", [dict(places="-".join(str(j + 1) for j in s), around_db=float(x)) for s, x in zip(ways.tolist(), hist)])
    write_csv(DATA / "orders_far.csv", [dict(no=i + 1, order="-".join(str(j + 1) for j in far[i]), around_db_6=float(o["far"][i])) for i in range(ROOMS)])

    # 図1：場所と埋める順
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.3)); fig.subplots_adjust(wspace=.12)
    for z, s, c_, n, t in ((axs[0], far[0], BLUE, "離れた卓から（1つ目の順）", o["far"][0]), (axs[1], np.arange(12), ORANGE, "端の列から詰める", o["end"][0])):
        z.add_patch(plt.Rectangle((0, 0), *SIZE, fill=False, ec=INK, lw=1.2))
        for k, j in enumerate(s):
            z.add_patch(plt.Circle(p[j], .55, fc=c_ if k < 6 else "white", ec=c_ if k < 6 else GRAY, lw=1.4)); z.text(*p[j], str(k + 1) if k < 6 else "", ha="center", va="center", color="white", fontsize=12)
        z.set_xlim(-.2, 15.2); z.set_ylim(-.2, 10.2); z.set_aspect("equal"); z.set_xticks(range(0, 16, 5)); z.set_yticks(range(0, 11, 5)); z.set_xlabel("横（m）"); z.spines[["left", "bottom"]].set_visible(False); z.set_title(f"{n}：{num(t)}デシベル", fontsize=11.5)
    axs[0].set_ylabel("縦（m）"); fig.suptitle("6卓が埋まった時点（数字は埋めた順、白い丸は空いた卓）", fontsize=12.5, y=1.0)
    save(fig, "a3691_places.png", SRC + "。丸は見やすい大きさで描いた。デシベルは6卓のまわりの声の平均")

    # 図2：埋まった数ごと
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.8, 6.6), sharex=True, height_ratios=[2.3, 1]); fig.subplots_adjust(hspace=.12); ks = range(2, 13)
    e, f = [by[str(k)]["end"] for k in ks], [by[str(k)]["far"][0] for k in ks]
    ax.plot(ks, e, "s-", color=ORANGE, label="端の列から詰める"); ax.plot(ks, f, "o-", color=BLUE, label="離れた卓から"); ax.axhline(limit_around(), color=INK, lw=1, ls="--", label=f"「聞こえる」の線（{num(limit_around())}デシベル以下）")
    for k in (2, 4, 6, 8, 10): ax.text(k + .1, by[str(k)]["far"][0] - 1.2, f"差 {num(by[str(k)]['gap'][0])}", fontsize=9.5, va="top")
    ax.set_ylim(46, 81); ax.set_ylabel("まわりの声の平均（デシベル）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("デシベルの差は混むほど消え、聞こえる卓はどちらも100%のまま（3デシベルの線）", fontsize=12.5)
    w = .36; bx.bar([k - w / 2 for k in ks], [by[str(k)]["heard"]["3"][0] for k in ks], w, color=BLUE); bx.bar([k + w / 2 for k in ks], [by[str(k)]["heard"]["3"][1] for k in ks], w, color=ORANGE)
    bx.set_ylim(0, 112); bx.set_yticks([0, 50, 100]); bx.set_ylabel("聞こえる卓（%）"); bx.set_xticks(list(ks)); bx.set_xlabel("埋まった卓の数（12か所のうち）")
    save(fig, "a3691_by_filled.png", SRC + "。離れた卓からは、2,000通りの順の平均。4デシベルの線なら11・12卓は100%にならない")

    # 図3：924通り
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); ax.hist(hist, np.arange(67, 71.01, .2), color=LIGHT, edgecolor="white", label="6卓の埋め方924通り"); m = out["main"]
    ax.axvspan(float(o["far"].min()), float(o["far"].max()), ymax=.04, color=BLUE, alpha=.6, lw=0, label="離れた卓からの、順による幅"); ax.axvline(m["far"][0], ymax=.76, color=BLUE, lw=2, label=f"離れた卓からの平均 {num(m['far'][0], 2)}"); ax.axvline(m["end"][0], ymax=.76, color=ORANGE, lw=2, label=f"端の列から詰める {num(m['end'][0], 2)}")
    ax.set_xlabel("6卓のまわりの声の平均（デシベル）"); ax.set_ylabel("埋め方の数"); ax.set_ylim(0, ax.get_ylim()[1] * 1.32); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2); ax.set_title("端の列から詰める埋め方は、924通りの中でいちばん高い（この場）", fontsize=12.5)
    save(fig, "a3691_all_ways.png", SRC + "。12か所から6か所を選ぶ924通りを全部数えた")


if __name__ == "__main__":
    main()
