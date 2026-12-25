"""3690 12卓のうち4卓・8卓が声を上げないと決めると、残りの卓のまわりの声と、決めた卓の聞こえ方はどうなるか（会場の話し声）

共通の場（場の種3681）の1卓目から順に「声を上げない」と決める。この場面の乱数は引かない。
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

QUIET_LIMIT = limit_around(slope=0.0)                # 式：60デシベルのまま話す卓は、まわりの声がこれ以下なら聞こえる


def decide(r, xy, k):
    """前から k 卓が声を上げないと決めたときの、まわりの声と話し声"""
    s = np.full((ROOMS, xy.shape[1]), r.c["slope"]); s[:, :k] = 0
    return r.run(xy, slope=s)


def scene(r):
    xy = r.lay(12); a, v = r.run(xy); o = {"none_around": a.mean(1), "none_heard": r.heard(a, v)}
    for k in (4, 8):
        b, w = decide(r, xy, k)
        o |= {f"rest_around_{k}": b[:, k:].mean(1), f"rest_drop_{k}": (a - b)[:, k:].mean(1), f"rest_heard_{k}": r.heard(b[:, k:], w[:, k:]), f"decided_around_{k}": b[:, :k].mean(1), f"decided_heard_{k}": r.heard(b[:, :k], w[:, :k])}
    b, w = decide(r, xy, 12); o |= {"all_around": b.mean(1), "all_heard": r.heard(b, w)}; o["all_minus_none"] = o["all_heard"] - o["none_heard"]
    return o


def room_size(r, n):
    """n卓の部屋で、全部が決める場合とだれも決めない場合"""
    xy = r.lay(n); p, q = r.heard(*r.run(xy)), r.heard(*decide(r, xy, n))
    return {"none": p, "all": q, "all_minus_none": q - p}


def main():
    out = {"field_check": check()}; r = Room(); xy = r.lay(12); a, v = r.run(xy); o = scene(r); out["main"] = bands(o); out["limit_decided"] = float(QUIET_LIMIT); out["limit_rest"] = float(limit_around())
    by = {}; lines = {}
    for k in range(13):
        b, w = decide(r, xy, k); d = {}
        if k < 12: d |= {"rest_around": b[:, k:].mean(1), "rest_drop": (a - b)[:, k:].mean(1), "rest_heard": r.heard(b[:, k:], w[:, k:])}
        if k: d |= {"decided_around": b[:, :k].mean(1), "decided_heard": r.heard(b[:, :k], w[:, :k])}
        by[str(k)] = bands(d)
        lines[str(k)] = {f"line{l:g}": {"rest": float(r.heard(b[:, k:], w[:, k:], l).mean()) if k < 12 else None, "decided": float(r.heard(b[:, :k], w[:, :k], l).mean()) if k else None} for l in (2., 4.)}
        if k in (4, 8):
            by[str(k)]["decided_around_lowest"] = float(b[:, :k].min())
    out["by_decided"] = by; out["lines"] = lines
    h = o["all_minus_none"]; out["rooms_12"] = {"all_lower_pct": 100 * float((h < 0).mean()), "same_pct": 100 * float((h == 0).mean()), "all_higher_pct": 100 * float((h > 0).mean())}
    out["by_tables"] = {str(n): bands(room_size(r, n)) for n in range(8, 19)}
    out["by_tables_lines"] = {}
    for n in range(8, 19):
        t = r.lay(n); p, q = r.run(t), decide(r, t, n)
        out["by_tables_lines"][str(n)] = {f"line{l:g}": bands({"none": r.heard(*p, l), "all": r.heard(*q, l), "all_minus_none": r.heard(*q, l) - r.heard(*p, l)}) for l in (2., 4.)}
    out["remake_15"] = {str(368100 + k): {q: float(x.mean()) for q, x in room_size(Room(k), 15).items()} for k in REMAKE}
    out |= others(scene)
    worst, same = 0.0, True
    for i in range(100):
        for k in (4, 8, 12):
            b, w = decide(r, xy, k) if i == 0 else memo[k]
            if i == 0: memo = {**(memo if k > 4 else {}), k: (b, w)}
            e, f = by_hand(xy[i].tolist(), [0.0] * k + [SLOPE] * (12 - k)); worst = max(worst, float(np.abs(np.array(e) - b[i]).max()))
            same &= [f[j] - 20 * math.log10(LISTEN) - e[j] >= LINE for j in range(12)] == heard(b[i], w[i]).tolist()
    out["by_hand"] = {"rooms": 100, "around_gap_under_1e-8": worst < 1e-8, "heard_tables_same": bool(same)}; assert same and worst < 1e-8
    dump(RES / "a3690_main.json", out)
    write_csv(RES / "by_decided.csv", [dict(decided=int(k), **{q: x[q][0] if q in x else "" for q in ("rest_around", "rest_drop", "rest_heard", "decided_around", "decided_heard")}, **{f"{q}_{l}": "" if lines[k][l][q] is None else lines[k][l][q] for l in ("line2", "line4") for q in ("rest", "decided")}) for k, x in by.items()])
    write_csv(RES / "by_tables.csv", [dict(tables=int(k), none_heard=x["none"][0], all_heard=x["all"][0], all_minus_none=x["all_minus_none"][0], low=x["all_minus_none"][1], high=x["all_minus_none"][2]) for k, x in out["by_tables"].items()])
    write_csv(RES / "cases.csv", [dict(name="主な場", **{k: x[0] for k, x in out["main"].items()})] + [dict(name=k, **x) for k, x in out["cases"].items()] + [dict(name=f"作り直し（種 {k}）", **x) for k, x in out["remake"].items()])
    write_csv(DATA / "rooms.csv", [dict(room=i + 1, **{k: float(o[k][i]) for k in ("none_around", "none_heard", "rest_drop_4", "rest_drop_8", "all_around", "all_heard")}) for i in range(ROOMS)])

    # 図1：決めた卓の数ごと
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.8, 7.4), sharex=True); fig.subplots_adjust(hspace=.12)
    for z, q in ((ax, "around"), (bx, "heard")):
        z.plot(range(12), [by[str(k)]["rest_" + q][0] for k in range(12)], "o-", color=BLUE, label="残りの卓（まわりに合わせて上げる）"); z.plot(range(1, 12), [by[str(k)]["decided_" + q][0] for k in range(1, 12)], "s-", color=PURPLE, label="声を上げないと決めた卓")
        z.plot(12, by["12"]["decided_" + q][0], "D", ms=8, color=GREEN, label="12卓全部が決めた")
        for k in (4, 8): z.axvline(k, color=GRAY, lw=.8, ls=":", zorder=0)
    ax.axhline(QUIET_LIMIT, color=INK, lw=1, ls="--", label=f"決めた卓が聞こえる線（{num(QUIET_LIMIT)}デシベル以下）"); ax.set_ylabel("まわりの声の平均（デシベル）"); ax.set_ylim(58, 80)
    for k in (4, 8):
        t = by[str(k)]["rest_around"][0]; ax.text(k - .12, t - .5, num(t), ha="right", va="top", color=BLUE, fontsize=10)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); bx.set_ylabel("聞こえる卓の割合（%）"); bx.set_ylim(-4, 108); bx.set_yticks(range(0, 101, 20))
    bx.text(12, by["12"]["decided_heard"][0] - 5, num(by["12"]["decided_heard"][0]) + "%", ha="center", va="top", color=GREEN, fontsize=10); bx.text(10.85, by["11"]["decided_heard"][0] + 3, num(by["11"]["decided_heard"][0]) + "%", ha="right", color=PURPLE, fontsize=10); bx.text(.1, by["0"]["rest_heard"][0] - 3, num(by["0"]["rest_heard"][0]) + "%", va="top", color=BLUE, fontsize=10)
    bx.set_xticks(range(13)); bx.set_xlabel("12卓のうち、声を上げないと決めた卓の数"); ax.set_title("4卓・8卓が決めると残りの卓は静かになるが、決めた卓の声は聞こえない（この場）", fontsize=12.5)
    save(fig, "a3690_by_decided.png", SRC + "。部屋2,000通りの平均。3デシベル以上大きければ「聞こえる」")

    # 図2：部屋の卓の数で向きが変わる
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); ns = list(range(8, 19)); bt = out["by_tables"]; f = lambda q: [bt[str(n)][q][0] for n in ns]
    turn = min(n for n in ns if bt[str(n)]["all_minus_none"][0] > 0); ax.axvspan(turn - .5, 18.5, color=BROWN, alpha=.12, lw=0, label="全部が決めるほうが高い卓の数")
    ax.plot(ns, f("none"), "o-", color=BLUE, label="だれも決めない（半分だけ上げる）"); ax.plot(ns, f("all"), "D-", color=GREEN, label="全部の卓が声を上げない")
    for n, up in ((12, 1), (15, -1)):
        p, q = bt[str(n)]["none"][0], bt[str(n)]["all"][0]
        ax.text(n + (.18 if up > 0 else -.2), p + (3 if up > 0 else -4), num(p) + "%", color=BLUE, fontsize=10, ha="left" if up > 0 else "right", va="center"); ax.text(n + (-.18 if up > 0 else .2), q + (-5 if up > 0 else 4), num(q) + "%", color=GREEN, fontsize=10, ha="right" if up > 0 else "left", va="center")
    ax.set_xticks(ns); ax.set_xlim(7.5, 18.5); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("部屋の卓の数"); ax.set_ylabel("聞こえる卓の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("全部が声を上げないと、12卓では聞こえる卓が減り、15卓では増える（3デシベルの線）", fontsize=12.5)
    save(fig, "a3690_by_tables.png", SRC + "。部屋2,000通りの平均。3デシベル以上大きければ「聞こえる」。この線を変えると、入れかわる卓の数も動く")

    # 図3：置き方
    names = ["主な場"] + list(SETTINGS); get = lambda n, k: out["main"][k][0] if n == "主な場" else out["cases"][n][k]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 5), sharey=True); fig.subplots_adjust(wspace=.08); y = np.arange(9)[::-1]
    for k, off, c_ in ((4, .2, "white"), (8, -.2, BLUE)):
        ax.barh(y + off, [get(n, f"rest_drop_{k}") for n in names], .38, color=c_, edgecolor=BLUE, label=f"{k}卓が決めたとき")
        for i, n in zip(y, names): ax.text(get(n, f"rest_drop_{k}") + .2, i + off, num(get(n, f"rest_drop_{k}")), va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(0, 16); ax.set_xlabel("残りの卓のまわりの声の下がり（デシベル）"); ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.03, .0)); ax.set_title("残りの卓は、どの置き方でも下がる", fontsize=11.5)
    g = [get(n, "all_minus_none") for n in names]; bx.barh(y, g, .55, color=[BROWN if x > 0 else GREEN for x in g]); bx.axvline(0, color=INK, lw=1)
    for i, x in zip(y, g): bx.text(x + (.5 if x > 0 else -.5), i, f"{'+' if x > 0 else '−'}{num(abs(x))}", va="center", ha="left" if x > 0 else "right", fontsize=9)
    bx.set_xlim(-15, 21); bx.set_xlabel("聞こえる卓の割合の差（ポイント）"); bx.set_title("12卓全部が決めたとき − だれも決めないとき", fontsize=11.5)
    from matplotlib.patches import Patch
    bx.legend(handles=[Patch(color=GREEN, label="全部が決めるほうが低い"), Patch(color=BROWN, label="全部が決めるほうが高い（逆）")], frameon=False, fontsize=9, loc="upper right")
    save(fig, "a3690_cases.png", SRC + "。12卓、部屋2,000通りの平均。3デシベル以上大きければ「聞こえる」")


if __name__ == "__main__":
    main()
