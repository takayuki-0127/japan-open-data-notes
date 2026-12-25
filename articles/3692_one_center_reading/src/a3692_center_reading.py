"""3692 部屋の真ん中の1か所で測ったまわりの声と、各卓で測った平均との差、卓どうしの差（会場の話し声）

共通の場（場の種3681）の声をそのまま使い、測る所だけを足す。この場面の乱数は引かない。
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

FLOOR = 0.6                                          # 測る所のこれより近くに卓があるときは、話し手までこの距離とみなす（m）


def at(r, xy, voice, point, floor=FLOOR, keep=1.0):
    """部屋の1点で、12卓全部の声を足した大きさ（デシベル）、部屋ごと"""
    g = reach(np.broadcast_to(np.array(point, float), (len(xy), 1, 2)), xy, r.c["even_at"], same=False, floor=floor)[:, 0]
    return to_db((g * to_power(voice) * keep).sum(1))


def middle(r):
    return r.c["size"][0] / 2, r.c["size"][1] / 2


def scene(r):
    xy = r.lay(12); a, v = r.run(xy); m = at(r, xy, v, middle(r))
    return {"middle": m, "tables_mean": a.mean(1), "gap": m - a.mean(1), "spread": np.ptp(a, 1)}


def main():
    out = {"field_check": check()}; r = Room(); xy = r.lay(12); a, v = r.run(xy); o = scene(r); out["main"] = bands(o); d = o["gap"]; base = a.mean(1); c = middle(r)
    out["gap_points"] = {"p10": float(q_inv(d, .1)), "median": float(q_inv(d, .5)), "p90": float(q_inv(d, .9)), "min": float(d.min()), "max": float(d.max())}
    out["spread_points"] = {"p10": float(q_inv(o["spread"], .1)), "p90": float(q_inv(o["spread"], .9)), "min": float(o["spread"].min()), "max": float(o["spread"].max())}
    out["middle_lower_pct"] = 100 * float((d < 0).mean()); out["middle_lower_rooms"] = int((d < 0).sum()); out["middle_above_all_tables_pct"] = 100 * float((o["middle"] > a.max(1)).mean())
    d2 = ((xy - np.array(c)) ** 2).sum(2); near = np.sqrt(d2.min(1)); out["table_within_floor_pct"] = 100 * float((near < FLOOR).mean())
    out["by_nearest"] = [dict(from_m=lo, to_m=hi, rooms_pct=100 * float(k.mean()), gap=list(mean_band(d[k]))) for lo, hi in ((0., 1.), (1., 1.5), (1.5, 2.), (2., 9.)) for k in [(near >= lo) & (near < hi)]]
    keep = np.ones((ROOMS, 12)); keep[np.arange(ROOMS), d2.argmin(1)] = 0; a0, v0 = r.run(xy, slope=0.0); W, H = SIZE
    out["others"] = bands({"without_nearest": at(r, xy, v, c, keep=keep) - base, "side_wall_middle": at(r, xy, v, (W / 2, 1)) - base, "end_wall_middle": at(r, xy, v, (1, H / 2)) - base, "corner": at(r, xy, v, (1, 1)) - base,
                           "floor_0.3": at(r, xy, v, c, .3) - base, "floor_1.0": at(r, xy, v, c, 1.) - base, "no_raise_gap": at(r, xy, v0, c) - a0.mean(1), "no_raise_spread": np.ptp(a0, 1), "power_mean_minus_db_mean": to_db(to_power(a).mean(1)) - base})
    out |= others(scene); worst = 0.0
    for i in range(100):
        e, f = by_hand(xy[i].tolist(), [SLOPE] * 12); s = sum(10 ** (f[j] / 10) * (1 / max((xy[i, j, 0] - 7.5) ** 2 + (xy[i, j, 1] - 5) ** 2, .36) + 1 / EVEN_AT ** 2) for j in range(12))
        worst = max(worst, abs(10 * math.log10(s) - sum(e) / 12 - d[i]), abs(max(e) - min(e) - o["spread"][i]))
    out["by_hand"] = {"rooms": 100, "gap_under_1e-8": bool(worst < 1e-8)}; assert worst < 1e-8
    dump(RES / "a3692_main.json", out)
    write_csv(RES / "cases.csv", [dict(name="主な場", **{k: x[0] for k, x in out["main"].items()})] + [dict(name=k, **x) for k, x in out["cases"].items()] + [dict(name=f"作り直し（種 {k}）", **x) for k, x in out["remake"].items()])
    write_csv(RES / "by_nearest.csv", [dict(from_m=x["from_m"], to_m=x["to_m"], rooms_pct=x["rooms_pct"], gap=x["gap"][0], low=x["gap"][1], high=x["gap"][2]) for x in out["by_nearest"]])
    write_csv(DATA / "rooms.csv", [dict(room=i + 1, **{k: float(x[i]) for k, x in o.items()}, nearest_table_m=float(near[i])) for i in range(ROOMS)])
    write_csv(DATA / "room1_tables.csv", [dict(no=j + 1, x_m=float(xy[0, j, 0]), y_m=float(xy[0, j, 1]), around_db=float(a[0, j])) for j in range(12)])

    # 図1：真ん中−平均の分布
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); e = np.arange(-1, 12.01, .5); ax.hist(d[d >= 0], e, color=LIGHT, edgecolor="white", label="真ん中のほうが高い部屋"); ax.hist(d[d < 0], e, color=BROWN, edgecolor="white", label=f"真ん中のほうが低い部屋（{num(out['middle_lower_pct'])}%）")
    ax.axvline(out["main"]["gap"][0], color=ORANGE, lw=2, label=f"平均 +{num(out['main']['gap'][0], 2)}デシベル"); ax.axvline(0, color=INK, lw=1); assert d.min() > -1 and d.max() < 12
    ax.set_xlim(-1.2, math.ceil(d.max()) + .2); ax.set_xlabel("真ん中の1か所の値 − 12卓で測った平均（デシベル）"); ax.set_ylabel("部屋の数"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("真ん中の1か所は、この場では平均より約3デシベル高いが、部屋で大きく違う", fontsize=12.5)
    save(fig, "a3692_gap.png", SRC + "。部屋2,000通り")

    # 図2：近い卓までの距離と、測る所
    t = out["others"]; fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True); fig.subplots_adjust(wspace=.08)
    f = lambda x: ("+" if x > 0 else "−") + num(abs(x), 2)
    for i, x in enumerate(out["by_nearest"]):
        ax.bar(i, x["gap"][0], .6, color=ORANGE); err(ax, i, x["gap"]); ax.text(i, x["gap"][2] + .1, f(x["gap"][0]), ha="center")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{n}\n（{num(x['rooms_pct'])}%）" for n, x in zip(("1m未満", "1〜1.5m", "1.5〜2m", "2m以上"), out["by_nearest"])]); ax.set_xlabel("真ん中からいちばん近い卓まで（部屋の割合）"); ax.set_ylabel("測った値 − 12卓の平均（デシベル）"); ax.set_title("近くに卓があるほど、真ん中は高く出る", fontsize=11.5)
    for i, x in enumerate((out["main"]["gap"], t["without_nearest"], t["side_wall_middle"], t["end_wall_middle"], t["corner"])):
        bx.bar(i, x[0], .6, color=ORANGE if i == 0 else GRAY); err(bx, i, x); bx.text(i, x[2] + .1 if x[0] > 0 else x[1] - .1, f(x[0]), ha="center", va="bottom" if x[0] > 0 else "top")
    bx.set_xticks(range(5)); bx.set_xticklabels(["部屋の\n真ん中", "真ん中で\n近い1卓を\n除く", "横の壁の\n真ん中から\n1m", "縦の壁の\n真ん中から\n1m", "角から\n1m・1m"], fontsize=9.5); bx.set_xlabel("測る所"); bx.set_title("測る所を変えると、差も向きも変わる", fontsize=11.5)
    from matplotlib.patches import Patch
    bx.legend(handles=[Patch(color=ORANGE, label="部屋の真ん中の1か所"), Patch(color=GRAY, label="測り方を変えた確かめ")], frameon=False, fontsize=9.5, loc="upper right")
    for z in (ax, bx): z.axhline(0, color=INK, lw=1)
    ax.set_ylim(-1.1, 5.4); save(fig, "a3692_where.png", SRC + "。部屋2,000通りの平均。黒い細い線は幅", y=-.1)

    # 図3：卓どうしの差
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); s = o["spread"]; ax.hist(s, np.arange(0, 5.51, .25), color=LIGHT, edgecolor="white", label="部屋2,000通り"); ax.axvline(s.mean(), color=BLUE, lw=2, label=f"平均 {num(s.mean(), 2)}デシベル"); ax.axvline(s.max(), color=INK, lw=1, ls="--", label=f"いちばん大きい部屋 {num(s.max(), 2)}デシベル")
    ax.set_xlim(0, 5.6); ax.set_xlabel("いちばん大きい卓 − いちばん小さい卓（デシベル）"); ax.set_ylabel("部屋の数"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("同じ部屋の12卓でも、まわりの声は平均2.8デシベル違う（この場）", fontsize=12.5); assert num(s.mean()) == "2.8"
    save(fig, "a3692_spread.png", SRC + "。部屋ごとに1つの値")

    # 図4：1つ目の部屋
    fig, ax = plt.subplots(figsize=(8, 5.4)); ax.add_patch(plt.Rectangle((0, 0), *SIZE, fill=False, ec=INK, lw=1.2)); ax.plot(xy[0, :, 0], xy[0, :, 1], "o", ms=10, color=BLUE, label=f"卓（12卓の平均 {num(base[0])}）"); ax.plot(*c, "X", ms=12, color=ORANGE, label="真ん中の1か所")
    for j in range(12): ax.text(xy[0, j, 0], xy[0, j, 1] + .28, num(a[0, j]), ha="center", fontsize=9.5)
    ax.text(c[0] + .3, c[1] - .32, num(o["middle"][0]), color=ORANGE, fontsize=11, va="top"); ax.set_xlim(-.2, 15.2); ax.set_ylim(-.2, 10.2); ax.set_aspect("equal"); ax.set_xticks(range(0, 16, 5)); ax.set_yticks(range(0, 11, 5)); ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）"); ax.spines[["left", "bottom"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2); ax.set_title("1つ目の部屋で測ったまわりの声（数字、デシベル）", fontsize=12.5)
    save(fig, "a3692_room1.png", SRC + "。1つだけの例で、部屋は番号の順の1つ目", y=-.09)


if __name__ == "__main__":
    main()
