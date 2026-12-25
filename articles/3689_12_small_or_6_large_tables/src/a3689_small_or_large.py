"""3689 同じ48人を4人ずつ12卓に分けるのと8人ずつ6卓に分けるのとで、まわりの声と、聞こえる人の割合を比べる（会場の話し声）

共通の場（場の種3681）に、差し渡し1.2mの8人の卓を6つ置く置き方を足す。2人ずつ話す確かめだけ、この場面の乱数（種3689）を引く。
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

SMALL, BIG = "4人12卓", "8人6卓"


def seat_gap(d, k):
    """差し渡し d の丸い卓に k 人が等しい間で座るとき、話し手からほかの k−1 人までの距離（m）"""
    return d * np.sin(np.arange(1, k) * np.pi / k)


def heard_people(a, v, d, k, line=LINE):
    """話し手のほかの k−1 人のうち、相手の声が聞こえる人の割合（%）、部屋ごと"""
    return np.mean([heard(a, v, line, x).mean(1) for x in seat_gap(d, k)], 0) * 100


def solve(r):
    p, q = r.lay(12), r.lay(6, 0.6)                  # 8人の卓は、差し渡しが増えた0.6mだけ、卓の間も広くとる
    return p, q, r.run(p), r.run(q)


def scene(r):
    _, _, (a, v), (b, w) = solve(r); d = r.c["listen"]
    o = {"small_around": a.mean(1), "big_around": b.mean(1), "around_gap": a.mean(1) - b.mean(1),
         "small_heard": heard_people(a, v, d, 4), "big_heard": heard_people(b, w, 2 * d, 8)}
    o["heard_gap"] = o["small_heard"] - o["big_heard"]
    return o


def main():
    out = {"field_check": check()}; r = Room(); p, q, (a, v), (b, w) = solve(r); o = scene(r); out["main"] = bands(o)
    out["people"] = {"small_listeners": 36, "small_hear": 36 * out["main"]["small_heard"][0] / 100, "big_listeners": 42, "big_hear": 42 * out["main"]["big_heard"][0] / 100}
    out["rooms_big_heard_not_lower"] = int((o["heard_gap"] <= 0).sum()); out["rooms_big_around_not_lower"] = int((o["around_gap"] <= 0).sum())
    out["lines"] = {f"{l:g}": bands({"small": heard_people(a, v, .6, 4, l), "big": heard_people(b, w, 1.2, 8, l)}) for l in (2., 3., 4.)}
    seats = [(SMALL, .6, 4, 1, 2, a, v), (SMALL, .6, 4, 2, 1, a, v)] + [(BIG, 1.2, 8, j, 2 if j < 4 else 1, b, w) for j in (1, 2, 3, 4)]
    out["seats"] = [dict(table=t, distance_m=float(d * np.sin(j * np.pi / k)), people=c, heard=list(mean_band(r.heard(x, y, listen=d * np.sin(j * np.pi / k))))) for t, d, k, j, c, x, y in seats]
    # 確かめ：8人の卓で、向かい合う席の2人が同時に話す（同じ卓のもう1人の声も、まわりの声に入る）
    t = r.rng(3689).random((ROOMS, 6)) * 2 * np.pi; s = 0.6 * np.stack([np.cos(t), np.sin(t)], 2)
    c, x = r.run(np.concatenate([q - s, q + s], 1)); out["two_talk"] = bands({"around": c.mean(1), "next_seat_heard": r.heard(c, x, listen=seat_gap(1.2, 8)[0])})
    # 向かいの人（0.6mと1.2m）：8人6卓で、話し声と「届く声−まわりの声」がどれだけ小さくなるか
    out["facing"] = bands({"voice_lower": v.mean(1) - w.mean(1), "margin_lower": margin(a, v).mean(1) - margin(b, w, 1.2).mean(1)})
    out |= others(scene)
    # 別の作り：前の100部屋
    worst, same = 0.0, True
    for i in range(100):
        for xy, A, V, d, k in ((p, a, v, .6, 4), (q, b, w, 1.2, 8)):
            e, f = by_hand(xy[i].tolist(), [SLOPE] * xy.shape[1]); worst = max(worst, float(np.abs(np.array(e) - A[i]).max()))
            n = sum(f[m] - 20 * math.log10(g) - e[m] >= LINE for m in range(len(e)) for g in seat_gap(d, k))
            same &= n == round(heard_people(A[i:i + 1], V[i:i + 1], d, k)[0] / 100 * len(e) * (k - 1))
    out["by_hand"] = {"rooms": 100, "around_gap_under_1e-8": worst < 1e-8, "heard_people_same": same}; assert same and worst < 1e-8
    dump(RES / "a3689_main.json", out)
    write_csv(RES / "cases.csv", [dict(name="主な場", **{k: x[0] for k, x in out["main"].items()})] + [dict(name=k, **x) for k, x in out["cases"].items()] + [dict(name=f"作り直し（種 {k}）", **x) for k, x in out["remake"].items()])
    write_csv(RES / "seats.csv", [dict(table=x["table"], distance_m=x["distance_m"], people=x["people"], heard_pct=x["heard"][0], low=x["heard"][1], high=x["heard"][2]) for x in out["seats"]])
    write_csv(DATA / "rooms.csv", [dict(room=i + 1, **{k: float(x[i]) for k, x in o.items()}) for i in range(ROOMS)])
    write_csv(DATA / "room1_tables.csv", [dict(table=t, no=j + 1, x_m=float(z[0, j, 0]), y_m=float(z[0, j, 1]), around_db=float(A[0, j]), voice_db=float(V[0, j])) for t, z, A, V in ((SMALL, p, a, v), (BIG, q, b, w)) for j in range(z.shape[1])])

    m = out["main"]
    # 図1：2つの物差し
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.6)); fig.subplots_adjust(wspace=.3)
    for i, (k, c_, n) in enumerate((("small", BLUE, SMALL), ("big", ORANGE, BIG))):
        ax.plot(i, m[k + "_around"][0], "o", ms=11, color=c_, label=n); err(ax, i, m[k + "_around"]); ax.text(i + .09, m[k + "_around"][0], num(m[k + "_around"][0]), va="center")
        bx.bar(i, m[k + "_heard"][0], .5, color=c_, label=n); err(bx, i, m[k + "_heard"]); bx.text(i, m[k + "_heard"][2] + 2, num(m[k + "_heard"][0]) + "%", ha="center")
    ax.set_xlim(-.6, 1.6); ax.set_ylim(65, 80); ax.set_ylabel("まわりの声の平均（デシベル）"); ax.set_title("まわりの声（低いほうが静か）", fontsize=11.5)
    bx.set_xlim(-.6, 1.6); bx.set_ylim(0, 112); bx.set_yticks(range(0, 101, 20)); bx.set_ylabel("聞こえる人の割合（%）"); bx.set_title("卓の中で相手の声が聞こえる人", fontsize=11.5)
    for z in (ax, bx):
        z.set_xticks([0, 1]); z.set_xticklabels([f"{SMALL}\n（12人が話す）", f"{BIG}\n（6人が話す）"])
    bx.legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1.06, 1.0)); fig.suptitle("この場では、静かなのは8人6卓、聞こえる人の割合が高いのは4人12卓", fontsize=12.5, y=1.01)
    save(fig, "a3689_two_measures.png", SRC + "。部屋2,000通りの平均。3デシベル以上大きければ「聞こえる」。黒い細い線は幅")

    # 図2：席ごと
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); xs = [0, 1, 2.6, 3.6, 4.6, 5.6]
    for i, z in zip(xs, out["seats"]):
        ax.bar(i, z["heard"][0], .62, color=BLUE if z["table"] == SMALL else ORANGE); err(ax, i, z["heard"]); h = z["heard"][0]
        ax.text(i, z["heard"][2] + 2, num(h, 2 if h < 10 else 1) + "%", ha="center")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label=SMALL), Patch(color=ORANGE, label=BIG)], frameon=False, fontsize=9.5, loc="upper right")
    ax.set_xticks(xs); ax.set_xticklabels([f"{num(z['distance_m'], 2)}m\n（{z['people']}人）" for z in out["seats"]]); ax.set_xlabel("話し手からの距離（その距離に座る人の数）")
    ax.set_ylim(0, 116); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("相手の声が聞こえる割合（%）"); ax.set_title("8人の卓では、向かい側の3人にほとんど聞こえない（置いたこの場）", fontsize=12.5)
    save(fig, "a3689_seats.png", SRC + "。部屋2,000通り。3デシベル以上大きければ「聞こえる」。黒い細い線は幅", y=-.08)

    # 図3：線と置き方を変える
    rows = [("主な場", m["small_heard"][0], m["big_heard"][0])] + [(f"「聞こえる」の線を{l}デシベルに", out["lines"][l]["small"][0], out["lines"][l]["big"][0]) for l in "24"] + [("相手まで0.7m（8人の卓は1.4m）" if k == "相手まで0.7m" else k, x["small_heard"], x["big_heard"]) for k, x in out["cases"].items()]
    fig, ax = plt.subplots(figsize=(9, 5.6)); y = np.arange(len(rows))[::-1]
    ax.hlines(y, [z[2] for z in rows], [z[1] for z in rows], color=GRAY, lw=2, zorder=1)
    ax.plot([z[1] for z in rows], y, "o", ms=8, color=BLUE, label=SMALL); ax.plot([z[2] for z in rows], y, "o", ms=8, color=ORANGE, label=BIG)
    for i, z in zip(y, rows):
        ax.text(z[1] + 1.6, i, num(z[1]), va="center", fontsize=9.5); ax.text(z[2] - 1.6, i, num(z[2]), va="center", ha="right", fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels([z[0] for z in rows]); ax.set_xlim(0, 108); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("卓の中で相手の声が聞こえる人の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_title("割合は線と置き方で動くが、試した範囲では4人12卓のほうが高い", fontsize=12.5)
    save(fig, "a3689_cases.png", SRC + "。部屋2,000通りの平均。線の書いていない行は3デシベル")

    # 図4：1つ目の部屋
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.2)); fig.subplots_adjust(wspace=.12)
    for z, xy, A, d, k, c_, n in ((axs[0], p, a, .6, 4, BLUE, SMALL), (axs[1], q, b, 1.2, 8, ORANGE, BIG)):
        z.add_patch(plt.Rectangle((0, 0), *SIZE, fill=False, ec=INK, lw=1.2))
        for j in range(xy.shape[1]):
            c0 = xy[0, j]; z.add_patch(plt.Circle(c0, d / 2, color=c_, alpha=.35, lw=0)); g = np.arange(k) * 2 * np.pi / k
            z.plot(c0[0] + d / 2 * np.cos(g), c0[1] + d / 2 * np.sin(g), "o", ms=2.6, color=c_); z.text(c0[0], c0[1] + d / 2 + .14, num(A[0, j]), ha="center", va="bottom", fontsize=8.5)
        z.set_xlim(-.2, 15.2); z.set_ylim(-.2, 10.2); z.set_aspect("equal"); z.set_xticks(range(0, 16, 5)); z.set_yticks(range(0, 11, 5)); z.set_xlabel("横（m）"); z.set_title(f"{n}（平均{num(A[0].mean())}デシベル）", fontsize=11.5)
        z.spines[["left", "bottom"]].set_visible(False)
    axs[0].set_ylabel("縦（m）"); fig.suptitle("1つ目の部屋の卓の場所と、卓ごとのまわりの声（数字、デシベル）", fontsize=12.5, y=1.0)
    save(fig, "a3689_room1.png", SRC + "。小さい点は席。どちらも1卓に1人が話す")


if __name__ == "__main__":
    main()
