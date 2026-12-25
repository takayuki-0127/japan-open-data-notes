"""3646 となりの部屋まで8mの建物と40mの建物で、ありそうな順と端から順の、見つかるまでの時間を比べる

共通の場（乱数の種3645）の20,000回を使う。場面で足す乱数はない。1分に60m歩くので、1m が1秒になる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

KINDS = {"base": "主な置き方", "flat": "ありそうな割合の偏りを弱くする", "steep": "ありそうな割合の偏りを強くする", "cluster": "ありそうな部屋が近くに集まる",
         "find50": "1回で見つかる割合を50%にする", "row": "20部屋を1列に並べる", "rooms40": "40部屋（横8・縦5）にする"}
REDO = [364501, 364502, 364503, 364504, 364505]


class Field:
    """場と、置き方を1つだけ変えた場"""
    def __init__(self, kind="base", seed=FIELD_SEED):
        self.redo = 0 if seed == FIELD_SEED else seed % 100 + 100
        self.cols, self.rows = {"row": (20, 1), "rooms40": (8, 5)}.get(kind, (COLS, ROWS))
        self.n = self.cols * self.rows; self.find = .5 if kind == "find50" else FIND
        self.p, self.room, self.v = draw_field(seed, rooms=self.n, sd={"flat": .5, "steep": 1.5}.get(kind, SD))
        self.walk = walk_seconds(self.cols, self.rows)
        if kind == "cluster":      # でたらめに選んだ1部屋から近い順に、大きい割合を置く
            c = np.random.default_rng([seed, 3]).integers(self.n, size=RUNS); near = np.argsort(self.walk[c], 1, kind="stable")
            q = np.empty_like(self.p); np.put_along_axis(q, near, np.sort(self.p, 1)[:, ::-1], 1); self.p = q
            self.room = pick_room(q, np.random.default_rng([seed, 1]).random(RUNS))
        self.likely = likely_order(self.p); self.edge = edge_order(RUNS, self.n)

    def rng(self, art, i=0):
        """場面で引く乱数。作り直した場では、場ごとに別の乱数にする"""
        return np.random.default_rng([art, self.redo, i] if self.redo else [art, i])


def m(sec):
    """秒の列 → 分の平均と幅"""
    return mean_band(np.asarray(sec) / 60)


def pct(x):
    return mean_band(np.asarray(x, float) * 100)


def dist(sec):
    x = np.asarray(sec) / 60
    return {"p10": float(q_inv(x, .1)), "median": float(q_inv(x, .5)), "p90": float(q_inv(x, .9)), "max": float(x.max())}


def spread(rows, key):
    """作り直し5通りの、いちばん小さい値・大きい値"""
    v = [r[key][0] if isinstance(r[key], (tuple, list)) else r[key] for r in rows]
    return [min(v), max(v)]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


METERS = [8, 16, 24, 32, 40, 60]
ORDERS = {"likely": ("ありそうな順", BLUE), "edge": ("端から順", GREEN), "by_time": ("歩く分も入れる順", BROWN)}


def at_distance(f, d):
    w = walk_seconds(f.cols, f.rows, d); k = found_try(f.v, f.find)
    a = cycle_time(f.likely, f.room, k, w); b = cycle_time(f.edge, f.room, k, w); c = lower_time(f.p, f.room, k, w, find=f.find, by_time=True)
    fa, fb = (float(cycle_mean(o, f.p, w, find=f.find).mean() / 60) for o in (f.likely, f.edge))
    leg = lambda q: float(w[q[:, :-1], q[:, 1:]].sum(1).mean() / 60)
    return {"likely": m(a), "edge": m(b), "by_time": m(c), "diff": m(b - a), "edge-by_time": m(b - c), "likely-by_time": m(a - c), "likely_earlier_pct": pct(a < b),
            "likely_formula": fa, "edge_formula": fb, "diff_formula": fb - fa, "lap_walk_likely": leg(f.likely), "lap_walk_edge": leg(f.edge),
            "dist_likely": dist(a), "dist_edge": dist(b)}


def even_meters(f):
    """2つの順の計算の値が同じになる、となりまでの距離（m）。差は距離にまっすぐ比例して動く"""
    g = [float((cycle_mean(f.edge, f.p, walk_seconds(f.cols, f.rows, d), find=f.find) - cycle_mean(f.likely, f.p, walk_seconds(f.cols, f.rows, d), find=f.find)).mean()) for d in (0, 40)]
    return 40 * g[0] / (g[0] - g[1])


def by_steps(f, seq, d, runs=1000):
    """別の作り：1回ずつ、部屋をたどって足す"""
    k = found_try(f.v, f.find); xy = grid(f.cols, f.rows).tolist(); out = []
    for r in range(runs):
        t = here = seen = i = 0
        while seen < k[r]:
            to = int(seq[r][i % f.n]); t += (abs(xy[here][0] - xy[to][0]) + abs(xy[here][1] - xy[to][1])) * d + LOOK_S; here = to; i += 1; seen += to == f.room[r]
        out.append(t)
    return np.array(out)


def main():
    out = start(); f = Field(); out["by_meters"] = {d: at_distance(f, d) for d in METERS}; B = out["by_meters"]; out["even_meters_formula"] = even_meters(f)
    write_csv(DATA / "by_meters.csv", [{"meters": d} | {f"{k}_{n}": B[d][k][i] for k in ("likely", "edge", "by_time", "diff") for i, n in enumerate(("mean", "low", "high"))}
              | {"likely_formula": B[d]["likely_formula"], "edge_formula": B[d]["edge_formula"], "likely_earlier_pct": B[d]["likely_earlier_pct"][0]} for d in METERS])
    redo = {d: [] for d in (8, 24, 40)}; even = []
    for s in REDO:
        g = Field(seed=s); even.append(even_meters(g))
        for d in redo:
            redo[d].append(at_distance(g, d))
    skip = ("dist_likely", "dist_edge")
    out["remake"] = {d: {k: spread(v, k) for k in v[0] if k not in skip} for d, v in redo.items()}; out["remake_even_meters"] = [min(even), max(even)]
    out["places"] = []
    for kd in KINDS:
        g = Field(kd); r = {"place": KINDS[kd], "even_meters_formula": even_meters(g)}
        for d in (8, 40):
            o = at_distance(g, d); r |= {f"{d}m_{k}": o[k][0] for k in ("likely", "edge", "by_time")} | {f"{d}m_diff": o["diff"][0], f"{d}m_low": o["diff"][1], f"{d}m_high": o["diff"][2], f"{d}m_formula": o["diff_formula"]}
        out["places"].append(r)
    write_csv(RES / "places.csv", out["places"])
    k = found_try(f.v, f.find)
    out["by_steps_1000_equal"] = {f"{n}_{d}m": bool((by_steps(f, q, d) == cycle_time(q, f.room, k, walk_seconds(step=d))[:1000]).all()) for n, q in (("likely", f.likely), ("edge", f.edge)) for d in (8, 40)}
    w1 = walk_seconds(step=1); q = f.likely[0]; steps1 = w1[q[:-1], q[1:]]
    out["run1"] = {"likely_order": (q + 1).tolist(), "likely_moves_first10": int(w1[0, q[0]] + steps1[:9].sum()), "edge_moves_first10": 9}
    finish(out, "a3646_main.json")

    SRC = "出典：作成者が置いた架空の20部屋（乱数の種 3645）"
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.6)); xy = grid()
    for a, (seq, c, n) in zip(ax, ((q, BLUE, "ありそうな順"), (np.arange(20), GREEN, "端から順"))):
        a.scatter(xy[:, 0], xy[:, 1], s=900, marker="s", facecolor="white", edgecolor=GRAY, zorder=1); s = seq[:10]
        a.plot(xy[s, 0], xy[s, 1], "-", color=c, lw=2, alpha=.75, zorder=2, label=f"{n}の、はじめの10部屋")
        for i, r in enumerate(s):
            a.text(xy[r, 0], xy[r, 1], str(i + 1), ha="center", va="center", fontsize=11, color="white", zorder=4, bbox={"boxstyle": "circle,pad=0.25", "fc": c, "ec": "none"})
        mv = out["run1"]["likely_moves_first10"] if c == BLUE else 9
        a.annotate("入口", (0, -.24), (0, -.72), ha="center", fontsize=10, arrowprops={"arrowstyle": "->", "color": INK}); a.set_xlim(-.6, 4.6); a.set_ylim(-1, 4.1); a.axis("off"); a.legend(frameon=False, fontsize=10, loc="upper left"); a.text(4.5, -.75, f"入口から{mv}部屋分を歩く", ha="right", fontsize=10)
    fig.suptitle("20,000回のうち1回目の道順（丸の数字は見る順番）", fontsize=13); save(fig, "a3646_routes.png", SRC + "。上下左右にとなり合う部屋どうしの間が、8mまたは40m。線は見る順で、歩くのは横と縦")

    fig, ax = plt.subplots(figsize=(8.8, 5))
    for k_, (n, c) in ORDERS.items():
        y = np.array([B[d][k_] for d in METERS]); ax.errorbar(METERS, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt="o-", color=c, capsize=3, ms=6, label=n)
        if k_ != "by_time":
            ax.plot(METERS, [B[d][k_ + "_formula"] for d in METERS], ":", color=INK, lw=1.5, zorder=5, label="計算の値" if k_ == "likely" else None)
        for j, d in enumerate((8, 24, 40)):
            ax.plot([d + 1] * 5, [r[k_][0] for r in redo[d]], "o", color=GRAY, ms=3, label="作り直し5通り" if k_ == "by_time" and j == 0 else None)
    e = out["even_meters_formula"]; ax.axvline(e, color=GRAY, ls="--", lw=1); ax.text(e - .6, 5, f"計算では約{e:.1f}mで入れかわる", fontsize=9.5, ha="right")
    ax.set_xlim(0, 63); ax.set_ylim(0, 80); ax.set_xticks([0] + METERS); ax.set_xlabel("となりの部屋までの距離（m）"); ax.set_ylabel("見つかるまでの平均（分）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("主な場では、約24mを境に早い順が入れかわる")
    save(fig, "a3646_by_meters.png", SRC + "。20,000回")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); P = out["places"]; y = np.arange(len(P))
    for a, d in zip(ax, (8, 40)):
        for i, r in enumerate(P):
            v = r[f"{d}m_diff"]; a.barh(i, v, .6, color=BLUE if v > 0 else GREEN, alpha=1 if i == 0 else .55); a.errorbar(v, i, xerr=[[v - r[f"{d}m_low"]], [r[f"{d}m_high"] - v]], color=INK, capsize=3, lw=1)
            a.text(r[f"{d}m_high"] + .25 if v > 0 else r[f"{d}m_low"] - (.25 if d == 8 else 1), i, f"{v:+.2f}".replace("-", "−"), va="center", ha="left" if v > 0 else "right", fontsize=9)
        a.axvline(0, color=INK, lw=.8); a.set_title(f"となりまで{d}m"); a.set_xlabel("端から順−ありそうな順（分）")
    ax[0].set_yticks(y, [r["place"] for r in P], fontsize=9.5); ax[0].invert_yaxis(); ax[0].set_xlim(-4, 14); ax[1].set_xlim(-56, 14)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GREEN)]; ax[1].legend(h, ["ありそうな順が早い", "端から順が早い"], frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, .62))
    fig.tight_layout(); save(fig, "a3646_places.png", SRC + "。20,000回。色のうすい棒は、置き方を1つだけ変えた場")


if __name__ == "__main__":
    main()
