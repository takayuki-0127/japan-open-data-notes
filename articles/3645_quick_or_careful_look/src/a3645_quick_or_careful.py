"""3645 2分ざっと見て5割見つける探し方と、4分ていねいに見て75%見つける探し方を、同じ場でくり返して比べる

共通の場（乱数の種3645）の20,000回を使う。場面で足す乱数はない。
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


WAYS = {"skim2_50": (120, .5), "care4_75": (240, .75), "care6_90": (360, .9)}
SHARES = [.5, .55, .6, .65, .7, .75, .8, .85, .9, .95]


def times(f, order, look, find):
    k = found_try(f.v, find)
    if order == "lower":
        return lower_time(f.p, f.room, k, f.walk, look, find)
    return cycle_time(f.likely if order == "likely" else f.edge, f.room, k, f.walk, look)


def formula(f, order, look, find):
    return float(cycle_mean(f.likely if order == "likely" else f.edge, f.p, f.walk, look, find).mean() / 60)


def three_orders(f):
    """3つの順で、ざっと・ていねい・その差（ざっと−ていねい。プラスならていねいが短い）"""
    o = {}
    for order in ("likely", "lower", "edge"):
        a, b = (times(f, order, *WAYS[w]) for w in ("skim2_50", "care4_75"))
        o |= {f"{order}_skim": m(a), f"{order}_care": m(b), f"{order}_diff": m(a - b)}
        if order != "lower":
            x, y = (formula(f, order, *WAYS[w]) for w in ("skim2_50", "care4_75"))
            o |= {f"{order}_skim_formula": x, f"{order}_care_formula": y, f"{order}_diff_formula": x - y}
        if order == "likely":
            o["skim_earlier_pct"] = pct(a < b)
    for s in (.65, .85):
        o[f"likely_diff_care{int(s * 100)}"] = m(times(f, "likely", 120, .5) - times(f, "likely", 240, s))
    return o


def by_steps(f, order, look, find, runs=1000):
    """別の作り：1回ずつ、部屋をたどって足す"""
    k = found_try(f.v, find); out = []
    for r in range(runs):
        t = here = seen = i = 0; b = [float(x) for x in f.p[r]]; seq = f.likely[r].tolist()
        while True:
            to = max(range(f.n), key=lambda j: (b[j], -j)) if order == "lower" else seq[i % f.n]
            t += (abs(here_xy[here][0] - here_xy[to][0]) + abs(here_xy[here][1] - here_xy[to][1])) * STEP_S + look
            here = to; i += 1; b[to] *= 1 - find; seen += to == f.room[r]
            if seen == k[r]:
                out.append(t); break
    return np.array(out)


here_xy = grid().tolist()


def main():
    out = start(); f = Field(); T = {}
    out["main"] = three_orders(f)
    for w, (look, find) in WAYS.items():
        T[w] = times(f, "likely", look, find)
        lap = lambda o: float((cycle_time(o, f.room, 2, f.walk, look) - cycle_time(o, f.room, 1, f.walk, look)).mean() / 60)
        first = cycle_time(f.likely, f.room, np.ones(RUNS, int), f.walk, look)
        out[w] = {"mean": m(T[w]), "formula": formula(f, "likely", look, find), "dist": dist(T[w]), "first_lap": m(first), "after_first_lap": m(T[w] - first),
                  "lap_minutes": lap(f.likely), "found_in_first_lap_pct": pct(found_try(f.v, find) == 1)}
    a, b = T["skim2_50"], T["care4_75"]; d = (a - b) / 60
    out["each_run"] = {"skim_earlier_pct": pct(a < b), "care_earlier_pct": pct(a > b), "same_pct": pct(a == b),
                       "mean_gap_when_skim_earlier": float(-d[d < 0].mean()), "mean_gap_when_care_earlier": float(d[d > 0].mean())}
    e1 = {w: cycle_time(f.edge, f.room, np.ones(RUNS, int), f.walk, WAYS[w][0]) for w in ("skim2_50", "care4_75")}
    out["edge_steps"] = {w: {"first_lap": m(e1[w]), "after_first_lap": m(times(f, "edge", *WAYS[w]) - e1[w])} for w in e1}
    out["skim-care6"] = m(a - T["care6_90"])

    # 4分で見つかる割合を変える
    sweep = []; base = {o: times(f, o, 120, .5) for o in ("likely", "lower", "edge")}
    for s in SHARES:
        r = {"care_share_pct": round(s * 100)}
        for o in ("likely", "lower", "edge"):
            v = m(base[o] - times(f, o, 240, s)); r |= {f"{o}_diff": v[0], f"{o}_low": v[1], f"{o}_high": v[2]}
            r[f"{o}_formula"] = formula(f, o, 120, .5) - formula(f, o, 240, s) if o != "lower" else ""
        sweep.append(r)
    out["sweep"] = sweep; write_csv(DATA / "by_care_share.csv", sweep)
    out["even_share_formula_pct"] = {}
    for o in ("likely", "edge"):
        lo, hi, goal = .5, .99, formula(f, o, 120, .5)
        for _ in range(30):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if formula(f, o, 240, mid) > goal else (lo, mid)
        out["even_share_formula_pct"][o] = 100 * hi

    redo = [three_orders(Field(seed=s)) for s in REDO]
    out["remake"] = {k: spread(redo, k) for k in redo[0]}
    out["places"] = []
    for kd in ("base", "flat", "steep", "cluster", "row", "rooms40"):
        o = three_orders(Field(kd)); out["places"].append({"place": KINDS[kd]} | {f"{x}_{n}": o[f"{x}_diff"][i] for x in ("likely", "lower", "edge") for i, n in enumerate(("diff", "low", "high"))})
    write_csv(RES / "places.csv", out["places"])
    out["by_steps_1000_equal"] = {f"{o}_{w}": bool((by_steps(f, o, *WAYS[w]) == times(f, o, *WAYS[w])[:1000]).all()) for o in ("likely", "lower") for w in ("skim2_50", "care4_75")}
    cut = np.arange(-600, 601, 20); h = np.histogram(np.clip(d, -599, 599), cut)[0]
    write_csv(DATA / "gap_each_run.csv", [{"from_min": int(x), "to_min": int(x + 20), "runs": int(n)} for x, n in zip(cut, h)])
    finish(out, "a3645_main.json")

    SRC = "出典：作成者が置いた架空の20部屋（乱数の種 3645）。20,000回"
    M = out["main"]; R = out["remake"]
    def pair(ax, vals, keys, face, hatch, forms):
        for i, (v, k) in enumerate(zip(vals, keys)):
            ax.bar(i, v[0], .55, facecolor=face[i], edgecolor=INK if hatch[i] is None else PURPLE, linewidth=.8, hatch=hatch[i], zorder=2)
            ax.errorbar(i, v[0], [[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=4, lw=1.2, zorder=4)
            ax.plot([i + .36] * 2, R[k], color=GRAY, lw=5, solid_capstyle="butt", zorder=3, label="作り直し5通りの範囲" if i == 0 else None)
            if forms:
                ax.plot([i - .32, i + .32], [forms[i]] * 2, color=INK, ls=":", lw=1.6, zorder=5, label="計算の値" if i == 0 else None)
            ax.text(i, v[2] + 2.5, f"{v[0]:.2f}分", ha="center", fontsize=11)
        ax.set_xticks([0, 1], ["ざっと\n（2分・50%）", "ていねい\n（4分・75%）"]); ax.set_ylim(0, 80); ax.set_ylabel("見つかるまでの平均（分）")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    pair(ax[0], [M["likely_skim"], M["likely_care"]], ["likely_skim", "likely_care"], [BLUE, ORANGE], [None, None], [M["likely_skim_formula"], M["likely_care_formula"]])
    ax[0].legend(frameon=False, fontsize=9, loc="upper right"); ax[0].set_title("ありそうな順の平均では、ていねいが短い")
    bins = np.arange(-200, 201, 10)
    ax[1].hist(np.clip(d[d < 0], -199, 0), bins, color=BLUE, label=f"ざっとが早い回（{100 * (d < 0).mean():.1f}%）"); ax[1].hist(np.clip(d[d > 0], 0, 199), bins, color=ORANGE, label=f"ていねいが早い回（{100 * (d > 0).mean():.1f}%）")
    ax[1].axvline(0, color=INK, lw=.8); ax[1].set_xlabel("ざっと−ていねい（分。200分より離れた回は両端に入れた）"); ax[1].set_ylabel("回の数"); ax[1].legend(frameon=False, fontsize=9); ax[1].set_title("1回ごとでは、ざっとが早い回のほうが多い")
    fig.tight_layout(); save(fig, "a3645_likely_order.png", SRC + "。ありそうな順で探した場合")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    pair(ax[0], [M["lower_skim"], M["lower_care"]], ["lower_skim", "lower_care"], [PURPLE, "white"], [None, "///"], None)
    ax[0].legend(frameon=False, fontsize=9, loc="upper right"); ax[0].set_title("外れた分を下げる順")
    for i, (o, c) in enumerate((("likely", BLUE), ("lower", PURPLE), ("edge", GREEN))):
        v = M[f"{o}_diff"]; ax[1].errorbar(v[0], i, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=8, color=c, ecolor=INK, capsize=4, zorder=4)
        ax[1].plot([r[f"{o}_diff"][0] for r in redo], [i - .2] * 5, "o", ms=4, color=GRAY, label="作り直し5通り" if i == 0 else None); ax[1].text(v[0], i + .2, f"{v[0]:+.2f}分".replace("-", "−"), ha="center", va="center", fontsize=10, zorder=5, bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ax[1].axvline(0, color=INK, lw=.8); ax[1].set_yticks([0, 1, 2], ["ありそうな順", "外れた分を\n下げる順", "端から順"]); ax[1].set_ylim(-.5, 2.6); ax[1].set_xlim(-10, 10); ax[1].invert_yaxis()
    ax[1].set_ylim(2.6, -.5); ax[1].set_xlabel("ざっと−ていねい（分）　←ざっとが短い　　ていねいが短い→"); ax[1].legend(frameon=False, fontsize=9, loc="lower right"); ax[1].set_title("探す順で、短いほうが入れかわる")
    fig.tight_layout(); save(fig, "a3645_by_order.png", SRC)

    fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = [r["care_share_pct"] for r in sweep]
    for o, c, n in (("likely", BLUE, "ありそうな順"), ("lower", PURPLE, "外れた分を下げる順"), ("edge", GREEN, "端から順")):
        y = np.array([r[f"{o}_diff"] for r in sweep]); ax.errorbar(x, y, [y - [r[f"{o}_low"] for r in sweep], [r[f"{o}_high"] for r in sweep] - y], fmt="o-", ms=5, color=c, capsize=3, label=n)
        if o != "lower":
            ax.plot(x, [r[f"{o}_formula"] for r in sweep], ":", color=INK, lw=1.6, zorder=5, label="計算の値" if o == "likely" else None)
    ax.axhline(0, color=INK, lw=.8); ax.axvline(75, color=GRAY, lw=1, ls="--"); ax.text(75.4, -52, "主な置き方", fontsize=9, color=INK)
    ax.set_xlabel("4分見たときに見つかる割合（%）"); ax.set_ylabel("ざっと−ていねい（分）\nプラスは、ていねいが短い", linespacing=1.5); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("4分でどれだけ見つかるかで、向きが変わる")
    save(fig, "a3645_care_share.png", SRC + "。ざっと見る側は2分・50%のまま")


if __name__ == "__main__":
    main()
