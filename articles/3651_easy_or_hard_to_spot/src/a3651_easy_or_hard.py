"""3651 見つけやすい物（1回で9割）と見つけにくい物（1回で3割）で、ありそうな順の得は、でたらめな順に比べて何%ずつか（なくし物の探し方）

得＝1−ありそうな順の平均÷でたらめな順の平均。分の得＝でたらめな順の平均−ありそうな順の平均。
"""
import csv, json
from common import *

REMAKE = (364501, 364502, 364503, 364504, 364505)      # 場を作り直す5通りの種
KINDS = (("主な場", "base"), ("弱い偏り", "flat"), ("強い偏り", "steep"), ("ありそうな部屋が近くに集まる", "cluster"),
         ("1回で5割", "find50"), ("20部屋が1列", "row"), ("40部屋", "rooms40"))


class Field:
    """共通の場と、置き方を1つだけ変えた場。p＝ありそうな割合、room＝物のある部屋、v＝見つかるかを決める値"""
    def __init__(self, kind="base", seed=FIELD_SEED):
        self.seed, self.redo = seed, 0 if seed == FIELD_SEED else seed % 100 + 100
        self.cols, self.rows = {"row": (20, 1), "rooms40": (8, 5)}.get(kind, (COLS, ROWS)); self.n = self.cols * self.rows
        self.find = .5 if kind == "find50" else FIND; self.walk = walk_seconds(self.cols, self.rows)
        self.p, self.room, self.v = draw_field(seed, rooms=self.n, sd={"flat": .5, "steep": 1.5}.get(kind, SD))
        if kind == "cluster":          # でたらめに選んだ1部屋から近い順に、大きい割合を置く
            c = np.random.default_rng([seed, 3]).integers(self.n, size=RUNS); near = np.argsort(self.walk[c], 1, kind="stable")
            q = np.empty_like(self.p); np.put_along_axis(q, near, np.sort(self.p, 1)[:, ::-1], 1); self.p = q
            self.room = pick_room(q, np.random.default_rng([seed, 1]).random(RUNS))
        self.likely, self.edge = likely_order(self.p), edge_order(RUNS, self.n)

    def rng(self, art):
        """場面で引く乱数（作り直しでは別の並びを使う）"""
        return np.random.default_rng([art, 0] if not self.redo else [art, self.redo, 0])


def mins(x):
    """秒の列の平均と幅を、分で"""
    return mean_band(np.asarray(x) / 60)


def pc(x):
    """当てはまる回の割合と幅（%）"""
    return mean_band(np.asarray(x, float) * 100)


def span(rows, i=0):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    v = [r[i] if isinstance(r, (tuple, list)) else r for r in rows]; return [float(min(v)), float(max(v))]


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp); w.writerow(head)
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, (float, np.floating)) else x for x in r])


def finish(out, art):
    got = rounded(field_check()); out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    json.dump(out, open(RES / f"a{art}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("field_check", out["field_check"]["all_equal"])


FINDS = (.9, .8, .7, .6, .5, .4, .3, .2)      # 1回見て見つかる割合


def gain(a, b):
    """b に比べた a の得（%）と幅"""
    r, lo, hi = ratio_band(a, b); return [100 * (1 - r), 100 * (1 - hi), 100 * (1 - lo)]


def count(f, find, lower=True):
    """1つの見つけやすさで、4つの順を比べる"""
    rnd = np.argsort(f.rng(3651).random((RUNS, f.n)), 1)          # でたらめな順：1回だけ並べ、同じ順で回り続ける
    k = found_try(f.v, find); T = {n: cycle_time(o, f.room, k, f.walk) for n, o in (("likely", f.likely), ("random", rnd), ("edge", f.edge))}
    C = {n: cycle_mean(o, f.p, f.walk, find=find).mean() / 60 for n, o in (("likely", f.likely), ("random", rnd), ("edge", f.edge))}
    o = {"minutes": {n: mins(t) for n, t in T.items()}, "formula_minutes": {n: float(c) for n, c in C.items()},
         "gain_pct": gain(T["likely"], T["random"]), "gain_min": mins(T["random"] - T["likely"]), "formula_gain_pct": float(100 * (1 - C["likely"] / C["random"])), "formula_gain_min": float(C["random"] - C["likely"]),
         "vs_edge_pct": gain(T["likely"], T["edge"]), "vs_edge_min": mins(T["edge"] - T["likely"]), "likely_later_pct": pc(T["likely"] > T["random"]), "first_try_pct": pc(k == 1),
         "median": {n: float(q_inv(t, .5) / 60) for n, t in T.items()}}
    one = np.ones(RUNS, np.int64); first = {n: cycle_time(q, f.room, one, f.walk) for n, q in (("likely", f.likely), ("random", rnd))}
    o["first_lap_gain_min"] = mins(first["random"] - first["likely"]); o["later_laps_gain_min"] = mins((T["random"] - first["random"]) - (T["likely"] - first["likely"]))
    if lower:
        x = lower_time(f.p, f.room, k, f.walk, find=find); T["lower"] = x; o["minutes"]["lower"] = mins(x); o["lower_gain_pct"] = gain(x, T["random"]); o["lower_gain_min"] = mins(T["random"] - x); o["median"]["lower"] = float(q_inv(x, .5) / 60)
        o["lower_vs_edge_pct"] = gain(x, T["edge"])
    return o, T, rnd, k


def one_by_one(f, order, i, find):
    """別の作り：決めた順を、1回分ずつ、見つかるまで1部屋ずつたどる（秒）"""
    t = here = tries = step = 0
    while True:
        r = int(order[i, step % f.n]); step += 1; t += int(f.walk[here, r]) + LOOK_S; here = r
        if r == f.room[i]:
            tries += 1
            if f.v[i, tries - 1] < find:
                return t


def main():
    f = Field(); out = {"by_find": {}}; same = []; rows = []
    for q in FINDS:
        o, T, rnd, k = count(f, q); out["by_find"][str(q)] = o
        rows.append([q * 100, *o["gain_pct"], o["formula_gain_pct"], *o["gain_min"], *o["lower_gain_pct"], *o["vs_edge_pct"], *(o["minutes"][n][0] for n in ("likely", "random", "lower", "edge"))])
        if q in (.9, .3):
            same += [all(one_by_one(f, od, i, q) == T[n][i] for i in range(1000)) for n, od in (("likely", f.likely), ("random", rnd))]
    out["one_by_one_equal"] = all(same)
    write_csv(DATA / "by_find.csv", ["find_pct", *(f"{a}{b}" for a in ("gain_pct",) for b in ("", "_low", "_high")), "gain_pct_formula", *(f"{a}{b}" for a in ("gain_min", "lower_gain_pct", "vs_edge_pct") for b in ("", "_low", "_high")),
                                    "likely_min", "random_min", "lower_min", "edge_min"], rows)
    out["kinds"] = {}
    for n, kd in KINDS:
        if kd != "find50":             # 見つかる割合は場面で決めるので、「1回で5割」の置き方は使わない
            g = Field(kd); out["kinds"][n] = {str(q): count(g, q)[0] for q in (.9, .3)}
    re = [{q: count(Field(seed=s), q)[0] for q in (.9, .3)} for s in REMAKE]
    out["remake"] = {str(q): {k: span([r[q][k] for r in re]) for k in ("gain_pct", "gain_min", "lower_gain_pct", "vs_edge_pct", "formula_gain_pct", "later_laps_gain_min")} for q in (.9, .3)}
    keys = ("gain_pct", "gain_min", "lower_gain_pct", "vs_edge_pct")
    write_csv(RES / "cases.csv", ["case", "find_pct", *(f"{a}{b}" for a in keys for b in ("", "_low", "_high"))], [[n, float(q) * 100, *(x for k in keys for x in r[k])] for n, d in out["kinds"].items() for q, r in d.items()])

    src = "出典：作成者が置いた架空のデータ（記事3651）。架空の20部屋、20,000回。"; B = out["by_find"]
    # 図1：割合で見た得と、分で見た得
    x = np.array(FINDS) * 100; fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4))
    for ax, k, yl, t, top, u in ((axs[0], "gain_pct", "でたらめな順に比べた得（%）", "見つけにくいほど、割合では縮む", 45, "%"), (axs[1], "gain_min", "でたらめな順に比べた得（分）", "分では、ほぼ同じ", 16, "分")):
        v = np.array([B[str(q)][k] for q in FINDS]); ax.fill_between(x, v[:, 1], v[:, 2], color=LIGHT, alpha=.6, lw=0, label="平均の幅"); ax.plot(x, v[:, 0], "o-", color=BLUE, lw=2, label="数えた値")
        ax.plot(x, [B[str(q)]["formula_" + k] for q in FINDS], ":", color=INK, lw=1.4, label="計算の値")
        for q in (.9, .3):
            y = B[str(q)][k][0]; ax.text(q * 100, y + top * .045, f"{round_half_up(y, 2):.2f}{u}", ha="center", fontsize=10)
        ax.set(xlim=(13, 97), ylim=(0, top), xlabel="1回見て見つかる割合（%）", ylabel=yl); ax.set_title(t, fontsize=12.5); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); save(fig, "a3651_pct_and_minutes.png", src + "ありそうな順の得")
    # 図2：順ごとの時間
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, q, t in ((axs[0], .9, "見つけやすい物（1回で9割）"), (axs[1], .3, "見つけにくい物（1回で3割）")):
        N = ("likely", "random", "edge", "lower"); v = [B[str(q)]["minutes"][n] for n in N]; ax.bar(range(4), [r[0] for r in v], .65, color=[BLUE, ORANGE, GREEN, PURPLE])
        ax.errorbar(range(4), [r[0] for r in v], yerr=[[r[0] - r[1] for r in v], [r[2] - r[0] for r in v]], fmt="none", ecolor=INK, capsize=3, lw=1); top = max(r[0] for r in v) * 1.18
        for i, r in enumerate(v):
            ax.text(i, r[2] + top * .015, f"{round_half_up(r[0], 2):.2f}", ha="center", fontsize=10)
        ax.set_xticks(range(4), ["ありそうな順", "でたらめな順", "端から順", "外れた分を\n下げる順"], fontsize=10); ax.set_ylim(0, top); ax.set_title(t, fontsize=12.5)
    axs[0].set_ylabel("見つかるまでの平均（分）"); fig.tight_layout(); save(fig, "a3651_minutes_by_order.png", src + "線は、平均の幅。左右で縦の目もりが違う")
    # 図3：見つけやすさと、比べる相手・下げる順
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for k, c, n, mk in (("lower_gain_pct", PURPLE, "外れた分を下げる順（でたらめな順に比べて）", "D"), ("gain_pct", BLUE, "ありそうな順（でたらめな順に比べて）", "o"), ("vs_edge_pct", GREEN, "ありそうな順（端から順に比べて）", "s")):
        v = np.array([B[str(q)][k] for q in FINDS]); ax.fill_between(x, v[:, 1], v[:, 2], color=c, alpha=.18, lw=0); ax.plot(x, v[:, 0], mk + "-", color=c, lw=2, ms=6, label=n)
    ax.axhline(0, color=INK, lw=1); ax.set(xlim=(15, 95), ylim=(-12, 62), xlabel="1回見て見つかる割合（%）", ylabel="得（%）"); ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("見つけにくい物では、外れたあとに順を変えるかで得が分かれる"); save(fig, "a3651_lower_order.png", src + "0より下は、比べる相手のほうが早い")
    finish(out, 3651)


if __name__ == "__main__":
    main()
