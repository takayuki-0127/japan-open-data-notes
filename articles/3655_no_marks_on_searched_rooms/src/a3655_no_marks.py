"""3655 どの部屋を見たかを書かずにでたらめな部屋を見直し続けると、見た部屋に印を付けるときの何倍の時間がかかり、直前の5部屋だけ覚えていると何倍まで縮むのか？（なくし物の探し方）

印なし：毎回、全部の部屋から同じ割合で1部屋。直前だけ：直前に見た数部屋のほかから同じ割合で1部屋。
印あり：まだ印のない部屋からでたらめに選び、全部に付いたら消してもう1回り。見つかるまでの時間を数える。
"""
import json
from common import *

ART = 3655
SRC = "出典：作成者が置いた架空の20部屋（乱数の種 3645・3655）"
MEMORY = (0, 1, 3, 5, 10, 15)                  # 覚えている、直前に見た部屋の数。0は印なし


class Field:
    """共通の場と、置き方を1つだけ変えた場"""
    def __init__(self, kind="base", seed=FIELD_SEED):
        self.redo = 0 if seed == FIELD_SEED else seed % 100 + 100
        self.cols, self.rows = {"row": (20, 1), "rooms40": (8, 5)}.get(kind, (COLS, ROWS))
        self.n = self.cols * self.rows; self.find = .5 if kind == "find50" else FIND
        self.p, self.room, self.v = draw_field(seed, rooms=self.n, sd={"flat": .5, "steep": 1.5}.get(kind, SD))
        self.walk = walk_seconds(self.cols, self.rows)
        if kind == "cluster":          # でたらめに選んだ1部屋から近い順に、大きい割合を置く
            c = np.random.default_rng([seed, 3]).integers(self.n, size=RUNS); near = np.argsort(self.walk[c], 1, kind="stable")
            q = np.empty_like(self.p); np.put_along_axis(q, near, np.sort(self.p, 1)[:, ::-1], 1); self.p = q
            self.room = pick_room(q, np.random.default_rng([seed, 1]).random(RUNS))
        self.likely = likely_order(self.p); self.k = found_try(self.v, self.find)

    def rng(self, i=0):
        return np.random.default_rng([ART, i] if not self.redo else [ART, self.redo, i])


KINDS = {"flat": "弱い偏り", "steep": "強い偏り", "cluster": "近くに集まる", "find50": "1回で5割", "row": "1列", "rooms40": "40部屋"}
REMAKE = [364501, 364502, 364503, 364504, 364505]


def m(x):
    """秒の列を分にして、平均と幅"""
    return mean_band(np.asarray(x) / 60)


def pc(x):
    return mean_band(np.asarray(x, float) * 100)


def dist(x):
    x = np.asarray(x) / 60
    return {"median": float(q_inv(x, .5)), "p90": float(q_inv(x, .9)), "max": float(x.max())}


def field_result():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")


def write_json(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def show(ax, x, band, color, **kw):
    """値の点と幅の線"""
    b = np.array(band); ax.errorbar(x, b[:, 0], yerr=[b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], color=color, ecolor=INK, elinewidth=1, capsize=3, **kw)


def marked(f):
    """印あり。時間（秒）、見た部屋の数、物のある部屋を初めて見たのが何部屋目か"""
    r = f.rng(); me = np.arange(RUNS); t = np.zeros(RUNS, np.int64); here = np.zeros(RUNS, np.int64); out = np.zeros(RUNS, np.int64); looks = np.zeros(RUNS, np.int64)
    for lap in range(1, f.k.max() + 1):
        q = np.argsort(r.random((RUNS, f.n)), 1); leg = np.cumsum(f.walk[q[:, :-1], q[:, 1:]], 1)
        at = f.walk[here, q[:, 0]][:, None] + np.concatenate([np.zeros((RUNS, 1), np.int64), leg], 1) + LOOK_S * np.arange(1, f.n + 1)
        pos = (q == f.room[:, None]).argmax(1); e = f.k == lap; out[e] = (t + at[me, pos])[e]; looks[e] = (lap - 1) * f.n + pos[e] + 1
        if lap == 1:
            meet = pos + 1
        t += at[:, -1]; here = q[:, -1]
    return out, looks, meet


def recall(f, memory):
    """直前の memory 部屋のほかから、同じ割合で1部屋を選んで見る。返り値は marked と同じ"""
    u = f.rng(1 + memory); n = RUNS; t, here, seen, looks, out, meet = (np.zeros(n, np.int64) for _ in range(6)); live = np.arange(n); last = np.full((n, f.n), -10**6); step = 0
    while len(live):
        w = np.cumsum(step - last[live] > memory, 1); pick = np.floor(u.random(n)[live] * w[:, -1]).astype(int); r = (w <= pick[:, None]).sum(1)
        t[live] += f.walk[here[live], r] + LOOK_S; here[live] = r; last[live, r] = step; looks[live] += 1; hit = r == f.room[live]; seen[live] += hit
        new = live[hit & (seen[live] == 1)]; meet[new] = step + 1; d = seen[live] >= f.k[live]; out[live[d]] = t[live[d]]; live = live[~d]; step += 1
    return out, looks, meet


def by_root_share(f):
    """印なしで、ありそうな割合の平方根に比例して部屋を選ぶ"""
    g = f.rng(60); n = RUNS; t, here, seen, out = (np.zeros(n, np.int64) for _ in range(4)); live = np.arange(n); w = np.cumsum(np.sqrt(f.p), 1); w /= w[:, -1:]
    while len(live):
        q = np.minimum((w[live] <= g.random(n)[live][:, None]).sum(1), f.n - 1); t[live] += f.walk[here[live], q] + LOOK_S; here[live] = q
        seen[live] += q == f.room[live]; d = seen[live] >= f.k[live]; out[live[d]] = t[live[d]]; live = live[~d]
    return out


def calc_looks(f, memory=None):
    """見る部屋の数の平均（計算の値）。初めて物のある部屋を見るまでの数と、1回見落としてからもう1度見るまでの数に分ける。memory=None は印あり"""
    n = f.n; meet = (n + 1) / 2 if memory is None else memory * (memory + 1) / (2 * n) + n - memory
    return {"until_first": meet, "between": n, "total": meet + (1 - f.find) / f.find * n}


def scene(f, memory):
    mark, looks, meet = marked(f); C = calc_looks(f); o = {"mark": {"minutes": m(mark), **dist(mark), "looks": mean_band(looks), "until_first": mean_band(meet), "calc": C}}; T = {"mark": mark}
    for q in memory:
        a, l, h = recall(f, q); T[q] = a; c = calc_looks(f, q)
        o[f"last{q}"] = {"minutes": m(a), **dist(a), "times": ratio_band(a, mark), "looks": mean_band(l), "until_first": mean_band(h), "calc": c, "calc_looks_times": c["total"] / C["total"], "earlier_than_mark_pct": pc(a < mark),
                         "again_until_found": mean_band((l - h)[f.k > 1] / (f.k - 1)[f.k > 1])}
    return o, T


def main():
    f = Field(); out = {"field_check": field_result()}; o, T = scene(f, MEMORY); out["main"] = o
    out["no_mark_likely_rooms_more"] = m(by_root_share(f)); out["likely_order"] = m(cycle_time(f.likely, f.room, f.k, f.walk))
    out["last5_shrinks_no_mark_pct"] = [100 * (1 - z) for z in (lambda r: (r[0], r[2], r[1]))(ratio_band(T[5], T[0]))]
    f5 = [Field(seed=s) for s in REMAKE]; out["likely_order_remake"] = {str(s): float(cycle_time(g.likely, g.room, g.k, g.walk).mean() / 60) for s, g in zip(REMAKE, f5)}; out["likely_order_calc"] = float(cycle_mean(f.likely, f.p, f.walk).mean() / 60); del f5
    out["remake"] = {str(s): scene(Field(seed=s), (0, 5))[0] for s in REMAKE}; out["kinds"] = {k: scene(Field(k), (0, 5))[0] for k in KINDS}
    write_json(out)
    H = ["times", "times_low", "times_high", "minutes", "minutes_low", "minutes_high", "looks", "looks_calc", "until_first", "until_first_calc", "median", "p90"]
    row = lambda d: [*d.get("times", (1., 1., 1.)), *d["minutes"], d["looks"][0], float(d["calc"]["total"]), d["until_first"][0], float(d["calc"]["until_first"]), d["median"], d["p90"]]
    write_csv(DATA / "by_memory.csv", ["way"] + H, [[k] + row(d) for k, d in o.items()])
    write_csv(RES / "settings.csv", ["changed", "value", "way"] + H, [[n, k, w] + row(d) for n in ("remake", "kinds") for k, z in out[n].items() for w, d in z.items()])
    edge = np.arange(0, 241, 10); frac = lambda a: [float(100 * (a / 60 > e).mean()) for e in edge]
    left = {k: frac(T[k]) for k in ("mark", 0, 5)}; write_csv(DATA / "not_found_yet.csv", ["minutes", "mark", "no_mark", "last5"], [[int(e), left["mark"][i], left[0][i], left[5][i]] for i, e in enumerate(edge)])

    # ---- 図1：覚えている部屋の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); show(ax, MEMORY, [o[f"last{q}"]["times"] for q in MEMORY], ORANGE, marker="o", lw=1.8, ms=7, label="数えた時間の倍率")
    ax.plot(MEMORY, [o[f"last{q}"]["calc_looks_times"] for q in MEMORY], ":", color=INK, label="見る部屋の数の倍率（計算の値）"); ax.axhline(1, color=BLUE, lw=1.5, ls="--", label="印あり（でたらめな順）＝1倍")
    for q in MEMORY: ax.text(q + .25, o[f"last{q}"]["times"][0] + (.025 if q != 1 else -.11), f"{round_half_up(o[f'last{q}']['times'][0], 2):.2f}倍", fontsize=9.5)
    ax.set_xticks(MEMORY); ax.set_xticklabels(["0\n（印なし）"] + [str(q) for q in MEMORY[1:]]); ax.set_xlim(-.6, 16.5); ax.set_ylim(0, 1.7); ax.set_xlabel("覚えている、直前に見た部屋の数"); ax.set_ylabel("見つかるまでの平均の時間（印ありの何倍）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_title("直前の部屋を覚えている数が増えるほど、印ありに近づく"); save(fig, "a3655_by_memory.png", SRC + "。縦の線は幅", y=-.06)

    # ---- 図2：まだ見つからない回 ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); ax.plot(edge, left[0], color=ORANGE, lw=2, label="印なし"); ax.plot(edge, left[5], color=ORANGE, lw=2, ls="--", label="直前の5部屋だけ覚えている"); ax.plot(edge, left["mark"], color=BLUE, lw=2, marker="o", mfc="white", ms=5, label="印あり（ありそうな順ではなく、でたらめな順）")
    ax.set_xlim(0, 240); ax.set_ylim(0, 100); ax.set_xticks(range(0, 241, 30)); ax.set_xlabel("入口を出てからの時間（分）"); ax.set_ylabel("まだ見つからない回（%）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("印がないと、長くかかる回が残る"); save(fig, "a3655_not_found_yet.png", SRC)

    # ---- 図3：どこで差が付くか ----
    fig, ax = plt.subplots(figsize=(8.4, 3.9)); keys = [("last0", "印なし"), ("last5", "直前の5部屋"), ("last10", "直前の10部屋"), ("mark", "印あり")]
    for i, (k, n) in enumerate(keys):
        a = o[k]["until_first"][0]; l = o[k]["looks"][0]; w = k == "mark"
        ax.barh(i, a, color="white" if w else ORANGE, edgecolor=BLUE if w else ORANGE, height=.55, lw=1.6); ax.barh(i, l - a, left=a, color="white", edgecolor=BLUE if w else ORANGE, hatch="///", height=.55, lw=1.6)
        ax.text(a / 2, i, f"{round_half_up(a, 1)}", ha="center", va="center", color=INK, fontsize=10); ax.text(a + (l - a) / 2, i, f"{round_half_up(l - a, 1)}", ha="center", va="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_yticks(range(4)); ax.set_yticklabels([n for _, n in keys]); ax.invert_yaxis(); ax.set_xlim(0, 32); ax.set_xlabel("見た部屋の数の平均（同じ部屋を見直した分も数える）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=GRAY, ec=GRAY, label="物のある部屋を初めて見るまで"), Patch(fc="white", ec=GRAY, hatch="///", label="見落としてから見つかるまで")], frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(.45, -.17))
    ax.set_title("差が付くのは、物のある部屋を初めて見るまで"); save(fig, "a3655_where_gap.png", SRC, y=-.13)


if __name__ == "__main__":
    main()
