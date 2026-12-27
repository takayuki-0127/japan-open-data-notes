"""記事3898：板をでたらめに置いたときと、左上から順に置いたときに、置けなくなって残るマスの割合を数える"""
import csv, json
from common import *

NO = 3898; RUNS = 20000
SRC = f"出典：作成者が置いた架空の枠と板（乱数の種 {NO}）"
gen = lambda *a: np.random.default_rng(list(a))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def measure(x, cells):
    """x＝1回ごとの残るマスの数"""
    m, lo, hi = mean_band(x); f = float((x == 0).mean()); e = 1.96 * np.sqrt(f * (1 - f) / len(x))
    return {"runs": len(x), "left_pct": m / cells * 100, "left_low": lo / cells * 100, "left_high": hi / cells * 100, "left_cells": m,
            "full_runs": int((x == 0).sum()), "full_pct": f * 100, "full_low": (f - e) * 100, "full_high": (f + e) * 100, "max_left_cells": int(x.max())}


def cell_first(n, runs, rng):
    """マスを先にでたらめに選び、置ける向きの中から1つを選ぶ置き方。置けるマスがなくなったときの残るマスの数"""
    o = np.argsort(rng.random((runs, n * n)), 1); u = rng.random((runs, n * n, 4)); q = np.zeros((runs, n + 2, n + 2), bool); q[:, 1:-1, 1:-1] = True
    r = np.arange(runs); dy, dx = np.array([0, 0, 1, -1]), np.array([1, -1, 0, 0])
    for k in range(n * n):
        y, x = np.divmod(o[:, k], n); y, x = y + 1, x + 1
        ok = q[r[:, None], y[:, None] + dy, x[:, None] + dx] & q[r, y, x][:, None]; d = np.where(ok, u[:, k], -1).argmax(1); g = ok.any(1)
        q[r[g], y[g], x[g]] = False; q[r[g], (y + dy[d])[g], (x + dx[d])[g]] = False
    return q.sum((1, 2))


def one_by_one(h, w, runs, rng):
    """素朴な作り：置ける2マスの組を毎回全部並べ、そこから1つ選んで置く"""
    P, _ = places(h, w); out = []
    for _ in range(runs):
        free = np.ones(h * w, bool)
        while True:
            ok = np.flatnonzero(free[P].all(1))
            if not len(ok):
                break
            free[P[ok[rng.integers(len(ok))]]] = False
        out.append(free.sum())
    return np.array(out)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    frames = [(4, 4, RUNS), (6, 6, RUNS), (7, 7, RUNS), (8, 8, RUNS), (12, 12, RUNS), (24, 24, 2000), (3, 12, RUNS), (2, 18, RUNS)]
    R, O, by, keep, rows_o, where = {}, {}, {}, {}, {}, {}
    for h, w, r in frames:
        n = f"{h}x{w}"; K = at_random(h, w, r, gen(NO, h, w, 0)); Q = in_order(h, w, r, gen(NO, h, w, 1)); a, b = left_over(K), left_over(Q)
        R[n], O[n] = measure(a, h * w), measure(b, h * w); keep[n] = (a, b)
        rows_o[n] = [int(v) for v in (Q == EMPTY).sum((0, 2))]            # 順に置いて空いたマスが、どの行にあったか
        if n in ("6x6", "12x12"):
            by[n] = (K[0].copy(), Q[0].copy()); e = np.zeros((h, w), bool); e[[0, -1]] = True; e[:, [0, -1]] = True; z = (K == EMPTY).mean(0)
            where[n] = {"edge_cells_left_pct": float(z[e].mean() * 100), "inside_cells_left_pct": float(z[~e].mean() * 100)}
    out["random"], out["in_order"], out["in_order_empty_by_row"], out["random_where"] = R, O, rows_o, where
    out["last_row_left_pct"] = {f"{h}x{w}": rows_o[f"{h}x{w}"][-1] / r / w * 100 for h, w, r in frames}      # いちばん下の行のマスのうち、空いた割合
    out["empty_only_in_last_row"] = all(sum(v[:-1]) == 0 for v in rows_o.values())
    out["left_cells_counts"] = {n: {k: {int(i): int(c) for i, c in zip(*np.unique(x, return_counts=True))} for k, x in zip(("random", "in_order"), keep[n])} for n in ("6x6", "12x12")}
    out["order_full_exact_pct"] = {f"{h}x{w}": float(order_weight(all_ways(h, w)).sum() * 100) for h, w in ((4, 4), (6, 6), (6, 8))}
    out["remake"] = {}; out["order_p_flat"] = {}; out["cell_first"] = {}
    for n in (6, 12):
        t = {"seed": [], "random": [], "in_order": [], "random_full_runs": []}
        for s in range(NO * 100 + 1, NO * 100 + 6):
            a = measure(left_over(at_random(n, n, RUNS, gen(s, n, n, 0))), n * n); b = measure(left_over(in_order(n, n, RUNS, gen(s, n, n, 1))), n * n)
            t["seed"].append(s); t["random"].append(a["left_pct"]); t["in_order"].append(b["left_pct"]); t["random_full_runs"].append(a["full_runs"])
        t["random_full_runs_total"] = sum(t["random_full_runs"]); out["remake"][f"{n}x{n}"] = t
        out["order_p_flat"][f"{n}x{n}"] = {str(p): O[f"{n}x{n}"] if p == .5 else measure(left_over(in_order(n, n, RUNS, gen(NO, n, n, 1), p)), n * n) for p in (.1, .3, .5, .7, .9)}
        out["cell_first"][f"{n}x{n}"] = measure(cell_first(n, RUNS, gen(NO, n, n, 3)), n * n)
    out["by_hand_6x6"] = measure(one_by_one(6, 6, 2000, gen(NO, 6, 6, 4)), 36)
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    keys = ["runs", "left_pct", "left_low", "left_high", "left_cells", "full_runs", "full_pct", "full_low", "full_high", "max_left_cells"]
    head = ["回数", "残るマスの割合_%", "残る割合の幅_下", "残る割合の幅_上", "残るマスの数_平均", "全部埋まった回", "全部埋まる割合_%", "埋まる割合の幅_下", "埋まる割合の幅_上", "いちばん多く残った回のマス"]
    line = lambda d: [d[k] for k in keys]
    wcsv(RES / "by_frame.csv", ["枠", "置き方"] + head, [[n.replace("x", "×"), t] + line(d[n]) for n in R for t, d in (("でたらめ", R), ("順に置く", O))])
    wcsv(RES / "changed_rules.csv", ["枠", "置き方"] + head, [[n.replace("x", "×"), f"順に置く_横を選ぶ割合{p}"] + line(d) for n, q in out["order_p_flat"].items() for p, d in q.items()]
         + [[n.replace("x", "×"), "でたらめ_マスを先に選ぶ"] + line(d) for n, d in out["cell_first"].items()])
    wcsv(RES / "remake.csv", ["枠", "種", "でたらめ_残る割合_%", "順に置く_残る割合_%", "でたらめ_全部埋まった回"], [[n.replace("x", "×")] + list(q) for n, t in out["remake"].items() for q in zip(t["seed"], t["random"], t["in_order"], t["random_full_runs"])])
    wcsv(DATA / "left_cells_counts.csv", ["枠", "置き方", "残るマスの数", "回数"], [[n.replace("x", "×"), {"random": "でたらめ", "in_order": "順に置く"}[k], i, c] for n, d in out["left_cells_counts"].items() for k, v in d.items() for i, c in v.items()])
    wcsv(DATA / "in_order_empty_by_row.csv", ["枠", "行", "空いたマスの合計", "その行のマスのうち空いた割合_%"], [[n.replace("x", "×"), i + 1, v, v / O[n]["runs"] / int(n.split("x")[1]) * 100] for n, d in rows_o.items() for i, v in enumerate(d)])

    # 図1：1回目の枠
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.6))
    for a, k, t in zip(ax, by["12x12"], ("でたらめに置く", "左上から順に置く")):
        draw_ways(a, k); a.set_title(f"{t}：{int((k == EMPTY).sum())}マス残った", fontsize=12)
    fig.suptitle("12×12の枠、どちらも1回目（斜線＝もう板を置けないマス）", y=0.99, fontsize=12); fig.tight_layout()
    save(fig, f"a{NO}_run1.png", SRC + "。色つき＝横の板、白＝縦の板")
    # 図2：残る割合と、全部埋まる割合
    show = ["4x4", "6x6", "8x8", "12x12", "24x24"]; x = np.arange(5); fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for i, (d, c, t) in enumerate(((R, GREEN, "でたらめに置く"), (O, ORANGE, "左上から順に置く"))):
        p = x + (i - .5) * .38; v = [d[n]["left_pct"] for n in show]; f = [d[n]["full_pct"] for n in show]
        ax[0].bar(p, v, .36, color=c, label=t, yerr=[[d[n]["left_pct"] - d[n]["left_low"] for n in show], [d[n]["left_high"] - d[n]["left_pct"] for n in show]], ecolor=INK, capsize=2)
        ax[1].bar(p, f, .36, color=c, label=t, yerr=[[d[n]["full_pct"] - d[n]["full_low"] for n in show], [d[n]["full_high"] - d[n]["full_pct"] for n in show]], ecolor=INK, capsize=2)
        for j in range(5):
            ax[0].text(p[j], v[j] + .2, f"{round_half_up(v[j], 1)}", ha="center", fontsize=8.5); ax[1].text(p[j], f[j] + 2, f"{round_half_up(f[j], 1)}", ha="center", fontsize=8.5)
    ax[0].set(ylim=(0, 12.5), ylabel="残るマスの割合（%）", title="残るマスの割合"); ax[1].set(ylim=(0, 112), ylabel="1マスも残らない回の割合（%）", title="全部埋まる回の割合")
    for a in ax:
        a.set_xticks(x, [n.replace("x", "×") for n in show]); a.set_xlabel("枠（行×列）")
    ax[0].legend(frameon=False, fontsize=9, loc="upper right"); ax[1].legend(frameon=False, fontsize=9, loc="upper right"); fig.tight_layout()
    save(fig, f"a{NO}_left_and_full.png", SRC + "。各20,000回（24×24は2,000回）。縦の線は平均の幅（±1.96×標準誤差）")
    # 図3：横を選ぶ割合
    fig, ax = plt.subplots(figsize=(8, 4.3)); ps = [.1, .3, .5, .7, .9]
    for n, m, s in (("6x6", "o", "-"), ("12x12", "s", "--")):
        v = [out["order_p_flat"][n][str(p)]["left_pct"] for p in ps]; ax.plot(ps, v, color=GRAY, marker=m, ls=s, lw=1.5, label=f"{n.replace('x', '×')}の枠"); ax.plot([.5], [v[2]], color=ORANGE, marker=m, ms=9, ls="")
    ax.set_xticks(ps, ["1割", "3割", "5割（主）", "7割", "9割"]); ax.set(ylim=(0, .8), xlabel="横にも縦にも置けるとき、横を選ぶ割合", ylabel="残るマスの割合（%）", title="順に置くとき、横を選ぶ割合を変えると"); ax.legend(frameon=False)
    save(fig, f"a{NO}_p_flat.png", SRC + "。各20,000回")
    out.pop("field_check"); print(json.dumps(out, ensure_ascii=False)); print("field", got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
