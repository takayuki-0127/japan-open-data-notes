"""3053 10代前の先祖のうち、系図に1回だけ出てくる人の割合と、いちばん多く出てくる人の回数（先祖の数）

系図の枝を1本ずつたどり、行き着いた人ごとに枝の数を数える。枝をでたらめに割り当てたときの見込みと並べる。
"""
import json
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import (parents, trace_focus, count_ancestors, mean_band, boot_band, q_inv, round_half_up, rounded, field_check, save,
                    FIELD_EXPECTED, FIELD_SEED, DATA, RES, BLUE, GRAY, INK)

NO = 3053
SRC = "出典：作成者が置いた架空のデータ（記事3053）。"
REMAKE = (304501, 304502, 304503, 305301, 305302)      # 場を作り直すときの種


def band(v):
    """回ごとの値の平均と95%の幅"""
    return list(mean_band(np.asarray(v, float)))


def ratio(fn, *cols):
    """回ごとの列の平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def num(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def write_json(path, d):
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def bands(ax, xs, bs):
    """95%の幅の細い縦線"""
    for x, b in zip(xs, bs):
        ax.plot([x, x], b[1:], color=INK, lw=1.2, zorder=4)


def remade(rows, key, now):
    """作り直した場の、いちばん小さい値と大きい値。主の値がその中にあるか"""
    v = [r[key][0] for r in rows]
    return {"low": min(v), "high": max(v), "main": now, "main_inside": min(v) <= now <= max(v)}


def spread_evenly(n, w, k):
    """w 本の枝を n 人へでたらめに割り当てたとき、出てくる人のうち k 回の人の割合%（式）"""
    return 100 * comb(w, k) * (1 / n) ** k * (1 - 1 / n) ** (w - k) / (1 - (1 - 1 / n) ** w)


def spread_most(n, w, reps=5000):
    """同じ割り当てを reps 回して、いちばん多く当たった人の回数"""
    g = np.random.default_rng([NO, 4])
    return np.array([np.bincount(g.integers(0, n, w), minlength=n).max() for _ in range(reps)])


def one_gen(n, t, C):
    """1つの代の値：1回だけの人の割合・人数、いちばん多い回数"""
    a, one, top = count_ancestors(C), (C == 1).sum(2), C.max(2); w = 2 ** t
    return {"n": n, "gen": t, "branches": w, "ancestors": band(a.mean(1)), "once": band(one.mean(1)),
            "once_pct": ratio(lambda x, y: 100 * x / y, one.mean(1), a.mean(1)), "most": band(top.mean(1)),
            "most_q10": int(q_inv(top.ravel(), .1)), "most_q90": int(q_inv(top.ravel(), .9)), "most_min": int(top.min()), "most_max": int(top.max()),
            "tied_at_most": band((C == top[:, :, None]).sum(2).mean(1)), "mean_times": float(w / a.mean()),
            "even_once_pct": spread_evenly(n, w, 1)}


def by_times(C):
    """出てくる回数ごとの、人の割合と枝の割合（%）。8 は8回以上"""
    a = (C > 0).sum(); rows = []
    for k in range(1, 9):
        m = (C == k) if k < 8 else (C >= 8)
        rows.append({"times": k, "people_pct": float(100 * m.sum() / a), "branch_pct": float(100 * C[m].sum() / C.sum()),
                     "even_pct": spread_evenly(1000, 1024, k) if k < 8 else 100 - sum(r["even_pct"] for r in rows)})
    return rows


def walk_check(runs=3, people=10, gens=10, n=1000):
    """別の作り：枝を1本ずつ番号の列でたどって数え、合わない人の数を返す"""
    P = [parents(t, n, n)[:runs] for t in range(1, gens + 1)]; bad = 0
    for t, C, _ in trace_focus(n, gens):
        pass
    for k in range(runs):
        for i in range(people):
            w = [i]
            for p in P:
                w = [int(z) for h in w for z in p[k, h]]
            bad += {j: w.count(j) for j in set(w)} != {int(j): int(C[k, i, j]) for j in np.nonzero(C[k, i])[0]}
    return {"runs": runs, "people": runs * people, "mismatch": int(bad)}


def main():
    out = {"field_check": check_field()}; rows = []
    for n in (1000, 500, 200):
        for t, C, _ in trace_focus(n, 12):
            if n == 1000 or t in (5, 8, 10, 12):
                rows.append(one_gen(n, t, C))
            if n == 1000 and t == 10:
                times = by_times(C); a, one, top = count_ancestors(C), (C == 1).sum(2), C.max(2)
                hist = [{"most": k, "people": int((top == k).sum())} for k in range(int(top.min()), int(top.max()) + 1)]
    pick = lambda n, t: next(r for r in rows if r["n"] == n and r["gen"] == t); out["main"] = pick(1000, 10)
    z = spread_most(1000, 1024); out["even"] = {"once_pct": spread_evenly(1000, 1024, 1), "most": band(z), "most_q10": int(q_inv(z, .1)), "most_q90": int(q_inv(z, .9)), "reps": len(z)}
    out["by_times"] = times; out["by_gen"] = rows; re = []
    for s in REMAKE:
        for t, C, _ in trace_focus(1000, 10, s):
            pass
        re.append({"seed": s, **{k: v for k, v in one_gen(1000, 10, C).items() if k in ("ancestors", "once", "once_pct", "most")}})
    out["remake"] = re; out["remake_range"] = {k: remade(re, k, out["main"][k][0]) for k in ("once_pct", "most")}
    out["walk_check"] = walk_check()
    write_json(RES / "a3053_main.json", out)
    write_csv(RES / "by_gen.csv", [{"n": r["n"], "gen": r["gen"], "branches": r["branches"], **flat("ancestors", r["ancestors"]), **flat("once_pct", r["once_pct"]), **flat("most", r["most"]), "mean_times": r["mean_times"], "even_once_pct": r["even_once_pct"]} for r in rows])
    write_csv(RES / "by_times.csv", times)
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "ancestors": float(a[i].mean()), "once": float(one[i].mean()), "most": float(top[i].mean())} for i in range(len(a))])
    write_csv(DATA / "most_hist.csv", hist)

    # 図1：出てくる回数ごとの割合
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(8)
    p, e = [r["people_pct"] for r in times], [r["even_pct"] for r in times]
    ax.bar(x - .2, p, .4, color=BLUE, label="系図で数えた値"); ax.bar(x + .2, e, .4, color=GRAY, label="枝をでたらめに割り当てたとき（式）")
    for i in range(8):
        ax.text(i - .2, p[i] + .7, num(p[i]), ha="center", fontsize=9); ax.text(i + (.2 if e[i] >= .05 else .27), e[i] + .7, num(e[i]) if e[i] >= .05 else "0.1\n未満", ha="center", fontsize=9 if e[i] >= .05 else 7.5, color="#5b5a55")
    ax.set_xticks(x, [f"{k}回" for k in range(1, 8)] + ["8回以上"]); ax.set_ylabel("10代前の先祖のうちの割合（%）"); ax.set_xlabel("系図に出てくる回数"); ax.legend(frameon=False)
    ax.set_title("10代前の先祖で、系図に1回だけ出てくる人は半分に届かない\n（1,000人の集まり、枝は1,024本）", loc="left"); save(fig, "a3053_times.png", SRC)

    # 図2：代ごと
    r = [pick(1000, t) for t in range(1, 13)]; g = [q["gen"] for q in r]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3)); fig.subplots_adjust(wspace=.28)
    ax[0].plot(g, [q["even_once_pct"] for q in r], color=GRAY, marker="s", ms=5, ls="--", label="枝をでたらめに割り当てたとき（式）"); ax[0].plot(g, [q["once_pct"][0] for q in r], color=BLUE, marker="o", label="系図で数えた値")
    ax[1].plot(g, [q["most"][0] for q in r], color=BLUE, marker="o", label="系図で数えた値")
    for t in (5, 8, 10, 12):
        q = pick(1000, t); ax[0].annotate(num(q["once_pct"][0]) + "%", (t, q["once_pct"][0]), xytext=(-6, -12), textcoords="offset points", ha="right", fontsize=9)
        ax[1].annotate(num(q["most"][0]) + "回", (t, q["most"][0]), xytext=(-6, 7), textcoords="offset points", ha="right", fontsize=9)
    ax[0].set_ylim(0, 105); ax[1].set_ylim(0, 32); ax[0].set_ylabel("先祖のうちの割合（%）"); ax[1].set_ylabel("回数（平均）")
    ax[0].set_title("1回だけ出てくる人の割合", loc="left"); ax[1].set_title("いちばん多く出てくる人の回数", loc="left"); ax[0].legend(frameon=False, loc="lower left", fontsize=9); ax[1].legend(frameon=False, loc="upper left", fontsize=9)
    for q in ax:
        q.set_xticks(g); q.set_xlabel("何代前か（1,000人の集まり）")
    save(fig, "a3053_by_gen.png", SRC)

    # 図3：いちばん多い回数の散らばり
    fig, ax = plt.subplots(figsize=(8, 4.2)); k = np.array([h["most"] for h in hist]); v = np.array([h["people"] for h in hist]) / a.size * 100
    zk = np.arange(z.min(), z.max() + 1); zv = [100 * (z == q).mean() for q in zk]
    ax.bar(k, v, .8, color=BLUE, label="系図で数えた値（1万人分）"); ax.plot(zk, zv, color=GRAY, marker="s", ls="--", label="枝をでたらめに割り当てたとき（5,000回）")
    ax.set_xticks(range(int(zk.min()), int(k.max()) + 1)); ax.set_xlabel("いちばん多く出てくる人の回数（10代前）"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False)
    ax.set_title(f"いちばん多い人の回数は平均{num(out['main']['most'][0])}回、割り当てなら{num(out['even']['most'][0])}回", loc="left"); save(fig, "a3053_most.png", SRC)


if __name__ == "__main__":
    main()
