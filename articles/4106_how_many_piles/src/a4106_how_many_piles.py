"""4106 120冊を番号の大きさで山に分けてから1冊ずつ差し込むときの、見る冊数がいちばん少ない山の数（本棚の並べ替え）

見る冊数の平均は、山の境を番号で等しく分けるかぎり式で決まる。数えるのは、段ごとの散らばりと、山の大きさがそろわない場合。
"""
import csv, json, time
from common import *

NO = 4106
N = 120
KS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20)
SRC = "出典：作成者が置いた架空のデータ（記事4106）。"
def r6(o):
    """書き出し用に小数6桁へ四捨五入する"""
    if isinstance(o, dict): return {str(k): r6(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [r6(v) for v in o]
    if isinstance(o, (bool, np.bool_)): return bool(o)
    if isinstance(o, (int, np.integer)): return int(o)
    return round_half_up(o, 6) if isinstance(o, (float, np.floating)) else o


def avg(x):
    """平均と、幅（±1.96×標準誤差）"""
    return {"mean": float(np.mean(x)), "half_width": float(half_width(x))}


def field_block():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def wcsv(path, head, rows):
    """名前にコンマが入っても列がずれないように csv で書き、読み直して列の数を確かめる"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows: w.writerow([("" if v is None else r6(v)) for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert all(len(r) == len(head) for r in csv.reader(f))


def wjson(name, out):
    with open(RES / name, "w", encoding="utf-8") as f: json.dump(r6(out), f, ensure_ascii=False, indent=1)


def even_edges(n, k): return [n * j / k + 0.5 for j in range(1, k)]


def pile_sizes(n, k): return np.bincount([bisect_right(even_edges(n, k), x) for x in range(1, n + 1)], minlength=k)


# ---------- 数える ----------
def one_insert(i, L, way):
    """並んだ L 冊の、左から i 番目のすき間を見つけるまでに見る冊数"""
    if not L: return 0
    if way == "半分ずつ": return math.ceil(math.log2(L + 1))
    left, right = min(i + 1, L), min(L - i + 1, L)
    return left if way == "左から" else min(left, right)


def count_looks(rows, edges, find="左から", way="左から"):
    """段ごとの、山を探す数と、山の中で見る数"""
    kk = len(edges) + 1; a, b = [], []
    for row in rows:
        piles = [[] for _ in range(kk)]; p = q = 0
        for x in row:
            k = bisect_right(edges, x)
            if kk > 1: p += {"左から": k + 1, "見ずに": 1, "半分ずつ": math.ceil(math.log2(kk))}[find]
            s = piles[k]; i = bisect_left(s, x); q += one_insert(i, len(s), way); s.insert(i, x)
        a.append(p); b.append(q)
    return np.array(a, float), np.array(b, float)


# ---------- 式 ----------
def in_pile(s, way):
    """s 冊の山の中で見る冊数の平均。L 冊並んだ所へ入るすき間は、L＋1か所のどれも同じ割合"""
    if way == "左から": return s * (s + 3) / 4 - sum(1 / j for j in range(1, s + 1))
    return sum(sum(one_insert(i, L, way) for i in range(L + 1)) / (L + 1) for L in range(s))


def formula(n, k, find="左から", way="左から", weight=1.0):
    """見る冊数の平均。山を探す分に weight を掛けて足す"""
    z = pile_sizes(n, k)
    t = 0 if k == 1 else {"左から": float(((np.arange(k) + 1) * z).sum()), "見ずに": n, "半分ずつ": n * math.ceil(math.log2(k))}[find]
    return weight * t + sum(in_pile(int(s), way) for s in z)


def best_of(n, top, *a, **k):
    v = {q: formula(n, q, *a, **k) for q in range(1, top + 1)}; b = min(v, key=v.get); return b, v


WAYS = (("左から", "左から", "山も本も左から見る（主な見方）"), ("左から", "近い端", "山の中を、近い端から見る"), ("左から", "半分ずつ", "山の中を、半分ずつ探す"),
        ("見ずに", "左から", "山を見ずに分ける"), ("半分ずつ", "左から", "山を半分ずつ探して分ける"))


def main():
    t0 = time.time(); out = {"field_check": field_block()}
    # 主な見方
    z = shelves(np.random.default_rng([NO, 1]), 1000, N).tolist()
    R = {k: count_looks(z, even_edges(N, k)) for k in KS}; T = {k: R[k][0] + R[k][1] for k in KS}
    b, v = best_of(N, N)
    out["main"] = {"runs": 1000, "books": N, "formula_best_piles_1_to_120": b,
                   "by_piles": {k: {"formula": v[k], "formula_find_pile": v[k] - sum(in_pile(int(s), "左から") for s in pile_sizes(N, k)), "counted": avg(T[k])} for k in KS},
                   "counted_best_piles": min(KS, key=lambda k: T[k].mean()),
                   "over_best_pct": {k: (v[k] / v[b] - 1) * 100 for k in range(5, 13)},
                   "minus_8_piles": {k: avg(T[k] - T[8]) for k in (1, 6, 7, 9, 10)}}
    best = np.array([T[k] for k in KS]).argmin(0)
    out["main"]["best_piles_of_each_shelf"] = {KS[i]: int(c) for i, c in enumerate(np.bincount(best, minlength=len(KS))) if c}
    low = np.array([T[k] for k in KS]).min(0)
    out["main"]["saved_if_best_known"] = avg(T[8] - low)
    # 作り直し
    re = []
    for q in range(1, 6):
        y = shelves(np.random.default_rng([NO * 100 + q, 1]), 1000, N).tolist(); m = {k: float(sum(count_looks(y, even_edges(N, k))).mean()) for k in KS}
        re.append({"remake": q, "best_piles": min(m, key=m.get), "looks_8": m[8], "looks_1": m[1]})
    out["remakes"] = re
    print("main", round(time.time() - t0, 1), flush=True)
    # 見方を変える：式（1〜120の全部の山の数）と、数えた値（500段）
    y = z[:500]; ks2 = KS + (30, 40, 60); out["ways"] = []; curves = {}
    for find, way, name in WAYS:
        bb, vv = best_of(N, N, find, way); curves[name] = vv
        c = {k: float(sum(count_looks(y, even_edges(N, k), find, way)).mean()) for k in ks2}
        out["ways"].append({"name": name, "formula_best_piles": bb, "formula_best_looks": vv[bb], "formula_1": vv[1], "formula_8": vv[8], "formula_60": vv[60], "formula_120": vv[120],
                            "counted_best_of_tried": min(c, key=c.get), "counted_runs": 500, "counted": c, "formula": {k: vv[k] for k in ks2},
                            "largest_gap_counted_minus_formula_pct": max(abs(c[k] / vv[k] - 1) * 100 for k in ks2)})
    # 山を1つ見る重さ
    W = {}
    for w in (0.25, 0.5, 1, 2, 4): bb, vv = best_of(N, N, weight=w); W[w] = vv; out.setdefault("pile_weight", []).append({"weight": w, "best_piles": bb, "looks": vv[bb], "looks_8": vv[8]})
    # 冊数
    for n in (40, 80, 120, 240): bb, vv = best_of(n, n); out.setdefault("books", []).append({"books": n, "best_piles": bb, "looks": vv[bb], "one_pile": vv[1], "books_per_pile": n / bb})
    # 山の大きさがそろわない（番号の境をでたらめにずらす）
    g = np.random.default_rng([NO, 1])
    for sd in (0.3, 0.6):
        m = {}
        for k in KS:
            o = []
            for r in y:
                w = np.exp(sd * g.standard_normal(k)); e = np.cumsum(w)[:-1] / w.sum() * N + 0.5; p, q = count_looks([r], e.tolist()); o.append(p[0] + q[0])
            m[k] = avg(o)
        bb = min(m, key=lambda k: m[k]["mean"]); out.setdefault("uneven_piles", []).append({"spread": sd, "runs": 500, "best_piles": bb, "looks": m[bb], "by_piles": m})
    # 始めの並び：並んでいた段から30冊だけ戻した段（場と同じ割合）
    y = take_and_scatter(np.random.default_rng([NO, 1]), 500, N, 30).tolist(); m = {k: avg(sum(count_looks(y, even_edges(N, k)))) for k in KS}
    out["scattered_30_of_120"] = {"runs": 500, "best_piles": min(m, key=lambda k: m[k]["mean"]), "by_piles": m}
    print("vary", round(time.time() - t0, 1), flush=True)

    wjson("a4106_main.json", out)
    wcsv(RES / "looks_by_piles.csv", ["piles", "formula", "formula_find_pile", "formula_in_pile", "counted_1000_shelves", "counted_half_width"],
         [[k, v[k], out["main"]["by_piles"][k]["formula_find_pile"], v[k] - out["main"]["by_piles"][k]["formula_find_pile"], T[k].mean(), half_width(T[k])] for k in KS])
    wcsv(DATA / "formula_by_way.csv", ["piles"] + [n for _, _, n in WAYS] + [f"山を1つ見る重さ{w}" for w in W], [[k] + [curves[n][k] for _, _, n in WAYS] + [W[w][k] for w in W] for k in range(1, N + 1)])
    wcsv(DATA / "looks_each_shelf.csv", ["shelf"] + [f"{k}_piles" for k in KS] + ["best_piles"], [[i + 1] + [int(T[k][i]) for k in KS] + [KS[best[i]]] for i in range(1000)])

    # ---- 図1 ----
    kk = list(range(1, 21)); inn = [sum(in_pile(int(s), "左から") for s in pile_sizes(N, k)) for k in kk]; fnd = [v[k] - i for k, i in zip(kk, inn)]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.bar(kk, inn, color=BLUE, width=0.7, label="山の中で見る本（式）"); ax.bar(kk, fnd, bottom=inn, color=LIGHT, width=0.7, label="山を探す分（式）")
    ax.plot(KS, [T[k].mean() for k in KS], "o", color=INK, ms=4, label="数えた合計（1,000段の平均）")
    for k in (1, 2, 5, 8, 12, 20): ax.text(k, v[k] + 90, f"{round_half_up(v[k], 0):,.0f}", ha="center", fontsize=9)
    ax.set_xticks(kk); ax.set_xlabel("山の数"); ax.set_ylabel("見る冊数の合計（120冊を並べ終わるまで）"); ax.set_ylim(0, 4100); ax.legend(frameon=False, fontsize=9)
    ax.set_title("山も本も左から見るなら、8つのあたりに平らな谷ができる"); save(fig, "a4106_valley.png", SRC + "山の境は番号を等しく分ける")
    # ---- 図2 ----
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6)); fig.subplots_adjust(hspace=0.42, wspace=0.25)
    for ax, (find, way, name), top in zip(axes.flat, WAYS[1:], (2100, 2100, 2100, 2100)):
        vv = curves[name]; x = np.arange(1, 61); inn = np.array([sum(in_pile(int(s), way) for s in pile_sizes(N, k)) for k in x]); al = np.array([vv[k] for k in x])
        ax.fill_between(x, 0, inn, color=BLUE, lw=0); ax.fill_between(x, inn, al, color=LIGHT, lw=0)
        b60 = min(range(1, 61), key=lambda k: vv[k]); ax.plot([b60], [vv[b60]], "o", color=INK, ms=6, clip_on=False, zorder=5)
        ax.annotate(f"最少 {b60}つ（{round_half_up(vv[b60], 0):,.0f}冊）" if b60 < 60 else f"60でも下がる途中（{round_half_up(vv[b60], 0):,.0f}冊）", (b60, vv[b60]), xytext=((b60 + 4) if b60 < 40 else 58, 1720), ha="left" if b60 < 40 else "right", fontsize=9.5, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
        ax.set_ylim(0, top); ax.set_xlim(1, 60); ax.set_title(name, fontsize=11); ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
    for ax in axes[1]: ax.set_xlabel("山の数")
    for ax in axes[:, 0]: ax.set_ylabel("見る冊数の合計")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE, label="山の中で見る本"), Patch(color=LIGHT, label="山を探す分")], loc="upper center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("見方を替えると、いちばん少ない山の数は1つから60以上まで動く", y=0.985, fontsize=13)
    save(fig, "a4106_other_ways.png", SRC + "120冊、式の値。縦の軸は2,100冊で切ってある", y=0.03)
    # ---- 図3 ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.1)); d = out["main"]["best_piles_of_each_shelf"]
    a1.bar(range(4, 13), [d.get(k, 0) for k in range(4, 13)], color=BLUE, width=0.7)
    for k, c in d.items(): a1.text(k, c + 6, str(c), ha="center", fontsize=9)
    a1.set_xticks(range(4, 13)); a1.set_xlabel("その段で見る冊数が最少の山の数"); a1.set_ylabel("段の数（1,000段のうち）"); a1.set_title("1段ごとに見ると、最少は散らばる", fontsize=11.5)
    for w, c, ls in ((0.5, GRAY, "--"), (1, BLUE, "-"), (2, GRAY, "-")):
        x = range(2, 21); a2.plot(x, [W[w][k] for k in x], color=c, ls=ls, lw=2); bb = min(range(1, 121), key=lambda k: W[w][k]); a2.plot([bb], [W[w][bb]], "o", color=INK, ms=6)
        a2.text(20.3, W[w][20], {0.5: "半分", 1: "同じ", 2: "2倍"}[w], fontsize=9.5, va="center"); a2.text(bb, W[w][bb] - 170, f"{bb}つ", ha="center", fontsize=9.5)
    a2.set_ylim(0, 2900); a2.set_xlim(2, 22.5); a2.set_xticks([2, 5, 10, 15, 20]); a2.set_xlabel("山の数"); a2.set_ylabel("重みを付けた見る数（式）"); a2.set_title("山を1つ見る重さを、本1冊の半分・同じ・2倍に", fontsize=11.5)
    fig.tight_layout(); save(fig, "a4106_spread_and_weight.png", SRC + "左は数えた値、右は式の値")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
