"""4107 40冊を2人で半分ずつ並べてから1つに合わせるときの、動かす回数の合計と終わるまでの回数（本棚の並べ替え）"""
import csv, json, time
from math import comb, factorial
from common import *

NO = 4107
SRC = "出典：作成者が置いた架空のデータ（記事4107）。"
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


# ---------- 数え上げ ----------
def parts(n, top):
    if n == 0: yield (); return
    for a in range(min(n, top), 0, -1):
        for r in parts(n - a, a): yield (a,) + r


def keep_share(n):
    """でたらめな n 冊で、動かさなくてよい本が k 冊になる割合（k＝0〜n）。箱を左上へ詰めた形の全部に、数の入れ方の数の2乗で重みを付ける"""
    w = [0] * (n + 1); full = factorial(n)
    for p in parts(n, n):
        col = [sum(1 for v in p if v > j) for j in range(p[0])]; h = 1
        for i, v in enumerate(p):
            for j in range(v): h *= v - j + col[j] - i - 1
        w[p[0]] += (full // h) ** 2
    assert sum(w) == full
    return [v / full for v in w]


def joined_mean(a, b):
    """並んだ a 冊と b 冊を続けた段の、最少の回数の平均（式）"""
    n = a + b; return n - b - sum(1 if k <= a - b else comb(n, b + k) / comb(n, a) for k in range(1, a + 1))


def half_plan(a, b, one):
    """a 冊と b 冊に分けたときの、作業の数え上げの値。one は1人のときの平均"""
    A, B = keep_share(a), keep_share(b); fa = sum((a - k) * v for k, v in enumerate(A)); fb = sum((b - k) * v for k, v in enumerate(B))
    longer = sum(max(a - i, b - j) * u * v for i, u in enumerate(A) for j, v in enumerate(B)); j = joined_mean(a, b)
    return {"one_person": one, "both_parts": fa + fb, "longer": longer, "join": j, "total": fa + fb + j, "total_ratio": (fa + fb + j) / one, "finish": longer + j, "finish_minus_one": longer + j - one, "finish_ratio": (longer + j) / one}


# ---------- 数える ----------
def work(z, cut, move=fewest_moves):
    """cut で区切った所ごとに同時に並べ、そのあと合わせる。各人の回数（人×段）と、合わせる回数"""
    c, L = [], []
    for a, b in zip((0,) + cut, cut + (z.shape[1],)):
        q = z[:, a:b]; c.append(move(q)); L.append(np.sort(q, 1))
    return np.array(c), move(np.concatenate(L, 1))


def sum_up(f, c, j, share=1):
    """share＝合わせる仕事をする人数（等しく分け、端数は切り上げ）"""
    end = c.max(0) + np.ceil(j / share); tot = c.sum(0) + j
    return {"one_person": avg(f), "both_parts": avg(c.sum(0)), "longer": avg(c.max(0)), "join": avg(j), "total": avg(tot), "total_ratio": float(tot.mean() / f.mean()),
            "finish": avg(end), "finish_minus_one": avg(end - f), "finish_ratio": float(end.mean() / f.mean()),
            "earlier_pct": avg((end < f) * 100.0), "same_pct": float((end == f).mean() * 100), "later_pct": float((end > f).mean() * 100)}


def main():
    t0 = time.time(); out = {"field_check": field_block()}
    z = shelves(np.random.default_rng([NO, 1])); f = fewest_moves(z); c, j = work(z, (20,))
    out["main"] = sum_up(f, c, j); out["join_by_two"] = sum_up(f, c, j, 2)
    P40 = keep_share(40); one = sum((40 - k) * v for k, v in enumerate(P40)); out["enumerated"] = half_plan(20, 20, one)
    print("main", round(time.time() - t0, 1), flush=True)
    out["remakes"] = []
    for q in range(1, 6):
        y = shelves(np.random.default_rng([NO * 100 + q, 1])); g = fewest_moves(y); cc, jj = work(y, (20,)); a, b = sum_up(g, cc, jj), sum_up(g, cc, jj, 2)
        out["remakes"].append({"remake": q, "total_ratio": a["total_ratio"], "finish": a["finish"]["mean"], "finish_minus_one": a["finish_minus_one"]["mean"], "earlier_pct": a["earlier_pct"]["mean"], "join_by_two_finish": b["finish"]["mean"], "join_by_two_ratio": b["finish_ratio"], "join_by_two_earlier_pct": b["earlier_pct"]["mean"]})
    # 左右の冊数
    out["uneven"] = []
    for a in (20, 22, 25, 30, 35):
        cc, jj = work(z, (a,)); out["uneven"].append({"left": a, "right": 40 - a, **sum_up(f, cc, jj), "join_by_two_finish": avg(cc.max(0) + np.ceil(jj / 2)), "enumerated": half_plan(a, 40 - a, one)})
    # 分け方・手順
    V = []
    cc, jj = work(z, (10, 20, 30)); V.append({"name": "4人で10冊ずつ、合わせるのは1人", **sum_up(f, cc, jj)}); V.append({"name": "4人で10冊ずつ、合わせるのは2人", **sum_up(f, cc, jj, 2)})
    lo = np.array([[x for x in r if x <= 20] for r in z.tolist()]); hi = np.array([[x for x in r if x > 20] for r in z.tolist()])
    cc = np.array([fewest_moves(lo), fewest_moves(hi)]); jj = fewest_moves_kinds((z > 20).astype(int))
    V.append({"name": "先に小さい番号と大きい番号に分ける（分けるのは1人）", **sum_up(f, cc, jj)}); V.append({"name": "先に小さい番号と大きい番号に分ける（分けるのも2人）", **sum_up(f, cc, jj, 2)})
    l = insert_from_left(z); cc, jj = work(z, (20,), insert_from_left); V.append({"name": "どの作業も左から差し込む、合わせるのは1人", **sum_up(l, cc, jj)}); V.append({"name": "どの作業も左から差し込む、合わせるのも2人", **sum_up(l, cc, jj, 2)})
    for n in (20, 80):
        y = shelves(np.random.default_rng([NO, 1]), 5000, n); g = fewest_moves(y); cc, jj = work(y, (n // 2,)); V.append({"name": f"{n}冊の段、合わせるのは1人", **sum_up(g, cc, jj)}); V.append({"name": f"{n}冊の段、合わせるのも2人", **sum_up(g, cc, jj, 2)})
    y = take_and_scatter(np.random.default_rng([NO, 1]), 5000); g = fewest_moves(y); cc, jj = work(y, (20,)); V.append({"name": "10冊だけ戻した段、合わせるのは1人", **sum_up(g, cc, jj)}); V.append({"name": "10冊だけ戻した段、合わせるのも2人", **sum_up(g, cc, jj, 2)})
    out["variants"] = V
    # 確かめ：2人の動かし方を続けて行うと、最後に番号の順になるか（はじめの200段）
    ok = 0
    for r in z[:200].tolist():
        a, k1 = put_in_order(r[:20]); b, k2 = put_in_order(r[20:]); d, k3 = put_in_order(a + b); ok += d == sorted(r) and k1 + k2 + k3 == 20 - longest_up(r[:20]) + 20 - longest_up(r[20:]) + 40 - longest_up(sorted(r[:20]) + sorted(r[20:]))
    out["replay"] = {"shelves": 200, "sorted_and_same_count": ok}
    print("vary", round(time.time() - t0, 1), flush=True)

    wjson("a4107_main.json", out)
    hd = ["total_ratio", "finish", "finish_half_width", "one_person", "finish_minus_one", "finish_ratio", "earlier_pct"]; line = lambda d: [d["total_ratio"], d["finish"]["mean"], d["finish"]["half_width"], d["one_person"]["mean"], d["finish_minus_one"]["mean"], d["finish_ratio"], d["earlier_pct"]["mean"]]
    wcsv(RES / "variants.csv", ["name"] + hd, [["20冊ずつ、合わせるのは1人（主な場）"] + line(out["main"]), ["20冊ずつ、合わせるのも2人"] + line(out["join_by_two"])] + [[d["name"]] + line(d) for d in V])
    wcsv(RES / "uneven_split.csv", ["left_books", "right_books", "longer", "join"] + hd + ["enumerated_finish", "join_by_two_finish"], [[d["left"], d["right"], d["longer"]["mean"], d["join"]["mean"]] + line(d) + [d["enumerated"]["finish"], d["join_by_two_finish"]["mean"]] for d in out["uneven"]])
    c, j = work(z, (20,))
    wcsv(DATA / "each_shelf.csv", ["shelf", "one_person", "left_half", "right_half", "join"], [[i + 1, f[i], c[0, i], c[1, i], j[i]] for i in range(len(f))])

    # ---- 図1 ----
    M, E2 = out["main"], out["join_by_two"]; L = M["longer"]["mean"]; S = M["both_parts"]["mean"] - L; J = M["join"]["mean"]; fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.barh(4.1, M["one_person"]["mean"], 0.62, color=BLUE)
    for y, w in ((2.4, 1), (0.6, 2)):
        ax.barh(y + 0.2, L, 0.38, color=ORANGE); ax.barh(y - 0.2, S, 0.38, color=PURPLE); jj = E2["finish"]["mean"] - L if w == 2 else J
        ax.barh(y + 0.2, jj, 0.38, left=L, color=BROWN)
        if w == 2: ax.barh(y - 0.2, jj, 0.38, left=L, color=BROWN)
    for y, t in ((4.1, M["one_person"]["mean"]), (2.6, M["finish"]["mean"]), (0.6, E2["finish"]["mean"])): ax.text(t + 0.4, y, f"{round_half_up(t, 2):.2f}回", va="center", fontsize=10.5)
    ax.text(15, 4.1, "1人で40冊", color="white", ha="center", va="center", fontsize=10); ax.text(L / 2, 2.6, "多い方の20冊", color="white", ha="center", va="center", fontsize=9); ax.text(S / 2, 2.2, "少ない方の20冊", color="white", ha="center", va="center", fontsize=9)
    ax.text(L + J / 2, 2.6, "1つに合わせる", color="white", ha="center", va="center", fontsize=9)
    ax.axvline(M["one_person"]["mean"], color=GRAY, lw=1, ls=":", zorder=0); ax.set_yticks([4.1, 2.4, 0.6]); ax.set_yticklabels(["1人", "2人で並べ、\n1人が合わせる", "2人で並べ、\n2人で合わせる"]); ax.set_xlim(0, 36); ax.set_xlabel("始めてからの回数（1人が1冊動かして1回）")
    ax.set_title("合わせる仕事を1人でするか2人でするかで、答えの向きが逆になる", fontsize=12); save(fig, "a4107_time_bands.png", SRC + "でたらめな40冊、10,000段の平均")
    # ---- 図2 ----
    e = c.max(0) + j - f; fig, ax = plt.subplots(figsize=(8.2, 4.1)); x = np.arange(e.min(), e.max() + 1); h = np.array([(e == v).mean() * 100 for v in x])
    ax.bar(x, h, color=[BLUE if v < 0 else GRAY if v == 0 else BROWN for v in x], width=0.8)
    for xx, t, col in ((-5, f"2人の方が早い\n{round_half_up(M['earlier_pct']['mean'], 1)}%", BLUE), (0, f"同じ\n{round_half_up(M['same_pct'], 1)}%", "#6f6e69"), (5.6, f"2人の方が遅い\n{round_half_up(M['later_pct'], 1)}%", BROWN)): ax.text(xx, h.max() * 1.1, t, ha="center", color=col, fontsize=10)
    ax.set_ylim(0, h.max() * 1.35); ax.set_xlabel("2人で終わるまでの回数 − 1人の回数（合わせるのは1人）"); ax.set_ylabel("段の割合（%）"); ax.set_title("平均はほぼ同じでも、段ごとには早い回も遅い回もある", fontsize=12); save(fig, "a4107_each_shelf.png", SRC + "10,000段")
    # ---- 図3 ----
    U = out["uneven"]; fig, ax = plt.subplots(figsize=(8.2, 4.2)); x = np.arange(len(U))
    ax.bar(x, [d["longer"]["mean"] for d in U], color=ORANGE, width=0.55, label="多く動かす人が並べ終わるまで"); ax.bar(x, [d["join"]["mean"] for d in U], bottom=[d["longer"]["mean"] for d in U], color=BROWN, width=0.55, label="1人が合わせる")
    ax.plot(x, [d["enumerated"]["finish"] for d in U], "o", color=INK, ms=5, label="数え上げの値"); ax.axhline(M["one_person"]["mean"], color=BLUE, lw=1.6, ls="--", label="1人のとき")
    for i, d in enumerate(U): ax.text(i, d["finish"]["mean"] + 0.9, f"{round_half_up(d['finish']['mean'], 2):.2f}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{d['left']}冊と{d['right']}冊" for d in U]); ax.set_ylim(0, 44); ax.set_ylabel("終わるまでの回数"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left"); ax.set_title("左右の冊数を変えても、合わせるのが1人なら30回あまり", fontsize=12)
    save(fig, "a4107_uneven_split.png", SRC + "10,000段の平均"); print("done", round(time.time() - t0, 1))


def put_in_order(row):
    """動かさなくてよい本を1通り選び、残りを1冊ずつ正しいすき間へ差し込む。並べ終わった段と回数"""
    n = len(row); best = [1] * n; back = [-1] * n
    for i in range(n):
        for k in range(i):
            if row[k] < row[i] and best[k] + 1 > best[i]: best[i] = best[k] + 1; back[i] = k
    i = max(range(n), key=lambda q: best[q]); keep = []
    while i >= 0: keep.append(row[i]); i = back[i]
    fixed = set(keep); now = list(row); c = 0
    for x in row:
        if x in fixed: continue
        now.remove(x); low = [v for v in now if v in fixed and v < x]; now.insert(now.index(max(low)) + 1 if low else 0, x); fixed.add(x); c += 1
    return now, c


if __name__ == "__main__":
    main()
