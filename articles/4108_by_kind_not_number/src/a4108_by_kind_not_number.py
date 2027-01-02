"""4108 番号でなく、5つ・10・20の種類ごとに集めればよいときの、動かす本の冊数（本棚の並べ替え）

種類を並べる順は決まっていて、同じ種類の中の順は問わない。動かす冊数の平均は、数え上げでも出して照らし合わせる。
"""
import csv, itertools, json, time
from math import factorial
from common import *

NO = 4108
SRC = "出典：作成者が置いた架空のデータ（記事4108）。"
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


def kinds(z, g, sizes=None):
    """番号の小さい方から順に種類を割り当てる。sizes が無ければ同じ冊数ずつ"""
    n = z.shape[1]; lab = np.arange(n) * g // n if sizes is None else np.repeat(np.arange(len(sizes)), sizes)
    return lab[z - 1]


# ---------- 数え上げ ----------
def add_flat(p, m):
    """箱を左上へ詰めた形 p に、同じ列に2つ入らないように m 個の箱を足した形の全部"""
    p = p + (0,); room = [m] + [p[i - 1] - p[i] for i in range(1, len(p))]
    def go(i, left, got):
        if i == len(p):
            if not left: yield tuple(v for v in got if v)
            return
        for a in range(min(left, room[i]) + 1): yield from go(i + 1, left - a, got + (p[i] + a,))
    return go(0, m, ())


def ways_to_number(p):
    """形 p に1〜箱の数を、右へも下へも増えるように入れる入れ方の数"""
    col = [sum(1 for v in p if v > j) for j in range(p[0])]; h = 1
    for i, v in enumerate(p):
        for j in range(v): h *= v - j + col[j] - i - 1
    return factorial(sum(p)) // h


def enumerated_moves(sizes):
    """種類ごとの冊数が sizes のでたらめな段で、動かす冊数の平均。種類を並べる順によらない"""
    F = {(): 1}
    for m in sorted(sizes, reverse=True):
        N = {}
        for p, c in F.items():
            for q in add_flat(p, m): N[q] = N.get(q, 0) + c
        F = N
    tot = keep = 0
    for p, c in F.items(): w = c * ways_to_number(p); tot += w; keep += w * p[0]
    full = factorial(sum(sizes))
    for m in sizes: full //= factorial(m)
    assert tot == full
    return sum(sizes) - keep / full


def every_word(sizes):
    """小さい段の全部の並びを1つずつ数えた平均（確かめ用）"""
    w = [k for k, m in enumerate(sizes) for _ in range(m)]; s = set(itertools.permutations(w)); return sum(len(w) - longest_not_down(r) for r in s) / len(s), len(s)


# ---------- 数える ----------
def free_order_keep(k, g):
    """種類を並べる順を自由に選んだときに、動かさなくてよい本の最多（段ごと）。使った種類の集まりごとに、左からの場所で進める"""
    R, n = k.shape; cum = np.zeros((g, R, n + 1), dtype=np.int32)
    for q in range(g): cum[q, :, 1:] = np.cumsum(k == q, axis=1)
    F = {0: np.zeros((R, n + 1), dtype=np.int32)}
    for size in range(g):
        N = {}
        for S, f in F.items():
            for q in range(g):
                if S >> q & 1: continue
                h = np.maximum.accumulate(f - cum[q], axis=1) + cum[q]; T = S | 1 << q
                N[T] = h if T not in N else np.maximum(N[T], h)
        F = N
    return F[(1 << g) - 1][:, n]


def kept_of_big(k, g, big, sign):
    """動かさなくてよい本が最多になる選び方のうち、種類 big をいちばん多く（sign＝1）・少なく（−1）残すものの、全体と big の冊数"""
    R, n = k.shape; top = np.zeros((R, g), dtype=np.int64); ix = np.arange(R)
    for i in range(n):
        q = k[:, i]; w = 1000 + sign * (q == big); best = np.where(np.arange(g)[None, :] <= q[:, None], top, 0).max(1); top[ix, q] = np.maximum(top[ix, q], best + w)
    v = top.max(1); keep = (v + 500) // 1000; return keep, (v - 1000 * keep) * sign


def main():
    t0 = time.time(); out = {"field_check": field_block()}
    z = shelves(np.random.default_rng([NO, 1])); f = fewest_moves(z); out["number_order"] = avg(f); EN = {}
    for q in (2, 5, 10, 20): EN[q] = enumerated_moves((40 // q,) * q)
    EN[40] = enumerated_moves((1,) * 40)
    rows = []
    for q in (2, 5, 10, 20, 40):
        m = fewest_moves_kinds(kinds(z, q)); rows.append({"kinds": q, "books_each": 40 // q, "moves": avg(m), "enumerated": EN[q], "less_than_number_order": avg(f - m), "less_pct": (1 - m.mean() / f.mean()) * 100, "enumerated_less": EN[40] - EN[q], "enumerated_less_pct": (1 - EN[q] / EN[40]) * 100,
                                                                         "p10_p50_p90": [float(v) for v in np.percentile(m, [10, 50, 90])], "same_as_number_order_pct": float((m == f).mean() * 100)})
    out["main"] = rows; print("main", round(time.time() - t0, 1), flush=True)
    out["remakes"] = []
    for r in range(1, 6):
        y = shelves(np.random.default_rng([NO * 100 + r, 1])); g = fewest_moves(y).mean(); out["remakes"].append({"remake": r, "number_order": float(g), **{f"kinds_{q}": float(fewest_moves_kinds(kinds(y, q)).mean()) for q in (5, 10, 20)}})
    # 種類の冊数がそろわない（種類は5つ）
    out["uneven"] = []
    for s in ((8, 8, 8, 8, 8), (20, 8, 6, 4, 2), (2, 4, 6, 8, 20), (4, 6, 20, 8, 2), (24, 4, 4, 4, 4), (4, 4, 24, 4, 4), (32, 2, 2, 2, 2)):
        k = kinds(z, 5, s); m = fewest_moves_kinds(k); big = int(np.argmax(s)); a, hi = kept_of_big(k, 5, big, 1); b, lo = kept_of_big(k, 5, big, -1); assert (a == 40 - m).all() and (b == a).all()
        out["uneven"].append({"sizes": list(s), "moves": avg(m), "enumerated": enumerated_moves(s), "kept": float(a.mean()), "kept_of_largest_most": float(hi.mean()), "kept_of_largest_least": float(lo.mean()), "largest_share_of_kept_pct": [float(lo.sum() / a.sum() * 100), float(hi.sum() / a.sum() * 100)],
                              "largest_share_of_shelf_pct": max(s) / 40 * 100, "leave_largest_alone_moves": 40 - max(s)})
    # 並べる順も自由
    out["free_order"] = []
    for q in (5, 10):
        k = kinds(z[:3000], q); v = np.concatenate([free_order_keep(k[a:a + 500], q) for a in range(0, 3000, 500)]); out["free_order"].append({"kinds": q, "runs": 3000, "fixed_order": avg(fewest_moves_kinds(k)), "free_order": avg(40 - v)})
    # 冊数・始めの並び
    out["books"] = []
    for n in (20, 80):
        y = shelves(np.random.default_rng([NO, 1]), 4000, n); g = fewest_moves(y)
        out["books"].append({"books": n, "runs": 4000, "number_order_pct": avg(g / n * 100), "kinds": [{"kinds": q, "moves_pct": avg(fewest_moves_kinds(kinds(y, q)) / n * 100), "enumerated_pct": enumerated_moves((n // q,) * q) / n * 100 if n == 20 else None} for q in (5, 10, 20)]})
    out["scattered"] = []
    for take in (5, 10, 20):
        y = take_and_scatter(np.random.default_rng([NO, 1]), 5000, 40, take); g = fewest_moves(y)
        out["scattered"].append({"taken": take, "runs": 5000, "number_order": avg(g), "kinds": [{"kinds": q, "moves": avg(m := fewest_moves_kinds(kinds(y, q))), "less_pct": (1 - m.mean() / g.mean()) * 100} for q in (5, 10, 20)]})
    out["small_check"] = [{"sizes": list(s), "words": (w := every_word(s))[1], "every_word": w[0], "enumerated": enumerated_moves(s)} for s in ((2, 2, 2, 2), (4, 2, 1, 1), (1, 1, 4, 2), (3, 3, 2))]
    assert all(abs(d["every_word"] - d["enumerated"]) < 1e-9 for d in out["small_check"])
    print("vary", round(time.time() - t0, 1), flush=True)

    wjson("a4108_main.json", out)
    wcsv(RES / "moves_by_kinds.csv", ["kinds", "books_each", "moves", "half_width", "enumerated", "less_than_number_order", "less_pct"], [[d["kinds"], d["books_each"], d["moves"]["mean"], d["moves"]["half_width"], d["enumerated"], d["less_than_number_order"]["mean"], d["less_pct"]] for d in rows])
    wcsv(RES / "uneven_kinds.csv", ["sizes", "moves", "half_width", "enumerated", "kept", "largest_share_of_kept_pct_low", "largest_share_of_kept_pct_high", "largest_share_of_shelf_pct"],
         [["・".join(map(str, d["sizes"])), d["moves"]["mean"], d["moves"]["half_width"], d["enumerated"], d["kept"], *d["largest_share_of_kept_pct"], d["largest_share_of_shelf_pct"]] for d in out["uneven"]])
    wcsv(RES / "scattered_start.csv", ["taken_books", "number_order", "kinds_5", "kinds_10", "kinds_20"], [[d["taken"], d["number_order"]["mean"]] + [e["moves"]["mean"] for e in d["kinds"]] for d in out["scattered"]])
    K = [fewest_moves_kinds(kinds(z, q)) for q in (2, 5, 10, 20)]; wcsv(DATA / "each_shelf.csv", ["shelf", "kinds_2", "kinds_5", "kinds_10", "kinds_20", "number_order"], [[i + 1] + [v[i] for v in K] + [f[i]] for i in range(len(f))])

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.2)); x = np.arange(5); v = [d["moves"]["mean"] for d in rows]
    ax.bar(x, v, color=BLUE, width=0.6, label="動かす本（10,000段の平均）"); ax.bar(x, [40 - a for a in v], bottom=v, color="white", edgecolor=GRAY, linewidth=1.2, width=0.6, label="動かさなくてよい本"); ax.plot(x, [d["enumerated"] for d in rows], "o", color=INK, ms=5, label="数え上げの値")
    for i, a in enumerate(v): ax.text(i, a - 2.6, f"{round_half_up(a, 2):.2f}冊", ha="center", color="white", fontsize=10.5)
    ax.set_xticks(x); ax.set_xticklabels(["2種類\n20冊ずつ", "5種類\n8冊ずつ", "10種類\n4冊ずつ", "20種類\n2冊ずつ", "番号の順\n1冊ずつ"]); ax.set_ylim(0, 49); ax.set_yticks(range(0, 41, 10)); ax.set_ylabel("40冊の内わけ（冊）"); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center"); ax.set_title("5種類に集めるだけでも、40冊のうち25冊あまりを動かす", fontsize=12.5)
    save(fig, "a4108_moves_by_kinds.png", SRC + "でたらめな40冊、種類を並べる順は決めてある")
    # ---- 図2 ----
    pick = [0, 1, 4, 6]; U = [out["uneven"][i] for i in pick]; fig, ax = plt.subplots(figsize=(8.4, 4.3)); x = np.arange(4)
    big = [(d["kept_of_largest_most"] + d["kept_of_largest_least"]) / 2 for d in U]; mv = [d["moves"]["mean"] for d in U]; kp = [d["kept"] for d in U]
    ax.bar(x - 0.2, mv, 0.36, color=BLUE, label="動かす本"); ax.bar(x + 0.2, big, 0.36, color=GRAY, label="動かさない本：いちばん多い種類"); ax.bar(x + 0.2, [a - b for a, b in zip(kp, big)], 0.36, bottom=big, color="white", edgecolor=GRAY, linewidth=1.2, label="動かさない本：ほかの4種類")
    ax.plot(x - 0.2, [d["enumerated"] for d in U], "o", color=INK, ms=4, label="数え上げの値")
    for i in range(4): ax.text(i - 0.2, mv[i] + 0.7, f"{round_half_up(mv[i], 1):.1f}", ha="center", fontsize=10); ax.text(i + 0.2, kp[i] + 0.7, f"{round_half_up(kp[i], 1):.1f}", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["・".join(map(str, d["sizes"])) for d in U]); ax.set_xlabel("5種類の冊数（左から並べる順）"); ax.set_ylabel("冊数（平均）"); ax.set_ylim(0, 46); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left"); ax.set_title("同じ5種類でも、1つの種類に集まるほど動かす本は減る", fontsize=12.5)
    save(fig, "a4108_uneven_kinds.png", SRC + "10,000段の平均。同じ冊数を残す選び方が何通りもあるときは、いちばん多い種類の最多と最少の真ん中")
    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); S = out["scattered"]; g = [("でたらめな段", [rows[1]["moves"]["mean"], rows[2]["moves"]["mean"], rows[3]["moves"]["mean"], out["number_order"]["mean"]])] + [(f"{d['taken']}冊だけ戻した段", [e["moves"]["mean"] for e in d["kinds"]] + [d["number_order"]["mean"]]) for d in S[::-1]]
    for i, (nm, v) in enumerate(g):
        for j, a in enumerate(v): ax.bar(i + (j - 1.5) * 0.2, a, 0.18, color=BLUE if j < 3 else GRAY); ax.text(i + (j - 1.5) * 0.2, a + 0.4, f"{round_half_up(a, 1):.1f}", ha="center", fontsize=8.5); ax.text(i + (j - 1.5) * 0.2, 0.3, ("5", "10", "20", "番号")[j], ha="center", fontsize=8, color="white" if j < 3 else INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([n for n, _ in g]); ax.set_ylim(0, 34); ax.set_ylabel("動かす本（冊）"); ax.set_title("始めの並びごとの動かす本：5・10・20種類（青）と番号の順（灰色）", fontsize=12)
    save(fig, "a4108_start_order.png", SRC + "でたらめな段は10,000段、ほかは5,000段の平均"); print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
