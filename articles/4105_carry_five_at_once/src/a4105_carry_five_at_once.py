"""4105 続いた本を一度に何冊まで動かしてよいかで、40冊を並べる回数がどれだけ減るか（本棚の並べ替え）

手順の値であって、本当の最少とは限らない。見つけた動かし方は、実際に1回ずつ動かし直して番号の順になることを確かめる。
"""
import csv, itertools, json, time
from functools import lru_cache
from common import *

NO = 4105
SHELVES, KEEP = 200, 5          # 段の数、残すよい並びの数
SRC = "出典：作成者が置いた架空のデータ（記事4105）。"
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


# ---------- かたまりを1つずつ運んで終える ----------
def strips(p):
    """番号が1ずつ続くかたまり（始めの番号、冊数）"""
    s = [[p[0], 1]]
    for a, b in zip(p, p[1:]):
        if b == a + 1: s[-1][1] += 1
        else: s.append([b, 1])
    return s


def finish_cost(p, hold):
    """かたまりを、一度に hold 冊まで持って1つずつ正しい所へ運ぶときの最少の回数"""
    s = strips(p); cost = [-(-c // hold) for _, c in s]; tot = sum(cost); best = []
    for i, (v, _) in enumerate(s): best.append(cost[i] + max([best[j] for j in range(i) if s[j][0] < v], default=0))
    return tot - max(best)


def finish_moves(p, hold):
    """上の運び方を1通り作る。1回ごとの、運ぶ本の番号の並び"""
    s = strips(p); cost = [-(-c // hold) for _, c in s]; best, back = [], []
    for i, (v, _) in enumerate(s):
        c = [(best[j], -j) for j in range(i) if s[j][0] < v]; b = max(c, default=(0, None)); best.append(cost[i] + b[0]); back.append(None if b[1] is None else -b[1])
    i = max(range(len(s)), key=lambda q: best[q]); keep = set()
    while i is not None: keep.add(i); i = back[i]
    return [list(range(v + a, min(v + a + hold, v + c))) for q, (v, c) in enumerate(s) if q not in keep for a in range(0, c, hold)], {x for q in keep for x in range(s[q][0], s[q][0] + s[q][1])}


# ---------- 続いた本をまとめて動かす手順 ----------
@lru_cache(maxsize=None)
def three_of(k): return np.array(list(itertools.combinations(range(k), 3))).T


def block_plan(row, hold, beam, rng):
    """切れ目（番号がつながらない隣）がいちばん減る動かし方を選び、よい並びを beam 通りずつ残して進める。
    途中から、かたまりを1つずつ運んで終える場合とも比べる。回数と、そこまでの動かし方・残りの並び"""
    n = len(row); done = tuple(range(1, n + 1)); cur = {tuple(row): 0}; road = {tuple(row): ()}; step = 0
    best = finish_cost(row, hold); plan = ((), tuple(row))
    while cur and step < best:
        cand, way = {}, {}
        for p in cur:
            a = np.array((0,) + p + (n + 1,)); cut = np.flatnonzero(a[1:] != a[:-1] + 1) + 1
            if len(cut) < 3: continue
            x, y, z = (cut[v] for v in three_of(len(cut)))
            if hold < n: ok = np.minimum(y - x, z - y) <= hold; x, y, z = x[ok], y[ok], z[ok]
            if not len(x): continue
            gain = (a[y] == a[x - 1] + 1).astype(int) + (a[x] == a[z - 1] + 1) + (a[z] == a[y - 1] + 1)
            order = np.lexsort((rng.random(len(gain)), -gain))[:beam * 2]
            for q in order:
                if gain[q] <= 0: break
                X, Y, Z = int(x[q]), int(y[q]), int(z[q]); new = p[:X - 1] + p[Y - 1:Z - 1] + p[X - 1:Y - 1] + p[Z - 1:]; left = len(cut) - int(gain[q])
                if new not in cand or cand[new] > left: cand[new] = left; way[new] = road[p] + ((X, Y, Z),)
        step += 1
        cur = dict(sorted(cand.items(), key=lambda kv: kv[1])[:beam]); road = {p: way[p] for p in cur}
        for p in cur:
            c = step + (0 if p == done else finish_cost(p, hold))
            if c < best: best = c; plan = (road[p], p)
    return best, plan


def replay(row, hold, best, plan):
    """見つけた動かし方で実際に動かし、回数・一度に持つ冊数・終わりの並びを確かめる。1回ごとの冊数を返す"""
    p = tuple(row); size = []
    for X, Y, Z in plan[0]: p = p[:X - 1] + p[Y - 1:Z - 1] + p[X - 1:Y - 1] + p[Z - 1:]; size.append(min(Y - X, Z - Y))
    assert p == plan[1]
    if p != tuple(range(1, len(p) + 1)):
        go, fixed = finish_moves(p, hold); now = list(p)
        for b in go:
            i = now.index(b[0]); assert now[i:i + len(b)] == b; del now[i:i + len(b)]
            low = max([v for v in fixed if v < b[0]], default=None); j = 0 if low is None else now.index(low) + 1; now[j:j] = b; fixed |= set(b); size.append(len(b))
        p = tuple(now)
    assert p == tuple(range(1, len(p) + 1)) and len(size) == best and max(size, default=0) <= hold
    return size


def block_lower(row):
    """何冊でもまとめてよいときの、これより少なくはならない回数（切れ目をたどる一回りのうち、長さが奇数のものの数から出す）"""
    n = len(row); p = [0] + list(row) + [n + 1]; pos = {v: i for i, v in enumerate(p)}; seen = [False] * (n + 2); odd = 0
    for s in range(1, n + 2):
        if seen[s]: continue
        c = 0; i = s
        while not seen[i]: seen[i] = True; c += 1; i = pos[p[i - 1] + 1]
        odd += c % 2
    return -(-(n + 1 - odd) // 2)


CHECKED = [0]


def run(rows, hold, beam, rng):
    """段ごとの回数と、1回ごとの冊数（全部の段を続けて）"""
    c, size = [], []
    for r in rows: b, plan = block_plan(r, hold, beam, rng); size += replay(r, hold, b, plan); c.append(b); CHECKED[0] += 1
    return np.array(c), np.array(size)


def one_by_one(rows): return np.array([len(r) - longest_up(r) for r in rows])


def less(c, f):
    """1冊ずつの最少から減る割合（平均どうし）と幅"""
    r = c.mean() / f.mean(); return {"less_pct": float((1 - r) * 100), "less_half_width": float(1.96 * np.std(c - r * f, ddof=1) / math.sqrt(len(c)) / f.mean() * 100)}


def spread(size):
    n = np.bincount(np.minimum(size, 11), minlength=12)[1:]; return {"moves": int(len(size)), "one_book_pct": float((size == 1).mean() * 100), "mean_books": float(size.mean()), "pct_by_books_1_to_10_and_more": [float(v / len(size) * 100) for v in n]}


def true_fewest(n, hold):
    """n 冊の全部の並びの、本当の最少の回数（番号の順から1回ずつ広げる）"""
    start = tuple(range(1, n + 1)); d = {start: 0}; edge = [start]; cuts = [(x, y, z) for x, y, z in itertools.combinations(range(n + 1), 3) if min(y - x, z - y) <= hold]
    while edge:
        new = []
        for p in edge:
            for x, y, z in cuts:
                q = p[:x] + p[y:z] + p[x:y] + p[z:]
                if q not in d: d[q] = d[p] + 1; new.append(q)
        edge = new
    return d


def main():
    t0 = time.process_time(); out = {"field_check": field_block()}; tie = lambda: np.random.default_rng([NO, 9])
    lap = lambda s: print(s, round(time.process_time() - t0, 1), flush=True)
    z = shelves(np.random.default_rng([NO, 1]), SHELVES).tolist(); f = one_by_one(z); low = np.array([block_lower(p) for p in z]); t = tie(); C, Z = {}, {}
    for h in (2, 3, 5, 10, 40): C[h], Z[h] = run(z, h, KEEP, t); assert (C[h] <= f).all()
    assert (C[40] >= low).all()
    out["main"] = {"shelves": SHELVES, "kept_rows": KEEP, "one_by_one": avg(f), "by_hold": {h: {"moves": avg(C[h]), **less(C[h], f), "sizes": spread(Z[h])} for h in C}, "lower_bound": {"moves": avg(low), **less(low, f)}, "any_equals_lower_bound_pct": float((C[40] == low).mean() * 100)}
    out["main"]["odd_order_shelves"] = {"five_below_ten": int((C[5] < C[10]).sum()), "ten_below_any": int((C[10] < C[40]).sum())}
    lap("main"); out["remakes"] = []
    for q in range(1, 6):
        y = shelves(np.random.default_rng([NO * 100 + q, 1]), SHELVES).tolist(); g = one_by_one(y); t = tie(); a, b = run(y, 5, KEEP, t)[0], run(y, 40, KEEP, t)[0]; lo = np.array([block_lower(p) for p in y])
        out["remakes"].append({"remake": q, "one_by_one": float(g.mean()), "five": float(a.mean()), "any": float(b.mean()), "five_less_pct": less(a, g)["less_pct"], "any_less_pct": less(b, g)["less_pct"], "lower_bound_less_pct": less(lo, g)["less_pct"]})
    lap("remakes"); out["search"] = {"shelves": 100, "one_by_one": float(f[:100].mean()), "lower_bound": float(low[:100].mean()), "rows": []}
    for b in (1, 3, 5, 20):
        t = tie(); c = {h: run(z[:100], h, b, t)[0] for h in (3, 5, 40)}; out["search"]["rows"].append({"kept_rows": b, **{f"hold_{h}": float(v.mean()) for h, v in c.items()}, **{f"hold_{h}_less_pct": less(v, f[:100])["less_pct"] for h, v in c.items()}})
    lap("search"); out["starts"] = []; t = tie()
    def start(name, rows, holds, beam=KEEP):
        g = one_by_one(rows); n = len(rows[0]); lo = np.array([block_lower(p) for p in rows]); d = {"name": name, "shelves": len(rows), "kept_rows": beam, "one_by_one": avg(g), "lower_bound": float(lo.mean()), "lower_bound_less_pct": less(lo, g)["less_pct"]}
        for h in holds:
            c, s = run(rows, h, beam, t); d["five" if h == 5 else "any"] = {"moves": avg(c), **less(c, g), "same_as_one_by_one_pct": float((c == g).mean() * 100), "sizes": spread(s)}
        out["starts"].append(d)
    for n, N in ((20, 200), (80, 20)): start(f"でたらめな{n}冊", shelves(np.random.default_rng([NO, 1]), N, n).tolist(), (5, n), KEEP if n < 80 else 2)
    for k in (5, 10, 20): start(f"{k}冊だけ戻した40冊", take_and_scatter(np.random.default_rng([NO, 1]), 200, 40, k).tolist(), (5, 40))
    y = shelves(np.random.default_rng([4112, 1]), 200).tolist(); start("並んだ20冊の段を2つ続けた40冊", [sorted(r[:20]) + sorted(r[20:]) for r in y], (40,))
    # 下限だけは軽いので、段を増やして、何冊でもまとめてよいときに減る割合の上限を確かめる
    out["bound_10000_shelves"] = []
    for name, rows in (("でたらめな40冊", shelves(np.random.default_rng([NO, 1]))),) + tuple((f"{k}冊だけ戻した40冊", take_and_scatter(np.random.default_rng([NO, 1]), RUNS, 40, k)) for k in (20, 10, 5)):
        rows = rows.tolist(); g = one_by_one(rows); lo = np.array([block_lower(p) for p in rows]); assert (lo <= g).all(); out["bound_10000_shelves"].append({"name": name, "shelves": RUNS, "one_by_one": avg(g), "lower_bound": avg(lo), **less(lo, g), "same_as_one_by_one_pct": float((lo == g).mean() * 100)})
    lap("starts"); out["small_check"] = []
    for h in (2, 3, 7):
        d = true_fewest(7, h); s = tie(); ks = list(d)[::7]; e = np.array([block_plan(p, h, KEEP, s)[0] - d[p] for p in ks]); lo = np.array([block_lower(p) - d[p] for p in ks]); assert e.min() >= 0 and lo.max() <= 0
        out["small_check"].append({"hold": h, "orders": len(ks), "same_as_true_pct": float((e == 0).mean() * 100), "largest_gap": int(e.max())})
    out["replayed_plans"] = CHECKED[0]; lap("small")

    wjson("a4105_main.json", out); M = out["main"]
    wcsv(RES / "moves_by_hold.csv", ["hold", "moves", "moves_half_width", "less_pct", "less_half_width", "one_book_moves_pct"], [["1冊ずつ（最少）", f.mean(), half_width(f), 0.0, None, 100.0]] + [["何冊でも" if h == 40 else f"{h}冊まで", d["moves"]["mean"], d["moves"]["half_width"], d["less_pct"], d["less_half_width"], d["sizes"]["one_book_pct"]] for h, d in M["by_hold"].items()] + [["下限（何冊でも）", low.mean(), half_width(low), M["lower_bound"]["less_pct"], M["lower_bound"]["less_half_width"], None]])
    wcsv(RES / "starts.csv", ["start", "shelves", "one_by_one", "five", "any", "lower_bound", "five_less_pct", "any_less_pct", "lower_bound_less_pct"], [[d["name"], d["shelves"], d["one_by_one"]["mean"], d.get("five", {}).get("moves", {}).get("mean"), d["any"]["moves"]["mean"], d["lower_bound"], d.get("five", {}).get("less_pct"), d["any"]["less_pct"], d["lower_bound_less_pct"]] for d in out["starts"]])
    wcsv(DATA / "each_shelf.csv", ["shelf", "one_by_one", "hold_2", "hold_3", "hold_5", "hold_10", "hold_any", "lower_bound"], [[i + 1, f[i]] + [C[h][i] for h in C] + [low[i]] for i in range(SHELVES)])
    S = {d["name"]: d for d in out["starts"]}; T10 = S["10冊だけ戻した40冊"]
    wcsv(DATA / "books_per_move.csv", ["books_in_one_move", "random_hold_5_pct", "random_hold_any_pct", "scattered10_hold_5_pct", "scattered10_hold_any_pct"], [[str(i + 1) if i < 10 else "11冊以上"] + [d["pct_by_books_1_to_10_and_more"][i] for d in (M["by_hold"][5]["sizes"], M["by_hold"][40]["sizes"], T10["five"]["sizes"], T10["any"]["sizes"])] for i in range(11)])

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); v = [f.mean()] + [C[h].mean() for h in C]
    ax.bar(range(6), v, color=[BLUE] + [GREEN] * 5, width=0.62); ax.axhline(low.mean(), color=INK, ls=":", lw=1.5); ax.text(5.42, low.mean() + 2.4, f"何冊でもの下限 {round_half_up(low.mean(), 1)}回", fontsize=9, ha="right")
    for i, a in enumerate(v): ax.text(i, a - (1.7 if i < 4 else 2.4), f"{round_half_up(a, 1)}回", ha="center", color="white", fontsize=10.5); ax.text(i, 1, "最少" if not i else f"{round_half_up((1 - a / v[0]) * 100, 0):.0f}%減", ha="center", color="white", fontsize=10)
    ax.set_xticks(range(6)); ax.set_xticklabels(["1冊ずつ", "2冊まで", "3冊まで", "5冊まで", "10冊まで", "何冊でも"]); ax.set_xlabel("一度に動かしてよい、続いた本の冊数"); ax.set_ylabel("並べ終わるまでの回数"); ax.set_ylim(0, 33); ax.set_title("この手順では、5冊までで3割ほど、何冊でもで3割5分ほど減る", fontsize=12.5)
    save(fig, "a4105_moves_by_hold.png", SRC + "でたらめな40冊、200段の平均。緑は手順の値で、本当の最少とは限らない")
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); nm = [("でたらめ", M["by_hold"][5]["less_pct"], M["by_hold"][40]["less_pct"], M["lower_bound"]["less_pct"])] + [(f"{k}冊だけ\n戻した段", S[f"{k}冊だけ戻した40冊"]["five"]["less_pct"], S[f"{k}冊だけ戻した40冊"]["any"]["less_pct"], S[f"{k}冊だけ戻した40冊"]["lower_bound_less_pct"]) for k in (20, 10, 5)]
    for i, (_, a, b, c) in enumerate(nm):
        ax.bar(i - 0.19, a, 0.34, color="white", edgecolor=GREEN, lw=1.6, label="5冊まで" if not i else None); ax.bar(i + 0.19, b, 0.34, color=GREEN, edgecolor=GREEN, lw=1.6, label="何冊でも" if not i else None); ax.plot([i + 0.01, i + 0.37], [c, c], color=INK, ls=":", lw=1.6, label="何冊でもの、減る割合の上限" if not i else None)
        ax.text(i - 0.19, a + 0.6, f"{round_half_up(a, 1)}%", ha="center", fontsize=9.5); ax.text(i + 0.19, max(b, c) + 0.6, f"{round_half_up(b, 1)}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([n for n, *_ in nm]); ax.set_ylim(0, 41); ax.set_ylabel("1冊ずつの最少より減る割合（%）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("だいたい並んでいた段では、まとめて動かしてもほとんど減らない", fontsize=12.5)
    save(fig, "a4105_by_start.png", SRC + "40冊、200段ずつ")
    # ---- 図3 ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.1)); R = out["search"]["rows"]; x = [d["kept_rows"] for d in R]
    for h, c, lab in ((3, LIGHT, "3冊まで"), (5, GRAY, "5冊まで"), (40, GREEN, "何冊でも")): y = [d[f"hold_{h}"] for d in R]; a1.plot(range(4), y, "o-", color=c, lw=2); a1.text(3.12, y[-1] + {3: 0.4, 5: 0, 40: -0.6}[h], f"{lab} {round_half_up(y[-1], 1)}回", fontsize=9, va={3: "center", 5: "center", 40: "top"}[h])
    a1.axhline(out["search"]["lower_bound"], color=INK, ls=":", lw=1.4); a1.text(0, out["search"]["lower_bound"] - 1.4, "何冊でもの下限", fontsize=9); a1.set_xticks(range(4)); a1.set_xticklabels([f"{b}通り" for b in x]); a1.set_xlim(-0.2, 4.45); a1.set_ylim(0, 29); a1.set_xlabel("途中で残すよい並びの数"); a1.set_ylabel("回数（はじめの100段の平均）"); a1.set_title("5冊までの値は、よく探すとまだ下がる", fontsize=11.5)
    w = 0.38; x = np.arange(1, 6); p = M["by_hold"][5]["sizes"]["pct_by_books_1_to_10_and_more"][:5]; q = T10["five"]["sizes"]["pct_by_books_1_to_10_and_more"][:5]
    a2.bar(x - w / 2, p, w, color=GREEN, label="でたらめな段"); a2.bar(x + w / 2, q, w, color=GRAY, label="10冊だけ戻した段")
    for i in range(5): a2.text(x[i] - w / 2, p[i] + 1, f"{round_half_up(p[i], 0):.0f}", ha="center", fontsize=9); a2.text(x[i] + w / 2, q[i] + 1, f"{round_half_up(q[i], 0):.0f}", ha="center", fontsize=9)
    a2.set_xticks(x); a2.set_xticklabels([f"{i}冊" for i in x]); a2.set_ylim(0, 108); a2.set_xlabel("1回に動かした冊数（5冊まで）"); a2.set_ylabel("動かした回の割合（%）"); a2.legend(frameon=False, fontsize=9); a2.set_title("1冊だけの回がどれだけあるか", fontsize=11.5)
    fig.tight_layout(); save(fig, "a4105_search_and_sizes.png", SRC + "左は100段、右は200段"); lap("done")


if __name__ == "__main__":
    main()
