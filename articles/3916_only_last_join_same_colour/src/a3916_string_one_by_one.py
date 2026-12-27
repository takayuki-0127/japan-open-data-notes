"""3916 前の玉と違う色を1個ずつ選んで通すとき、最後のつなぎ目だけが同じ色になる割合"""
import csv, json
from common import *

NO = 3916
SRC = f"作成者が置いた架空のデータ（記事{NO}）。値は選び方の枝分かれを全部足した割合"
RULES = {"even": "残った色から同じ割合で", "bag": "残った玉から同じ割合で", "most": "残りの多い色から（同点は同じ割合）", "most_first": "残りの多い色から（同点は始めの玉の色を先に）", "most_last": "残りの多い色から（同点は始めの玉の色を後に）"}
r4 = lambda v: round_half_up(v, 4)
band = lambda x, m=1: [r4(v * m) for v in mean_band(x)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def choices(left, first, last, rule):
    """次に通せる色と、その重み"""
    o = [k for k in range(len(left)) if left[k] and k != last]
    if not o: return o, []
    if rule == "bag": return o, [left[k] for k in o]
    if rule != "even":
        z = max(left[k] for k in o); o = [k for k in o if left[k] == z]
        if rule == "most_first" and first in o: o = [first]
        if rule == "most_last" and first in o and len(o) > 1: o.remove(first)
    return o, [1] * len(o)


def result(counts, rule):
    """枝分かれを全部足す：途中で詰まる割合（何個目か）、つなぎ目だけ同じ色の割合、隣の違う輪になる割合"""
    n = sum(counts); now = {(tuple(counts), -1, -1): 1.0}; stop = np.zeros(n + 1)
    for q in range(n):
        new = {}
        for (l, a, b), w in now.items():
            o, g = choices(l, a, b, rule)
            if not o: stop[q + 1] += w; continue
            for k, v in zip(o, g):
                e = (l[:k] + (l[k] - 1,) + l[k + 1:], k if a < 0 else a, k); new[e] = new.get(e, 0) + w * v / sum(g)
        now = new
    done = sum(now.values()); same = sum(w for (l, a, b), w in now.items() if a == b)
    return {"stuck_pct": r4(stop.sum() * 100), "join_same_pct": r4(same * 100), "good_pct": r4((done - same) * 100), "join_same_of_finished_pct": r4(same / done * 100) if done else None,
            "stuck_at_pct": {str(k): r4(v * 100) for k, v in enumerate(stop) if v > 0}}


def reach(rule):
    """12個で、その選び方で出てくる隣の違う輪の全部（並び）"""
    out = []

    def go(p, left):
        if len(p) == 12:
            if p[0] != p[-1]: out.append(tuple(p))
            return
        for k in choices(tuple(left), p[0] if p else -1, p[-1] if p else -1, rule)[0]:
            left[k] -= 1; go(p + [k], left); left[k] += 1
    go([], [4, 4, 4])
    if not out: return {"rows": 0, "kinds": 0}, None
    x = np.array(out, np.int8)
    return {"rows": len(x), "kinds": len(np.unique(kind_key(x)))}, x


def simulate(rule, r, T=100_000):
    """別の書き方の確かめ：1本ずつ通すのをまとめて回す"""
    left = np.full((T, 3), 4); last = np.full(T, -1); first = last.copy(); dead = np.zeros(T, bool); c = np.arange(3)
    for q in range(12):
        ok = (left > 0) & (c != last[:, None]); dead |= ~ok.any(1); s = r.random((T, 3))
        if rule == "bag": s = np.where(left > 0, s ** (1 / np.maximum(left, 1)), 0)
        if rule.startswith("most"): s += left * 10
        if rule == "most_first": s += (c == first[:, None]) * 5
        if rule == "most_last": s -= (c == first[:, None]) * 5
        k = np.argmax(np.where(ok, s, -99), 1); g = np.flatnonzero(~dead); left[g, k[g]] -= 1; last[g] = k[g]
        if q == 0: first = k.copy()
    return {"stuck_pct": band(dead, 100), "join_same_pct": band(~dead & (first == last), 100)}


def splits(n, c, top):
    """n 個を c 色に分ける個数の組（多い順、1色は top 個まで、どの色も1個以上）"""
    if c == 1: return [(n,)] if n <= top else []
    return [(a,) + b for a in range(min(top, n - c + 1), 0, -1) for b in splits(n - a, c - 1, a)]


def main():
    got = rounded(field_check()); same = got == FIELD_EXPECTED
    main12 = {k: result(COUNTS, k) for k in RULES}
    sim = {k: simulate(k, np.random.default_rng([NO, 0, i])) for i, k in enumerate(RULES)}
    for k in RULES:
        sim[k]["count_in_band"] = all(sim[k][v][1] <= main12[k][v] <= sim[k][v][2] for v in ("stuck_pct", "join_same_pct"))
    sizes = {n: {k: result((n // 3,) * 3, k) for k in RULES} for n in (6, 9, 12, 15, 24, 48)}
    others = {nm: {k: result(c, k) for k in RULES} for nm, c in (("赤5・白4・青3個", (5, 4, 3)), ("赤6・白3・青3個", (6, 3, 3)), ("赤5・白5・青2個", (5, 5, 2)), ("2色6個ずつ", (6, 6)), ("4色3個ずつ", (3, 3, 3, 3)), ("6色2個ずつ", (2,) * 6))}
    # 始めの玉の色を先に使う決まりを、個数の組の全部で試す（どの色も全体の半分まで。半分を超えると隣の違う輪は作れない）
    scan = {}
    for c in (3, 4):
        s = [(n, v, result(v, "most_first"), result(v, "most")) for n in range(max(6, c), 25) for v in splits(n, c, n // 2)]
        bad = [(n, v, a) for n, v, a, _ in s if a["good_pct"] < 100]
        scan[c] = {"tried": len(s), "not_100": len(bad), "not_100_even_beads": sum(n % 2 == 0 for n, _, _ in bad), "not_100_list": [{"counts": list(v), "join_same_pct": a["join_same_pct"], "stuck_pct": a["stuck_pct"]} for n, v, a in bad][:12],
                   "worst_join_same_pct": max([a["join_same_pct"] for _, _, a in bad], default=0), "worst_stuck_pct": max([a["stuck_pct"] for _, _, a in bad], default=0),
                   "random_tie_zero": sum(b["good_pct"] == 100 for _, _, _, b in s)}
    made = {}; pics = {}
    for k in RULES: made[k], pics[k] = reach(k)
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": same}, "main": main12, "check_100000": sim, "sizes": sizes, "other_counts": others,
               "first_colour_scan": scan, "rings_made": made}, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    row = lambda nm, d: [[nm, RULES[k], v["stuck_pct"], v["join_same_pct"], v["good_pct"], "" if v["join_same_of_finished_pct"] is None else v["join_same_of_finished_pct"]] for k, v in d.items()]
    write_csv(RES / "by_rule_and_beads.csv", ["玉", "選び方", "途中で詰まる%", "つなぎ目だけ同じ色%", "隣の違う輪%", "通し終えた回のうちつなぎ目だけ同じ色%"], sum([row(f"3色・{n}個", d) for n, d in sizes.items()], []) + sum([row(nm, d) for nm, d in others.items()], []))
    write_csv(DATA / "stuck_at.csv", ["選び方", "何個目で詰まるか", "割合%"], [[RULES[k], q, v] for k, d in main12.items() for q, v in d["stuck_at_pct"].items()])
    write_csv(DATA / "rings_made.csv", ["選び方", "出てくる並び", "出てくる種類"], [[RULES[k], v["rows"], v["kinds"]] for k, v in made.items()])

    col = {"even": LIGHT, "bag": GRAY, "most": GREEN, "most_first": GREEN, "most_last": GREEN}; hat = {"most_first": "//", "most_last": ".."}
    short = {"even": "残った色から\n同じ割合で", "bag": "残った玉から\n同じ割合で", "most": "多い色から\n（同点は同じ割合）", "most_first": "多い色から\n（同点は始めの色を先）", "most_last": "多い色から\n（同点は始めの色を後）"}
    # 図1：3つの行き先
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True, sharex=True)
    for ax, key, t in zip(axs, ("join_same_pct", "stuck_pct", "good_pct"), ("つなぎ目だけ同じ色", "途中で詰まる", "隣の違う輪になる")):
        for q, k in enumerate(RULES):
            v = main12[k][key]; ax.barh(q, v, color=col[k], hatch=hat.get(k), edgecolor="white", height=0.7); ax.text(v + 1.5, q, f"{round_half_up(v, 1)}%", va="center", fontsize=10)
        ax.set_title(t); ax.set_xlabel("通し始めた回の割合（%）"); ax.set_xlim(0, 119); ax.set_xticks(range(0, 101, 20))
    axs[0].set_yticks(range(len(RULES))); axs[0].set_yticklabels([short[k] for k in RULES], fontsize=9.5); axs[0].invert_yaxis(); fig.tight_layout()
    save(fig, f"a{NO}_where_it_ends.png", SRC + "。赤・白・青を4個ずつ、12個")

    # 図2：玉の数
    fig, ax = plt.subplots(figsize=(8, 4.4)); N = list(sizes); p = np.arange(len(N))
    for k, d in (("even", -0.27), ("most", 0), ("most_first", 0.27)):
        v = [sizes[n][k]["join_same_pct"] for n in N]; ax.bar(p + d, v, 0.26, color=col[k], hatch=hat.get(k), edgecolor="white", label=RULES[k])
        for q, u in zip(p + d, v): ax.text(q, u + 0.7, f"{round_half_up(u, 1)}", ha="center", fontsize=8.5)
    ax.set_xticks(p); ax.set_xticklabels([f"{n}個" for n in N]); ax.set_ylabel("つなぎ目だけ同じ色（通し始めた回の%）"); ax.set_ylim(0, 48); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("つなぎ目の割合は、玉の数より同点の決め方で動く"); ax.set_xlabel("輪の玉の数（3色を同じ個数ずつ）"); save(fig, f"a{NO}_by_beads.png", SRC)

    # 図3：始めの玉の色を先に使うと出てくる輪の種類
    x = pics["most_first"]; _, i = np.unique(kind_key(x), return_index=True); m = len(i); fig, axs = plt.subplots((m + 4) // 5, 5, figsize=(11, 2.5 * ((m + 4) // 5)))
    for ax in axs.ravel(): ax.axis("off")
    for q, (ax, t) in enumerate(zip(axs.ravel(), np.sort(i))): draw_ring(ax, x[t], "".join(NAMES[c] for c in x[t]), 0.2)
    fig.suptitle(f"始めの玉の色を先に使うと、できる輪は41種類のうち{m}種類だけ", y=1.02, fontsize=13)
    save(fig, f"a{NO}_rings_made.png", SRC + "。場所0が真上、右回り")
    print(same, json.dumps([main12, sim, sizes, others, scan, made], ensure_ascii=False))


if __name__ == "__main__":
    main()
