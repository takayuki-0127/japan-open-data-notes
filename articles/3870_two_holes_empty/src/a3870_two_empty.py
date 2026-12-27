"""3870：始めに空ける穴を1つから2つに増やしたときの、1個だけにできる始め方の数と、でたらめに動かして残る駒（数え上げ）"""
import csv, json
from itertools import combinations
import common
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3870）。15の穴の三角の盤、全部の局面を数え上げた値"
CHECK_PLAYS = 200_000


def rh(x, n=4):
    return round_half_up(x, n)


def dump(d, name):
    f = lambda v: {str(k): f(i) for k, i in v.items()} if isinstance(v, dict) else [f(i) for i in v] if isinstance(v, (list, tuple, np.ndarray)) else bool(v) if isinstance(v, (bool, np.bool_)) else int(v) if isinstance(v, (int, np.integer)) else round(float(v), 10) if isinstance(v, (float, np.floating)) else v
    (RES / name).write_text(json.dumps(f(d), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def wcsv(path, rows):
    """csv モジュールで書き、読み直して列の数がそろうかを確かめる"""
    g = lambda v: rh(v, 6) if isinstance(v, (float, np.floating)) else v
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0]); w.writerows([g(v) for v in r.values()] for r in rows)
    with open(path, newline="", encoding="utf-8") as h:
        assert {len(r) for r in csv.reader(h)} == {len(rows[0])}


def checked():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


# 「手の多い手」の同点を、同じ割合で選ぶ代わりに、着く穴で決める選び方を足す（most_centre など）
first_weights = common.weights


def weights_with_ties(bd, s, ok, rule):
    if not rule.startswith("most_"):
        return first_weights(bd, s, ok, rule)
    p = np.array(bd.holes, float); xy = p if bd.n == 33 else np.c_[p[:, 1] - p[:, 0] / 2, p[:, 0] * np.sqrt(3) / 2]
    far = np.round(((xy - xy.mean(0)) ** 2).sum(1), 6)[bd.c]; num = bd.c * 100.0 + bd.a
    key = {"most_centre": -far, "most_edge": far, "most_low": -num, "most_high": num}[rule]
    top = first_weights(bd, s, ok, "most") > 0; k = np.where(top, key, -np.inf)
    return (top & (k == k.max(1, keepdims=True))).astype(float)


common.weights = weights_with_ties
TIES = {"most": "手の多い手（同点は同じ割合）", "most_centre": "手の多い手（同点は着く穴が真ん中に近い方）", "most_edge": "手の多い手（同点は着く穴が端に近い方）",
        "most_low": "手の多い手（同点は番号の若い穴へ）", "most_high": "手の多い手（同点は番号の大きい穴へ）"}
RULES = {"even": "でたらめ（手から選ぶ）", "piece": "動ける駒を同じ割合で選ぶ", **TIES, "least": "手の少ない手", "centre": "真ん中に近い穴へ動く手"}


def openings(bd, k):
    """k個の穴を空ける空け方の全部"""
    c = list(combinations(range(bd.n), k)); return c, np.array([bd.start(*x) for x in c])


def main():
    out = {"field_check": checked()}; bd = triangle(); every = np.arange(1 << 15); p = pegs(every); end = np.c_[p, p == 1].astype(float); can = route_table(bd)[:, 1] > 0
    op = {k: openings(bd, k) for k in range(1, 7)}; tab = {r: table(bd, end, r) for r in RULES}; v = tab["even"]; left = v[:, 0]
    # ---- 空ける数 ----
    out["empty"] = {k: {"openings": len(s), "solvable": int(can[s].sum()), "solvable_pct": can[s].mean() * 100, "left": left[s].mean(), "one_left_pct": v[s, 1].mean() * 100, "left_over_start_pct": left[s].mean() / (15 - k) * 100, "jumps": 15 - k - left[s].mean(), "left_min": left[s].min(), "left_max": left[s].max()} for k, (_, s) in op.items()}
    c, two = op[2]; one = op[1][1]; m = left[two]; ok = can[two]; m1 = left[one]; avg = m1.mean(); own = np.array([(m1[a] + m1[b]) / 2 for a, b in c]); low = m < avg
    out["diff"] = {"left": m.mean() - avg, "one_left_point": (v[two, 1].mean() - v[one, 1].mean()) * 100, "over_1": m.mean() / avg}
    out["pairs"] = {"below_one_hole_mean": int(low.sum()), "below_and_solvable": int((low & ok).sum()), "solvable_left": m[ok].mean(), "unsolvable_left": m[~ok].mean(), "unsolvable_min_max": [m[~ok].min(), m[~ok].max()], "solvable_min_max": [m[ok].min(), m[ok].max()],
                    "median": q_inv(m, .5), "sd": m.std(), "lowest": c[int(m.argmin())], "highest": c[int(m.argmax())], "below_own_two_singles": int((m < own - 1e-12).sum()), "no_first_jump": int((count_jumps(bd, two) == 0).sum())}
    # いちばん多く残る始め方だけを除いた平均と、そこでの残り方
    top = np.isclose(m, m.max()); full = left_table(bd); a = full[two[int(m.argmax())]]; q = full[two].mean(0)
    out["top"] = {"openings": [c[i] for i in np.flatnonzero(top)], "count": int(top.sum()), "left": m.max(), "next": m[~top].max(), "rest_mean": m[~top].mean(), "rest_diff": m[~top].mean() - avg, "left_pct": {int(i): a[i] * 100 for i in np.flatnonzero(a)}, "all_pairs_left_pct": {int(i): q[i] * 100 for i in np.flatnonzero(q)}, "one_hole_left_pct": {int(i): x * 100 for i, x in enumerate(full[one].mean(0)) if x}}
    # ---- 2つの穴の位置 ----
    near = {frozenset(x) for x in combinations(range(15), 2) if max(abs(bd.holes[x[0]][0] - bd.holes[x[1]][0]), abs(bd.holes[x[0]][1] - bd.holes[x[1]][1]), abs((bd.holes[x[0]][0] - bd.holes[x[0]][1]) - (bd.holes[x[1]][0] - bd.holes[x[1]][1]))) == 1}
    first = {frozenset((int(a), int(b))) for a, b in zip(bd.a, bd.b)}; nr, fs = (np.array([frozenset(x) in q for x in c]) for q in (near, first)); assert not (fs & ~nr).any()
    g = lambda k: {"pairs": int(k.sum()), "left": m[k].mean(), "solvable": int(ok[k].sum())}
    out["place"] = {"となりどうし": g(nr), "離れた2つ": g(~nr), "1つの空きから1回跳ぶと着く2つ": g(fs), "1つの空きからは着かない2つ": g(~fs)}
    out["with_hole"] = {n: np.mean([m[i] for i, x in enumerate(c) if h in x]) for n, h in STARTS.items()}
    # 1つの空きから1手動いたあとの平均は、1つの空きの平均と同じ（作りどおり）
    j = can_jump(bd, one); after1 = [np.mean([left[s ^ int(bd.look[i])] for i in np.flatnonzero(j[k])]) for k, s in enumerate(one)]; assert np.allclose(after1, m1)
    # ---- 選び方 ----
    out["rules"] = {r: {"one": t[one, 0].mean(), "two": t[two, 0].mean(), "diff": t[two, 0].mean() - t[one, 0].mean(), "one_solved_pct": t[one, 1].mean() * 100, "two_solved_pct": t[two, 1].mean() * 100, "three_diff_from_one": t[op[3][1], 0].mean() - t[one, 0].mean()} for r, t in tab.items()}
    # ---- 盤の大きさ ----
    out["sides"] = {}
    for side in (4, 5, 6):
        b = triangle(side); q = pegs(np.arange(1 << b.n)); t = table(b, np.c_[q].astype(float))[:, 0]; w = table(b, (q == 1)[:, None].astype(float), "routes")[:, 0] > 0; s1, s2 = openings(b, 1)[1], openings(b, 2)[1]; mv = count_jumps(b, s1) > 0
        out["sides"][side] = {"holes": b.n, "one": t[s1].mean(), "two": t[s2].mean(), "diff": t[s2].mean() - t[s1].mean(), "one_openings": len(s1), "one_solvable": int(w[s1].sum()), "two_openings": len(s2), "two_solvable": int(w[s2].sum()), "one_cannot_start": int((~mv).sum()), "two_cannot_start": int((count_jumps(b, s2) == 0).sum()), "one_without_stuck": t[s1][mv].mean()}
    # ---- 遊んで照らす ----
    pick = np.random.default_rng([3870, 0]).integers(0, 105, CHECK_PLAYS); x = pegs(play(bd, two[pick], [3870, 1])); y = pegs(play(bd, one[np.random.default_rng([3870, 2]).integers(0, 15, CHECK_PLAYS)], [3870, 3]))
    out["play_check"] = {"plays": CHECK_PLAYS, "two": mean_band(x), "two_solved_pct": (x == 1).mean() * 100, "one": mean_band(y), "one_solved_pct": (y == 1).mean() * 100}
    dump(out, "a3870_main.json")
    wcsv(RES / "rules.csv", [{"rule": RULES[r], "one_empty": d["one"], "two_empty": d["two"], "diff": d["diff"], "one_empty_solved_pct": d["one_solved_pct"], "two_empty_solved_pct": d["two_solved_pct"]} for r, d in out["rules"].items()])
    wcsv(DATA / "pairs.csv", [{"hole_a": a, "hole_b": b, "left": m[i], "solved_pct": v[two[i], 1] * 100, "solvable": int(ok[i]), "adjacent": int(nr[i]), "one_jump_from_single": int(fs[i])} for i, (a, b) in enumerate(c)])
    figures(out, bd, c, m, ok, m1)


def figures(out, bd, c, m, ok, m1):
    avg = m1.mean()
    # ---- 図1 ----
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.6]}); draw_board(a0, bd, bd.start(0, 12), number=True, size=430); a0.set_title("2つ空けた始めの盤の例（穴0と穴12）", fontsize=11)
    k = [1, 2, 3, 4, 5, 6]; v = [out["empty"][i]["left"] for i in k]; a1.bar(k, v, color=LIGHT, width=.8)
    for i, u in zip(k, v):
        d = out["empty"][i]; a1.text(i, u + .08, f"{rh(u, 2):.2f}個", ha="center", fontsize=10.5); a1.text(i, .2, f"始め方{d['openings']:,}\nうち1個に\nできる{d['solvable']:,}", ha="center", fontsize=9)
    a1.set_xticks(k); a1.set_xticklabels([f"{i}つ" for i in k]); a1.set_xlabel("始めに空ける穴の数"); a1.set_ylabel("でたらめに動かして残る駒の平均（個）"); a1.set_ylim(0, 5); a1.set_title("1つと2つでは、残る駒はほとんど変わらない", fontsize=12); fig.tight_layout(); save(fig, "a3870_empty_count.png", SRC)
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(10, 4.8)); o = np.argsort(m, kind="stable"); x = np.arange(1, 106); s = ok[o]
    ax.plot(x[s], m[o][s], "o", ms=6, color=LIGHT, mec=LIGHT, label=f"2つ空けて、1個だけにできる始め方（{int(ok.sum())}通り）"); ax.plot(x[~s], m[o][~s], "o", ms=6, mfc="white", mec=LIGHT, mew=1.6, label=f"2つ空けて、1個だけにできない始め方（{int((~ok).sum())}通り）")
    ax.axhline(avg, color=INK, lw=1.2, ls="--", label=f"1つ空けたときの平均　{rh(avg, 2):.2f}個"); ax.axhline(m.mean(), color=GRAY, lw=1.2, label=f"2つ空けたときの平均　{rh(m.mean(), 2):.2f}個"); ax.text(98.5, m.max(), f"いちばん多く残る{out['top']['count']}通り（{rh(m.max(), 2):.2f}個）。これを除くと、2つ空けたときの平均は{rh(out['top']['rest_mean'], 2):.2f}個", ha="right", va="center", fontsize=9.5); ax.set_ylim(0, 7); ax.set_xlim(0, 107); ax.set_xlabel("105通りの始め方（残る駒の少ない順）"); ax.set_ylabel("でたらめに動かして残る駒の平均（個）"); ax.legend(frameon=False, loc="lower right", fontsize=10); ax.set_title("平均の差より、どの2つを空けるかの差のほうがずっと大きい", fontsize=12); save(fig, "a3870_105_openings.png", SRC)
    # ---- 図3 ----
    r = out["rules"]; n = list(r); y = np.arange(len(n)); fig, ax = plt.subplots(figsize=(10.5, 5)); d = [r[i]["diff"] for i in n]; ax.barh(y, d, color=[LIGHT] + [GRAY] * (len(n) - 1), height=.6); ax.axvline(0, color=INK, lw=1)
    for i, k in enumerate(n):
        ax.text(d[i] + (.006 if d[i] > 0 else -.006), i, f"{'＋' if d[i] > 0 else '−'}{rh(abs(d[i]), 4):.4f}個　（{rh(r[k]['one'], 2):.2f}→{rh(r[k]['two'], 2):.2f}）", va="center", ha="left" if d[i] > 0 else "right", fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels([RULES[i] for i in n], fontsize=10); ax.invert_yaxis(); ax.set_xlim(-.47, .36); ax.set_xlabel("2つ空けたときの残り − 1つ空けたときの残り（個。右が増える、左が減る）"); ax.set_title("増えるか減るかは、手の選び方で変わる", fontsize=12); save(fig, "a3870_rules.png", SRC)


if __name__ == "__main__":
    main()
