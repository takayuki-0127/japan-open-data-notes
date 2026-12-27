"""3940：続けられる高さの中からでたらめに投げ続けたとき、基本の形に戻っている拍と、投げる玉のない拍の割合"""
import csv, json
from itertools import combinations
from common import *

NO, BEATS = 3940, 200_000
REMAKE = [394001, 394002, 394003]
R = lambda x, nd=4: round_half_up(float(x), nd)
SRC = "作成者が置いた架空のデータ（記事3940、乱数の種 3940）"
RULES = {"同じ割合": lambda h: 1.0, "低いほど選ぶ（1÷高さ）": lambda h: 1 / max(h, 1), "高いほど選ぶ（高さに比例）": lambda h: max(h, 1), "高さ3だけ2倍": lambda h: 2 if h == 3 else 1}


def table(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def solve(balls, top, weight=RULES["同じ割合"]):
    """形から形への移り方の表と、長く続けたときの形の割合（連立の式）、投げる高さの割合"""
    st = [sum(1 << i for i in c) for c in combinations(range(top), balls)]; at = {s: i for i, s in enumerate(st)}
    A, H = np.zeros((len(st), len(st))), np.zeros((len(st), top + 1))
    for s in st:
        go = next_throws(s, top); w = np.array([weight(h) for h, _ in go], dtype=float); w /= w.sum()
        for (h, to), p in zip(go, w): A[at[s], at[to]] += p; H[at[s], h] += p
    v = np.linalg.lstsq(np.vstack([A.T - np.eye(len(st)), np.ones(len(st))]), np.r_[np.zeros(len(st)), 1], rcond=None)[0]
    return st, at, A, v, v @ H


def back_curve(top, longest=200):
    """基本の形を出てから、n 拍以内に戻る割合（式）"""
    _, at, A, _, _ = solve(BALLS, top); b = at[basic()]; keep = A.copy(); keep[:, b] = 0
    p, row = [], np.eye(len(A))[b]
    for _ in range(longest):
        p.append(float(row @ A[:, b])); row = row @ keep
    return np.cumsum(p)


def play(seed, top):
    """でたらめに投げ続ける。基本の形の拍・玉のない拍の割合と、戻るまでの拍"""
    u = np.random.default_rng([seed, top]).random(BEATS); st = basic(); tab = {s: next_throws(s, top) for s in solve(BALLS, top)[0]}
    at_basic, empty = np.zeros(BEATS, bool), np.zeros(BEATS, bool)
    for i, x in enumerate(u):
        at_basic[i] = st == basic(); go = tab[st]; h, st = go[int(x * len(go))]; empty[i] = h == 0
    return R(100 * at_basic.mean()), R(100 * empty.mean()), np.diff(np.flatnonzero(at_basic))


def main():
    raw = field_check(); now = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": now, "all_equal": now == FIELD_EXPECTED}}
    top_rows = {}
    for balls, tops in ((3, (4, 5, 6, 7, 8, 9)), (4, (5, 6, 7))):
        for top in tops:
            st, at, A, v, h = solve(balls, top)
            top_rows[f"玉{balls}個・上限{top}"] = {"forms": len(st), "basic_pct": R(100 * v[at[basic(balls)]]), "empty_pct": R(100 * h[0]), "heights_pct": [R(100 * x) for x in h], "mean_beats_back": R(1 / v[at[basic(balls)]])}
    out["solved"] = top_rows
    out["cube_over"] = {str(t): [(t - 2) ** 3, R((t - 2) ** 3 / (top_rows[f"玉3個・上限{t}"]["basic_pct"] / 100), 1)] for t in (4, 5, 6, 7, 8, 9)}
    out["rules"] = {k: {str(t): [R(100 * v[at[basic()]]), R(100 * h[0])] for t in (4, 5, 6, 7) for _, at, _, v, h in [solve(3, t, w)]} for k, w in RULES.items()}

    cnt, gaps = {}, {}
    for top in (4, 5, 7):
        a, b, g = play(NO, top); gaps[top] = g; rem = [play(s, top)[:2] for s in REMAKE]; c = back_curve(top, 2000)
        cnt[str(top)] = {"basic_pct": a, "empty_pct": b, "remake_basic": [min(r[0] for r in rem), max(r[0] for r in rem)], "remake_empty": [min(r[1] for r in rem), max(r[1] for r in rem)],
                         "times_back": len(g), "mean_back": R(g.mean()), "q90_back": int(q_inv(g, .9)), "longest_back": int(g.max()),
                         "within_1_3_5_10_20_pct": [R(100 * (g <= k).mean()) for k in (1, 3, 5, 10, 20)], "rule_within_1_3_5_10_20_pct": [R(100 * c[k - 1]) for k in (1, 3, 5, 10, 20)],
                         "rule_q90": int(np.argmax(c >= .9)) + 1}
    out["count"] = cnt

    with open(RES / "a3940_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    table(RES / "rules.csv", ["選び方"] + [f"上限{t}_{w}_pct" for t in (4, 5, 6, 7) for w in ("基本の形", "玉のない拍")], [[k] + [x for t in "4567" for x in v[t]] for k, v in out["rules"].items()])
    table(DATA / "beats_until_back.csv", ["上限", "戻るまでの拍", "回数", "その拍以内_数えた_pct", "その拍以内_式_pct"],
          [[t, k, int((g == k).sum()), R(100 * (g <= k).mean()), R(100 * back_curve(t, 100)[k - 1])] for t, g in gaps.items() for k in range(1, int(g.max()) + 1)])

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); x = np.arange(4)
    for off, k, c, l in ((-0.2, "basic_pct", GREEN, "基本の形に戻っている拍"), (0.2, "empty_pct", "white", "投げる玉のない拍")):
        v = [top_rows[f"玉3個・上限{t}"][k] for t in (4, 5, 6, 7)]; ax.bar(x + off, v, 0.38, color=c, ec=INK if c == "white" else c, lw=1.2, label=l)
        for xi, vv in zip(x + off, v): ax.text(xi, vv + 1, f"{vv:.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"上限{t}" for t in (4, 5, 6, 7)]); ax.set_ylim(0, 64); ax.set_ylabel("拍の割合（%）"); ax.legend(frameon=False)
    ax.set_title("上限を上げると基本の形の拍は減り、玉のない拍が増える")
    save(fig, "a3940_by_top.png", SRC.replace("、乱数の種 3940", "") + "。式の値。玉3個、投げられる高さを同じ割合で選ぶ場")

    # ---- 図2 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True); fig.subplots_adjust(wspace=0.08)
    st = {"同じ割合": (BLUE, "o", "-"), "低いほど選ぶ（1÷高さ）": (GRAY, "s", "-"), "高いほど選ぶ（高さに比例）": (GRAY, "^", "--"), "高さ3だけ2倍": (GRAY, "D", ":")}
    for j, (ax, t) in enumerate(zip(axes, ("基本の形に戻っている拍", "投げる玉のない拍"))):
        for k, (c, m, ls) in st.items(): ax.plot([4, 5, 6, 7], [out["rules"][k][n][j] for n in "4567"], ls, marker=m, ms=7, color=c, lw=2, label=k)
        ax.set_xticks([4, 5, 6, 7]); ax.set_xlabel("高さの上限"); ax.set_ylim(0, 70); ax.set_title(t)
    axes[0].set_ylabel("拍の割合（%）"); axes[1].legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3940_how_to_choose.png", SRC.replace("、乱数の種 3940", "") + "。式の値。青が主な場、灰色は高さの選び方を変えた場")

    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); m = 40
    for t, c in ((4, GRAY), (5, BLUE), (7, ORANGE)):
        g = gaps[t]; ax.step(range(1, m + 1), [100 * (g <= k).mean() for k in range(1, m + 1)], where="post", color=c, lw=2, label=f"上限{t}（数えた値）")
        ax.plot(range(1, m + 1), 100 * back_curve(t, m), ".", ms=4, color=INK, label="式" if t == 7 else None, zorder=4)
    ax.axhline(90, color=INK, lw=0.8, ls=":"); ax.text(39.8, 86, "9割", ha="right", fontsize=9)
    ax.set_xlim(0, 40); ax.set_ylim(0, 104); ax.set_xlabel("基本の形を出てから戻るまでの拍"); ax.set_ylabel("その拍以内に戻った割合（%）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("上限7では、なかなか戻らない回が長く残る")
    save(fig, "a3940_beats_until_back.png", SRC + "。20万拍ずつ")


if __name__ == "__main__":
    main()
