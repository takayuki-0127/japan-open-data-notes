"""3905 2枚の板が並んで正方形になっている所は、6×6と6×8の敷き方で平均何か所ずつあり、少ない敷き方では何か所まで減るのか？（板の敷き詰め方）

全部の敷き方を並べ、同じ向きの2枚が長い辺どうしで並んで2×2になる所を数える。
順に置いて埋まった枠は、敷き方の1つずつができる確率を重みにして正確に出す。
4枚の角が集まる所・ふちに付いた板との式のつながりも、全部の敷き方で確かめる。
"""
import csv, json
from common import *

R4 = lambda x: round_half_up(x, 4)


def gen(*a):
    return np.random.default_rng(list(a))


def wmean(x, W=None):
    return float(np.average(np.asarray(x, float), weights=W))


def band(x):
    m, a, b = mean_band(x)
    return {"mean": R4(m), "low95": R4(a), "high95": R4(b), "n": len(x)}


def filled(K):
    return K[left_over(K) == 0]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        w.writerows([r.values() for r in rows])


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

NO, SRC = 3905, "出典：作成者が置いた架空のデータ（記事3905）。"
FRAMES = ((4, 4), (4, 6), (5, 6), (6, 6), (6, 7), (6, 8))


def edge_boards(K):
    """長い辺が枠のふちに付いている板の数"""
    return (K[:, [0, -1]] == LEFT).sum((1, 2)) + (K[:, :, [0, -1]] == TOP).sum((1, 2))


def wq(x, W, q):
    """重みの付いた分位点（小さい順に重みを足し、初めて q 以上になる値）"""
    c = np.bincount(x, weights=W); return int(np.nonzero(np.cumsum(c) / c.sum() >= q - 1e-12)[0][0])


def in_square(k):
    """正方形に入っている板（左上のマス）"""
    s = set(); h, w = k.shape
    for y in range(h):
        for x in range(w):
            if y + 1 < h and k[y, x] == LEFT and k[y + 1, x] == LEFT:
                s |= {(y, x), (y + 1, x)}
            if x + 1 < w and k[y, x] == TOP and k[y, x + 1] == TOP:
                s |= {(y, x), (y, x + 1)}
    return s


def main():
    out = {"field_check": checked(), "main": {}, "link": {}, "flat_share": {}, "random_filled": {}, "order_really_placed_6x6": {}, "picked_8x8": {}}
    dist, frames, keep = [], [], {}
    for h, w in FRAMES:
        A = all_ways(h, w); W = order_weight(A); x, y = pairs(A), pairs_apart(A); f, e = four_corners(A), edge_boards(A); nm = f"{h}x{w}"
        c = np.bincount(x); ow = np.bincount(x, weights=W) / W.sum() * 100
        link = bool((x == f + h + w - 1 - e).all())
        side = along_edge(A) * (2 * (h - 2) + 2 * (w - 2))
        assert link and np.allclose(2 * e, side + 4)
        out["main"][nm] = {
            "ways": len(A), "mean_all": R4(x.mean()), "mean_order": R4(wmean(x, W)), "mean_order_flat30": R4(wmean(x, order_weight(A, .3))), "mean_order_flat70": R4(wmean(x, order_weight(A, .7))),
            "min": int(x.min()), "ways_at_min": int(c[x.min()]), "ways_at_2": int(c[2]), "max": int(x.max()), "ways_at_max": int(c[-1]), "q10": int(q_inv(x, .1)), "q90": int(q_inv(x, .9)),
            "three_or_less_pct_all": R4((x <= 3).mean() * 100), "three_or_less_pct_order": R4(wmean(x <= 3, W) * 100), "min_pct_all": R4((x == x.min()).mean() * 100), "min_pct_order": R4(wmean(x == x.min(), W) * 100),
            "q10_order": wq(x, W, .1), "q90_order": wq(x, W, .9),
            "apart_mean_all": R4(y.mean()), "apart_mean_order": R4(wmean(y, W)), "apart_min": int(y.min()), "apart_max": int(y.max()),
            "spots": (h - 1) * (w - 1), "share_of_spots_pct_all": R4(x.mean() / (h - 1) / (w - 1) * 100)}
        out["link"][nm] = {"holds_for_all_ways": link, "rows_plus_cols_minus_1": h + w - 1, "squares_all": R4(x.mean()), "corners_all": R4(f.mean()), "edge_boards_all": R4(e.mean()),
                           "squares_order": R4(wmean(x, W)), "corners_order": R4(wmean(f, W)), "edge_boards_order": R4(wmean(e, W)),
                           "drop_squares": R4(x.mean() - wmean(x, W)), "drop_corners": R4(f.mean() - wmean(f, W)), "rise_edge_boards": R4(wmean(e, W) - e.mean()),
                           "no_corner_same_as_one_square": bool(((f == 0) == (x == 1)).all())}
        frames.append({"frame": nm, **{k: v for k, v in out["main"][nm].items()}})
        dist += [{"frame": nm, "squares": k, "ways": int(c[k]), "all_pct": R4(c[k] / len(A) * 100), "order_pct": R4(ow[k])} for k in range(len(c))]
        if nm in ("6x6", "6x8"):
            out["flat_share"][nm] = {str(i): R4(wmean(x, order_weight(A, i / 10))) for i in range(1, 10)}      # 順に置くとき、横を選ぶ割合（割）ごとの平均
            keep[nm] = (A[x == x.min()], c / len(A) * 100, ow); g = filled(at_random(h, w, 200000, gen(NO, h, w, 2)))
            out["random_filled"][nm] = {"runs": 200000, **band(pairs(g))}
            if nm == "6x6":
                k1001 = A[1000]; n1001 = (int(x[1000]), int(y[1000]))
    out["way_1001"] = {"squares": n1001[0], "squares_apart": n1001[1]}
    v = [band(pairs(filled(in_order(6, 6, 20000, gen(s, 6, 6, 1))))) for s in [NO] + [NO * 100 + i for i in range(1, 6)]]
    out["order_really_placed_6x6"] = {"runs": 20000, "main": v[0], "remake": v[1:], "remake_min": min(q["mean"] for q in v[1:]), "remake_max": max(q["mean"] for q in v[1:])}
    a, b = pick_ways(8, 8, 20000, gen(NO, 8, 8, 0)), filled(in_order(8, 8, 20000, gen(NO, 8, 8, 1)))
    out["picked_8x8"] = {"all_picked": band(pairs(a)), "order_placed": band(pairs(b)), "all_picked_min": int(pairs(a).min())}
    dump(out, "a3905_main.json"); write_csv(RES / "frames.csv", frames); write_csv(DATA / "squares_dist.csv", dist)
    write_csv(RES / "flat_share.csv", [{"flat_share_tenths": i, **{nm: v[str(i)] for nm, v in out["flat_share"].items()}} for i in range(1, 10)])

    # 図1：いちばん少ない敷き方
    pics = [(k, "6×6：1か所だけ") for k in keep["6x6"][0]] + [(keep["6x8"][0][0], "6×8：1か所だけ"), (k1001, f"6×6の1,001通り目：{n1001[0]}か所\n（同じ板を2回使わないと{n1001[1]}か所）")]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), gridspec_kw={"width_ratios": [6, 6, 8, 6]})
    for q, (k, t) in zip(ax, pics):
        draw_ways(q, k, in_square(k)); q.set_title(t, fontsize=11)
    fig.suptitle("正方形になっている所がいちばん少ない敷き方（左の3つ）と、比べるための例（右端）", y=1.12)
    save(fig, "a3905_examples.png", SRC + "紫の縁＝正方形に入っている板。右端は、全部の敷き方を並べた順の1,001通り目", y=.04)
    # 図2：分かれ方
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for q, nm in zip(ax, ("6x6", "6x8")):
        _, p, o = keep[nm]; r = np.arange(len(p)); m = out["main"][nm]
        q.bar(r - .2, p, .4, color=BLUE, label=f"全部の敷き方（平均{m['mean_all']}か所）"); q.bar(r + .2, o, .4, color=ORANGE, label=f"順に置いて埋まった枠（平均{m['mean_order']}か所）")
        q.set_xticks(r[1:] if nm == "6x6" else r[1::2]); q.set_xlim(.3, len(p) - .3); q.set_xlabel("正方形になっている所の数（か所）"); q.set_ylabel("割合（%）"); q.set_title(nm.replace("x", "×")); q.set_ylim(0, 27); q.legend(fontsize=9, loc="upper right", frameon=False)
    save(fig, "a3905_dist.png", SRC + "全部の敷き方は同じ重み。順に置いた枠は、横か縦かを半々で選んだときにできる確率の重み")
    # 図3：数え方と置き方
    fig, ax = plt.subplots(figsize=(12.5, 4.6)); lab = ["全部の\n敷き方", "でたらめに\n置いて埋まった", "順に置いて\n埋まった（半々）", "順：横を1割", "順：横を3割", "順：横を7割", "順：横を9割", "全部の敷き方\n（同じ板を2回\n使わない数え方）"]
    for j, nm in enumerate(("6x6", "6x8")):
        m = out["main"][nm]; v = [m["mean_all"], out["random_filled"][nm]["mean"], m["mean_order"], *[out["flat_share"][nm][i] for i in "1379"], m["apart_mean_all"]]
        r = np.arange(8) + (j - .5) * .42; q = ax.bar(r, v, .38, color=[BLUE, GREEN, ORANGE, GRAY, GRAY, GRAY, GRAY, BLUE], edgecolor=INK, linewidth=.6)
        for z, t in zip(q, v):
            ax.text(z.get_x() + .19, t + .15, f"{nm.replace('x', '×')}\n{t:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(8)); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, 18); ax.set_ylabel("正方形になっている所（平均、か所）"); ax.set_title("置き方と数え方で変わる、正方形になっている所の平均")
    save(fig, "a3905_by_rule.png", SRC + "各組の左の棒が6×6、右の棒が6×8", y=-.04)


if __name__ == "__main__":
    main()
