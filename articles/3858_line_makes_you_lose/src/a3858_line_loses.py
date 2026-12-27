"""3858 3つ並べた人が負ける決まりにすると、でたらめどうしで先の人の勝つ割合は何%になり、
守れる手がただ1つの盤の割合は、ふつうの決まりより多いのか？（三つ並べの遊び）

全部の盤と全部の道を数え上げる。乱数は、確かめの200,000回だけに使う。
守れる手＝置いても、2人とも最後まで読んだときの結果が悪くならない手。
"""
import csv
import json
from common import *

NO = 3858
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
RULE = ["ふつうの決まり", "並べたら負け"]
COL = [GREEN, PURPLE]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def neat(v):
    """入れ子の値を小数4桁にそろえる（文字はそのまま）"""
    if isinstance(v, dict):
        return {k: neat(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [neat(x) for x in v]
    return v if v is None or isinstance(v, str) else rounded(v)


def safe_table(g, upto):
    """手数ごとに、途中の盤の守れる手の数・置けるマスの数・その盤の番号"""
    out = []
    for t in range(upto):
        m = g.going(t)
        out.append((g.keep_best(t)[m].sum(1), g.free(t)[m].sum(1), g.codes[t][m]))
    return out


def shape_no(code):
    """回す・裏返すで重なる3×3の盤に、同じ名前を付ける"""
    D = (code // 3 ** np.arange(9) % 3).reshape(3, 3)
    return min(tuple(np.rot90(D[::s], r).ravel()) for s in (1, -1) for r in range(4))


def slow_best(misere):
    """別の作り：1マスずつの組をたどり、盤ごとの守れる手の数を出す"""
    from functools import lru_cache
    L = make_lines(3, 3, 3)

    @lru_cache(None)
    def value(b, p):
        """次に置く人から見た最善（1＝勝ち、0＝引き分け、-1＝負け）と、マスごとの値"""
        v = []
        for i in range(9):
            if b[i]:
                continue
            c = b[:i] + (p,) + b[i + 1:]
            if any(all(c[j] == p for j in l) for l in L):
                v.append(-1 if misere else 1)
            else:
                v.append(0 if 0 not in c else -value(c, 3 - p)[0])
        return max(v), tuple(v)

    n = only = same = 0; todo, seen = [((0,) * 9, 1)], {(0,) * 9}
    while todo:
        b, p = todo.pop(); best, v = value(b, p)
        if len(v) >= 2:
            n += 1; only += v.count(best) == 1; same += v.count(best) == len(v)
        for i in range(9):
            if b[i] == 0:
                c = b[:i] + (p,) + b[i + 1:]
                if c not in seen and 0 in c and not any(all(c[j] == p for j in l) for l in L):
                    seen.add(c); todo.append((c, 3 - p))
    return [n, only, same]


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    G = [Game(), Game(misere=True)]
    assert all((a == b).all() for a, b in zip(G[0].codes, G[1].codes))
    # ---- 勝ち負け ----
    res = []
    for how, name in (("random", "でたらめどうし"), ("best", "2人とも最後まで読む")):
        for r, g in zip(RULE, G):
            c = 100 * g.chances(how, how)[0]; res.append({"rule": r, "players": name, "first_pct": c[0], "second_pct": c[1], "draw_pct": c[2]})
    for a, b, name in (("avoid", "avoid", "2人とも並ぶ手をさける"), ("avoid", "random", "先の人だけ並ぶ手をさける"), ("random", "avoid", "後の人だけ並ぶ手をさける"),
                       ("random", "best", "先はでたらめ、後は最後まで読む"), ("best", "random", "先は最後まで読む、後はでたらめ")):
        c = 100 * G[1].chances(a, b)[0]; res.append({"rule": RULE[1], "players": name, "first_pct": c[0], "second_pct": c[1], "draw_pct": c[2]})
    out["results"] = neat(res)
    # ---- 守れる手がただ1つの盤 ----
    T = [safe_table(g, 8) for g in G]
    by = []
    flow = [G[0].flow()[0], G[1].flow()[0]]
    for t in range(8):
        row = {"moves": t, "boards": len(T[0][t][0]), "play_weight_pct": 0.0}
        for key, x in zip(("ordinary", "line_loses"), T):
            k, f, _ = x[t]
            row |= {f"only_one_{key}": int((k == 1).sum()), f"only_one_pct_{key}": 100 * float((k == 1).mean()), f"any_place_same_{key}": int((k == f).sum())}
        by.append(row)
    went = np.array([flow[0][T[0][t][2]].sum() for t in range(8)])       # その手数まで終わらずに続いた回の割合
    for t in range(8):
        by[t]["still_going_pct"] = 100 * went[t]; by[t]["play_weight_pct"] = 100 * went[t] / went.sum()
    w = []

    def add(name, values, note):
        w.append({"how_to_divide": name, "ordinary_pct": values[0], "line_loses_pct": values[1], "difference": values[1] - values[0], "note": note})
    n = sum(r["boards"] for r in by); P = [np.array([r[f"only_one_pct_{k}"] for r in by]) for k in ("ordinary", "line_loses")]
    add("盤を同じ重みで割る", [100 * sum(r[f"only_one_{k}"] for r in by) / n for k in ("ordinary", "line_loses")], f"{n:,}盤")
    add("でたらめどうしの出やすさで重みを付ける", [float((p * went).sum() / went.sum()) for p in P], "手数ごとの割合を、その手数まで続いた回で重み付け")
    add("手数ごとの割合を、そのまま平均する", [float(p.mean()) for p in P], "0〜7手のあとの8つ")
    b = np.array([r["boards"] for r in by], float)
    keep = np.array([t not in (0, 2) for t in range(8)])
    add("出やすさの重み、始めの盤と2手のあとを除く", [float((p * went)[keep].sum() / went[keep].sum()) for p in P], "1・3〜7手のあと")
    add("同じ重み、始めの盤と2手のあとを除く", [float((p * b)[keep].sum() / b[keep].sum()) for p in P], "1・3〜7手のあと")
    add("どこに置いても結果が同じ盤を除く", [100 * sum((k == 1).sum() for k, f, _ in x) / sum((k < f).sum() for k, f, _ in x) for x in T], "分母は決まりごとに違う")
    shapes = []
    for x in T:
        d = {}
        for k, f, code in x:
            for a, c in zip(k, code):
                d[shape_no(c)] = a == 1
        shapes.append(d)
    add("回す・裏返すで重なる盤を1つにまとめる", [100 * float(np.mean(list(d.values()))) for d in shapes], f"{len(shapes[0]):,}種類")
    B = [Game(3, 4, 3), Game(3, 4, 3, misere=True)]; X = [safe_table(g, 11) for g in B]
    add("3×4の盤で、盤を同じ重みで割る", [100 * sum((k == 1).sum() for k, f, _ in x) / sum(len(k) for k, f, _ in x) for x in X], f"{sum(len(k) for k, f, _ in X[0]):,}盤")
    fw = [B[0].flow()[0]] * 2
    add("3×4の盤で、出やすさで重みを付ける", [100 * sum((fw[0][c] * (k == 1)).sum() for k, f, c in x) / sum(fw[0][c].sum() for k, f, c in x) for x in X], "0〜10手のあと")
    out["only_one"] = neat(w); by = neat(by); out["by_move"] = by
    out["any_place_same_pct"] = neat([100 * sum(r[f"any_place_same_{k}"] for r in by) / n for k in ("ordinary", "line_loses")])
    out["best_result"] = {RULE[i]: {"始めの盤": int(g.best()[0]), "真ん中から": int(g.best()[put(4)]), "角から": int(g.best()[put(0)]), "辺から": int(g.best()[put(1)]),
                                  "3×4の盤": int(B[i].best()[0])} for i, g in enumerate(G)}
    out["both_rules"] = {"only_in_ordinary": 0, "only_in_line_loses": 0, "in_both": 0}
    for a, b2 in zip(*T):
        o, l = a[0] == 1, b2[0] == 1
        out["both_rules"]["only_in_ordinary"] += int((o & ~l).sum()); out["both_rules"]["only_in_line_loses"] += int((~o & l).sum()); out["both_rules"]["in_both"] += int((o & l).sum())
    fast = [[n, sum(r[f"only_one_{k}"] for r in by), sum(r[f"any_place_same_{k}"] for r in by)] for k in ("ordinary", "line_loses")]
    slow = [slow_best(False), slow_best(True)]
    out["other_way"] = {"boards_only_one_any_place": fast, "other": slow, "all_equal": fast == slow}
    r, length, _ = G[1].run("random", "random", 200_000, np.random.default_rng([NO, 1]))
    p = [float((r == j).mean()) for j in range(3)]
    out["played"] = neat({"games": 200_000, "first_second_draw_pct": [100 * v for v in p], "band_low_pct": [100 * share_band(v, 200_000)[0] for v in p], "band_high_pct": [100 * share_band(v, 200_000)[1] for v in p]})
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=0))
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "only_one_ways.csv", out["only_one"]); write_csv(RES / "results.csv", out["results"]); write_csv(DATA / "by_move.csv", by)

    # ---- 図1：割り方で大小が入れかわる ----
    fig, ax = plt.subplots(figsize=(9.5, 4.6)); pick = [0, 1, 2, 5, 6]; x = np.arange(len(pick))
    lab = ["盤を同じ重みで\n割る", "でたらめどうしの\n出やすさで重み", "手数ごとの割合を\nそのまま平均", "どこでも同じ盤を\n除いて割る", "重なる盤を\nまとめて割る"]
    for j, key in enumerate(("ordinary_pct", "line_loses_pct")):
        v = [out["only_one"][i][key] for i in pick]
        ax.bar(x + (j - .5) * .38, v, .38, color=COL[j], label=RULE[j])
        for a, y in zip(x, v):
            ax.text(a + (j - .5) * .38, y + 1, f"{round_half_up(y, 1)}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 84); ax.set_ylabel("守れる手がただ1つの盤の割合（%）"); ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("守れる手がただ1つの盤の割合：割り方で大小が入れかわる")
    save(fig, f"a{NO}_ways_to_divide.png", SRC + "。空きが2か所以上の途中の盤", y=-0.04)
    # ---- 図2：手数ごと ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1.1]}); x = np.arange(8); ax = axes[0]
    for j, key in enumerate(("ordinary", "line_loses")):
        v = [q[f"only_one_pct_{key}"] for q in by]; ax.bar(x + (j - .5) * .38, v, .38, color=COL[j], label=RULE[j])
        for a, y in zip(x, v):
            ax.text(a + (j - .5) * .38, y + 1.5, f"{round_half_up(y, 1)}", ha="center", fontsize=9)
    ax.set_ylim(0, 112); ax.set_ylabel("ただ1つの盤の割合\n（%、その手数の盤で割る）", linespacing=1.5); ax.legend(frameon=False, ncol=2, loc="upper center"); ax.set_title("始めの盤と2手のあとだけ、並べたら負けの決まりのほうが多い")
    ax = axes[1]; s1 = [100 * q["boards"] / n for q in by]; s2 = [q["play_weight_pct"] for q in by]
    ax.plot(x, s1, "-o", color=INK, label="盤を同じ重みで割るとき"); ax.plot(x, s2, "--s", color=INK, mfc="white", label="出やすさで重みを付けるとき")
    ax.set_ylabel("その手数にかかる\n重み（%）", linespacing=1.5); ax.set_ylim(0, 40); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_xticks(x); ax.set_xticklabels(["始めの盤"] + [f"{t}手のあと" for t in range(1, 8)], fontsize=9.5)
    save(fig, f"a{NO}_by_move.png", SRC)
    # ---- 図3：勝ち負け ----
    show = [(0, "ふつうの決まり\nでたらめどうし"), (1, "並べたら負け\nでたらめどうし"), (4, "並べたら負け\n2人とも並ぶ手をさける"), (5, "並べたら負け\n先の人だけさける"), (6, "並べたら負け\n後の人だけさける")]
    fig, ax = plt.subplots(figsize=(9.5, 4.2)); base = np.zeros(len(show))
    for key, col, lab in (("first_pct", BLUE, "先の人の勝ち"), ("second_pct", ORANGE, "後の人の勝ち"), ("draw_pct", GRAY, "引き分け")):
        v = np.array([out["results"][i][key] for i, _ in show]); ax.barh(range(len(show)), v, left=base, color=col, label=lab, height=.62)
        for i in range(len(show)):
            ax.text(base[i] + v[i] / 2, i, f"{round_half_up(v[i], 1)}", ha="center", va="center", color=INK if col == GRAY else "white", fontsize=10)
        base += v
    ax.set_yticks(range(len(show))); ax.set_yticklabels([s for _, s in show], fontsize=9.5); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("割合（%、遊んだ回で割る）")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -0.33)); ax.set_title("でたらめどうしなら、先の人と後の人の割合がちょうど入れかわる（式どおり）")
    save(fig, f"a{NO}_results.png", SRC + "。全部の道の割合を足した値", y=-0.15)


if __name__ == "__main__":
    main()
