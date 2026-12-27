"""3872：跳べる向きを3方向のうち1つだけ禁じたときの、残る駒の平均の増え（数え上げ）"""
import csv, json
import common
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3872）。15の穴の三角の盤、全部の局面を数え上げた値"
LINES = {"横": 0, "左下がりの線": 1, "右下がりの線": 2}
WAYS = ("右", "左", "左下", "右上", "右下", "左上")
COL = (BLUE, ORANGE, GREEN, PURPLE)
PLAYS, DRAWS = 20_000, 200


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


def main():
    out = {"field_check": checked()}; bd = triangle(); every = np.arange(1 << 15); p = pegs(every); end = p[:, None].astype(float); st = [bd.start(h) for h in STARTS.values()]; all15 = [bd.start(h) for h in range(15)]; same = np.array(SAME)
    mean = lambda b, r="even": table(b, end, r)[:, 0]; base = {r: mean(bd, r) for r in RULES}; b0 = base["even"]; ban = {n: triangle(ban=(d,)) for n, d in LINES.items()}
    # ---- 主な値：1本ずつ禁じる ----
    t = {n: mean(b) for n, b in ban.items()}; rise = np.array([t[n][st] - b0[st] for n in LINES]); a15 = np.array([t[n][all15] - b0[all15] for n in LINES])
    out["none"] = {"left": b0[st], "jumps": 14 - b0[st]}
    out["ban"] = {n: {"jumps_kinds": b.jumps, "left": t[n][st], "rise": t[n][st] - b0[st], "first_jumps": count_jumps(b, st), "solvable_starts_of_15": int((route_table(b)[all15, 1] > 0).sum())} for n, b in ban.items()}
    out["rise"] = {n: {"mean": rise[:, i].mean(), "min": rise[:, i].min(), "max": rise[:, i].max(), "left_mean": b0[st[i]] + rise[:, i].mean(), "jumps_mean": 14 - b0[st[i]] - rise[:, i].mean(), "times": 1 + rise[:, i].mean() / b0[st[i]]} for i, n in enumerate(STARTS)}
    out["all_45"] = {"min": a15.min(), "max": a15.max(), "mean": a15.mean(), "rising": int((a15 > 0).sum()), "same_kind_mean": {n: a15[:, same == h].mean() for n, h in STARTS.items()}}
    # いちばんうまく動かしたときの残り（どう続けても、これより少なくはできない）
    out["fewest"] = {"なし": [int(np.flatnonzero(route_table(bd)[s])[0]) for s in st], **{n: [int(np.flatnonzero(route_table(b)[s])[0]) for s in st] for n, b in ban.items()}}
    # ---- 選び方を変える ----
    out["rules"] = {}
    for r in RULES:
        z = np.array([mean(b, r)[st] - base[r][st] for b in ban.values()]); out["rules"][r] = {"base": base[r][st], "rise_by_line": z, "rise_mean": z.mean(0), "min": z.min(), "max": z.max()}
    # ---- 片道だけ・2本・でたらめに選んだ6組 ----
    z = np.array([mean(triangle(ban_way=(d,)))[st] - b0[st] for d in range(6)]); out["one_way"] = {**{WAYS[d]: z[d] for d in range(6)}, "min": z.min(), "max": z.max(), "mean_by_start": z.mean(0)}
    out["only_horizontal_left"] = mean(triangle(ban=(1, 2)))[st]
    pair = {tuple(sorted((int(a), int(c)))) for a, c in zip(bd.a, bd.c)}; pair = sorted(pair); rng = np.random.default_rng([3872, 100]); rows = []
    for _ in range(DRAWS):
        cut = {pair[i] for i in rng.choice(len(pair), 6, replace=False)}; b = triangle(); keep = np.array([tuple(sorted((int(a), int(c)))) not in cut for a, c in zip(b.a, b.c)])
        for q in ("a", "b", "c", "d", "need", "look"):
            setattr(b, q, getattr(b, q)[keep])
        b.jumps = int(keep.sum()); assert b.jumps == 24; rows.append(mean(b)[all15] - b0[all15])
    rows = np.array(rows); g = rows.mean(1); by = np.array([rows[:, same == h].mean(1) for h in STARTS.values()]).T
    out["random_six"] = {"draws": DRAWS, "rise_all_15": mean_band(g), "10_90": [q_inv(g, .1), q_inv(g, .9)], "min_max": [g.min(), g.max()], "by_start": {n: mean_band(by[:, i]) for i, n in enumerate(STARTS)}, "one_line_all_15": a15.mean(1), "draws_over_one_line_mean": int((g > a15.mean()).sum())}
    # ---- 遊んで照らす ----
    out["play_check"] = {n: {k: [*mean_band(x := pegs(play(b, np.full(PLAYS, b.start(h)), [3872, LINES[n], h]))), int((x == 1).sum())] for k, h in STARTS.items()} for n, b in ban.items()}
    out["play_check_inside"] = int(sum(v[1] <= t[n][bd.start(STARTS[k])] <= v[2] for n, d in out["play_check"].items() for k, v in d.items()))
    dump(out, "a3872_main.json")
    wcsv(RES / "ban_by_line.csv", [{"banned_line": n, "start": k, "left_without_ban": b0[s], "left": t[n][s], "rise": t[n][s] - b0[s], "first_jumps": int(count_jumps(ban[n], [s])[0])} for n in LINES for k, s in zip(STARTS, st)])
    wcsv(RES / "rules.csv", [{"rule": RULES[r], "start": k, "rise_mean": d["rise_mean"][i], "rise_min": d["rise_by_line"][:, i].min(), "rise_max": d["rise_by_line"][:, i].max()} for r, d in out["rules"].items() for i, k in enumerate(STARTS)])
    wcsv(DATA / "all_45.csv", [{"banned_line": n, "hole": h, "same_kind": next(k for k, v in STARTS.items() if v == SAME[h]), "rise": a15[i, h]} for i, n in enumerate(LINES) for h in range(15)])
    figures(out, bd, ban, rise, b0[st])


def figures(out, bd, ban, rise, base):
    # ---- 図1：盤と、始めにできる跳び方 ----
    at = lambda h: (bd.holes[h][1] - bd.holes[h][0] / 2, -bd.holes[h][0] * np.sqrt(3) / 2); fig, axs = plt.subplots(2, 4, figsize=(13, 6.6))
    for row, h in zip(axs, (0, 1)):
        for ax, (n, b) in zip(row, {"禁じない": bd, **{f"{k}を禁じる": v for k, v in ban.items()}}.items()):
            s = bd.start(h); draw_board(ax, bd, s, number=True, size=230); j = np.flatnonzero(can_jump(b, [s])[0])
            for i in j:
                ax.annotate("", at(int(b.c[i])), at(int(b.a[i])), arrowprops=dict(arrowstyle="-|>", color=COL[h], lw=2.6, shrinkA=7, shrinkB=7), zorder=2.5)
            v = base[h] if n == "禁じない" else out["ban"][n[:-4]]["left"][h]; ax.set_title(f"{n}\n始めの1手{len(j)}通り・残り{rh(v, 2):.2f}個", fontsize=10.5)
    fig.suptitle("始めにできる跳び方（上：角の穴0を空ける、下：角のとなりの穴1を空ける）", fontsize=13); fig.tight_layout(); save(fig, "a3872_first_jumps.png", SRC, y=0.0)
    # ---- 図2：主な値 ----
    fig, ax = plt.subplots(figsize=(9.5, 5)); x = np.arange(4); ax.bar(x, base, color=COL, width=.55, alpha=.45); ax.bar(x, rise.mean(0), bottom=base, color=COL, width=.55); mark = ("o", "^", "s")
    for i, n in enumerate(LINES):
        ax.plot(x + .35 + .07 * i, base + rise[i], mark[i], color=GRAY, mec=INK, mew=.6, ms=7, ls="", label=f"{n}を禁じた値")
    for i in x:
        ax.text(i, base[i] / 2, f"禁じない\n{rh(base[i], 2):.2f}個", ha="center", va="center", fontsize=10); ax.text(i, base[i] + rise[:, i].mean() / 2, f"＋{rh(rise[:, i].mean(), 2):.2f}個", ha="center", va="center", color="white", fontsize=11)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}（穴{h}）" for n, h in STARTS.items()]); ax.set_xlabel("始めの空き"); ax.set_ylabel("でたらめに動かして残る駒の平均（個）"); ax.set_ylim(0, 7.6); ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=10); ax.set_title("1方向を禁じた増え（濃い所は3つの線の平均）", fontsize=12); save(fig, "a3872_rise.png", SRC)
    # ---- 図3：選び方 ----
    n = list(out["rules"]); fig, axs = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True); y = np.arange(len(n))
    for i, (ax, k) in enumerate(zip(axs, STARTS)):
        for j, r in enumerate(n):
            z = out["rules"][r]["rise_by_line"][:, i]; ax.plot([z.min(), z.max()], [j, j], color=INK, lw=1); ax.plot(z, [j] * 3, "o", ms=5, color=GRAY); ax.plot(z.mean(), j, "D", ms=9, color=COL[i])
        ax.axvline(0, color=INK, lw=.8, ls=":"); ax.set_title(k, fontsize=12); ax.set_xlabel("残る駒の増え（個）")
    lo = min(d["min"] for d in out["rules"].values()); hi = max(d["max"] for d in out["rules"].values()); [a.set_xlim(lo - .25, hi + .3) for a in axs]
    axs[0].set_yticks(y); axs[0].set_yticklabels([RULES[r].replace("手の多い手（", "手の多い手\n（") for r in n], fontsize=9); axs[0].invert_yaxis(); fig.tight_layout(); fig.legend(handles=[plt.Line2D([], [], marker="o", ls="-", color=INK, mfc=GRAY, mec=GRAY, ms=5, label="線ごとの値（3つ）"), plt.Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=8, label="3つの線の平均（色は始めの空き）")], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.55, .98), fontsize=10); save(fig, "a3872_rules.png", SRC)


if __name__ == "__main__":
    main()
