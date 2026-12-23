"""3244 16枚のうち1枚だけが逆の向きを指していると、16枚で縮んだ歩数の何割が消えるのか？（案内板の置き場所）

共通の場（場の種3237）の、でたらめな置き方の先頭4,000通りに16枚を置き、1枚ずつ逆にして全部解く。
逆の板の角では、95%が遠ざかる向きへ（2つあれば半々）、残り5%はどの向きもでたらめに進む。
入口 (0,0) の板は、遠ざかる向きがないので逆にしない。
"""
import itertools
import json
import numpy as np
from common import (make_field, make_net, know_with, turn, mean_steps, walk, busy_order, mean_band, ratio_boot, q_inv, round_half_up,
                    rounded, field_check, FIELD_EXPECTED, FIELD_SEED, BOARD, KNOW, START, RES, DATA, save, plt, BLUE, ORANGE, INK, GREEN, PURPLE)

SRC = "出典：作成者が置いた架空のデータ（記事3244。乱数の種 3237）"
NONE = np.empty((1, 0), int)
NET = make_net()


def st(net, corners, board=BOARD, base=KNOW, wrong=None):
    """入口 (0,0) から目的の所までの歩数の平均［置き方］。式で解く"""
    return mean_steps(net, turn(net, know_with(corners, board, base), wrong))[:, START]


def orders(seed, n):
    """でたらめな置き方の角の順（共通の場と同じ引き方の、先頭の n 通り）"""
    return np.random.default_rng([seed, 0]).random((n, 63)).argsort(1)


def ties(net, frm, m):
    """角 frm に近い所から m か所を取る選び方の全部（目的の所を除く。最後の歩数の角は一部だけ選ぶ）"""
    d = abs(np.arange(64) % 8 - frm % 8) + abs(np.arange(64) // 8 - frm // 8)
    c = np.array([k for k in range(64) if k != net["goal"]]); d = d[c]; line = np.sort(d)[m - 1]; a = c[d < line].tolist()
    return np.array([a + list(t) for t in itertools.combinations(c[d == line].tolist(), m - len(a))])


def spread(v):
    """置き方ごとの違い：10%点・真ん中・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


E0 = float(st(NET, NONE)[0])


def flip(corners, board=BOARD):
    """1枚ずつ逆にしたときの歩数［置き方×枚数］。入口の板は値なし"""
    n, m = corners.shape; k = know_with(corners, board); out = np.full((n, m), np.nan)
    for j in range(m):
        w = np.zeros((n, 64), bool); w[np.arange(n), corners[:, j]] = True
        out[:, j] = np.where(corners[:, j] == START, np.nan, mean_steps(NET, turn(NET, k, w))[:, START])
    return out


def lost(corners, board=BOARD):
    """縮んだ歩数・1枚を逆にして増えた歩数の平均（置き方ごと）と、逆にしたときの歩数の表"""
    e = st(NET, corners, board); f = flip(corners, board); return E0 - e, np.nanmean(f, 1) - e, f, e


def row(name, corners, board=BOARD):
    g, a, f, e = lost(corners, board); r = {"case": name, "places": len(g), "cut": float(g.mean()), "lost": float(a.mean()), "lost_pct": float(100 * a.mean() / g.mean())}
    r["lost_pct_low"], r["lost_pct_high"] = [100 * v for v in ratio_boot(a, g)[1:]] if len(g) > 200 else [r["lost_pct"]] * 2
    r["worse_than_none_pct"] = float(100 * (f > E0)[~np.isnan(f)].mean()); return r


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    c = orders(FIELD_SEED, 4000)[:, :16]; g, a, f, e = lost(c); d = f - e[:, None]; ok = ~np.isnan(d); flat = d[ok]; worst = np.nanmax(f, 1)
    out["main"] = {"places": len(c), "steps_none": E0, "steps_board": mean_band(e), "steps_flipped": mean_band(np.nanmean(f, 1)), "cut": mean_band(g), "lost": mean_band(a),
                   "lost_pct": [100 * v for v in ratio_boot(a, g)], "flips": int(ok.sum()), "added_q10_q50_q90": spread(flat), "added_min": float(flat.min()), "added_max": float(flat.max()),
                   "worse_than_none_pct": float(100 * (f > E0)[ok].mean()), "worst_board_added": mean_band(worst - e), "worst_board_times_cut": float((worst - e).mean() / g.mean()),
                   "worst_board_worse_than_none_pct": float(100 * (worst > E0).mean())}
    rem = np.array([st(NET, np.delete(c[:2000], j, 1)) for j in range(16)]).T - e[:2000, None]
    out["remove_one"] = {"places": 2000, "added": mean_band(rem.mean(1)), "flip_added": float(np.nanmean(d[:2000])), "flip_over_remove": float(np.nanmean(d[:2000]) / rem.mean())}
    by = [{"corner": k, "across": k % 8, "down": k // 8, "flips": int((c == k).sum()), "added": float(d[c == k].mean())} for k in range(1, 63)]
    out["by_corner"] = by; wcsv(DATA / "by_corner.csv", by)
    out["remake"] = []
    for k in range(1, 6):
        s = FIELD_SEED * 100 + k; q = lost(orders(s, 2000)[:, :16]); out["remake"].append({"seed": s, "cut": float(q[0].mean()), "lost": float(q[1].mean()), "lost_pct": float(100 * q[1].mean() / q[0].mean())})
    # ---- 枚数・板のある角の割合・置き方を変える ----
    few = orders(FIELD_SEED, 1000); top = busy_order(make_field(places=2)["seen"][0])[:, :16]
    rows = [row(f"{m}枚", few[:, :m]) for m in (8, 16, 32)] + [row(f"板のある角の割合{p}%", few[:, :16], p / 100) for p in (80, 99)]
    rows += [row("人の多い角に16枚", top), row("目的の所の手前に16枚", ties(NET, 63, 16)), row("入口の近くに16枚", ties(NET, 0, 16))]
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    # ---- 人を歩かせた値との照らし合わせ：1人ずつ、置き方と逆の1枚を割り当てる ----
    n = 20000; who = np.arange(n) % len(c); u = np.random.default_rng([3244, 0]).random((n, 16)); u[c[who] == START] = -1; j = u.argmax(1)
    w = np.zeros((n, 64), bool); w[np.arange(n), c[who, j]] = True
    x, _ = walk(NET, turn(NET, know_with(c[who]), w), n, np.random.default_rng([3244, 1])); out["walk_check"] = {"people": n, "walk_mean": mean_band(x), "solved_mean": float(f[who, j].mean())}
    with open(RES / "a3244_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)

    # ---- 図1：枚数ごとの、縮んだ歩数と消えた歩数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); M = out["main"]; use = [rows[0], {"case": "16枚", "cut": M["cut"][0], "lost": M["lost"][0], "lost_pct": M["lost_pct"][0]}, rows[2]]
    for i, r in enumerate(use):
        ax.bar(i - .2, r["cut"], width=.38, color=BLUE, edgecolor=BLUE, label="板で縮んだ歩数" if i == 0 else None)
        ax.bar(i + .2, r["lost"], width=.38, color="white", edgecolor=BLUE, lw=1.6, label="1枚が逆で消えた歩数" if i == 0 else None)
        ax.text(i - .2, r["cut"] + .07, lab(r["cut"]), ha="center", fontsize=10.5); ax.text(i + .2, r["lost"] + .07, f"{lab(r['lost'])}\n（{lab(r['lost_pct'], 1)}%）", ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([r["case"] for r in use]); ax.set_xlabel("でたらめに置く板の枚数（そのうち1枚が逆）"); ax.set_ylabel("歩数（平均）"); ax.set_ylim(0, 5.7)
    ax.legend(frameon=False, loc="upper left"); ax.set_title("8枚では縮んだ分が全部消えて、板なしより遅い")
    save(fig, "a3244_cut_and_lost.png", SRC + "。16枚は4,000通り、8枚・32枚は1,000通りの平均。（ ）は縮んだ歩数に対する割合")

    # ---- 図2：どの角の板が逆か ----
    v = np.full(64, np.nan); v[1:63] = [r["added"] for r in by]; v = v.reshape(8, 8); fig, ax = plt.subplots(figsize=(7.2, 6.4)); hi = np.nanmax(v)
    for y in range(8):
        for x_ in range(8):
            t = v[y, x_]; dark = 0 if np.isnan(t) else .8 * t / hi
            ax.add_patch(plt.Rectangle((x_ - .5, y - .5), 1, 1, fc=str(1 - dark), ec=INK, lw=.6))
            s = "入口" if (x_, y) == (0, 0) else "目的\nの所" if (x_, y) == (7, 7) else lab(t); ax.text(x_, y, s, ha="center", va="center", fontsize=10.5, color="white" if dark > .5 else INK)
    ax.set_xlim(-.55, 7.55); ax.set_ylim(-.55, 7.55); ax.set_aspect("equal"); ax.set_xticks(range(8)); ax.set_yticks(range(8)); ax.set_xlabel("横"); ax.set_ylabel("縦")
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f"逆の板がその角にあると増える歩数（16枚で縮むのは平均{lab(M['cut'][0])}歩）", fontsize=12)
    save(fig, "a3244_by_corner.png", SRC + "。濃いほど大きく増える。ほかの15枚の置き方で平均した値", y=0.02)

    # ---- 図3：増えた歩数の散らばり ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); ax.hist(flat, bins=np.arange(0, 7.01, .25), color="white", edgecolor=BLUE, lw=1.3, label="でたらめに置いた16枚のうちの1枚を逆にした場合")
    for q, nm, ha, dx in ((M["lost"][0], "平均", "left", .06), (M["cut"][0], "16枚で縮んだ歩数", "left", .06)):
        ax.set_ylim(0, 12000); ax.axvline(q, color=INK, lw=1.2, ls=":")
        ax.text(q + dx, ax.get_ylim()[1] * .98, f"{nm}\n{lab(q)}歩", va="top", ha=ha, fontsize=10)
    ax.set_xlabel("1枚を逆にして増えた歩数"); ax.set_ylabel(f"場合の数（{M['flips']:,}のうち）"); ax.set_xlim(0, 7); ax.legend(frameon=False, fontsize=9.5, loc="center right")
    ax.set_title("どの1枚が逆かで、増える歩数は大きく違う")
    save(fig, "a3244_added_spread.png", SRC + "。4,000通りの置き方で1枚ずつ逆にした")


if __name__ == "__main__":
    main()
