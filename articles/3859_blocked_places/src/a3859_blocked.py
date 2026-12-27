"""3859 始めに盤の1か所をふさぐと、先の人の勝ち・後の人の勝ち・引き分けは、ふさぐ所が真ん中・角・辺で何%ずつになり、
2か所ふさぐとどう変わるのか？（三つ並べの遊び）

ふさぎ方の全部の通りについて、全部の道の割合を足す。乱数は、確かめの200,000回だけに使う。
"""
import csv
import json
from itertools import combinations
from common import *

NO = 3859
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
HOW = [("でたらめどうし", "random"), ("勝てる手だけ見る2人", "win"), ("止める手だけ見る2人", "block"), ("見落とさない2人", "both"), ("2人とも最後まで読む", "best")]
KIND = {4: "真ん中", 0: "角", 2: "角", 6: "角", 8: "角", 1: "辺", 3: "辺", 5: "辺", 7: "辺"}


def neat(v):
    """入れ子の値を小数4桁にそろえる（文字はそのまま）"""
    if isinstance(v, dict):
        return {k: neat(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [neat(x) for x in v]
    return v if v is None or isinstance(v, str) else rounded(v)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def same_shape(b):
    """回す・裏返すで重なるふさぎ方に、同じ名前（いちばん若い番号の組）を付ける"""
    M = np.arange(9).reshape(3, 3)
    return min(tuple(sorted(int(np.rot90(M[::s], r).ravel()[i]) for i in b)) for s in (1, -1) for r in range(4))


def pair_name(b):
    if len(b) == 1:
        return KIND[b[0]]
    k = sorted((KIND[i] for i in b), key=["真ん中", "角", "辺"].index); (y, x), (v, u) = divmod(b[0], 3), divmod(b[1], 3); far = abs(y - v) + abs(x - u)
    if "真ん中" in k:
        return f"真ん中と{k[1]}"
    if k == ["角", "角"]:
        return "向かい合う角2つ" if far == 4 else "同じ辺の角2つ"
    if k == ["辺", "辺"]:
        return "向かい合う辺2つ" if (y, x)[0] == (v, u)[0] or x == u else "となりあう辺2つ"
    return "角と、となりの辺" if far == 1 else "角と、はなれた辺"


def slow(b):
    """別の作り：1マスずつの組をたどり、でたらめどうしの割合を分数で出す"""
    from fractions import Fraction
    from functools import lru_cache
    L = [l for l in make_lines(3, 3, 3) if not set(l) & set(b)]

    @lru_cache(None)
    def go(c, p):
        free = [i for i in range(9) if c[i] == 0]
        if not free:
            return Fraction(0), Fraction(0), Fraction(1)
        s = [Fraction(0)] * 3
        for i in free:
            d = c[:i] + (p,) + c[i + 1:]
            r = [Fraction(j == p - 1) for j in range(3)] if any(all(d[j] == p for j in l) for l in L) else go(d, 3 - p)
            s = [x + y for x, y in zip(s, r)]
        return tuple(x / len(free) for x in s)
    return go(tuple(3 if i in b else 0 for i in range(9)), 1)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    every = {n: list(combinations(range(9), n)) for n in range(4)}
    games = {b: Game(blocked=b) for n in every for b in every[n]}
    val = {(b, how): 100 * g.chances(how, how)[0] for b, g in games.items() for _, how in HOW}
    # ---- 1か所と、平均 ----
    rows = []
    for name, how in HOW:
        for lab, bs in [("ふさがない", [()]), ("真ん中", [(4,)]), ("角", [(0,)]), ("辺", [(1,)]), ("1か所の平均", every[1]), ("2か所の平均", every[2]), ("3か所の平均", every[3])]:
            v = np.array([val[b, how] for b in bs]); m = v.mean(0)
            rows.append({"players": name, "blocked": lab, "ways": len(bs), "lines_left": float(np.mean([len(games[b].lines) for b in bs])), "first_pct": m[0], "second_pct": m[1], "draw_pct": m[2],
                         "first_minus_second": m[0] - m[1], "draw_min_pct": v[:, 2].min(), "draw_max_pct": v[:, 2].max()})
    out["main"] = rows = neat(rows)
    # ---- 2か所の36通りを、重なるものでまとめる ----
    pairs = []
    for s in sorted({same_shape(b) for b in every[2]}):
        bs = [b for b in every[2] if same_shape(b) == s]; v = np.array([val[b, "random"] for b in bs]); w = np.array([val[b, "both"] for b in bs])
        assert np.ptp(v, axis=0).max() < 1e-9 and np.ptp(w, axis=0).max() < 1e-9
        pairs.append({"blocked": pair_name(s), "example_cells": " ".join(map(str, s)), "ways": len(bs), "lines_left": len(games[s].lines), "first_pct": v[0][0], "second_pct": v[0][1], "draw_pct": v[0][2],
                      "first_minus_second": v[0][0] - v[0][1], "both_first_pct": w[0][0], "both_second_pct": w[0][1], "both_draw_pct": w[0][2]})
    pairs.sort(key=lambda r: (r["draw_pct"], r["example_cells"])); out["pairs"] = pairs = neat(pairs); assert sum(r["ways"] for r in pairs) == 36
    # ---- 式どおり：9手目（と8手目）をやめたのと同じ ----
    _, d = Game().flow(); base = 100 * d.sum(0); last9, last8 = 100 * d[9, 0], 100 * d[8, 1]
    out["formula"] = neat({"first_win_on_move9_pct": last9, "second_win_on_move8_pct": last8, "one_blocked": [base[0] - last9, base[1], base[2] + last9], "two_blocked": [base[0] - last9, base[1] - last8, base[2] + last9 + last8]})
    m = {n: np.mean([val[b, "random"] for b in every[n]], axis=0) for n in (1, 2)}
    out["formula"]["same_as_counted"] = bool(np.allclose(m[1], [base[0] - last9, base[1], base[2] + last9]) and np.allclose(m[2], [base[0] - last9, base[1] - last8, base[2] + last9 + last8]))
    out["best_play_all_draw"] = {str(n): bool(all(int(games[b].best()[0]) == 0 for b in every[n])) for n in every}
    # ---- 別の作り ----
    chk = {}
    for b in [(4,), (0,), (1,)] + [tuple(map(int, r["example_cells"].split())) for r in pairs]:
        f = slow(b); assert all(abs(100 * float(x) - y) < 1e-9 for x, y in zip(f, val[b, "random"])); chk[" ".join(map(str, b))] = [str(x) for x in f] + [str(f[0] - f[1])]
    out["fractions"] = chk
    # ---- 回して数える：ふさぐ所をでたらめに ----
    r = np.random.default_rng([NO, 1]); out["played"] = []
    for n, s in ((1, 1), (2, 1), (2, 2), (2, 3), (2, 4)):        # 2か所は、別の種3つでも遊ぶ
        if s > 1:
            r = np.random.default_rng([NO, s])
        tot = np.zeros(3); bs = every[n]; k = np.bincount(r.integers(len(bs), size=200_000), minlength=len(bs))
        for b, c in zip(bs, k):
            tot += np.bincount(games[b].run("random", "random", int(c), r)[0], minlength=3)
        p = tot / 200_000; out["played"].append(neat({"blocked_places": n, "seed": [NO, s], "games": 200_000, "first_second_draw_pct": [100 * float(v) for v in p], "band_low_pct": [100 * share_band(float(v), 200_000)[0] for v in p], "band_high_pct": [100 * share_band(float(v), 200_000)[1] for v in p]}))
    for x in rows + pairs:
        print(list(x.values()))
    print({k: v for k, v in out.items() if k not in ("field_check", "main", "pairs")})
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "one_place.csv", rows); write_csv(RES / "two_places.csv", pairs)
    write_csv(DATA / "all_ways.csv", neat([{"blocked_places": n, "cells": " ".join(map(str, b)), "players": name, "first_pct": val[b, how][0], "second_pct": val[b, how][1], "draw_pct": val[b, how][2]}
                                           for n in every for b in every[n] for name, how in HOW[:4]]))

    R = {(x["players"], x["blocked"]): x for x in rows}

    def bars(ax, items, wide=.62, size=10):
        bot = np.zeros(len(items))
        for key, col, lab in (("first_pct", BLUE, "先の人の勝ち"), ("second_pct", ORANGE, "後の人の勝ち"), ("draw_pct", GRAY, "引き分け")):
            v = np.array([x[key] for x in items]); ax.bar(range(len(items)), v, wide, bottom=bot, color=col, label=lab)
            for i in range(len(items)):
                if v[i] > 4:
                    ax.text(i, bot[i] + v[i] / 2, f"{round_half_up(v[i], 1)}", ha="center", va="center", fontsize=size, color=INK if col == GRAY else "white")
            bot += v
        ax.set_ylim(0, 100)

    def board(ax, x, cells, w, h, y0):
        """棒の下に、ふさいだマスを斜線で塗った盤を描く（横は軸の目盛り、縦は軸の高さの割合）"""
        tr = ax.get_xaxis_transform()
        for i in range(9):
            hit = i in cells
            ax.add_patch(plt.Rectangle((x - w / 2 + (i % 3) * w / 3, y0 + (2 - i // 3) * h / 3), w / 3, h / 3, transform=tr, clip_on=False, fc="white", ec=INK, lw=.8, hatch="//////" if hit else None))
    # ---- 図1：でたらめどうし、ふさぐ所ごと ----
    fig, ax = plt.subplots(figsize=(9, 5)); names = ["ふさがない", "真ん中", "角", "辺", "1か所の平均", "2か所の平均"]
    bars(ax, [R["でたらめどうし", n] for n in names]); ax.set_xticks(range(6)); ax.set_xticklabels(["ふさがない", "真ん中を\nふさぐ", "角を\nふさぐ", "辺を\nふさぐ", "1か所の平均\n（9通り）", "2か所の平均\n（36通り）"])
    for i, c in enumerate([(), (4,), (0,), (1,)]):
        board(ax, i, c, .42, .17, -.36)
    ax.set_ylabel("割合（%、でたらめに置いた回で割る）", fontsize=10); ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0)); ax.set_title("真ん中・角・辺の順に引き分けが多い（でたらめどうし）", pad=32)
    save(fig, f"a{NO}_one_place.png", SRC + "。全部の道の割合を足した値。斜線がふさいだマス", y=-.19)
    # ---- 図2：2か所の8とおり ----
    fig, ax = plt.subplots(figsize=(11, 5)); bars(ax, pairs, size=9.5); ax.set_xticks(range(8)); ax.set_xticklabels([x["blocked"].replace("と、", "と\n").replace("2つ", "\n2つ") + f"\n（{x['ways']}通り）" for x in pairs], fontsize=9)
    for i, x in enumerate(pairs):
        board(ax, i, tuple(map(int, x["example_cells"].split())), .46, .17, -.42)
    ax.set_ylabel("割合（%、でたらめに置いた回で割る）", fontsize=10); ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0)); ax.set_title("2か所をふさぐ36通りを、重なるものでまとめた8とおり（でたらめどうし）", pad=32)
    save(fig, f"a{NO}_two_places.png", SRC + "。全部の道の割合を足した値。斜線がふさいだマス", y=-.24)
    # ---- 図3：手の選び方ごとの引き分け ----
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
    for ax, (name, _) in zip(axes, HOW):
        bars(ax, [R[name, n] for n in names[:4]], size=8.5); ax.set_xticks(range(4)); ax.set_xticklabels(["なし", "真ん中", "角", "辺"]); ax.set_title(name, fontsize=11.5); ax.set_xlabel("ふさぐ所")
    axes[0].set_ylabel("割合（%、その選び方で遊んだ回で割る）", fontsize=10); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.08))
    fig.suptitle("手の選び方を変えても、引き分けは真ん中・角・辺の順に多い", y=1.0); save(fig, f"a{NO}_players.png", SRC + "。全部の道の割合を足した値", y=-.09)


if __name__ == "__main__":
    main()
