"""2828 相手がいつもいちばん良い手を指すと決めて読むと、相手が見込みの誤差でほかの手を指すとき、
先に40点を持たせた対局で勝つ割合は何ポイント下がるのか？（先読みの深さ）

盤1,000枚（種2828）×先後入れかえ＝2,000局。相手は深さ2で、見込みが h 点よい手ほど2倍選ばれやすい選び方。
読む側（深さ3）の2つの読み方を、同じ盤・同じ相手の乱数で比べる。
①相手はいちばん良い手を指すと決めて読む　②相手の選ばれ方の割合で平均して読む
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (Boards, play, match, read_moves, win_rate, field_check, FIELD_EXPECTED, SIGMA, PLIES,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK)

NO, N = 2828, 1000
SRC = "出典：作成者が置いた架空の盤のゲーム（乱数の種 2828）"
HANDI = (0, 10, 20, 30, 40, 50, 60)
P = lambda d, **k: dict(depth=d, sigma=SIGMA, **k)
READ = common.read_moves


def by_head_point(sign, depths=None):
    """同じ値の手が並んだとき、先頭のコマの点の大きい方（sign＝1）・小さい方（−1）を選ばせる read_moves。
    手の値に 先頭の点×0.0001（多くて0.0009点）を足すだけなので、値の違う手の順は変わらない。depths を渡すと、その深さの読みだけに使う"""
    def f(bd, taken, depth, seat=0, sigma=SIGMA, remain=common.PLIES, opp_h=None, sel=None):
        q = READ(bd, taken, depth, seat, sigma, remain, opp_h, sel)
        if depths is not None and depth not in depths:
            return q
        s = np.arange(len(taken)) if sel is None else sel
        return q + np.float32(sign * 1e-4) * bd.pt[s[:, None], np.arange(bd.b)[None], taken]
    return f


def score(d):
    """1局の勝ち＝1、同じ点＝0.5、負け＝0"""
    return (d > 0) + 0.5 * (d == 0)


def board_se(x):
    """盤ごと（先後の2局）に平均してから、盤の散らばりで出した標準誤差。x は前半が先、後半が後"""
    m = (x[:len(x) // 2] + x[len(x) // 2:]) / 2
    return float(m.std(ddof=1) / np.sqrt(len(m)))


def compare(x, y, name, h, depth):
    """x＝①、y＝②の点差。持たせる点ごとの勝つ割合と差"""
    rows = []
    for D in HANDI:
        a, b = score(x - D), score(y - D)
        g = 100 * (b - a); se = board_se(g)
        rows.append({"name": name, "h": h, "depth": depth, "handicap": D, "win_best": win_rate(x - D), "win_avg": win_rate(y - D),
                     "win_best_se": 100 * board_se(a), "win_avg_se": 100 * board_se(b),
                     "drop_points": float(g.mean()), "drop_se": se, "drop_lo": float(g.mean() - 1.96 * se), "drop_hi": float(g.mean() + 1.96 * se)})
    e = y - x
    s = {"name": name, "h": h, "depth": depth, "mean_best": float(x.mean()), "mean_avg": float(y.mean()), "gap": float(e.mean()), "gap_se": board_se(e),
         "gap_lo": float(e.mean() - 1.96 * board_se(e)), "gap_hi": float(e.mean() + 1.96 * board_se(e)),
         "sd_best": float(x.std()), "sd_avg": float(y.std())}
    return rows, s


def other_move_pct(bd, h):
    """①の読む側（深さ3）と戦ったとき、相手が自分の見込みでいちばん良い手以外を指した割合（%）"""
    hit = []
    def hook_for(seat):
        def hook(t, taken, a):
            if t % 2 == seat:
                hit.append(read_moves(bd, taken, 2, seat, SIGMA, PLIES - t).argmax(1) != a)
        return hook
    me, op = P(3), P(2, pick_h=h)
    play(bd, me, op, seed=[NO, 0], hook=hook_for(1)); play(bd, op, me, seed=[NO, 1], hook=hook_for(0))
    return float(100 * np.mean(hit))


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got, _ = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    bd = Boards(NO, N)
    wins, means, small = [], [], {}
    cases = [("主（2点で2倍）", 2, 3, NO), ("誤りが少ない（0.5点で2倍）", 0.5, 3, NO), ("誤りが少ない（1点で2倍）", 1, 3, NO),
             ("誤りが多い（4点で2倍）", 4, 3, NO), ("読む側が深さ2", 2, 2, NO),
             ("盤を作り直す（種282801）", 2, 3, 282801), ("盤を作り直す（種282802）", 2, 3, 282802)]
    for name, h, d, seed in cases:
        b = bd if seed == NO else Boards(seed, N)
        opp = P(2, pick_h=h)
        x, y = match(b, P(d), opp, seed=seed), match(b, P(d, opp_h=h), opp, seed=seed)
        r, s = compare(x, y, name, h, d)
        wins += r; means.append(s)
        if h == 2 and d == 3:
            small[seed] = (x, r, s)
        if name.startswith("主"):
            mx, my = x, y
        print(name, round(time.time() - t0, 1), flush=True)
    out["wins"], out["means"] = wins, means
    out["opponent_other_move_pct"] = {str(h): other_move_pct(bd, h) for h in (0.5, 1, 2, 4)}
    # 相手がいつもいちばん良い手を指すとき：①と②（②は相手が誤ると思って読む）
    x, y = match(bd, P(3), P(2)), match(bd, P(3, opp_h=2), P(2))
    r, s = compare(x, y, "相手はいつもいちばん良い手", 0, 3)
    out["opponent_best"] = {"win0": r[0], "mean": s}
    # 確かめ：読む側の、同じ値の手が並んだときの選び方を変える（相手の選び方と乱数は同じ）
    tie = []
    for seed, (x0, r0, s0) in small.items():
        b = bd if seed == NO else Boards(seed, N)
        for rule, sign in (("番号の小さい方（主）", 0), ("先頭の点の大きい方", 1), ("先頭の点の小さい方", -1)):
            if sign:
                common.read_moves = by_head_point(sign, (3,))
                opp = P(2, pick_h=2)
                x, y = match(b, P(3), opp, seed=seed), match(b, P(3, opp_h=2), opp, seed=seed)
                common.read_moves = READ
                r, s = compare(x, y, rule, 2, 3)
            else:
                x, r, s = x0, r0, s0
            g = 100 * (score(x - 40) - score(x0 - 40)); se = board_se(g)
            tie += [{"seed": seed, "rule": rule, "handicap": k["handicap"], "win_avg": k["win_avg"], "win_best": k["win_best"], "drop_points": k["drop_points"],
                     "drop_lo": k["drop_lo"], "drop_hi": k["drop_hi"], "mean_avg": s["mean_avg"], "mean_best": s["mean_best"], "gap": s["gap"],
                     "gap_lo": s["gap_lo"], "gap_hi": s["gap_hi"], "best40_vs_small": float(g.mean()), "best40_vs_small_lo": float(g.mean() - 1.96 * se),
                     "best40_vs_small_hi": float(g.mean() + 1.96 * se)} for k in r]
        print("tie", seed, round(time.time() - t0, 1), flush=True)
    out["tie_rule"] = tie
    wcsv(RES / "tie_rule.csv", tie)
    with open(RES / "a2828_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "wins.csv", wins); wcsv(RES / "means.csv", means)
    with open(DATA / "games_main.csv", "w", encoding="utf-8") as f:
        f.write("board,reader_first,diff_best,diff_avg\n")
        for i in range(2 * N):
            f.write(f"{i % N + 1},{int(i < N)},{int(mx[i])},{int(my[i])}\n")

    m = wins[:len(HANDI)]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(HANDI, [r["win_avg"] for r in m], "-s", color=GRAY, label="②相手の選ばれ方の割合で平均して読む")
    ax.plot(HANDI, [r["win_best"] for r in m], "-o", color=BLUE, label="①相手はいちばん良い手を指すと決めて読む")
    k = m[HANDI.index(40)]
    ax.annotate(f"40点：{k['win_avg']:.2f}% → {k['win_best']:.2f}%\n（{k['drop_points']:.2f}ポイント下がる）", (40, k["win_best"]),
                xytext=(5, 30), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.set_ylim(0, 105); ax.set_xlabel("相手に先に持たせる点"); ax.set_ylabel("読む側の勝つ割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("点を持たせないと、どちらの読み方も100%近くに張りつく")
    save(fig, "a2828_win_by_handicap.png", SRC + "。2,000局、相手は2点よい手ほど2倍選ぶ")

    fig, ax = plt.subplots(figsize=(8, 4.3))
    for j, (h, col, lab) in enumerate(((1, GRAY, "1点で2倍（誤りが少ない）"), (2, BLUE, "2点で2倍（主）"), (4, ORANGE, "4点で2倍（誤りが多い）"))):
        r = [w for w in wins if w["h"] == h and w["depth"] == 3 and "作り直す" not in w["name"]]
        ax.errorbar(np.array(HANDI) + (j - 1) * 1.0, [w["drop_points"] for w in r], yerr=[1.96 * w["drop_se"] for w in r],
                    fmt="-o", color=col, capsize=3, ms=5, label=lab)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("相手に先に持たせる点"); ax.set_ylabel("①で読むと下がる勝つ割合（ポイント）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("下がり方は、相手の誤りの多さと持たせる点で変わる")
    save(fig, "a2828_drop_by_opponent.png", SRC + "。縦線は盤の散らばりから出した標準誤差の1.96倍")

    fig, ax = plt.subplots(figsize=(8, 4.3))
    bins = np.arange(-10, 91, 5)
    ax.hist(my, bins=bins, histtype="step", color=GRAY, lw=2, label=f"②平均して読む（平均{my.mean():.2f}点）")
    ax.hist(mx, bins=bins, histtype="step", color=BLUE, lw=2, label=f"①いちばん良い手と決めて読む（平均{mx.mean():.2f}点）")
    ax.axvline(0, color=INK, lw=0.8); ax.axvline(40, ymax=0.8, color=INK, lw=1, ls="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.text(41, ax.get_ylim()[1] * 0.80, "40点を持たせた\nときの勝ち負けの境", fontsize=8.5, va="top")
    ax.set_xlabel("終わりの点差（読む側−相手、点）"); ax.set_ylabel("局の数（5点刻み）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("点差はほとんど0点より上にあり、そのままでは勝ち負けに出ない")
    save(fig, "a2828_diff_hist.png", SRC + "。各2,000局")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
