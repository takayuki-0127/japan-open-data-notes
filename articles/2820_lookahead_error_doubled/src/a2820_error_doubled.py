"""2820 局面の良さの見込みの誤差を2倍にすると、深さを1つ増やして伸びる勝つ割合は何ポイント増えるのか、減るのか？（先読みの深さ）

両方の相手の見込みの誤差を2点→4点にし、深さが1つ違う相手どうしの勝つ割合を、同じ盤で比べる。
伸び＝深い方の勝つ割合−50（同じ深さどうしは先後の入れかえで必ず50%）。伸びの差＝勝つ割合の差。
散らばりは盤を1つの単位にして出す：同じ盤の2局の勝つ割合の平均を、誤差4点と2点で引き算し、その標準誤差×1.96を幅とする。
幅に0が入るものは「変わったとは言えない」とする。盤を作り直して（種282001〜282004）局を増やし、向きが変わらないかを見る。
"""
import copy
import json
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (Boards, match, win_rate, round_half_up, field_check, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の盤のゲーム（記事2820、選べる手10、先後を入れかえて2局ずつ）"
Z = 1.96
READ = common.read_moves


def by_head_point(sign, depths=None):
    """同じ値の手が並んだとき、先頭のコマの点の大きい方（sign＝1）・小さい方（−1）を選ばせる read_moves。
    手の値に 先頭の点×0.0001（多くて0.0009点）を足すだけなので、値の違う手の順は変わらない。depths を渡すと、その深さの読みだけに使う"""
    def f(bd, taken, depth, seat=0, sigma=common.SIGMA, remain=common.PLIES, opp_h=None, sel=None):
        q = READ(bd, taken, depth, seat, sigma, remain, opp_h, sel)
        if depths is not None and depth not in depths:
            return q
        s = np.arange(len(taken)) if sel is None else sel
        return q + np.float32(sign * 1e-4) * bd.pt[s[:, None], np.arange(bd.b)[None], taken]
    return f
SEEDS = (282001, 282002, 282003, 282004)


def per_board(m):
    n = len(m) // 2
    w = 100.0 * ((m > 0) + 0.5 * (m == 0))
    return np.stack([(w[:n] + w[n:]) / 2, (m[:n] + m[n:]) / 2])


def ci(x):
    x = np.asarray(x, float); s = float(x.std(ddof=1) / len(x) ** 0.5); a = float(x.mean())
    return {"mean": a, "se": s, "lo": a - Z * s, "hi": a + Z * s, "zero_inside": bool(a - Z * s <= 0 <= a + Z * s)}


def flipped(bd):
    """列の並びを左右逆にした同じ盤。同じ値の手が並んだとき「番号の小さい方」が、もとの盤の「番号の大きい方」になる
    （コマの点と局面ごとの誤差はもとの盤と同じ）"""
    f = copy.copy(bd); f.pt = bd.pt[:, ::-1].copy(); f.key = bd.key[:, :, ::-1].copy()
    return f


def compare(a, b):
    """a（あと）−b（まえ）。盤ごとの [勝つ割合, 点差]"""
    return {"games": 2 * a.shape[1], "win_from": float(b[0].mean()), "win_to": float(a[0].mean()), "win_pt": ci(a[0] - b[0]),
            "diff_from": float(b[1].mean()), "diff_to": float(a[1].mean()), "diff_pt": ci(a[1] - b[1])}


def main():
    got, _ = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    P = lambda d, s: dict(depth=d, sigma=float(s))

    # ---- 主な値：6通り ＋ 片方だけ2倍：4通り ----
    bd, bh = Boards(2820, 1000), Boards(2820, 500)
    B, raw = {}, {}
    def go(bo, d, sx, sy, tag=2820):
        m = match(bo, P(d + 1, sx), P(d, sy)); k = (tag, d, sx, sy)
        B[k] = per_board(m); raw[k] = m
        print(k, win_rate(m), float(m.mean()), flush=True)
    for d, bo in ((2, bd), (3, bd), (4, bh)):
        go(bo, d, 2, 2); go(bo, d, 4, 4)
    for d in (2, 3):
        go(bd, d, 4, 2); go(bd, d, 2, 4)
    name = {2: "3v2", 3: "4v3", 4: "5v4"}
    out["main"] = {name[d]: compare(B[2820, d, 4, 4], B[2820, d, 2, 2]) for d in (2, 3, 4)}
    out["same_first500_boards"] = {name[d]: compare(B[2820, d, 4, 4][:, :500], B[2820, d, 2, 2][:, :500]) for d in (2, 3)}
    out["gap_4v3_minus_3v2"] = ci((B[2820, 3, 4, 4] - B[2820, 3, 2, 2] - B[2820, 2, 4, 4] + B[2820, 2, 2, 2])[0])
    out["one_side_doubled"] = {name[d]: {"deep_only": compare(B[2820, d, 4, 2], B[2820, d, 2, 2]),
                                         "shallow_only": compare(B[2820, d, 2, 4], B[2820, d, 2, 2])} for d in (2, 3)}
    # 点差で見て、浅い方だけ2倍にしたときの開き と 深い方だけ2倍にしたときの縮み のどちらが大きいか
    out["one_side_balance_points"] = {name[d]: ci((B[2820, d, 2, 4] + B[2820, d, 4, 2] - 2 * B[2820, d, 2, 2])[1]) for d in (2, 3)}

    # ---- 確かめ：同じ値の手が並んだとき、番号の小さい方でなく大きい方を選ぶ ----
    fb = flipped(bd)
    for d in (2, 3):
        go(fb, d, 2, 2, "large"); go(fb, d, 4, 4, "large")
    out["tie_rule_large"] = {name[d]: {**compare(B["large", d, 4, 4], B["large", d, 2, 2]),
                                       "games_diff_changed_error2": int((raw["large", d, 2, 2] != raw[2820, d, 2, 2]).sum()),
                                       "games_diff_changed_error4": int((raw["large", d, 4, 4] != raw[2820, d, 4, 4]).sum())} for d in (2, 3)}
    print("tie", json.dumps(out["tie_rule_large"]), flush=True)

    # ---- 確かめ：同じ値の手が並んだとき、先頭のコマの点の大きい方を選ぶ（はじめの盤） ----
    common.read_moves = by_head_point(1)
    for d in (2, 3):
        go(bd, d, 2, 2, "point"); go(bd, d, 4, 4, "point")
    common.read_moves = READ
    out["tie_rule_point"] = {name[d]: compare(B["point", d, 4, 4], B["point", d, 2, 2]) for d in (2, 3)}

    # ---- 盤を作り直して局を増やす（3対2・4対3） ----
    remade = {}
    for sd in SEEDS:
        bo = Boards(sd, 1000)
        for d in (2, 3):
            go(bo, d, 2, 2, sd); go(bo, d, 4, 4, sd)
            remade[f"{name[d]}_{sd}"] = compare(B[sd, d, 4, 4], B[sd, d, 2, 2])
        fo = flipped(bo)
        for d in (2, 3):
            go(fo, d, 2, 2, ("large", sd)); go(fo, d, 4, 4, ("large", sd))
    out["remade"] = remade
    pool = {}
    for d in (2, 3):
        for tag, ss in (("all5", (2820,) + SEEDS), ("remade4", SEEDS)):
            a = np.concatenate([B[s, d, 4, 4] for s in ss], 1); b = np.concatenate([B[s, d, 2, 2] for s in ss], 1)
            pool[f"{name[d]}_{tag}"] = compare(a, b)
    out["pooled"] = pool
    # 並んだ手の選び方を逆にした対局も、5つの盤の組をまとめる
    tl = {}
    for d in (2, 3):
        L = ["large"] + [("large", s) for s in SEEDS]
        for s, t in zip((2820,) + SEEDS, L):
            tl[f"{name[d]}_{s}"] = compare(B[t, d, 4, 4], B[t, d, 2, 2])
        a = np.concatenate([B[t, d, 4, 4] for t in L], 1); b = np.concatenate([B[t, d, 2, 2] for t in L], 1)
        a0 = np.concatenate([B[s, d, 4, 4] for s in (2820,) + SEEDS], 1); b0 = np.concatenate([B[s, d, 2, 2] for s in (2820,) + SEEDS], 1)
        tl[f"{name[d]}_all5"] = compare(a, b)
        tl[f"{name[d]}_all5_large_minus_small"] = ci(((a - b) - (a0 - b0))[0])
        tl[f"{name[d]}_all5_mean_of_two_rules"] = compare((a + a0) / 2, (b + b0) / 2)
    out["tie_rule_large_all"] = tl
    print("tie5", json.dumps(tl), flush=True)
    g = np.concatenate([B[s, 3, 4, 4] - B[s, 3, 2, 2] - B[s, 2, 4, 4] + B[s, 2, 2, 2] for s in (2820,) + SEEDS], 1)
    out["pooled_gap_4v3_minus_3v2"] = ci(g[0])
    for k in ("main", "gap_4v3_minus_3v2", "one_side_balance_points", "pooled", "pooled_gap_4v3_minus_3v2"):
        print(k, json.dumps(out[k]), flush=True)

    with open(RES / "a2820_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = []
    for grp, dd in (("主な比べ", {k: v for k, v in out["main"].items()}), ("盤の作り直し", remade), ("まとめ", pool),
                    ("片方だけ2倍", {f"{k}_{s}": v for k, u in out["one_side_doubled"].items() for s, v in u.items()})):
        for k, v in dd.items():
            rows.append([grp, k, v["games"], v["win_from"], v["win_to"], v["win_pt"]["mean"], v["win_pt"]["lo"], v["win_pt"]["hi"],
                         v["diff_from"], v["diff_to"], v["diff_pt"]["mean"], v["diff_pt"]["lo"], v["diff_pt"]["hi"]])
    with open(RES / "changes.csv", "w", encoding="utf-8") as f:
        f.write("group,pair,games,win_from,win_to,win_change,win_change_lo,win_change_hi,diff_from,diff_to,diff_change,diff_change_lo,diff_change_hi\n")
        for r in rows:
            f.write(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")
    with open(DATA / "game_diffs.csv", "w", encoding="utf-8") as f:
        ks = [(2820, d, s, s) for d in (2, 3, 4) for s in (2, 4)]
        f.write("board,deep_seat," + ",".join(f"{name[k[1]]}_error{k[2]}" for k in ks) + "\n")
        for seat in (0, 1):
            for i in range(1000):
                f.write(f"{i + 1},{('first', 'second')[seat]}," + ",".join(
                    str(int(raw[k][seat * (len(raw[k]) // 2) + i])) if i < len(raw[k]) // 2 else "" for k in ks) + "\n")

    sg = lambda v, n=2: ("+" if v > 0 else "−" if v < 0 else "") + f"{round_half_up(round(abs(v), 9), n):.{n}f}"
    # ---- 図1：伸びの差と幅 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    it = [("3対2（2,000局）", out["main"]["3v2"]), ("4対3（2,000局）", out["main"]["4v3"]), ("5対4（1,000局）", out["main"]["5v4"]),
          ("3対2（盤を足した10,000局）", pool["3v2_all5"]), ("4対3（盤を足した10,000局）", pool["4v3_all5"])]
    for i, (l, v) in enumerate(it):
        w = v["win_pt"]; y = len(it) - 1 - i - (0.4 if i >= 3 else 0); col = GRAY if w["zero_inside"] else (BLUE if w["mean"] > 0 else ORANGE)
        ax.errorbar(w["mean"], y, xerr=[[w["mean"] - w["lo"]], [w["hi"] - w["mean"]]], fmt="o", color=col, ms=8, capsize=5, lw=2)
        ax.text(9.0, y, f"{sg(w['mean'])}（{sg(w['lo'])}〜{sg(w['hi'])}）", va="center", fontsize=9.5)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks([4, 3, 2, 0.6, -0.4]); ax.set_yticklabels([x[0] for x in it])
    ax.set_xlim(-5, 14); ax.set_xticks(range(-4, 9, 2)); ax.set_ylim(-1, 4.6)
    ax.set_xlabel("誤差を2点→4点にしたときの、深さ1つ分の伸びの差（ポイント）", x=0.38)
    ax.set_title("4対3 は増え、灰色の組は幅に0が入る", fontsize=12)
    save(fig, "a2820_change_with_range.png", SRC + "。横の線は±1.96×標準誤差")

    # ---- 図2：盤を作り直すたびの値 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, k, l in ((axes[0], "3v2", "3対2"), (axes[1], "4v3", "4対3")):
        v = [out["main"][k]["win_pt"]] + [remade[f"{k}_{s}"]["win_pt"] for s in SEEDS]
        for i, w in enumerate(v):
            ax.errorbar(i, w["mean"], yerr=[[w["mean"] - w["lo"]], [w["hi"] - w["mean"]]], fmt="o", ms=7, capsize=4, lw=1.8,
                        color=GRAY if w["zero_inside"] else (BLUE if w["mean"] > 0 else ORANGE))
            ax.text(i + 0.1, w["mean"], sg(w["mean"]), va="center", fontsize=9)
        ax.axhline(0, color=INK, lw=1); ax.set_xticks(range(5)); ax.set_xticklabels(["はじめの盤"] + [f"作り直し{j}" for j in range(1, 5)], fontsize=9)
        ax.set_xlim(-0.4, 4.7); ax.set_title(l, fontsize=12)
    axes[0].set_ylabel("伸びの差（ポイント）")
    fig.tight_layout()
    save(fig, "a2820_remade_boards.png", SRC + "。どの点も2,000局、縦の線は±1.96×標準誤差、灰色は幅に0が入るもの", y=-0.02)

    # ---- 図3：片方だけ2倍（点差） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cats = ["どちらも2点", "深い方だけ4点", "浅い方だけ4点", "どちらも4点"]
    for off, d, l, col in ((-0.19, 2, "3対2", BLUE), (0.19, 3, "4対3", ORANGE)):
        v = [float(B[2820, d, a, b][1].mean()) for a, b in ((2, 2), (4, 2), (2, 4), (4, 4))]
        ax.bar(np.arange(4) + off, v, width=0.36, color=col, label=l)
        for a, b in zip(np.arange(4) + off, v):
            ax.text(a, b + (0.5 if b >= 0 else -0.5), sg(b), ha="center", va="bottom" if b >= 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=1); ax.set_xticks(range(4)); ax.set_xticklabels(cats); ax.set_ylim(-6, 25)
    ax.set_ylabel("深い方から見た点差の平均（点）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("誤差を片方だけ2倍にしたときの点差（2,000局ずつ）", fontsize=12)
    save(fig, "a2820_one_side.png", SRC)


if __name__ == "__main__":
    main()
