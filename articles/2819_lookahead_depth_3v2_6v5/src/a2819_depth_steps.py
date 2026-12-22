"""2819 深さ2の相手と深さ3の相手が1,000局戦うと、深い方の勝つ割合は何%で、深さ5と6では何%なのか？（先読みの深さ）

選べる手10の盤500枚を、先後を入れかえて2局ずつ＝1,000局。深さが1つ違う相手どうしを、同じ盤で戦わせる。
散らばりは盤を1つの単位にして出す（同じ盤の2局をまとめて1つの値にする）。
"""
import copy
import json
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (Boards, match, win_rate, field_check, FIELD_EXPECTED, B_DEF, SIGMA, RES, DATA, save,
                    BLUE, ORANGE, GRAY, LIGHT, INK)

SRC = "出典：作成者が置いた架空の盤のゲーム（記事2819、盤500枚で先後を入れかえた1,000局）"
Z = 1.96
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


def per_board(m):
    """盤ごとの勝つ割合（2局の平均、%）と点差（2局の平均）"""
    n = len(m) // 2
    w = 100.0 * ((m > 0) + 0.5 * (m == 0))
    return (w[:n] + w[n:]) / 2, (m[:n] + m[n:]) / 2


def se(x):
    return float(np.std(x, ddof=1) / len(x) ** 0.5)


def flipped(bd):
    """列の並びを左右逆にした同じ盤。同じ値の手が並んだとき「番号の小さい方」が、もとの盤の「番号の大きい方」になる
    （コマの点と局面ごとの誤差はもとの盤と同じ）"""
    f = copy.copy(bd); f.pt = bd.pt[:, ::-1].copy(); f.key = bd.key[:, :, ::-1].copy()
    return f


def summ(m):
    n = len(m) // 2
    w, g = per_board(m)
    return {"games": len(m), "win_pct": win_rate(m), "win_se": se(w), "win_lo": win_rate(m) - Z * se(w), "win_hi": win_rate(m) + Z * se(w),
            "mean_diff": float(m.mean()), "mean_diff_se": se(g), "sd_diff": float(m.std()), "mean_over_sd": float(m.mean() / m.std()), "tie_pct": float(100 * (m == 0).mean()),
            "win_pct_deep_first": win_rate(m[:n]), "win_pct_deep_second": win_rate(m[n:]),
            "mean_diff_deep_first": float(m[:n].mean()), "mean_diff_deep_second": float(m[n:].mean())}


def main():
    got, _ = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    P = lambda d, s=SIGMA: dict(depth=d, sigma=s)
    bd = Boards(2819, 500, B_DEF)
    games, main_ = {}, {}
    for d in (3, 4, 5, 6):
        k = f"{d}v{d - 1}"
        games[k] = match(bd, P(d), P(d - 1)); main_[k] = summ(games[k])
        print(k, main_[k], flush=True)
    out["main"] = main_

    # ---- 組どうしの差（同じ盤で引き算） ----
    cmp_ = {}
    for a, b in (("4v3", "3v2"), ("5v4", "4v3"), ("6v5", "5v4"), ("6v5", "3v2")):
        (wa, ga), (wb, gb) = per_board(games[a]), per_board(games[b])
        r = {}
        for nm, x in (("win_pt", wa - wb), ("mean_diff", ga - gb)):
            r[nm] = float(x.mean()); r[nm + "_se"] = se(x); r[nm + "_lo"] = r[nm] - Z * se(x); r[nm + "_hi"] = r[nm] + Z * se(x)
        cmp_[f"{a}_minus_{b}"] = r
        print(a, b, r, flush=True)
    out["steps"] = cmp_

    # ---- 確かめ：深さ2つ違い、誤差0、選べる手5 ----
    rob, played = [], {}
    b5 = Boards(2819, 500, 5)
    for name, bo, x, y, sg in [("4対2（2つ違い）", bd, 4, 2, SIGMA), ("5対3（2つ違い）", bd, 5, 3, SIGMA),
                               ("誤差0・3対2", bd, 3, 2, 0.0), ("誤差0・4対3", bd, 4, 3, 0.0), ("誤差0・5対4", bd, 5, 4, 0.0),
                               ("選べる手5・3対2", b5, 3, 2, SIGMA), ("選べる手5・4対3", b5, 4, 3, SIGMA),
                               ("選べる手5・5対4", b5, 5, 4, SIGMA), ("選べる手5・6対5", b5, 6, 5, SIGMA)]:
        played[name] = match(bo, P(x, sg), P(y, sg)); rob.append({"variant": name, **summ(played[name])})
        print(rob[-1], flush=True)
    out["robust"] = rob

    def gap(a, b):
        x = per_board(a)[0] - per_board(b)[0]
        return {"win_pt": float(x.mean()), "win_pt_lo": float(x.mean()) - Z * se(x), "win_pt_hi": float(x.mean()) + Z * se(x)}
    out["robust_steps"] = {f"{a} − {b}": gap(played[a], played[b]) for a, b in (
        ("誤差0・4対3", "誤差0・3対2"), ("誤差0・5対4", "誤差0・4対3"), ("選べる手5・4対3", "選べる手5・3対2"),
        ("選べる手5・5対4", "選べる手5・4対3"), ("選べる手5・6対5", "選べる手5・5対4"), ("選べる手5・6対5", "選べる手5・3対2"))}
    print(out["robust_steps"], flush=True)

    # ---- 確かめ：同じ値の手が並んだとき、先頭のコマの点の大きい方を選ぶ ----
    common.read_moves = by_head_point(1)
    pt = {k: match(bd, P(int(k[0])), P(int(k[2]))) for k in games}
    common.read_moves = READ
    out["tie_rule_point"] = {"main": {k: {**summ(pt[k]), "change": gap(pt[k], games[k])} for k in games},
                             "steps": {f"{a}_minus_{b}": gap(pt[a], pt[b]) for a, b in (("4v3", "3v2"), ("5v4", "4v3"), ("6v5", "5v4"), ("6v5", "3v2"))}}
    print(out["tie_rule_point"], flush=True)

    # ---- 確かめ：同じ値の手が並んだとき、番号の小さい方でなく大きい方を選ぶ ----
    fb, tie = flipped(bd), []
    for name, x, y, sg, base in [("3対2", 3, 2, SIGMA, games["3v2"]), ("6対5", 6, 5, SIGMA, games["6v5"]),
                                 ("誤差0・3対2", 3, 2, 0.0, played["誤差0・3対2"]), ("誤差0・4対3", 4, 3, 0.0, played["誤差0・4対3"]),
                                 ("誤差0・5対4", 5, 4, 0.0, played["誤差0・5対4"])]:
        m = match(fb, P(x, sg), P(y, sg)); dw = per_board(m)[0] - per_board(base)[0]
        tie.append({"variant": name, "win_pct_small": win_rate(base), "win_pct_large": win_rate(m), "win_change": float(dw.mean()),
                    "win_change_lo": float(dw.mean()) - Z * se(dw), "win_change_hi": float(dw.mean()) + Z * se(dw),
                    "mean_diff_small": float(base.mean()), "mean_diff_large": float(m.mean()), "games_diff_changed": int((m != base).sum())})
        print(tie[-1], flush=True)
    out["tie_rule"] = tie

    with open(RES / "a2819_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = [{"variant": f"{k[0]}対{k[2]}", **v} for k, v in main_.items()] + rob
    with open(RES / "matches.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "game_diffs.csv", "w", encoding="utf-8") as f:
        f.write("board,deep_seat," + ",".join(games) + "\n")
        for i in range(1000):
            f.write(f"{i % 500 + 1},{'first' if i < 500 else 'second'}," + ",".join(str(int(m[i])) for m in games.values()) + "\n")

    lab = ["3対2", "4対3", "5対4", "6対5"]; ks = list(main_); x = np.arange(4)
    # ---- 図1：勝つ割合と点差 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, sk, yl, fm, base in ((axes[0], "win_pct", "win_se", "深い方の勝つ割合（%）", "{:.2f}%", 50), (axes[1], "mean_diff", "mean_diff_se", "深い方から見た点差の平均（点）", "{:.3f}点", None)):
        v = [main_[k][key] for k in ks]; e = [Z * main_[k][sk] for k in ks]
        ax.bar(x, v, color=[BLUE, LIGHT, LIGHT, ORANGE], width=0.6, yerr=e, error_kw=dict(ecolor=INK, capsize=4, lw=1))
        for a, b, c in zip(x, v, e):
            ax.text(a, b + c + max(v) * 0.02, fm.format(b), ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, max(v) * 1.22); ax.set_ylabel(yl); ax.set_xlabel("読む深さの組")
        if base:
            ax.axhline(base, color=GRAY, ls="--", lw=1.2)
    axes[0].set_title("勝つ割合は5対4まで8割台、6対5で下がる", fontsize=11.5); axes[1].set_title("点差は深くなるほど縮む", fontsize=11.5)
    fig.tight_layout()
    save(fig, "a2819_win_and_diff.png", SRC + "。縦の線は散らばりの目安（±1.96×標準誤差）、破線は同じ深さどうしの50%")

    # ---- 図2：1局ごとの点差の散らばり ----
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, sharey=True)
    bins = np.arange(-30.5, 51.5, 2)
    for ax, k, l, col in ((axes[0], "3v2", "3対2", BLUE), (axes[1], "6v5", "6対5", ORANGE)):
        ax.hist(np.clip(games[k], -30, 50), bins=bins, color=col, edgecolor="white", lw=0.5)
        ax.axvline(0, color=INK, lw=1); ax.axvline(main_[k]["mean_diff"], color=INK, lw=1.2, ls="--")
        ax.text(0.98, 0.85, f"{l}：平均 {main_[k]['mean_diff']:.3f}点、同点 {main_[k]['tie_pct']:.1f}%", transform=ax.transAxes, ha="right", fontsize=10)
        ax.set_ylabel("局の数")
    axes[1].set_xlabel("1局の点差（深い方−浅い方、2点きざみ）"); axes[0].set_title("6対5 は点差が0の近くに集まる（破線は平均）", fontsize=12)
    out_of = max(int((np.abs(games[k] - 10) > 40).sum()) for k in games); assert out_of == 0
    save(fig, "a2819_diff_hist.png", SRC)

    # ---- 図3：先に動くか後に動くか ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for off, key, l, col in ((-0.19, "win_pct_deep_first", "深い方が先に動く500局", BLUE), (0.19, "win_pct_deep_second", "深い方が後に動く500局", ORANGE)):
        v = [main_[k][key] for k in ks]; ax.bar(x + off, v, width=0.36, color=col, label=l)
        for a, b in zip(x + off, v):
            ax.text(a, b + 1, f"{b:.1f}", ha="center", fontsize=9)
    ax.axhline(50, color=GRAY, ls="--", lw=1.2); ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("深い方の勝つ割合（%）"); ax.set_xlabel("読む深さの組"); ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax.set_title("先に動くか後に動くかで分けた勝つ割合", fontsize=12)
    save(fig, "a2819_first_second.png", SRC + "。破線は同じ深さどうしの50%")


if __name__ == "__main__":
    main()
