"""2824 「調べる局面の数＝手の数の深さ乗」で見込むと、選べる手が序盤30・終盤8と変わる盤では、1局の合計を何倍多く見込むのか？（先読みの深さ）

30列の盤200枚（1個の列22本と5個の列8本をでたらめに並べる。乱数の種 [2824, 1]）で、深さ2どうしが40手指す。
手ごとに深さ5で全部読むときの局面の数を数えて足し、毎手30のままと見込んだ合計と比べる。
確かめ：深さ3・4、減り方のゆるい盤（2個の列24本・12個の列6本）、5手目だけの数、平均の手の数で見込んだとき。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(float(x), n)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x.get(k) is None else str(x[k]) for k in ks) + "\n")


def start():
    got, _ = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out, name):
    with open(c.RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2824）"
N, B = 200, 30


def boards(ln):
    rng = np.random.default_rng([2824, 1])
    L = np.array([rng.permutation(ln) for _ in range(N)]); bd = c.Boards(2824, N, B, lengths=L); left = []
    p = dict(depth=2)
    c.play(bd, p, p, hook=lambda t, tk, a: left.append(L - tk))
    return np.array(left)                       # 手×盤×列の残り


def count(left, d):
    """手ごと・盤ごとの、深さ d（残りの手が少なければその分）で調べる局面の数。(合計, いちばん先の手だけ)"""
    dd = [min(d, c.PLIES - t) for t in range(c.PLIES)]
    f = lambda t, g, k: c.tree_count(left[t, g], k) if k else 0
    a = np.array([[f(t, g, dd[t]) for g in range(N)] for t in range(c.PLIES)], dtype=float)
    return a, a - np.array([[f(t, g, dd[t] - 1) for g in range(N)] for t in range(c.PLIES)], dtype=float), dd


def summarize(name, left, d):
    a, last, dd = count(left, d); nb = (left > 0).sum(2)
    flat = np.array([c.full_count(B, k) for k in dd], float); real = a.sum(0)
    now = np.array([[c.full_count(int(nb[t, g]), dd[t]) for g in range(N)] for t in range(c.PLIES)], float).sum(0)
    avg = sum(c.full_count(nb.mean(), k) for k in dd); per = flat.sum() / real
    return {"variant": name, "depth": d, "flat30": int(flat.sum()), "real_mean": R(real.mean(), 1), "ratio": R(flat.sum() / real.mean(), 3),
            "ratio_board_min": R(per.min(), 3), "ratio_board_max": R(per.max(), 3), "flat30_sec": R(flat.sum() / 1e5, 3), "real_sec": R(real.mean() / 1e5, 3),
            "ratio_last_move_only": R(sum(B ** k for k in dd) / last.sum(0).mean(), 3), "ratio_choices_of_the_move": R(now.mean() / real.mean(), 3),
            "ratio_mean_choices": R(avg / real.mean(), 3), "mean_choices": R(nb.mean(), 3)}, a, flat, nb


def main():
    t0 = time.time(); out = start(); rows = []
    for name, ln in (("主（1個の列22本・5個の列8本）", [1] * 22 + [5] * 8), ("ゆるい盤（2個の列24本・12個の列6本）", [2] * 24 + [12] * 6)):
        left = boards(ln)
        for d in (5, 4, 3):
            r, a, flat, nb = summarize(name, left, d); rows.append(r); print(r, round(time.time() - t0, 1), flush=True)
            if d == 5 and len(rows) == 1:
                A, F, NB = a, flat, nb
            if d == 5 and len(rows) > 1:
                NB2 = nb
    out["main"] = rows[0]; out["robust"] = rows
    m = NB.mean(1); out["choices"] = {str(t): R(m[t - 1], 2) for t in (1, 10, 20, 30, 40)}; out["choices_loose"] = {str(t): R(NB2.mean(1)[t - 1], 2) for t in (1, 10, 20, 30, 40)}
    out["choices_at_40_min_max"] = [int(NB[39].min()), int(NB[39].max())]
    am = A.mean(1); blocks = []
    for s in range(0, 40, 10):
        blocks.append({"moves": f"{s + 1}〜{s + 10}", "flat30": int(F[s:s + 10].sum()), "real": R(am[s:s + 10].sum(), 1), "ratio": R(F[s:s + 10].sum() / am[s:s + 10].sum(), 3),
                       "flat30_share_pct": R(F[s:s + 10].sum() / F.sum() * 100, 2), "real_share_pct": R(am[s:s + 10].sum() / am.sum() * 100, 2)})
    out["blocks"] = blocks
    dump(out, "a2824_main.json"); wcsv(c.RES / "robust.csv", rows); wcsv(c.RES / "blocks.csv", blocks)
    wcsv(c.DATA / "by_move.csv", [{"move": t + 1, "choices_mean": R(m[t], 3), "choices_min": int(NB[t].min()), "choices_max": int(NB[t].max()), "choices_loose_mean": R(NB2[t].mean(), 3),
                                   "flat30": int(F[t]), "real_mean": R(am[t], 1), "ratio": R(F[t] / am[t], 3)} for t in range(40)])
    wcsv(c.DATA / "by_board.csv", [{"board": g + 1, "total": int(A[:, g].sum()), "ratio": R(F.sum() / A[:, g].sum(), 3)} for g in range(N)])

    x = np.arange(1, 41)
    # 図1：選べる手の数
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.fill_between(x, NB.min(1), NB.max(1), color=c.LIGHT, alpha=0.5, lw=0, label="200枚の最小〜最大"); ax.plot(x, m, color=c.BLUE, lw=2.2, label="主な盤の平均")
    ax.plot(x, NB2.mean(1), color=c.GREEN, lw=1.6, ls="--", label="ゆるい盤の平均"); ax.axhline(30, color=c.ORANGE, lw=1.6, label="見込みで使う30")
    ax.set_ylim(0, 33); ax.set_xlim(1, 40); ax.set_xticks([1, 10, 20, 30, 40]); ax.set_xlabel("何手目か"); ax.set_ylabel("選べる手の数（コマの残る列の数）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_title("選べる手は30から始まり、40手目には平均で8.72まで減る")
    c.save(fig, "a2824_choices.png", SRC)

    # 図2：手ごとの局面の数
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, F / 1e6, color=c.ORANGE, lw=2, label="毎手30と見込んだ数"); ax.plot(x, am / 1e6, color=c.BLUE, lw=2, label="数えた数（200枚の平均）")
    ax.fill_between(x, am / 1e6, F / 1e6, color=c.ORANGE, alpha=0.12, lw=0)
    ax.set_ylim(0, 33); ax.set_xlim(1, 40); ax.set_xticks([1, 10, 20, 30, 40]); ax.set_xlabel("何手目か"); ax.set_ylabel("深さ5で調べる局面の数（百万）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("数えた数は序盤に集まり、多く見込む分は中盤から後に出る")
    c.save(fig, "a2824_by_move.png", SRC + "。37手目からは残りの手が5より少ない")

    # 図3：深さと盤ごとの倍率
    fig, ax = plt.subplots(figsize=(8, 4.2)); X = np.arange(3)
    for i, (off, col, lab) in enumerate(((0, c.BLUE, "主な盤（40手目に平均8.72）"), (3, c.GREEN, "ゆるい盤（40手目に平均18.33）"))):
        v = [r["ratio"] for r in rows[off:off + 3]][::-1]; ax.bar(X + (i - 0.5) * 0.36, v, width=0.34, color=col, label=lab)
        for a, b in zip(X, v):
            ax.text(a + (i - 0.5) * 0.36, b + 0.08, f"{b:.3f}倍", ha="center", fontsize=9.5)
    ax.axhline(1, color=c.INK, ls="--", lw=1); ax.set_xticks(X); ax.set_xticklabels(["深さ3", "深さ4", "深さ5"]); ax.set_ylim(0, 6.8)
    ax.set_ylabel("見込みの合計÷数えた合計（倍）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("深く読むほど、手の減る盤ほど、多く見込む")
    c.save(fig, "a2824_ratio.png", SRC + "。点線は見込みどおり（1倍）")
    print(json.dumps({a: b for a, b in out.items() if a != "field_check"}, ensure_ascii=False)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
