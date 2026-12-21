"""2607 2つの売り場の真ん中を境目と見て取り分を見込むと、遠いと来ない客がいるとき、本当の取り分とどれだけ違うのか？（置く場所の取り合い）

企画151の共通の場（場の種2601）の一様の客10,000人。いちばん近い売り場まで300m を超える客は来ない（ちょうど300m は来る）。
見込み＝2つの売り場の真ん中を境目とし、その左右の客の割合（来ない客を考えない）。本当＝300m 以内の客だけ。
基本：200m・600m（境目400m）。でたらめの1,000組：default_rng(2607) で 0〜1,000 の整数を (1000, 2) 引く
（同じ位置の組は見込み50%ずつ）。違い＝見込み−本当（ポイント）。
確かめ：遠いと来ない距離200・400m となし、場を作り直す（seed 260701〜260705）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shares_line, field_check, FIELD_EXPECTED, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2607。企画151の共通の場、乱数 seed 2601、組の乱数 seed 2607）"
CUT = 300


def estimate(x, a1, a2):
    """真ん中を境目とした見込み（来ない客を考えない）。同じ位置なら50%ずつ"""
    if a1 == a2:
        return np.array([0.5, 0.5])
    m = (a1 + a2) / 2
    lo = float((x < m).mean()); hi = float((x > m).mean())
    return np.array([lo, hi]) if a1 < a2 else np.array([hi, lo])


def far_end(a1, a2):
    """真ん中を境目とした受け持ちの、売り場からいちばん遠い端までの距離（売り場ごと）"""
    if a1 == a2:
        return np.array([max(a1, 1000 - a1)] * 2)
    m = (a1 + a2) / 2
    if a1 < a2:
        return np.array([max(a1, m - a1), max(a2 - m, 1000 - a2)])
    return np.array([max(a1 - m, 1000 - a1), max(a2, m - a2)])


def pairs_eval(x, P, cut):
    est, tru, fe = [], [], []
    for a1, a2 in P:
        est.append(estimate(x, a1, a2))
        tru.append(shares_line(x, [a1, a2], cutoff=cut)["share"])
        fe.append(far_end(a1, a2))
    est, tru, fe = np.array(est), np.array(tru), np.array(fe)
    err = 100 * (est - tru)
    ae = np.abs(err).ravel()
    return est, tru, fe, err, {
        "cutoff": "なし" if cut is None else cut, "mean_abs_pt": float(ae.mean()), "max_abs_pt": float(ae.max()),
        "q50_abs_pt": float(q_inv(ae, 0.5)), "q90_abs_pt": float(q_inv(ae, 0.9)),
        "stores_with_diff_pct": float(100 * (ae > 1e-9).mean()), "min_err_pt": float(err.min()),
        "mean_abs_pt_diff_only": float(ae[ae > 1e-9].mean()) if (ae > 1e-9).any() else 0.0,
        "no_visit_mean_pct": float(100 * (1 - tru.sum(axis=1)).mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    x = make_field()["x"]

    # ---- 基本：200m・600m ----
    r = shares_line(x, [200, 600], cutoff=CUT)
    e = estimate(x, 200.0, 600.0)
    r0 = shares_line(x, [200, 600])
    out["main"] = {"stores": [200.0, 600.0], "border": 400.0, "estimate": [float(v) for v in e], "true": [float(v) for v in r["share"]],
                   "diff_pt": [float(100 * (a - b)) for a, b in zip(e, r["share"])], "no_visit": float(1 - r["come"]),
                   "true_no_cutoff": [float(v) for v in r0["share"]],
                   "right_store_reach": [300.0, 900.0], "customers_beyond_900": float((x > 900).mean())}

    # ---- でたらめの1,000組 ----
    rng = np.random.default_rng(2607)
    P = rng.integers(0, 1001, size=(1000, 2)).astype(float)
    est, tru, fe, err, summ = pairs_eval(x, P, CUT)
    summ["same_pos_pairs"] = int((P[:, 0] == P[:, 1]).sum())
    summ["diff_when_far_end_le_cut_max_pt"] = float(np.abs(err[fe <= CUT]).max()) if (fe <= CUT).any() else 0.0
    summ["stores_far_end_le_cut_pct"] = float(100 * (fe <= CUT).mean())
    out["pairs1000"] = summ
    print("pairs", round(time.time() - t0, 1))

    # ---- 確かめ：遠いと来ない距離を変える ----
    rob = [summ]
    for c in (200, 400, None):
        rob.append(pairs_eval(x, P, c)[4])
    rob = [rob[1], rob[0], rob[2], rob[3]]
    out["by_cutoff"] = rob
    base_by_cut = []
    for c in (200, 300, 400, None):
        rr = shares_line(x, [200, 600], cutoff=c)
        base_by_cut.append({"cutoff": "なし" if c is None else c, "true1": float(rr["share"][0]), "true2": float(rr["share"][1]),
                            "diff1_pt": float(100 * (e[0] - rr["share"][0])), "diff2_pt": float(100 * (e[1] - rr["share"][1]))})
    out["base_by_cutoff"] = base_by_cut
    print("cut", round(time.time() - t0, 1))

    # ---- 確かめ：場を作り直す ----
    ref = []
    for k in range(1, 6):
        xk = make_field(seed=2607 * 100 + k)["x"]
        rk = shares_line(xk, [200, 600], cutoff=CUT); ek = estimate(xk, 200.0, 600.0)
        s = pairs_eval(xk, P, CUT)[4]
        ref.append({"seed": 2607 * 100 + k, "base_diff1_pt": float(100 * (ek[0] - rk["share"][0])), "base_diff2_pt": float(100 * (ek[1] - rk["share"][1])),
                    "mean_abs_pt": s["mean_abs_pt"], "max_abs_pt": s["max_abs_pt"], "stores_with_diff_pct": s["stores_with_diff_pct"]})
    out["refield"] = ref
    print("refield", round(time.time() - t0, 1))

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for rr in rows:
                f.write(",".join(f"{rr[k]:.6f}" if isinstance(rr[k], float) else str(rr[k]) for k in ks) + "\n")
    wcsv(RES / "by_cutoff.csv", rob)
    wcsv(RES / "base_by_cutoff.csv", base_by_cut)
    wcsv(RES / "refield.csv", ref)
    rows = []
    for i in range(len(P)):
        for j in range(2):
            rows.append({"pair": i + 1, "store": j + 1, "pos": float(P[i, j]), "other": float(P[i, 1 - j]), "far_end_m": float(fe[i, j]),
                         "estimate": float(est[i, j]), "true": float(tru[i, j]), "diff_pt": float(err[i, j])})
    wcsv(DATA / "pairs1000_cut300.csv", rows)
    with open(RES / "a2607_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：200m・600m の見込みと本当 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xx = np.arange(2)
    m = out["main"]
    ax.bar(xx - 0.2, [100 * v for v in m["estimate"]], width=0.38, color=LIGHT, label="見込み（真ん中400m を境目）")
    ax.bar(xx + 0.2, [100 * v for v in m["true"]], width=0.38, color=BLUE, label="本当（300m を超える客は来ない）")
    for xi, v in zip(xx, m["estimate"]):
        ax.text(xi - 0.2, 100 * v + 1, f"{100 * v:.2f}%", ha="center", fontsize=9)
    for xi, v in zip(xx, m["true"]):
        ax.text(xi + 0.2, 100 * v + 1, f"{100 * v:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(["200m の売り場", "600m の売り場"])
    ax.set_ylabel("取り分（%）"); ax.set_ylim(0, 75)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"600m の売り場は、900m より右の客の分だけ {m['diff_pt'][1]:.2f}ポイント多く見込む")
    save(fig, "a2607_base_200_600.png", SRC)

    # ---- 図2：受け持ちの遠い端までの距離と違い ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.scatter(fe.ravel(), err.ravel(), s=6, color=BLUE, alpha=0.5, lw=0)
    ax.axvline(CUT, color=ORANGE, lw=1, ls="--"); ax.text(CUT + 8, 60, "300m", color=ORANGE, fontsize=9)
    ax.set_xlim(0, 1010); ax.set_ylim(-2, 70)
    ax.set_xlabel("真ん中を境目とした受け持ちの、売り場からいちばん遠い端までの距離（m）")
    ax.set_ylabel("見込み−本当（ポイント）")
    ax.set_title("受け持ちの端が300m より遠い売り場だけ、多く見込む（1,000組・2,000売り場）", fontsize=12)
    save(fig, "a2607_far_end_vs_diff.png", SRC + "。離れた2点は同じ位置に置いた組（見込み50%ずつ）", y=-0.04)

    # ---- 図3：違いの絶対値の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ae = np.abs(err).ravel()
    bins = np.arange(0, 70, 2.5)
    ax.hist(ae, bins=bins, color=BLUE)
    ax.set_xlim(0, 70)
    ax.axvline(summ["mean_abs_pt"], color=INK, lw=1, ls="--")
    ax.text(summ["mean_abs_pt"] + 1, ax.get_ylim()[1] * 0.85, f"平均 {summ['mean_abs_pt']:.3f}ポイント", fontsize=9)
    ax.set_xlabel("見込みと本当の違いの絶対値（ポイント）"); ax.set_ylabel("売り場の数（2,000のうち）")
    ax.set_title("違いのない売り場がおよそ3分の1、残りは広く散らばる")
    save(fig, "a2607_abs_diff_hist.png", SRC + "。0〜2.5ポイントの棒は違いが0の売り場を含む", y=-0.04)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
