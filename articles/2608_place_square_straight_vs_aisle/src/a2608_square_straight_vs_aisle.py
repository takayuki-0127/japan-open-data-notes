"""2608 100m×100mの四角い会場で、まっすぐの距離と通路に沿った距離（縦＋横）とで、2つの売り場の取り分は何ポイント変わるのか？（置く場所の取り合い）

企画151の共通の場（場の種2601）の四角い会場の客10,000人（X, Y）。距離が同じなら等分（半々の決まり）。
基本：(30, 50) と (80, 20)。でたらめの1,000組：default_rng(2608) で 0〜100 の整数を (1000, 2, 2) 引く。
数える量：1つ目の売り場の取り分の、通路に沿った距離−まっすぐの距離（ポイント）とその絶対値。
確かめ：横と縦の差が同じ組（通路に沿った距離で同じ距離の客が広くできる）を分けて見る、場を作り直す（seed 260801〜260805）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shares_square, field_check, FIELD_EXPECTED, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2608。企画151の共通の場、乱数 seed 2601、組の乱数 seed 2608）"
A, B = (30.0, 50.0), (80.0, 20.0)


def pair_eval(X, Y, pr):
    e = shares_square(X, Y, pr); m = shares_square(X, Y, pr, metric="aisle")
    return e, m


def summarize(dif, ties, mask=None):
    if mask is not None:
        dif, ties = dif[mask], ties[mask]
    a = np.abs(dif)
    if len(a) == 0:
        return {"n_pairs": 0}
    return {"n_pairs": int(len(a)), "mean_abs_pt": float(a.mean()), "q50_abs_pt": float(q_inv(a, 0.5)),
            "q90_abs_pt": float(q_inv(a, 0.9)), "max_abs_pt": float(a.max()), "tie_share_mean_pct": float(100 * ties.mean()),
            "pairs_no_change_pct": float(100 * (a < 1e-9).mean())}


def run_pairs(X, Y, P):
    dif, ties, rows = [], [], []
    for i, pr in enumerate(P):
        e, m = pair_eval(X, Y, pr)
        d = 100 * (m["share"][0] - e["share"][0])
        dif.append(d); ties.append(m["tie_share"])
        rows.append({"pair": i + 1, "x1": float(pr[0, 0]), "y1": float(pr[0, 1]), "x2": float(pr[1, 0]), "y2": float(pr[1, 1]),
                     "straight_share1": float(e["share"][0]), "aisle_share1": float(m["share"][0]), "diff_pt": float(d),
                     "aisle_tie_share": float(m["tie_share"])})
    return np.array(dif), np.array(ties), rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    X, Y = F["X"], F["Y"]

    # ---- 基本 ----
    e, m = pair_eval(X, Y, [A, B])
    out["main"] = {"stores": [list(A), list(B)], "straight": [float(v) for v in e["share"]], "aisle": [float(v) for v in m["share"]],
                   "diff1_pt": float(100 * (m["share"][0] - e["share"][0])), "aisle_tie_share": float(m["tie_share"]),
                   "straight_tie_share": float(e["tie_share"]), "straight_dist_mean": e["dist_mean"], "aisle_dist_mean": m["dist_mean"]}

    # ---- でたらめの1,000組 ----
    rng = np.random.default_rng(2608)
    P = rng.integers(0, 101, size=(1000, 2, 2)).astype(float)
    dif, ties, rows = run_pairs(X, Y, P)
    adx = np.abs(P[:, 0, 0] - P[:, 1, 0]); ady = np.abs(P[:, 0, 1] - P[:, 1, 1])
    same = (adx == 0) & (ady == 0)
    diag = (adx == ady) & ~same
    out["pairs1000"] = summarize(dif, ties)
    out["pairs1000"]["same_point_pairs"] = int(same.sum())
    out["by_group"] = [dict(group="横と縦の差が同じ組（同じ点は除く）", **summarize(dif, ties, diag)),
                       dict(group="そのほかの組", **summarize(dif, ties, ~diag & ~same)),
                       dict(group="同じ点に置いた組", **summarize(dif, ties, same))]
    print("pairs", round(time.time() - t0, 1))

    # ---- 確かめ：場を作り直す ----
    ref = []
    for k in range(1, 6):
        Fk = make_field(seed=2608 * 100 + k)
        ek, mk = pair_eval(Fk["X"], Fk["Y"], [A, B])
        dk, tk, _ = run_pairs(Fk["X"], Fk["Y"], P)
        s = summarize(dk, tk)
        ref.append({"seed": 2608 * 100 + k, "base_straight1": float(ek["share"][0]), "base_aisle1": float(mk["share"][0]),
                    "base_diff1_pt": float(100 * (mk["share"][0] - ek["share"][0])),
                    "mean_abs_pt": s["mean_abs_pt"], "q90_abs_pt": s["q90_abs_pt"], "max_abs_pt": s["max_abs_pt"],
                    "tie_share_mean_pct": s["tie_share_mean_pct"]})
    out["refield"] = ref
    print("refield", round(time.time() - t0, 1))

    # ---- 書き出し ----
    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(max(rws, key=len).keys()); f.write(",".join(ks) + "\n")
            for r in rws:
                f.write(",".join(f"{r[k]:.6f}" if isinstance(r.get(k), float) else str(r.get(k, "")) for k in ks) + "\n")
    wcsv(RES / "by_group.csv", out["by_group"])
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "pairs1000.csv", rows)
    with open(RES / "a2608_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：基本の受け持ち（まっすぐ／通路に沿った距離） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.9))
    sub = slice(0, 3000)
    for ax, metric, tt, sh in [(axes[0], "straight", "まっすぐの距離", e["share"]), (axes[1], "aisle", "通路に沿った距離（縦＋横）", m["share"])]:
        dA = np.hypot(X - A[0], Y - A[1]) if metric == "straight" else np.abs(X - A[0]) + np.abs(Y - A[1])
        dB = np.hypot(X - B[0], Y - B[1]) if metric == "straight" else np.abs(X - B[0]) + np.abs(Y - B[1])
        toA = dA < dB
        ax.scatter(X[sub][toA[sub]], Y[sub][toA[sub]], s=3, color=BLUE, alpha=0.55, lw=0)
        ax.scatter(X[sub][~toA[sub]], Y[sub][~toA[sub]], s=3, color=ORANGE, alpha=0.55, lw=0)
        ax.plot(*A, marker="s", color="black", ms=8); ax.plot(*B, marker="^", color="black", ms=8)
        ax.text(A[0] + 2, A[1] + 3, "売り場1 (30, 50)", fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        ax.text(B[0] - 30, B[1] - 8, "売り場2 (80, 20)", fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
        ax.set_title(f"{tt}\n売り場1 {100 * sh[0]:.2f}%・売り場2 {100 * sh[1]:.2f}%", fontsize=11)
        ax.set_xlabel("横（m）")
    axes[0].set_ylabel("縦（m）")
    dd = out["main"]["diff1_pt"]
    fig.suptitle(f"通路に沿った距離で数えると、売り場1の取り分は {abs(dd):.2f}ポイント{'下がる' if dd < 0 else '上がる'}", y=1.02)
    save(fig, "a2608_base_regions.png", SRC + "。点は客10,000人のうち最初の3,000人（青：売り場1へ、だいだい：売り場2へ）", y=-0.02)

    # ---- 図2：1,000組の差の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    a = np.abs(dif)
    ax.hist(a, bins=np.arange(0, 40, 1.0), color=BLUE)
    s = out["pairs1000"]
    for v, lab, yy in [(s["mean_abs_pt"], f"平均 {s['mean_abs_pt']:.2f}", 0.9), (s["q90_abs_pt"], f"90%点 {s['q90_abs_pt']:.2f}", 0.75)]:
        ax.axvline(v, color=INK, lw=1, ls="--"); ax.text(v + 0.5, ax.get_ylim()[1] * yy, lab, fontsize=9)
    ax.set_xlim(0, 40)
    ax.set_xlabel("売り場1の取り分の差の絶対値（ポイント）"); ax.set_ylabel("組の数（1,000組のうち）")
    ax.set_title("でたらめに置いた1,000組では、多くは数ポイントの差だが、大きく変わる組もある", fontsize=12)
    save(fig, "a2608_pairs_hist.png", SRC, y=-0.04)

    # ---- 図3：横と縦の差が同じ組とそのほか ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    g = out["by_group"]
    labs = [f"横と縦の差が同じ組\n（{g[0]['n_pairs']}組）", f"そのほかの組\n（{g[1]['n_pairs']}組）"]
    v1 = [g[0]["mean_abs_pt"], g[1]["mean_abs_pt"]]
    v2 = [g[0]["tie_share_mean_pct"], g[1]["tie_share_mean_pct"]]
    xx = np.arange(2)
    ax.bar(xx - 0.2, v1, width=0.38, color=BLUE, label="差の絶対値の平均（ポイント）")
    ax.bar(xx + 0.2, v2, width=0.38, color=GRAY, label="通路に沿った距離で同じ距離の客（%）")
    for xi, v in zip(xx, v1):
        ax.text(xi - 0.2, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)
    for xi, v in zip(xx, v2):
        ax.text(xi + 0.2, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(labs)
    ax.set_ylim(0, max(v1 + v2) * 1.25)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("横と縦の差が同じ組だけ、通路に沿った距離で同じ距離の客が出る", fontsize=12)
    save(fig, "a2608_diag_vs_other.png", SRC + "。同じ点に置いた組は除いた", y=-0.05)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
