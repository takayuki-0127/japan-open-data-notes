"""2592 厚さ3mmと20mmで縮みのばらつきが違うとき、1つの縮む割合で型を作ると、許容差に入る割合は厚さごとに何%なのか？（縮みの見込み）

企画150の共通の場（場の種2589）の物10,000個を使う。型は共通の場のまま（縦の平均の縮み15.4%で割って戻した118.2033mm）。
全部の物を厚さ3mm にした場合と20mm にした場合（shrink(P, t=3)・t=20、振れ zd・zx は同じ）で、許容差±1%に入る割合を比べる。
平均の縮みは厚さで変えず、ばらつき（標準偏差）だけが sd(t)＝0.002＋0.00025×t で変わる。
この場面は場面の乱数を使わない（場面の種2592は使わない。場の作り直しの確かめは make_field(seed=2592×100＋k)）。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, finish, pass_rate, field_check, sd_of, q_inv,
                    FIELD_EXPECTED, TARGET, TOL, D_MEAN, F_MEAN, SD_A, SD_B, MOLD, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2592
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画150の共通の場（架空の焼き物10,000個、乱数 seed 2589）"


def approx_pass(t, a=SD_A, b=SD_B):
    """近い値の式（足した物差し）：仕上がり≒狙い×(1−sd·zd/0.94−sd·zx/0.90) と1次で近づけ、
    仕上がりの標準偏差 σ＝100×sd(t)×√(1/0.94²＋1/0.90²) の左右対称の山の形で ±1mm に入る割合"""
    s = (a + b * t) * TARGET * math.sqrt(1 / (1 - D_MEAN) ** 2 + 1 / (1 - F_MEAN) ** 2)
    return math.erf(TARGET * TOL / (s * math.sqrt(2))), s


def at_thickness(P, t, a=SD_A, b=SD_B):
    d, fx, _ = shrink(P, t=t, a=a, b=b)
    fin = finish(MOLD, d, fx)
    ap, s = approx_pass(t, a, b)
    return {"t": float(t), "sd_pt": 100 * float(sd_of(t, a, b)), "fin_mean": float(fin.mean()), "fin_sd": float(fin.std()),
            "fin_q10": float(q_inv(fin, 0.1)), "fin_q90": float(q_inv(fin, 0.9)), "pass": pass_rate(fin),
            "approx_fin_sd": s, "approx_pass": ap}, fin


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()

    # ---- 主な比べ：全部の物を厚さ3mm・20mm に ----
    r3, f3 = at_thickness(P, 3)
    r20, f20 = at_thickness(P, 20)
    out["main"] = {"mold": MOLD, "t3": r3, "t20": r20, "pass_gap_pt": 100 * (r3["pass"] - r20["pass"])}

    # ---- 厚さを並べる（3〜20mm、1mm おき） ----
    by_t = [at_thickness(P, t)[0] for t in range(3, 21)]
    out["by_thickness"] = by_t
    out["approx_max_abs_gap_pt"] = max(abs(100 * (r["approx_pass"] - r["pass"])) for r in by_t)

    # ---- 共通の場の中で厚さごとに取り出す ----
    d, fx, _ = shrink(P)
    fin0 = finish(MOLD, d, fx)
    bins = []
    for lo, hi in ((3, 6), (17, 20)):
        m = (P["t"] >= lo) & (P["t"] <= hi)
        bins.append({"range": f"{lo}-{hi}", "n": int(m.sum()), "pass": pass_rate(fin0[m]), "fin_sd": float(fin0[m].std())})
    bins_1mm = []
    for lo in range(3, 20):
        m = (P["t"] >= lo) & (P["t"] < lo + 1) if lo < 19 else (P["t"] >= lo) & (P["t"] <= lo + 1)
        bins_1mm.append({"lo": lo, "hi": lo + 1, "n": int(m.sum()), "pass": pass_rate(fin0[m])})
    out["field_bins"] = bins
    out["field_bins_1mm"] = bins_1mm
    out["field_all_pass"] = pass_rate(fin0)

    # ---- 確かめ：ばらつきの式の傾き SD_B を半分・2倍 ----
    rob = []
    for bb, name in ((SD_B / 2, "傾き半分（0.000125）"), (SD_B, "傾きそのまま（0.00025）"), (SD_B * 2, "傾き2倍（0.0005）")):
        row = {"variant": name, "sd_b": bb}
        for t in (3, 5, 10, 15, 20):
            r = at_thickness(P, t, b=bb)[0]
            row[f"pass_t{t}"] = r["pass"]
        d_, fx_, _ = shrink(P, b=bb)
        fin_ = finish(MOLD, d_, fx_)
        row["pass_field"] = pass_rate(fin_)
        for lo, hi in ((3, 6), (17, 20)):
            m = (P["t"] >= lo) & (P["t"] <= hi)
            row[f"pass_field_{lo}_{hi}"] = pass_rate(fin_[m])
        rob.append(row)
    out["robust_slope"] = rob

    # ---- 場を作り直す（seed 2592×100＋k） ----
    refield = []
    for k in range(1, 6):
        Q = make_field(seed=NO * 100 + k)
        refield.append({"seed": NO * 100 + k, "pass_t3": at_thickness(Q, 3)[0]["pass"], "pass_t20": at_thickness(Q, 20)[0]["pass"]})
    out["refield"] = refield
    out["refield_range"] = {"pass_t3_min": min(r["pass_t3"] for r in refield), "pass_t3_max": max(r["pass_t3"] for r in refield),
                            "pass_t20_min": min(r["pass_t20"] for r in refield), "pass_t20_max": max(r["pass_t20"] for r in refield)}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_thickness.csv", by_t)
    wcsv(RES / "robust_slope.csv", rob)
    wcsv(RES / "refield.csv", refield)
    wcsv(DATA / "field_bins_1mm.csv", bins_1mm)
    edges = np.round(np.arange(96.0, 104.0001, 0.2), 1)
    h3, _ = np.histogram(f3, edges); h20, _ = np.histogram(f20, edges)
    wcsv(DATA / "hist_finish.csv", [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "n_t3": int(h3[i]), "n_t20": int(h20[i])}
                                    for i in range(len(h3))])

    # ---- 図1：厚さ3mm と20mm の仕上がり ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(f3, bins=edges, color=BLUE, alpha=0.75, label=f"全部 厚さ3mm（入る {100 * r3['pass']:.2f}%）")
    ax.hist(f20, bins=edges, color=ORANGE, alpha=0.6, label=f"全部 厚さ20mm（入る {100 * r20['pass']:.2f}%）")
    for x in (99, 101):
        ax.axvline(x, color=INK, lw=1, ls="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.text(101.08, ax.get_ylim()[1] * 0.95, "許容差 99〜101mm", fontsize=8.5, va="top")
    ax.set_xlabel("仕上がり（縦、mm）"); ax.set_ylabel("物の数（10,000個のうち）")
    ax.legend(frameon=True, facecolor="white", edgecolor="white", framealpha=1, fontsize=9, loc="upper left")
    ax.set_title("同じ型・同じ平均の縮みでも、厚い物は仕上がりが広く散る")
    save(fig, f"a{NO}_finish_hist.png", SRC + "。型118.2033mm、振れは同じで厚さだけを3mm・20mm にした")

    # ---- 図2：厚さごとの入る割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ts = [r["t"] for r in by_t]
    ax.plot(ts, [100 * r["pass"] for r in by_t], "o-", color=BLUE, ms=4, label="場で数えた（全部をその厚さに）")
    ax.plot(ts, [100 * r["approx_pass"] for r in by_t], "--", color=INK, lw=1, label="近い値の式（1次で近づけた）")
    xb = [(b["lo"] + b["hi"]) / 2 for b in bins_1mm]
    ax.plot(xb, [100 * b["pass"] for b in bins_1mm], "s", color=ORANGE, ms=4, label="共通の場を1mm ごとに取り出した")
    for r in (r3, r20):
        ax.annotate(f"{100 * r['pass']:.2f}%", (r["t"], 100 * r["pass"]), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=9)
    ax.set_xlabel("厚さ（mm）"); ax.set_ylabel("許容差±1%に入る割合（%）")
    ax.set_ylim(0, 100); ax.set_xticks(range(3, 21))
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("1つの縮む割合で作った型では、厚いほど入る割合が下がる")
    save(fig, f"a{NO}_pass_by_thickness.png", SRC + "。縮みの標準偏差＝0.002＋0.00025×厚さ")

    # ---- 図3：ばらつきの式の傾きを変える ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(5); w = 0.26
    cols = [LIGHT, BLUE, ORANGE]
    for j, row in enumerate(rob):
        v = [100 * row[f"pass_t{t}"] for t in (3, 5, 10, 15, 20)]
        ax.bar(x + (j - 1) * w, v, w, color=cols[j], label=row["variant"])
        for xi, vv in zip(x, v):
            ax.text(xi + (j - 1) * w, vv + 1.2, f"{vv:.1f}", ha="center", fontsize=7.2)
    ax.set_xticks(x); ax.set_xticklabels([f"{t}mm" for t in (3, 5, 10, 15, 20)])
    ax.set_xlabel("厚さ（全部の物をその厚さに）"); ax.set_ylabel("許容差±1%に入る割合（%）")
    ax.set_ylim(0, 112); ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
    ax.set_title("ばらつきの式の傾きを変えても、厚いほど入る割合が下がる")
    save(fig, f"a{NO}_slope_check.png", SRC + "。縮みの標準偏差＝0.002＋傾き×厚さ")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
