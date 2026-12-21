"""2555 試験の長さを10倍にするごとに切れる力は同じ割合で下がるのか、10cm→1mと1m→10mとでそれぞれ何%下がるのか？（糸の強さ）

企画147の共通の場（場の種2553）：架空の糸10,000本×1cmの区間1,000個。
10cm・50cm・1m・10m の片（重ならずに切り分けた全部の片）の切れる力の平均を出し、
10cm→1m と 1m→10m の下がり方（平均どうしの比−1）を比べる。弱い所を入れない場（with_weak=False）も並べる。
確かめに、1cm〜10m の長さを並べた図、弱い所の割合（1mあたり0.3・1.0）、各糸の先頭の片だけで数える。
場面の乱数は使わない（場面の種2555は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2555）。企画147の共通の場、乱数 seed 2553"
LENGTHS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)   # cm
MAIN_L = (10, 50, 100, 1000)


def means(S, lengths=LENGTHS, head=False):
    return {L: float((pieces(S, L)[:, 0] if head else pieces(S, L)).mean()) for L in lengths}


def drops(m):
    d = lambda a, b: 100 * (1 - m[b] / m[a])
    return {"drop_10cm_1m": d(10, 100), "drop_1m_10m": d(100, 1000), "drop_10cm_10m": d(10, 1000),
            "drop_10cm_50cm": d(10, 50), "drop_50cm_1m": d(50, 100)}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    m_w = means(F["S"])
    m_w_head = means(F["S"], MAIN_L, head=True)
    del F
    G = make_field(with_weak=False)
    m_n = means(G["S"])
    del G
    out["main"] = {
        "with_weak": {"mean": {str(L): m_w[L] for L in MAIN_L}, **drops(m_w),
                      "ratio_drop_1m_10m_over_10cm_1m": drops(m_w)["drop_1m_10m"] / drops(m_w)["drop_10cm_1m"]},
        "no_weak": {"mean": {str(L): m_n[L] for L in MAIN_L}, **drops(m_n),
                    "ratio_drop_1m_10m_over_10cm_1m": drops(m_n)["drop_1m_10m"] / drops(m_n)["drop_10cm_1m"]},
        "with_weak_head_only": {"mean": {str(L): m_w_head[L] for L in MAIN_L}, **drops(m_w_head)},
    }
    rows = [{"length_cm": L, "mean_with_weak": m_w[L], "mean_no_weak": m_n[L]} for L in LENGTHS]
    # 10倍ごとの段（1cm→10cm、10cm→1m、1m→10m）
    steps = []
    for a, b in [(1, 10), (10, 100), (100, 1000)]:
        steps.append({"step": f"{a}cm→{b}cm", "from_cm": a, "to_cm": b,
                      "drop_with_weak": 100 * (1 - m_w[b] / m_w[a]), "drop_no_weak": 100 * (1 - m_n[b] / m_n[a])})
    out["main"]["steps_x10"] = steps
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：弱い所の割合 ----
    rob = [{"variant": "共通の場（主な比べ）", "p": 0.005, **{f"mean_{L}": m_w[L] for L in MAIN_L}, **drops(m_w)},
           {"variant": "各糸の先頭の片だけ", "p": 0.005, **{f"mean_{L}": m_w_head[L] for L in MAIN_L}, **drops(m_w_head)}]
    for name, p in [("弱い所 1mあたり0.3か所（p=0.003）", 0.003), ("弱い所 1mあたり1.0か所（p=0.010）", 0.010)]:
        H = make_field(p=p)
        mm = means(H["S"], MAIN_L); del H
        rob.append({"variant": name, "p": p, **{f"mean_{L}": mm[L] for L in MAIN_L}, **drops(mm)})
    rob.append({"variant": "弱い所なし", "p": 0.0, **{f"mean_{L}": m_n[L] for L in MAIN_L}, **drops(m_n)})
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    with open(RES / "a2555_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "steps_x10.csv", steps)
    wcsv(DATA / "mean_by_length.csv", rows)

    # ---- 図1：長さ（対数）と平均 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    Ls = np.array(LENGTHS)
    ax.plot(Ls, [m_n[L] for L in LENGTHS], "o-", color=GRAY, ms=5, label="弱い所なし（ふだんのばらつきだけ）")
    ax.plot(Ls, [m_w[L] for L in LENGTHS], "o-", color=BLUE, ms=5, label="弱い所あり（共通の場）")
    for L in (10, 100, 1000):
        ax.annotate(f"{m_w[L]:.3f}", (L, m_w[L]), textcoords="offset points", xytext=(-44, -17), fontsize=9, color=BLUE)
        ax.annotate(f"{m_n[L]:.3f}", (L, m_n[L]), textcoords="offset points", xytext=(4, 7), fontsize=9, color=GRAY)
    ax.set_xscale("log"); ax.set_xticks(Ls); ax.set_xticklabels(["1cm", "2", "5", "10cm", "20", "50", "1m", "2", "5", "10m"])
    ax.set_ylim(0, 110); ax.set_xlim(0.8, 1500)
    ax.set_xlabel("片の長さ（対数の目盛り）"); ax.set_ylabel("切れる力の平均（単位「1」）")
    ax.set_title("長さと切れる力の平均")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    save(fig, "a2555_mean_by_length.png", SRC)

    # ---- 図2：10倍ごとの下がり方 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = np.arange(3)
    vw = [s["drop_with_weak"] for s in steps]; vn = [s["drop_no_weak"] for s in steps]
    ax.bar(x - 0.18, vw, width=0.34, color=BLUE, label="弱い所あり")
    ax.bar(x + 0.18, vn, width=0.34, color=GRAY, label="弱い所なし")
    for i in range(3):
        ax.text(x[i] - 0.18, vw[i] + 1, f"{vw[i]:.2f}%", ha="center", fontsize=9)
        ax.text(x[i] + 0.18, vn[i] + 1, f"{vn[i]:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["1cm→10cm", "10cm→1m", "1m→10m"])
    ax.set_ylim(0, 58); ax.set_ylabel("平均の下がり方（%）")
    ax.set_title("長さを10倍にするごとの下がり方は同じでない")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2555_drop_per_x10.png", SRC)

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    labs = ["共通の場", "先頭の片だけ", "弱い所0.3か所/m", "弱い所1.0か所/m", "弱い所なし"]
    a = [r["drop_10cm_1m"] for r in rob]; b = [r["drop_1m_10m"] for r in rob]
    x = np.arange(len(rob))
    ax.bar(x - 0.18, a, width=0.34, color=LIGHT, label="10cm→1m")
    ax.bar(x + 0.18, b, width=0.34, color=ORANGE, label="1m→10m")
    for i in range(len(rob)):
        ax.text(x[i] - 0.18, a[i] + 1, f"{a[i]:.1f}", ha="center", fontsize=8.5)
        ax.text(x[i] + 0.18, b[i] + 1, f"{b[i]:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 65); ax.set_ylabel("平均の下がり方（%）")
    ax.set_title("置き方を変えた確かめ")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2555_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
