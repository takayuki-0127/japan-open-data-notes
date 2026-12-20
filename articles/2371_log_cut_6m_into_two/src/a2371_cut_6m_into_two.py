"""2371 6mの丸太を3mの2本に切ってから細い方の端で測ると、本当の体積との差は何%縮むのか？（丸太の体積）

企画131の共通の場（場の種2361）の丸太5,000本の長さを全部6mに置きかえる（元の太さ・細くなる量・r は同じ。細い方の端＝D0−t×6）。
切る前：細い方の端 D(6) の円柱×6m。切ったあと：元側 0〜3m は D(3) の円柱×3m、先側 3〜6m は D(6) の円柱×3m。
本当の体積は切る前と同じ（切り代は置かない）。合計どうしのずれ（主）と、縮んだ割合＝1−切ったあとのずれ÷切る前のずれ を数える。
確かめ：3本（2m×3）・6本（1m×6）に切る、4mの丸太を2本（2m×2）に切る。
この場面は場面の乱数を使わない（場面の種2371は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, diam, true_volume, formula_volume, cyl_m3, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2371）。丸太5,000本（企画131の共通の場、乱数 seed 2361）の長さを置きかえた"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def pieces_estimate(D0, t, r, Lc, k):
    """長さ Lc の丸太を同じ長さの k 本に切り、それぞれを細い方の端（先側の端）の太さの円柱で見込んだ合計（m³）"""
    seg = Lc / k
    tot = np.zeros(len(D0))
    for j in range(1, k + 1):
        tot += cyl_m3(diam(D0, t, r, Lc, np.full(len(D0), j * seg)), seg)
    return tot


def run_length(f, length, ks):
    D0, t, r = f["D0"], f["t"], f["r"]
    Lc = np.full(len(D0), float(length))
    v = true_volume(D0, t, r, Lc)
    res = {}
    for k in ks:
        est = pieces_estimate(D0, t, r, Lc, k)
        res[k] = {"est": est, "dev": (est / v - 1) * 100, "total": float((est.sum() / v.sum() - 1) * 100)}
    return v, res


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}

    f = make_field()
    D0, t, r = f["D0"], f["t"], f["r"]
    L6 = np.full(len(D0), 6.0)
    v6, r6 = run_length(f, 6.0, [1, 2, 3, 6])
    # 本当の体積は、元側0〜3mと先側3〜6mの体積の和と同じ（切り代を置かない）
    va = true_volume(D0, t, r, L6, x0=np.zeros(len(D0)), x1=np.full(len(D0), 3.0))
    vb = true_volume(D0, t, r, L6, x0=np.full(len(D0), 3.0), x1=L6)
    vf = formula_volume(D0, t, r, L6)
    before, after = r6[1], r6[2]
    # 切ったあとの2本それぞれのずれ
    est_a = cyl_m3(diam(D0, t, r, L6, np.full(len(D0), 3.0)), 3.0)
    est_b = cyl_m3(D0 - t * 6.0, 3.0)
    main_ = {
        "n_logs": int(len(D0)), "length_m": 6.0,
        "sum_true_m3": float(v6.sum()),
        "max_abs_pieces_sum_minus_whole_m3": float(np.abs(va + vb - v6).max()),
        "max_abs_slice_vs_formula_m3": float(np.abs(v6 - vf).max()),
        "total_before_pct": before["total"], "total_after_pct": after["total"],
        "shrink_pct": float((1 - after["total"] / before["total"]) * 100),
        "ratio_after_over_before": float(after["total"] / before["total"]),
        "per_log_before_pct": summ(before["dev"]), "per_log_after_pct": summ(after["dev"]),
        "per_log_ratio_after_over_before": summ(after["dev"] / before["dev"]),
        "per_log_mean_ratio_of_means": float(after["dev"].mean() / before["dev"].mean()),
        "butt_piece_total_pct": float((est_a.sum() / va.sum() - 1) * 100),
        "top_piece_total_pct": float((est_b.sum() / vb.sum() - 1) * 100),
        "logs_after_smaller_abs": int((np.abs(after["dev"]) < np.abs(before["dev"])).sum()),
        "sum_before_m3": float(before["est"].sum()), "sum_after_m3": float(after["est"].sum()),
    }
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：切る本数、4mの丸太を2本 ----
    v4, r4 = run_length(f, 4.0, [1, 2, 4])
    rob = []
    for k in [1, 2, 3, 6]:
        rob.append({"variant": f"6mを{k}本（{6 / k:g}m×{k}）", "length_m": 6.0, "pieces": k, "piece_m": 6.0 / k,
                    "total_dev_pct": r6[k]["total"], "per_log_mean_pct": float(r6[k]["dev"].mean()),
                    "ratio_to_uncut": float(r6[k]["total"] / r6[1]["total"])})
    for k in [1, 2, 4]:
        rob.append({"variant": f"4mを{k}本（{4 / k:g}m×{k}）", "length_m": 4.0, "pieces": k, "piece_m": 4.0 / k,
                    "total_dev_pct": r4[k]["total"], "per_log_mean_pct": float(r4[k]["dev"].mean()),
                    "ratio_to_uncut": float(r4[k]["total"] / r4[1]["total"])})
    out["robust"] = rob
    out["sum_true_4m_m3"] = float(v4.sum())
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2371_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as fo:
        ks = list(rob[0].keys()); fo.write(",".join(ks) + "\n")
        for x in rob:
            fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "logs_6m_cut.csv", "w", encoding="utf-8") as fo:
        fo.write("log,D0_cm,taper_cm_per_m,r,d_small_6m_cm,d_at_3m_cm,true_m3,est_uncut_m3,est_two_pieces_m3,dev_uncut_pct,dev_two_pieces_pct\n")
        d3 = diam(D0, t, r, L6, np.full(len(D0), 3.0))
        for i in range(len(D0)):
            fo.write(f"{i + 1},{D0[i]:.6f},{t[i]:.6f},{r[i]:.6f},{D0[i] - 6 * t[i]:.6f},{d3[i]:.6f},{v6[i]:.6f},"
                     f"{before['est'][i]:.6f},{after['est'][i]:.6f},{before['dev'][i]:.6f},{after['dev'][i]:.6f}\n")

    # ---- 図1：切る前と切ったあと（合計どうし） ----
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    vals = [main_["total_before_pct"], main_["total_after_pct"]]
    ax.bar([0, 1], vals, color=[ORANGE, BLUE], width=0.5)
    for i, vv in enumerate(vals):
        ax.text(i, vv - 0.3, f"{vv:.4f}%", ha="center", va="top", fontsize=10)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["切らずに6mのまま\n細い方の端で測る", "3mの2本に切って\nそれぞれの細い方の端で測る"], fontsize=9.5)
    ax.set_ylim(-17, 0.8); ax.set_ylabel("5,000本の合計のずれ（%）")
    ax.set_title(f"2本に切ると、ずれは {main_['shrink_pct']:.2f}% 縮む")
    save(fig, "a2371_before_after.png", SRC + "（全部6m）。本当の体積は切る前と同じ（切り代なし）")

    # ---- 図2：1本の長さとずれ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ks6 = [1, 2, 3, 6]
    x6 = [6.0 / k for k in ks6]
    tv = [r6[k]["total"] for k in ks6]
    ax.plot(x6, tv, "o-", color=BLUE, lw=1.5, label="6mの丸太を1・2・3・6本に切る")
    ax.plot(x6, [r6[1]["total"] / k for k in ks6], "--", color=GRAY, lw=1.2, label="切る前のずれ÷本数")
    ks4 = [1, 2, 4]
    ax.plot([4.0 / k for k in ks4], [r4[k]["total"] for k in ks4], "s-", color=ORANGE, lw=1.3,
            label="4mの丸太を1・2・4本に切る")
    for xx, vv in zip(x6, tv):
        ax.text(xx - 0.12, vv - 0.25, f"{vv:.2f}%", fontsize=8.5, color=BLUE, va="top")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks([1, 2, 3, 4, 6])
    ax.set_xlim(6.4, 0.6); ax.set_ylim(-16, 0.6)
    ax.set_xlabel("切ったあとの1本の長さ（m）"); ax.set_ylabel("5,000本の合計のずれ（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("ずれは1本の長さにほぼ比例して縮むが、0にはならない")
    save(fig, "a2371_pieces.png", SRC + "。6mと4mの丸太を同じ長さに切り、それぞれの細い方の端で測った")

    # ---- 図3：1本ごとの切る前と切ったあと ----
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.scatter(before["dev"], after["dev"], s=4, color=BLUE, alpha=0.35, lw=0, label="丸太1本ごと（5,000本）")
    lim = min(before["dev"].min(), after["dev"].min()) * 1.05
    xx = np.array([lim, 0])
    ax.plot(xx, xx, color=GRAY, lw=1.0, label="切る前と同じ")
    ax.plot(xx, xx / 2, "--", color=ORANGE, lw=1.2, label="切る前の半分")
    ax.set_xlim(lim, 0); ax.set_ylim(lim, 0)
    ax.set_xlabel("切る前（6mのまま）のずれ（%）"); ax.set_ylabel("3mの2本に切ったあとのずれ（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1本ごとに見ても、ほぼ半分になる")
    save(fig, "a2371_per_log.png", SRC + "（全部6m）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
