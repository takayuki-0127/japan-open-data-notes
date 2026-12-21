"""2584 見える所にいる数だけを数えると、隠れる場所に入った食べられる側の分で、谷を本当より何倍深く見るのか？（箱庭の生き物）

企画149の共通の場（場の種2577）に、隠れる場所2割（2582 と同じ置き方：1匹ずつ0.2の確率で入る、入れるのは50匹まで）を足す。
見える数＝その日の終わりの食べられる側の数−その日隠れた数。本当の数で山・谷の日を決め、その日の見える数と比べる。
谷の日の本当÷見える、山の日の本当÷見える、開き（山の平均÷谷の平均）の見える÷本当を、式の1本と1匹ずつ（種2584）の回ごとで数える。
確かめ：見える数で山・谷の日を見つけ直す、隠れる場所に入れる数の上限をなくす、隠れる場所10%。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, wave, gone_day, field_check, FIELD_EXPECTED, FIELD_SEED, HIDE_SPOTS, q_inv, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2584
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画149の共通の場に隠れる場所を置いた場"


def trough_days(x, pk):
    return np.array([a + int(np.argmin(x[a:b + 1])) for a, b in zip(pk[:-1], pk[1:])], dtype=int)


def compare_one(x, v):
    """本当の数 x で山・谷の日を決め、その日の見える数 v と比べる。見える数で見つけ直した開きも返す"""
    w = wave(x)
    if w["n_peaks"] < 2:
        return None
    pk = w["peak_days"]; td = trough_days(x, pk)
    tt, vt = x[td].mean(), v[td].mean()
    tp, vp = x[pk].mean(), v[pk].mean()
    wv = wave(v)
    return {"n_peaks": int(w["n_peaks"]), "trough_true": float(tt), "trough_vis": float(vt),
            "trough_true_over_vis": float(tt / vt) if vt > 0 else np.inf,
            "peak_true": float(tp), "peak_vis": float(vp), "peak_true_over_vis": float(tp / vp) if vp > 0 else np.inf,
            "ratio_true": float(tp / tt), "ratio_vis": float(vp / vt) if vt > 0 else np.inf,
            "ratio_vis_over_true": float((vp / vt) / (tp / tt)) if vt > 0 else np.inf,
            "hidden_share_trough": float(1 - vt / tt), "hidden_share_peak": float(1 - vp / tp),
            "ratio_vis_refound": float(wv["ratio"]), "period_true": float(w["period"]), "period_vis_refound": float(wv["period"])}


def sto_block(seed, hide, spots):
    s = simulate(seed=seed, hide=hide, hide_spots=spots)
    N, V = s["N"], s["vis"]
    alive = gone_day(N) < 0
    res = []
    for j in np.nonzero(alive)[0]:
        c = compare_one(N[:, j], V[:, j])
        if c is not None:
            c["run"] = int(j + 1)
            res.append(c)
    keys = ["trough_true_over_vis", "peak_true_over_vis", "ratio_true", "ratio_vis", "ratio_vis_over_true",
            "hidden_share_trough", "hidden_share_peak", "ratio_vis_refound"]
    summ = {"runs_alive": int(alive.sum()), "runs_used": len(res)}
    for k in keys:
        a = np.array([r[k] for r in res])
        summ[k + "_median"] = float(np.median(a))
        summ[k + "_q10"] = float(q_inv(a, 0.1)); summ[k + "_q90"] = float(q_inv(a, 0.9))
        summ[k + "_inf_runs"] = int(np.isinf(a).sum())
    summ["runs_vis_deeper_trough_pct"] = float(100 * np.mean([r["trough_true_over_vis"] > 1 for r in res]))
    summ["runs_ratio_vis_gt_true_pct"] = float(100 * np.mean([r["ratio_vis_over_true"] > 1 for r in res]))
    return summ, res


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    settings = [("隠れる場所2割（50匹まで）", 0.20, HIDE_SPOTS), ("隠れる場所2割・入れる数の上限なし", 0.20, 1e12),
                ("隠れる場所10%（25匹まで）", 0.10, HIDE_SPOTS)]
    det_rows, sto_rows, dets, runs_main = [], [], {}, None
    for label, hide, spots in settings:
        d = simulate(det=True, hide=hide, hide_spots=spots)
        dets[label] = d
        c = compare_one(d["N"][:, 0], d["vis"][:, 0])
        c.update({"label": label, "hide": hide})
        det_rows.append(c)
        sm, res = sto_block(NO, hide, spots)
        sm.update({"label": label, "hide": hide, "seed": NO})
        sto_rows.append(sm)
        if runs_main is None:
            runs_main = res
        print(label, round(time.time() - t0, 1))
    out["main"] = {"det": det_rows[0], "sto": sto_rows[0]}
    out["det_by_setting"] = det_rows
    out["sto_by_setting"] = sto_rows
    print("calc", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows_, ks=None):
        with open(path, "w", encoding="utf-8") as f:
            ks = ks or list(rows_[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows_:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "det_by_setting.csv", det_rows,
         ["label", "hide", "n_peaks", "trough_true", "trough_vis", "trough_true_over_vis", "peak_true", "peak_vis",
          "peak_true_over_vis", "ratio_true", "ratio_vis", "ratio_vis_over_true", "hidden_share_trough", "hidden_share_peak",
          "ratio_vis_refound", "period_true", "period_vis_refound"])
    wcsv(RES / "sto_by_setting.csv", sto_rows, ["label", "hide", "seed"] + [k for k in sto_rows[0] if k not in ("label", "hide", "seed")])
    wcsv(DATA / "runs_hide20.csv", runs_main,
         ["run", "n_peaks", "trough_true", "trough_vis", "trough_true_over_vis", "peak_true", "peak_vis", "peak_true_over_vis",
          "ratio_true", "ratio_vis", "ratio_vis_over_true"])
    d = dets[settings[0][0]]
    wcsv(DATA / "det_true_vis.csv", [{"day": t, "N_true": float(d["N"][t, 0]), "N_vis": float(d["vis"][t, 0]),
                                      "hidden": float(d["S"][t, 0])} for t in range(1001)])

    # ---- 図1：式の1本の本当と見える数 ----
    x, v = d["N"][:, 0], d["vis"][:, 0]
    pk = wave(x)["peak_days"]; td = trough_days(x, pk)
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    days = np.arange(1001)
    ax.plot(days, x, color=GRAY, lw=2, label="本当の数（隠れた分も入れる）")
    ax.plot(days, v, color=BLUE, lw=1.6, label="見える数（隠れた分を除く）")
    ax.plot(td, x[td], "o", color=INK, ms=4, label="谷の日（本当の数で決めた）")
    ax.plot(td, v[td], "o", color=BLUE, ms=4)
    dm = det_rows[0]
    ax.set_xlim(0, 1000); ax.set_ylim(0, 900)
    ax.set_xlabel("日目"); ax.set_ylabel("食べられる側（匹）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"式の1本：谷の日の平均 本当{dm['trough_true']:.1f}・見える{dm['trough_vis']:.1f}（{dm['trough_true_over_vis']:.3f}倍）")
    save(fig, f"a{NO}_det_true_vis.png", SRC + "。式の1本（乱数を使わない）")

    # ---- 図2：数の大きさと隠れた割合（式の1本） ----
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    m = x[1:] > 0
    share = d["S"][1:, 0][m] / x[1:][m]
    ax.scatter(x[1:][m], 100 * share, s=5, color=BLUE, alpha=0.6, label="式の1本の各日")
    xx = np.linspace(max(1, x[1:][m].min()), x.max(), 300)
    ax.plot(xx, 100 * np.minimum(0.2 * xx, 50) / xx, color=INK, lw=1, ls="--", label="目安：min(0.2×数, 50)÷数")
    ax.axvline(250, color=GRAY, lw=1, ls=":")
    ax.text(262, 27.3, "250匹より多いと50匹でいっぱい", fontsize=8.5, color=INK, va="top")
    ax.text(15, 28.6, "谷では2割を少し超える（隠れる数は食べられる前の数で決まり、\n割る数はその日の終わりの数のため）", fontsize=8, color=INK, va="top")
    ax.set_xlabel("その日の終わりの食べられる側（匹）"); ax.set_ylabel("隠れていた割合（%）")
    ax.set_ylim(0, 29); ax.set_xlim(0, None)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("数が少ない谷では約2割が隠れ、多い山では隠れる割合が小さい")
    save(fig, f"a{NO}_hidden_share.png", SRC + "。隠れる場所2割（50匹まで）、式の1本")

    # ---- 図3：置き方ごとの谷・山・開き ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    lab = ["2割\n（50匹まで）", "2割\n（上限なし）", "10%\n（25匹まで）"]
    xs = np.arange(3); w = 0.26
    for ax, src, tt in [(axes[0], "det", "式の1本"), (axes[1], "sto", "1匹ずつ（回ごとの中央値）")]:
        if src == "det":
            a = [r["trough_true_over_vis"] for r in det_rows]; b = [r["peak_true_over_vis"] for r in det_rows]
            c = [r["ratio_vis_over_true"] for r in det_rows]
        else:
            a = [r["trough_true_over_vis_median"] for r in sto_rows]; b = [r["peak_true_over_vis_median"] for r in sto_rows]
            c = [r["ratio_vis_over_true_median"] for r in sto_rows]
        for off, vals, col, ll in [(-w, a, BLUE, "谷の日：本当÷見える"), (0, b, LIGHT, "山の日：本当÷見える"),
                                   (w, c, ORANGE, "開き：見える÷本当")]:
            ax.bar(xs + off, vals, w, color=col, label=ll)
            for xi, vv in zip(xs + off, vals):
                ax.text(xi, vv + 0.01, f"{vv:.3f}", ha="center", fontsize=7.5)
        ax.axhline(1, color=GRAY, lw=1, ls=":")
        ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=9); ax.set_title(tt, fontsize=11)
        ax.set_ylim(0.9, 1.4)
    axes[0].set_ylabel("倍（点線は1倍：違いなし）")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("入れる数に上限があると谷だけ深く見え、開きが広がる", y=1.02, fontsize=12)
    fig.tight_layout()
    save(fig, f"a{NO}_by_setting.png", SRC + "。1匹ずつは seed 2584 の1,000回のうち食べられる側が1,000日いた回。縦軸は0.9から", y=-0.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
