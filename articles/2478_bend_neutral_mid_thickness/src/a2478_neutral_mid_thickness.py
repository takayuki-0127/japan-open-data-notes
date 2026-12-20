"""2478 曲げても長さの変わらない位置を板の厚さの真ん中と置くと、本当の位置とのずれで、1か所あたりの切る長さは何mm違うのか？（曲げの伸び）

企画140の共通の場（場の種2469）の20種・10,000個ずつの乱数を使う。
長さの変わらない位置を k＝0.5（板の厚さの真ん中）に固定して出した切る長さ（cut_length(p, "k", k=0.5)）を、
本当の位置 k_true(r/t) で出した切る長さと比べる。1か所あたりの差＝角度(rad)×(0.5−k)×t（式どおり）。
場面の乱数は使わない（場面の種2478は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, finished, cut_length, bend_ded, arc_len, k_true, field_check, q_inv, FIELD_EXPECTED, TOL,
                    T_LIST, K_INF, K_RATE, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2478）。企画140の共通の場（乱数 seed 2469）"
K_MID = 0.5


def per_bend(r, t, amp=None, ang=90.0):
    """k を 0.5 と置いたときの、1か所あたりの切る長さの差（長く切る分、mm）。
    amp を与えると、本当の位置を k = 0.5 − amp·exp(−0.5·r/t) と置き直した場合（確かめ）"""
    if amp is None:
        return float(arc_len(ang, r, t, K_MID) - arc_len(ang, r, t))
    k = K_INF - amp * np.exp(-K_RATE * r / t)
    return float(np.deg2rad(ang) * (K_MID - k) * t)


def spread(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q00135": float(q_inv(x, 0.00135)), "q99865": float(q_inv(x, 0.99865)),
            "min": float(x.min()), "max": float(x.max())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()

    rows = []
    for i, p in enumerate(parts):
        S = float(np.sum(p["F"]))
        Lm = cut_length(p, "k", k=K_MID)
        Lt = cut_length(p)
        tot_m = finished(p, zt[i], zp[i], L=Lm).sum(1) - S
        tot_t = finished(p, zt[i], zp[i]).sum(1) - S
        pb = per_bend(p["r"], p["t"])
        rows.append({"part": p["name"], "n": p["n"], "t": p["t"], "r": p["r"], "r_over_t": p["r"] / p["t"],
                     "k_true": float(k_true(p["r"], p["t"])), "per_bend": pb,
                     "per_bend_formula": float(np.pi / 2 * (K_MID - k_true(p["r"], p["t"])) * p["t"]),
                     "per_part": float(Lm - Lt), "nominal_out": bool(abs(Lm - Lt) > TOL),
                     "mean_err_sim": float(tot_m.mean()),
                     "out_pct_k05": float(100 * (np.abs(tot_m) > TOL).mean()), "out_n_k05": int((np.abs(tot_m) > TOL).sum()),
                     "out_pct_true": float(100 * (np.abs(tot_t) > TOL).mean()), "out_n_true": int((np.abs(tot_t) > TOL).sum())})
    p1 = parts[0]
    tot1 = finished(p1, zt[0], zp[0], L=cut_length(p1, "k", k=K_MID)).sum(1) - 100.0
    pbs = np.array([r["per_bend"] for r in rows]); pps = np.array([r["per_part"] for r in rows])
    out["main"] = {
        "P01": {"k_true": float(k_true(2.0, 2.0)), "k_mid": K_MID, "arc_true": float(arc_len(90, 2, 2)), "arc_mid": float(arc_len(90, 2, 2, K_MID)),
                "ded_true": float(bend_ded(90, 2, 2)), "ded_mid": float(bend_ded(90, 2, 2, K_MID)),
                "cut_true": cut_length(p1), "cut_mid": cut_length(p1, "k", k=K_MID), "per_bend": rows[0]["per_bend"],
                "per_bend_formula": rows[0]["per_bend_formula"], "finished_minus_drawing": spread(tot1),
                "out_pct": float(100 * (np.abs(tot1) > TOL).mean())},
        "per_bend_min": float(pbs.min()), "per_bend_min_part": rows[int(pbs.argmin())]["part"],
        "per_bend_max": float(pbs.max()), "per_bend_max_part": rows[int(pbs.argmax())]["part"],
        "per_part_max": float(pps.max()), "per_part_max_part": rows[int(pps.argmax())]["part"],
        "n_nominal_out": int(sum(r["nominal_out"] for r in rows)), "nominal_out_parts": [r["part"] for r in rows if r["nominal_out"]],
        "pieces_out_k05": int(sum(r["out_n_k05"] for r in rows)), "pieces_out_true": int(sum(r["out_n_true"] for r in rows)),
        "pieces_out_ratio_k05_to_true": int(sum(r["out_n_k05"] for r in rows)) / int(sum(r["out_n_true"] for r in rows)),
        "per_bend_ratio_P14_to_P01": rows[13]["per_bend"] / rows[0]["per_bend"],
        "max_abs_formula_diff": float(max(abs(r["per_bend"] - r["per_bend_formula"]) for r in rows)),
        "parts": rows}
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ ----
    rob = []
    for amp in (0.1, 0.2, 0.3):
        pp = [p["n"] * per_bend(p["r"], p["t"], amp=amp) for p in parts]
        rob.append({"variant": f"k の式の0.2を{amp}に" + ("（共通の場）" if amp == 0.2 else ""), "kind": "amp", "amp": amp, "t": 2.0, "r": 2.0,
                    "k_true_P01": float(K_INF - amp * np.exp(-K_RATE)), "per_bend_P01": per_bend(2.0, 2.0, amp=amp),
                    "per_part_max_20": float(max(pp)), "n_nominal_out_20": int(sum(v > TOL for v in pp))})
    for r in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        rob.append({"variant": f"厚さ2mm・丸み{r:g}mm", "kind": "r", "amp": 0.2, "t": 2.0, "r": r,
                    "k_true_P01": float(k_true(r, 2.0)), "per_bend_P01": per_bend(r, 2.0), "per_part_max_20": None, "n_nominal_out_20": None})
    for t in T_LIST:
        rob.append({"variant": f"丸み2mm・厚さ{t:g}mm", "kind": "t", "amp": 0.2, "t": float(t), "r": 2.0,
                    "k_true_P01": float(k_true(2.0, t)), "per_bend_P01": per_bend(2.0, float(t)), "per_part_max_20": None, "n_nominal_out_20": None})
    out["robust"] = rob
    print("robust", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2478_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join("" if x[k] is None else (f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "by_part.csv", rows)
    wcsv(RES / "robust.csv", rob)
    rr = np.round(np.arange(0.25, 10.001, 0.25), 2)
    curve = [{"r_over_t": float(x), "k_true": float(k_true(x, 1.0)), "k_amp01": float(K_INF - 0.1 * np.exp(-K_RATE * x)),
              "k_amp03": float(K_INF - 0.3 * np.exp(-K_RATE * x)), "per_bend_t2": per_bend(2.0 * x, 2.0)} for x in rr]
    wcsv(DATA / "k_curve.csv", curve)

    # ---- 図1：部品ごとの差（1か所あたり・部品あたり） ----
    names = [r["part"] for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True)
    axes[0].bar(range(20), pbs, color=BLUE, width=0.65)
    for i, v in enumerate(pbs):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
    axes[0].set_ylabel("1か所あたり（mm）"); axes[0].set_ylim(0, pbs.max() * 1.2)
    axes[0].set_title("k＝0.5 と置いて切ると長くなる分（仕上がり−図面、呼びの厚さ）")
    cols = [ORANGE if r["nominal_out"] else BLUE for r in rows]
    axes[1].bar(range(20), pps, color=cols, width=0.65)
    axes[1].axhline(TOL, color=INK, lw=0.8, ls="--")
    for i, v in enumerate(pps):
        axes[1].text(i, v + 0.1, f"{v:.3f}", ha="center", fontsize=6.8, bbox=dict(fc="white", ec="none", pad=0.4))
    axes[1].set_ylabel("部品あたり（mm）"); axes[1].set_ylim(0, pps.max() * 1.15)
    axes[1].set_xticks(range(20)); axes[1].set_xticklabels(names, fontsize=8.5)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Patch(color=ORANGE, label="部品あたり0.5mm を超える"), Patch(color=BLUE, label="0.5mm 以下"),
                            Line2D([], [], color=INK, lw=0.8, ls="--", label="許容差 0.5mm")],
                   loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=8.5, frameon=False)
    save(fig, "a2478_by_part.png", SRC)

    # ---- 図2：丸み・厚さを変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rv = [x for x in rob if x["kind"] == "r"]; tv = [x for x in rob if x["kind"] == "t"]
    axes[0].plot([x["r"] for x in rv], [x["per_bend_P01"] for x in rv], "o-", color=BLUE)
    for x in rv:
        axes[0].annotate(f"{x['per_bend_P01']:.4f}", (x["r"], x["per_bend_P01"]), xytext=(4, 5), textcoords="offset points", fontsize=8)
    axes[0].set_xlabel("内側の丸み（mm、厚さ2mm）"); axes[0].set_ylabel("1か所あたりの差（mm）")
    axes[0].set_title("丸みが大きいほど差は小さい"); axes[0].set_ylim(0, 0.65); axes[0].set_xlim(0, 9)
    axes[1].plot([x["t"] for x in tv], [x["per_bend_P01"] for x in tv], "o-", color=ORANGE)
    for x in tv:
        axes[1].annotate(f"{x['per_bend_P01']:.4f}", (x["t"], x["per_bend_P01"]), xytext=(-4, 6), textcoords="offset points", fontsize=8, ha="right")
    axes[1].set_xlabel("板の厚さ（mm、丸み2mm）"); axes[1].set_ylabel("1か所あたりの差（mm）")
    axes[1].set_title("厚いほど差は大きい"); axes[1].set_ylim(0, max(x["per_bend_P01"] for x in tv) * 1.2); axes[1].set_xlim(0, 6.5)
    save(fig, "a2478_by_r_and_t.png", SRC)

    # ---- 図3：長さの変わらない位置 k ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(rr, [c["k_true"] for c in curve], color=BLUE, lw=2, label="本当の位置（0.5−0.2·exp(−0.5·r/t)、共通の場）")
    ax.plot(rr, [c["k_amp01"] for c in curve], color=GRAY, lw=1.2, ls=":", label="確かめ：0.2を0.1に")
    ax.plot(rr, [c["k_amp03"] for c in curve], color=GRAY, lw=1.2, ls="-.", label="確かめ：0.2を0.3に")
    ax.axhline(K_MID, color=ORANGE, lw=1.5, ls="--", label="厚さの真ん中（k＝0.5）と置く")
    ax.scatter(sorted({r["r_over_t"] for r in rows}), [float(k_true(x, 1.0)) for x in sorted({r["r_over_t"] for r in rows})],
               color=BLUE, s=22, zorder=3, label="20種の部品の r/t")
    ax.set_xlabel("内側の丸み÷板の厚さ（r/t）"); ax.set_ylabel("内側の面から測った位置（厚さに対する割合）")
    ax.set_ylim(0.15, 0.55); ax.set_xlim(0, 10.3)
    ax.set_title("r/t が小さいほど、真ん中（0.5）から離れる")
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    save(fig, "a2478_k_vs_rt.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
