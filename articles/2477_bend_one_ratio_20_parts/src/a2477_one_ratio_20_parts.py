"""2477 20種の部品の切る長さを1つの伸びの割合で決めると、仕上がりの許容差に入らない部品は何種あるのか？（曲げの伸び）

企画140の共通の場（場の種2469）の20種・10,000個ずつの乱数を使う。
「1つの伸びの割合」＝P01 の伸びの分 D÷厚さ t（1.8344）。各部品の伸びの分をこの割合×その部品の厚さと置いて切る長さを出し、
呼びのずれ（仕上がり−図面）が ±0.5mm を超える部品の種の数と、10,000個のうち許容差を外れる割合を数える。
場面の乱数は使わない（場面の種2477は使わない）。場の作り直しは make_field(seed=247701〜247705)。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, finished, cut_length, bend_ded, k_true, field_check, q_inv, FIELD_EXPECTED, TOL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2477）。企画140の共通の場（乱数 seed 2469）"


def ratio90(r, t):
    """90度の伸びの分の割合 D÷t（r/t だけで決まる）"""
    return float(bend_ded(90.0, r, t) / t)


def eval_ratio(parts, zt, zp, c, tol=TOL):
    """割合 c で切る長さを決めたときの部品ごとの値"""
    rows = []
    for i, p in enumerate(parts):
        S = float(np.sum(p["F"]))
        Lc = cut_length(p, "ded", ded=c * p["t"])
        err = Lc - cut_length(p)                               # 呼びのずれ（仕上がり−図面）
        tot = finished(p, zt[i], zp[i], L=Lc).sum(1) - S       # 10,000個の仕上がり−図面
        tot0 = finished(p, zt[i], zp[i]).sum(1) - S            # 本当の切る長さ（共通の場）
        rows.append({"part": p["name"], "n": p["n"], "t": p["t"], "r": p["r"], "r_over_t": p["r"] / p["t"],
                     "ded_true": float(bend_ded(90.0, p["r"], p["t"])), "ded_by_ratio": c * p["t"],
                     "ratio_true": ratio90(p["r"], p["t"]),
                     "err_per_bend": float(bend_ded(90.0, p["r"], p["t"]) - c * p["t"]), "err_nominal": float(err),
                     "nominal_out": bool(abs(err) > tol),
                     "out_pct": float(100 * (np.abs(tot) > tol).mean()), "out_n": int((np.abs(tot) > tol).sum()),
                     "out_pct_true_cut": float(100 * (np.abs(tot0) > tol).mean()), "out_n_true_cut": int((np.abs(tot0) > tol).sum()),
                     "mean_err_sim": float(tot.mean())})
    return rows


def summary(rows):
    return {"n_nominal_out": int(sum(r["nominal_out"] for r in rows)),
            "nominal_out_parts": [r["part"] for r in rows if r["nominal_out"]],
            "n_majority_out": int(sum(r["out_pct"] > 50 for r in rows)),
            "pieces_out": int(sum(r["out_n"] for r in rows)),
            "err_min": min(r["err_nominal"] for r in rows), "err_max": max(r["err_nominal"] for r in rows)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()
    p1 = parts[0]
    c = ratio90(p1["r"], p1["t"])
    rows = eval_ratio(parts, zt, zp, c)
    s = summary(rows)
    base_out = int(sum(r["out_n_true_cut"] for r in rows))
    out["main"] = {"ratio_P01": c, "k_P01": float(k_true(2.0, 2.0)), **s, "pieces_out_true_cut": base_out, "pieces_out_ratio_to_true": s["pieces_out"] / base_out,
                   "pieces_total": 20 * zt.shape[1], "parts": rows}
    print("main", s, round(time.time() - t0, 2))

    # ---- 確かめ ----
    rob = []
    srcs = [("P01 の割合（主な置き方）", c)]
    for nm in ("P03", "P06", "P07", "P18"):
        p = next(q for q in parts if q["name"] == nm)
        srcs.append((f"{nm} の割合（r/t {p['r'] / p['t']:.3g}）", ratio90(p["r"], p["t"])))
    srcs.append(("20種の割合の真ん中", float(np.median([ratio90(p["r"], p["t"]) for p in parts]))))
    for name, cc in srcs:
        ss = summary(eval_ratio(parts, zt, zp, cc))
        rob.append({"variant": name, "kind": "ratio", "seed": 2469, "ratio": cc, "tol": TOL, **{k: v for k, v in ss.items() if k != "nominal_out_parts"},
                    "nominal_out_parts": " ".join(ss["nominal_out_parts"])})
    for tol in (0.3, 1.0):
        ss = summary(eval_ratio(parts, zt, zp, c, tol=tol))
        rob.append({"variant": f"許容差 ±{tol}mm", "kind": "tol", "seed": 2469, "ratio": c, "tol": tol,
                    **{k: v for k, v in ss.items() if k != "nominal_out_parts"}, "nominal_out_parts": " ".join(ss["nominal_out_parts"])})
    for k in range(1, 6):
        sd = 2477 * 100 + k
        pp, zt2, zp2 = make_field(seed=sd)
        ss = summary(eval_ratio(pp, zt2, zp2, c))
        rob.append({"variant": f"場を作り直す（seed {sd}）", "kind": "seed", "seed": sd, "ratio": c, "tol": TOL,
                    **{k2: v for k2, v in ss.items() if k2 != "nominal_out_parts"}, "nominal_out_parts": " ".join(ss["nominal_out_parts"]),
                    "n_same_rt_as_P01": int(sum(abs(p["r"] / p["t"] - 1.0) < 1e-12 for p in pp))})
    for r in rob:
        r.setdefault("n_same_rt_as_P01", int(sum(abs(p["r"] / p["t"] - 1.0) < 1e-12 for p in parts)))
    out["robust"] = rob
    # 割合 D÷t は r/t だけで決まる（式の確かめ）：r/t が同じで厚さの違う組で同じ値になるか
    chk = [{"r_over_t": rt, "ratios": [ratio90(rt * t, t) for t in (0.5, 2.0, 6.0)]} for rt in (0.5, 1.0, 2.0, 4.0)]
    out["ratio_depends_only_on_rt"] = {"cases": chk,
                                       "max_abs_diff": float(max(max(x["ratios"]) - min(x["ratios"]) for x in chk))}
    print("robust", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2477_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_part.csv", rows)
    wcsv(RES / "robust.csv", rob)
    rr = np.linspace(0.25, 10, 40)
    curve = [{"r_over_t": float(x), "ratio_D_over_t": ratio90(x * 2.0, 2.0)} for x in rr]
    wcsv(DATA / "ratio_curve.csv", curve)

    # ---- 図1：部品ごとの呼びのずれ ----
    names = [r["part"] for r in rows]
    errs = np.array([r["err_nominal"] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 4.6))
    cols = [ORANGE if r["nominal_out"] else BLUE for r in rows]
    ax.bar(range(20), errs, color=cols, width=0.65)
    ax.axhspan(-TOL, TOL, color=LIGHT, alpha=0.5, zorder=0)
    ax.axhline(0, color=INK, lw=0.8)
    for i, v in enumerate(errs):
        ax.text(i, v + (0.25 if v >= 0 else -0.25), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
    ax.set_xticks(range(20)); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("仕上がり−図面（mm、呼びの厚さ）")
    ax.set_ylim(errs.min() - 1.6, errs.max() + 1.6)
    ax.set_title(f"置いた20種に P01 の割合（D÷t＝{c:.4f}）を当てると、{s['n_nominal_out']}種が ±0.5mm を外れる")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="±0.5mm を外れる"), Patch(color=BLUE, label="±0.5mm に入る"),
                       Patch(color=LIGHT, alpha=0.5, label="許容差 ±0.5mm")], loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2477_err_by_part.png", SRC)

    # ---- 図2：割合 D÷t は r/t で決まる ----
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(rr, [x["ratio_D_over_t"] for x in curve], color=GRAY, lw=1.5, label="90度の D÷t（r/t で決まる）")
    ax.axhline(c, color=ORANGE, lw=1.2, ls="--", label=f"P01 の割合 {c:.4f}（r/t＝1）")
    rts = np.array([r["r_over_t"] for r in rows]); rat = np.array([r["ratio_true"] for r in rows])
    ax.scatter(rts, rat, color=BLUE, s=36, zorder=3, label="20種の部品（本当の割合）")
    seen = {}
    for r in rows:
        key = round(r["r_over_t"], 6)
        seen.setdefault(key, []).append(r["part"])
    low = sorted(k for k in seen if k <= 1.5)
    for j, key in enumerate(low):          # r/t の小さい所は点が混むので、右下に引き出して書く
        ax.annotate(f"{'・'.join(seen[key])}（r/t {key:.3g}）", (key, ratio90(key * 2.0, 2.0)), xytext=(3.2, 1.25 - 0.24 * j),
                    textcoords="data", fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6, relpos=(0, 0.5)))
    for key in seen:
        if key > 1.5:
            below = abs(key - 8 / 3) < 1e-6        # P05 は P07・P20 と近いので下に書く
            ax.annotate("・".join(seen[key]), (key, ratio90(key * 2.0, 2.0)), xytext=(8, -14) if below else (-8, 6),
                        textcoords="offset points", fontsize=8, ha="left" if below else "right")
    ax.set_xlabel("内側の丸み÷板の厚さ（r/t）")
    ax.set_ylabel("伸びの分÷厚さ（D÷t、90度）")
    ax.set_xlim(0, 10.5); ax.set_ylim(0, max(rat.max(), c) * 1.25)
    ax.set_title("部品ごとの本当の割合（点）と、1つに決めた割合（破線）")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2477_ratio_vs_rt.png", SRC)

    # ---- 図3：確かめ（外れる種の数） ----
    fig, ax = plt.subplots(figsize=(9, 5))
    labs = [r["variant"] for r in rob]
    vals = [r["n_nominal_out"] for r in rob]
    colr = [ORANGE if i == 0 else (BLUE if r["kind"] == "ratio" else (GREEN if r["kind"] == "tol" else GRAY)) for i, r in enumerate(rob)]
    y = np.arange(len(rob))[::-1]
    ax.barh(y, vals, color=colr, height=0.6)
    for yy, v in zip(y, vals):
        ax.text(v + 0.2, yy, f"{v}種", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=9)
    ax.set_xlim(0, 21); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xlabel("呼びのずれが許容差を外れる部品の数（20種のうち）")
    ax.set_title("割合の決め方・許容差・場を変えても、多くの種が外れる")
    save(fig, "a2477_robust.png", SRC)

    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
