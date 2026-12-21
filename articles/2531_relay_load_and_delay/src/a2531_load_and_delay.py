"""2531 中継を通すと1便に積む割合は何%に上がり、積みかえ4時間で届くまでの時間の中央値は何時間延びるのか？（中継の拠点）

企画145の共通の場（場の種2529）。決まった時刻の便・要るだけの台数。
直接と中継の拠点1か所（積みかえ4時間）で、1便に積む割合と、届くまでの時間の中央値・平均を比べる。
届くまでの時間を「出す所で18時まで待つ・拠点まで走る・拠点で3時まで待つ（積みかえを含む）・届け先まで走る」に分ける。
確かめ：積みかえ0〜8時間（0.5時間刻み）、拠点を出る時刻（1〜5時）、場を作り直す（seed 253101〜253105）。
この場面は場面の乱数を使わない（場を作り直す確かめだけ make_field(seed=2531×100+k)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, field_check, centers, q_inv, round_half_up, FIELD_EXPECTED, CAP, SPEED,
                    DEP_ORIG, DEP_HUB, TRANSFER, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2531）。企画145の共通の場、乱数 seed 2529"
med = lambda r: float(q_inv(r["lead"], 0.5))
avg = lambda r: float(np.nanmean(r["lead"]))


def parts(F):
    """届くまでの時間の内わけ（荷ごとの平均、h）。決まった時刻の便・積みかえ4時間（どの荷も翌日3時の便に乗る）"""
    h = centers(F)[2]
    t = F["t"]; tod = t - F["day"] * 24.0
    D = np.hypot(F["orig"][F["o"], 0] - F["dest"][F["d"], 0], F["orig"][F["o"], 1] - F["dest"][F["d"], 1])
    d1 = np.hypot(F["orig"][F["o"], 0] - h[0], F["orig"][F["o"], 1] - h[1])
    d2 = np.hypot(F["dest"][F["d"], 0] - h[0], F["dest"][F["d"], 1] - h[1])
    w0 = DEP_ORIG - tod
    hub_wait = DEP_HUB - (DEP_ORIG + d1 / SPEED)
    return {"direct": {"wait_orig": float(w0.mean()), "run": float((D / SPEED).mean())},
            "relay": {"wait_orig": float(w0.mean()), "run_to_hub": float((d1 / SPEED).mean()),
                      "wait_hub": float(hub_wait.mean()), "run_from_hub": float((d2 / SPEED).mean())}}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    A = simulate(F, "direct"); B = simulate(F, "relay")
    h = centers(F)[2]
    d1o = np.hypot(F["orig"][:, 0] - h[0], F["orig"][:, 1] - h[1])
    m = {"direct_load_pct": 100 * A["load"], "relay_load_pct": 100 * B["load"],
         "load_up_points": 100 * (B["load"] - A["load"]),
         "direct_median_h": med(A), "relay_median_h": med(B), "median_delay_h": med(B) - med(A),
         "direct_mean_h": avg(A), "relay_mean_h": avg(B), "mean_delay_h": avg(B) - avg(A),
         "direct_q90_h": float(q_inv(A["lead"], 0.9)), "relay_q90_h": float(q_inv(B["lead"], 0.9)),
         "direct_max_h": float(np.nanmax(A["lead"])), "relay_max_h": float(np.nanmax(B["lead"])),
         "relay_late_pct": 100 * B["late"],
         "max_orig_to_hub_km": float(d1o.max()), "max_orig_to_hub_h": float(d1o.max() / SPEED),
         "transfer_slack_h": float(DEP_HUB - DEP_ORIG - d1o.max() / SPEED)}
    p = parts(F)
    p["direct"]["sum"] = sum(p["direct"].values()); p["relay"]["sum"] = sum(p["relay"].values())
    p["sum_matches_mean"] = bool(abs(p["direct"]["sum"] - m["direct_mean_h"]) < 1e-9 and abs(p["relay"]["sum"] - m["relay_mean_h"]) < 1e-9)
    m["parts_mean_h"] = p
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：積みかえの時間 ----
    curve = []
    for tr in [x / 2 for x in range(0, 17)]:
        b = B if tr == TRANSFER else simulate(F, "relay", transfer=tr)
        curve.append({"transfer_h": tr, "relay_median_h": med(b), "median_delay_h": med(b) - med(A),
                      "relay_mean_h": avg(b), "mean_delay_h": avg(b) - avg(A), "late_pct": 100 * b["late"], "relay_load_pct": 100 * b["load"]})
    out["transfer_curve"] = curve
    # ---- 確かめ：拠点を出る時刻 ----
    deps = []
    for dh in (25, 26, 27, 28, 29):
        b = B if dh == DEP_HUB else simulate(F, "relay", dep_hub=dh)
        deps.append({"dep_hub_clock": dh - 24, "relay_median_h": med(b), "median_delay_h": med(b) - med(A),
                     "mean_delay_h": avg(b) - avg(A), "late_pct": 100 * b["late"], "relay_load_pct": 100 * b["load"]})
    out["dep_hub"] = deps
    # ---- 確かめ：場を作り直す ----
    remake = []
    for k in range(1, 6):
        G = make_field(seed=2531 * 100 + k)
        a, b = simulate(G, "direct"), simulate(G, "relay")
        remake.append({"seed": 2531 * 100 + k, "direct_load_pct": 100 * a["load"], "relay_load_pct": 100 * b["load"],
                       "direct_median_h": med(a), "relay_median_h": med(b), "median_delay_h": med(b) - med(a), "mean_delay_h": avg(b) - avg(a)})
    out["remake"] = remake
    print("robust", round(time.time() - t0, 1))

    with open(RES / "a2531_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        ks = list(rows[0].keys())
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "dep_hub.csv", deps)
    wcsv(RES / "remake.csv", remake)
    wcsv(DATA / "transfer_curve.csv", curve)
    with open(DATA / "lead_hist.csv", "w", encoding="utf-8") as f:
        f.write("lead_from_h,lead_to_h,direct_items,relay_items\n")
        edges = np.arange(0, 32.5, 0.5)
        ca = np.histogram(A["lead"], edges)[0]; cb = np.histogram(B["lead"], edges)[0]
        for i in range(len(edges) - 1):
            f.write(f"{edges[i]:.1f},{edges[i + 1]:.1f},{int(ca[i])},{int(cb[i])}\n")

    # ---- 図1：積む割合と届くまでの時間 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lab = ["直接", "中継の拠点1か所\n（積みかえ4時間）"]
    for ax, v, yl, tt, fmt in [(axes[0], [m["direct_load_pct"], m["relay_load_pct"]], "1便に積む割合（%）", "積む割合は上がる", "{:.2f}%"),
                               (axes[1], [m["direct_median_h"], m["relay_median_h"]], "届くまでの時間の中央値（時間）", "届くまでの時間は延びる", "{:.3f}時間")]:
        ax.bar([0, 1], v, color=[ORANGE, BLUE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv + max(v) * 0.02, fmt.format(round_half_up(vv, 2 if "%" in fmt else 3)), ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9.5)
        ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel(yl, fontsize=10); ax.set_title(tt, fontsize=12)
    fig.suptitle(f"中継で積む割合 +{round_half_up(m['load_up_points'], 2):.2f}ポイント、中央値 +{round_half_up(m['median_delay_h'], 2):.2f}時間", y=1.02)
    save(fig, "a2531_load_and_median.png", SRC + "。決まった時刻の便（出す所18時・拠点3時）・要るだけの台数")

    # ---- 図2：積みかえの時間と中央値の延び ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xs = [c["transfer_h"] for c in curve]
    ax.plot(xs, [c["median_delay_h"] for c in curve], "o-", color=BLUE, ms=4, label="中央値の延び（直接との差）")
    ax.plot(xs, xs, "--", color=GRAY, label="積みかえの時間そのもの")
    ax.axvline(m["transfer_slack_h"], color=INK, ls=":", lw=1.1)
    ax.text(m["transfer_slack_h"] - 0.15, 24, f"{round_half_up(m['transfer_slack_h'], 2):.2f}時間\n（ここまでは\nどの荷も3時の便）", ha="right", fontsize=8.5)
    ax.plot([TRANSFER], [m["median_delay_h"]], "o", color=ORANGE, ms=8, zorder=3)
    ax.text(TRANSFER, m["median_delay_h"] + 1.6, f"積みかえ4時間：+{round_half_up(m['median_delay_h'], 2):.2f}", ha="center", fontsize=9, color=ORANGE)
    ax.set_xlim(-0.2, 8.2); ax.set_ylim(0, 32)
    ax.set_xlabel("拠点で積みかえる時間（時間）"); ax.set_ylabel("時間")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("延びは積みかえの時間ではなく、拠点の3時の便を待つ分で決まる", fontsize=12)
    save(fig, "a2531_transfer_curve.png", SRC + "。積みかえの時間だけ変え、ほかは共通の場のまま")

    # ---- 図3：届くまでの時間の内わけ（平均） ----
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    pd, pr = p["direct"], p["relay"]
    rows = [("直接", [(pd["wait_orig"], GRAY, "出す所で18時まで待つ"), (pd["run"], ORANGE, "走る")]),
            ("中継", [(pr["wait_orig"], GRAY, None), (pr["run_to_hub"], BLUE, "拠点まで・拠点から走る"),
                      (pr["wait_hub"], LIGHT, "拠点で3時まで待つ（積みかえ4時間を含む）"), (pr["run_from_hub"], BLUE, None)])]
    for i, (nm, segs) in enumerate(rows):
        left = 0
        for v, c, lb in segs:
            ax.barh(i, v, left=left, color=c, height=0.5, label=lb)
            ax.text(left + v / 2, i, f"{round_half_up(v, 2):.2f}", ha="center", va="center", fontsize=9, color=INK)
            left += v
        ax.text(left + 0.2, i, f"計 {round_half_up(left, 3):.3f}時間", va="center", fontsize=9.5)
    ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 19.5); ax.set_xlabel("届くまでの時間の平均の内わけ（時間）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "a2531_lead_parts.png", SRC + "。荷169,484個の平均", y=-0.05)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
