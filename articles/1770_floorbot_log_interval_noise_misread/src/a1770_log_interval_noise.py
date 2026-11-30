"""1770 機械が記録した位置で掃けた所を数えると、記録の間隔と位置のずれで、本当の割合をどれだけ多く・少なく見るのか（自動の床掃除）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import *

SEED = 1770
RUNS = 200
TICKS = 60 * TPM
STEPS = {"1秒": 3, "5秒": 15, "30秒": 90}
SIGMA_MAIN = 2
SIGMAS = [0, 1, 2, 4]          # 確かめ：ずれの大きさ（マス）。同じ標準正規の値を使い、掛ける数だけ変える


def recorded_cover(xs, ys, idx, z, sigma, sweep):
    """記録の点（ずれを足す）を結び、十字のうち掃けるマスを返す"""
    e = np.floor(sigma * z + 0.5).astype(np.int64)
    px = xs[idx] + e[:, 0]; py = ys[idx] + e[:, 1]
    x0, y0, x1, y1 = px[:-1], py[:-1], px[1:], py[1:]
    dx, dy = x1 - x0, y1 - y0
    k = np.maximum(np.abs(dx), np.abs(dy))
    cnt = k + 1
    seg = np.repeat(np.arange(len(k)), cnt)
    start = np.cumsum(cnt) - cnt
    j = np.arange(cnt.sum()) - np.repeat(start, cnt)
    kk = np.where(k[seg] == 0, 1, k[seg])
    qx = np.floor(x0[seg] + dx[seg] * j / kk + 0.5).astype(np.int64)
    qy = np.floor(y0[seg] + dy[seg] * j / kk + 0.5).astype(np.int64)
    ok = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
    m = np.zeros((W, H), dtype=bool)
    m[qx[ok], qy[ok]] = True
    return cross_cover(m) & sweep, int((~ok).sum()), int(len(qx))


def main():
    t0 = time.time()
    f = field()
    chk = field_check(f)
    runchk = field_run_check(f)
    sw = f["sweep"]; S = int(sw.sum())

    rng = np.random.default_rng(SEED)
    rows = []
    run1 = {}
    for r in range(RUNS):
        c = walk_random(rng, f["pl"], TICKS)
        xs, ys = c // H, c % H
        true = covered_by_centers(c) & sw
        zs = {}
        for name, st in STEPS.items():
            idx = np.arange(0, TICKS + 1, st)
            zs[name] = rng.standard_normal((len(idx), 2))
        row = {"run": r + 1, "true_pct": 100 * true.sum() / S}
        for name, st in STEPS.items():
            idx = np.arange(0, TICKS + 1, st)
            for sg in SIGMAS:
                rec, n_out, n_pts = recorded_cover(xs, ys, idx, zs[name], sg, sw)
                row[f"rec_{name}_s{sg}_pct"] = 100 * rec.sum() / S
                if sg == SIGMA_MAIN:
                    row[f"extra_{name}_pct"] = 100 * (rec & ~true).sum() / S
                    row[f"miss_{name}_pct"] = 100 * (true & ~rec).sum() / S
                    row[f"points_{name}"] = n_pts
                    row[f"points_out_{name}"] = n_out
                    if r == 0:
                        run1[name] = rec
        if r == 0:
            run1["true"] = true
            pd.DataFrame({"tick": np.arange(TICKS + 1), "x": xs, "y": ys}).to_csv(DATA / "run1_centers.csv", index=False)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "runs_200.csv", index=False, float_format="%.6f")

    def stats(col):
        v = df[col].to_numpy()
        return {"mean": float(v.mean()), "q50": float(quantile(v, 0.5)), "q10": float(quantile(v, 0.1)),
                "q90": float(quantile(v, 0.9)), "min": float(v.min()), "max": float(v.max())}

    main_tab = {"true": stats("true_pct")}
    for name in STEPS:
        col = f"rec_{name}_s{SIGMA_MAIN}_pct"
        d = df[col] - df["true_pct"]
        main_tab[name] = {**stats(col),
                          "diff_pt_mean": float(d.mean()), "diff_pt_min": float(d.min()), "diff_pt_max": float(d.max()),
                          "share_runs_over_true_pct": 100 * float((d > 0).mean()),
                          "ratio_mean": float((df[col] / df["true_pct"]).mean()),
                          "extra_pct_mean": float(df[f"extra_{name}_pct"].mean()),
                          "miss_pct_mean": float(df[f"miss_{name}_pct"].mean()),
                          "points_mean": float(df[f"points_{name}"].mean()),
                          "points_out_share_pct": 100 * float(df[f"points_out_{name}"].sum() / df[f"points_{name}"].sum())}
    rob = []
    for sg in SIGMAS:
        for name in STEPS:
            col = f"rec_{name}_s{sg}_pct"
            d = df[col] - df["true_pct"]
            rob.append({"sigma_cells": sg, "sigma_m": sg * 0.1, "interval": name, "rec_mean_pct": float(df[col].mean()),
                        "diff_pt_mean": float(d.mean()), "diff_pt_min": float(d.min()), "diff_pt_max": float(d.max()),
                        "share_runs_over_true_pct": 100 * float((d > 0).mean())})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robustness_sigma.csv", index=False, float_format="%.6f")

    summ = {"run1": {"true_pct": float(df.loc[0, "true_pct"]),
                     **{name: float(df.loc[0, f"rec_{name}_s{SIGMA_MAIN}_pct"]) for name in STEPS}},
            "run1_expected_from_field_note": {"true_pct": 70.56, "1秒": 78.10, "30秒": 50.69}}
    summ["run1_match"] = (rnd(summ["run1"]["true_pct"], 2) == 70.56 and rnd(summ["run1"]["1秒"], 2) == 78.10
                          and rnd(summ["run1"]["30秒"], 2) == 50.69)
    out = {"field_check": chk, "field_run_check": runchk, "sweepable_cells": S, "runs": RUNS, "minutes": 60,
           "scene_seed": SEED, "sigma_main_cells": SIGMA_MAIN, "main": main_tab, "run1_check": summ,
           }
    # 図1：本当と記録の掃けた割合（200回の平均）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = ["本当"] + [f"記録 {n}ごと" for n in STEPS]
    vals = [main_tab["true"]["mean"]] + [main_tab[n]["mean"] for n in STEPS]
    cols = [INK, BLUE, LIGHT, ORANGE]
    b = ax.bar(labels, vals, color=cols, width=0.6)
    for rect, v in zip(b, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1, f"{rnd(v, 2):.2f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 100); ax.set_ylabel("60分で掃けた割合（%、200回の平均）")
    ax.set_title("記録の点（ずれ0.2m）から数えると、1秒ごとは多く、30秒ごとは少なく出た")
    save(fig, "a1770_true_vs_recorded.png", SOURCE.format(seed=SEED))

    # 図2：ずれの大きさを変えた確かめ（記録−本当、ポイント）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, col, mk in zip(STEPS, [BLUE, GREEN, ORANGE], ["o", "s", "^"]):
        sub = rob[rob["interval"] == name]
        ax.plot(sub["sigma_m"], sub["diff_pt_mean"], marker=mk, color=col, label=f"{name}ごと")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks([s * 0.1 for s in SIGMAS]); ax.set_xticklabels([f"{s * 0.1:.1f}m" for s in SIGMAS])
    ax.set_xlabel("位置のずれの大きさ σ（縦横それぞれ、σ×標準正規を四捨五入したマス）"); ax.set_ylabel("記録−本当（ポイント、200回の平均）")
    ax.set_title("1秒ごとはずれが大きいほど多く出るが、30秒ごとはずれによらず少なく出る")
    ax.legend(frameon=False)
    save(fig, "a1770_sigma_interval.png", SOURCE.format(seed=SEED))

    # 図3：1回目の地図（本当と記録の食い違い）
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 8.2))
    true1 = run1["true"]
    for ax, name in zip(axes, ["1秒", "30秒"]):
        rec = run1[name]
        val = np.zeros((W, H))
        val[true1 & rec] = 1       # 両方
        val[rec & ~true1] = 2      # 記録だけ（多く数えた）
        val[true1 & ~rec] = 3      # 本当だけ（数え落とした）
        val[~sw] = np.nan
        from matplotlib.colors import ListedColormap
        cm = ListedColormap(["#ffffff", LIGHT, ORANGE, BLUE])
        floor_map(ax, f, val, cmap=cm, vmin=-0.5, vmax=3.5,
                  title=f"1回目・{name}ごとの記録：本当 {rnd(df.loc[0, 'true_pct'], 2):.2f}% → 記録 {rnd(df.loc[0, f'rec_{name}_s2_pct'], 2):.2f}%")
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=LIGHT, label="どちらでも掃けた"), Patch(color=ORANGE, label="記録だけで掃けた（多く数えた）"),
                            Patch(color=BLUE, label="本当は掃けたが記録で落ちた"), Patch(color="#ffffff", ec=GRAY, label="どちらでも掃けていない")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("記録から数えた所と本当に掃けた所（1回目、60分、黒は棚と机の脚）", fontsize=12)
    save(fig, "a1770_map_run1.png", SOURCE.format(seed=SEED))

    json.dump(out, open(RES / "a1770_main.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("main", "run1_check")}, ensure_ascii=False, indent=1, default=float))
    print(rob.to_string())
    print("field", chk["match"], runchk["match"], round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
