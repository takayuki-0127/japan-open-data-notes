"""2391 当たった所を刻みの終わりの位置で決めると、速さ1,000の弾は跳ね返る前に壁の中へ平均いくつめり込んでいるのか？（当たり判定）

企画133の共通の場（場の種2385）。v＝1,000 に置きかえ、大きさ・厚さ・向き・位相は場のまま。1秒に60回、確かめ方 end。
「跳ね返る前」＝当たりと分かった刻みの時点（跳ね返りの動きそのものは置かない）。
めり込み＝vx×(t_det−t_in)（弾の前の端が壁の面から入った深さ、x の向き）。見逃した弾は入れない。
比べる式：1刻みに x の向きに進む距離 vx/60（最大 1000/60＝16.667）。L＝w＋s、m＝min(L, vx/60) とすると、
弾は m/(vx/60) の確率で分かり、分かったときのめり込みは0〜m に一様。分かった弾のめり込みの平均（式）＝Σ(m²/(2·vx/60)) ÷ Σ(m/(vx/60))。
確かめ：30・120回、速さ500・2,000、θ＝0、場を作り直す（種 239101〜239103）、速さ250〜3,000（図2）。
場面の種2391の乱数は使わない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2391）。企画133の共通の場（乱数 seed 2385）"
V0 = 1000.0


def depth(F, hz=60, v=V0, theta=None, keep=False):
    ticks, per = tick_times(hz)
    t_in, t_out, vx = slab_interval(F, per, v=v, theta=theta)
    found, t_det = detect(t_in, t_out, ticks, "end")
    dep = (vx * (t_det - t_in))[found]
    L = F["w"] + F["s"]
    step = vx / hz
    m = np.minimum(L, step)
    formula = float((m ** 2 / (2 * step)).sum() / (m / step).sum())
    over_w = float(100 * (dep > F["w"][found]).mean())
    r = {"hz": hz, "v": v, "theta": "場のまま" if theta is None else theta,
         "n_found": int(found.sum()), "miss_pct": float(100 * (~found).mean()),
         "depth_mean": float(dep.mean()), "depth_q10": float(q_inv(dep, 0.1)), "depth_q50": float(q_inv(dep, 0.5)),
         "depth_q90": float(q_inv(dep, 0.9)), "depth_max": float(dep.max()),
         "move_per_tick_max": v / hz, "move_per_tick_x_mean": float(step.mean()),
         "formula_depth_mean": formula, "depth_over_wall_pct": over_w}
    extra = (dep, F["w"][found]) if keep else None
    del t_in, t_out, vx, found, t_det, L, step, m
    return r, extra


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    m60, (dep60, w60) = depth(F, 60, keep=True)
    by_wall = []
    for w in sorted(set(w60.tolist())):
        sel = w60 == w
        by_wall.append({"wall": w, "n_found": int(sel.sum()), "depth_mean": float(dep60[sel].mean()),
                        "depth_over_wall_pct": float(100 * (dep60[sel] > w).mean())})
    edges = np.arange(0, 17.5, 0.5)
    hcount = np.histogram(dep60, edges)[0]
    del dep60, w60
    out["main"] = {"v1000_hz60": m60, "by_wall": by_wall}

    rob = [{"variant": "共通の場の置き方（速さ1,000・60回）", **m60}]
    for name, kw in (("30回", dict(hz=30)), ("120回", dict(hz=120)), ("速さ500", dict(v=500.0)),
                     ("速さ2,000", dict(v=2000.0)), ("θ＝0（真っすぐ）", dict(theta=0.0))):
        rob.append({"variant": name, **depth(F, **kw)[0]})
    for k in (1, 2, 3):
        G = make_field(seed=239100 + k)
        rob.append({"variant": f"場を作り直す（種{239100 + k}）", **depth(G)[0]})
        del G
    out["robust"] = rob

    sweep = []
    for hz in (30, 60, 120):
        for v in range(250, 3001, 250):
            r = depth(F, hz, v=float(v))[0]
            sweep.append({"hz": hz, "v": v, "depth_mean": r["depth_mean"], "depth_q90": r["depth_q90"],
                          "formula_depth_mean": r["formula_depth_mean"], "half_move_per_tick": v / hz / 2,
                          "miss_pct": r["miss_pct"]})
    out["speed_sweep"] = sweep

    with open(RES / "a2391_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_wall.csv", by_wall)
    wcsv(DATA / "depth_by_speed.csv", sweep)
    with open(DATA / "depth_hist_v1000_60.csv", "w", encoding="utf-8") as f:
        f.write("depth_lo,depth_hi,n\n")
        for a, b, c in zip(edges[:-1], edges[1:], hcount):
            f.write(f"{a:.1f},{b:.1f},{c}\n")

    # ---- 図1：めり込みの分かれ方（速さ1,000・60回） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.bar(edges[:-1], hcount / 1000, width=0.5, align="edge", color=BLUE)
    ax.axvline(m60["depth_mean"], color=INK, ls="--", lw=1)
    ax.text(m60["depth_mean"] + 0.2, max(hcount) / 1000 * 1.02, f"平均 {m60['depth_mean']:.2f}", fontsize=9)
    ax.axvline(m60["move_per_tick_max"], color=ORANGE, ls=":", lw=1.2)
    ax.text(m60["move_per_tick_max"] + 0.2, max(hcount) / 1000 * 0.5, f"1刻みに進む\n距離の最大\n{m60['move_per_tick_max']:.2f}",
            fontsize=9, color=ORANGE, ha="left")
    ax.set_xlim(0, 19.5)
    ax.set_ylim(0, max(hcount) / 1000 * 1.12)
    ax.set_xlabel("めり込み（分かった時に弾の前の端が壁の面から入っている深さ）")
    ax.set_ylabel("弾の数（千個、0.5ごと）")
    ax.set_title("速さ1,000・1秒に60回：めり込みは0から1刻みの距離まで広がる")
    save(fig, "a2391_depth_hist.png", SRC)

    # ---- 図2：速さとめり込みの平均 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for hz, c in ((30, ORANGE), (60, BLUE), (120, GREEN)):
        rows = [r for r in sweep if r["hz"] == hz]
        ax.plot([r["v"] for r in rows], [r["depth_mean"] for r in rows], "o-", color=c, ms=4, label=f"{hz}回")
        ax.plot([r["v"] for r in rows], [r["half_move_per_tick"] for r in rows], ":", color=c, lw=1)
    ax.axvline(V0, color=GRAY, lw=0.8)
    ax.text(V0 + 30, 1, "速さ1,000", fontsize=8.5, color=GRAY)
    ax.plot([], [], ":", color=GRAY, lw=1, label="点線＝1刻みに進む距離の半分（真っすぐのとき）")
    ax.set_xlabel("弾の速さ（1秒あたりの長さ）")
    ax.set_ylabel("めり込みの平均（分かった弾）")
    ax.set_title("遅いうちは1刻みの距離の半分に沿い、速くなると頭打ち")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_ylim(0, None)
    save(fig, "a2391_depth_by_speed.png", SRC)

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    labs = ["速さ1,000\n60回", "30回", "120回", "速さ500", "速さ2,000", "θ＝0", "作り直し\n種239101",
            "作り直し\n種239102", "作り直し\n種239103"]
    vals = [r["depth_mean"] for r in rob]
    cols = [BLUE] + [LIGHT] * 5 + [GRAY] * 3
    ax.bar(range(len(vals)), vals, color=cols, width=0.6)
    for k, vv in enumerate(vals):
        ax.text(k, vv + 0.3, f"{vv:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("めり込みの平均（分かった弾）")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_title("刻みを粗く・速さを上げるほど深くめり込む")
    save(fig, "a2391_depth_variants.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
