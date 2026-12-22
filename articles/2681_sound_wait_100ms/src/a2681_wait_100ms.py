"""2681 上限を超えた音を消さずに0.1秒待たせる決まりにすると、消える音はどれだけ減り、遅れて鳴る音は何%出るのか？（同時に鳴る音）

企画157の共通の場（場の種2673、1秒に40・上限32・10,000場面）。
新しい音を鳴らさない決まり（待たせない）と、上限に届いていたら0.1秒まで待たせる決まりを、同じ場の乱数で比べる。
待たせる音は来た順に、いちばん早く空く席を待ち、0.1秒以内に空けば遅れて全部の長さを鳴らす。空かなければ消える。
確かめ：待つ時間0.05秒・0.2秒（ほかに0.02〜0.5秒を図のために）、上限24・40、1秒に80（同じ種の場を縮めたもの）。
この場面は新しい乱数を使わない（場面の種2681は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, loss_formula, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2681。企画157の共通の場、乱数 seed 2673）"


def row(o, base_lost, limit, rate, wait):
    n = o["n"].sum()
    lost = o["lost"].sum()
    dl = o["delayed"].sum()
    return {"rate": rate, "limit": limit, "wait_s": wait,
            "n_total": int(n), "lost_total": int(lost), "delayed_total": int(dl),
            "lost_pct": float(loss_pct(o)), "delayed_pct": float(loss_pct(o, "delayed")),
            "ontime_pct": float(100 - loss_pct(o) - loss_pct(o, "delayed")),
            "delay_mean_s": float(o["delay_sum"].sum() / dl) if dl > 0 else 0.0,
            "lost_per_scene": float(o["lost"].mean()), "delayed_per_scene": float(o["delayed"].mean()),
            "lost_reduction_pct": float(100 * (1 - lost / base_lost)) if base_lost > 0 else 0.0,
            "saved_total": int(base_lost - lost),
            "delayed_per_saved": float(dl / (base_lost - lost)) if base_lost > lost else None}


def run(F, limit, waits, rate):
    out = []
    o0 = simulate(F["t"], F["dur"], limit, "drop")
    b = o0["lost"].sum()
    out.append(row(o0, b, limit, rate, 0.0))
    for w in waits:
        o = simulate(F["t"], F["dur"], limit, "drop", wait=w)
        out.append(row(o, b, limit, rate, w))
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)

    F = make_field()
    cnt = np.isfinite(F["t"]) & (F["t"] >= 0)
    dm = float(F["dur"][cnt].mean())
    waits = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    curve = run(F, 32, waits, 40)
    print("curve", round(time.time() - t0, 1), flush=True)
    by_w = {r["wait_s"]: r for r in curve}
    main_ = {"drop": by_w[0.0], "wait_0.1": by_w[0.1], "wait_0.05": by_w[0.05], "wait_0.2": by_w[0.2],
             "formula_drop_pct": loss_formula(32, 40 * dm) * 100, "dur_mean": dm,
             "ontime_drop_pt_wait_0.1": by_w[0.0]["ontime_pct"] - by_w[0.1]["ontime_pct"],
             "delayed_over_drop_lost_wait_0.1": by_w[0.1]["delayed_pct"] / by_w[0.0]["lost_pct"]}
    out["main"] = main_

    lim = []
    for K in (24, 40):
        lim += run(F, K, [0.1], 40)
        print("limit", K, round(time.time() - t0, 1), flush=True)
    del F, cnt
    F80 = make_field(rate=80)
    lim += run(F80, 32, [0.1], 80)
    del F80
    print("rate80", round(time.time() - t0, 1), flush=True)
    rob = [by_w[0.0], by_w[0.1]] + lim
    rob = sorted(rob, key=lambda r: (r["rate"], r["limit"], r["wait_s"]))
    out["robust_limit_rate"] = rob
    out["wait_curve"] = curve

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else ("" if x[k] is None else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "wait_curve.csv", curve)
    wcsv(RES / "robust_limit_rate.csv", rob)
    with open(DATA / "wait_breakdown.csv", "w", encoding="utf-8") as f:
        f.write("wait_s,ontime_pct,delayed_pct,lost_pct\n")
        for r in curve:
            f.write(f"{r['wait_s']},{r['ontime_pct']:.6f},{r['delayed_pct']:.6f},{r['lost_pct']:.6f}\n")
    with open(RES / "a2681_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：待たせない／0.1秒待たせる の内わけ ----
    fig, ax = plt.subplots(figsize=(8, 3.6))
    labs = ["待たせない\n（新しい音を鳴らさない）", "0.1秒まで待たせる"]
    rs = [by_w[0.0], by_w[0.1]]
    for i, r in enumerate(rs):
        left = 0
        for key, col, name in [("ontime_pct", LIGHT, "すぐ鳴った"), ("delayed_pct", ORANGE, "遅れて鳴った"), ("lost_pct", INK, "鳴らずに消えた")]:
            v = r[key]
            ax.barh(i, v, left=left, color=col, height=0.55, label=name if i == 0 else None)
            if v > 3:
                ax.text(left + v / 2, i, f"{v:.1f}%", ha="center", va="center", fontsize=9,
                        color="white" if col == INK else INK)
            left += v
    ax.set_yticks([0, 1]); ax.set_yticklabels(labs, fontsize=9.5); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("来た音のうちの割合（%、10,000場面を合わせて）")
    ax.legend(ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    ax.set_title("上限32・1秒に40：消える音は減るが、遅れて鳴る音が3割を超える", fontsize=11.5, y=1.2)
    save(fig, "a2681_breakdown.png", SRC + "。割合は小数1桁に丸めた")

    # ---- 図2：待つ時間を変える ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = [r["wait_s"] for r in curve]
    ax.plot(xs, [r["lost_pct"] for r in curve], "o-", color=INK, label="鳴らずに消えた音")
    ax.plot(xs, [r["delayed_pct"] for r in curve], "s-", color=ORANGE, label="遅れて鳴った音")
    for r in curve:
        if r["wait_s"] == 0.0:
            ax.annotate(f"{r['lost_pct']:.3f}%", (r["wait_s"], r["lost_pct"]), textcoords="offset points", xytext=(-8, 0),
                        ha="right", va="center", fontsize=8.5)
        if r["wait_s"] == 0.1:
            ax.annotate(f"{r['lost_pct']:.3f}%", (r["wait_s"], r["lost_pct"]), textcoords="offset points", xytext=(10, 12), fontsize=8.5)
        if r["wait_s"] == 0.1:
            ax.annotate(f"{r['delayed_pct']:.3f}%", (r["wait_s"], r["delayed_pct"]), textcoords="offset points", xytext=(6, -14), fontsize=8.5)
    ax.axvline(0.1, color=GRAY, lw=0.8, ls="--")
    ax.set_xlabel("待たせる時間の上限（秒）"); ax.set_ylabel("来た音のうちの割合（%）")
    ax.set_ylim(0, max(r["delayed_pct"] for r in curve) * 1.12); ax.set_xlim(-0.09, 0.52)
    ax.legend(fontsize=9, frameon=False); ax.set_title("待たせる時間を延ばすと、消える音は減り、遅れる音は増える（上限32・1秒に40）", fontsize=11)
    save(fig, "a2681_wait_curve.png", SRC)

    # ---- 図3：上限・来る速さを変える ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    combos = [(40, 24), (40, 32), (40, 40), (80, 32)]
    lab = [f"1秒に{a}\n上限{k}" for a, k in combos]
    get = {(r["rate"], r["limit"], r["wait_s"]): r for r in rob}
    x = np.arange(len(combos))
    v0 = [get[(a, k, 0.0)]["lost_pct"] for a, k in combos]
    v1 = [get[(a, k, 0.1)]["lost_pct"] for a, k in combos]
    vd = [get[(a, k, 0.1)]["delayed_pct"] for a, k in combos]
    axes[0].bar(x - 0.2, v0, 0.4, color=GRAY, label="待たせない")
    axes[0].bar(x + 0.2, v1, 0.4, color=INK, label="0.1秒まで待たせる")
    axes[0].set_title("鳴らずに消えた音（%）", fontsize=11)
    axes[1].bar(x, vd, 0.55, color=ORANGE)
    axes[1].set_title("0.1秒まで待たせたとき遅れて鳴った音（%）", fontsize=11)
    for ax, vals in ((axes[0], None), (axes[1], vd)):
        ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9)
    for i in range(len(combos)):
        axes[0].text(x[i] - 0.2, v0[i] + 0.8, f"{v0[i]:.1f}", ha="center", fontsize=8)
        axes[0].text(x[i] + 0.2, v1[i] + 0.8, f"{v1[i]:.1f}", ha="center", fontsize=8)
        axes[1].text(x[i], vd[i] + 1.0, f"{vd[i]:.1f}", ha="center", fontsize=8.5)
    axes[0].set_ylim(0, max(v0) * 1.15); axes[1].set_ylim(0, max(vd) * 1.15)
    axes[0].legend(fontsize=8.5, frameon=False)
    axes[0].set_ylabel("来た音のうちの割合（%）")
    save(fig, "a2681_limit_rate.png", SRC + "。1秒に80 は同じ乱数を縮めた場。値は小数1桁に丸めた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
