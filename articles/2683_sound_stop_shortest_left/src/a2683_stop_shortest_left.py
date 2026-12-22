"""2683 上限に届いたとき残りの鳴る時間がいちばん短い音を止める決まりは、いちばん古い音を止める決まりより、
途中で切れて聞こえなくなる鳴る時間の合計をどれだけ減らすのか？（同時に鳴る音）

企画157の共通の場（場の種2673、1秒に40・上限32・10,000場面）で、いちばん古い音（鳴り始めがいちばん早い音）を止める決まりと、
残りの鳴る時間がいちばん短い音を止める決まりを、同じ場の乱数で比べる。
聞こえなくなる鳴る時間＝止めた音の残りの鳴る時間（止めた時刻＝新しい音の来た時刻が0〜10秒のもの）。
確かめ：上限24・40、1秒に80（同じ種の場を縮めたもの）。この場面は新しい乱数を使わない（場面の種2683は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2683。企画157の共通の場、乱数 seed 2673）"


def one(o, total_dur, rate, limit, policy):
    c = o["cut"].sum()
    return {"rate": rate, "limit": limit, "policy": policy, "n_total": int(o["n"].sum()), "cut_total": int(c),
            "cut_pct": float(loss_pct(o, "cut")), "lost_pct": float(loss_pct(o)),
            "cut_per_scene": float(o["cut"].mean()), "cut_time_per_scene_s": float(o["cut_time"].mean()),
            "cut_time_per_cut_s": float(o["cut_time"].sum() / c),
            "cut_time_share_of_total_dur_pct": float(100 * o["cut_time"].sum() / total_dur)}


def pair(F, rate, limit):
    cnt = np.isfinite(F["t"]) & (F["t"] >= 0)
    total = float(F["dur"][cnt].sum())
    a = one(simulate(F["t"], F["dur"], limit, "oldest"), total, rate, limit, "oldest")
    b = one(simulate(F["t"], F["dur"], limit, "shortest"), total, rate, limit, "shortest")
    cmpd = {"rate": rate, "limit": limit,
            "cut_time_reduction_pct": 100 * (1 - b["cut_time_per_scene_s"] / a["cut_time_per_scene_s"]),
            "cut_count_ratio": b["cut_total"] / a["cut_total"],
            "total_dur_counted_s_per_scene": total / F["t"].shape[0]}
    return a, b, cmpd


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)

    F = make_field()
    rows, cmps = [], []
    for K in (32, 24, 40):
        a, b, c = pair(F, 40, K)
        rows += [a, b]; cmps.append(c)
        print("limit", K, round(time.time() - t0, 1), flush=True)
    del F
    F80 = make_field(rate=80)
    a, b, c = pair(F80, 80, 32)
    rows += [a, b]; cmps.append(c)
    del F80
    print("rate80", round(time.time() - t0, 1), flush=True)
    rows = sorted(rows, key=lambda r: (r["rate"], r["limit"], r["policy"] != "oldest"))
    cmps = sorted(cmps, key=lambda r: (r["rate"], r["limit"]))
    get = {(r["rate"], r["limit"], r["policy"]): r for r in rows}
    gc = {(r["rate"], r["limit"]): r for r in cmps}
    out["main"] = {"oldest": get[(40, 32, "oldest")], "shortest": get[(40, 32, "shortest")], "compare": gc[(40, 32)]}
    out["robust"] = {"rows": rows, "compare": cmps}

    def wcsv(path, rs):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rs[0].keys()); f.write(",".join(ks) + "\n")
            for x in rs:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_policy.csv", rows)
    wcsv(RES / "compare.csv", cmps)
    with open(DATA / "fig_values.csv", "w", encoding="utf-8") as f:
        f.write("rate,limit,policy,cut_pct,cut_time_per_scene_s,cut_time_per_cut_s\n")
        for r in rows:
            f.write(f"{r['rate']},{r['limit']},{r['policy']},{r['cut_pct']:.6f},{r['cut_time_per_scene_s']:.6f},{r['cut_time_per_cut_s']:.6f}\n")
    with open(RES / "a2683_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：上限32・1秒に40 の主な比べ ----
    o, s = get[(40, 32, "oldest")], get[(40, 32, "shortest")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.1))
    lab = ["いちばん古い\n音を止める", "残りがいちばん\n短い音を止める"]
    for ax, key, tt, fmt in [(axes[0], "cut_time_per_scene_s", "聞こえなくなった鳴る時間\n（1場面10秒あたりの合計、秒）", "{:.2f}秒"),
                             (axes[1], "cut_pct", "途中で止められた音\n（来た音のうちの%）", "{:.1f}%"),
                             (axes[2], "cut_time_per_cut_s", "止めた1つあたりの\n残りの鳴る時間（秒）", "{:.3f}秒")]:
        v = [o[key], s[key]]
        ax.bar([0, 1], v, color=[GRAY, BLUE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv * 1.02, fmt.format(vv), ha="center", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9)
        ax.set_ylim(0, max(v) * 1.2); ax.set_title(tt, fontsize=10.5)
    fig.suptitle("上限32・1秒に40：時間の合計は減るが、止める音の数は2.5倍に増える", y=1.03, fontsize=12)
    save(fig, "a2683_main_compare.png", SRC + "。値は丸めて表示")

    # ---- 図2：条件を変えた確かめ（減った割合と、止めた数の倍） ----
    combos = [(40, 24), (40, 32), (40, 40), (80, 32)]
    labs = [f"1秒に{a}\n上限{k}" for a, k in combos]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.1))
    v1 = [gc[c]["cut_time_reduction_pct"] for c in combos]
    v2 = [gc[c]["cut_count_ratio"] for c in combos]
    x = np.arange(4)
    axes[0].bar(x, v1, 0.55, color=BLUE)
    axes[1].bar(x, v2, 0.55, color=ORANGE)
    for i in range(4):
        axes[0].text(x[i], v1[i] + 0.8, f"{v1[i]:.1f}%", ha="center", fontsize=8.5)
        axes[1].text(x[i], v2[i] + 0.05, f"{v2[i]:.2f}倍", ha="center", fontsize=8.5)
    axes[0].set_title("聞こえなくなった鳴る時間の合計が\n減った割合（%）", fontsize=10.5)
    axes[1].set_title("止めた音の数は\nいちばん古い音を止める場合の何倍か", fontsize=10.5)
    axes[1].axhline(1, color=GRAY, lw=0.8, ls="--")
    for ax, v in ((axes[0], v1), (axes[1], v2)):
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9); ax.set_ylim(0, max(v) * 1.2)
    save(fig, "a2683_robust.png", SRC + "。1秒に80 は同じ乱数を縮めた場。値は丸めて表示")

    # ---- 図3：止めた数と聞こえなくなった時間の並び ----
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for (a, k), mk in zip(combos[:3], ["o", "s", "^"]):
        po, ps = get[(a, k, "oldest")], get[(a, k, "shortest")]
        ax.plot([po["cut_per_scene"], ps["cut_per_scene"]], [po["cut_time_per_scene_s"], ps["cut_time_per_scene_s"]], color=LIGHT, lw=1, zorder=1)
        ax.scatter(po["cut_per_scene"], po["cut_time_per_scene_s"], color=GRAY, marker=mk, s=45, zorder=2)
        ax.scatter(ps["cut_per_scene"], ps["cut_time_per_scene_s"], color=BLUE, marker=mk, s=45, zorder=2)
        ax.annotate(f"1秒に{a}・上限{k}", (ps["cut_per_scene"], ps["cut_time_per_scene_s"]), textcoords="offset points",
                    xytext=(8, 4), fontsize=8.5)
    ax.scatter([], [], color=GRAY, label="いちばん古い音を止める"); ax.scatter([], [], color=BLUE, label="残りがいちばん短い音を止める")
    ax.set_xlabel("止めた音の数（1場面あたり）"); ax.set_ylabel("聞こえなくなった鳴る時間（1場面あたりの合計、秒）")
    ax.set_xlim(0, 470); ax.set_ylim(0, None)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("残りの短い音を止めると、右下（数は多く、時間は短く）へ動く（1秒に40）", fontsize=11)
    save(fig, "a2683_count_vs_time.png", SRC + "。線は同じ条件の2つの決まりを結ぶ。1秒に80 は図2と results に載せた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
