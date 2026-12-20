"""2394 速さ50〜3,000の弾が一様にまざる面で、見逃しの平均の割合から刻みを決めると、速い方から1割の弾では何%を見逃すのか？（当たり判定）

企画133の共通の場（場の種2385、1,000面×2,000個）の乱数をそのまま使う（大きさ・速さ・厚さ・向き・位相は場のまま）。
刻みの終わりの位置だけで確かめ（end）、1秒あたりの刻みの回数を60回から1ずつ上げて、
200万個の見逃しの割合が1%以下になる最小の整数の回数を「平均の割合から決めた刻み」とする。
その刻みで、速さが場の90%点（q_inv）以上の弾（速い方から1割）と残り9割の見逃しの割合、見逃し全体のうち速い1割の分を数える。
確かめ：目安を0.5%・2%、速い方から5%・20%、刻みの候補を30の倍数だけにした場合。
この場面は場面の乱数を使わない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, field_check, FIELD_EXPECTED, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2394
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の面、共通の場（1,000面×2,000個、乱数 seed 2385）"
TARGETS = (2.0, 1.0, 0.5)
TOPS = (0.05, 0.10, 0.20)


def miss_at(F, hz):
    ticks, per = tick_times(hz)
    t_in, t_out, _ = slab_interval(F, per)
    found, _ = detect(t_in, t_out, ticks, "end")
    return ~found


def summarize(miss, fast_masks, hz):
    r = {"hz": hz, "overall_pct": float(100 * miss.mean()), "miss_n": int(miss.sum())}
    for top, m in fast_masks.items():
        k = f"top{int(round(top * 100))}"
        r[f"{k}_pct"] = float(100 * miss[m].mean())
        r[f"rest_{k}_pct"] = float(100 * miss[~m].mean())
        r[f"{k}_share_of_misses_pct"] = float(100 * miss[m].sum() / miss.sum()) if miss.sum() else None
        r[f"{k}_over_overall"] = r[f"{k}_pct"] / r["overall_pct"] if r["overall_pct"] > 0 else None
        r[f"{k}_over_rest"] = r[f"{k}_pct"] / r[f"rest_{k}_pct"] if r[f"rest_{k}_pct"] > 0 else None
    return r


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    v = F["v"]
    thr = {top: float(q_inv(v, 1 - top)) for top in TOPS}
    fast_masks = {top: v >= thr[top] for top in TOPS}
    out["speed_threshold"] = {f"top{int(round(t * 100))}": {"q": 1 - t, "v": thr[t], "n": int(fast_masks[t].sum())} for t in TOPS}

    # ---- 刻みを60回から1ずつ上げ、0.5%以下になるまで数える ----
    rows = []
    hz = 60
    while True:
        miss = miss_at(F, hz)
        rows.append(summarize(miss, fast_masks, hz))
        del miss
        if rows[-1]["overall_pct"] <= min(TARGETS):
            break
        hz += 1
    print("scan", hz, round(time.time() - t0, 1))
    chosen = {}
    for tg in TARGETS:
        r = next(x for x in rows if x["overall_pct"] <= tg)
        chosen[f"target_{tg}"] = r
    out["scan"] = rows
    out["chosen"] = chosen
    out["main"] = dict(target_pct=1.0, **chosen["target_1.0"])
    # 30の倍数だけ
    r30 = next(x for x in rows if x["hz"] % 30 == 0 and x["overall_pct"] <= 1.0)
    out["multiple_of_30"] = dict(target_pct=1.0, **r30)

    # ---- その刻みでの速さの10区分ごとの見逃し ----
    hz1 = out["main"]["hz"]
    miss = miss_at(F, hz1)
    edges = [float(q_inv(v, q)) for q in np.arange(0.1, 1.0, 0.1)]
    idx = np.searchsorted(np.array(edges), v, side="right")   # v>=edges[k] なら k+1 区分目以上
    dec = []
    for k in range(10):
        m = idx == k
        dec.append({"decile": k + 1, "v_lo": float(v[m].min()), "v_hi": float(v[m].max()), "n": int(m.sum()),
                    "miss_pct": float(100 * miss[m].mean()), "share_of_misses_pct": float(100 * miss[m].sum() / miss.sum())})
    out["by_speed_decile_at_main_hz"] = dec
    # 60回（共通の場）での同じ区分
    miss60 = miss_at(F, 60)
    for k in range(10):
        m = idx == k
        dec[k]["miss_pct_60"] = float(100 * miss60[m].mean())
    del miss, miss60
    print("deciles", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else ("" if x[k] is None else str(x[k])) for k in ks) + "\n")
    wcsv(DATA / "miss_by_hz.csv", rows)
    wcsv(RES / "by_speed_decile.csv", dec)
    wcsv(RES / "robust.csv", [dict(variant=f"目安{tg:g}%", **chosen[f"target_{tg}"]) for tg in TARGETS]
         + [dict(variant="目安1%・30の倍数だけ", **r30)])

    # ---- 図1：刻みの回数と見逃し ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    hzs = [r["hz"] for r in rows]
    ax.plot(hzs, [r["top10_pct"] for r in rows], color=ORANGE, label="速い方から1割")
    ax.plot(hzs, [r["overall_pct"] for r in rows], color=INK, label="全体（200万個）")
    ax.plot(hzs, [r["rest_top10_pct"] for r in rows], color=BLUE, label="残り9割")
    ax.axhline(1.0, color=GRAY, lw=0.8, ls="--")
    m = out["main"]
    ax.axvline(m["hz"], color=GRAY, lw=0.8, ls=":")
    ax.text(m["hz"] + 2, 9, f"全体が1%以下になる\n最小の回数 {m['hz']}回", fontsize=9, va="bottom")
    ax.plot([m["hz"]] * 3, [m["top10_pct"], m["overall_pct"], m["rest_top10_pct"]], "o", color=INK, ms=4)
    ax.text(m["hz"] + 2, m["top10_pct"] * 1.12, f"{m['top10_pct']:.2f}%", fontsize=9, color=ORANGE, va="bottom")
    ax.text(m["hz"] - 2, m["rest_top10_pct"] * 0.9, f"{m['rest_top10_pct']:.2f}%", fontsize=9, color=BLUE, ha="right", va="top")
    ax.set_yscale("log"); ax.set_ylim(0.1, 60)
    ax.set_yticks([0.1, 0.3, 1, 3, 10, 30]); ax.set_yticklabels(["0.1", "0.3", "1", "3", "10", "30"])
    ax.set_xlabel("1秒あたりの刻みの回数"); ax.set_ylabel("見逃しの割合（%、対数の目盛り）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("全体を1%にそろえても、速い1割では3%あまりを見逃す")
    save(fig, f"a{NO}_miss_by_hz.png", SRC + f"。速い方から1割＝速さが場の90%点 {thr[0.10]:.3f} 以上")

    # ---- 図2：速さの10区分ごとの見逃し（その刻みと60回） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(10); bw = 0.4
    ax.bar(x - bw / 2, [d["miss_pct_60"] for d in dec], bw, color=LIGHT, label="1秒に60回（共通の場）")
    ax.bar(x + bw / 2, [d["miss_pct"] for d in dec], bw, color=BLUE, label=f"1秒に{hz1}回（全体1%以下）")
    for xi, d in zip(x + bw / 2, dec):
        ax.text(xi, d["miss_pct"] + 0.4, f"{d['miss_pct']:.2f}", ha="center", va="bottom", fontsize=7.5, color=BLUE)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(round(d['v_lo'], -1)):,}〜" for d in dec], fontsize=8.5, rotation=0)
    ax.set_xlabel("速さの10区分（遅い方から。区分の下の端の目安）"); ax.set_ylabel("見逃しの割合（%）")
    ax.set_ylim(0, max(d["miss_pct_60"] for d in dec) * 1.1)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"見逃しは速い区分に寄る（{hz1}回では遅い方の3区分が0）")
    save(fig, f"a{NO}_by_speed_decile.png", SRC + "。区分は速さの10%点ごと（約20万個ずつ）")

    # ---- 図3：目安と「速い方から」の幅を変える ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    variants = [(f"目安{tg:g}%\n{chosen[f'target_{tg}']['hz']}回", chosen[f"target_{tg}"]) for tg in TARGETS] + \
               [(f"目安1%・30の倍数\n{r30['hz']}回", r30)]
    x = np.arange(len(variants)); bw = 0.2
    for j, (top, c) in enumerate(((0.05, GREEN), (0.10, ORANGE), (0.20, BLUE))):
        k = f"top{int(round(top * 100))}"
        vals = [r[f"{k}_pct"] for _, r in variants]
        ax.bar(x + (j - 1) * bw, vals, bw, color=c, label=f"速い方から{int(round(top * 100))}%")
        for xi, vv in zip(x + (j - 1) * bw, vals):
            ax.text(xi, vv + 0.1, f"{vv:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.plot(x, [r["overall_pct"] for _, r in variants], "D", color=INK, ms=6, label="全体")
    ax.set_xticks(x); ax.set_xticklabels([v_[0] for v_ in variants], fontsize=9)
    ax.set_ylabel("見逃しの割合（%）")
    ax.set_ylim(0, max(r["top5_pct"] for _, r in variants) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("どの目安でも、速い一部の見逃しは全体の数倍")
    save(fig, f"a{NO}_targets.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
