"""2393 同じ速さ2,000のとき、大きさ2の弾と大きさ20の弾とで、見逃す割合は何倍違うのか？（当たり判定）

企画133の共通の場（場の種2385、1,000面×2,000個）の乱数をそのまま使う。
速さを全部の弾で2,000に、大きさを全部の弾で2と20に置きかえ（厚さ・向き・位相は場のまま）、
1秒に60回の刻みの終わりの位置だけで確かめたときの見逃しの割合と、その比（2の割合÷20の割合）を数える。
比べる式：1個ずつの見逃しの確率 max(0, 1−(w＋s)/(v·cosθ/60)) の200万個の平均。
確かめ：速さ1,000・1,500・2,500・3,000、大きさ4・10（大きさ2〜20を2ずつ）、厚さを全部10。
この場面は場面の乱数を使わない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, field_check, FIELD_EXPECTED, WALLS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2393
HZ = 60
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の面、共通の場（1,000面×2,000個、乱数 seed 2385）"


def count(F, ticks, per, hz=HZ, **kw):
    """見逃しの割合（シミュレーション）と式の平均。厚さごとの見逃しの割合も返す"""
    t_in, t_out, vx = slab_interval(F, per, **kw)
    found, _ = detect(t_in, t_out, ticks, "end")
    miss = ~found
    del t_in, t_out
    s = kw.get("s", F["s"]); w = kw.get("w", F["w"])
    L = np.broadcast_to(w + s, vx.shape)
    p = np.maximum(0.0, 1.0 - L / (vx / hz))
    out = {"miss_pct": float(100 * miss.mean()), "formula_pct": float(100 * p.mean()),
           "miss_n": int(miss.sum()), "n": int(miss.size)}
    wf = F["w"] if "w" not in kw else None
    if wf is not None:
        out["by_wall_pct"] = {str(int(x)): float(100 * miss[wf == x].mean()) for x in WALLS}
        out["by_wall_formula_pct"] = {str(int(x)): float(100 * p[wf == x].mean()) for x in WALLS}
    del miss, p, vx
    return out


def pair(F, ticks, per, v, w=None):
    kw = {} if w is None else {"w": w}
    a = count(F, ticks, per, v=v, s=2.0, **kw)
    b = count(F, ticks, per, v=v, s=20.0, **kw)
    return {"v": v, "w": "場のまま" if w is None else w, "s2": a, "s20": b,
            "ratio_s2_over_s20": (a["miss_pct"] / b["miss_pct"]) if b["miss_pct"] > 0 else None,
            "formula_ratio": (a["formula_pct"] / b["formula_pct"]) if b["formula_pct"] > 0 else None}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    ticks, per = tick_times(HZ)
    print("field", round(time.time() - t0, 1))

    # ---- 主な比べ：速さ2,000、大きさ2と20 ----
    out["main"] = pair(F, ticks, per, 2000.0)
    out["main"]["move_per_tick"] = 2000.0 / HZ
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：速さを変える ----
    out["by_speed"] = [pair(F, ticks, per, v) for v in (1000.0, 1500.0, 2000.0, 2500.0, 3000.0)]
    # ---- 確かめ2：大きさ2〜20（2ずつ）、速さ2,000 ----
    out["by_size"] = [dict(s=s, **{k: v for k, v in count(F, ticks, per, v=2000.0, s=float(s)).items()
                                   if k in ("miss_pct", "formula_pct", "miss_n")}) for s in range(2, 21, 2)]
    # ---- 確かめ3：厚さを全部10 ----
    out["wall10"] = pair(F, ticks, per, 2000.0, w=10.0)
    diffs = [abs(r[k]["miss_pct"] - r[k]["formula_pct"]) for r in out["by_speed"] + [out["wall10"]] for k in ("s2", "s20")]
    diffs += [abs(r["miss_pct"] - r["formula_pct"]) for r in out["by_size"]]
    out["max_abs_sim_minus_formula_pct"] = max(diffs)
    print("checks", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, head, rows):
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(head) + "\n")
            for r in rows:
                f.write(",".join(f"{x:.6f}" if isinstance(x, float) else ("" if x is None else str(x)) for x in r) + "\n")

    m = out["main"]
    wcsv(RES / "by_wall_v2000.csv", ["wall", "miss_pct_s2", "miss_pct_s20", "formula_pct_s2", "formula_pct_s20"],
         [[int(x), m["s2"]["by_wall_pct"][str(int(x))], m["s20"]["by_wall_pct"][str(int(x))],
           m["s2"]["by_wall_formula_pct"][str(int(x))], m["s20"]["by_wall_formula_pct"][str(int(x))]] for x in WALLS])
    wcsv(RES / "robust.csv", ["variant", "v", "miss_pct_s2", "miss_pct_s20", "ratio_s2_over_s20", "formula_pct_s2", "formula_pct_s20", "formula_ratio"],
         [[f"速さ{int(r['v'])}", int(r["v"]), r["s2"]["miss_pct"], r["s20"]["miss_pct"], r["ratio_s2_over_s20"],
           r["s2"]["formula_pct"], r["s20"]["formula_pct"], r["formula_ratio"]] for r in out["by_speed"]]
         + [["厚さを全部10", 2000, out["wall10"]["s2"]["miss_pct"], out["wall10"]["s20"]["miss_pct"], out["wall10"]["ratio_s2_over_s20"],
             out["wall10"]["s2"]["formula_pct"], out["wall10"]["s20"]["formula_pct"], out["wall10"]["formula_ratio"]]])
    wcsv(DATA / "miss_by_size_v2000.csv", ["size", "miss_pct", "formula_pct", "miss_n"],
         [[r["s"], r["miss_pct"], r["formula_pct"], r["miss_n"]] for r in out["by_size"]])

    # ---- 図1：厚さごとの見逃し（大きさ2と20） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = np.arange(len(WALLS)); bw = 0.38
    a = [m["s2"]["by_wall_pct"][str(int(w))] for w in WALLS]
    b = [m["s20"]["by_wall_pct"][str(int(w))] for w in WALLS]
    ax.bar(x - bw / 2, a, bw, color=BLUE, label=f"大きさ2（全体 {m['s2']['miss_pct']:.2f}%）")
    ax.bar(x + bw / 2, b, bw, color=ORANGE, label=f"大きさ20（全体 {m['s20']['miss_pct']:.2f}%）")
    for xi, v in zip(x - bw / 2, a):
        ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=BLUE)
    for xi, v in zip(x + bw / 2, b):
        ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=ORANGE)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(w)}" for w in WALLS])
    ax.set_xlabel("壁の厚さ"); ax.set_ylabel("見逃しの割合（%）")
    ax.set_ylim(0, max(a) * 1.18)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("速さ2,000・1秒に60回：大きさ20は厚さ5・10の壁でしか見逃さない")
    save(fig, f"a{NO}_by_wall.png", SRC + "。厚さごとに約25万個の割合")

    # ---- 図2：大きさ2〜20 の見逃し（速さ2,000） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ss = [r["s"] for r in out["by_size"]]
    ax.plot(ss, [r["miss_pct"] for r in out["by_size"]], "o-", color=BLUE, label="シミュレーション（刻みの終わりの位置）")
    ax.plot(ss, [r["formula_pct"] for r in out["by_size"]], "--", color=GRAY, label="式 max(0, 1−(w＋s)/(v·cosθ/60)) の平均")
    for s_, r in zip(ss, out["by_size"]):
        ax.text(s_, r["miss_pct"] + 0.9, f"{r['miss_pct']:.2f}", ha="center", va="bottom", fontsize=8, color=BLUE)
    ax.set_xticks(ss)
    ax.set_xlabel("弾の大きさ（直径。全部の弾をこの値に置きかえ）"); ax.set_ylabel("見逃しの割合（%）")
    ax.set_ylim(0, 35)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("速さ2,000：大きさが大きいほど見逃しは減り、式の平均とほぼ重なる")
    save(fig, f"a{NO}_by_size.png", SRC)

    # ---- 図3：速さを変えたときの見逃しと比 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    vs = [r["v"] for r in out["by_speed"]]
    ax1.plot(vs, [r["s2"]["miss_pct"] for r in out["by_speed"]], "o-", color=BLUE, label="大きさ2")
    ax1.plot(vs, [r["s20"]["miss_pct"] for r in out["by_speed"]], "o-", color=ORANGE, label="大きさ20")
    ax1.set_xticks(vs); ax1.set_xticklabels([f"{int(v):,}" for v in vs])
    ax1.set_xlabel("速さ（全部の弾をこの値に置きかえ）"); ax1.set_ylabel("見逃しの割合（%）")
    ax1.set_ylim(0, 50); ax1.legend(frameon=False, fontsize=9, loc="upper left")
    ax1.set_title("見逃しの割合", fontsize=11)
    rr = [(r["v"], r["ratio_s2_over_s20"]) for r in out["by_speed"] if r["ratio_s2_over_s20"] is not None]
    ax2.plot([p[0] for p in rr], [p[1] for p in rr], "D-", color=INK)
    for v_, q in rr:
        ax2.text(v_, q + 1.0, f"{q:.2f}倍", ha="center", va="bottom", fontsize=9)
    ax2.text(1250, 1.5, "速さ1,000・1,500は\n大きさ20が0%\n（比が出ない）", ha="center", va="bottom", fontsize=9, color=GRAY)
    ax2.set_xticks(vs); ax2.set_xticklabels([f"{int(v):,}" for v in vs])
    ax2.set_xlim(800, 3200); ax2.set_ylim(0, max(p[1] for p in rr) * 1.25)
    ax2.set_xlabel("速さ"); ax2.set_ylabel("大きさ2の割合÷大きさ20の割合（倍）")
    ax2.set_title("何倍違うか", fontsize=11)
    fig.suptitle("速さが上がるほど大きさ20にも見逃しが出て、比は小さくなる", fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_by_speed.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
