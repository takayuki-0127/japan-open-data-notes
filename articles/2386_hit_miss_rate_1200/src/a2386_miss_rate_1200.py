"""2386 速さ1,200の弾を刻みの終わりの位置だけで確かめると、厚さ10の壁に当たるはずの弾の何%を見逃すのか？（当たり判定）

企画133の共通の場（場の種2385、1,000面×2,000個）の乱数をそのまま使う。速さ v＝1,200・厚さ w＝10 に置きかえ、
大きさ（2〜20）・向き・位相は場のまま。1秒に60回、確かめ方 end。数える量＝200万個のうち見逃しの割合。
比べる式：1個ずつの見逃しの確率 max(0, 1−(10＋s)/(1200·cosθ/60)) の200万個の平均。
確かめ：大きさ4に固定、θ＝0、速さ1,000〜1,400、1秒に30・120回。
この場面は場面の乱数を使わない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2386
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の面、共通の場（1,000面×2,000個、乱数 seed 2385）"
V0, W0, HZ0 = 1200.0, 10.0, 60


def run(F, hz=HZ0, v=V0, w=W0, s=None, theta=None):
    """見逃し（bool 配列）と、1個ずつの式の確率"""
    ticks, per = tick_times(hz)
    t_in, t_out, vx = slab_interval(F, per, s=s, v=v, w=w, theta=theta)
    found, _ = detect(t_in, t_out, ticks, "end")
    ss = F["s"] if s is None else s
    p = np.maximum(0.0, 1.0 - (w + ss) / (vx / hz))
    p = np.broadcast_to(p, found.shape)
    return ~found, p


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    # ---- 主な問い ----
    m, p = run(F)
    can = p > 0                                 # (10+s)/cosθ < 1刻みの距離20 の弾
    out["main"] = {"v": V0, "w": W0, "hz": HZ0, "move_per_tick": V0 / HZ0,
                   "miss_n": int(m.sum()), "n": int(m.size), "miss_pct": 100.0 * m.mean(),
                   "formula_mean_pct": 100.0 * p.mean(),
                   "can_miss_share_pct": 100.0 * can.mean(),
                   "miss_pct_among_can_miss": 100.0 * m[can].mean(),
                   "miss_outside_can_miss": int((m & ~can).sum()),
                   "per_round_miss_pct_q10": float(np.quantile(100 * m.mean(axis=1), 0.1, method="inverted_cdf")),
                   "per_round_miss_pct_q90": float(np.quantile(100 * m.mean(axis=1), 0.9, method="inverted_cdf"))}
    # 大きさごと（2ずつ9つ）
    edges = np.arange(2, 21, 2)
    by_size = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (F["s"] >= lo) & (F["s"] < hi)
        by_size.append({"s_lo": int(lo), "s_hi": int(hi), "n": int(k.sum()), "miss_pct": 100.0 * m[k].mean(),
                        "formula_mean_pct": 100.0 * p[k].mean(), "can_miss_share_pct": 100.0 * can[k].mean()})
    out["by_size"] = by_size
    # 向きごと（|θ| を10度ずつ3つ）
    by_angle = []
    ab = np.abs(F["theta"])
    for lo, hi in ((0, 10), (10, 20), (20, 30)):
        k = (ab >= lo) & (ab < hi)
        by_angle.append({"abs_theta_lo": lo, "abs_theta_hi": hi, "n": int(k.sum()), "miss_pct": 100.0 * m[k].mean(),
                         "formula_mean_pct": 100.0 * p[k].mean()})
    out["by_angle"] = by_angle
    del m, p, can, ab
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    variants = [("共通の置き方（速さ1,200・厚さ10・60回）", dict()),
                ("大きさ4に固定", dict(s=4.0)), ("θ＝0 に固定", dict(theta=0.0)),
                ("1秒に30回", dict(hz=30)), ("1秒に120回", dict(hz=120))]
    vs = []
    for name, kw in variants:
        mm, pp = run(F, **kw)
        vs.append({"variant": name, "hz": kw.get("hz", HZ0), "v": V0,
                   "move_per_tick": V0 / kw.get("hz", HZ0),
                   "miss_pct": 100.0 * mm.mean(), "formula_mean_pct": 100.0 * pp.mean()})
        del mm, pp
    out["variants"] = vs
    by_speed = []
    for v in (1000.0, 1100.0, 1200.0, 1300.0, 1400.0):
        row = {"v": v}
        for hz in (60, 30, 120):
            mm, pp = run(F, hz=hz, v=v)
            row[f"miss_pct_{hz}"] = 100.0 * mm.mean(); row[f"formula_mean_pct_{hz}"] = 100.0 * pp.mean()
            del mm, pp
        by_speed.append(row)
    out["by_speed"] = by_speed
    print("checks", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "variants.csv", vs)
    wcsv(RES / "by_speed.csv", by_speed)
    wcsv(DATA / "miss_by_size.csv", by_size)
    wcsv(DATA / "miss_by_angle.csv", by_angle)

    # ---- 図1：大きさごとの見逃し ----
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    x = np.arange(len(by_size))
    ax.bar(x, [r["miss_pct"] for r in by_size], 0.62, color=BLUE, label="数えた値")
    ax.plot(x, [r["formula_mean_pct"] for r in by_size], "D", color=ORANGE, ms=5, label="式（1個ずつの確率の平均）")
    for xi, r in zip(x, by_size):
        ax.text(xi, r["miss_pct"] + 0.8, f"{r['miss_pct']:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(out["main"]["miss_pct"], color=GRAY, lw=1, ls="--")
    ax.text(len(x) - 0.6, out["main"]["miss_pct"] + 0.6, f"全体 {out['main']['miss_pct']:.2f}%", ha="right",
            va="bottom", fontsize=9, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['s_lo']}〜{r['s_hi']}" for r in by_size])
    ax.set_xlabel("弾の大きさ（直径）"); ax.set_ylabel("見逃しの割合（%）")
    ax.set_ylim(0, max(r["miss_pct"] for r in by_size) * 1.18)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("速さ1,200・厚さ10：小さい弾ほど見逃し、大きさ10以上は0")
    save(fig, f"a{NO}_miss_by_size.png", SRC + "。1秒に60回、刻みの終わりの位置だけで確かめた場合")

    # ---- 図2：速さ1,000〜1,400 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    sv = [r["v"] for r in by_speed]
    for hz, c in ((30, ORANGE), (60, BLUE), (120, GREEN)):
        y = [r[f"miss_pct_{hz}"] for r in by_speed]
        ax.plot(sv, y, "o-", color=c, label=f"1秒に{hz}回")
        for xi, yi in zip(sv, y):
            dy, va = (-1.4, "top") if hz == 120 else (1.2, "bottom")
            ax.text(xi, yi + dy, f"{yi:.2f}", ha="center", va=va, fontsize=8, color=c)
    ax.set_xticks(sv); ax.set_xticklabels([f"{v:,.0f}" for v in sv])
    ax.set_ylim(-5, 62)
    ax.set_xlabel("弾の速さ（全部の弾で同じ）"); ax.set_ylabel("見逃しの割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("厚さ10、大きさ2〜20：120回では1,400まで見逃し0")
    save(fig, f"a{NO}_miss_by_speed.png", SRC)

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    yy = np.arange(len(vs))[::-1]
    ax.barh(yy, [r["miss_pct"] for r in vs], 0.6, color=BLUE, label="数えた値")
    ax.plot([r["formula_mean_pct"] for r in vs], yy, "D", color=ORANGE, ms=5, label="式（1個ずつの確率の平均）")
    for y_, r in zip(yy, vs):
        ax.text(max(r["miss_pct"], r["formula_mean_pct"]) + 0.8, y_, f"{r['miss_pct']:.2f}%", va="center", fontsize=9)
    ax.set_yticks(yy); ax.set_yticklabels([r["variant"] for r in vs], fontsize=9)
    ax.set_xlim(0, max(r["miss_pct"] for r in vs) * 1.2)
    ax.set_xlabel("見逃しの割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("大きさを4にそろえると見逃しは3倍あまりに増える", pad=26)
    save(fig, f"a{NO}_variants.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
