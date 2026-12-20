"""2395 弾の大きさを入れずに真ん中の線だけで確かめると、大きさ10の弾が壁の角をかすめる当たりの何%を見逃すのか？（当たり判定）

共通の場の帯ではなく、角のある壁（長方形 x＝0〜w、y＝−200〜0、角は (0,0)）を置く（場面の種2395、20万個）。
引く順番（np.random.default_rng(2395)、どれも20万個）：速さ一様(50,3000)、向き θ 一様(−30,30)度、
厚さ（rng.integers(0,8) → 5〜40）、a 一様(−大きさ, 大きさ)。
弾（大きさ10＝半径5）は中心が x＝−(100＋半径) から出発し、中心の線が x＝0 を通る高さが a。
本当の当たり＝rect_interval(..., r=半径) が nan でない弾。真ん中の線＝rect_interval(..., r=0)。
線で見るので刻みによるすり抜けは入れない。数える量＝本当に当たる弾のうち、真ん中の線では当たらない弾の割合。
確かめ：大きさ4・20（a の幅も ±大きさ）、a の幅 ±5・±20（大きさ10）、θ＝0（引いた θ を0に置きかえる）。
共通の場は field_check() の照らし合わせにだけ使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from common import (rect_interval, field_check, FIELD_EXPECTED, WALLS, GAP,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2395
N = 200_000
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の面の角のある壁、20万個（乱数 seed 2395）"


def corner_scene(size=10.0, a_half=None, theta_zero=False, seed=NO, n=N, keep=False):
    a_half = size if a_half is None else a_half
    rng = np.random.default_rng(seed)
    v = rng.uniform(50, 3000, n)
    th_deg = rng.uniform(-30, 30, n)
    w = WALLS[rng.integers(0, 8, n)]
    a = rng.uniform(-a_half, a_half, n)
    if theta_zero:
        th_deg = np.zeros(n)
    th = np.deg2rad(th_deg)
    r = size / 2
    ux, uy = np.cos(th), np.sin(th)
    x0 = -(GAP + r)                                   # 出発：中心が壁の面から 100＋半径 手前
    y0 = a - np.tan(th) * (GAP + r)                   # 中心の線が x=0 を通る高さが a（角の高さ0）
    ti, _ = rect_interval(x0, y0, ux, uy, v, 0.0, w, -200.0, 0.0, r)
    tc, _ = rect_interval(x0, y0, ux, uy, v, 0.0, w, -200.0, 0.0, 0.0)
    true = ~np.isnan(ti); cen = ~np.isnan(tc)
    res = {"size": size, "a_half": a_half, "theta_zero": theta_zero,
           "true_hits": int(true.sum()), "center_hits": int(cen.sum()),
           "missed_by_center": int((true & ~cen).sum()),
           "center_hit_but_not_true": int((cen & ~true).sum()),
           "miss_pct_of_true": float(100 * (true & ~cen).sum() / true.sum()),
           "true_hit_pct_of_all": float(100 * true.mean())}
    if keep:
        return res, dict(a=a, th=th_deg, w=w, true=true, cen=cen)
    return res


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    main_res, D = corner_scene(keep=True)
    out["main"] = main_res
    # a の区間ごと（幅1、−10〜10）
    bins = np.arange(-10, 11, 1.0)
    k = np.clip(np.digitize(D["a"], bins) - 1, 0, len(bins) - 2)
    by_a = []
    for i in range(len(bins) - 1):
        m = k == i
        t = D["true"][m]; c = D["cen"][m]
        by_a.append({"a_lo": float(bins[i]), "a_hi": float(bins[i + 1]), "n": int(m.sum()),
                     "true_hits": int(t.sum()), "center_hits": int(c.sum()), "missed_by_center": int((t & ~c).sum()),
                     "miss_pct_of_true": float(100 * (t & ~c).sum() / t.sum()) if t.sum() else None})
    out["by_a"] = by_a
    # 厚さごと
    out["by_wall"] = []
    for wv in WALLS:
        m = D["w"] == wv
        t = D["true"][m]; c = D["cen"][m]
        out["by_wall"].append({"wall": int(wv), "true_hits": int(t.sum()), "missed_by_center": int((t & ~c).sum()),
                               "miss_pct_of_true": float(100 * (t & ~c).sum() / t.sum())})

    # ---- 確かめ ----
    out["robust"] = [
        dict(variant="大きさ10・a ±10（主な置き方）", **main_res),
        dict(variant="大きさ4・a ±4", **corner_scene(size=4.0)),
        dict(variant="大きさ20・a ±20", **corner_scene(size=20.0)),
        dict(variant="大きさ10・a ±5", **corner_scene(size=10.0, a_half=5.0)),
        dict(variant="大きさ10・a ±20", **corner_scene(size=10.0, a_half=20.0)),
        dict(variant="大きさ10・a ±10・θ＝0", **corner_scene(size=10.0, theta_zero=True)),
    ]
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k_]:.6f}" if isinstance(x[k_], float) else ("" if x[k_] is None else str(x[k_])) for k_ in ks) + "\n")
    wcsv(RES / "robust.csv", out["robust"])
    wcsv(RES / "by_wall.csv", out["by_wall"])
    wcsv(DATA / "by_a.csv", by_a)
    # 図3のもと：先頭3,000個
    S = 3000
    with open(DATA / "sample_3000.csv", "w", encoding="utf-8") as f:
        f.write("a,theta_deg,wall,true_hit,center_hit\n")
        for i in range(S):
            f.write(f"{D['a'][i]:.6f},{D['th'][i]:.6f},{int(D['w'][i])},{int(D['true'][i])},{int(D['cen'][i])}\n")

    # ---- 図1：a の区間ごとの内わけ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    xc = np.array([(b["a_lo"] + b["a_hi"]) / 2 for b in by_a])
    both = np.array([b["center_hits"] for b in by_a])
    only = np.array([b["missed_by_center"] for b in by_a])
    none = np.array([b["n"] - b["true_hits"] for b in by_a])
    ax.bar(xc, both, 0.9, color=BLUE, label="真ん中の線でも当たる")
    ax.bar(xc, only, 0.9, bottom=both, color=ORANGE, label="大きさ込みでは当たるが、真ん中の線では見逃す")
    ax.bar(xc, none, 0.9, bottom=both + only, color=LIGHT, label="本当に当たらない")
    ax.axvline(0, color=INK, lw=0.8, ls="--"); ax.axvline(5, color=GRAY, lw=0.8, ls=":")
    ax.text(0.15, 10900, "角の高さ0", fontsize=8.5, va="bottom")
    ax.text(5.15, 10900, "角＋半径5", fontsize=8.5, va="bottom", color=GRAY)
    ax.set_xticks(np.arange(-10, 11, 2))
    ax.set_xlabel("中心の線が壁の面（x＝0）を通る高さ a（角が0、壁は0より下）"); ax.set_ylabel("弾の数（幅1ごと）")
    ax.set_ylim(0, 13500)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    ax.set_title(f"大きさ10：本当に当たる弾の{main_res['miss_pct_of_true']:.2f}%を、真ん中の線だけでは見逃す")
    save(fig, f"a{NO}_by_a.png", SRC + "。大きさ10（半径5）、a は −10〜10 の一様")

    # ---- 図2：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    rb = out["robust"]
    y = np.arange(len(rb))[::-1]
    vals = [r["miss_pct_of_true"] for r in rb]
    ax.barh(y, vals, 0.6, color=[ORANGE] + [LIGHT] * (len(rb) - 1))
    for yi, vv, r in zip(y, vals, rb):
        ax.text(vv + 0.5, yi, f"{vv:.2f}%（本当に当たる {r['true_hits']:,}個）", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([r["variant"] for r in rb], fontsize=9)
    ax.set_xlim(0, 60)
    ax.set_xlabel("本当に当たる弾のうち、真ん中の線では見逃す割合（%）")
    ax.set_title("値は大きさと、a の幅（どこまでを「かすめる」と置くか）で大きく動く")
    save(fig, f"a{NO}_robust.png", SRC + "。どの置き方も20万個、同じ乱数の順番")

    # ---- 図3：a と向きの散らばり（先頭3,000個）と壁の形 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax1.add_patch(Rectangle((0, -30), 20, 30, color=GRAY, alpha=0.5))
    ax1.text(10, -15, "壁（厚さ w）", ha="center", va="center", fontsize=9)
    for yy, c, lab in ((-3, BLUE, "中心の線が壁を通る"), (3, ORANGE, "中心の線は外、丸はかする")):
        ax1.plot([-30, 30], [yy, yy], color=c, lw=1.2, ls="--")
        ax1.add_patch(Circle((-12, yy), 5, fill=False, color=c, lw=1.5))
        ax1.text(-31, yy + (6.5 if yy > 0 else -6.5), lab, fontsize=8.5, color=c, va="bottom" if yy > 0 else "top")
    ax1.plot(0, 0, "o", color=INK, ms=4); ax1.text(0.8, 0.8, "角 (0,0)", fontsize=8.5)
    ax1.set_xlim(-32, 32); ax1.set_ylim(-22, 15); ax1.set_aspect("equal")
    ax1.set_xlabel("x"); ax1.set_ylabel("y")
    ax1.set_title("置いた形（θ＝0、大きさ10）", fontsize=11)
    a_ = D["a"][:S]; t_ = D["th"][:S]; tr = D["true"][:S]; ce = D["cen"][:S]
    for m, c, lab in ((ce, BLUE, "真ん中の線でも当たる"), (tr & ~ce, ORANGE, "真ん中の線では見逃す"), (~tr, LIGHT, "本当に当たらない")):
        ax2.scatter(t_[m], a_[m], s=4, color=c, label=lab)
    ax2.set_xlabel("向き θ（度。負は壁の側へ下がる向き）"); ax2.set_ylabel("高さ a")
    ax2.set_xlim(-31, 31); ax2.set_ylim(-10.5, 13.5)
    ax2.legend(frameon=False, fontsize=8, loc="upper center", ncol=3, markerscale=3, handletextpad=0.2, columnspacing=0.8)
    ax2.set_title("先頭3,000個の a と向き", fontsize=11)
    fig.suptitle("真ん中の線が角の外を通っても、半径の分だけ丸は壁にかかる", fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_shape_scatter.png", SRC + "。左は置いた形の模式図")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
