"""2431 見える広さがほぼ同じ「180度・距離7」と「60度・距離12」とで、通る人が見つかる割合はどちらが何%高いのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人に、G1 1人だけ（止まり、180度＝入口の方を向く）を当て、
見える角度と距離を「180度・距離7」（扇の式76.969）と「60度・距離12」（75.398）にして、一瞬入れば見つかる決まりで数える。
確かめに G1〜G6 × 4つの向き（24通り、止まり）、既定の3人を回す場合、通る人を作り直す場合（seed 243101〜243105）を数える。
「流れに直角な幅」＝見える所の y の幅（上の端−下の端。光の筋の先と見張りの位置から出す。新しく足した物差し）。
この場面は場面の乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from common import (make_walkers, walker_points, guard, detect, visible_area_one, sector_area, ray_dist, field_check,
                    FIELD_EXPECTED, GUARDS, DEFAULT_GUARDS, RECTS, RECT_NAMES, FLOOR_AREA, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2431
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画136の共通の場（乱数 seed 2421）"
A = (180.0, 7.0)    # 広くて短い
B = (60.0, 12.0)    # 狭くて長い


def outline(g, n_ray=3600):
    """見える所の輪郭（見張りの位置と光の筋の先）"""
    th = g["face0"] - g["angle"] / 2 + g["angle"] / n_ray * (np.arange(n_ray) + 0.5)
    r = ray_dist(g["x"], g["y"], th, g["range"])
    ex = g["x"] + r * np.cos(np.radians(th)); ey = g["y"] + r * np.sin(np.radians(th))
    return ex, ey


def y_width(g):
    ex, ey = outline(g)
    ys = np.concatenate([ey, [g["y"]]])
    return float(ys.max() - ys.min())


def rate(pts, gs):
    return float(detect(pts, gs)["found"].mean())


def main():
    T0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got,
                           "all_equal": all(got[k] == FIELD_EXPECTED[k] for k in FIELD_EXPECTED) and set(got) == set(FIELD_EXPECTED)}}
    print("field", round(time.time() - T0, 1))
    wk = make_walkers()
    pts = walker_points(wk)

    ga = guard("G1", turn=None, angle=A[0], rng_=A[1], face=180.0)
    gb = guard("G1", turn=None, angle=B[0], rng_=B[1], face=180.0)
    fa, fb = rate(pts, [ga]), rate(pts, [gb])
    m = {"sector_a": sector_area(*A), "sector_b": sector_area(*B),
         "area_a": visible_area_one(ga), "area_b": visible_area_one(gb),
         "found_a": fa, "found_b": fb, "diff_pt": 100 * (fa - fb), "ratio_a_over_b": fa / fb,
         "ywidth_a": y_width(ga), "ywidth_b": y_width(gb)}
    m["area_pct_floor_a"] = m["area_a"] / FLOOR_AREA; m["area_pct_floor_b"] = m["area_b"] / FLOOR_AREA
    m["area_ratio_a_over_b"] = m["area_a"] / m["area_b"]
    da, db = detect(pts, [ga])["found"], detect(pts, [gb])["found"]
    m["both"] = float((da & db).mean()); m["only_a"] = float((da & ~db).mean()); m["only_b"] = float((~da & db).mean())
    out["main"] = m
    print("main", round(time.time() - T0, 1))

    # ---- 24通り（G1〜G6 × 4つの向き、止まり） ----
    rows = []
    for n in sorted(GUARDS, key=lambda s: int(s[1:])):
        for k in range(4):
            f = (GUARDS[n][2] + 90 * k) % 360
            x = guard(n, turn=None, angle=A[0], rng_=A[1], face=f)
            y = guard(n, turn=None, angle=B[0], rng_=B[1], face=f)
            rows.append({"guard": n, "face": f, "found_a": rate(pts, [x]), "found_b": rate(pts, [y]),
                         "area_a": visible_area_one(x), "area_b": visible_area_one(y),
                         "ywidth_a": y_width(x), "ywidth_b": y_width(y)})
    for x in rows:
        x["diff_pt"] = 100 * (x["found_a"] - x["found_b"])
        x["ywidth_diff"] = x["ywidth_a"] - x["ywidth_b"]
    print("24", round(time.time() - T0, 1))
    fa24 = np.array([x["found_a"] for x in rows]); fb24 = np.array([x["found_b"] for x in rows])
    wd = np.array([x["ywidth_diff"] for x in rows]); dd = fa24 - fb24
    pick = lambda n, f: next(x for x in rows if x["guard"] == n and x["face"] == f)
    out["all24"] = {"mean_found_a": float(fa24.mean()), "mean_found_b": float(fb24.mean()),
                    "a_higher": int((fa24 > fb24).sum()), "b_higher": int((fa24 < fb24).sum()), "same": int((fa24 == fb24).sum()),
                    "mean_area_a": float(np.mean([x["area_a"] for x in rows])), "mean_area_b": float(np.mean([x["area_b"] for x in rows])),
                    "n_area_equal_formula_both": int(sum(abs(x["area_a"] - m["sector_a"]) < 0.01 and abs(x["area_b"] - m["sector_b"]) < 0.01 for x in rows)),
                    "sign_match_width_vs_found": int(((wd > 0) == (dd > 0)).sum()),
                    "n_width_a_wider": int((wd > 0).sum()),
                    "max_diff": max(rows, key=lambda x: x["diff_pt"]), "min_diff": min(rows, key=lambda x: x["diff_pt"]),
                    "G3_270": pick("G3", 270.0), "G1_0": pick("G1", 0.0), "G1_180": pick("G1", 180.0)}
    for lab, cond in (("left_right", lambda f: f % 180 == 0), ("up_down", lambda f: f % 180 == 90)):
        sub = [x for x in rows if cond(x["face"])]
        out["all24"]["by_facing_" + lab] = {"n": len(sub), "a_higher": int(sum(x["diff_pt"] > 0 for x in sub)),
                                            "mean_found_a": float(np.mean([x["found_a"] for x in sub])),
                                            "mean_found_b": float(np.mean([x["found_b"] for x in sub])),
                                            "mean_diff_pt": float(np.mean([x["diff_pt"] for x in sub]))}
    out["all24_rows"] = rows

    # ---- 既定の3人を回す（5秒ごと）で角度・距離だけを変える ----
    out["three_rotating"] = {"found_a": rate(pts, [guard(n, angle=A[0], rng_=A[1]) for n in DEFAULT_GUARDS]),
                             "found_b": rate(pts, [guard(n, angle=B[0], rng_=B[1]) for n in DEFAULT_GUARDS])}
    del pts
    reb = []
    for k in range(1, 6):
        wk2 = make_walkers(seed=NO * 100 + k)
        p2 = walker_points(wk2)
        a_, b_ = rate(p2, [ga]), rate(p2, [gb])
        reb.append({"seed": NO * 100 + k, "found_a": a_, "found_b": b_, "diff_pt": 100 * (a_ - b_)})
        del p2, wk2
    out["rebuild"] = reb
    print("rebuild", round(time.time() - T0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "all24.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "fan_outline_main.csv", "w", encoding="utf-8") as f:
        f.write("shape,i,x,y\n")
        for lab, g in (("180deg_r7", ga), ("60deg_r12", gb)):
            ex, ey = outline(g, n_ray=180)
            for i, (xx, yy) in enumerate(zip(ex, ey)):
                f.write(f"{lab},{i},{xx:.4f},{yy:.4f}\n")

    # ---- 図1：床の上の2つの扇と見つかる割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ax.add_patch(Rectangle((0, 0), 40, 40, fill=False, ec=INK, lw=1))
    for (x0, x1, y0, y1), nm in zip(RECTS, RECT_NAMES):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=GRAY))
        if y1 >= 40:
            ax.text(x0 - 0.4, y0 + 0.5, nm, ha="right", va="bottom", fontsize=7, color=INK)
        else:
            ax.text((x0 + x1) / 2, y1 + 0.4, nm, ha="center", va="bottom", fontsize=7, color=INK)
    for g, col, lab in ((ga, ORANGE, "180度・距離7"), (gb, BLUE, "60度・距離12")):
        ex, ey = outline(g, n_ray=720)
        ax.add_patch(Polygon(np.c_[np.r_[g["x"], ex], np.r_[g["y"], ey]], closed=True, fc=col, alpha=0.25, ec=col, lw=1.2, label=lab))
    ax.plot(12, 20, "o", color=INK, ms=4); ax.text(12.4, 20.4, "G1", fontsize=8)
    # 矢印と文字は内の壁 W2（x 24〜25、y 32〜40）にかからないよう、その左に置く
    ax.annotate("", xy=(22.5, 35.0), xytext=(1.5, 35.0), arrowprops={"arrowstyle": "->", "color": GRAY})
    ax.text(1.5, 35.6, "通る人は入口（左）から出口（右）へ", ha="left", va="bottom", fontsize=8, color=INK)
    ax.set_xlim(0, 40); ax.set_ylim(0, 40); ax.set_aspect("equal")
    ax.set_xticks(range(0, 41, 10)); ax.set_yticks(range(0, 41, 10))
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("G1 止まり・入口の方（180度）を向く", fontsize=11)
    ax = axes[1]
    v = [100 * fa, 100 * fb]
    ax.bar([0, 1], v, 0.55, color=[ORANGE, BLUE])
    for i, vv in enumerate(v):
        ax.text(i, vv + 1.5, f"{vv:.2f}%", ha="center", fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"180度・距離7\n見える広さ{m['area_a']:.3f}", f"60度・距離12\n見える広さ{m['area_b']:.3f}"], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("見つかる割合（%）")
    ax.set_title("見える広さはほぼ同じでも見つかる割合は違う", fontsize=11)
    save(fig, f"a{NO}_two_fans.png", SRC + "。一瞬入れば見つかる決まり")

    # ---- 図2：24通り ----
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.plot([0, 100], [0, 100], color=GRAY, lw=1, ls="--")
    ax.scatter(100 * fa24, 100 * fb24, s=26, color=BLUE, zorder=3)
    for key, lab, tx, ty in (("G1_180", "G1 180度（主な比べ）", 62, 50), ("G3_270", "G3 270度（逆になる）", 18, 82), ("G1_0", "G1 0度", 66, 78)):
        x = out["all24"][key]
        px, py = 100 * x["found_a"], 100 * x["found_b"]
        ax.scatter(px, py, s=60, facecolor="none", edgecolor=ORANGE, lw=1.5, zorder=4)
        ax.annotate(lab, (px, py), (tx, ty), fontsize=8.5, arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8})
    ax.text(60, 8, "線より下：180度・距離7 が高い", fontsize=9, color=INK)
    ax.text(3, 95, "線より上：60度・距離12 が高い", fontsize=9, color=INK)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
    ax.set_xlabel("180度・距離7 で見つかる割合（%）"); ax.set_ylabel("60度・距離12 で見つかる割合（%）")
    ax.set_title(f"G1〜G6 × 4つの向き（24通り、止まり）：\n180度・距離7 が高いのは{out['all24']['a_higher']}通り", fontsize=11)
    save(fig, f"a{NO}_all24.png", SRC)

    # ---- 図3：流れに直角な幅の差と見つかる割合の差 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.axhline(0, color=GRAY, lw=0.8); ax.axvline(0, color=GRAY, lw=0.8)
    ax.scatter(wd, 100 * dd, s=26, color=BLUE)
    ax.set_xlabel("見える所の y の幅の差（180度・距離7 − 60度・距離12、マス）")
    ax.set_ylabel("見つかる割合の差（ポイント）")
    ax.set_title(f"通る人の流れ（左→右）に直角な y の幅の差と、見つかる割合の差（24通り）\n幅の広いほうが多く見つけたのは{out['all24']['sign_match_width_vs_found']}通り", fontsize=11)
    save(fig, f"a{NO}_width_vs_found.png", SRC + "。y の幅は光の筋の先と見張りの位置から出した")
    print("sec", round(time.time() - T0, 1))


if __name__ == "__main__":
    main()
