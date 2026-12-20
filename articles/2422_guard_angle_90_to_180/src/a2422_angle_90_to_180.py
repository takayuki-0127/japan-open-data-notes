"""2422 見える角度を90度から180度に倍にすると、通る人が見つかる割合も倍になるのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人に、G1 だけを止まった向き（0度＝右）、距離10 で当て、
見える角度を90度と180度にして、見える広さの比と見つかる割合の比を数える（一瞬の決まり）。
180度の扇＝90度の扇＋両わきの45度ずつ（足した分）。足した分だけを置いたときに見つかる人のうち、
90度ですでに見つかっていた人の割合も数える。
確かめ：角度60〜180度（30度刻み）、距離5・15、G2〜G6、通る人を作り直す（make_walkers(seed=242201〜242205)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, round_half_up

NO = 2422
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の見張りのゲーム、共通の場（通る人10,000人、乱数 seed 2421）"


def found_of(pts, gs):
    return c.detect(pts, gs)["found"]


def pair(pts, name, rg, a0=90.0, a1=180.0):
    g0 = c.guard(name, turn=None, rng_=rg, angle=a0)
    g1 = c.guard(name, turn=None, rng_=rg, angle=a1)
    ar0, ar1 = c.visible_area_one(g0), c.visible_area_one(g1)
    f0, f1 = found_of(pts, [g0]).mean(), found_of(pts, [g1]).mean()
    return {"guard": name, "face_deg": c.GUARDS[name][2], "range": rg, "area90": ar0, "area180": ar1,
            "area_ratio": ar1 / ar0, "found90_pct": 100 * f0, "found180_pct": 100 * f1,
            "found_ratio": float(f1 / f0), "found_diff_pt": 100 * (f1 - f0)}


def main():
    t_start = time.time()
    r = round_half_up
    got, raw = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}

    wk = c.make_walkers()
    pts = c.walker_points(wk)

    # ---- 主な比べ：G1 止まり（0度）、距離10、90度と180度 ----
    g90 = c.guard("G1", turn=None, rng_=10.0, angle=90.0)
    g180 = c.guard("G1", turn=None, rng_=10.0, angle=180.0)
    # 足した分：両わきの45度ずつ（向き +67.5度・−67.5度、角度45度）
    gL = c.guard("G1", turn=None, rng_=10.0, angle=45.0, face=67.5)
    gR = c.guard("G1", turn=None, rng_=10.0, angle=45.0, face=-67.5)
    a90, a180 = c.visible_area_one(g90), c.visible_area_one(g180)
    aL, aR = c.visible_area_one(gL), c.visible_area_one(gR)
    F90 = found_of(pts, [g90]); F180 = found_of(pts, [g180]); Fadd = found_of(pts, [gL, gR])
    main = {
        "guard": "G1", "face_deg": 0.0, "range": 10.0,
        "sector90": c.sector_area(90, 10), "sector180": c.sector_area(180, 10),
        "area90": a90, "area180": a180, "area_ratio": a180 / a90,
        "area_added_sides": aL + aR, "area_shadow_lost_90": c.sector_area(90, 10) - a90,
        "area_shadow_lost_180": c.sector_area(180, 10) - a180,
        "found90_n": int(F90.sum()), "found180_n": int(F180.sum()),
        "found90_pct": 100 * F90.mean(), "found180_pct": 100 * F180.mean(),
        "found_ratio": float(F180.mean() / F90.mean()), "found_diff_pt": 100 * (F180.mean() - F90.mean()),
        "found_if_doubled_pct": 200 * F90.mean(),
        "added_sides_found_n": int(Fadd.sum()), "added_sides_found_pct": 100 * Fadd.mean(),
        "added_sides_already_found_by90_n": int((Fadd & F90).sum()),
        "added_sides_already_found_share_pct": 100 * float((Fadd & F90).sum() / Fadd.sum()),
        "newly_found_by180_n": int((F180 & ~F90).sum()),
        "not_found90_n": int((~F90).sum()),
        "newly_found_share_of_not_found90_pct": 100 * float((F180 & ~F90).sum() / (~F90).sum()),
        "check_180_equals_90_or_sides": bool(np.array_equal(F180, F90 | Fadd)),
        "check_found90_subset_180": bool(np.all(F180[F90])),
    }
    out["main"] = main

    # ---- 確かめ1：角度60〜180度（30度刻み）、G1 止まり、距離10 ----
    by_angle = []
    for ang in (60.0, 90.0, 120.0, 150.0, 180.0):
        g = c.guard("G1", turn=None, rng_=10.0, angle=ang)
        a = c.visible_area_one(g); f = found_of(pts, [g]).mean()
        by_angle.append({"angle_deg": ang, "visible_area": a, "area_ratio_to_90": a / a90,
                         "found_pct": 100 * f, "found_ratio_to_90": float(f / F90.mean()), "angle_ratio_to_90": ang / 90.0})
    out["by_angle"] = by_angle

    # ---- 確かめ2：距離5・15（G1）、G2〜G6（距離10） ----
    by_range = [pair(pts, "G1", rg) for rg in (5.0, 10.0, 15.0)]
    by_guard = [pair(pts, nm, 10.0) for nm in c.GUARDS]
    out["by_range"] = by_range
    out["by_guard"] = by_guard

    # ---- 確かめ3：通る人を作り直す ----
    by_seed = []
    for k in range(1, 6):
        sd = NO * 100 + k
        p2 = c.walker_points(c.make_walkers(seed=sd))
        f0, f1 = found_of(p2, [g90]).mean(), found_of(p2, [g180]).mean()
        by_seed.append({"seed": sd, "found90_pct": 100 * f0, "found180_pct": 100 * f1, "found_ratio": float(f1 / f0),
                        "found_diff_pt": 100 * (f1 - f0)})
        del p2
    out["by_seed"] = by_seed

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(DATA / "by_angle.csv", by_angle)
    rows = [dict(variant=f"G1 距離{int(x['range'])}", area_ratio=x["area_ratio"], found90_pct=x["found90_pct"],
                 found180_pct=x["found180_pct"], found_ratio=x["found_ratio"]) for x in by_range]
    rows += [dict(variant=f"{x['guard']}（{int(x['face_deg'])}度）距離10", area_ratio=x["area_ratio"], found90_pct=x["found90_pct"],
                  found180_pct=x["found180_pct"], found_ratio=x["found_ratio"]) for x in by_guard if x["guard"] != "G1"]
    rows += [dict(variant=f"通る人の種{x['seed']}", area_ratio=main["area_ratio"], found90_pct=x["found90_pct"],
                  found180_pct=x["found180_pct"], found_ratio=x["found_ratio"]) for x in by_seed]
    wcsv(RES / "robust_ratio.csv", rows)

    # ---- 図1：角度と、広さの比・見つかる割合の比 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    angs = [x["angle_deg"] for x in by_angle]
    ax.plot(angs, [x["angle_ratio_to_90"] for x in by_angle], "--", color=GRAY, label="角度の比（扇の式の広さの比）")
    ax.plot(angs, [x["area_ratio_to_90"] for x in by_angle], "o-", color=LIGHT, label="見える広さの比（柱の陰を除く）")
    ax.plot(angs, [x["found_ratio_to_90"] for x in by_angle], "o-", color=BLUE, label="見つかる割合の比")
    for x in by_angle:
        if x["found_ratio_to_90"] > x["area_ratio_to_90"] + 1e-9:
            # 見つかる割合の比が上にある角度（60度）は、見つかる割合を上に、広さの比を下に書く（印と重ならないように）
            ax.text(x["angle_deg"], x["found_ratio_to_90"] + 0.05, f"{x['found_pct']:.2f}%", ha="center", va="bottom", fontsize=8, color=BLUE)
            ax.text(x["angle_deg"] + 2, x["area_ratio_to_90"] - 0.06, f"{x['area_ratio_to_90']:.3f}", ha="left", va="top", fontsize=8, color=INK)
        else:
            ax.text(x["angle_deg"], x["found_ratio_to_90"] - 0.07, f"{x['found_pct']:.2f}%", ha="center", va="top", fontsize=8, color=BLUE)
            ax.text(x["angle_deg"] - 3, x["area_ratio_to_90"] + 0.05, f"{x['area_ratio_to_90']:.3f}", ha="right", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(angs); ax.set_xticklabels([f"{int(a)}度" for a in angs])
    ax.set_ylim(0, 2.4); ax.set_ylabel("90度のときの何倍か")
    ax.set_xlabel("見える角度（G1 止まり・右向き・距離10。青の数字は見つかる割合）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("角度を倍にすると、見える広さは約2倍、見つかる割合は1.3倍")
    save(fig, f"a{NO}_by_angle.png", SRC)

    # ---- 図2：180度で見つかる人の内わけ ----
    n = pts["N"]
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    k90 = main["found90_n"]; new = main["newly_found_by180_n"]; rest = n - main["found180_n"]
    dup = main["added_sides_already_found_by90_n"]; addn = main["added_sides_found_n"]
    ax.barh(1, k90, color=BLUE, label="90度で見つかる")
    ax.barh(1, new, left=k90, color=ORANGE, label="180度で新しく見つかる")
    ax.barh(1, rest, left=k90 + new, color="#eeeeee", label="180度でも見つからない")
    ax.barh(0, dup, color=GRAY, label="足した両わきで見つかるが、90度ですでに見つかっていた")
    ax.barh(0, addn - dup, left=dup, color=ORANGE)
    ax.text(k90 / 2, 1, f"{k90:,}人", ha="center", va="center", color="white", fontsize=9)
    ax.text(k90 + new / 2, 1, f"+{new:,}人", ha="center", va="center", color="white", fontsize=9)
    ax.text(dup / 2, 0, f"{dup:,}人", ha="center", va="center", color="white", fontsize=9)
    ax.text(dup + (addn - dup) / 2, 0, f"{addn - dup:,}人", ha="center", va="center", color="white", fontsize=9)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["180度の見張り", "足した両わき45度ずつ\nだけの見張り"])
    ax.set_xlim(0, n); ax.set_xlabel("人数（通る人10,000人）")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax.set_title(f"足した両わきで見つかる{addn:,}人のうち{main['added_sides_already_found_share_pct']:.2f}%は、90度ですでに見つかっていた", fontsize=11.5)
    save(fig, f"a{NO}_breakdown.png", SRC + "。G1 止まり（右向き）距離10", y=-0.32)

    # ---- 図3：置き方を変えた確かめの比 ----
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    yy = np.arange(len(rows))[::-1]
    ax.barh(yy + 0.18, [x["area_ratio"] for x in rows], 0.34, color=LIGHT, label="見える広さの比（180度÷90度）")
    ax.barh(yy - 0.18, [x["found_ratio"] for x in rows], 0.34, color=BLUE, label="見つかる割合の比（180度÷90度）")
    for y, x in zip(yy, rows):
        ax.text(x["found_ratio"] + 0.03, y - 0.18, f"{x['found_ratio']:.3f}", va="center", fontsize=7.5)
        ax.text(x["area_ratio"] + 0.03, y + 0.18, f"{x['area_ratio']:.3f}", va="center", fontsize=7.5)
    ax.axvline(2, color=GRAY, ls="--", lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels([x["variant"] for x in rows], fontsize=8.5)
    ax.set_xlim(0, 2.8); ax.set_xlabel("何倍か（破線は2倍）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("どの置き方でも、見つかる割合の比は2倍に届かない", pad=26)
    save(fig, f"a{NO}_ratio_checks.png", SRC + "。止まった見張り、G2〜G6 は最初の向き")

    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
