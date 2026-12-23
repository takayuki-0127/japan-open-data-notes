"""3288 会場の広さを10×10から20×20へ4倍にすると、待つ相手を探す平均の歩数は、でたらめに歩くのと順に回るのとで、それぞれ何倍になるのか？（はぐれた相手探し）

でたらめに歩く場合は連立の式、順に回る場合は始めの位置と向きを全部並べて解く。
広さをほかの大きさにした場合、2人とも動く場合、見える距離、歩き方の決まりも比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hall, lap, tracks_route, tracks_wait, all_pairs, pair_mean, mean_steps, make_starts, walk_pairs, mean_band, ratio_band, field_check,
                    rounded, round_half_up, save, FIELD_EXPECTED, FIELD_SEED, PAIRS, WAITS, RES, DATA, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の会場（記事3288。乱数の種 3285）"
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]

def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, np.integer) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def write_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def walked(seed, name, hall):
    """作り直しにも使う、2万組の歩かせた歩数"""
    a, b, way = make_starts(seed, PAIRS, hall["side"]); k = list(WAITS).index(name)
    return walk_pairs(hall, a, b, way, WAITS[name], np.random.default_rng([seed, 2, k]))


def show(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def route_mean(h, both=False, sight=0):
    """順に回るときの平均（始めの位置と向きを全部並べる）"""
    t = 2 * len(lap(h)) + 2; a = tracks_route(h, t)
    return mean_steps(all_pairs(h, a, a if both else tracks_wait(h, t), sight)["left"])


def wide_random_wait(h):
    """広い会場で、待つ相手をでたらめに探す平均（逆行列で、全部の組の着くまでの平均を一度に出す）"""
    n = h["n"]; pi = h["deg"] / h["deg"].sum(); Z = np.linalg.inv(np.eye(n) - h["P"] + pi)
    return float(((np.diag(Z)[None] - Z) / pi).sum() / (n * (n - 1)))


def main():
    out = {"field_check": check_field()}; H, B = make_hall(), make_hall(20)
    rows = []
    for sd in (5, 10, 14, 20, 30):
        h = make_hall(sd); big = sd == 30; n = sd * sd
        rows.append({"side": sd, "area": n / 100, "random_wait": wide_random_wait(h) if big else pair_mean(h, "wait"), "route_wait": (2 * n - 1) / 3 if big else route_mean(h),
                     "random_random": "" if big else pair_mean(h), "route_route": "" if big else route_mean(h, True)})
    base = dict(rows[1])
    for x in rows:
        for k in WAITS: x[k + "_times"] = "" if x[k] == "" else x[k] / base[k]
    write_csv(RES / "by_side.csv", rows); out["by_side"] = {x["side"]: x for x in rows}
    out["check_20_by_inverse"] = wide_random_wait(B); out["route_formula_times"] = 799 / 199
    v = {}
    for k in ("random_wait", "route_wait"): v[k] = walked(3288, k, B), walked(FIELD_SEED, k, H)
    out["walked"] = {k: {"side20": mean_band(a), "side10": mean_band(b), "times": ratio_band(a, b)} for k, (a, b) in v.items()}
    re = []
    for s in REMAKE: re.append({"seed": s, **{k + "_times": walked(s, k, B).mean() / walked(s, k, H).mean() for k in ("random_wait", "route_wait")}})
    write_csv(RES / "remake.csv", re); out["remake"] = {k: [min(x[k] for x in re), max(x[k] for x in re)] for k in re[0] if k != "seed"}
    sight = []
    for s in (0, 1, 2):
        q = pair_mean(H, "wait", s), pair_mean(B, "wait", s), route_mean(H, sight=s), route_mean(B, sight=s)
        sight.append({"sight": s, "random_10": q[0], "random_20": q[1], "random_times": q[1] / q[0], "route_10": q[2], "route_20": q[3], "route_times": q[3] / q[2]})
    write_csv(RES / "by_sight.csv", sight); out["by_sight"] = {x["sight"]: x for x in sight}
    q = pair_mean(make_hall(edge="inside"), "wait"), pair_mean(make_hall(20, "inside"), "wait"); out["inside"] = {"side10": q[0], "side20": q[1], "times": q[1] / q[0]}
    write_json("a3288_main.json", out)
    big = rows[3]

    # 図1：10×10と20×20
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    for ax, k, c, ttl in ((axes[0], "random_wait", ORANGE, "でたらめに歩いて探す"), (axes[1], "route_wait", BLUE, "順に回って探す")):
        a, b = base[k], big[k]; ax.bar([0, 1], [a, b], .5, facecolor="white", edgecolor=c, lw=1.8)
        ax.plot([.68, 1.32], [4 * a] * 2, color=GRAY, ls="--", lw=1.8); ax.text(.64, 4 * a, f"4倍なら{show(4 * a)}", ha="right", va="center", fontsize=9.5)
        for x, y in ((0, a), (1, b)): ax.text(x, y + b * .03, show(y), ha="center", fontsize=10.5)
        ax.text(1, b * .5, show(b / a, 4) + "倍", ha="center", fontsize=13); ax.set_xticks([0, 1]); ax.set_xticklabels(["10×10", "20×20"]); ax.set_xlim(-.5, 1.5); ax.set_ylim(0, b * 1.15)
        ax.set_title(ttl, fontsize=12); ax.set_xlabel("会場の広さ（マス）")
    axes[0].set_ylabel("待つ相手に会うまでの平均の歩数"); fig.tight_layout()
    save(fig, "a3288_four_times.png", SRC + "。式で解いた値と全部並べた値。左右で縦軸の目盛りが違う", y=-0.01)

    # 図2：広さと、広さの倍率に対する伸び
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); x = [z["area"] for z in rows]; pts = []
    for k, c, mk, n in (("random_wait", ORANGE, "o", "でたらめに歩いて探す"), ("route_wait", BLUE, "s", "順に回って探す")):
        y = [z[k + "_times"] / z["area"] for z in rows]; pts.append(y); ax.plot(x, y, color=c, marker=mk, mfc="white", lw=1.8, ms=7, label=n)
    for i, z in enumerate(rows):
        ax.text(x[i], pts[0][i] + (.03 if i else -.07), show(pts[0][i]), ha="center", fontsize=9.5); ax.text(x[i], pts[1][i] - (.07 if i else -.03), show(pts[1][i]), ha="center", fontsize=9.5)
    ax.axhline(1, color=GRAY, ls="--", lw=1.4, label="広さと同じ倍率で伸びる"); ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(x); ax.set_xticklabels([f"{z['side']}×{z['side']}\n（{z['area']:g}倍）" for z in rows], fontsize=9.5)
    ax.set_ylim(0, 1.5); ax.set_xlabel("会場の広さ（10×10を1倍とした倍率）"); ax.set_ylabel("歩数の倍率÷広さの倍率"); ax.legend(frameon=False, fontsize=10, loc="lower right")
    ax.set_title("でたらめに歩く方は、広いほど広さの倍率を超えていく"); save(fig, "a3288_by_side.png", SRC + "。30×30の順は式の値", y=-0.04)
    write_csv(DATA / "growth.csv", [{"side": z["side"], "area": z["area"], "random_over_area": pts[0][i], "route_over_area": pts[1][i]} for i, z in enumerate(rows)])

    # 図3：見える距離
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, k, ttl in ((axes[0], "random_times", "でたらめに歩いて探す"), (axes[1], "route_times", "順に回って探す")):
        y = [z[k] for z in sight]; ax.bar(range(3), y, .55, facecolor="white", edgecolor=INK, lw=1.3); ax.axhline(4, color=GRAY, ls="--", lw=1.6, label="4倍")
        for i, z in enumerate(y): ax.text(i, z + .12, show(z, 4) + "倍", ha="center", fontsize=10.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["0マス", "1マス", "2マス"]); ax.set_xlabel("見える距離（どちらの広さでも同じ）"); ax.set_title(ttl, fontsize=12); ax.set_ylim(0, 7.8)
    axes[0].legend(frameon=False, fontsize=10, loc="upper left"); axes[0].set_ylabel("20×20の歩数÷10×10の歩数"); fig.tight_layout()
    save(fig, "a3288_by_sight.png", SRC + "。式で解いた値と全部並べた値", y=-0.01)


if __name__ == "__main__":
    main()
