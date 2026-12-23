"""3286 片方が端から順に回るとき、もう片方は待つのと順に回るのとで、会うまでの平均の歩数は何歩違い、でたらめに歩くときの差とくらべて大きいのか、小さいのか？（はぐれた相手探し）

順に回る場合は始めの位置と向きを全部並べ、でたらめに歩く場合は2人の位置の割合を1歩ずつ送って解く。
2人の回る道が違う置き方では、いつまでも会えない組の割合と、会えた組だけの平均を分けて数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hall, tracks_route, tracks_wait, all_pairs, exact_left, mean_steps, make_starts, walk_pairs, mean_band, field_check,
                    rounded, round_half_up, save, FIELD_EXPECTED, FIELD_SEED, PAIRS, WAITS, RES, DATA, BLUE, ORANGE, INK, LIGHT)

SRC = "出典：作成者が置いた架空の会場（記事3286。乱数の種 3285）"
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
T = 800   # 道の1往復は198歩なので、ここまでに会わない組は、いつまでも会わない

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


def ring_tracks(side=10):
    """輪の形に1周する道（左の列を下りに使う）を、両方の向きに回る人のマス［始めの位置×向き, 時刻］"""
    p = [0] + [side * r + c for r in range(side) for c in (range(1, side) if r % 2 == 0 else range(side - 1, 0, -1))]
    p = np.array(p + [side * r for r in range(side - 1, 0, -1)]); n = len(p)
    at = np.empty(n, int); at[p] = np.arange(n); t = np.arange(T + 1)
    return np.stack([p[(at[:, None] + t) % n], p[(at[:, None] - t) % n]], 1).reshape(-1, T + 1)


def summary(z):
    """会えない組の割合と、会えた組だけの平均。会えない組があれば、全部の組の平均は出さない"""
    f = z["first"][z["use"]]; never = 100 * float((f < 0).mean())
    return {"never_pct": never, "met_only_mean": float(f[f >= 0].mean()), "all_mean": float(f.mean()) if never == 0 else None, "longest_met": int(f.max())}


def main():
    out = {"field_check": check_field()}
    H = make_hall(); RT, WT = tracks_route(H, T), tracks_wait(H, T)
    m = {k: mean_steps(exact_left(H, k)) for k in WAITS}
    d1, d2 = m["route_wait"] - m["route_route"], m["random_wait"] - m["random_random"]
    out["main"] = {**m, "diff_route": d1, "diff_random": d2, "diff_random_over_route": d2 / d1, "ratio_route": m["route_wait"] / m["route_route"],
                   "ratio_random": m["random_wait"] / m["random_random"], "wait_random_minus_route": m["random_wait"] - m["route_wait"]}
    v = {k: walked(FIELD_SEED, k, H) for k in WAITS}
    out["walked"] = {**{k: mean_band(x) for k, x in v.items()}, "diff_route": mean_band(v["route_wait"] - v["route_route"]), "diff_random": mean_band(v["random_wait"] - v["random_random"])}
    rows = []
    for s in REMAKE:
        q = {k: walked(s, k, H).mean() for k in WAITS}
        rows.append({"seed": s, **q, "diff_route": q["route_wait"] - q["route_route"], "diff_random": q["random_wait"] - q["random_random"]})
    write_csv(RES / "remake.csv", rows); out["remake"] = {k: [min(z[k] for z in rows), max(z[k] for z in rows)] for k in rows[0] if k != "seed"}
    a, b, way = make_starts(); out["route_and_random"] = mean_band(walk_pairs(H, a, b, way, ("route", "random"), np.random.default_rng([3286, 0])))
    # 組ごとの差（始めの位置と向きの全部の組）
    q, z = all_pairs(H, RT, WT), all_pairs(H, RT, RT); u = q["use"]; df = (q["first"] - z["first"])[u]
    out["by_pair"] = {"shorter_pct": 100 * float((df > 0).mean()), "same_pct": 100 * float((df == 0).mean()), "longer_pct": 100 * float((df < 0).mean()), "largest_gain": int(df.max()), "largest_loss": int(-df.min())}
    way1 = np.tile([1, 0], 100); same = way1[:, None] == way1
    out["by_way"] = {"same": float(z["first"][same & u].mean()), "opposite": float(z["first"][~same & u].mean())}
    val, cnt = np.unique(df, return_counts=True); write_csv(DATA / "gain_by_pair.csv", [{"wait_minus_both": int(p), "pairs": int(c), "pct": 100 * c / len(df)} for p, c in zip(val, cnt)])
    # 道の置き方
    C = tracks_route(H, T, H["path"] // 10 + 10 * (H["path"] % 10)); G = ring_tracks()
    paths = {"same_path": z, "same_path_wait": q, "row_and_column": all_pairs(H, RT, C), "row_and_column_wait": q, "ring": all_pairs(H, G, G), "ring_wait": all_pairs(H, G, WT)}
    out["paths"] = {k: summary(x) for k, x in paths.items()}
    zr = paths["ring"]; out["ring_by_way_never_pct"] = {"same": 100 * float((zr["first"][same & u] < 0).mean()), "opposite": 100 * float((zr["first"][~same & u] < 0).mean())}
    write_csv(RES / "paths.csv", [{"setting": k, **{c: ("" if y is None else y) for c, y in x.items()}} for k, x in out["paths"].items()])
    sight = []
    for s in (0, 1, 2):
        e = {k: mean_steps(exact_left(H, k, sight=s)) for k in WAITS}
        sight.append({"sight": s, **e, "diff_route": e["route_wait"] - e["route_route"], "diff_random": e["random_wait"] - e["random_random"]})
    write_csv(RES / "by_sight.csv", sight); out["by_sight"] = {x["sight"]: x for x in sight}
    write_json("a3286_main.json", out)

    # 図1：4つの動き方の平均
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); names = ["random_wait", "random_random", "route_wait", "route_route"]; xs = [0, .8, 2.1, 2.9]
    for x, k, c in zip(xs, names, (ORANGE, ORANGE, BLUE, BLUE)):
        ax.bar(x, m[k], .62, facecolor="white" if k.endswith("wait") else c, edgecolor=c, lw=1.8); ax.text(x, m[k] + 5, show(m[k], 2), ha="center", fontsize=10.5)
    ax.text(.4, 312, f"差 {show(d2)}歩", ha="center", fontsize=12); ax.text(2.5, 107, f"差 {show(d1)}歩", ha="center", fontsize=12)
    ax.set_xticks(xs); ax.set_xticklabels(["片方がでたらめ\nもう片方は待つ", "2人とも\nでたらめ", "片方が順に回る\nもう片方は待つ", "2人とも\n順に回る（同じ道）"], fontsize=10)
    ax.set_ylim(0, 345); ax.set_ylabel("会うまでの平均の歩数"); ax.set_title("待つか動くかの差は、順に回るこの場ではずっと小さい")
    save(fig, "a3286_four_ways.png", SRC + "。全部並べた値と式で解いた値", y=-0.04)

    # 図2：組ごとの差
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); e = np.arange(-100, 101, 10); h, _ = np.histogram(df, bins=np.append(e, 110)); h = 100 * h / len(df)
    ax.bar(e + 5, h, 9.2, facecolor="white", edgecolor=INK, lw=1.2); ax.axvline(0, color=INK, ls=":", lw=1.4)
    ax.set_ylim(0, h.max() * 1.35); ax.set_xticks(np.arange(-100, 111, 20)); ax.set_xlabel("待つときの歩数 − 2人とも回るときの歩数（10歩ごと。0は右の棒に入る）"); ax.set_ylabel("組の割合（%）")
    ax.text(-52, h.max() * 1.2, f"2人とも回ると長くなる\n{show(out['by_pair']['longer_pct'])}%", ha="center", va="center", fontsize=10.5)
    ax.text(58, h.max() * 1.2, f"2人とも回ると短くなる\n{show(out['by_pair']['shorter_pct'])}%", ha="center", va="center", fontsize=10.5)
    ax.set_title("平均では短くなっても、組ごとには長くなる組がある"); save(fig, "a3286_by_pair.png", SRC + "。始めの位置と向きの全部の組", y=-0.04)

    # 図3：道の置き方と会えない組
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); ks = ["same_path_wait", "same_path", "row_and_column", "ring"]
    lab = ["片方は待つ", "2人とも回る・同じ道", "2人とも回る・横の道と縦の道", "2人とも回る・輪の道"]; nv = [out["paths"][k]["never_pct"] for k in ks]
    for i, (k, n) in enumerate(zip(ks, nv)):
        ax.barh(i, 100 - n, .58, facecolor="white" if i == 0 else BLUE, edgecolor=BLUE, lw=1.6)
        if n: ax.barh(i, n, .58, left=100 - n, facecolor=LIGHT, edgecolor=INK, hatch="///", lw=.8)
        ax.text(101.5, i, f"会えた組の平均 {show(out['paths'][k]['met_only_mean'])}歩\n会えない組 {show(n) if n else 0}%", va="center", fontsize=9.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, label="会えた組（待つ）"), Patch(facecolor=BLUE, label="会えた組（2人とも回る）"), Patch(facecolor=LIGHT, edgecolor=INK, hatch="///", label="いつまでも会えない組")],
              frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.15))
    ax.set_yticks(range(4)); ax.set_yticklabels(lab, fontsize=10); ax.invert_yaxis(); ax.set_xlim(0, 100.4); ax.set_xlabel("組の割合（%）")
    ax.set_title("2人とも回るとき、道の置き方しだいで会えない組が残る"); save(fig, "a3286_paths.png", SRC + "。全部並べた値。「片方は待つ」は折り返して戻る道の値", y=-0.13)


if __name__ == "__main__":
    main()
