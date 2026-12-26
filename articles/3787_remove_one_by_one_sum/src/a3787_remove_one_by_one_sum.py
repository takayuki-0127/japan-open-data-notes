"""3787 塀と3つの家を1つずつなくしたときに増える冬の日の当たる時間を足すと、全部なくしたときに増える時間の何%にしかならないのか？（植木の日当たり）

かげの出どころを分けるための計算。300の架空の庭で、塀・家を1つずつ除いた時間、全部除いた時間、重なりの内わけを数える。
この場面だけの乱数はない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from common import *

MODES = {   # 場の決まりを1つだけ変える
    "北緯30度": dict(lat=30.0), "北緯40度": dict(lat=40.0), "塀なし": dict(wall=0.0), "家の高さ5〜9m": dict(height=(5.0, 9.0)),
    "家を2m遠くに（3〜6m）": dict(gap=(3.0, 6.0)), "4つの側の全部に家": dict(four=True), "地面で調べる": dict(pot=0.0),
    "高さ60cmで調べる": dict(pot=0.6), "太陽が10度より上だけ": dict(low=10.0),
}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
FINE = {"10分刻み": dict(step=10.0), "2.5分刻み": dict(step=2.5), "1.25分刻み": dict(step=1.25), "場所を25cmおき": dict(grid=0.25)}
SUNKEYS = ("step", "grid", "pot", "lat", "low")
SUN_MAP = LinearSegmentedColormap.from_list("sun", ["#ffffff", GOLD])


def hours(days, seed=FIELD_SEED, runs=RUNS, each=False, **m):
    """場の決まり m を変えた庭の、日の当たる時間"""
    s = {k: m.pop(k) for k in list(m) if k in SUNKEYS}
    return sun_hours(field_yards(seed, runs, **m), days, each=each, **s)


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})


def draw_yard(ax, boxes, value, vmax, title, ring=None):
    """庭を上から見た図。北が上。value は置き場所ごとの時間"""
    im = ax.imshow(value, origin="lower", extent=(0, WIDE, 0, DEEP), cmap=SUN_MAP, vmin=0, vmax=vmax, zorder=1)
    for k, (w, e, s, n, h) in enumerate(boxes):
        if k == 0:
            ax.plot([w, e], [s, n], color=BROWN, lw=4, zorder=3)
        else:
            ax.add_patch(Rectangle((w, s), e - w, n - s, facecolor=BROWN, alpha=0.45, edgecolor=BROWN, zorder=2))
    if ring is not None:
        xs, ys = places(DEEP / value.shape[0])
        y, x = np.nonzero(ring)
        ax.scatter(xs[x], ys[y], s=26, facecolor="none", edgecolor=INK, lw=1.1, zorder=4)
    ax.text(1.0, 1.02, "↑北", transform=ax.transAxes, ha="right", va="bottom", fontsize=10)
    ax.set_xlim(-4, 12); ax.set_ylim(-4, 10); ax.set_aspect("equal"); ax.set_title(title, fontsize=11)
    ax.set_xlabel("東西（m）", fontsize=9); ax.set_ylabel("南北（m）", fontsize=9); ax.tick_params(labelsize=8)
    return im


SRC = "出典：作成者が置いた架空の庭（乱数の種 3777）"


SIDE_NAME = {"塀": "塀", "S": "南の家", "E": "東の家", "W": "西の家", "N": "北の家"}
KEYS = ["塀", "S", "E", "W", "N"]


def missing_side():
    """庭ごとの、家のない側"""
    u = np.random.default_rng(FIELD_SEED).random((RUNS, 16))[:, 0]
    return np.array(list(SIDES))[(u * 4).astype(int)]


def one_by_one(day=WINTER, **m):
    """庭ごとの（今、全部なくしたときの増え、1つずつなくしたときの増え [庭, 箱]）"""
    h = hours(day, each=True, **m)[:, 0].mean((2, 3))
    return h[:, 1], h[:, 0] - h[:, 1], h[:, 2:] - h[:, 1:2]


def pct(day=WINTER, **m):
    _, all_, one = one_by_one(day, **m)
    return float(100 * one.sum() / all_.sum())


def pct_band(one, all_):
    return [100 * v for v in ratio_band(one.sum(1), all_)]


def overlap(yards, miss, day=WINTER):
    """かげの時間を、かげにしている物の組ごとに分ける。返り値は {組: 庭ごとの平均時間}"""
    xs, ys = places(); s = sun_day(day)[1]; out = {}
    for r, b in enumerate(yards):
        who = ["塀"] + [v for v in SIDES if v != miss[r]]
        code = (shaded(b, xs, ys, s) * (1 << np.arange(4))[:, None, None, None]).sum(0)
        for c, n in zip(*np.unique(code, return_counts=True)):
            if c:
                k = tuple(who[i] for i in range(4) if c >> i & 1)
                out.setdefault(k, np.zeros(len(yards)))[r] = n / code[..., 0].size * STEP / 60
    return out


def main():
    out = {"field_check": check()}
    yards, miss = field_yards(), missing_side()
    now, all_, one = one_by_one()
    p = 100 * one.sum(1) / all_
    out["main"] = {"now": mean_band(now), "all_removed_hours": float((now + all_).mean()), "gain_all": mean_band(all_), "gain_one_by_one_sum": mean_band(one.sum(1)),
                   "pct": pct_band(one, all_), "gap": mean_band(all_ - one.sum(1)), "pct_per_yard_q10_50_90": [float(q_inv(p, q)) for q in (.1, .5, .9)],
                   "yards_95_or_more_pct": float(100 * (p >= 95).mean()), "yards_below_100_pct": float(100 * (p < 100 - 1e-9).mean())}
    side = {k: np.zeros(RUNS) for k in KEYS}; side["塀"] = one[:, 0]
    for r in range(RUNS):
        for i, v in enumerate([v for v in SIDES if v != miss[r]]):
            side[v][r] = one[r, i + 1]
    out["each"] = [{"name": SIDE_NAME[k], "yards_with_it": int(RUNS if k == "塀" else (miss != k).sum()), "gain_all_yards": mean_band(side[k]),
                    "gain_where_it_stands": mean_band(side[k][miss != k])} for k in KEYS]
    ov = overlap(yards, miss)
    many = {k: v for k, v in ov.items() if len(k) >= 2}
    tot = float(sum(v.mean() for v in many.values()))
    label = lambda k: "＋".join(SIDE_NAME[v] for v in k)
    out["overlap"] = {"hours_two_or_more": tot, "equals_gap": bool(abs(tot - (all_ - one.sum(1)).mean()) < 1e-9),
                      "sets": sorted([{"set": label(k), "members": len(k), "hours": mean_band(v), "share_pct": float(100 * v.mean() / tot)} for k, v in many.items()], key=lambda r: -r["hours"][0]),
                      "with_wall_and_south_pct": float(100 * sum(v.mean() for k, v in many.items() if "塀" in k and "S" in k) / tot),
                      "with_wall_pct": float(100 * sum(v.mean() for k, v in many.items() if "塀" in k) / tot),
                      "houses_only_pct": float(100 * sum(v.mean() for k, v in many.items() if "塀" not in k) / tot)}
    south = miss != "S"
    grp = [("南に家がない", ~south), ("南に家がある", south)] + [(f"南に家があり、{n}にない", miss == k) for n, k in (("東", "E"), ("西", "W"), ("北", "N"))]
    out["by_missing_side"] = [{"name": n, "yards": int(w.sum()), "pct": pct_band(one[w], all_[w]), "gain_one_by_one_sum": float(one[w].sum(1).mean()), "gain_all": float(all_[w].mean())} for n, w in grp]
    seas = []
    for n, d in (("12月21日", WINTER), ("10月15日", OCT), ("6月21日", SUMMER)):
        a, b, c = one_by_one(d); seas.append({"name": n, "now": float(a.mean()), "gain_one_by_one_sum": float(c.sum(1).mean()), "gain_all": float(b.mean()), "pct": pct_band(c, b)})
    out["seasons"] = seas
    b = yards[:, 1:]; pair = [(b[:, i, 0] < b[:, j, 1]) & (b[:, j, 0] < b[:, i, 1]) & (b[:, i, 2] < b[:, j, 3]) & (b[:, j, 2] < b[:, i, 3]) for i, j in ((0, 1), (0, 2), (1, 2))]
    clash = np.any(pair, axis=0)      # 家どうしの箱が重なって置かれた庭（重なりを避ける決まりは置いていない）
    out["house_boxes_overlap"] = {"yards": int(clash.sum()), "pct_without_them": pct_band(one[~clash], all_[~clash])}
    rm = [pct(seed=s) for s in REMAKE]
    out["remake"] = {"seeds": REMAKE, "values": rm, "range": [min(rm), max(rm)]}
    out["modes"] = [{"name": "共通の場", "pct": out["main"]["pct"][0]}] + [{"name": n, "pct": pct(**m)} for n, m in MODES.items()]
    out["fine"] = [{"name": "5分刻み・50cmおき（主）", "pct": out["main"]["pct"][0]}] + [{"name": n, "pct": pct(**m)} for n, m in FINE.items()]

    json.dump(out, open(RES / "a3787_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "overlap.csv", [{"set": r["set"], "members": r["members"], "hours": r["hours"][0], "share_pct": r["share_pct"]} for r in out["overlap"]["sets"]])
    write_csv(RES / "places.csv", [{"group": g, "name": r["name"], "pct": r["pct"]} for g, t in (("決まりを1つ変える", out["modes"]), ("刻みを変える", out["fine"])) for r in t]
              + [{"group": "庭を作り直す", "name": f"種 {s}", "pct": v} for s, v in zip(REMAKE, rm)])
    write_csv(DATA / "per_yard.csv", [{"yard": r + 1, "side_without_house": {"S": "南", "E": "東", "W": "西", "N": "北"}[miss[r]], "now_hours": float(now[r]), "gain_wall": float(one[r, 0]),
                                       "gain_houses_sum": float(one[r, 1:].sum()), "gain_all": float(all_[r]), "pct": float(p[r])} for r in range(RUNS)])

    # ---- 図1：足した値と、全部なくした値 ----
    fig, ax = plt.subplots(figsize=(9, 3.9)); left = 0.0; style = [dict(color=BLUE), dict(color=BLUE, hatch="..."), dict(color=BLUE, hatch="///"), dict(color=BLUE, hatch="\\\\\\"), dict(color=BLUE)]
    for r, st in zip(out["each"], style):
        v = r["gain_all_yards"][0]
        if v > 0:
            ax.barh(1, v, left=left, height=0.5, edgecolor="white", **st)
            t = f"{r['name']}\n{round_half_up(v, 2):.2f}"
            ax.text(left + v / 2, 1.42, t, ha="center", va="center", fontsize=9)
        left += v
    a = out["main"]["gain_all"][0]
    ax.barh(0, left, height=0.5, color=BLUE, alpha=0.85); ax.barh(0, a - left, left=left, height=0.5, color=LIGHT)
    ax.text(left / 2, 0, f"1つだけがかげにしていた時間 {round_half_up(left, 2):.2f}", ha="center", va="center", color="white", fontsize=9.5)
    ax.text(left + (a - left) / 2, 0, f"2つ以上が重ねて\nかげにしていた時間 {round_half_up(a - left, 2):.2f}", ha="center", va="center", fontsize=9)
    ax.plot([left, left], [-0.25, 1.25], color=INK, ls=":", lw=1)
    ax.set_yticks([1, 0]); ax.set_yticklabels([f"1つずつなくした\n増えの合計 {round_half_up(left, 2):.2f}", f"全部なくした\n増え {round_half_up(a, 2):.2f}"]); ax.set_ylim(-0.45, 1.75); ax.set_xlim(0, 6.3)
    ax.set_xlabel("冬の日の当たる時間の増え（時間、300の庭の平均）"); ax.set_title(f"この場では、1つずつの増えを足しても、全部なくした増えの{round_half_up(out['main']['pct'][0], 0):.0f}%")
    save(fig, "a3787_sum_vs_all.png", SRC + "、12月21日。北の家は冬のかげを作らないので0")

    # ---- 図2：庭ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); bins = np.arange(30, 101, 5); bins = np.append(bins[:-1], 100.0001)
    ax.hist([p[south], p[~south]], bins=bins, stacked=True, color=[LIGHT, "white"], edgecolor=BLUE, label=["_a", "_b"])
    for pa in ax.containers[1]:
        pa.set_hatch("///")
    ax.bar(0, 0, color=LIGHT, edgecolor=BLUE, label=f"南に家がある{int(south.sum())}の庭"); ax.bar(0, 0, color="white", edgecolor=BLUE, hatch="///", label=f"南に家がない{int((~south).sum())}の庭")
    ax.axvline(out["main"]["pct"][0], color=INK, lw=1.2, ls="--"); ax.text(out["main"]["pct"][0] + 0.6, ax.get_ylim()[1] * 0.93, f"平均どうしの割り算 {round_half_up(out['main']['pct'][0], 1):.1f}%", fontsize=9)
    ax.set_xlim(30, 101); ax.set_xlabel("1つずつの増えの合計÷全部なくした増え（%）"); ax.set_ylabel("庭の数"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    ax.set_title("割合の低い庭は、塀と南の家がそろう庭に集まる")
    save(fig, "a3787_per_yard.png", SRC + "、12月21日。横は5ポイントごと")

    # ---- 図3：重なりの内わけ ----
    t = out["overlap"]["sets"]; fig, ax = plt.subplots(figsize=(8.8, 4.4)); y = np.arange(len(t))[::-1]
    ax.barh(y, [r["hours"][0] for r in t], color=BLUE, height=0.65)
    for a_, r in zip(y, t):
        ax.text(r["hours"][0] + 0.02, a_, f"{round_half_up(r['hours'][0], 3):.3f}時間（{round_half_up(r['share_pct'], 1):.1f}%）", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r["set"] for r in t]); ax.set_xlim(0, t[0]["hours"][0] * 1.3); ax.set_xlabel("重ねてかげにしている時間（時間、300の庭の平均）")
    ax.set_title("重なりのほとんどは、塀と南の家を含む組")
    save(fig, "a3787_overlap.png", SRC + "、12月21日。（　）は重なり全体に占める割合")

    # ---- 図4：日と決まりを変える ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=(1, 1.7), wspace=0.55))
    ax = axes[0]; v = [r["pct"][0] for r in seas]; ax.bar(range(3), v, color=[BLUE, GREEN, ORANGE], width=0.6)
    for i, r in enumerate(seas):
        ax.text(i, v[i] + 1.5, f"{round_half_up(v[i], 1):.1f}%", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([r["name"] for r in seas]); ax.set_ylim(0, 110); ax.set_ylabel("合計÷全部（%）"); ax.set_title("日を変える", fontsize=12)
    ax = axes[1]; t = out["modes"]; y = np.arange(len(t))[::-1]
    ax.axhspan(len(t) - 1.5, len(t) - 0.5, color="#f1f0ec", zorder=0)
    ax.scatter([r["pct"] for r in t], y, color=[BLUE] + [GRAY] * 9, s=52, zorder=3); ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in t], fontsize=9.5)
    for a_, r in zip(y, t):
        ax.text(r["pct"] + (1.6 if r["pct"] < 90 else -1.6), a_, f"{round_half_up(r['pct'], 1):.1f}", va="center", ha="left" if r["pct"] < 90 else "right", fontsize=9)
    ax.set_xlim(50, 102); ax.set_xlabel("合計÷全部（%、12月21日）"); ax.grid(axis="x", color="#e4e3de", zorder=0); ax.set_title("場の決まりを1つ変える", fontsize=12)
    save(fig, "a3787_places.png", SRC)


if __name__ == "__main__":
    main()
