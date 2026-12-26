"""3781 同じ高さ1.8mの塀が南にある庭と東にある庭とでは、冬と夏で、日の当たる時間の減りはどちらが何時間ずつ大きいのか？

塀だけの庭（乱数なし）を、1分刻み・12.5cmおきの3,072か所で数える。塀のない庭との差を「減り」とする。
刻み・場所の間隔・塀の長さと高さ・緯度・調べる高さを変えた確かめも数える。
"""
import csv, json, time
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の庭（記事3781。塀だけの庭で、乱数は使っていない）"
FINE_STEP, FINE_GRID = 1.0, 0.125      # 分、m
DAYS = (WINTER, SUMMER)
SUN_MAP = LinearSegmentedColormap.from_list("sun", ["white", GOLD])


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for x in rows:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])


def r2(v):
    """小数2桁に四捨五入した文字（図の数字）"""
    return f"{round_half_up(round(float(v), 9), 2):.2f}"


def alone(box, days, **m):
    """塀1枚だけの庭の、日の当たる時間 [日, y, x]"""
    m = {"step": FINE_STEP, "grid": FINE_GRID, **m}
    return np.concatenate([sun_hours(np.asarray(box, float).reshape(1, 1, 5), d, **m)[0] for d in np.atleast_1d(days)])


def cuts(days=DAYS, south=None, east=None, **m):
    """塀のない庭の時間と、南の塀・東の塀の減り。どれも [日, y, x]"""
    none = alone(wall_box(0), days, **m)
    return none, none - alone(wall_box() if south is None else south, days, **m), none - alone(wall_box(WALL, "E") if east is None else east, days, **m)


def summary(name, **m):
    n, s, e = (v.mean((1, 2)) for v in cuts(**m)); r = {"case": name}
    for k, d in enumerate(("winter", "summer")):
        r.update({f"{d}_no_wall": float(n[k]), f"{d}_south_cut": float(s[k]), f"{d}_east_cut": float(e[k]), f"{d}_south_minus_east": float(s[k] - e[k])})
    return r


def reach(day, step=0.25):
    """塀が東西へいくらでも長いとしたときの、南の塀の影が北へ届く距離の、1日のいちばん大きい値（m）"""
    s = sun_day(day, step)[1]
    return float(((WALL - POT) * -s[1] / s[2]).max())


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    none, S, E = cuts(); g = FINE_GRID; m1 = int(round(1 / g))
    out["main"] = summary("主な場")
    out["main"].update(winter_ratio_south_over_east=float(S[0].mean() / E[0].mean()), summer_ratio_east_over_south=float(E[1].mean() / S[1].mean()))
    W = cuts(east=wall_box(WALL, "W"))[2]
    out["west_equals_east_mirrored"] = bool(np.array_equal(W[:, :, ::-1], E)); out["west_cut"] = [float(v) for v in W.mean((1, 2))]
    zone = []
    for k, d in enumerate(("冬", "夏")):
        zone.append({"season": d, "south_within_1m": float(S[k][:m1].mean()), "south_beyond_1m": float(S[k][m1:].mean()), "south_beyond_1m_max": float(S[k][m1:].max()),
                     "east_within_1m": float(E[k][:, -m1:].mean()), "east_beyond_1m": float(E[k][:, :-m1].mean())})
    out["zones"] = zone
    out["summer_reach"] = {"counted_m": reach(SUMMER), "formula_noon_m": float((WALL - POT) / np.tan(np.radians(90 - LAT + TILT))),
                           "beyond_1m_max_by_grid_step": {f"{a}cm・{b}分": float(cuts(SUMMER, grid=a / 100, step=b)[1][0][int(round(100 / a)):].max()) for a, b in ((12.5, 1.0), (12.5, 0.5), (6.25, 0.5))}}
    # 同じ場所で、南の塀と東の塀のどちらの減りが大きいか
    out["same_place"] = [{"season": d, "south_bigger_pct": float(100 * (S[k] > E[k] + 1e-9).mean()), "east_bigger_pct": float(100 * (E[k] > S[k] + 1e-9).mean()), "same_pct": float(100 * (np.abs(S[k] - E[k]) <= 1e-9).mean())} for k, d in enumerate(("冬", "夏"))]
    dist = []
    for q in range(32):       # 塀からの距離25cmごと（南の塀は6mまで、東の塀は8mまで）
        a, b = 2 * q, 2 * q + 2
        dist.append({"from_wall_m": (q + .5) * .25, **{f"{n}_south_cut": float(S[k][a:b].mean()) if b <= S.shape[1] else "" for k, n in enumerate(("winter", "summer"))},
                     **{f"{n}_east_cut": float(E[k][:, ::-1][:, a:b].mean()) for k, n in enumerate(("winter", "summer"))}})
    n, s, e = (v.mean((1, 2)) for v in cuts(MONTHS))
    months = [{"month": k + 1, "no_wall": float(n[k]), "south_cut": float(s[k]), "east_cut": float(e[k]), "south_minus_east": float(s[k] - e[k])} for k in range(12)]
    out["months"] = months
    print("main", round(time.time() - t0, 1), flush=True)
    long = dict(south=[-30, WIDE + 30, 0, 0, WALL], east=[WIDE, WIDE, -30, DEEP + 30, WALL])
    cases = [summary("主な場")] + [summary(k, **v) for k, v in {
        "塀の長さをどちらも6mに": dict(south=[1, 7, 0, 0, WALL]), "塀を両側へ30m延ばす": long,
        "塀の高さ0.9m": dict(south=wall_box(.9), east=wall_box(.9, "E")), "塀の高さ3.6m": dict(south=wall_box(3.6), east=wall_box(3.6, "E")),
        "北緯30度": dict(lat=30.), "北緯40度": dict(lat=40.), "地面で調べる": dict(pot=0.), "太陽が10度より上": dict(low=10.)}.items()]
    fine = [summary("主な場（1分・12.5cm）")] + [summary(k, **v) for k, v in {
        "5分": dict(step=5.), "0.5分": dict(step=.5), "0.25分": dict(step=.25), "場所50cmおき": dict(grid=.5), "場所25cmおき": dict(grid=.25), "場所6.25cmおき": dict(grid=.0625)}.items()]
    for r in fine: r["summer_ratio_east_over_south"] = r["summer_east_cut"] / r["summer_south_cut"]
    out["cases"], out["fine"] = cases, fine
    json.dump(out, open(RES / "a3781_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for nme, r in (("months", months), ("cases", cases), ("fine", fine)): wcsv(RES / f"{nme}.csv", r)
    wcsv(DATA / "by_distance.csv", dist)

    # 図1：庭の地図
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.3)); hrs = [none - S, none - E]
    for i, (sn, k) in enumerate((("冬のいちばん短い日", 0), ("夏のいちばん長い日", 1))):
        for j, w in enumerate(("南", "東")):
            a = ax[i, j]; im = a.imshow(hrs[j][k], origin="lower", extent=(0, WIDE, 0, DEEP), cmap=SUN_MAP, vmin=0, vmax=14, interpolation="nearest")
            a.plot(*(([0, WIDE], [0, 0]) if j == 0 else ([WIDE, WIDE], [0, DEEP])), color=BROWN, lw=6, solid_capstyle="butt", clip_on=False)
            a.set_xlim(0, WIDE); a.set_ylim(0, DEEP); a.set_title(f"{sn}・{w}の塀：平均{r2(hrs[j][k].mean())}時間（減り{r2((S, E)[j][k].mean())}時間）", fontsize=10.5)
            a.set_xlabel("東西（m）", fontsize=9); a.set_ylabel("南北（m）", fontsize=9)
            for sp in a.spines.values(): sp.set_visible(True); sp.set_color(GRAY)
            a.annotate("北", (.4, 5.65), (.4, 4.55), ha="center", fontsize=9, arrowprops=dict(arrowstyle="->", color=INK), va="center")
    fig.tight_layout(rect=(0, .03, .92, 1)); cb = fig.colorbar(im, cax=fig.add_axes([.935, .15, .015, .7])); cb.set_label("日の当たる時間（時間）")
    fig.legend(handles=[Line2D([], [], color=BROWN, lw=5, label="高さ1.8mの塀")], loc="lower center", bbox_to_anchor=(.5, 0), bbox_transform=fig.transFigure, frameon=False, fontsize=9.5)
    save(fig, "a3781_maps.png", SRC)

    # 図2：各月の減り
    fig, ax = plt.subplots(figsize=(10, 4.6)); x = np.arange(12); col = [BLUE] * 2 + [GREEN] * 3 + [ORANGE] * 3 + [GREEN] * 3 + [BLUE]
    ax.bar(x - .2, s, .38, color=col, edgecolor=INK, lw=.6); ax.bar(x + .2, e, .38, color="white", edgecolor=col, hatch="////", lw=1)
    for xx, a, b in zip(x, s, e): ax.text(xx - .2, a + .05, r2(a), ha="center", fontsize=7.8); ax.text(xx + .2, b + .05, r2(b), ha="center", fontsize=7.8)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}月" for k in range(1, 13)]); ax.set_ylim(0, 4.9); ax.set_ylabel("庭の平均の減り（1日あたりの時間）"); ax.set_xlabel("各月の15日")
    ax.legend(handles=[Patch(fc=GRAY, ec=INK, label="塗り：南の塀"), Patch(fc="white", ec=GRAY, hatch="////", label="斜線：東の塀"), Patch(fc=BLUE, label="12〜2月"), Patch(fc=GREEN, label="3〜5月・9〜11月"), Patch(fc=ORANGE, label="6〜8月")], frameon=False, fontsize=9, ncol=5, loc="upper center")
    ax.set_title("この塀の長さでは、4〜9月は東の塀、10〜3月は南の塀のほうが大きく減らす", fontsize=12); save(fig, "a3781_months.png", SRC)

    # 図3：塀からの距離
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True); d = [r["from_wall_m"] for r in dist]
    for a, nme, c, t in zip(ax, ("winter", "summer"), (BLUE, ORANGE), ("冬のいちばん短い日", "夏のいちばん長い日")):
        a.plot(d[:24], [r[f"{nme}_south_cut"] for r in dist[:24]], color=c, lw=2.2, label="南の塀"); a.plot(d, [r[f"{nme}_east_cut"] for r in dist], color=c, lw=2.2, ls="--", label="東の塀")
        a.set_xlim(0, 8); a.set_ylim(0, 9.6); a.set_xlabel("塀からの距離（m、25cmごとの平均）"); a.set_title(t, fontsize=12); a.legend(frameon=False)
    ax[0].set_ylabel("減り（1日あたりの時間）"); fig.tight_layout(); save(fig, "a3781_distance.png", SRC + "。庭の奥行きは、南の塀から6m、東の塀から8m")
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1))


if __name__ == "__main__":
    main()
