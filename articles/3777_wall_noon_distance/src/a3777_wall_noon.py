"""3777 南の塀から何m離れると、冬のいちばん短い日の正午に日が当たり始めるか（植木の日当たり）

正午の太陽の高さと塀の高さから出る式の値と、塀だけの庭・家のある庭で5分・1分ずつ数えた時間を並べる。
塀だけの庭に乱数はない。家のある庭は共通の場（種3777）と作り直し5通り。
"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空の庭（記事3777）"
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
LONG = [-30.0, WIDE + 30.0, 0.0, 0.0, WALL]        # 塀を両側へ30mずつ延ばす
MID = 4.0


def wcsv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def noon_reach(wall=WALL, pot=POT, lat=LAT, day=None):
    """正午に塀の影が届く距離（m）。day がなければ太陽の傾きをちょうど−23.44度とする"""
    if day is None:
        return float((wall - pot) / np.tan(np.radians(90 - lat - TILT)))
    s = sun_at(day, 12.0, lat)
    return float((wall - pot) * -s[1] / s[2])


def lit(box, xs, ys, step, day=WINTER):
    """塀1枚の庭で、置き場所 [y, x] ごとの日の当たる時間"""
    s = sun_day(day, step)[1]
    return (~shaded(box, np.atleast_1d(np.asarray(xs, float)), np.atleast_1d(np.asarray(ys, float)), s)[0]).sum(-1) * step / 60


def lit_noon(box, xs, ys, day=WINTER):
    return ~shaded(box, np.atleast_1d(np.asarray(xs, float)), np.atleast_1d(np.asarray(ys, float)), sun_at(day, np.array([12.0])))[0][..., 0]


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # 式の値
    f = {"noon_sun_height_deg": 90 - LAT - TILT, "reach_m": noon_reach(), "reach_m_on_day355": noon_reach(day=WINTER)}
    cases = [("塀1.8m・調べる高さ30cm", 1.8, .3), ("塀1.8m・地面", 1.8, 0.), ("塀1.8m・調べる高さ60cm", 1.8, .6),
             ("塀0.9m・調べる高さ30cm", .9, .3), ("塀3.6m・調べる高さ30cm", 3.6, .3)]
    rule = [(n, lat, noon_reach(w, p, lat)) for lat in (30., 35., 40.) for n, w, p in cases]
    days = [("1月15日", 15), ("2月15日", 46), ("3月15日", 74), ("4月15日", 105), ("5月15日", 135), ("6月15日", 166), ("7月15日", 196),
            ("8月15日", 227), ("9月15日", 258), ("10月15日", 288), ("11月15日", 319), ("12月15日", 349), ("12月21日", 355)]
    byday = [(n, d, noon_reach(day=d)) for n, d in days]
    out["formula"] = {**f, "by_height_and_latitude": [dict(zip(("case", "latitude", "reach_m"), r)) for r in rule],
                      "by_day": [dict(zip(("day", "number", "reach_m"), r)) for r in byday]}
    wcsv(RES / "formula_by_height_latitude.csv", ["置き方", "北緯（度）", "正午の影が届く距離（m）"], [(n, a, f"{v:.6f}") for n, a, v in rule])
    wcsv(RES / "formula_by_day.csv", ["日", "1月1日からの番号", "正午の影が届く距離（m）"], [(n, d, f"{v:.6f}") for n, d, v in byday])

    # 正午に当たる最初の距離を、1mmおきに数える（庭の幅の5か所）
    ys = np.arange(1, 6001) / 1000
    xs = np.array([.5, 2., 4., 6., 7.5])
    out["first_lit_at_noon_m"] = {f"x{x:g}": float(ys[np.argmax(a)]) for x, a in zip(xs, lit_noon(wall_box(), xs, ys).T)}

    # 1日のどこかで当たる最初の距離（1cmおき、0.25分刻み）
    ys = np.arange(1, 601) / 100
    first = []
    allx = np.concatenate([[.25], np.arange(.5, 8, .5), [7.75]])
    for name, box in (("塀8m", wall_box()), ("塀を両側へ30m延ばす", LONG)):
        h = lit(box, allx, ys, .25)
        first += [(name, float(x), float(ys[np.argmax(h[:, k] > 0)])) for k, x in enumerate(allx)]
    out["first_lit_any_time_m"] = [dict(zip(("wall", "x_m", "first_m"), r)) for r in first]
    wcsv(RES / "first_lit_any_time.csv", ["塀", "塀の西の端からの位置（m）", "1日のどこかで当たる最初の距離（m）"], [(a, b, f"{c:.2f}") for a, b, c in first])

    # 真ん中の列の時間（1分刻み。5分・0.25分と、塀を延ばした場、家のある場も並べる）
    dist = [2.25, 2.40, 2.44, 2.45, 2.46, 2.5, 2.6, 2.75, 3.0, 3.25, 3.5, 4.0, 5.0, 5.75]
    col = {st: lit(wall_box(), MID, dist, st)[:, 0] for st in (5.0, 1.0, .25)}
    longw = lit(LONG, MID, dist, 1.0)[:, 0]
    edge = lit(wall_box(), .5, dist, 1.0)[:, 0]
    wcsv(RES / "hours_by_distance.csv", ["塀からの距離（m）", "5分刻み（時間）", "1分刻み（時間）", "0.25分刻み（時間）", "塀を両側へ30m延ばす・1分刻み（時間）", "塀の端から50cmの列・1分刻み（時間）"],
         [[f"{d:.2f}"] + [f"{v:.6f}" for v in (col[5.0][i], col[1.0][i], col[.25][i], longw[i], edge[i])] for i, d in enumerate(dist)])
    out["hours_by_distance"] = {"distance_m": dist, "step5": col[5.0].tolist(), "step1": col[1.0].tolist(), "step0.25": col[.25].tolist(),
                                "long_wall_step1": longw.tolist(), "x0.5_step1": edge.tolist(), "no_wall_step1": len(sun_day(WINTER, 1.0)[0]) / 60}
    # 50cm の間でどれだけ増えるか
    a, b = lit(wall_box(), MID, [2.44, 2.94], 1.0)[:, 0]
    c, d = lit(LONG, MID, [2.44, 2.94], 1.0)[:, 0]
    out["next_50cm"] = {"at_2.44": float(a), "at_2.94": float(b), "long_at_2.44": float(c), "long_at_2.94": float(d)}

    # 正午の影は、その日の影のうちでいちばん短いか（塀に沿って長い塀として、南から差す時刻だけ見る）
    noon = []
    for n, dd in days:
        s = sun_day(dd, 1.0)[1]; s = s[:, s[1] < 0]
        r = (WALL - POT) * -s[1] / s[2]
        noon.append((n, noon_reach(day=dd), float(r.min()), float(r.max())))
    out["reach_in_day"] = [dict(zip(("day", "noon_m", "shortest_m", "longest_m"), r)) for r in noon]
    wcsv(RES / "reach_in_day.csv", ["日", "正午の影（m）", "1日でいちばん短い影（m）", "1日でいちばん長い影（m）"], [[a] + [f"{v:.6f}" for v in b] for a, *b in noon])

    # 家のある場：塀からの距離ごとの庭の平均
    rows, places_y = {}, places()[1]
    for s in [FIELD_SEED] + REMAKE:
        rows[s] = sun_hours(field_yards(s), WINTER)[:, 0].mean(2)          # [庭, 南からの列]
    alone5 = sun_hours(np.array([[wall_box()]]), WINTER)[0, 0].mean(1)
    tab = []
    for k, y in enumerate(places_y):
        m, lo, hi = mean_band(rows[FIELD_SEED][:, k]); r = [float(rows[s][:, k].mean()) for s in REMAKE]
        tab.append(dict(distance_m=float(y), wall_only=float(alone5[k]), with_houses=m, band_low=lo, band_high=hi, remake_min=min(r), remake_max=max(r)))
    out["with_houses"] = tab
    wcsv(RES / "with_houses_by_distance.csv", ["塀からの距離（m）", "塀だけ（時間）", "家あり（時間）", "幅の下", "幅の上", "作り直しの最小", "作り直しの最大"],
         [[f"{t['distance_m']:.2f}"] + [f"{t[k]:.6f}" for k in ("wall_only", "with_houses", "band_low", "band_high", "remake_min", "remake_max")] for t in tab])
    json.dump(out, open(RES / "a3777_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：横から見た図
    fig, ax = plt.subplots(figsize=(9, 3.6)); r = f["reach_m"]
    ax.plot([0, 0], [0, WALL], color=BROWN, lw=6, solid_capstyle="butt")
    ax.plot([0, r, (WALL) / np.tan(np.radians(31.56))], [WALL, POT, 0], color=BLUE, lw=1.8)
    ax.fill([0, 0, WALL / np.tan(np.radians(31.56))], [0, WALL, 0], color=GRAY, alpha=.3, lw=0)
    ax.plot([0, 6], [POT, POT], color=INK, lw=.9, ls=":"); ax.axhline(0, color=INK, lw=.8)
    ax.plot(r, POT, "o", color=GOLD, ms=9, mec=INK, zorder=5)
    ax.annotate("2.442m", (r, POT), (r + .25, .62), fontsize=12, color=INK)
    ax.text(6.02, POT, "調べる高さ30cm", va="center", fontsize=9); ax.text(.12, 1.83, "塀1.8m", fontsize=10, color=BROWN)
    ax.text(.55, .85, "正午のかげ", fontsize=10); ax.text(1.45, 1.12, "太陽の高さ31.56度", fontsize=10, color=BLUE)
    ax.set_aspect("equal"); ax.set_xlim(-.2, 7.2); ax.set_ylim(0, 2.2); ax.set_xlabel("塀から北への距離（m）"); ax.set_ylabel("高さ（m）")
    ax.set_title("冬のいちばん短い日の正午のかげ（北緯35度、式の値）")
    save(fig, "a3777_side_view.png", SRC)

    # 図2：塀からの距離と時間
    yy = np.arange(1, 601) / 100
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(yy, lit(wall_box(), MID, yy, 1.0)[:, 0], color=BLUE, lw=2.2, label="塀8m・真ん中の列")
    ax.plot(yy, lit(wall_box(), .5, yy, 1.0)[:, 0], color=BLUE, lw=1.6, ls=":", label="塀8m・西の端から50cmの列")
    ax.plot(yy, lit(LONG, MID, yy, 1.0)[:, 0], color=BLUE, lw=1.6, ls="--", label="塀を両側へ30m延ばす・真ん中の列")
    ax.axvline(r, color=INK, ls=":", lw=1.1); ax.text(r + .05, .25, "式の値 2.442m", fontsize=9.5)
    ax.set_xlim(0, 6); ax.set_ylim(0, 9.6); ax.set_xlabel("塀からの距離（m）"); ax.set_ylabel("日の当たる時間（時間）")
    ax.set_title("冬のいちばん短い日の、塀からの距離と日の当たる時間（1分刻み）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3777_hours_by_distance.png", SRC)

    # 図3：家のある庭
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(places_y, alone5, color=BLUE, lw=2, marker="o", ms=5, label="塀だけの庭")
    m = np.array([[t["with_houses"], t["band_low"], t["band_high"]] for t in tab])
    ax.errorbar(places_y, m[:, 0], [m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], color=BLUE, ecolor=INK, elinewidth=1, capsize=3, ls="--", marker="s", ms=5, label="家もある300の庭")
    for s in REMAKE:
        ax.plot(places_y, rows[s].mean(0), ".", color=GRAY, ms=4, zorder=5, label="作り直し5通り" if s == REMAKE[0] else None)
    ax.axvline(r, color=INK, ls=":", lw=1.1); ax.text(r + .06, .25, "式の値 2.442m", fontsize=9.5)
    ax.set_xlim(0, 6); ax.set_ylim(0, 9.6); ax.set_xlabel("塀からの距離（m）"); ax.set_ylabel("列の平均の日の当たる時間（時間）")
    ax.set_title("冬のいちばん短い日。家もある場では、離れても平均6時間に届かない"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3777_with_houses.png", SRC + "。乱数の種3777、作り直しは377701〜377705")

    # 図のもとの表
    wcsv(DATA / "hours_curve.csv", ["塀からの距離（m）", "塀8m・真ん中の列（時間）", "塀8m・西の端から50cmの列（時間）", "塀を両側へ30m延ばす（時間）"],
         [[f"{y:.2f}", f"{a:.6f}", f"{b:.6f}", f"{c:.6f}"] for y, a, b, c in zip(yy, lit(wall_box(), MID, yy, 1.0)[:, 0], lit(wall_box(), .5, yy, 1.0)[:, 0], lit(LONG, MID, yy, 1.0)[:, 0])])
    return out


if __name__ == "__main__":
    o = main()
    print({k: v for k, v in o.items()})
