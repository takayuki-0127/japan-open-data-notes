"""3782 高さの違う鉢を3列に並べるとき、高い鉢を北の列に置くのと南の列に置くのとで、冬と夏の1鉢あたりの日の当たる時間は何時間違うのか？

塀も家もない所に、高さ30・60・90cmの箱（鉢）を8個ずつ3列に置き、箱の高さの6割の所で日当たりを1分刻みで数える。
鉢の間隔・大きさ・調べる高さ・緯度を変えた置き方と、でたらめに並べた300通り（乱数の種 [3782, 1]）も数える。
"""
import csv, json, time
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from common import *

SRC = "出典：作成者が置いた架空の鉢の列（記事3782）"
FINE_STEP = 1.0
NORTH, SOUTH = (0.9, 0.6, 0.3), (0.3, 0.6, 0.9)      # 北の列から順の高さ（m）：高い鉢を北に・南に
DAYS = (("winter", WINTER), ("summer", SUMMER))


def wcsv(path, rows_):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows_[0]); w.writerow(ks)
        for x in rows_:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])


def rows(day, order=NORTH, n=8, pitch=0.4, gap=0.4, size=0.3, at=0.6, hts=None, step=FINE_STEP, lat=LAT, low=LOW):
    """鉢ごとの日の当たる時間 [列（北から）, 鉢（西から）]。鉢は一辺 size の箱で、調べる所は箱の高さの at 倍の真ん中。自分の箱は影にしない"""
    s = sun_day(day, step, lat, low)[1]
    H = np.repeat(np.asarray(order, float)[:, None], n, 1) if hts is None else hts
    r = len(H); cx = (np.arange(n) + .5) * pitch; cy = (r - .5 - np.arange(r)) * gap
    box = np.array([[cx[j] - size / 2, cx[j] + size / 2, cy[i] - size / 2, cy[i] + size / 2, H[i, j]] for i in range(r) for j in range(n)])
    out = np.zeros(H.shape)
    for k in range(len(box)):
        i, j = divmod(k, n)
        out[i, j] = (~shaded(np.delete(box, k, 0), cx[[j]], cy[[i]], s, at * H[i, j]).any(0)).sum() * step / 60
    return out


def r2(v):
    """小数2桁に四捨五入した文字（図の数字）"""
    return f"{round_half_up(round(float(v), 9), 2):.2f}"


def pair(name, **m):
    r = {"case": name}
    for d, day in DAYS:
        a, b = rows(day, NORTH, **m).mean(), rows(day, SOUTH, **m).mean()
        r.update({f"{d}_tall_north": float(a), f"{d}_tall_south": float(b), f"{d}_north_minus_south": round(float(a - b), 9) + 0.0})
    return r


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    out["main"] = pair("主な並べ方"); lines = []
    for d, day in DAYS:
        for nme, o in (("高い鉢を北", NORTH), ("高い鉢を南", SOUTH)):
            v = rows(day, o)
            for k in range(3):       # 同じ高さの1列だけを置いたときの値も並べる
                lines.append({"season": d, "order": nme, "row_from_north": k + 1, "height_cm": int(round(o[k] * 100)), "hours": float(v[k].mean()), "hours_row_alone": float(rows(day, (o[k],)).mean())})
    out["by_row"] = lines
    out["summer_every_pot_same_as_row_alone"] = all(np.array_equal(rows(SUMMER, o)[k], rows(SUMMER, (o[k],))[0]) for o in (NORTH, SOUTH) for k in range(3))
    out["daylight"] = {d: len(sun_day(day, FINE_STEP)[0]) / 60 for d, day in DAYS}
    out["all_60cm"] = {d: float(rows(day, (.6, .6, .6)).mean()) for d, day in DAYS}
    mon = [{"month": k + 1, "tall_north": float(rows(d, NORTH).mean()), "tall_south": float(rows(d, SOUTH).mean())} for k, d in enumerate(MONTHS)]
    for r in mon: r["north_minus_south"] = round(r["tall_north"] - r["tall_south"], 9) + 0.0
    out["months"] = mon
    out["may_to_aug_diff_quarter_min"] = {f"{k + 1}月": round(float(rows(MONTHS[k], NORTH, step=.25).mean() - rows(MONTHS[k], SOUTH, step=.25).mean()), 9) + 0.0 for k in range(4, 8)}
    fine = [pair(k, **v) for k, v in {"1分（主）": {}, "5分": dict(step=5.), "0.5分": dict(step=.5), "0.25分": dict(step=.25), "0.125分": dict(step=.125)}.items()]
    cases = [pair(k, **v) for k, v in {"主な並べ方": {}, "列の間60cm": dict(gap=.6), "列の間80cm": dict(gap=.8), "鉢の間50cm": dict(pitch=.5), "鉢を20cm角に": dict(size=.2),
             "箱の4割の高さで調べる": dict(at=.4), "箱の8割の高さで調べる": dict(at=.8), "箱の上の端で調べる": dict(at=.999), "1列20鉢": dict(n=20), "北緯30度": dict(lat=30.), "北緯40度": dict(lat=40.)}.items()]
    out["fine"], out["cases"] = fine, cases
    out["cases_winter_diff_range"] = [min(r["winter_north_minus_south"] for r in cases[1:]), max(r["winter_north_minus_south"] for r in cases[1:])]
    out["cases_summer_diff_range"] = [min(r["summer_north_minus_south"] for r in cases[1:]), max(r["summer_north_minus_south"] for r in cases[1:])]
    print("main", round(time.time() - t0, 1), flush=True)
    r = np.random.default_rng([3782, 1]); v = []
    for _ in range(300):
        H = r.permutation(np.repeat([.3, .6, .9], 8)).reshape(3, 8); v.append((rows(WINTER, hts=H).mean(), rows(SUMMER, hts=H).mean()))
    v = np.array(v)
    out["random_order"] = {d: {"mean_band": mean_band(v[:, k]), "min": float(v[:, k].min()), "max": float(v[:, k].max())} for k, (d, _) in enumerate(DAYS)}
    json.dump(out, open(RES / "a3782_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for nme, q in (("by_row", lines), ("months", mon), ("fine", fine), ("cases", cases)): wcsv(RES / f"{nme}.csv", q)
    wcsv(DATA / "random_orders.csv", [{"order_no": k + 1, "winter_hours": float(a), "summer_hours": float(b)} for k, (a, b) in enumerate(v)])

    # 図1：横から見た並べ方と、正午の太陽の線
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True)
    for a, o, t in zip(ax, (NORTH, SOUTH), ("高い鉢を北の列に", "高い鉢を南の列に")):
        for k, h in enumerate(o):
            y = (2.5 - k) * .4; a.add_patch(Rectangle((y - .15, 0), .3, h, fc=BROWN, ec=INK, lw=.8, alpha=.75)); a.plot(y, .6 * h, "o", color=INK, ms=6, zorder=5)
            for day, c in ((WINTER, BLUE), (SUMMER, ORANGE)):
                _, n, up = sun_at(day, 12); L = 1.2
                a.plot([y, y + L * n], [.6 * h, .6 * h + L * up], color=c, lw=1.4, ls="-", zorder=4)
        a.plot([-.75, 1.4], [0, 0], color=INK, lw=1); a.set_xlim(1.35, -.7); a.set_ylim(0, 1.32); a.set_aspect("equal"); a.set_title(t, fontsize=12); a.set_xlabel("← 北　　南北の位置（m）　　南 →")
    ax[0].set_ylabel("高さ（m）")
    fig.legend(handles=[Patch(fc=BROWN, ec=INK, alpha=.75, label="鉢の箱"), Line2D([], [], color=INK, marker="o", ls="", label="日当たりを調べる所"), Line2D([], [], color=BLUE, label="冬の正午の太陽への線"), Line2D([], [], color=ORANGE, label="夏の正午の太陽への線")], loc="lower center", bbox_to_anchor=(.5, -.05), bbox_transform=fig.transFigure, ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, 1)); save(fig, "a3782_side_view.png", SRC + "。東の側から見た図。線が箱を通ると、その時刻はかげ（自分の箱は数えない）", y=-.07)

    # 図2：列ごと
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for a, (d, _), c, t in zip(ax, DAYS, (BLUE, ORANGE), ("冬のいちばん短い日", "夏のいちばん長い日")):
        q = [r for r in lines if r["season"] == d]; x = np.arange(3)
        for s, part, h in ((-.2, q[:3], None), (.2, q[3:], "////")):
            a.bar(x + s, [r["hours"] for r in part], .38, color=c if h is None else "white", edgecolor=c, hatch=h, lw=1)
            for xx, r in zip(x, part): a.text(xx + s, r["hours"] + .12, f"{r2(r['hours'])}\n（{r['height_cm']}cm）", ha="center", fontsize=8.8)
        a.set_xticks(x); a.set_xticklabels(["北の列", "真ん中の列", "南の列"]); a.set_ylim(0, 14.8); a.set_title(f"{t}：平均{r2(out['main'][d + '_tall_north'])}と{r2(out['main'][d + '_tall_south'])}時間", fontsize=11.5)
        a.legend(handles=[Patch(fc=c, ec=c, label="高い鉢を北の列に"), Patch(fc="white", ec=c, hatch="////", label="高い鉢を南の列に")], frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax[0].set_ylabel("1鉢あたりの日の当たる時間（時間）"); fig.tight_layout(); save(fig, "a3782_by_row.png", SRC + "。かっこの中は、その列の鉢の高さ")

    # 図3：各月
    fig, ax = plt.subplots(figsize=(9.5, 4.5)); x = np.arange(1, 13); col = [BLUE] * 2 + [GREEN] * 3 + [ORANGE] * 3 + [GREEN] * 3 + [BLUE]
    a, b = [r["tall_north"] for r in mon], [r["tall_south"] for r in mon]
    ax.plot(x, a, color=INK, lw=1.4, zorder=1); ax.plot(x, b, color=INK, lw=1.4, ls="--", zorder=1)
    ax.scatter(x, a, color=col, s=62, zorder=3); ax.scatter(x, b, facecolor="white", edgecolor=col, lw=1.8, s=62, zorder=2)
    for xx, p, q in zip(x, a, b):
        ax.text(xx, p + .35, r2(p), ha="center", fontsize=8.5)
        if abs(p - q) > .02: ax.text(xx + (.3 if xx == 4 else 0), q - .75, r2(q), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}月" for k in x]); ax.set_ylim(0, 11.5); ax.set_ylabel("1鉢あたりの日の当たる時間（時間）"); ax.set_xlabel("各月の15日")
    ax.legend(handles=[Line2D([], [], color=INK, marker="o", label="高い鉢を北の列に"), Line2D([], [], color=INK, ls="--", marker="o", mfc="white", label="高い鉢を南の列に"), Line2D([], [], color=BLUE, marker="o", ls="", label="12〜2月"), Line2D([], [], color=GREEN, marker="o", ls="", label="3〜5月・9〜11月"), Line2D([], [], color=ORANGE, marker="o", ls="", label="6〜8月")], frameon=False, fontsize=9, ncol=5, loc="upper center", columnspacing=1.1, handletextpad=.4)
    ax.set_title("この間隔では、5〜8月は同じで、ほかの月は北に置くほうが長い", fontsize=12); save(fig, "a3782_months.png", SRC)
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1))


if __name__ == "__main__":
    main()
