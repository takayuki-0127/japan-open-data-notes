"""3752 20分後に窓の右半分だけをふき、右に小さなしずくがまた付くと、ふいてから40分後に、左半分のしずくは右半分の何倍の半径と水の量なのか？（窓のしずく）

合わさるだけの場を20分進め、真ん中が右半分にあるしずくを全部取り、右半分に新しいしずくを400個付けて、また進める。
"""
import csv
import json
import time
from common import *

SCENE = 3752
WIPE = 20
WAIT = (10, 20, 40, 60)
SRC = "出典：作成者が置いた架空の窓（記事3752。乱数の種 3741・3752）"
SQUARE = dict(law="square", grow=SQUARE_GROW)
NAMES = ("radius_left", "radius_right", "water_left", "water_right", "drops_left", "drops_right", "largest_left", "largest_right")

def r4(v):
    """結果の書き出し用：四捨五入で小数4桁（入れ子もそのまま）"""
    if isinstance(v, dict):
        return {str(k): r4(q) for k, q in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [r4(q) for q in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([r4(list(q)) for q in rows])


def write_main(name, out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **r4(out)}
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("field_check", out["field_check"]["all_equal"])


def draw_window(ax, x, y, r, color=BLUE, width=WIDTH, height=HEIGHT):
    """窓の絵。円は半径どおり、縦横の比は1対1"""
    from matplotlib.collections import EllipseCollection
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.set_aspect("equal")
    ax.add_collection(EllipseCollection(2 * r, 2 * r, np.zeros(len(r)), units="xy", offsets=np.c_[x, y],
                                        transOffset=ax.transData, facecolors=color, edgecolors="none"))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(INK)


def sides(t, x, y, r, j):
    a, b = r[x <= 50], r[x > 50]                       # 左右は、見た時の真ん中の場所で分ける
    c, d = r[x <= 40], r[x > 60]                       # 左右の境から10mm 以上離れた所だけ
    return [f(q) for f, p in ((np.mean, (a, b)), (water, (a, b)), (len, (a, b)), (np.max, (a, b)), (np.mean, (c, d)), (water, (c, d)), (len, (c, d))) for q in p]


def once(k, no=SCENE, seed=FIELD_SEED, add=400, wait=WAIT, watch=sides, **kw):
    """k 番目の窓を20分でふき、ふいてから wait 分後に見る"""
    (x, y, r), = grow_window(*first_drops(k, seed), WIPE, lambda t, x, y, r, j: (x, y, r), [WIPE - 1e-9], **kw)[0]
    left = x <= 50; u = np.random.default_rng([no, k]).random((add, 3))
    X = np.concatenate([x[left], 50 + 50 * u[:, 0]]); Y = np.concatenate([y[left], 100 * u[:, 1]])
    R = np.concatenate([r[left], R_LOW + (R_HIGH - R_LOW) * u[:, 2]])
    return grow_window(X, Y, R, WIPE + max(wait), watch, [WIPE + v for v in wait], start=float(WIPE), **kw)[0]


def tell(a):
    """[窓, 値] から、左÷右の倍を出す"""
    b = lambda i: list(ratio_band(a[:, i], a[:, i + 1]))
    return {"windows": len(a), "radius_times": b(0), "water_times": b(2), "drops_times": b(4),
            "largest_radius_times": b(6), "inside_radius_times": b(8), "inside_water_times": b(10), "inside_drops_times": b(12),
            "values": dict(zip(NAMES, a.mean(0)[:8])),
            "one_drop_water_times": (a[:, 2].mean() / a[:, 4].mean()) / (a[:, 3].mean() / a[:, 5].mean())}


def run(runs, **kw):
    return np.array([once(k, **kw) for k in range(runs)], float)


def main():
    t0 = time.time(); say = lambda *q: print(*q, round(time.time() - t0, 1), flush=True)
    a = run(RUNS); H = WAIT.index(40)
    out = {"main": tell(a[:, H]), "by_wait": {w: tell(a[:, i]) for i, w in enumerate(WAIT)}}
    q = a[:, H]
    out["main"]["windows_left_larger_radius"] = int((q[:, 0] > q[:, 1]).sum()); out["main"]["windows_left_more_water"] = int((q[:, 2] > q[:, 3]).sum())
    out["main"]["radius_times_cubed"] = out["main"]["radius_times"][0] ** 3
    n = np.array([len(grow_window(*first_drops(k), WIPE, lambda t, x, y, r, j: r[x > 50], [WIPE])[0][0]) for k in range(RUNS)])
    out["removed_drops"] = n.mean()
    say("主")
    out["remake"] = {374100 + v: tell(run(100, no=375200 + v, seed=374100 + v)[:, H]) for v in range(1, 6)}
    o = list(out["remake"].values()); out["remake_range"] = {k: [min(q[k][0] for q in o), max(q[k][0] for q in o)] for k in ("radius_times", "water_times", "drops_times", "inside_radius_times", "inside_water_times")}
    say("作り直し")
    out["add"] = {}
    for v in (100, 200, 800, 1600):
        q = run(100, add=v); out["add"][v] = {w: tell(q[:, i]) for i, w in enumerate(WAIT)}
    say("付く数")
    out["rules"] = {}
    for name, kw in (("いちばん大きいしずくの組から先に合わせる", dict(first="largest")), ("合わさった場所を大きい方の場所にする", dict(place="larger")),
                     ("大きいしずくほど半径の伸びが遅い", SQUARE), ("時間を0.5分ずつ刻む", dict(step=.5)), ("時間を0.25分ずつ刻む", dict(step=.25)),
                     ("時間を0.125分ずつ刻む", dict(step=.125))):
        q = run(100, **kw); out["rules"][name] = {w: tell(q[:, i]) for i, w in enumerate(WAIT)}
    say("決まり")
    # 1分ごと（図のため。始めの100枚）
    fine = tuple(range(1, 61)); g = np.array([once(k, wait=fine) for k in range(100)], float).mean(0)
    out["left_right_100"] = {w: [g[w - 1, 0] / g[w - 1, 1], g[w - 1, 2] / g[w - 1, 3]] for w in WAIT}
    say("1分ごと")

    # ---- 書き出し ----
    write_csv(DATA / "by_minute.csv", ["minutes_after_wipe"] + list(NAMES), [(t, *g[t - 1, :8]) for t in fine])
    write_csv(DATA / "each_window_40min.csv", ["window"] + list(NAMES[:6]), [(k + 1, *a[k, H, :4], int(a[k, H, 4]), int(a[k, H, 5])) for k in range(RUNS)])
    line = lambda n, w, v: (n, w, v["windows"], *v["radius_times"], *v["water_times"], v["drops_times"][0], v["inside_radius_times"][0], v["inside_water_times"][0])
    rows = [line("主な置き方", w, v) for w, v in out["by_wait"].items()]
    rows += [line(f"右に付く数{n:,}個", w, v) for n, z in out["add"].items() for w, v in z.items()] + [line(n, w, v) for n, z in out["rules"].items() for w, v in z.items()]
    write_csv(RES / "places.csv", ["place", "minutes_after_wipe", "windows", "radius_times", "radius_band_low", "radius_band_high", "water_times", "water_band_low", "water_band_high",
                                   "drops_times", "radius_times_10mm_from_border", "water_times_10mm_from_border"], rows)
    write_main("a3752_main.json", out)

    r2 = lambda v: f"{round_half_up(v, 2):.2f}"
    # ---- 図1：窓の絵 ----
    M = out["main"]
    for k in range(RUNS):
        v = (a[k, H, 0] / a[k, H, 1], a[k, H, 2] / a[k, H, 3])
        if abs(v[0] / M["radius_times"][0] - 1) < .03 and abs(v[1] / M["water_times"][0] - 1) < .03:
            break
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.1)); at = (1e-9, 10, 40)
    for ax, t, (x, y, r) in zip(axes, ("ふいた直後（20分後）", "ふいてから10分後", "ふいてから40分後"), once(k, wait=at, watch=lambda t, x, y, r, j: (x, y, r))):
        l = x <= 50
        draw_window(ax, x[l], y[l], r[l], color=GREEN); draw_window(ax, x[~l], y[~l], r[~l], color=ORANGE)
        ax.axvline(50, color=INK, lw=1, ls=":"); ax.set_title(t, fontsize=11.5)
    fig.suptitle("緑はふかない左半分、だいだいはふいた右半分。大きさの差は40分後も残る", y=.93, fontsize=13)
    save(fig, "a3752_windows.png", SRC + f"。{k + 1}枚目の窓（40分後の2つの倍が400枚の値から3%以内の最初の窓）", y=0.12)
    # ---- 図2：時刻ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, i, t, yl in ((axes[0], 0, "しずく1個の半径の平均", "半径（mm）"), (axes[1], 2, "水の量", "水の量（立方mm）")):
        ax.plot(fine, g[:, i], color=GREEN, lw=2, label="ふかない左半分"); ax.plot(fine, g[:, i + 1], color=ORANGE, lw=2, label="ふいた右半分")
        for w in WAIT:
            ax.annotate(r2(out["by_wait"][w]["radius_times" if i == 0 else "water_times"][0]) + "倍", (w, g[w - 1, i]), xytext=(-4, 7), textcoords="offset points", ha="right" if w > 10 else "center", fontsize=9.5)
        ax.set_title(t, fontsize=12); ax.set_ylabel(yl); ax.set_xlabel("ふいてからの時間（分）"); ax.set_xlim(0, 61); ax.set_ylim(0, g[:, i].max() * 1.12); ax.legend(frameon=False, loc="lower right" if i == 0 else "upper left")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.tight_layout(); save(fig, "a3752_by_minute.png", SRC + "。線は始めの100枚の平均、倍は400枚の値")
    # ---- 図3：置き方を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    rows = [("主な置き方（400個付く）", out["main"], BLUE)] + [(f"右に付く数を{n:,}個にする", out["add"][n][40], GRAY) for n in (100, 200, 800, 1600)]
    rows += [(n, z[40], GRAY) for n, z in out["rules"].items() if "刻む" not in n]
    for ax, key, t in ((axes[0], "radius_times", "半径"), (axes[1], "water_times", "水の量")):
        for i, (n, v, c) in enumerate(rows):
            p = v[key]; ax.barh(i, p[0], color=c, height=.62); ax.plot(p[1:], [i, i], color=INK, lw=1.4); ax.text(p[2] * 1.0 + .03 * max(z[1][key][0] for z in rows), i, r2(p[0]) + "倍", va="center", fontsize=9.5)
        ax.axvline(1, color=INK, lw=1, ls=":"); ax.set_xlim(0, 1.22 * max(z[1][key][0] for z in rows)); ax.set_title(f"{t}：左半分は右半分の何倍か", fontsize=12); ax.set_xlabel("ふいてから40分後（倍）。黒い線は幅")
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([q[0] for q in rows], fontsize=9.5); axes[0].invert_yaxis()
    fig.tight_layout(); save(fig, "a3752_places.png", SRC)
    say("終わり")


if __name__ == "__main__":
    main()
