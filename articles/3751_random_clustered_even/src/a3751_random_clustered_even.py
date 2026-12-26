"""3751 同じ800個のしずくが、でたらめに散る・20か所にかたまる・等しい間隔に並ぶのとで、80分後のしずくの数と覆う広さは何%ずつ違うのか？（窓のしずく）

合わさるだけの場（流れない・新しいしずくは付かない）で、始めの800個の場所だけを変える。半径は3つの並べ方で同じ。
"""
import csv
import json
import time
from common import *

SCENE = 3751
SRC = "出典：作成者が置いた架空の窓（記事3751。乱数の種 3741・3751）"
SQUARE = dict(law="square", grow=SQUARE_GROW)
KINDS = ("でたらめ", "かたまる", "等しい間隔")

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


def placed(kind, k, no=SCENE, sd=5.0, spots=20, seed=FIELD_SEED):
    """800個の場所。半径は共通の場の k 番目の窓と同じ"""
    x, y, r = first_drops(k, seed)
    if kind == "かたまる":
        g = np.random.default_rng([no, k])
        c = g.random((spots, 2)) * 100; q = np.repeat(np.arange(spots), DROPS // spots); z = g.standard_normal((DROPS, 2)) * sd
        p = np.abs(c[q] + z); p = 100 - np.abs(100 - p); x, y = p[:, 0], p[:, 1]      # 窓の外に出たら端で折り返す
    elif kind == "等しい間隔":
        i, j = np.meshgrid(np.arange(32), np.arange(25)); x, y = (i.ravel() + .5) * 3.125, (j.ravel() + .5) * 4.
    elif kind == "等しい間隔（縦横を入れかえ）":
        i, j = np.meshgrid(np.arange(25), np.arange(32)); x, y = (i.ravel() + .5) * 4., (j.ravel() + .5) * 3.125
    elif kind == "10本の横線":
        y = (np.arange(DROPS) % 10 + .5) * 10.
    return x, y, r


def see(t, x, y, r, j):
    return len(r), covered(x, y, r) / 100 if t % 5 == 0 else np.nan, water(r)


def still(kind, runs, times=(20, 40, 80), minutes=MINUTES, no=SCENE, sd=5.0, spots=20, seed=FIELD_SEED, **kw):
    return np.array([grow_window(*placed(kind, k, no, sd, spots, seed), minutes, see, times, **kw)[0] for k in range(runs)], float)


def tell(a, i=-1):
    return {"windows": len(a), "drops": list(mean_band(a[:, i, 0])), "cover_pct": list(mean_band(a[:, i, 1])), "water": a[:, i, 2].mean()}


def versus(a, b, i=-1):
    return {"drops_pct": [100 * q for q in ratio_band(a[:, i, 0], b[:, i, 0])], "cover_pct": [100 * q for q in ratio_band(a[:, i, 1], b[:, i, 1])]}


def three(runs, i=-1, **kw):
    """3つの並べ方を同じ決まりで数え、でたらめに対する割合を付ける"""
    a = {k: still(k, runs, **kw) for k in KINDS}
    o = {k: tell(a[k], i) for k in KINDS}
    for k in KINDS[1:]:
        o[k]["vs_random"] = versus(a[k], a[KINDS[0]], i)
    return o


def main():
    t0 = time.time(); say = lambda *q: print(*q, round(time.time() - t0, 1), flush=True)
    T = np.arange(0, 81); a = {k: still(k, RUNS, T) for k in KINDS}
    out = {"main": {k: tell(a[k]) for k in KINDS}}
    for k in KINDS[1:]:
        o = out["main"][k]; o["vs_random"] = versus(a[k], a[KINDS[0]])
        o["windows_fewer_drops"] = int((a[k][:, -1, 0] < a[KINDS[0]][:, -1, 0]).sum())
        o["windows_same_drops"] = int((a[k][:, -1, 0] == a[KINDS[0]][:, -1, 0]).sum())
        o["windows_less_cover"] = int((a[k][:, -1, 1] < a[KINDS[0]][:, -1, 1]).sum())
        o["one_drop_area_mm2"] = 1e4 * a[k][:, -1, 1].mean() / 100 / a[k][:, -1, 0].mean()
    out["main"][KINDS[0]]["one_drop_area_mm2"] = 1e4 * a[KINDS[0]][:, -1, 1].mean() / 100 / a[KINDS[0]][:, -1, 0].mean()
    m = {k: a[k].mean(0) for k in KINDS}
    out["by_time"] = {k: {t: [m[k][t, 0], m[k][t, 1]] for t in (0, 20, 30, 35, 40, 45, 50, 60, 70, 80)} for k in KINDS}
    e, r = m["等しい間隔"][:, 0], m["でたらめ"][:, 0]
    out["even_below_random_from_minute"] = int(np.flatnonzero(e < r)[0])
    out["even_and_random_near_cross"] = {t: [e[t], r[t]] for t in range(out["even_below_random_from_minute"] - 2, out["even_below_random_from_minute"] + 2)}
    out["even_last_minute_all_800"] = int(np.flatnonzero((a["等しい間隔"][:, :, 0] == 800).all(0))[-1])
    say("主")
    out["lines10"] = tell(still("10本の横線", 200))
    q = still("等しい間隔（縦横を入れかえ）", RUNS); out["even_25x32"] = {**tell(q), "vs_random": versus(q, a["でたらめ"])}
    say("ほかの並べ方")
    out["remake_spots_only"] = {v: tell(still("かたまる", 100, no=v)) for v in range(375101, 375106)}
    o = list(out["remake_spots_only"].values()); out["remake_spots_only_range"] = {k: [min(q[k][0] for q in o), max(q[k][0] for q in o)] for k in ("drops", "cover_pct")}
    out["remake_all"] = {374100 + v: three(100, no=375100 + v, seed=374100 + v) for v in range(1, 6)}
    o = list(out["remake_all"].values()); span = lambda f: [min(f(q) for q in o), max(f(q) for q in o)]
    out["remake_all_range"] = {k: {"drops": span(lambda q: q[k]["drops"][0]), "cover_pct": span(lambda q: q[k]["cover_pct"][0])} for k in KINDS}
    for k in KINDS[1:]:
        for s in ("drops_pct", "cover_pct"):
            out["remake_all_range"][k]["vs_random_" + s] = span(lambda q: q[k]["vs_random"][s][0])
    say("作り直し")
    base = {n: still("でたらめ", n) for n in (100,)}[100]
    out["clump"] = {}
    for n, kw in (("20か所・広がり3mm", dict(sd=3.)), ("20か所・広がり8mm", dict(sd=8.)), ("20か所・広がり15mm", dict(sd=15.)), ("10か所・広がり5mm", dict(spots=10)), ("40か所・広がり5mm", dict(spots=40)), ("80か所・広がり5mm", dict(spots=80))):
        q = still("かたまる", 100, **kw); out["clump"][n] = {**tell(q), "vs_random": versus(q, base)}
    say("かたまり方")
    out["rules"] = {"いちばん大きいしずくの組から先に合わせる": three(60, first="largest"), "合わさった場所を大きい方の場所にする": three(RUNS, place="larger"),
                    "大きいしずくほど半径の伸びが遅い": three(60, **SQUARE), "時間を0.5分ずつ刻む": three(60, step=.5),
                    "時間を0.25分ずつ刻む": three(60, step=.25), "時間を0.125分ずつ刻む": three(60, step=.125)}
    say("決まり")

    # ---- 書き出し ----
    write_csv(DATA / "by_minute.csv", ["minute"] + [f"{n}_{k}" for k in ("random", "clustered", "even") for n in ("drops", "cover_pct")],
              [(t, *[("" if np.isnan(m[k][t, i]) else m[k][t, i]) for k in KINDS for i in (0, 1)]) for t in T])
    write_csv(DATA / "each_window_80min.csv", ["window"] + [f"{n}_{k}" for k in ("random", "clustered", "even") for n in ("drops", "cover_pct")],
              [(w + 1, *[(int(a[k][w, -1, 0]) if i == 0 else a[k][w, -1, 1]) for k in KINDS for i in (0, 1)]) for w in range(RUNS)])
    line = lambda n, k, v: (n, k, v["windows"], *v["drops"], *v["cover_pct"], v.get("vs_random", {}).get("drops_pct", [""])[0], v.get("vs_random", {}).get("cover_pct", [""])[0])
    rows = [line("主な置き方", k, v) for k, v in out["main"].items()] + [line("主な置き方", "等しい間隔（縦横を入れかえ）", out["even_25x32"]), line("主な置き方", "10本の横線", out["lines10"])]
    rows += [line("かたまり方を変える", k, v) for k, v in out["clump"].items()] + [line(n, k, v) for n, w in out["rules"].items() for k, v in w.items()]
    write_csv(RES / "places.csv", ["place", "layout", "windows", "drops_80min", "drops_band_low", "drops_band_high", "cover_pct_80min", "cover_band_low", "cover_band_high",
                                   "drops_pct_of_random", "cover_pct_of_random"], rows)
    write_main("a3751_main.json", out)

    r1 = lambda v: f"{round_half_up(v, 1):.1f}"; col = dict(zip(KINDS, (BLUE, ORANGE, GREEN)))
    # ---- 図1：窓の絵 ----
    want = [m[k][-1, :2] for k in KINDS]
    for w in range(RUNS):
        v = [a[k][w, -1, :2] for k in KINDS]
        if all(abs(p[0] / q[0] - 1) < .1 and abs(p[1] / q[1] - 1) < .1 for p, q in zip(v, want)):
            break
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.2))
    for c, k in enumerate(KINDS):
        o, _ = grow_window(*placed(k, w), 80, lambda t, x, y, r, j: (x, y, r), (0, 80))
        draw_window(axes[0, c], o[0][0], o[0][1], 3 * o[0][2], color=col[k]); draw_window(axes[1, c], *o[1], color=col[k])
        axes[0, c].set_title(f"{k}：始め（円は3倍に拡大）", fontsize=11.5); axes[1, c].set_title(f"80分後：{v[c][0]:.0f}個・広さ{r1(v[c][1])}%", fontsize=11.5)
    fig.suptitle("同じ800個でも、始めの並べ方で80分後の数と広さが変わる", y=.97, fontsize=13)
    save(fig, "a3751_windows.png", SRC + f"。{w + 1}枚目の窓（3つの並べ方とも、数と広さが400枚の平均から1割以内の最初の窓）", y=0.07)
    # ---- 図2：時刻ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for k in KINDS:
        axes[0].plot(T, m[k][:, 0], color=col[k], lw=2, label=k); axes[1].plot(T[::5], m[k][::5, 1], color=col[k], lw=2, marker="o", ms=4, label=k)
    for ax, t, yl in ((axes[0], "しずくの数", "窓にあるしずくの数（個）"), (axes[1], "覆う広さ", "窓を覆う広さ（%）")):
        ax.set_title(t, fontsize=12); ax.set_ylabel(yl); ax.set_xlabel("始めからの時間（分）"); ax.set_xlim(0, 81); ax.set_ylim(0, None); ax.legend(frameon=False)
    fig.tight_layout(); save(fig, "a3751_by_minute.png", SRC + "。400枚の平均")
    # ---- 図3：置き方を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True); rows = []
    A = out["main"]; rows += [("かたまる（主な置き方）", A["かたまる"], ORANGE), ("等しい間隔（主な置き方）", A["等しい間隔"], GREEN)]
    rows += [(k, v, GRAY) for k, v in out["clump"].items()]
    for n, s in (("合わさった場所を大きい方の場所にする", "場所は大きい方"), ("大きいしずくほど半径の伸びが遅い", "大きいほど伸びが遅い")):
        rows += [(f"{s}・{k}", out["rules"][n][k], GRAY) for k in KINDS[1:]]
    for ax, key, t in ((axes[0], "drops_pct", "80分後の数"), (axes[1], "cover_pct", "80分後の覆う広さ")):
        for i, (n, v, c) in enumerate(rows):
            p = v["vs_random"][key]; ax.barh(i, p[0], color=c, height=.62); ax.plot(p[1:], [i, i], color=INK, lw=1.4); ax.text(p[2] + 2, i, r1(p[0]) + "%", va="center", fontsize=9.5, bbox=dict(facecolor="white", edgecolor="none", pad=.8))
        ax.axvline(100, color=INK, lw=1, ls=":", zorder=.5); ax.set_xlim(0, 145); ax.set_title(t, fontsize=12); ax.set_xlabel("同じ決まりの「でたらめ」を100%とした値。黒い線は幅")
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([q[0] for q in rows], fontsize=9.5); axes[0].invert_yaxis()
    fig.tight_layout(); save(fig, "a3751_places.png", SRC)
    say("終わり")


if __name__ == "__main__":
    main()
