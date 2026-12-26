"""3762 まわりの建物で20度・40度より下の空が見えないと、見た割合の平均は本当の3割に近づくのに、日ごとの振れは何倍ずつに広がるのか？（雲の量の見方）

共通の場の4,000の空を、見える空の下の端だけ変えて見る。作り直しは場の種 375301〜375305。
決まりを1つ変えた場は、同じ企画でそろえた種 [3753, 90〜100] から引く（12本で同じ表になる）。
"""
import csv, json
from matplotlib.patches import Rectangle
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3762。架空の空、乱数の種 3753）"
EDGES = (10, 15, 20, 25, 30, 40, 50, 60)                       # 見える空の下の端（度）


def seed_of(art, q):
    """作り直し q の種（0が主な値）"""
    return art if q == 0 else art * 100 + q


def pct(v):
    return mean_band(np.asarray(v, float) * 100)


def clean(x):
    """json に書ける形にする（小数は10桁で切りそろえる）"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 10)
    return x


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)} and len(set(head)) == len(head)


def fix(v, nd=2):
    """図の中の数字。小数の桁をそろえる"""
    return f"{round_half_up(v, nd):.{nd}f}"


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値が合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def spread(rows, key):
    """作り直しの、いちばん小さい値と大きい値"""
    v = [key(r) for r in rows]
    return min(v), max(v)


def look_from(c, low, runs, **kw):
    return seen_pct(look_up(c, runs, sky_points(low, **kw.pop("grid", {})), **kw))


def one_side(c, high, runs, part=.5):
    """建物が向きの part（半分なら180度分）だけにあるとき。残った空を、空の上での広さで均す"""
    far = 360 * part; n = int(round(TURNS * part))
    a = seen_pct(look_up(c, runs, sky_points(high, turns=n, turn_from=0, turn_to=far)))
    b = seen_pct(look_up(c, runs, sky_points(10, turns=TURNS - n, turn_from=far, turn_to=360)))
    wa, wb = part * (1 - np.sin(np.radians(high))), (1 - part) * (1 - np.sin(np.radians(10)))
    return (wa * a + wb * b) / (wa + wb)


def row(s, base, m):
    e = np.abs(s - m)
    return {"mean": mean_band(s), "swing": sd_band(s), "times": sd_ratio_band(s, base), "off_map": mean_band(e), "within10": pct(e <= 10),
            "q10_q90": [q_inv(s, .1), q_inv(s, .9)]}


def table(c, runs, edges=EDGES, **kw):
    base = look_from(c, 10, runs, **dict(kw)); m = map_pct(c, runs)
    v = {h: base if h == 10 else look_from(c, h, runs, **dict(kw)) for h in edges}
    return v, m, {h: row(s, base, m) for h, s in v.items()}


# ---- 決まりを1つ変えた場 ----
def separate(rng, runs, cover, half):
    """雲どうしが重ならない置き方。順に置き、重なれば置き直す。端は反対の端とつなぐ"""
    n = rng.poisson(cover * (2 * half) ** 2 / (np.pi * mean_r()[1]), runs); top = n.max()
    X = np.zeros((runs, top)); Y = np.zeros((runs, top)); R = rng.uniform(RMIN, RMAX, (runs, top))
    for k in range(top):
        todo = np.nonzero(n > k)[0]
        while len(todo):
            x, y = rng.uniform(-half, half, (2, len(todo)))
            dx, dy = np.abs(X[todo, :k] - x[:, None]), np.abs(Y[todo, :k] - y[:, None])
            bad = (np.minimum(dx, 2 * half - dx) ** 2 + np.minimum(dy, 2 * half - dy) ** 2 < (R[todo, :k] + R[todo, k][:, None]) ** 2).any(1)
            X[todo[~bad], k], Y[todo[~bad], k] = x[~bad], y[~bad]; todo = todo[bad]
    ok = np.arange(top) < n[:, None]
    return {"day": np.nonzero(ok)[0], "x": X[ok], "y": Y[ok], "r": R[ok]}


def clumps(rng, factor, n, H):
    """平均5個ずつ、半径2km の中に集まる雲"""
    m = rng.poisson(density() * factor / 5 * (2 * H + 4) ** 2, n); d = np.repeat(np.arange(n), m); px, py = rng.uniform(-H - 2, H + 2, (2, len(d)))
    k = rng.poisson(5, len(d)); i = np.repeat(np.arange(len(d)), k); a, r = rng.uniform(0, 2 * np.pi, len(i)), 2 * np.sqrt(rng.random(len(i)))
    return {"day": d[i], "x": px[i] + r * np.cos(a), "y": py[i] + r * np.sin(a), "r": rng.uniform(RMIN, RMAX, len(i))}


def modes():
    n, H = 2000, MAP_HALF + RMAX
    rng = lambda k: np.random.default_rng([3753, 90 + k])
    base = draw_clouds(rng(0), n); a, b = 1., 4.
    for _ in range(9):                                         # 集まる雲の数を、真上の割合が3割になるよう合わせる
        f = (a + b) / 2; a, b = (f, b) if map_pct(clumps(rng(9), f, n, H), n, step=.5).mean() < 30 else (a, f)
    k = int(round(density() * (2 * H) ** 2)); r4 = rng(4); s = np.sqrt(.63)
    fixed = {"day": np.repeat(np.arange(n), k), "x": r4.uniform(-H, H, n * k), "y": r4.uniform(-H, H, n * k), "r": r4.uniform(RMIN, RMAX, n * k)}
    todo = [("共通の場（別の種）", lambda: base, {}), ("雲どうしが重ならない", lambda: separate(rng(1), n, COVER, H), {}),
            ("厚みを雲の大きさに合わせる", lambda: base, dict(thick=base["r"] / .75)), ("上下左右のまるい雲", lambda: base, dict(shape="egg")),
            ("雲の大きさを全部同じに", lambda: draw_clouds(rng(2), n, rmin=s, rmax=s), {}), ("雲の数をどの空でも同じに", lambda: fixed, {}),
            ("雲が5個ほどずつ集まる", lambda: clumps(rng(10), f, n, H), {}), ("雲の大きさ半分", lambda: draw_clouds(rng(5), n, rmin=.15, rmax=.6), {}),
            ("雲の大きさ2倍", lambda: draw_clouds(rng(6), n, half_x=17.4, rmin=.6, rmax=2.4), {})]
    o = {}
    for name, make, kw in todo:
        o[name] = table(make(), n, (10, 20, 40, 60), **kw)[2]
    return o


def main():
    out = {"field_check": check_field()}
    c = field_clouds(); v, m, t = table(c, RUNS)
    for h in EDGES:
        t[h]["formula"] = formula_sky(h); t[h]["sky_left_pct"] = 100 * (1 - np.sin(np.radians(h))) / (1 - np.sin(np.radians(10)))
    out["main"] = t; out["map_mean"] = m.mean()
    e = {h: np.abs(v[h] - m) for h in EDGES}
    out["off_map_minus_20"] = {h: mean_band(e[h] - e[20]) for h in EDGES if h != 20}
    side = {(h, p): one_side(c, h, RUNS, p) for h in (20, 40, 60) for p in (.5, .25)}
    out["one_side"] = {"%d度・向きの%s" % (h, "半分" if p == .5 else "4分の1"): row(s, v[10], m) for (h, p), s in side.items()}
    rem = []
    for q in range(1, 6):
        d = field_clouds(seed_of(3753, q)); vv, mm, r = table(d, RUNS); r["side"] = {h: row(one_side(d, h, RUNS), vv[10], mm) for h in (20, 40)}; rem.append(r)
    out["remake_range"] = {h: {k: spread(rem, lambda r: r[h][k][0]) for k in ("mean", "swing", "times", "off_map", "within10")} for h in EDGES}
    out["remake_best_edge"] = [min(EDGES, key=lambda h: r[h]["off_map"][0]) for r in rem]
    out["remake_side"] = {h: {k: spread(rem, lambda r: r["side"][h][k][0]) for k in ("times", "off_map")} for h in (20, 40)}
    out["points"] = {}
    c2 = field_clouds(runs=2000)
    for b, n in ((10, 30), (20, 60), (40, 120), (80, 240)):
        s = {h: look_from(c2, h, 2000, grid=dict(bands=b, turns=n)) for h in (10, 20, 40)}
        out["points"][b * n] = [s[h].std() / s[10].std() for h in (20, 40)]
    mo = out["modes"] = modes()
    dump("a3762_main.json", out)
    wcsv(RES / "edges.csv", ["見える空の下の端_度", "残る空の広さ_10度より上を100とする", "見た割合の平均_%", "式の平均_%", "日ごとの振れ_ポイント", "振れの倍率", "倍率の幅の下", "倍率の幅の上", "真上の割合との離れの平均_ポイント", "10ポイント以内に入る日_%", "10%点", "90%点"],
         [(h, t[h]["sky_left_pct"], t[h]["mean"][0], t[h]["formula"], t[h]["swing"][0], *t[h]["times"], t[h]["off_map"][0], t[h]["within10"][0], *map(float, t[h]["q10_q90"])) for h in EDGES])
    wcsv(RES / "modes.csv", ["場", "平均_10度", "平均_20度", "平均_40度", "平均_60度", "振れの倍率_20度", "振れの倍率_40度", "振れの倍率_60度", "離れの平均_10度", "離れの平均_20度", "離れの平均_40度", "離れの平均_60度"],
         [(k, *(r[h]["mean"][0] for h in (10, 20, 40, 60)), *(r[h]["times"][0] for h in (20, 40, 60)), *(r[h]["off_map"][0] for h in (10, 20, 40, 60))) for k, r in mo.items()])
    wcsv(RES / "one_side.csv", ["建物", "見た割合の平均_%", "日ごとの振れ_ポイント", "振れの倍率", "倍率の幅の下", "倍率の幅の上", "真上の割合との離れの平均_ポイント"],
         [(k, r["mean"][0], r["swing"][0], *r["times"], r["off_map"][0]) for k, r in out["one_side"].items()])
    wcsv(DATA / "days.csv", ["日", "真上から見た割合_%"] + ["%d度より上_%%" % h for h in (10, 20, 40, 60)], [(i + 1, float(m[i]), *(float(v[h][i]) for h in (10, 20, 40, 60))) for i in range(RUNS)])

    # ---- 図1：横から見た図 ----
    fig, ax = plt.subplots(figsize=(9.2, 2.9))
    ok = (np.abs(v[10] - v[10].mean()) < 3) & (np.abs(v[40] - v[40].mean()) < 3) & (np.abs(m - 30) < 2); pick = int(np.flatnonzero(ok)[0])
    k = (c["day"] == pick) & (np.abs(c["y"]) < c["r"]); w = np.sqrt(c["r"][k] ** 2 - c["y"][k] ** 2)
    for i, (x, a) in enumerate(zip(c["x"][k], w)):
        ax.add_patch(Rectangle((x - a, BASE), 2 * a, THICK, fc=BLUE, alpha=.75, ec="none", label="雲（底1km・厚み1km）" if i == 0 else None))
    for h, col, ls in ((10, INK, "-"), (20, BROWN, "--"), (40, BROWN, "-")):
        g = np.tan(np.radians(h)); r = min(2.6 / g, 12.4)
        for sg in (-1, 1):
            ax.plot([0, sg * r], [0, r * g], color=col, ls=ls, lw=1.5, label="%d度の視線" % h if sg == 1 else None)
    ax.plot([0], [0], "o", color=BROWN, ms=7); ax.text(0, -.55, "見る人", ha="center", va="top", fontsize=9, color=BROWN)
    ax.set_xlim(-12.4, 12.4); ax.set_ylim(-1.6, 2.9); ax.set_yticks([0, 1, 2]); ax.set_aspect("equal"); ax.set_xlabel("見る人からの横の長さ（km）"); ax.set_ylabel("高さ（km）")
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0)); ax.set_title("見える空の下の端が上がると、目に入る雲の範囲が狭くなる", fontsize=12, pad=30)
    save(fig, "a3762_side.png", SRC + "。真上の割合が3割から2ポイント以内で、10度より上・40度より上の値がどちらも平均から3ポイント以内の最初の空（%d番目）を、\n見る人を通る線で縦に切った図" % (pick + 1), y=-.06)

    # ---- 図2：1日ずつの値 ----
    fig, ax = plt.subplots(figsize=(9, 4.6)); hs = (10, 20, 40, 60); bins = np.arange(0, 101, 5)
    for i, h in enumerate(hs):
        n = np.histogram(v[h], bins)[0] / RUNS; ax.barh(bins[:-1] + 2.5, n / .34 * .85, left=i, height=4.6, color=LIGHT, label="日の割合（棒の長さ）" if i == 0 else None)
        ax.plot([i, i + .85], [v[h].mean()] * 2, color=BLUE if h == 10 else ORANGE, lw=2.6, label={10: "平均（10度より上）", 20: "平均（下が見えない空）"}.get(h))
        ax.text(i + .86, v[h].mean() + 1.5, "平均%s%%\n振れ%s" % (fix(v[h].mean(), 1), fix(v[h].std(ddof=1), 1)), fontsize=9, ha="right", va="bottom")
    ax.axhline(m.mean(), color=GREEN, ls="--", lw=1.5, label="真上から見た割合の平均"); ax.set_xticks(np.arange(4) + .42); ax.set_xticklabels(["%d度より上" % h for h in hs]); ax.set_xlim(-.05, 4)
    ax.set_ylim(0, 100); ax.set_xlabel("見える空"); ax.set_ylabel("見た割合（空の%）"); ax.legend(frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0)); ax.set_title("平均は3割へ近づき、1日ごとの値は散らばる", fontsize=12, pad=28)
    save(fig, "a3762_days.png", SRC + "。4,000の空。棒は5%刻みの日の割合で、4つの空で同じ縮尺")

    # ---- 図3：下の端を上げていく ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3)); x = np.array(EDGES)
    ax = axes[0]; y = np.array([t[h]["times"] for h in EDGES]); ax.plot(x, y[:, 0], "o-", color=ORANGE, label="どの向きにも建物"); s = [1] + [out["one_side"]["%d度・向きの半分" % h]["times"][0] for h in (20, 40, 60)]
    ax.plot([10, 20, 40, 60], s, "s--", color=GRAY, label="向きの半分だけに建物"); ax.axhline(1, color=INK, lw=.8, ls=":")
    for h in (20, 40, 60):
        ax.annotate(fix(t[h]["times"][0]) + "倍", (h, t[h]["times"][0]), (-6, 7), textcoords="offset points", fontsize=10, ha="right")
    ax.set_ylim(0, y.max() * 1.1); ax.set_xlabel("建物の高さ＝見える空の下の端（度）"); ax.set_ylabel("日ごとの振れ（10度より上の何倍か）"); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("日ごとの振れ", fontsize=12)
    ax = axes[1]; y = np.array([t[h]["off_map"] for h in EDGES]); lo, hi = zip(*[out["remake_range"][h]["off_map"] for h in EDGES])
    ax.fill_between(x, lo, hi, color=GRAY, alpha=.35, label="場の作り直し5通りの幅", lw=0); ax.plot(x, y[:, 0], "o-", color=ORANGE, label="主な場")
    for h in (10, 20, 40, 60):
        ax.annotate(fix(t[h]["off_map"][0], 1), (h, t[h]["off_map"][0]), (0, 9), textcoords="offset points", fontsize=10, ha="center")
    ax.set_ylim(0, y.max() * 1.18); ax.set_xlabel("建物の高さ＝見える空の下の端（度）"); ax.set_ylabel("真上から見た割合との離れの平均（ポイント）", fontsize=10); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("1日ごとの、真上の割合との離れ", fontsize=12)
    fig.tight_layout(); save(fig, "a3762_edges.png", SRC + "。4,000の空")


if __name__ == "__main__":
    main()
