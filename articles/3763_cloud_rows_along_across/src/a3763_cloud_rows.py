"""3763 雲が3kmおきの列に並ぶ日に、列に沿って見る低い空と、列を横切って見る低い空とでは、雲に見える割合は何ポイント違うのか？（雲の量の見方）

列は x の向きに等しい間をおいて並び、y の向きにのびる。列の置き方を変える場も、同じ種 [3763, 1] から引く。
作り直しは [376301〜376305, 1]。メモリを抑えるため、置き方の表は1行ずつ別の処理で流す。
"""
import csv, json, multiprocessing
from matplotlib.patches import Patch, Circle, Wedge
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3763。架空の空、乱数の種 3763）"
DAYS = 12000                                                   # 列に並ぶ空の数
GRID = (20, 30)                                                # 見る点（1つの側に、高さの帯20×向き30）
ALONG, ACROSS = 90, 0                                          # 列に沿う向き、列を横切る向き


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


def rows_sky(rng, runs, gap=3.0, wob=.3, cover=COVER, half=MAP_HALF + RMAX):
    """gap km おきの列に並ぶ雲。列の位置は空ごとにずれ、雲の中心は列から±wob km の中、列の中ではでたらめ。
    列1km あたりの雲の数は、真上から見た割合の見込みが cover になるように決める"""
    r = np.linspace(RMIN, RMAX, 181); u = np.linspace(0, gap, 301)[:-1]; w = np.linspace(-wob, wob, 61) if wob else np.zeros(1)
    f = np.zeros(len(u))
    for k in range(-2, 3):
        f += (2 * np.sqrt(np.maximum(r[None, None] ** 2 - (u[:, None, None] - k * gap - w[None, :, None]) ** 2, 0))).mean((1, 2))
    a, b = 0.0, 50.0
    for _ in range(60):
        m = (a + b) / 2; a, b = (m, b) if (1 - np.exp(-m * f)).mean() < cover else (a, m)
    start = rng.uniform(0, gap, runs); lines = np.arange(-int(half // gap) - 2, int(half // gap) + 3)
    n = rng.poisson(a * 2 * half, (runs, len(lines))); i = np.repeat(np.arange(n.size), n.ravel()); d, k = np.divmod(i, len(lines))
    return {"day": d, "x": start[d] + lines[k] * gap + rng.uniform(-wob, wob, len(d)), "y": rng.uniform(-half, half, len(d)), "r": rng.uniform(RMIN, RMAX, len(d))}


def two_sides(c, runs, to, half_width=22.5, low=10, high=30, grid=GRID, **kw):
    """向き to と、その反対側の、左右 half_width 度ずつの空で、雲に見える割合（%）"""
    v = [seen_pct(look_up(c, runs, sky_points(low, high, *grid, t - half_width, t + half_width), **kw)) for t in (to, to + 180)]
    return (v[0] + v[1]) / 2


def compare(c, runs, half_width=22.5, **kw):
    x, y = two_sides(c, runs, ALONG, half_width, **kw), two_sides(c, runs, ACROSS, half_width, **kw)
    return x, y, {"along": mean_band(x), "across": mean_band(y), "diff": mean_band(y - x), "along_more": pct(x > y),
                  "swing_along_across": [x.std(ddof=1), y.std(ddof=1)]}


def one_row(job):
    """置き方の表の1行"""
    gap, wob, half_width, q, runs, grid, shape = job
    c = rows_sky(np.random.default_rng([seed_of(3763, q), 1]), runs, gap, wob)
    o = compare(c, runs, half_width, grid=grid, shape=shape)[2]; o["map"] = map_pct(c, runs, step=.5).mean()
    return o


def alone(*job):
    """1行を別の処理で流し、終わったらメモリを返す"""
    gap, wob, half_width, q, runs, grid, shape = (list(job) + [3., .3, 22.5, 0, DAYS, GRID, "cylinder"][len(job):])
    with multiprocessing.get_context("fork").Pool(1) as p:
        return p.apply(one_row, ((gap, wob, half_width, q, runs, grid, shape),))


ROWS = [("2.4km", "±0.3km", "45度", 2.4, .3, 22.5), ("3km", "±0.3km", "45度", 3., .3, 22.5), ("4km", "±0.3km", "45度", 4., .3, 22.5), ("6km", "±0.3km", "45度", 6., .3, 22.5),
        ("3km", "なし", "45度", 3., 0., 22.5), ("3km", "±0.6km", "45度", 3., .6, 22.5), ("3km", "±0.3km", "90度", 3., .3, 45.), ("3km", "±0.3km", "20度", 3., .3, 10.)]


def main():
    out = {}
    table = []
    for r in ROWS:
        table.append(alone(*r[3:])); print(r[:3], [round(v, 3) for v in table[-1]["diff"]], flush=True)
    out["round_cloud"] = {g: alone(g, .3, 22.5, 0, DAYS, GRID, "egg") for g in (3., 4.)}
    rem = [alone(3., .3, 22.5, q) for q in range(1, 6)]; rem4 = [alone(4., .3, 22.5, q) for q in range(1, 4)]
    rng_ = lambda rs: {k: spread(rs, lambda r: r[k][0]) for k in ("along", "across", "diff", "along_more")}
    out["remake_range"] = rng_(rem); out["remake_range_4km"] = rng_(rem4)
    out["points_4000"] = {2 * b * n: alone(3., .3, 22.5, 0, 4000, (b, n), "cylinder")["diff"] for b, n in ((10, 15), (20, 30), (40, 60))}
    out["field_check"] = check_field()
    c = rows_sky(np.random.default_rng([3763, 1]), DAYS); x, y, m = compare(c, DAYS)
    assert m["diff"] == table[1]["diff"]
    mp = map_pct(c, DAYS); m["map"] = mean_band(mp); m["q10_q90_of_diff"] = [q_inv(y - x, .1), q_inv(y - x, .9)]; out["main"] = m
    out["rows"] = {" ".join(r[:3]): t for r, t in zip(ROWS, table)}
    out["heights"] = {"%d〜%d度" % h: compare(c, DAYS, low=h[0], high=h[1])[2] for h in ((10, 15), (15, 30), (10, 30), (30, 60), (60, 90))}
    out["no_rows"] = compare(field_clouds(), RUNS)[2]
    turn = np.arange(0, 180, 15); around = [two_sides(c, DAYS, t, 7.5, grid=(20, 10)).mean() for t in turn]; out["by_turn"] = {int(t): v for t, v in zip(turn, around)}
    dump("a3763_main.json", out)
    wcsv(RES / "rows.csv", ["列の間", "列からの外れ", "見る幅", "沿う_%", "横切る_%", "差_ポイント", "差の幅の下", "差の幅の上", "沿うほうが多い日_%", "真上から見た割合_%"],
         [(*r[:3], t["along"][0], t["across"][0], *t["diff"], t["along_more"][0], t["map"]) for r, t in zip(ROWS, table)])
    wcsv(RES / "heights.csv", ["見る高さ", "沿う_%", "横切る_%", "差_ポイント", "差の幅の下", "差の幅の上"], [(k, t["along"][0], t["across"][0], *t["diff"]) for k, t in out["heights"].items()])
    wcsv(DATA / "days.csv", ["日", "沿う_%", "横切る_%", "真上から見た割合_%"], [(i + 1, float(x[i]), float(y[i]), float(mp[i])) for i in range(DAYS)])

    # ---- 図1：真上から見た雲と、見る向き ----
    ok = (np.abs(y - x - m["diff"][0]) < 3) & (np.abs(x - m["along"][0]) < 3) & (np.abs(mp - 30) < 2); pick = int(np.flatnonzero(ok)[0])
    fig, ax = plt.subplots(figsize=(6.6, 6.2)); k = c["day"] == pick; far = 12
    for a, b, s in zip(c["x"][k], c["y"][k], c["r"][k]):
        ax.add_patch(Circle((a, b), s, fc=ORANGE, alpha=.6, ec="none"))
    for t in (ALONG, ACROSS):
        for u in (t, t + 180):
            ax.add_patch(Wedge((0, 0), 2 / np.tan(np.radians(10)), u - 22.5, u + 22.5, fill=False, ec=BROWN, lw=1.6, ls="-" if t == ALONG else "--"))
    ax.plot([0], [0], "o", color=BROWN, ms=7); ax.set_xlim(-far, far); ax.set_ylim(-far, far); ax.set_aspect("equal"); ax.set_xlabel("列を横切る向き（km）"); ax.set_ylabel("列に沿う向き（km）")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(fc=ORANGE, alpha=.6, label="雲"), Line2D([], [], color=BROWN, label="沿って見る範囲"), Line2D([], [], color=BROWN, ls="--", label="横切って見る範囲"), Line2D([], [], color=BROWN, marker="o", ls="", label="見る人")],
              frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0), columnspacing=1.2, handletextpad=.5)
    ax.set_title("3kmおきの列に並ぶ雲を真上から見た図\n沿って見ると%s%%、横切って見ると%s%%が雲" % (fix(x[pick], 1), fix(y[pick], 1)), fontsize=12, pad=26)
    save(fig, "a3763_rows.png", SRC + "。沿う値と差が平均から3ポイント以内、\n真上の割合が3割から2ポイント以内の最初の空＝%d番目の空。扇の端は、10度の視線が雲のてっぺんの高さに届く所" % (pick + 1))

    # ---- 図2：列の置き方 ----
    fig, ax = plt.subplots(figsize=(9.2, 4.6)); pos = np.arange(8)[::-1]; d = np.array([t["diff"] for t in table])
    ax.barh(pos, d[:, 0], color=[ORANGE if i == 1 else GRAY for i in range(8)], height=.62); ax.errorbar(d[:, 0], pos, xerr=[d[:, 0] - d[:, 1], d[:, 2] - d[:, 0]], fmt="none", ecolor=INK, capsize=3, lw=1)
    for p, v in zip(pos, d):
        ax.text(v[2] + .4, p, fix(v[0]), va="center", fontsize=10)
    ax.set_yticks(pos); ax.set_yticklabels(["間%s・外れ%s・幅%s" % r[:3] for r in ROWS], fontsize=9.5); ax.set_xlim(0, d[:, 2].max() * 1.12); ax.set_xlabel("横切って見る割合 − 沿って見る割合（ポイント）")
    ax.legend(handles=[Patch(fc=ORANGE, label="主な場"), Patch(fc=GRAY, label="列の置き方か、見る幅を変えた場")], frameon=False, fontsize=9, loc="lower right"); ax.set_title("列の間が広いほど差が大きく、狭いと縮む", fontsize=12)
    save(fig, "a3763_modes.png", SRC + "。どの行も12,000の空、高さ10〜30度。黒い線は平均の幅")

    # ---- 図3：見る高さ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3)); ks = ["10〜15度", "15〜30度", "30〜60度", "60〜90度"]
    ax = axes[0]; w = .36
    for i, (key, lab, col) in enumerate((("along", "列に沿って見る", ORANGE), ("across", "列を横切って見る", ORANGE))):
        v = [out["heights"][h][key][0] for h in ks]; ax.bar(np.arange(4) + (i - .5) * w, v, w * .94, color=col, alpha=.5 if i == 0 else 1, label=lab)
        for j, z in enumerate(v):
            ax.text(j + (i - .5) * w, z + 1, fix(z, 1), ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(ks); ax.set_ylim(0, 105); ax.set_xlabel("見る高さ"); ax.set_ylabel("雲に見える割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("真上に近いほど、差は小さい", fontsize=12)
    ax = axes[1]; e = y - x; bins = np.arange(-100, 101, 5); n = np.histogram(e, bins)[0] / DAYS * 100
    ax.bar(bins[:-1] + 2.5, n, width=4.6, color=LIGHT, label="日の割合"); ax.axvline(e.mean(), color=ORANGE, lw=2, label="平均（%sポイント）" % fix(e.mean())); ax.axvline(0, color=INK, lw=1, ls=":", label="差なし")
    lim = 5 * np.ceil(np.abs(e).max() / 5); ax.set_xlim(-lim, lim); ax.set_ylim(0, n.max() * 1.3); ax.set_xlabel("横切る − 沿う（ポイント）、高さ10〜30度"); ax.set_ylabel("日の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("1日ごとの差。沿うほうが多い日は%s%%" % fix(m["along_more"][0]), fontsize=12)
    fig.tight_layout(); save(fig, "a3763_height_days.png", SRC + "。3kmおきの列、12,000の空")


if __name__ == "__main__":
    main()
