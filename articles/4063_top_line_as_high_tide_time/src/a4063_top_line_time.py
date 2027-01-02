"""記事4063：いちばん上の線が付いた時刻が、満潮から何分外れるかを数える"""
import csv, json
import common
from common import *


def gen(tag, sub=1):
    return np.random.default_rng([tag, sub])


def split(runs, size=1000):
    return [size] * (runs // size) + ([runs % size] if runs % size else [])


def tidy(v, nd=4):
    """表・json に書く前に、小数4桁へ四捨五入する"""
    if isinstance(v, dict): return {k: tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, nd)
    return v


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([tidy(list(r)) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def checked_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def show(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


WIDES = (40, 100, 200)
CYCLE = 12.4                       # 潮のひと回り（時間）
KEYS = ("外れの大きさ_分", "1時間より外れる_%", "向き付きの平均_分", "満潮より後の回_%", "上2本の時刻の真ん中の外れ_分", "2本目の線の外れ_分")


def tide(t, wide):
    """満潮を0時間とした時刻 t（時間）の水面（cm）"""
    return wide / 2 * np.cos(2 * np.pi * t / CYCLE)


def times(waves=2700, per_hour=WAVES_PER_HOUR, center=0.5):
    """満潮を0とした、波が来る時刻（時間）。center は見る時間のどこに満潮があるか"""
    return np.arange(1, waves + 1) / per_hour - center * waves / per_hour


def miss(tag, runs, wides, sub=1, keep=0.0, waves=2700, per_hour=450, center=0.5, **k):
    """幅ごとの、回ごとの値（KEYS の順）"""
    r = gen(tag, sub); t = times(waves, per_hour, center) * 60; out = [[] for _ in wides]
    for m in split(runs):
        h = heights(base_waves(r, m, waves, keep), **k)
        for q, w in enumerate(wides):
            z = h + tide(t / 60, w); i = z.argmax(1)
            z[np.arange(waves)[None] <= i[:, None]] = -np.inf        # 2本目の線は、1本目より後でいちばん高い波
            j = np.where(i < waves - 1, z.argmax(1), i); d, s = t[i], t[j]
            out[q].append(np.stack([np.abs(d), 100. * (np.abs(d) > 60), d, 100. * (d > 0), np.abs((d + s) / 2), np.abs(s)], 1))
    return [np.concatenate(o) for o in out]


def cum(x, shape, mean=MEAN_CM):
    """のぼる高さが x 以下になる割合"""
    x = np.asarray(x, dtype=float); e = np.maximum(x, 0) / mean
    if shape == "long": return -np.expm1(-(e * math.sqrt(math.pi) / 2) ** 2)
    if shape == "longer": return -np.expm1(-e)
    return np.where(x < 0, 0.0, -np.expm1(-np.interp((x / mean - 1) / SYM_SD, common._Z, common._E)))


def by_sum(wide, shape="long", step=0.2):
    """乱数を使わず、高さを step cm ずつに分けて、どの波がいちばん上の線になるかの確からしさを出す"""
    t = times(); up = tide(t, wide); g = np.arange(-wide / 2, 1100.0, step); L = np.zeros(len(g)); P = np.zeros(len(t))
    for u in up: L += np.log(np.maximum(cum(g - u, shape), 1e-300))
    mid = (L[1:] + L[:-1]) / 2
    for i, u in enumerate(up):
        c = cum(g - u, shape); P[i] = (np.diff(c) * np.exp(mid - np.log(np.maximum((c[1:] + c[:-1]) / 2, 1e-300)))).sum()
    P /= P.sum()
    return [float((P * np.abs(t)).sum() * 60), float(P[np.abs(t) > 1].sum() * 100)], P


def main():
    res = {"field_check": checked_field(), "main": {}, "shapes_by_sum": {}}
    A = miss(4063, 4000, WIDES); R = np.array([[o.mean(0) for o in miss(406300 + q, 4000, WIDES)] for q in range(1, 6)]); B = miss(4063, 20000, WIDES, sub=2)
    P = {}; rows = []
    for sh in SHAPES:
        for w in WIDES:
            v, P[sh, w] = by_sum(w, sh); res["shapes_by_sum"][f"{SHAPE_NAMES[sh]}・幅{w}cm"] = v; rows.append([SHAPE_NAMES[sh], w, *v])
    write_csv(RES / "shapes_by_sum.csv", ["波の高さの形", "潮の幅_cm", "外れの大きさ_分", "1時間より外れる_%"], rows)
    for q, w in enumerate(WIDES):
        res["main"][f"幅{w}cm"] = dict(by_sum=res["shapes_by_sum"][f"右に長い形・幅{w}cm"], by_sum_half_step=by_sum(w, step=0.1)[0], items=KEYS, counted_4000=A[q].mean(0),
            half_width=[half_width(A[q][:, c]) for c in range(6)], remake_low=R[:, q].min(0), remake_high=R[:, q].max(0), remakes_minutes=R[:, q, 0],
            counted_20000_other_seed=B[q].mean(0), half_width_20000=[half_width(B[q][:, c]) for c in range(6)])
    n0 = miss(4063, 2000, (0,))[0]; t = times()
    res["no_tide"] = dict(formula=[float(np.abs(t).mean() * 60), float((np.abs(t) > 1).mean() * 100)], counted_2000=n0.mean(0), half_width=[half_width(n0[:, c]) for c in range(6)])
    V = [("かたまって来る波（前の波に似る強さ0.9）", dict(keep=.9)), ("満潮の前後2時間ずつ見る", dict(waves=1800)), ("満潮の前後4時間ずつ見る", dict(waves=3600)), ("満潮の2時間前から4時間後まで見る", dict(center=1 / 3)),
         ("16秒に1つの波", dict(per_hour=225, waves=1350)), ("4秒に1つの波", dict(per_hour=900, waves=5400)), ("波の平均20cm", dict(mean=20.)), ("波の平均80cm", dict(mean=80.))]
    out = []
    for n, k in V:
        a, b = miss(4063, 2000, (40, 200), **k); out.append([n, *a[:, :3].mean(0), *b[:, :3].mean(0)])
    write_csv(RES / "variants.csv", ["変えた決まり"] + [f"幅{w}cm_{x}" for w in (40, 200) for x in KEYS[:3]], out); res["variants_2000"] = {o[0]: o[1:] for o in out}
    (RES / "a4063_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    ten = lambda p: p.reshape(-1, 75).sum(1) * 100                    # 10分（75波）ごと
    write_csv(DATA / "top_line_time_by_10min.csv", ["満潮からの時間の始まり_分"] + [f"{SHAPE_NAMES[s]}_幅{w}cm_%" for s in SHAPES for w in WIDES], [[-180 + 10 * i, *[ten(P[s, w])[i] for s in SHAPES for w in WIDES]] for i in range(36)])
    src = "出典：作成者が置いた架空のデータ（記事4063）"; C = {40: LIGHT, 200: ORANGE}

    # 図1：1回の浜
    d = [A[q][:, 2] for q in (0, 2)]; ok = (np.abs(np.abs(d[0]) - 60.5) < 5) & (np.abs(np.abs(d[1]) - 27.9) < 5); run = int(np.flatnonzero(ok[:1000])[0])
    e = base_waves(gen(4063), 1000, 2700)[run]; h = heights(e); m = t * 60
    write_csv(DATA / "one_run.csv", ["満潮からの時間_分", "幅40cm_波の先_cm", "幅200cm_波の先_cm"], zip(m, h + tide(t, 40), h + tide(t, 200)))
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.7), sharey=True)
    for a, w in zip(ax, (40, 200)):
        z = h + tide(t, w); i = z.argmax(); a.plot(m, z, ".", ms=2.5, color=GRAY, alpha=0.55, label="波の先"); a.plot(m, tide(t, w), color=INK, lw=1.6, label="水面")
        a.plot([m[i], 180], [z[i]] * 2, color=C[w], lw=3, label="いちばん上の線"); a.plot(m[i], z[i], "o", color=C[w], ms=8, mec=INK, mew=0.8)
        a.axvline(0, ymax=0.78, color=INK, lw=0.8, ls=":"); a.annotate(f"満潮の{abs(round_half_up(m[i], 0)):.0f}分{'後' if m[i] > 0 else '前'}", (m[i], z[i]), xytext=(-4, 11), textcoords="offset points", ha="left")
        a.set_title(f"潮の幅{w}cm"); a.set_xlabel("満潮からの時間（分）"); a.set_xticks(range(-180, 181, 60))
    ax[0].set_ylabel("真ん中の水面からの高さ（cm）"); ax[0].set_ylim(-10, 275); ax[0].legend(frameon=False, loc="upper left", fontsize=9, ncol=3)
    fig.tight_layout(); save(fig, "a4063_one_run.png", src + "。外れが2つの幅とも平均から5分以内だった始めの回（同じ波）")

    # 図2：線が付く時刻の散らばり
    fig, a = plt.subplots(figsize=(8.8, 4.8)); x = np.arange(-180, 180, 10)
    a.bar(x, ten(P["long", 200]), 10, align="edge", color=ORANGE, label=f"幅200cm（外れは平均{show(res['main']['幅200cm']['by_sum'][0])}分）")
    a.step(np.append(x, 180), np.append(ten(P["long", 40]), ten(P["long", 40])[-1]), where="post", color=INK, lw=4); a.step(np.append(x, 180), np.append(ten(P["long", 40]), ten(P["long", 40])[-1]), where="post", color=LIGHT, lw=2.6, label=f"幅40cm（外れは平均{show(res['main']['幅40cm']['by_sum'][0])}分）")
    a.axhline(100 / 36, color=INK, ls=":", lw=1.2, label="満ち引きがないとき（どの時刻も同じ）"); a.axvline(0, color=INK, lw=0.8)
    a.set_xlim(-180, 180); a.set_xticks(range(-180, 181, 60)); a.set_ylim(0, 15); a.set_xlabel("いちばん上の線が付いた時刻（満潮からの分）"); a.set_ylabel("10分ごとの割合（%）")
    a.legend(frameon=False, loc="upper left", fontsize=9.5); a.set_title("線が付く時刻は満潮の前にも後にも散らばる（右に長い形）"); save(fig, "a4063_time_spread.png", src + "。満潮の前後3時間ずつ見たとき。乱数を使わない足し合わせの値", y=-0.01)

    # 図3：3つの形
    fig, a = plt.subplots(figsize=(8.8, 4.8)); order = ("sym", "long", "longer")
    for j, w in enumerate((40, 200)):
        v = [res["shapes_by_sum"][f"{SHAPE_NAMES[s]}・幅{w}cm"][0] for s in order]; xx = np.arange(3) + (j - 0.5) * 0.38; a.bar(xx, v, 0.36, color=C[w], label=f"潮の幅{w}cm")
        for p, y in zip(xx, v): a.text(p, y + 1.5, show(y), ha="center")
    a.axhline(res["no_tide"]["formula"][0], color=INK, ls=":", lw=1.2, label="満ち引きがないとき（式）"); a.set_xticks(range(3), [SHAPE_NAMES[s] for s in order]); a.set_ylim(0, 122); a.set_ylabel("満潮からの外れの大きさの平均（分）")
    a.legend(frameon=False, loc="upper left", fontsize=9.5); a.set_title("波の高さの形で、外れは大きく動く（満潮をはさんで6時間見る）"); save(fig, "a4063_three_shapes.png", src + "。満潮の前後3時間ずつ見たとき。乱数を使わない足し合わせの値", y=-0.01)


if __name__ == "__main__":
    main()
