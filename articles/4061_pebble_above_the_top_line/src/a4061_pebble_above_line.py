"""記事4061：前の30分のいちばん上の線より上に置いた小石に、次の30分に水がかかる割合を数える"""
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


UP = (0, 10, 20, 30)
TIDES = (("止まった潮", 0.0, BLUE), ("1時間に25cm上がる潮", -25.0, PURPLE))


def beyond(tag, runs, fall=0.0, keep=0.0, waves=450, sub=1, **k):
    """回ごとの、次の時間帯のいちばん上の波の先 − 前の時間帯のいちばん上の線（cm）"""
    r = gen(tag, sub); out = []
    for m in split(runs):
        z = reached(base_waves(r, m, waves, keep), fall, **k); n = waves // 2
        out.append(z[:, n:].max(1) - z[:, :n].max(1))
    return np.concatenate(out)


def pct(d, up=UP):
    return [float((d >= q).mean() * 100) for q in up]


def cum(x, shape, mean=MEAN_CM):
    """のぼる高さが x 以下になる割合"""
    x = np.asarray(x, dtype=float); e = np.maximum(x, 0) / mean
    if shape == "long": return -np.expm1(-(e * math.sqrt(math.pi) / 2) ** 2)
    if shape == "longer": return -np.expm1(-e)
    return np.where(x < 0, 0.0, -np.expm1(-np.interp((x / mean - 1) / SYM_SD, common._Z, common._E)))


def by_sum(up, fall=0.0, shape="long", step=0.05):
    """乱数を使わず、線の高さを step cm ずつに分けて足し合わせた割合（%）"""
    g = np.arange(-100.0, 900.0, step); t = fall * hours(450)
    f = lambda low: np.exp(sum(np.log(np.maximum(cum(g + l, shape), 1e-300)) for l in low))
    A, B = f(t[:225]), f(t[225:]); dA = np.diff(A)
    return [float((dA * (1 - np.interp(g[1:] - step / 2 + q, g, B))).sum() * 100) for q in up]


def main():
    res = {"field_check": checked_field(), "main": {}}
    rows, curve = [], {}
    fine = list(range(-15, 81))
    for name, fall, _ in TIDES:
        d = beyond(4061, 20000, fall); s = np.array([pct(beyond(406100 + q, 20000, fall)) for q in range(1, 6)])
        big = beyond(4061, 200000, fall, sub=2)
        res["main"][name] = dict(up_cm=UP, by_sum=by_sum(UP, fall), by_sum_half_step=by_sum(UP, fall, step=0.025),
            counted_20000=pct(d), half_width=[half_width(100.0 * (d >= q)) for q in UP], remake_low=s.min(0), remake_high=s.max(0),
            remakes=s, counted_200000_other_seed=pct(big), half_width_200000=[half_width(100.0 * (big >= q)) for q in UP])
        for sh in SHAPES:
            curve[name, sh] = by_sum(fine, fall, sh)
    # 3つの形と、下がる潮
    res["shapes_by_sum"] = {}
    for name, fall in [(n, f) for n, f, _ in TIDES] + [("1時間に25cm下がる潮", 25.0)]:
        for sh in SHAPES:
            v = by_sum(UP, fall, sh); res["shapes_by_sum"][f"{name}・{SHAPE_NAMES[sh]}"] = v; rows.append([name, SHAPE_NAMES[sh], *v])
    write_csv(RES / "shapes_by_sum.csv", ["潮", "波の高さの形", "0cm上_%", "10cm上_%", "20cm上_%", "30cm上_%"], rows)
    # 止まった潮で、線の高さの50%が半分の25%になるまでの幅
    f2 = np.arange(0, 120.01, 0.5); w = {}
    for sh in SHAPES:
        v = np.array(by_sum(f2, 0.0, sh)); w[SHAPE_NAMES[sh]] = float(np.interp(-25.0, -v, f2))
    res["cm_from_50_to_25_percent_still"] = w
    # 上がる潮は、止まった潮を12.5cmずらしたのとほぼ同じか
    res["still_shifted_12_5cm"] = {SHAPE_NAMES[sh]: by_sum([q - 12.5 for q in UP], 0.0, sh) for sh in SHAPES}
    # 決まりを変えた値（8,000回）
    V = [("かたまって来る波（前の波に似る強さ0.9）", dict(keep=0.9)), ("前後1時間ずつ見る", dict(waves=900)), ("波の平均20cm", dict(mean=20.0)), ("波の平均80cm", dict(mean=80.0))]
    out = []
    for n, k in V:
        out.append([n, *[x for _, fall, _ in TIDES for x in pct(beyond(4061, 8000, fall, **k))]])
    write_csv(RES / "variants.csv", ["変えた決まり"] + [f"{a}_{q}cm上_%" for a in ("止まった潮", "25cm上がる潮") for q in UP], out)
    res["variants_8000"] = {r[0]: r[1:] for r in out}
    res["rise_10_50cm_8000"] = {f"1時間に{v}cm上がる潮": pct(beyond(4061, 8000, -float(v))) for v in (10, 50)}
    (RES / "a4061_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_csv(DATA / "curve_by_height.csv", ["線から何cm上"] + [f"{n}_{SHAPE_NAMES[s]}_%" for n, _, _ in TIDES for s in SHAPES],
              [[q, *[curve[n, s][i] for n, _, _ in TIDES for s in SHAPES]] for i, q in enumerate(fine)])
    src = "出典：作成者が置いた架空のデータ（記事4061）"

    # 図1：1回の浜
    e = base_waves(gen(4061), 1000, 450); Z = [reached(e, f) for _, f, _ in TIDES]
    D = [z[:, 225:].max(1) - z[:, :225].max(1) for z in Z]
    run = int(np.flatnonzero((D[0] < 10) & (D[1] >= 12) & (D[1] < 18))[0]); t = hours(450) * 60
    write_csv(DATA / "one_run.csv", ["分", "止まった潮の波の先_cm", "上がる潮の波の先_cm"], zip(t, Z[0][run], Z[1][run]))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for a, z, (name, fall, c) in zip(ax, Z, TIDES):
        top = z[run, :225].max(); at = t[z[run, :225].argmax()]
        a.plot(t, z[run], ".", ms=4, color=LIGHT, label="波の先")
        a.plot(t, -fall * t / 60, "-", lw=1.2, color=INK, label="水面")
        a.plot([at, 60], [top, top], color=c, lw=2, label="前の30分のいちばん上の線")
        a.plot([45, 45], [top + 10, top + 20], "o", ms=7, color=BROWN, label="線の10cm上・20cm上の小石")
        a.axvline(30, ymax=0.8, color=INK, lw=0.8, ls=":"); a.set_title(name); a.set_xlabel("見始めてからの時間（分）"); a.set_xticks(range(0, 61, 10))
    ax[0].set_ylabel("見始めの水面からの高さ（cm）"); ax[0].set_ylim(-5, max(z[run].max() for z in Z) + 45)
    ax[0].legend(fontsize=8.5, loc="upper left", ncol=2, frameon=False)
    fig.suptitle("前の30分のいちばん上の線と、次の30分の波の先（同じ波、潮だけ違う）", fontsize=13)
    fig.tight_layout()
    save(fig, "a4061_one_run.png", src + "。上がる潮だけ10cm上に届き、線の12〜18cm上まで来た始めの回")

    # 図2：高さごとの割合
    fig, a = plt.subplots(figsize=(8.6, 4.9)); i0 = fine.index(0)
    for name, _, c in TIDES:
        m = res["main"][name]
        a.plot(fine[i0:i0 + 51], curve[name, "long"][i0:i0 + 51], color=c, lw=2, label=f"{name}（足し合わせ）")
        a.plot(np.repeat(UP, 5), np.array(m["remakes"]).T.ravel(), "o", ms=4, color=GRAY, label="数えた値（2万回×5通り）" if c == BLUE else None)
        for q in (1, 2):
            a.annotate(show(m["by_sum"][q]) + "%", (UP[q], m["by_sum"][q]), xytext=(9, 7), textcoords="offset points", color=c, fontsize=11)
    a.set_ylim(0, 100); a.set_xlim(-1, 51); a.set_xlabel("小石の高さ（前の30分のいちばん上の線から何cm上か）"); a.set_ylabel("次の30分に小石に水がかかる回（%）")
    a.set_title("線から上へ離すほど下がり、上がる潮ではどの高さでも高い（右に長い形）"); a.legend(frameon=False)
    save(fig, "a4061_by_height.png", src, y=-0.01)

    # 図3：3つの形
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True); order = ("sym", "long", "longer")
    for a, q in zip(ax, (1, 2)):
        for j, (name, _, c) in enumerate(TIDES):
            v = [res["shapes_by_sum"][f"{name}・{SHAPE_NAMES[s]}"][q] for s in order]; x = np.arange(3) + (j - 0.5) * 0.38
            a.bar(x, v, 0.36, color=c, label=name)
            for p, y in zip(x, v): a.text(p, y + 1, show(y), ha="center", fontsize=10)
        a.set_xticks(range(3), [SHAPE_NAMES[s] for s in order]); a.set_title(f"線の{UP[q]}cm上"); a.set_ylim(0, 75)
    ax[0].set_ylabel("次の30分に小石に水がかかる回（%）"); ax[1].legend(frameon=False, loc="upper left")
    fig.suptitle("波の高さの形を変えると、同じ高さの小石でも割合が大きく動く", fontsize=13); fig.tight_layout()
    save(fig, "a4061_three_shapes.png", src + "。乱数を使わない足し合わせの値")


if __name__ == "__main__":
    main()
