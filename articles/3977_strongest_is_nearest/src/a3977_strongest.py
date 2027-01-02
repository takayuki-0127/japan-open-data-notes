"""3977：1秒・30秒・60秒でいちばん濃かった所が、木にいちばん近い所だった割合"""
import csv, json
from common import *

NO = 3977
SRC = f"出典：作成者が置いた架空の花の香りの場（記事{NO}、場の乱数の種{FIELD_SEED}・場面の乱数の種{NO}）"
AGAIN = [NO * 100 + i for i in range(1, 6)]


def tidy(v):
    """書き出す前に、小数を四捨五入で4桁にそろえる"""
    if isinstance(v, dict): return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, 4)
    if isinstance(v, np.integer): return int(v)
    return v


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(tidy(rows))


def finish(out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f: json.dump(tidy(out), f, ensure_ascii=False, indent=1)
    print("共通の場の確かめ", out["field_check"]["all_equal"])


def draw_picks(runs, n=2000):
    """幅のために、通りを引き直す番号"""
    return np.random.default_rng([NO, 1]).integers(0, runs, (n, runs))


def ends(b):
    return [float(np.quantile(b, q)) for q in (.025, .975)]


PLACES = [(8., 0.), (10., 3.), (12., -3.), (14., 2.), (16., -2.)]
ASIDE = [(8., 3.), (10., 0.), (12., -3.), (14., 2.), (16., -2.)]
OTHERS = {"いちばん近い所だけ横へ3m": ASIDE, "全部を真ん中の線の上に": [(d, 0.) for d in (8., 10., 12., 14., 16.)],
          "近い5か所": [(8., 0.), (9., 3.), (10., -3.), (11., 2.), (12., -2.)], "左右を裏返す": [(x, -y) for x, y in PLACES]}
SECS = (1, 30, 60, 300)
MORE = (1, 5, 10, 20, 30, 60, 120, 300, 600, 1200)
SETTINGS = {"向きのゆれ10度": ({}, {"turn": 10.}), "向きのゆれ35度": ({}, {"turn": 35.}),
            "風の変わる速さ10秒": ({"change": 10.}, {}), "風の変わる速さ60秒": ({"change": 60.}, {}),
            "かたまりごとの横流れなし": ({}, {"side": 0.}), "1mごとの広がり0.08m": ({}, {"spread": .08}),
            "1mごとの広がり0.16m": ({}, {"spread": .16}), "刻み0.5秒": ({"dt": .5}, {}), "刻み0.25秒": ({"dt": .25}, {}),
            "0.5秒ごとに半分ずつ放す": ({"dt": .5, "every": .5}, {})}


def means(c, sec, dt=1.0):
    """sec 秒ずつに切って、ならした濃さ：通り×回×所"""
    q = max(int(round(sec / dt)), 1)
    return c[:, :c.shape[1] // q * q].reshape(len(c), -1, q, c.shape[2]).mean(2)


def hits(c, sec, dt=1.0):
    """（いちばん濃いのが0番目の所か、どこかが線を超えたか）：通り×回。0番目が木にいちばん近い所"""
    m = means(c, sec, dt); ok = m.max(2) > LINE
    return (m.argmax(2) == 0) & ok, ok, m


def rate(c, sec, dt=1.0):
    w, ok, _ = hits(c, sec, dt)
    return 100 * w.sum() / ok.sum()


def by_loop(c, sec):
    """別の作り：1通り目だけを、1秒ずつ足して数える"""
    good = seen = 0
    for beg in range(0, c.shape[1], sec):
        total = [0.0] * c.shape[2]
        for t in range(beg, beg + sec):
            for k in range(c.shape[2]): total[k] += float(c[0, t, k])
        if max(total) / sec > LINE:
            seen += 1; good += total.index(max(total)) == 0
    return good, seen


def main():
    near = lambda p: int(np.argmin([np.hypot(*q) for q in p]))
    assert all(near(p) == 0 for p in [PLACES, *OTHERS.values()])
    air = make_air(NO); c = smell(air, PLACES); pick = draw_picks(RUNS); rows, out = [], {}
    for s in MORE:
        w, ok, m = hits(c, s); b = 100 * w.sum(1)[pick].sum(1) / ok.sum(1)[pick].sum(1)
        share = [100 * float(((m.argmax(2) == k) & ok).sum() / ok.sum()) for k in range(5)]
        rows.append({"ならす秒数": s, "当たり": 100 * w.sum() / ok.sum(), "幅の下": ends(b)[0], "幅の上": ends(b)[1],
                     "どこも線に届かない回": pct(~ok), "除かずに割った当たり": pct(m.argmax(2) == 0),
                     **{f"所{k+1}がいちばん": share[k] for k in range(5)}})
    out["main"] = rows; write_csv(RES / "main.csv", rows)
    loops = {str(s): {"loop": by_loop(c, s), "fast": (int(hits(c[:1], s)[0].sum()), int(hits(c[:1], s)[1].sum()))} for s in (1, 30, 60)}
    out["loop_check"] = loops
    remake = []
    for s in AGAIN:
        a = smell(make_air(s), PLACES); remake.append([rate(a, x) for x in SECS])
    out["remake"] = {str(x): {"values": [r[i] for r in remake], "mean": float(np.mean([r[i] for r in remake]))} for i, x in enumerate(SECS)}

    # 立つ所の置き方
    place, curve = [], [{"置き方": "もと", "ならす秒数": s, "当たり": rate(c, s)} for s in MORE]; air_means = {"もと": c.mean((0, 1)).tolist()}
    place.append({"置き方": "もと", **{f"{s}秒": rate(c, s) for s in SECS}})
    kept = {}
    for name, p in OTHERS.items():
        d = smell(air, p); kept[name] = d; place.append({"置き方": name, **{f"{s}秒": rate(d, s) for s in SECS}})
        curve += [{"置き方": name, "ならす秒数": s, "当たり": rate(d, s)} for s in MORE]; air_means[name] = d.mean((0, 1)).tolist()
    g = np.random.default_rng([NO, 9]); T, G = [], []
    for j in range(40):
        p = np.c_[g.uniform(8, 16, 5), g.uniform(-3, 3, 5)]; p = p[np.argsort(np.hypot(p[:, 0], p[:, 1]))]
        d = smell(make_air([NO, 9, j], 20), p); T.append([rate(d, s) for s in SECS]); best = int(d.mean((0, 1)).argmax())
        G.append({"置き方の番号": j + 1, "いちばん近い所の横のずれm": abs(float(p[0, 1])), "20通りでならすと近い所がいちばん濃い": best == 0,
                  **{f"{s}秒": T[-1][i] for i, s in enumerate(SECS)}})
    T = np.array(T)
    for name, v in (("でたらめな40通りの置き方の平均", T.mean(0)), ("そのうちいちばん低い", T.min(0)), ("そのうちいちばん高い", T.max(0))):
        place.append({"置き方": name, **{f"{s}秒": float(v[i]) for i, s in enumerate(SECS)}})
    out["places"] = place; write_csv(RES / "places.csv", place); write_csv(DATA / "random_places.csv", G); write_csv(DATA / "by_seconds.csv", curve)
    yes = np.array([r["20通りでならすと近い所がいちばん濃い"] for r in G])
    out["random_split"] = {"近い所がならしてもいちばん濃い置き方": int(yes.sum()), "その60秒の当たりの平均": float(T[yes, 2].mean()),
                           "そうでない置き方の60秒の当たりの平均": float(T[~yes, 2].mean()),
                           "そうでない置き方の5分の当たりの平均": float(T[~yes, 3].mean()), "近い所が一番の置き方の5分の当たりの平均": float(T[yes, 3].mean())}
    out["mean_smell"] = air_means

    # 木との近さを抜いた当たり：200通りをならしていちばん濃い所を当てた割合
    rich = []
    for name, d in (("もと", c), ("いちばん近い所だけ横へ3m", kept["いちばん近い所だけ横へ3m"])):
        top = int(d.mean((0, 1)).argmax()); r = {"置き方": name, "ならしていちばん濃い所": top + 1}
        for s in SECS:
            _, ok, m = hits(d, s); r[f"{s}秒"] = 100 * float(((m.argmax(2) == top) & ok).sum() / ok.sum())
        rich.append(r)
    out["richest"] = rich; write_csv(RES / "richest.csv", rich)
    d = kept["いちばん近い所だけ横へ3m"]; _, ok, m = hits(d, 60); aside = [100 * float(((m.argmax(2) == k) & ok).sum() / ok.sum()) for k in range(5)]
    _, ok, m = hits(c, 60); base = [100 * float(((m.argmax(2) == k) & ok).sum() / ok.sum()) for k in range(5)]
    write_csv(DATA / "which_place_60s.csv", [{"所": k + 1, "もとの置き方": base[k], "いちばん近い所だけ横へ3m": aside[k]} for k in range(5)])
    out["which_place_60s"] = {"もと": base, "横へ3m": aside}

    sets = [{"変えた決まり": "もと", **{f"{s}秒": rate(c, s) for s in SECS}}]
    for name, (draw, kw) in SETTINGS.items():
        a = make_air(NO, **draw) if draw else air; e = smell(a, PLACES, **kw)
        sets.append({"変えた決まり": name, **{f"{s}秒": rate(e, s, a["dt"]) for s in SECS}})
    out["settings"] = sets; write_csv(RES / "settings.csv", sets)
    figures(air, c, out, curve, base, aside, T); finish(out)


def figures(air, c, out, curve, base, aside, T):
    deg, _ = wind_now(air); past = np.array([deg[0, max(0, t - 15):t + 1].mean() for t in range(1200)]); top = c[0].argmax(1); ok = c[0].max(1) > LINE
    a = int(np.flatnonzero(ok & (top == 0) & (np.abs(past) < 3))[0]); b = int(np.flatnonzero(ok & (top != 0) & (np.abs(past) > 18))[0])
    fig, ax = plt.subplots(2, 1, figsize=(8.2, 7.6), sharex=True)
    for x, t, note in ((ax[0], a, "風がほぼ真ん中へ向いた秒"), (ax[1], b, "風が横へそれた秒")):
        px, py, s = puffs_at(air, 0, t + 1)
        for u, v, r in zip(px, py, s):
            if -2 < u < 21 and abs(v) < 9: x.add_patch(plt.Circle((u, v), r, color=LIGHT, alpha=.35, lw=0))
        x.plot(0, 0, marker="^", ms=13, color=GREEN); x.text(0, -1.2, "花の木", ha="center", va="top", color=GREEN)
        for k, (u, v) in enumerate(PLACES):
            on = top[t] == k; x.plot(u, v, "o", ms=11 if on else 7, color=ORANGE if on else INK)
            x.annotate(f"所{k+1}" + ("（いちばん濃い）" if on else ""), (u, v), xytext=(0, 11 if v >= 0 else -11), textcoords="offset points", ha="center",
                       va="bottom" if v >= 0 else "top", fontsize=10)
        x.axhline(0, color=GRAY, lw=.8, ls=":"); x.set_xlim(-2, 20); x.set_ylim(-6.5, 6.5); x.set_aspect("equal"); x.set_ylabel("横の場所（m）")
        x.set_title(f"{note}（1通り目の{t+1}秒目）", fontsize=11.5, loc="left")
    x.set_xticks(range(0, 21, 5))
    ax[1].set_xlabel("ならした風の風下へ（m）"); fig.suptitle("上から見た5か所と香りのかたまり：いちばん濃い所は秒ごとに替わる", fontsize=12.5, x=.52, y=.965)
    save(fig, f"a{NO}_from_above.png", SRC)

    fig, ax = plt.subplots(figsize=(8.4, 5)); style = {"いちばん近い所だけ横へ3m": "-", "全部を真ん中の線の上に": "--", "近い5か所": ":"}
    text = {"もと": "もとの5か所", "いちばん近い所だけ横へ3m": "近い所だけ\n横へ3m", "全部を真ん中の線の上に": "全部を真ん中の\n線の上に", "近い5か所": "近い5か所\n（8〜12m）"}
    for name in ["もと", *style]:
        r = [q for q in curve if q["置き方"] == name and q["ならす秒数"] <= 300]; x = [q["ならす秒数"] for q in r]; y = [q["当たり"] for q in r]
        ax.plot(x, y, color=BLUE if name == "もと" else GRAY, ls=style.get(name, "-"), lw=2.6 if name == "もと" else 1.8, marker="o", ms=5)
    ax.text(30, 80, text["もと"], color=BLUE, ha="right", fontsize=10.5); ax.text(300, 33, "近い所だけ横へ3m", ha="right", va="top", color=INK, fontsize=10)
    ax.text(8, 96, "全部を真ん中の線の上に", ha="right", color=INK, fontsize=10); ax.text(75, 70, "近い5か所（8〜12m）", color=INK, fontsize=10, va="top")
    ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 30, 60, 120, 300], ["1", "5", "10", "30", "60", "120", "300"]); ax.minorticks_off(); ax.set_ylim(0, 104)
    ax.set_xlabel("ならした秒数（横の目盛りは、同じ幅が同じ倍率）"); ax.set_ylabel("いちばん濃い所が、\n木にいちばん近い所だった割合（%）", linespacing=1.5)
    ax.set_title("長くならすほど当たるのは、近い所が真ん中にあるとき")
    save(fig, f"a{NO}_by_seconds.png", SRC)

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True)
    for x, v, p, name in ((ax[0], base, PLACES, "もとの5か所"), (ax[1], aside, ASIDE, "いちばん近い所だけ横へ3m")):
        bar = x.bar(range(5), v, color=BLUE if x is ax[0] else GRAY, width=.66)
        for k, q in enumerate(v): x.text(k, q + 1.5, f"{round_half_up(q, 1):.1f}%", ha="center", fontsize=10)
        x.set_xticks(range(5), [f"所{k+1}\n風下{u:.0f}m\n横{abs(w):.0f}m" for k, (u, w) in enumerate(p)], fontsize=9.5); x.set_title(name, fontsize=12); x.set_ylim(0, 100)
    ax[0].set_ylabel("60秒ならして、いちばん濃かった割合（%）"); fig.suptitle("60秒でいちばん濃かった所（所1が木にいちばん近い）", fontsize=13, y=1.02)
    save(fig, f"a{NO}_which_place.png", SRC, y=-.04)


if __name__ == "__main__":
    main()
