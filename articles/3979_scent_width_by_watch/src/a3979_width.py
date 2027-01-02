"""3979：風下10mの線の上で、見る時間を延ばすと香る幅が何mになるか"""
import csv, json
from common import *

NO = 3979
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


STEP = 1.0
YS = np.arange(-60, 60.01, STEP)
AT10 = [(10., y) for y in YS]
N = 60
CURVE = (1, 5, 10, 30, 60, 120, 300, 600, 1200)   # 見る秒数
NAME = {1: "瞬間", 5: "5秒", 10: "10秒", 30: "30秒", 60: "1分", 120: "2分", 300: "5分", 600: "10分", 1200: "20分"}
SETTINGS = {"向きのゆれ10度": ({}, {"turn": 10.}, LINE), "向きのゆれ35度": ({}, {"turn": 35.}, LINE),
            "風の変わる速さ60秒": ({"change": 60.}, {}, LINE), "かたまりごとの横流れなし": ({}, {"side": 0.}, LINE),
            "横流れ秒速0.3m": ({}, {"side": .3}, LINE), "1mごとの広がり0.08m": ({}, {"spread": .08}, LINE),
            "香ると書く線0.01（花の量2倍と同じ）": ({}, {}, .01), "線0.04（花の量半分と同じ）": ({}, {}, .04),
            "刻み0.5秒": ({"dt": .5}, {}, LINE), "0.5秒ごとに半分ずつ放す": ({"dt": .5, "every": .5}, {}, LINE)}


def seen(h, sec, dt=1.0):
    """sec 秒ずつに切り、その間に1回でも香った所：通り×回×所"""
    q = max(int(round(sec / dt)), 1)
    return h[:, :h.shape[1] // q * q].reshape(len(h), -1, q, h.shape[2]).any(2)


def widths(h, dt=1.0, step=STEP):
    r = {"瞬間": h.sum(2).mean() * step}
    for s in CURVE[1:]: r[NAME[s]] = seen(h, s, dt).sum(2).mean() * step
    return {k: float(v) for k, v in r.items()}


def gaps(g):
    """香った所の両端の間に、香らなかった所がはさまった回の割合と、はさまった幅の平均（m）"""
    n = g.sum(2); any_ = n > 0; k = g.shape[2]
    span = k - g[:, :, ::-1].argmax(2) - g.argmax(2)
    return pct((span > n)[any_]), float((span - n)[any_].mean() * STEP)


def by_loop(h, sec):
    """別の作り：1通り目だけを、1か所ずつ・1秒ずつ見て、香った所を数える"""
    total = []
    for beg in range(0, h.shape[1], sec):
        total.append(sum(any(bool(h[0, t, k]) for t in range(beg, beg + sec)) for k in range(h.shape[2])))
    return float(np.mean(total))


def main():
    air = make_air(NO, N); c = smell(air, AT10); h = c > LINE; out, rows = {}, []
    for s in CURVE:
        g = seen(h, s) if s > 1 else h; m, e = spread_of(g.sum(2).mean(1) * STEP); a, b = gaps(g)
        rows.append({"見る秒数": s, "香る幅m": m, "幅の±": e, "瞬間の何倍": m / rows[0]["香る幅m"] if rows else 1.0, "間があいた回%": a, "はさまった幅の平均m": b, "いちばん狭い通り": float((g.sum(2).mean(1) * STEP).min()), "いちばん広い通り": float((g.sum(2).mean(1) * STEP).max())})
    out["main"] = rows; write_csv(RES / "main.csv", rows); p = h.mean((0, 1)); share = [{"横の場所m": float(y), "香る時間%": 100 * float(q)} for y, q in zip(YS, p)]
    write_csv(DATA / "time_by_side.csv", share)
    out["by_share"] = {"半分より長く香る幅m": int((p > .5).sum()) * STEP, "1割より長く香る幅m": int((p > .1).sum()) * STEP, "真ん中の香る時間%": 100 * float(p[60]),
                       "端で香った秒": int(h[:, :, [0, -1]].sum()), "どこも香らない秒": int((~h.any(2)).sum())}
    size = START + SPREAD * 10; out["formula_straight_width_m"] = float(2 * size * np.sqrt(2 * np.log(straight_mean(10) / LINE)))
    out["loop_check"] = {str(s): {"loop": by_loop(h, s), "fast": float(seen(h[:1], s).sum(2).mean())} for s in (1, 60, 600)}
    again = [{"種": s, **widths(smell(make_air(s, N), AT10) > LINE)} for s in AGAIN]
    out["remake"] = {k: {"values": [r[k] for r in again], "mean": float(np.mean([r[k] for r in again]))} for k in list(again[0])[1:]}
    fine = np.zeros((N, h.shape[1], 2 * len(YS) - 1), bool); fine[:, :, ::2] = h; fine[:, :, 1::2] = smell(air, [(10., y + .5) for y in YS[:-1]]) > LINE
    out["half_metre_step"] = widths(fine, step=.5)
    out["line_5m"] = widths(smell(air, [(5., y) for y in YS]) > LINE)
    sets = [{"変えた決まり": "もと", **widths(h)}]
    for name, (draw, kw, line) in SETTINGS.items():
        a = make_air(NO, N, **draw) if draw else air; d = c if not draw and not kw else smell(a, AT10, **kw); sets.append({"変えた決まり": name, **widths(d > line, a["dt"])})
    out["settings"] = sets; write_csv(RES / "settings.csv", sets); figures(air, h, out, rows, sets, share); finish(out)


def figures(air, h, out, rows, sets, share):
    ten = seen(h, 600).sum(2).mean(1); one = seen(h, 60).sum(2).mean(1); now = h.sum(2).mean(1)
    i = int(np.argmin(np.abs(ten / ten.mean() - 1) + np.abs(one / one.mean() - 1) + np.abs(now / now.mean() - 1))); out["shown_run"] = i + 1
    fig, ax = plt.subplots(figsize=(9.2, 5)); t, k = np.nonzero(h[i, :600]); ax.imshow(np.where(h[i, :600].T, 1., np.nan), origin="lower", aspect="auto", extent=(0, 10, -60.5, 60.5), cmap=matplotlib.colors.ListedColormap([LIGHT]), interpolation="nearest")
    for m in range(10):
        g = np.flatnonzero(h[i, m * 60:m * 60 + 60].any(0))
        ax.plot([m + .5] * 2, [YS[g[0]] - .5, YS[g[-1]] + .5], color=ORANGE, lw=2)
    g = np.flatnonzero(h[i, :600].any(0)); ax.plot([10.15] * 2, [YS[g[0]] - .5, YS[g[-1]] + .5], color=INK, lw=2.5, clip_on=False)
    ax.set_xlim(0, 10); ax.set_ylim(-26, 26); ax.set_xlabel("見始めてからの時間（分）"); ax.set_ylabel("横の場所（m、0が真ん中）")
    ax.plot([], [], color=LIGHT, lw=8, label="その秒に香っている所"); ax.plot([], [], color=ORANGE, lw=2, label="その1分のどこかで香った所の両端"); ax.plot([], [], color=INK, lw=2.5, label="10分のどこかで香った所の両端")
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=9, bbox_to_anchor=(.5, 1.0)); ax.set_title(f"風下10mの線の上で香る所は、秒ごとに横へ動く（幅が平均に近い{i+1}通り目の始めの10分）", fontsize=12)
    save(fig, f"a{NO}_one_run.png", SRC)

    fig, ax = plt.subplots(figsize=(8.2, 5)); lab = NAME
    x = [r["見る秒数"] for r in rows]; y = [r["香る幅m"] for r in rows]; pts = list(CURVE)
    for name, ls, text in (("向きのゆれ35度", "-", "向きのゆれ35度"), ("向きのゆれ10度", "--", "向きのゆれ10度")):
        s = next(q for q in sets if q["変えた決まり"] == name); v = [s[NAME[u]] for u in CURVE]; ax.plot(pts, v, "o", ls=ls, color=GRAY, ms=4, lw=1.6)
        ax.text(1200, v[-1] + 1.4, text, ha="right", fontsize=10, color=INK)
    ax.plot(x, y, "o-", color=BLUE, lw=2.4); ax.text(1200, y[-1] + 1.4, "もと（ゆれ20度）", ha="right", color=BLUE, fontsize=10.5)
    for u, v in zip(x, y):
        if u == 60: ax.annotate(f"{round_half_up(v, 1):.1f}m", (u, v), (u, 9), color=BLUE, fontsize=11, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=BLUE, lw=1))
        if u in (1, 600): ax.text(u * (1 if u == 1 else 1.12), v + (1.5 if u == 1 else 0), f"{round_half_up(v, 1):.1f}m", color=BLUE, fontsize=11, ha="center" if u == 1 else "left", va="bottom" if u == 1 else "top", zorder=5)
    ax.axhline(out["formula_straight_width_m"], color=INK, ls=":", lw=1.3); ax.text(1.0, out["formula_straight_width_m"] - .7, "風がまっすぐで一定なら（式）", fontsize=9.5, va="top")
    ax.set_xscale("log"); ax.set_xticks(x, [lab[u] for u in x]); ax.minorticks_off(); ax.set_ylim(0, 56); ax.set_xlabel("見る時間（横の目盛りは、同じ幅が同じ倍率）"); ax.set_ylabel("風下10mの線の上で香る幅（m）")
    ax.set_title("見る時間を延ばすほど広がり、20分でもまだ止まらない"); save(fig, f"a{NO}_by_watch.png", SRC)

    fig, ax = plt.subplots(figsize=(8.2, 4.6)); y = [r["香る時間%"] for r in share]; ax.bar(YS, y, width=.9, color=BLUE)
    for lim, name, col in ((50, "半分より長く香る幅", INK), (10, "1割より長く香る幅", INK)):
        g = YS[np.array(y) > lim]; ax.plot([g[0] - .5, g[-1] + .5], [lim, lim], color=col, lw=2); ax.text(g[-1] + 4, lim + 2, f"{name} {len(g)}m", va="center", fontsize=10.5)
    ax.set_xlim(-26, 26); ax.set_ylim(0, 100); ax.set_xlabel("横の場所（m、0が真ん中）"); ax.set_ylabel("香る時間（%）"); ax.set_title("風下10mの線の上の、1か所ごとの香る時間")
    save(fig, f"a{NO}_time_by_side.png", SRC)


if __name__ == "__main__":
    main()
