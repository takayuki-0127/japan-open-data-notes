"""3497 20人に平均を見せて全員が半分だけ寄せて言い直すと、見当の散らばりは半分になるのに、真ん中の値の外れは減るのか、増えるのか？（みんなの見当）

共通の場（場の種3489）の架空の見当を使う。同じ20人の見当で、言い直す前と後の真ん中の値の外れを比べる。人数・寄せる割合・見せる数を替えた場も数える。場面の種は使わない。
"""
import json
from common import *

REMAKES = (348901, 348902, 348903, 348904, 348905)


def band(v):
    return dict(zip(("mean", "low", "high"), mean_band(v)))


def rband(p, q):
    return dict(zip(("ratio", "low", "high"), ratio_band(p, q)))


def flat(prefix, d):
    return {prefix + "_" + k: v for k, v in d.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("%.6f" % r[k] if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def err(rows, key):
    """幅つきの図のための、平均と上下の長さ"""
    m = np.array([r[key + "_mean"] for r in rows]); lo = np.array([r[key + "_low"] for r in rows]); hi = np.array([r[key + "_high"] for r in rows])
    return m, np.array([m - lo, hi - m])


def pm(v, nd=2):
    """符号つきの値（四捨五入）"""
    return ("%+.*f" % (nd, round_half_up(v, nd))).replace("-", "−")


EB = dict(ecolor=INK, elinewidth=1, capsize=3)
SRC = "出典：作成者が置いた架空の見当の場（%s）"


def mm(g):
    return miss(middle(g))


def geo(g):
    """掛け算の平均：対数の平均を元の数へ戻したもの"""
    return np.exp(np.log(g).mean(0))


def row(name, g, share=.5, shown=average):
    """言い直す前と後。差は同じ回どうし。向き（1より高い・低い）と回ごとの振れも出す"""
    a, b = middle(g), middle(say_again(g, share, shown)); d = miss(b) - miss(a); d = np.where(np.abs(d) < 1e-9, 0., d)
    return {"name": name, "people": len(g), **flat("before", band(miss(a))), **flat("after", band(miss(b))), **flat("move", band(d)),
            "closer_pct": float(100 * (d < 0).mean()), "high_before_pct": float(100 * (a.mean() - 1)), "high_after_pct": float(100 * (b.mean() - 1)),
            "swing_before": float(a.std()), "swing_after": float(b.std())}


def main():
    out = start_results(); own, both = make_noise(); g = guesses(own[:20]); s = say_again(g, .5); q = s.std(0) / g.std(0)
    out["main"] = row("主", g); out["spread_ratio_min_max"] = [round_half_up(q.min(), 9), round_half_up(q.max(), 9)]
    people = [row("%d人" % n, guesses(own[:n])) for n in (3, 5, 7, 8, 10, 12, 14, 20, 50, 100)]
    shares = [row("%d割" % round(10 * w), g, w) for w in (.1, .2, .3, .5, .7, 1.)]
    shown = [row("平均を見せる", g), row("端を除いた平均を見せる", g, shown=trimmed), row("掛け算の平均を見せる", g, shown=geo),
             row("真ん中の値を見せる", g, shown=middle), row("掛け算の平均を100人に見せる", guesses(own), shown=geo)]
    far = np.abs(np.log(g / average(g)))
    var = [row("全員が少なめ（0.8倍）", guesses(own[:20], lean=.8)), row("全員が多め（1.2倍）", guesses(own[:20], lean=1.2)),
           row("散らばり0.25", guesses(own[:20], spread=.25)), row("散らばり1.0", guesses(own[:20], spread=1.)),
           row("上にも下にも同じ幅でばらつく", even_guesses(own[:20])), row("似かより0.3", guesses(own[:20], both, .3)),
           row("形：均しい", guesses(make_noise(shape="flat")[0][:20])), row("形：散らばりの大きい人がまざる", guesses(make_noise(shape="tails")[0][:20])),
           row("平均から遠い半分の人だけが寄せる", g, np.where(far > np.median(far, 0), .5, 0.))]
    h = g; rep = []
    for k in range(1, 5):
        h = say_again(h, .5); rep.append({"times": k, **band(mm(h))})
    out["average_20"] = band(miss(average(g)))
    rem = []
    for sd in REMAKES:
        o = make_noise(sd)[0]; rem.append({"seed": sd, **{"move_%d" % n: row("", guesses(o[:n]))["move_mean"] for n in (5, 10, 20, 100)}})
    out["remake"] = {k: [min(r[k] for r in rem), max(r[k] for r in rem)] for k in rem[0] if k != "seed"}
    out.update(by_people=people, by_share=shares, by_shown=shown, variants=var, repeat=rep)
    finish(out, "a3497_main.json")
    wcsv(RES / "by_people.csv", people); wcsv(RES / "variants.csv", shares + shown + var); wcsv(RES / "remake.csv", rem)
    wcsv(DATA / "runs.csv", [{"run": i + 1, "before": float(a), "after": float(b), "average_shown": float(c)} for i, (a, b, c) in enumerate(zip(middle(g)[:2000], middle(s)[:2000], average(g)[:2000]))])

    # 図1：人数ごとの外れの動き
    src = SRC % "乱数の種 3489"
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); m, e = err(people, "move"); x = np.arange(len(people))
    ax.bar(x, m, .62, color="white", edgecolor=INK, lw=1.3, yerr=e, error_kw=EB, label="外れの動き（言い直した後−前）")
    for i, r in enumerate(people):
        up = m[i] > 0; ax.text(i, r["move_high"] + .08 if up else r["move_low"] - .08, pm(m[i]), ha="center", va="bottom" if up else "top", fontsize=9.5)
    ax.axhline(0, color=INK, lw=1); ax.set_ylim(-3, 3); ax.set_xticks(x); ax.set_xticklabels([r["name"] for r in people]); ax.set_xlabel("見当を言う人数（主は20人）")
    ax.set_ylabel("外れの動き（ポイント）"); ax.text(-.4, 2.55, "上：言い直すと外れが増える", fontsize=10); ax.text(5.2, -2.75, "下：言い直すと外れが減る", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, .87)); ax.set_title("平均を見せて半分寄せる：5人では減り、10人では決めきれず、100人では増える")
    save(fig, "a3497_by_people.png", src + "。20,000回の平均。細い線は平均の確かさの幅（95%）。人数の間隔は等しくない")

    # 図2：振れとずれ
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4)); n = [r["people"] for r in people]
    for ax, k, t, f in ((axes[0], "swing", "回ごとの振れは減る", 100), (axes[1], "high", "高い側へのずれは増える", 1)):
        for w, c, mk, l in (("before", BLUE, "o", "別々に言う"), ("after", PURPLE, "s", "平均を見て言い直す")):
            key = "%s_%s" % (k, w) + ("_pct" if k == "high" else ""); ax.plot(n, [f * r[key] for r in people], color=c, marker=mk, lw=1.7, label=l)
        ax.set_xscale("log"); ax.set_xticks([3, 5, 10, 20, 50, 100]); ax.set_xticklabels(["3", "5", "10", "20", "50", "100"]); ax.minorticks_off(); ax.set_ylim(0); ax.set_xlabel("人数（横は対数の目もり）"); ax.set_title(t, fontsize=12); ax.legend(frameon=False, fontsize=9.5)
    axes[0].set_ylabel("真ん中の値の標準偏差（本当の数の%）"); axes[1].set_ylabel("真ん中の値が高く出る分（%）"); fig.suptitle("言い直すと、真ん中の値の2つの外れ方が逆へ動く", y=1.02); fig.tight_layout()
    save(fig, "a3497_swing_and_lean.png", src + "。20,000回から数えた。左右で縦の目もりが違う", y=-.03)

    # 図3：寄せる割合・見せる数・置き方
    fig, ax = plt.subplots(figsize=(9, 7)); rows = [dict(r, name=r["name"] + ("寄せる" if r["name"] != "10割" else "寄せる（平均と同じ数）")) for r in shares] + shown[1:4] + var[:3] + var[4:]
    y = np.arange(len(rows))[::-1]; m, e = err(rows, "move"); ax.barh(y, m, .6, color="white", edgecolor=INK, lw=1.2, xerr=e, error_kw=EB, label="外れの動き（言い直した後−前）")
    for i, r in zip(y, rows):
        v = r["move_mean"]; ax.text(r["move_high"] + .12 if v >= 0 else r["move_low"] - .12, i, pm(v) if v else "0（作りどおり）", va="center", ha="left" if v >= 0 else "right", fontsize=9.5)
    ax.axvline(0, color=INK, lw=1); ax.set_xlim(-8, 8); ax.set_yticks(y); ax.set_yticklabels([r["name"] + ("（主）" if r["name"] == "5割寄せる" else "") for r in rows]); ax.set_xlabel("外れの動き（ポイント）。左は減る、右は増える")
    for k in (5.5, 8.5):
        ax.axhline(len(rows) - 1 - k, color=GRAY, lw=.8, ls="--")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("20人でも、寄せる割合・見せる数・置き方で向きが変わる")
    save(fig, "a3497_other_settings.png", src + "。20人・20,000回の平均。散らばり1.0（%s）は枠に入らないので省いた" % pm(var[3]["move_mean"]), y=.03)
    print(json.dumps({k: out[k] for k in ("main", "remake")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
