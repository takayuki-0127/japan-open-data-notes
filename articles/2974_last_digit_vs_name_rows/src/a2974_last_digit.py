"""2974 受付番号の下1桁で分けたときの、いちばん多い窓口の偏り。頭の音の行で分けたときと比べる（受付の窓口）"""
import json, time
from common import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

NO = 2974
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2973）"
REMADE = (297401, 297402, 297403)         # 場を作り直す確かめの種


def R(x, nd=4):
    """四捨五入。計算の細かいずれで5の手前に落ちないよう、先に小数9桁にそろえる"""
    return round_half_up(round(float(x), 9), nd)


def band(t):
    return [R(z) for z in t]


def mb(v):
    """1,000回の平均と幅"""
    return band(mean_band(v))


def swing(v):
    """1回の催しの10%点と90%点"""
    return [R(q_inv(v, .1)), R(q_inv(v, .9))]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


ratio = lambda x, y: x / y


def times(c, n):
    """いちばん多い窓口の人数÷1窓口あたりの平均（回ごと）"""
    return c.max(1) * 10 / n


def digits_of(g, roster, people):
    """名簿 roster 人（受付番号は0から続き番号）から people 人がでたらめに来たときの、下1桁ごとの人数"""
    return np.stack([np.bincount(g.permutation(roster)[:people] % 10, minlength=10) for _ in range(RUNS)])


def item(name, v, **k):
    m = mb(v); s = swing(v); return {"name": name, **k, "times": m[0], "lo": m[1], "hi": m[2], "q10": s[0], "q90": s[1]}


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); dg = F["num"] % 10; cd, cr = window_counts(dg, 10), window_counts(F["row"], 10); d, a = times(cd, PEOPLE), times(cr, PEOPLE)
    out["main"] = {"digit_times": mb(d), "digit_swing": swing(d), "digit_people": mb(cd.max(1)), "digit_least_times": mb(cd.min(1) / 200), "digit_least_people": mb(cd.min(1)), "row_times": mb(a), "row_people": mb(cr.max(1)), "row_over_digit": band(boot_band(ratio, a, d)),
                   "row_excess_over_digit_excess": band(boot_band(lambda x, y: (x - 1) / (y - 1), a, d)), "digit_smaller_pct": R(100 * (d < a).mean()), "average_people": 200, "digit_max_of_runs": R(d.max()), "row_min_of_runs": R(a.min())}
    # 窓口を人数の多い順に並べた平均
    sd, sr = -np.sort(-cd, 1), -np.sort(-cr, 1); O = [{"rank": i + 1, "digit_people": mb(sd[:, i])[0], "row_people": mb(sr[:, i])[0], "run1_digit_people": int(cd[0, i]), "run1_row_people": int(cr[0, i])} for i in range(10)]
    write_csv(RES / "by_rank.csv", O); out["by_rank"] = O
    # 名簿の人数を変える（来る人は2,000人のまま）
    N = []
    for q in (2000, 2100, 2500, 4000, 20000):
        v = d if q == 2500 else times(digits_of(np.random.default_rng([2974, 4, q]), q, 2000), 2000); N.append(item(f"名簿{q}人", v, roster=q, come_pct=R(200000 / q)))
    write_csv(RES / "by_roster.csv", N); out["by_roster"] = N
    # 来る人の数を変える（来る割合は8割のまま）
    P = []
    for n in (200, 500, 2000, 10000):
        x = d if n == 2000 else times(digits_of(np.random.default_rng([2974, 5, n]), n * 5 // 4, n), n); y = a if n == 2000 else times(np.random.default_rng([2974, 6, n]).multinomial(n, SHARES, RUNS), n)
        P.append({"people": n, **{f"digit_{k}": z for k, z in zip(("times", "lo", "hi"), mb(x))}, **{f"row_{k}": z for k, z in zip(("times", "lo", "hi"), mb(y))}})
    write_csv(RES / "by_people.csv", P); out["by_people"] = P
    # 番号の下1桁が0に寄る人がまざる
    Z = [item("0割", d, zero_pct=0, formula_times=1.0)]
    for q in (.1, .3):
        v = times(window_counts(np.where(np.random.default_rng([2974, 7, int(q * 10)]).random((RUNS, PEOPLE)) < q, 0, dg), 10), PEOPLE); Z.append(item(f"{int(q * 10)}割", v, zero_pct=int(q * 100), formula_times=R(1 + 9 * q)))
    write_csv(RES / "zero_ending.csv", Z); out["zero_ending"] = Z; out["zero_pct_where_formula_reaches_1p7"] = R(100 * .7 / 9)
    rem = []
    for s in REMADE:
        G = make_field(s); x, y = times(window_counts(G["num"] % 10, 10), PEOPLE), times(window_counts(G["row"], 10), PEOPLE); rem.append({"seed": s, "digit_times": mb(x)[0], "row_times": mb(y)[0], "row_over_digit": R(y.mean() / x.mean())})
    write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem
    write_csv(DATA / "first_runs.csv", [{"run": i + 1, "digit_busiest": int(cd[i].max()), "digit_least": int(cd[i].min()), "row_busiest": int(cr[i].max()), "row_least": int(cr[i].min())} for i in range(100)])
    dump(out)

    # 図1：多い順に並べた窓口の人数
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, gridspec_kw={"wspace": .07}); x = np.arange(10)
    for ax, k, col, t, m in ((axes[0], "row_people", BLUE, "頭の音の行で分ける", out["main"]["row_times"][0]), (axes[1], "digit_people", GREEN, "下1桁で分ける", out["main"]["digit_times"][0])):
        y = [z[k] for z in O]; ax.bar(x, y, color=col, width=.68); ax.axhline(200, color=GRAY, lw=1.5)
        for i in x: ax.text(i, (y[i] if y[i] > 225 else min(y[i], 200)) - 8, f"{R(y[i], 0):.0f}", ha="center", va="top", color="white", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels(range(1, 11)); ax.set_xlabel("その催しで人数が何番目に多い窓口か"); ax.set_title(f"{t}：いちばん多い窓口は{R(m, 2):.2f}倍", fontsize=11.5); ax.set_ylim(0, 385)
    axes[0].set_ylabel("人数（人）"); fig.legend(handles=[Patch(color=BLUE, label="頭の音"), Patch(color=GREEN, label="下1桁"), Line2D([], [], color=GRAY, lw=1.5, label="1窓口あたりの平均200人")], frameon=False, fontsize=9.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, .96))
    save(fig, f"a{NO}_people_by_rank.png", SRC + "。1,000回の平均", y=-.03)

    # 図2：来る割合
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); xx = list(range(len(N))); yy = [z["times"] for z in N]; ax.axhline(1, color=INK, ls=":", lw=1.3); ax.plot(xx, yy, "-o", color=GREEN, ms=6)
    ax.errorbar(xx, yy, yerr=[[z["times"] - z["lo"] for z in N], [z["hi"] - z["times"] for z in N]], fmt="none", ecolor=INK, lw=1, zorder=5)
    for p, q, z in zip(xx, yy, N): ax.text(p - .06, q + .005, f"{q:.4f}倍", ha="right" if p else "center", fontsize=9.5)
    ax.set_xlim(-.4, 4.3); ax.set_ylim(.99, 1.14); ax.set_xticks(xx); ax.set_xticklabels(["100%\n2,000人", "95.2%\n2,100人", "80%（主な場）\n2,500人", "50%\n4,000人", "10%\n2万人"]); ax.set_xlabel("名簿の人のうち来る割合と、名簿の人数（どれも来る人は2,000人）"); ax.set_ylabel("いちばん多い窓口の人数÷平均（倍）")
    ax.legend(handles=[Line2D([], [], color=GREEN, marker="o", label="下1桁で分ける"), Line2D([], [], color=INK, ls=":", lw=1.3, label="1倍（全員が来ればちょうど1倍）")], frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("下1桁の偏りは、来ない人が抜けた分だけ出る")
    save(fig, f"a{NO}_come_share.png", SRC.replace("2973）", "2973・2974）") + "。縦の軸は0から始まっていない。横の間隔は割合に比例しない", y=-.05)

    # 図3：番号の付け方
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); m = out["main"]; bars = [("下1桁\n（続き番号）", m["digit_times"], GREEN, ""), ("頭の音", m["row_times"], BLUE, "")] + [(f"下1桁\n（0に寄る人が{z['name']}）", [z["times"], z["lo"], z["hi"]], PURPLE, "//") for z in Z[1:]]
    for i, (n, v, col, h) in enumerate(bars): ax.bar(i, v[0], color=col, hatch=h, ec="white", width=.6); ax.errorbar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, lw=1); ax.text(i, v[0] + .06, f"{R(v[0], 2):.2f}倍", ha="center", fontsize=10.5)
    ax.axhline(1, color=INK, ls=":", lw=1.3); ax.set_xticks(range(4)); ax.set_xticklabels([z[0] for z in bars]); ax.set_ylim(0, 4.3); ax.set_ylabel("いちばん多い窓口の人数÷平均（倍）")
    ax.legend(handles=[Patch(color=GREEN, label="下1桁"), Patch(color=BLUE, label="頭の音"), Patch(fc=PURPLE, hatch="//", ec="white", label="下1桁（番号の付け方を変えた）"), Line2D([], [], color=INK, ls=":", lw=1.3, label="1倍")], frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("番号の下1桁が0に寄る人がまざると、下1桁の方が偏る")
    save(fig, f"a{NO}_zero_ending.png", SRC.replace("2973）", "2973・2974）") + "。1,000回の平均")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
