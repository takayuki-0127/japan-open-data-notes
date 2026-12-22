"""2973 頭の音の行で10の窓口に分けたとき、いちばん多い窓口の人数は平均の何倍か（受付の窓口）"""
import json, time
from common import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

NO = 2973
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2973）"
REMADE = (297301, 297302, 297303)         # 場を作り直す確かめの種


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


def random_shares(g, spread):
    """割合の置き直し：10の行の重みを、平均1・標準偏差 spread の右に少し長い形で引いて、合計1に直す"""
    w = g.standard_gamma(1 / spread ** 2, 10); return w / w.sum()


def times(c, n):
    """いちばん多い窓口の人数÷1窓口あたりの平均（回ごと）"""
    return c.max(1) * 10 / n


def item(kind, name, people, formula, v):
    m = mb(v); s = swing(v)
    return {"kind": kind, "name": name, "people": people, "formula_times": R(formula), "counted_times": m[0], "lo": m[1], "hi": m[2], "over_formula": R(m[0] - formula), "q10": s[0], "q90": s[1]}


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); c = window_counts(F["row"], 10); r = times(c, PEOPLE); top = c.argmax(1); avg = PEOPLE / 10
    out["main"] = {"formula_times": R(SHARES.max() * 10), "counted_times": mb(r), "swing": swing(r), "people_in_busiest": mb(c.max(1)), "average_people": avg,
                   "row4_times": mb(c[:, 3] / avg), "row4_people": mb(c[:, 3]), "row4_is_busiest_pct": R(100 * (top == 3).mean()), "other_is_busiest_pct": R(100 * (top != 3).mean()), "row7_is_busiest_pct": R(100 * (top == 6).mean()),
                   "least_formula_times": R(SHARES.min() * 10), "least_times": mb(c.min(1) / avg), "most_over_least": mb(c.max(1) / c.min(1)), "most_over_least_formula": R(SHARES.max() / SHARES.min())}
    rows = [{"row": i + 1, "share_pct": R(100 * SHARES[i]), "formula_people": R(PEOPLE * SHARES[i]), "formula_times": R(10 * SHARES[i]), "counted_people": mb(c[:, i])[0], "lo": mb(c[:, i])[1], "hi": mb(c[:, i])[2], "run1_people": int(c[0, i]), "busiest_pct": R(100 * (top == i).mean())} for i in range(10)]
    write_csv(RES / "by_row.csv", rows); out["by_row"] = rows
    # 来る人の数を変える：置いた割合のとき（種の並びの4）と、行の割合が全部同じとき（同じく5）
    P = []
    for n in (200, 500, 2000, 10000):
        v = r if n == 2000 else times(np.random.default_rng([2973, 4, n]).multinomial(n, SHARES, RUNS), n); P.append(item("置いた割合", f"{n:,}人".replace(",", ""), n, 1.7, v))
    for n in (200, 500, 2000, 10000):
        P.append(item("割合が全部同じ", f"{n}人", n, 1.0, times(np.random.default_rng([2973, 5, n]).multinomial(n, np.full(10, .1), RUNS), n)))
    write_csv(RES / "by_people.csv", P); out["by_people"] = P
    # 割合の偏りを縮める・広げる
    V = []
    for a in (.5, 1.4):
        q = .1 + a * (SHARES - .1); V.append(item("偏りを変える", f"{a}倍", 2000, q.max() * 10, times(np.random.default_rng([2973, 6, round(a * 10)]).multinomial(2000, q, RUNS), 2000)))
    out["share_spread_placed"] = R(SHARES.std() / .1); keep = {}
    for s in (.25, .44, .6):
        g = np.random.default_rng([2973, 7, int(s * 100)]); fm, v = np.empty(RUNS), np.empty(RUNS)
        for i in range(RUNS):
            q = random_shares(g, s); fm[i] = q.max() * 10; v[i] = g.multinomial(2000, q).max() / 200
        keep[s] = (fm, v); V.append({**item("名簿を置き直す", f"散らばり{s}", 2000, fm.mean(), v), "formula_q10": swing(fm)[0], "formula_q90": swing(fm)[1], "corr": R(np.corrcoef(fm, v)[0, 1])})
    for x in V[:2]: x.update(formula_q10=None, formula_q90=None, corr=None)
    write_csv(RES / "variants.csv", V); out["variants"] = V
    rem = [{"seed": sd, "counted_times": mb(x)[0], "lo": mb(x)[1], "hi": mb(x)[2]} for sd in REMADE for x in [times(window_counts(make_field(sd)["row"], 10), PEOPLE)]]; write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem
    write_csv(DATA / "roster_redraw.csv", [{"roster": i + 1, "formula_times": R(a), "counted_times": R(b)} for i, (a, b) in enumerate(zip(*keep[.44]))])
    dump(out)

    # 図1：窓口ごとの人数
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = np.arange(10); y = [z["counted_people"] for z in rows]
    ax.bar(x, y, color=[BLUE if i == 3 else LIGHT for i in x], width=.66)
    ax.errorbar(x, y, yerr=[[z["counted_people"] - z["lo"] for z in rows], [z["hi"] - z["counted_people"] for z in rows]], fmt="none", ecolor=INK, lw=1)
    ax.plot(x, [z["formula_people"] for z in rows], "D", color=GRAY, ms=5, mec="white", mew=.6); ax.axhline(avg, color=GRAY, lw=1.4)
    for i, z in enumerate(rows): ax.text(i, y[i] + 9, f"{R(y[i], 0):.0f}人\n{R(z['formula_times'], 1):.1f}倍", ha="center", va="bottom", fontsize=9, bbox=dict(fc="white", ec="none", pad=.8), zorder=4)
    ax.set_xticks(x); ax.set_xticklabels([f"行{i + 1}" for i in x]); ax.set_ylim(0, 440); ax.set_ylabel("その窓口に来た人（人）"); ax.set_title("行ごとに窓口を1つ置くと、行4の窓口に平均の1.7倍が来る")
    ax.legend(handles=[Patch(color=BLUE, label="いちばん多い窓口"), Patch(color=LIGHT, label="ほかの窓口"), Line2D([], [], color=GRAY, marker="D", ls="", label="名簿の割合×2,000人（式）"), Line2D([], [], color=GRAY, lw=1.4, label="1窓口あたりの平均200人")], frameon=False, fontsize=9, ncol=2, loc="upper right")
    save(fig, f"a{NO}_people_by_window.png", SRC + "。棒は1,000回の平均、棒の先の細い線は平均の幅。倍率は名簿の割合で出した値", y=-.03)

    # 図2：来る人を増やす
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for kind, col, mk, ls in (("置いた割合", BLUE, "o", "-"), ("割合が全部同じ", PURPLE, "s", "--")):
        p = [z for z in P if z["kind"] == kind]; xx = [z["people"] for z in p]; yy = [z["counted_times"] for z in p]
        ax.axhline(p[0]["formula_times"], color=GRAY if kind == "置いた割合" else INK, lw=1.3, ls="-" if kind == "置いた割合" else ":"); ax.plot(xx, yy, ls, marker=mk, color=col, ms=6)
        ax.errorbar(xx, yy, yerr=[[z["counted_times"] - z["lo"] for z in p], [z["hi"] - z["counted_times"] for z in p]], fmt="none", ecolor=INK, lw=1, zorder=5)
        for a, b in zip(xx, yy): ax.text(a, b + .035, f"{R(b, 2):.2f}倍", ha="center", fontsize=9.5)
    ax.set_xscale("log"); ax.set_xticks([200, 500, 2000, 10000]); ax.set_xticklabels(["200人", "500人", "2,000人", "1万人"]); ax.minorticks_off(); ax.set_xlim(150, 13500); ax.set_ylim(.9, 2.15); ax.set_xlabel("来る人の数（目盛りは等しい比）"); ax.set_ylabel("いちばん多い窓口の人数÷平均（倍）")
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="置いた割合（いちばん多い行が17%）"), Line2D([], [], color=PURPLE, marker="s", ls="--", label="行の割合が全部同じ（10%ずつ）"), Line2D([], [], color=GRAY, lw=1.3, label="割合だけで決まる値（1.7倍）"), Line2D([], [], color=INK, ls=":", lw=1.3, label="1倍")], frameon=False, fontsize=9, ncol=2, loc="upper right")
    ax.set_title("人が増えると、たまたまの分は小さくなり、割合の分は残る")
    save(fig, f"a{NO}_more_people.png", SRC + "。1,000回の平均。縦の軸は0からではない")

    # 図3：名簿を置き直す
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); v = keep[.44][1]; b = np.arange(1, 3.75, .1); n, _, bars = ax.hist(v, bins=b, color=PURPLE, hatch="//", ec="white", lw=.6)
    assert n.sum() == RUNS
    ax.axvline(1.7, color=GRAY, lw=2); ax.set_xlim(1, 3.7); ax.set_ylim(0, n.max() * 1.18); ax.set_xlabel("いちばん多い窓口の人数÷平均（倍）"); ax.set_ylabel("名簿の数（1,000通りのうち）")
    ax.legend(handles=[Patch(fc=PURPLE, hatch="//", ec="white", label="割合を引き直した名簿（1,000通り）"), Line2D([], [], color=GRAY, lw=2, label="主な場の名簿（式の値1.7倍）")], frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("行の割合を置き直すと、倍率は名簿ごとに大きく違う")
    save(fig, f"a{NO}_roster_redraw.png", SRC + "。割合の散らばりは主な場と同じくらい（標準偏差÷平均0.44）")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
