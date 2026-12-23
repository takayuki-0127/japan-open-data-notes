"""3483 字の2割を言いかえた使い回しが50組あるとき、いちばん長い続きの字数の順に50組を挙げるのと、同じ8字の切れ端の数の順に50組を挙げるのとで、顔ぶれは何組違い、使い回しは何組ずつ入るのか？（似た文章探し）

共通の場で言いかえを2割にし、8字以上続いて同じになる組を、①いちばん長い続きの字数の順、②2本に共通する8字の切れ端の種類の数の順に並べる。
同点はでたらめな順（2つの並べ方で同じ順を使う）。上から50組の顔ぶれの違いと、入った使い回しの数を数える。
言いかえ1割・3割、上から30組、使い回し200組、1.5乗の続き方、決まり文句あり、作り直し5通りも数える。
"""
import json, time
import numpy as np
import sys
import matplotlib.pyplot as plt
from common import (make_habit, one_set, write_texts, pieces, same_places, longest, pair_no, mean_band, field_check, rounded, round_half_up, save,
                    FIELD_SEED, FIELD_EXPECTED, SETS, RES, DATA, BLUE, ORANGE, INK, GRAY)

NO = 3483
REMAKE = [347701, 347702, 347703, 347704, 347705]
RATES = (.2, .1, .05, .02, .01)


def r4(z):
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, (np.integer, np.bool_)) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def stamper(rep, habit, seed, size=16, rates=RATES):
    """記事3481 と同じ決まり文句（16字5種類を文章の20・10・5・2・1%に上書き。乱数の種は3481）"""
    def put(T):
        g = np.random.default_rng([3481, seed, rep]); W = write_texts(g, habit, len(rates), size)
        for w, q in zip(W, rates):
            who = np.flatnonzero(g.random(len(T)) < q); at = g.integers(0, T.shape[1] - size + 1, len(T))
            for i in who:
                T[i, at[i]:at[i] + size] = w
    return put


def go(sd, sets, ch=.2, pairs=50, habit=None, top=50, phrases=False):
    """集まりごとに：顔ぶれの違い、入った使い回し（字数の順・切れ端の数の順）、top 番目の字数・切れ端の数、それと同点の組の数、
    字数の同点を切れ端の数で決めたときの顔ぶれの変わり"""
    h = habit or make_habit(sd); o = []
    for r in range(sets):
        s = one_set(r, sd, h, change=ch, pairs=pairs, before=stamper(r, h, sd) if phrases else None); T = s["texts"]; n = len(T)
        t = pair_no(s["src"], s["dst"]); g = np.random.default_rng([NO, sd, r])
        p, m = longest(T); a, b, i, _ = same_places(T); c = pieces(T); q = a * n + b
        code = np.unique(c[a, i], return_inverse=True)[1]; w = code.max() + 1
        u = np.unique(q * w + code) // w; p2, k = np.unique(u, return_counts=True); assert (p == p2).all()
        tie = g.random(p.size)
        A = p[np.lexsort((tie, -m))[:top]]; B = p[np.lexsort((tie, -k))[:top]]; C = p[np.lexsort((tie, -k, -m))[:top]]
        cm, ck = np.sort(m)[::-1][top - 1], np.sort(k)[::-1][top - 1]
        o.append([top - np.isin(A, B).sum(), np.isin(A, t).sum(), np.isin(B, t).sum(), cm, ck, (m == cm).sum(), (k == ck).sum(), top - np.isin(C, A).sum()])
    return np.array(o, float)


def summary(o, top=50):
    return {"differ": mean_band(o[:, 0]), "made_by_length": mean_band(o[:, 1]), "made_by_pieces": mean_band(o[:, 2]),
            "made_pieces_minus_length": mean_band(o[:, 2] - o[:, 1]), "chance_by_length": float(top - o[:, 1].mean()), "chance_by_pieces": float(top - o[:, 2].mean()),
            "cut_length": float(o[:, 3].mean()), "cut_pieces": float(o[:, 4].mean()), "tied_at_cut_length": float(o[:, 5].mean()),
            "tied_at_cut_pieces": float(o[:, 6].mean()), "differ_tie_by_pieces": float(o[:, 7].mean())}


def main():
    t0 = time.time(); out = {}
    got = rounded(field_check()); out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    h = make_habit(FIELD_SEED)
    o = go(FIELD_SEED, SETS, habit=h); out["main"] = summary(o)
    with open(DATA / "per_set.csv", "w", encoding="utf-8") as f:
        f.write("set,differ,made_by_length,made_by_pieces,cut_length,cut_pieces\n")
        for r, v in enumerate(o):
            f.write("%d,%d,%d,%d,%d,%d\n" % (r, v[0], v[1], v[2], v[3], v[4]))
    cases = []
    for name, sets, top, kw in (("言いかえ1割", 100, 50, {"ch": .1}), ("言いかえ2割（主）", None, 50, {}), ("言いかえ3割", 100, 50, {"ch": .3}),
                                ("上から30組", 100, 30, {"top": 30}), ("使い回し200組・上から200組", 100, 200, {"pairs": 200, "top": 200}),
                                ("1.5乗の続き方", 60, 50, {"habit": make_habit(steep=1.5)}), ("決まり文句あり", 40, 50, {"phrases": True})):
        x = out["main"] if sets is None else summary(go(FIELD_SEED, sets, habit=kw.pop("habit", h), **kw), top)
        x = dict(x); x["name"] = name; x["sets"] = sets or SETS; x["top"] = top; cases.append(x)
    out["cases"] = cases
    write_csv(RES / "cases.csv", [{"name": x["name"], "sets": x["sets"], "top": x["top"], "differ": x["differ"][0], "differ_low": x["differ"][1], "differ_high": x["differ"][2],
                                   "made_by_length": x["made_by_length"][0], "made_by_pieces": x["made_by_pieces"][0],
                                   "made_pieces_minus_length": x["made_pieces_minus_length"][0], "diff_low": x["made_pieces_minus_length"][1],
                                   "diff_high": x["made_pieces_minus_length"][2]} for x in cases])
    rem = []
    for sd in REMAKE:
        x = summary(go(sd, 100)); x["seed"] = sd; rem.append(x)
    rg = lambda key: [min(x[key][0] for x in rem), max(x[key][0] for x in rem)]
    out["remake"] = {"each": rem, "differ": rg("differ"), "made_by_length": rg("made_by_length"), "made_by_pieces": rg("made_by_pieces"),
                     "made_pieces_minus_length": rg("made_pieces_minus_length")}
    write_csv(RES / "remake.csv", [{"seed": x["seed"], "differ": x["differ"][0], "made_by_length": x["made_by_length"][0], "made_by_pieces": x["made_by_pieces"][0],
                                    "made_pieces_minus_length": x["made_pieces_minus_length"][0]} for x in rem])
    with open(RES / "a3483_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    figures()
    print("sec", round(time.time() - t0, 1))


SRC = "作成者が置いた架空の文章（記事3483、乱数の種 3477。同点の順は 3483）"


def fmt(x, nd=2):
    """四捨五入して、3桁ごとの区切りを付け、末尾の0を除く"""
    s = "{:,.{}f}".format(round_half_up(x, nd), nd)
    return s.rstrip("0").rstrip(".") if "." in s else s


def figures():
    """図は results の json（丸めた値）から描く（図だけを描き直しても同じ図になるように）"""
    with open(RES / "a3483_main.json", encoding="utf-8") as f:
        out = json.load(f)
    m = out["main"]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for x, key, ck, hatch in ((0, "made_by_length", "chance_by_length", None), (1, "made_by_pieces", "chance_by_pieces", "//")):
        y = m[key][0]; z = m[ck]
        ax.bar(x, y, color=BLUE if hatch is None else "white", edgecolor=BLUE, hatch=hatch, width=.55)
        ax.bar(x, 50 - y, bottom=y, color=ORANGE if hatch is None else "white", edgecolor=ORANGE, hatch=hatch, width=.55)
        ax.text(x, y / 2, "使い回し\n%s組" % fmt(y, 3), ha="center", va="center", fontsize=10, color="white" if hatch is None else INK,
                bbox=None if hatch is None else dict(facecolor="white", edgecolor="none", pad=1))
        ax.text(x, y + (50 - y) / 2, "偶然 %s組" % fmt(z, 3), ha="center", va="center", fontsize=9, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xticks([0, 1], ["いちばん長い続きの\n字数の順", "同じ8字の切れ端の\n種類の数の順"]); ax.set_ylim(0, 50); ax.set_ylabel("上から50組の内わけ（組）")
    ax.set_title("上から50組に入る使い回し（主な場、言いかえ2割）", fontsize=12)
    save(fig, "a3483_top50.png", SRC + "。集まり200個の平均")

    cs = out["cases"]; names = [x["name"] for x in cs]; ys = np.arange(len(cs))[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    a = [100 * x["made_by_length"][0] / x["top"] for x in cs]; b = [100 * x["made_by_pieces"][0] / x["top"] for x in cs]
    ax.barh(ys + .18, a, height=.36, color=BLUE, label="いちばん長い続きの字数の順")
    ax.barh(ys - .18, b, height=.36, color="white", edgecolor=BLUE, hatch="//", label="同じ8字の切れ端の種類の数の順")
    for y, p, q, x in zip(ys, a, b, cs):
        ax.text(max(p, q) + 1.5, y, "顔ぶれの違い %s組" % fmt(x["differ"][0], 2), va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, names); ax.set_xlim(0, 128); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("上から並べた組のうち、使い回しの割合（%）")
    ax.legend(fontsize=9, frameon=False, loc="lower right"); ax.set_title("顔ぶれの違いは置き方で大きく動く（主な場から1か所ずつ変えた）", fontsize=12)
    save(fig, "a3483_by_setting.png", SRC + "。集まりは主200個、決まり文句あり40個、1.5乗60個、ほか100個の平均")

    rem = out["remake"]["each"]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for i, (key, hatch, lab) in enumerate((("made_by_length", None, "字数の順"), ("made_by_pieces", "//", "切れ端の数の順"))):
        v = [x[key][0] for x in rem]
        ax.scatter(np.full(len(v), i), v, s=46, color=BLUE if hatch is None else "white", edgecolor=BLUE, zorder=3, label="作り直し5通り（%s）" % lab)
        ax.plot([i - .25, i + .25], [m[key][0]] * 2, color=INK, lw=2)
        ax.text(i + .28, m[key][0], "主 %s組" % fmt(m[key][0], 3), va="center", fontsize=9, color=INK)
    ax.set_xticks([0, 1], ["いちばん長い続きの\n字数の順", "同じ8字の切れ端の\n種類の数の順"]); ax.set_xlim(-.6, 1.9)
    ax.set_ylabel("上から50組に入る使い回し（組）"); ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.set_title("続き方の決まりを作り直した5通りと主な場", fontsize=12)
    save(fig, "a3483_remake.png", "作成者が置いた架空の文章（記事3483、乱数の種 347701〜347705・3477。同点の順は 3483）。1通り100個、主200個の平均")


if __name__ == "__main__":
    figures() if "--figures" in sys.argv else main()
