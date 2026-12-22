"""3037 いちばんありそうな字の見込みが8割以上の所だけを補うと、欠けの何%が埋まり、当たる割合は何ポイント上がるか（欠け文字の補い）

両隣の字と手本の表から、50字それぞれの見込み（合計1）を出す。いちばん大きい見込みが線（主は0.8）以上の欠けだけを補い、残りは欠けたまま残す。
この場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, blank_runs, find_blanks, book_table, chances, per_set, rate_band, diff_band, rounded, round_half_up,
                    field_check, save, FIELD_EXPECTED, DATA, RES, BLUE, INK)

NO = 3037
SRC = "出典：作成者が置いた架空のデータ（記事3037）。"
REMAKE = (303301, 303302, 303303, 303304, 303305)      # 場を作り直すときの、続き方の種
LINES = (.5, .6, .7, .8, .9, .95)
MAIN = .8


def pct(b):
    """割合か差の［値, 幅の下, 幅の上］を100倍する（%・ポイント）"""
    return [100 * float(x) for x in b]


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値（場の種3033）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def low_high(v):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    return [min(v), max(v)]


def remade(j, sets=100):
    """場を作り直す：続き方の種 j、手本と資料の種は j×10＋記事の番号の下から決めた数"""
    return make_field(seed=j * 10 + NO - 3032, sets=sets, link_seed=j)


def guess(f, B, length=40000):
    """欠けごとの、いちばん大きい見込みと、当たったか"""
    w = chances(B, *book_table(f["book"], length))
    return w.max(1), w.argmax(1) == B["true"]


def cut(c, ok, B, n, line):
    """見込みが line 以上の所だけを補うときの値（幅は組を1つの単位にする）"""
    k = c >= line
    good, all_ = per_set(ok, B, n); z = per_set(k * 1., B, n)[0]; g = per_set(ok & k, B, n)[0]
    return {"line": line, "filled": pct(rate_band(z, all_)), "hit": pct(rate_band(g, z)), "hit_all": pct(rate_band(good, all_)), "up": pct(diff_band(g, z, good, all_)),
            "right_of_all": pct(rate_band(g, all_)), "wrong_of_all": pct(rate_band(z - g, all_)), "left_hit_if_filled": pct(rate_band(good - g, all_ - z)),
            "mean_chance": float(100 * c[k].mean())}


def steps(c, ok, B, n):
    """見込みを1割ごとの段に分けた、見込みの平均と本当の当たり"""
    r = []; q = np.minimum(np.floor(c * 10 + 1e-9).astype(int), 9)
    for d in range(10):
        k = q == d
        if k.sum() >= 100:
            r.append({"step": d / 10, "blanks": int(k.sum()), "share": float(100 * k.mean()), "chance": float(100 * c[k].mean()), **flat("hit", pct(rate_band(per_set(ok & k, B, n)[0], per_set(k * 1., B, n)[0])))})
    return r


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); n = len(f["doc"]); B = find_blanks(f["doc"], blank_runs(n))
    out["blanks"] = int(len(B["s"])); out["book"] = {}; out["steps"] = {}
    for L in (40000, 5000, 1000):
        c, ok = guess(f, B, L)
        out["book"][str(L)] = [cut(c, ok, B, n, x) for x in LINES]; out["steps"][str(L)] = steps(c, ok, B, n)
        if L == 40000:
            C, OK = c, ok
    out["main"] = next(r for r in out["book"]["40000"] if r["line"] == MAIN)
    # 線ちょうどの近く（見込み80%台の前半）だけの当たり
    k = (C >= .8) & (C < .85)
    out["just_above_line"] = {"blanks": int(k.sum()), "chance": float(100 * C[k].mean()), "hit": pct(rate_band(per_set(OK & k, B, n)[0], per_set(k * 1., B, n)[0]))}
    out["top_chance_quartiles"] = [float(100 * x) for x in np.quantile(C, [.25, .5, .75])]
    # 1か所だけの例（1組目の、はじめの6か所）
    out["example"] = [{"place": int(B["t"][q]), "left": int(B["a"][q]), "right": int(B["b"][q]), "chance": float(100 * C[q]), "right_guess": bool(OK[q])} for q in range(6)]
    out["strength"] = []
    for sd in (1.5, 3.5):
        g = make_field(seed=NO, sets=100, sd=sd); b = find_blanks(g["doc"], blank_runs(100)); out["strength"].append({"sd": sd, **cut(*guess(g, b), b, 100, MAIN)})
    out["remake"] = []
    for j in REMAKE:
        g = remade(j); b = find_blanks(g["doc"], blank_runs(100)); out["remake"].append({"link_seed": j, **cut(*guess(g, b), b, 100, MAIN)})
    out["remake_range"] = {k: low_high([r[k][0] for r in out["remake"]]) for k in ("filled", "hit", "hit_all", "up", "right_of_all", "left_hit_if_filled")}
    (RES / "a3037_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_line.csv", [{"book": int(L), "line": r["line"], **{k: v for m in ("filled", "hit", "up", "right_of_all", "left_hit_if_filled") for k, v in flat(m, r[m]).items()}, "mean_chance": r["mean_chance"]} for L, rs in out["book"].items() for r in rs])
    write_csv(DATA / "by_step.csv", [{"book": int(L), **r} for L, rs in out["steps"].items() for r in rs])

    # ---- 図1：欠け100か所のゆくえ ----
    m = out["main"]; fig, ax = plt.subplots(figsize=(8.6, 3.6))
    rows = [("全部を補う", m["hit_all"][0], 100 - m["hit_all"][0], 0), ("8割以上だけ補う", m["right_of_all"][0], m["wrong_of_all"][0], 100 - m["filled"][0])]
    for i, (_, a, b, c) in enumerate(rows):
        y = 1 - i; lab = i == 1
        ax.barh(y, a, height=.5, color=BLUE, edgecolor=BLUE, label="補って当たり" if lab else None)
        ax.barh(y, b, left=a, height=.5, color="white", edgecolor=BLUE, hatch="///", label="補って外れ" if lab else None)
        ax.barh(y, c, left=a + b, height=.5, color="white", edgecolor=INK, label="欠けたまま残す" if lab else None)
        ax.text(a / 2, y, num(a) + "%", ha="center", va="center", color="white", fontsize=11)
        ax.text(a + b / 2, y + .31, num(b) + "%", ha="center", fontsize=10)
        if c:
            ax.text(a + b + c / 2, y, num(c) + "%", ha="center", va="center", fontsize=11)
    ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-.45, 1.55); ax.set_xlim(0, 100.4); ax.set_xlabel("欠け全体に占める割合（%）")
    ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.2)); ax.set_title("外れは大きく減り、正しく埋まる所も半分ほどに減る")
    save(fig, "a3037_where_blanks_go.png", SRC + "手本40,000字、両隣から補う、欠け10万か所", y=-.17)

    # ---- 図2：線を動かす ----
    R = out["book"]["40000"]; fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(len(R) + 1)
    h = [m["hit_all"][0]] + [r["hit"][0] for r in R]; z = [100.] + [r["filled"][0] for r in R]
    ax.plot(x, h, color=BLUE, marker="o", label="補った字の当たる割合"); ax.plot(x, z, color=BLUE, marker="s", mfc="white", ls="--", label="埋まる欠けの割合")
    for i in range(len(x)):
        dx = .24 if i == 4 else 0
        ax.text(i + dx, h[i] + (-7 if i in (0, 4) else 3), num(h[i], 1), ha="center", fontsize=9.5); ax.text(i + dx, z[i] + (3 if i in (0, 4) else -7), num(z[i], 1), ha="center", fontsize=9.5)
    ax.axvline(4, color=INK, ls=":", lw=1.2, label="主な線（8割）")
    ax.set_xticks(x); ax.set_xticklabels(["線なし\n（全部補う）"] + [f"{round(100 * r['line'])}%" for r in R]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("補う線（いちばんありそうな字の見込みがこの値以上）"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax.set_title("線を上げるほど当たりは上がり、埋まる所は減る")
    save(fig, "a3037_by_line.png", SRC + "手本40,000字。95%の幅は、どの点も印の大きさより狭い", y=-.05)

    # ---- 図3：見込みと本当の当たり ----
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot([0, 100], [0, 100], color=INK, ls=":", lw=1.2, label="見込みと当たりが同じ")
    for L, ls, mf, mk, nm in ((40000, "-", BLUE, "o", "手本40,000字"), (1000, "--", "white", "s", "手本1,000字")):
        S = out["steps"][str(L)]; X = [r["chance"] for r in S]
        ax.plot(X, [r["hit"] for r in S], color=BLUE, ls=ls, marker=mk, mfc=mf, label=nm)
        for r in S:
            ax.plot([r["chance"]] * 2, [r["hit_lo"], r["hit_hi"]], color=INK, lw=1)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xlabel("いちばんありそうな字の見込み（段ごとの平均、%）"); ax.set_ylabel("本当に当たった割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("手本が短いと、低い段で見込みが高めに出る")
    save(fig, "a3037_chance_vs_hit.png", SRC + "見込みを1割ごとの段に分けた。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
