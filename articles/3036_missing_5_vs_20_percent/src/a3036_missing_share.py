"""3036 欠けの割合が5%から20%に増えると、補った字の当たる割合は何ポイント下がるか（欠け文字の補い）

資料の字を1字ずつでたらめに欠けさせ、1字だけの欠けと、隣も欠けた続きの欠けに分けて当たりを数える。
欠けの乱数は共通の場のもの（記事の種）を使う。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, book_table, blank_random, find_blanks, chances, hit, per_set, rate_band, diff_band, times_band, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, DATA, RES, BLUE, INK)

NO = 3036
SRC = "出典：作成者が置いた架空のデータ（記事3036）。"
SHARES = (.01, .05, .1, .2, .3, .4)
REMAKE = (303301, 303302, 303303, 303304, 303305)      # 場を作り直すときの、続き方の種


def pct(b):
    """割合か差の［値, 幅の下, 幅の上］を100倍する（%・ポイント）"""
    return [100 * float(x) for x in b]


def share(a, b):
    return pct(rate_band(a, b))


def gap(x, y):
    """（当たり, 欠けの数）2つの差。同じ組どうしを対にする（ポイント）"""
    return pct(diff_band(*x, *y))


def times(x, y):
    """（当たり, 欠けの数）2つの割合の比。同じ組どうしを対にする"""
    return [float(v) for v in times_band(*x, *y)]


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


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


def other_fields():
    """確かめの場：つながりの強さ1.5・3.5と、場の作り直し。どれも100組"""
    for sd in (1.5, 3.5):
        yield "sd", sd, NO, make_field(seed=NO, sets=100, sd=sd)
    for j in REMAKE:
        s = j * 10 + NO - 3032
        yield "remake", j, s, make_field(seed=s, sets=100, link_seed=j)


def spread(rows, key):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    v = [r[key] for r in rows if r["kind"] == "remake"]
    return [min(v), max(v)]


def measure(X, t, q, seed):
    """欠けの割合 q で欠けさせて補う。欠けごとの当たりと、続く字数"""
    B = find_blanks(X, blank_random(len(X), q, seed)); return B, chances(B, *t).argmax(1) == B["true"]


def split(B, ok, n):
    """（全部）（1字だけの欠け）（続いた欠け）の、組ごとの当たりと数"""
    al = B["run"] == 1; w = lambda k: (per_set(ok & k, B, n)[0], per_set(k * 1., B, n)[0])
    return per_set(ok, B, n), w(al), w(~al)


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); X = f["doc"]; n = len(X); t = book_table(f["book"])
    out["by_share"], runs, H, W = [], [], {}, {}
    for q in SHARES:
        B, ok = measure(X, t, q, NO); al, one, more = split(B, ok, n); H[q] = al, one, more
        out["by_share"].append({"share": q, "blanks": int(len(ok)), "hit": share(*al), "lone_pct": share(one[1], al[1]), "lone_formula_pct": 100 * (1 - q) ** 2, "hit_lone": share(*one), "hit_more": share(*more), "longest": int(B["run"].max()),
                                "mean_blanks_per_set": float(al[1].mean())})
        W[q] = np.bincount(B["run"], minlength=60), np.bincount(B["run"], weights=ok, minlength=60)
        for r in range(1, 7):
            k = B["run"] == r
            if k.any():
                runs.append({"share": q, "run": r, "blanks": int(k.sum()), "pct_of_blanks": float(100 * k.mean()), "pct_formula": 100 * r * q ** (r - 1) * (1 - q) ** 2, "hit": float(100 * ok[k].mean())})
        del B
    out["by_run"] = runs
    out["main"] = {"diff": gap(H[.05][0], H[.2][0]), "diff_lone": gap(H[.05][1], H[.2][1]), "diff_more": gap(H[.05][2], H[.2][2]), "sets_down": int((H[.05][0][0] / H[.05][0][1] > H[.2][0][0] / H[.2][0][1]).sum())}
    # 下がった分を、続く字数の混ざり方が変わった分と、同じ続く字数での当たりの違いの分に分ける
    (c5, h5), (c2, h2) = W[.05], W[.2]; w5, w2 = c5 / c5.sum(), c2 / c2.sum(); a5, a2 = (np.divide(h, c, out=np.zeros(60), where=c > 0) for h, c in ((h5, c5), (h2, c2)))
    out["parts"] = {"mix": float(100 * ((w5 - w2) * a2).sum()), "same_run": float(100 * (w5 * (a5 - a2)).sum())}
    # 手本が短いとき
    out["books"] = []
    for L in (1000, 5000):
        ts = book_table(f["book"], L); g = [split(*measure(X, ts, q, NO), n) for q in (.05, .2)]
        out["books"].append({"length": L, "hit5": share(*g[0][0]), "hit20": share(*g[1][0]), "diff": gap(g[0][0], g[1][0]), "diff_lone": gap(g[0][1], g[1][1])})
    write_csv(DATA / "by_set.csv", [{"set": i + 1, **{f"{nm}_{int(round(100 * q))}pct": int(H[q][0][j][i]) for q in (.05, .2) for j, nm in ((1, "blanks"), (0, "right"))}} for i in range(n)])
    del f, X
    out["other_fields"] = []
    for kind, v, seed, y in other_fields():
        tb = book_table(y["book"]); g = [split(*measure(y["doc"], tb, q, seed), 100) for q in (.05, .2)]
        out["other_fields"].append({"kind": kind, "value": v, "seed": seed, "hit5": share(*g[0][0])[0], "hit20": share(*g[1][0])[0], **flat("diff", gap(g[0][0], g[1][0])), "lone5": share(*g[0][1])[0], "lone20": share(*g[1][1])[0], "more5": share(*g[0][2])[0], "more20": share(*g[1][2])[0]})
        del y
    out["remake_range"] = {k: spread(out["other_fields"], k) for k in ("hit5", "hit20", "diff")}
    (RES / "a3036_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_share.csv", [{"share": r["share"], "blanks": r["blanks"], **flat("hit", r["hit"]), **flat("lone_pct", r["lone_pct"]), "lone_formula_pct": r["lone_formula_pct"], **flat("hit_lone", r["hit_lone"]), **flat("hit_more", r["hit_more"])} for r in out["by_share"]])
    write_csv(RES / "by_run.csv", runs); write_csv(RES / "other_fields.csv", out["other_fields"])

    S = out["by_share"]; x = [100 * r["share"] for r in S]
    # ---- 図1：欠けの割合と当たり ----
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for k, ls, mk, mf, nm in (("hit_lone", ":", "^", "white", "1字だけの欠け"), ("hit", "-", "o", BLUE, "欠け全部"), ("hit_more", "--", "s", "white", "隣も欠けた、続いた欠け")):
        ax.plot(x, [r[k][0] for r in S], color=BLUE, ls=ls, marker=mk, mfc=mf, label=nm)
        for u, r in zip(x, S):
            ax.plot([u, u], r[k][1:], color=INK, lw=1)
    for r in S:
        ax.text(100 * r["share"] + .5, r["hit"][0] - 5, num(r["hit"][0], 1), fontsize=9.5, ha="center")
    ax.set_xticks(x); ax.set_xticklabels([f"{round(u)}%" for u in x]); ax.set_xlim(-1, 42); ax.set_ylim(0, 100); ax.set_xlabel("欠けの割合"); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("1字だけの欠けの当たりはほぼ同じで、全体の当たりが下がる")
    save(fig, "a3036_hit_by_share.png", SRC + "両隣から補う。細い縦線は、200組から出した95%の幅")

    # ---- 図2：欠けの中身 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, r in enumerate(S):
        v = r["lone_pct"][0]
        ax.bar(i, v, color=BLUE, edgecolor=BLUE, width=.62, label="1字だけの欠け" if i == 0 else None); ax.bar(i, 100 - v, bottom=v, color="white", edgecolor=BLUE, hatch="//", width=.62, label="続いた欠け" if i == 0 else None)
        ax.plot([i - .4, i + .4], [r["lone_formula_pct"]] * 2, color=INK, ls=":", lw=1.6, label="式の値" if i == 0 else None)
        ax.text(i, v - 7, num(v, 1), ha="center", fontsize=10, color="white")
    ax.set_xticks(range(len(S))); ax.set_xticklabels([f"{round(u)}%" for u in x]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("欠けの割合"); ax.set_ylabel("欠けた字のうち（%）"); ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center")
    ax.set_title("欠けが増えると、1字だけの欠けの割合が減る（式どおり）")
    save(fig, "a3036_lone_share.png", SRC + "式の値は（1−欠けの割合）の2乗")

    # ---- 図3：続く字数ごとの当たり ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for q, ls, mk, mf, ms in ((.05, "--", "s", "white", 11), (.2, ":", "^", "white", 8), (.4, "-", "o", BLUE, 4)):
        g = [r for r in runs if r["share"] == q and r["blanks"] >= 300]; ax.plot([r["run"] for r in g], [r["hit"] for r in g], color=BLUE, ls=ls, marker=mk, mfc=mf, ms=ms, label=f"欠けの割合{round(100 * q)}%")
        if q == .4:
            for r in g:
                ax.text(r["run"] + .08, r["hit"] + 3, num(r["hit"], 1), fontsize=9.5)
    ax.set_xticks(range(1, 7)); ax.set_xlim(.7, 6.5); ax.set_ylim(0, 80); ax.set_xlabel("続けて欠けた字数"); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("続く字数が同じなら、欠けの割合が違っても当たりは近い")
    save(fig, "a3036_hit_by_run.png", SRC + "欠けが300字以上ある字数だけ。数字は欠けの割合40%の値")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
