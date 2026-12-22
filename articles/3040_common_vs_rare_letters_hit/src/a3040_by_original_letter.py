"""3040 もとの字がよく出る5字だった欠けと、めったに出ない25字だった欠けとで、補って当たる割合は何倍違うか（欠け文字の補い）

欠けを、消す前の字（字0〜4、字5〜24、字25〜49）で3つに分け、組ごとに当たりを数える。補った字の方で分けた値も並べる。
この場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, blank_runs, find_blanks, book_table, chances, per_set, rate_band, diff_band, times_band, rounded, round_half_up,
                    field_check, save, FIELD_EXPECTED, KINDS, TOP, RARE, DATA, RES, BLUE, ORANGE, INK)

NO = 3040
SRC = "出典：作成者が置いた架空のデータ（記事3040）。"
REMAKE = (303301, 303302, 303303, 303304, 303305)      # 場を作り直すときの、続き方の種
PARTS = {"top": lambda x: x < TOP, "mid": lambda x: (x >= TOP) & (x < RARE), "rare": lambda x: x >= RARE}      # よく出る5字・真ん中の20字・めったに出ない25字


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


def split(by, ok, B, n):
    """by（もとの字か、補った字）で欠けを3つに分けた、当たる割合"""
    c = {k: (per_set(ok & fn(by), B, n)[0], per_set(fn(by) * 1., B, n)[0]) for k, fn in PARTS.items()}
    r = {k: pct(rate_band(*v)) for k, v in c.items()}
    r["share"] = {k: float(100 * v[1].sum() / len(ok)) for k, v in c.items()}
    r["times"] = [float(v) for v in times_band(*c["top"], *c["rare"])]; r["diff"] = pct(diff_band(*c["top"], *c["rare"]))
    return r


def look(f, B, length=40000, how="both"):
    """補って、もとの字で分けた値と、補った字で分けた値"""
    n = len(f["doc"]); g = chances(B, *book_table(f["book"], length), how).argmax(1); ok = g == B["true"]
    return {"hit_all": pct(rate_band(*per_set(ok, B, n))), "by_true": split(B["true"], ok, B, n), "by_filled": split(g, ok, B, n)}, g, ok


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); n = len(f["doc"]); B = find_blanks(f["doc"], blank_runs(n)); out["blanks"] = int(len(B["s"]))
    out["main"], g, ok = look(f, B)
    out["book"] = {str(L): look(f, B, L)[0] for L in (5000, 1000)}; out["book"]["40000"] = out["main"]
    out["front"] = {str(L): look(f, B, L, "front")[0] for L in (40000, 1000)}
    # 字ごと
    t, h, o = np.bincount(B["true"], minlength=KINDS), np.bincount(g, minlength=KINDS), np.bincount(B["true"], ok, KINDS)
    letters = [{"letter": k, "blanks": int(t[k]), "filled": int(h[k]), "right": int(o[k]), "hit": float(100 * o[k] / t[k])} for k in range(KINDS)]
    v = np.array([r["hit"] for r in letters])
    out["letters"] = {k: {"min": [int(q[np.argmin(v[q])]), float(v[q].min())], "max": [int(q[np.argmax(v[q])]), float(v[q].max())], "median": float(np.median(v[q]))} for k, q in (("top", np.arange(TOP)), ("mid", np.arange(TOP, RARE)), ("rare", np.arange(RARE, KINDS)))}
    out["letters"]["rare_above_top_average"] = int((v[RARE:] > out["main"]["by_true"]["top"][0]).sum()); out["letters"]["top_below_rare_average"] = int((v[:TOP] < out["main"]["by_true"]["rare"][0]).sum())
    out["strength"] = []
    for sd in (1.5, 3.5):
        z = make_field(seed=NO, sets=100, sd=sd); out["strength"].append({"sd": sd, **look(z, find_blanks(z["doc"], blank_runs(100)))[0]})
    out["remake"] = []
    for j in REMAKE:
        z = remade(j); b = find_blanks(z["doc"], blank_runs(100)); out["remake"].append({"link_seed": j, **look(z, b)[0], "book_1000": look(z, b, 1000)[0]})
    R = out["remake"]; out["remake_range"] = {**{k: low_high([r["by_true"][k][0] for r in R]) for k in ("times", "diff", "top", "rare")}, "times_1000": low_high([r["book_1000"]["by_true"]["times"][0] for r in R]), "by_filled_times": low_high([r["by_filled"]["times"][0] for r in R])}
    (RES / "a3040_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [(f"both_{L}", out["book"][L]) for L in ("40000", "5000", "1000")] + [(f"front_{L}", out["front"][L]) for L in ("40000", "1000")] + [(f"strength_{r['sd']}", r) for r in out["strength"]] + [(f"remake_{r['link_seed']}", r) for r in R]
    write_csv(RES / "cases.csv", [{"case": a, "split_by": s, **flat("top5", b[s]["top"]), "mid20": b[s]["mid"][0], **flat("rare25", b[s]["rare"]), **flat("times", b[s]["times"])} for a, b in cases for s in ("by_true", "by_filled")])
    write_csv(DATA / "by_letter.csv", letters)

    # ---- 図1：もとの字の3つの組 ----
    M, Fr = out["main"]["by_true"], out["front"]["40000"]["by_true"]; ks = ("top", "mid", "rare"); names = ["よく出る5字", "真ん中の20字", "めったに出ない25字"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for d, r, col, nm in ((-.2, M, BLUE, "両隣から補う"), (.2, Fr, ORANGE, "前の字だけから補う")):
        for i, k in enumerate(ks):
            b = r[k]; ax.bar(i + d, b[0], width=.36, color=col, label=nm if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.4); ax.text(i + d, b[2] + 1.2, num(b[0]) + "%", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_xlabel("消す前の、もとの字"); ax.set_ylim(0, 92); ax.set_yticks(range(0, 81, 20)); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("めったに出ない字の組は当たりにくく、前の字だけでは差が大きく開く")
    save(fig, "a3040_by_original_letter.png", SRC + "手本40,000字、欠け10万か所。細い縦線は95%の幅", y=-.05)

    # ---- 図2：手本の長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); Ls = ("1000", "5000", "40000")
    for k, ls, mf, mk, nm in (("top", "-", BLUE, "o", "もとがよく出る5字"), ("rare", "--", "white", "s", "もとがめったに出ない25字")):
        v2 = [out["book"][L]["by_true"][k] for L in Ls]; ax.plot(range(3), [b[0] for b in v2], color=BLUE, ls=ls, marker=mk, mfc=mf, label=nm + "（両隣から補う）")
        for i, b in enumerate(v2):
            ax.plot([i, i], b[1:], color=INK, lw=1.2); ax.text(i, b[0] + (4 if k == "top" else -8), num(b[0], 1), ha="center", fontsize=10)
    for i, L in enumerate(Ls):
        ax.text(i, 5, f"{num(out['book'][L]['by_true']['times'][0])}倍", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(["1,000字", "5,000字", "40,000字"]); ax.set_xlim(-.3, 2.3); ax.set_xlabel("手本の長さ"); ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("当たる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("手本が短いほど、めったに出ない字の当たりが大きく下がる")
    save(fig, "a3040_by_book_length.png", SRC + "下の数字は、よく出る5字 ÷ めったに出ない25字", y=-.05)

    # ---- 図3：字ごと ----
    fig, ax = plt.subplots(figsize=(9, 4.4)); ax.bar(range(KINDS), v, color=BLUE, width=.75, label="字ごとの当たる割合（両隣から補う）")
    for i, (a, b, k) in enumerate(((-.5, TOP - .5, "top"), (TOP - .5, RARE - .5, "mid"), (RARE - .5, KINDS - .5, "rare"))):
        ax.plot([a, b], [M[k][0]] * 2, color=INK, ls=":", lw=1.8, label="組をまとめた当たる割合" if i == 0 else None)
        if a > 0:
            ax.axvline(a, ymax=.86, color=INK, lw=.7)
        ax.text((a + b) / 2, 89, "よく出る\n5字" if i == 0 else names[i], ha="center", va="bottom", fontsize=9)
    ax.set_xlim(-.8, KINDS - .2); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20)); ax.set_xticks(range(0, KINDS, 5)); ax.set_xlabel("もとの字の番号（出る割合の大きい順）"); ax.set_ylabel("当たる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper right"); ax.set_title("字ごとに見ると、めったに出ない字でもよく当たる字がある")
    save(fig, "a3040_by_letter.png", SRC + "手本40,000字", y=-.05)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
