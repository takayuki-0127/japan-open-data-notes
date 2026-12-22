"""3039 欠けが20%の資料で、補った字を確かな字と同じに数えると、よく出る5字は何ポイント高く、めったに出ない25字は何%低く見えるか（欠け文字の補い）

消す前の文と、補ったあとの文（残った字も補った字も同じに数える）とで、字の割合を比べる。
確かめでは、いちばん見込みの高い字でなく、見込みどおりの割合でくじを引いて補う（種の並び[3039, 21]）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, blank_random, find_blanks, book_table, chances, rate_band, diff_band, times_band, rounded, round_half_up,
                    field_check, save, FIELD_EXPECTED, KINDS, TOP, RARE, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3039
SRC = "出典：作成者が置いた架空のデータ（記事3039）。"
REMAKE = (303301, 303302, 303303, 303304, 303305)      # 場を作り直すときの、続き方の種
SHARE = .2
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


def lower(b):
    """倍率の［値, 下, 上］を、何%低いかの［値, 下, 上］にする"""
    return [100 * (1 - b[0]), 100 * (1 - b[2]), 100 * (1 - b[1])]


def draw(w, rng):
    """見込みどおりの割合で、1字ずつくじを引く"""
    c = w.cumsum(1); return np.minimum((c < (rng.random(len(c)) * c[:, -1])[:, None]).sum(1), KINDS - 1)


def compare(X, B, g):
    """欠けを g で補った文と、消す前の文の、字の割合"""
    n = len(X); F = X.copy(); F[B["s"], B["t"]] = g; tot = np.full(n, X.shape[1]); nb = np.bincount(B["s"], minlength=n); r = {}
    for k, fn in PARTS.items():
        a, b = fn(F).sum(1), fn(X).sum(1); c, d = np.bincount(B["s"], fn(g), n), np.bincount(B["s"], fn(B["true"]), n); t = times_band(a, tot, b, tot)
        r[k] = {"before": pct(rate_band(b, tot)), "after": pct(rate_band(a, tot)), "diff": pct(diff_band(a, tot, b, tot)), "times": [float(v) for v in t], "lower_pct": lower(t),
                "blank_before": pct(rate_band(d, nb)), "blank_after": pct(rate_band(c, nb)), "blank_times": [float(v) for v in times_band(c, nb, d, nb)]}
    r["hit"] = pct(rate_band(np.bincount(B["s"], g == B["true"], n), nb)); r["blank_share"] = float(100 * nb.sum() / tot.sum())
    return r, F


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); X = f["doc"]; n = len(X); T40 = book_table(f["book"])
    m = blank_random(n, SHARE, NO); B = find_blanks(X, m); w = chances(B, *T40); g = w.argmax(1)
    out["blanks"] = int(len(B["s"])); out["main"], F = compare(X, B, g); out["ways"] = {}
    out["ways"]["draw"] = compare(X, B, draw(w, np.random.default_rng([NO, 21])))[0]; del w
    for how in ("front", "top"):
        out["ways"][how] = compare(X, B, chances(B, *T40, how).argmax(1))[0]
    k = ~m; tot = np.full(n, X.shape[1])
    out["kept_only"] = {p: {"share": pct(rate_band((k & fn(X)).sum(1), k.sum(1))), "diff": pct(diff_band((k & fn(X)).sum(1), k.sum(1), fn(X).sum(1), tot))} for p, fn in PARTS.items()}
    out["book"] = {str(L): compare(X, B, chances(B, *book_table(f["book"], L)).argmax(1))[0] for L in (5000, 1000)}
    out["missing"] = {}
    for q in (.05, .4):
        b = find_blanks(X, blank_random(n, q, NO)); out["missing"][str(q)] = compare(X, b, chances(b, *T40).argmax(1))[0]
    out["missing"]["0.2"] = out["main"]
    # 字ごとの割合
    c0, c1 = np.bincount(X.ravel(), minlength=KINDS), np.bincount(F.ravel(), minlength=KINDS)
    t, h = np.bincount(B["true"], minlength=KINDS), np.bincount(g, minlength=KINDS)
    letters = [{"letter": i, "before": float(100 * c0[i] / X.size), "after": float(100 * c1[i] / X.size), "times": float(c1[i] / c0[i]), "blank_true": int(t[i]), "blank_filled": int(h[i])} for i in range(KINDS)]
    up = [r["times"] > 1 for r in letters]; q = [r["times"] for r in letters]
    out["letters"] = {"higher_top5": sum(up[:TOP]), "higher_mid20": sum(up[TOP:RARE]), "higher_rare25": sum(up[RARE:]), "times_min": [int(np.argmin(q)), min(q)], "times_max": [int(np.argmax(q)), max(q)]}
    out["strength"] = []
    for sd in (1.5, 3.5):
        z = make_field(seed=NO, sets=100, sd=sd); b = find_blanks(z["doc"], blank_random(100, SHARE, NO)); out["strength"].append({"sd": sd, **compare(z["doc"], b, chances(b, *book_table(z["book"])).argmax(1))[0]})
    out["remake"] = []
    for j in REMAKE:
        z = remade(j); b = find_blanks(z["doc"], blank_random(100, SHARE, j * 10 + NO - 3032)); out["remake"].append({"link_seed": j, **compare(z["doc"], b, chances(b, *book_table(z["book"])).argmax(1))[0]})
    R = out["remake"]; out["remake_range"] = {"mid_diff": low_high([r["mid"]["diff"][0] for r in R]), "top_diff": low_high([r["top"]["diff"][0] for r in R]), "rare_lower_pct": low_high([r["rare"]["lower_pct"][0] for r in R]), "rare_times": low_high([r["rare"]["times"][0] for r in R])}
    (RES / "a3039_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("main", out["main"])] + [("way_" + a, b) for a, b in out["ways"].items()] + [("book_" + a, b) for a, b in out["book"].items()] + [("missing_" + a, out["missing"][a]) for a in ("0.05", "0.4")]
    cases += [(f"strength_{r['sd']}", r) for r in out["strength"]] + [(f"remake_{r['link_seed']}", r) for r in R]
    write_csv(RES / "cases.csv", [{"case": a, "blank_share": b["blank_share"], "hit": b["hit"][0], **flat("top_diff", b["top"]["diff"]), "mid_diff": b["mid"]["diff"][0], "rare_diff": b["rare"]["diff"][0], **flat("rare_lower_pct", b["rare"]["lower_pct"])} for a, b in cases])
    write_csv(DATA / "by_letter.csv", letters)

    # ---- 図1：文全体と、補った字だけ ----
    M = out["main"]; ks = ("top", "mid", "rare"); names = ["よく出る\n5字", "真ん中の\n20字", "めったに\n出ない25字"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for a, (p, q, tt) in zip(ax, (("before", "after", "文全体（残った字も補った字も同じに数える）"), ("blank_before", "blank_after", "欠けた所だけ"))):
        for i, z in enumerate(ks):
            u, v = M[z][p], M[z][q]
            a.bar(i - .2, u[0], width=.36, color="white", edgecolor=INK, label="消す前" if i == 0 else None); a.bar(i + .2, v[0], width=.36, color=BLUE, label="両隣から補ったあと" if i == 0 else None)
            for x, b in ((i - .2, u), (i + .2, v)):
                a.plot([x, x], b[1:], color=INK, lw=1.2); a.text(x, b[2] + .8, num(b[0]), ha="center", fontsize=9.5)
        a.set_xticks(range(3)); a.set_xticklabels(names); a.set_title(tt, fontsize=11.5)
    ax[0].set_ylim(0, 66); ax[0].set_ylabel("字の割合（%）"); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.tight_layout()
    save(fig, "a3039_whole_vs_filled.png", SRC + "欠け20%、手本40,000字。細い縦線は95%の幅")

    # ---- 図2：補い方ごとのずれ ----
    W = out["ways"]; rows = [("両隣から\n（いちばん見込みの\n高い字）", M, BLUE, None), ("両隣から\n（見込みどおりに\nくじで引く）", W["draw"], "white", "///"), ("前の字だけ\nから", W["front"], ORANGE, None), ("いちばんよく\n出る字で埋める", W["top"], GRAY, None)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    for a, get, yl, tt in ((ax[0], lambda r: r["top"]["diff"], "消す前との差（ポイント）", "よく出る5字は何ポイント高く見えるか"), (ax[1], lambda r: r["rare"]["lower_pct"], "消す前より低い分（%）", "めったに出ない25字は何%低く見えるか")):
        hi = max(get(r[1])[2] for r in rows)
        for i, (nm, r, col, ha) in enumerate(rows):
            b = get(r); a.bar(i, b[0], width=.58, color=col, hatch=ha, edgecolor=BLUE if ha else col); a.plot([i, i], b[1:], color=INK, lw=1.2); a.text(i, max(b[2], 0) + hi * .02, num(b[0]).replace("-", "−"), ha="center", fontsize=10)
        a.axhline(0, color=INK, lw=.8); a.set_ylim(-hi * .04, hi * 1.12); a.set_xticks(range(4)); a.set_xticklabels([r[0] for r in rows], fontsize=8.8); a.set_ylabel(yl); a.set_title(tt, fontsize=12)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, ec=BLUE if h else c, hatch=h) for _, _, c, h in rows], labels=["両隣・いちばん見込みの高い字", "両隣・くじで引く", "前の字だけ", "いちばんよく出る字"], frameon=False, fontsize=9.5, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.05))
    fig.tight_layout(); save(fig, "a3039_by_way.png", SRC + "欠け20%、手本40,000字。右は消す前の割合を100としたときの値。細い縦線は95%の幅", y=-.07)

    # ---- 図3：欠けの割合 ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2)); x = [5, 20, 40]; Z = [out["missing"][q] for q in ("0.05", "0.2", "0.4")]
    for a, get, yl, tt, mk in ((ax[0], lambda r: r["top"]["diff"], "消す前との差（ポイント）", "よく出る5字：高く見える分", "o"), (ax[1], lambda r: r["rare"]["lower_pct"], "消す前より低い分（%）", "めったに出ない25字：低く見える分", "s")):
        v = [get(r) for r in Z]; a.plot(x, [b[0] for b in v], color=BLUE, marker=mk, label="両隣から補う"); hi = v[-1][2]
        for xx, b in zip(x, v):
            a.plot([xx, xx], b[1:], color=INK, lw=1.2); a.text(xx - .8, b[0] + hi * .05, num(b[0]), ha="right" if xx > 5 else "center", fontsize=10)
        a.set_xlim(0, 43); a.set_ylim(0, hi * 1.15); a.set_xticks([0, 5, 10, 20, 30, 40]); a.set_xlabel("欠けの割合（%）"); a.set_ylabel(yl); a.set_title(tt, fontsize=12); a.legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout(); save(fig, "a3039_by_missing.png", SRC + "数えたのは5・20・40%の3通り。右は消す前の割合を100としたときの値。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
