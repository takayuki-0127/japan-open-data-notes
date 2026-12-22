"""3044 補い終えた文を手本に足して数え直すと、当たる割合はどう変わるか（欠け文字の補い）

欠けのある資料を1回補い、(1)補い終えた文をそのまま手本に足す、(2)残った字だけ（確かな字だけ）を足す、の2通りで表を作り直し、同じ欠けをもう一度補う。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_texts, count_book, make_table, blank_random, find_blanks, chances, per_set, rate_band, diff_band,
                    rounded, round_half_up, field_check, save, FIELD_EXPECTED, FIELD_SEED, DATA, RES, DOC_LEN, BLUE, PURPLE, INK)

NO = 3044
SRC = "出典：作成者が置いた架空のデータ（記事3044）。"
REMAKE = (303301, 303302, 303303, 303304, 303305)      # 場を作り直すときの、続き方の種


def pct(b):
    """割合か差の［値, 幅の下, 幅の上］を100倍する（%・ポイント）"""
    return [100 * float(x) for x in b]


def share(x):
    """（当たり, 数）→ 割合と95%の幅（%）"""
    return pct(rate_band(*x))


def gap(x, y):
    """（当たり, 数）2つの割合の差（ポイント）。同じ組どうしを対にする"""
    return pct(diff_band(*x, *y))


def num(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3033）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def other_fields():
    """確かめの場：つながりの強さ1.5・3.5と、場の作り直し5通り。どれも100組"""
    for sd in (1.5, 3.5):
        yield {"kind": "strength", "value": sd, "seed": NO}, make_field(seed=NO, sets=100, sd=sd), FIELD_SEED
    for j in REMAKE:
        s = j * 10 + (NO - 3032) % 10
        yield {"kind": "remake", "value": j, "seed": s}, make_field(seed=s, sets=100, link_seed=j), j


def spread(rows, key, now):
    """作り直した場の、いちばん小さい値と大きい値。主の値がその中にあるか"""
    v = [r[key] for r in rows if r["kind"] == "remake"]
    return {"low": min(v), "high": max(v), "main": now, "main_inside": min(v) <= now <= max(v)}


def bands(ax, xs, bs):
    """95%の幅の細い縦線"""
    for x, b in zip(xs, bs):
        ax.plot([x, x], b[1:], color=INK, lw=1.2)


ROUNDS = 10


def study(X, book, m, L, rounds=1, more=False):
    """手本 L 字、欠け m のときの当たり（組ごと）：足す前、確かな字だけ足す、補った文を足す（1〜rounds 回め）"""
    n = len(X); B = find_blanks(X, m); true = B["true"]; c1, c2 = count_book(book[:, :L]); ok = lambda g: per_set(g == true, B, n)
    guess = lambda a, b: chances(B, *make_table(c1 + a, c2 + b)).argmax(1)

    def filled(g):
        F = X.copy(); F[B["s"], B["t"]] = g; return count_book(F)
    first = g = chances(B, *make_table(c1, c2)).argmax(1); k = count_book(X, ~m); s = guess(*k); h = {"base": ok(first), "sure": ok(s), "filled": [], "blanks": len(true)}; e = filled(g)
    for it in range(rounds):
        g2 = guess(*(e if it == 0 else filled(g))); h["filled"].append(ok(g2))
        if it == 0:
            ch = g2 != g; h["changed"] = [float(100 * v.mean()) for v in (ch, ch & (g2 == true), ch & (g == true))]
        g = g2
    if more:
        h["original"] = ok(guess(*count_book(X))); h["sure_then_filled"] = ok(guess(*filled(s))); h["counts"] = (c1, c2), k, e
    return h


def summary(h):
    f = h["filled"][0]
    return {"blanks": h["blanks"], "base": share(h["base"]), "sure": share(h["sure"]), "filled": share(f), "gain": gap(f, h["base"]), "sure_gain": gap(h["sure"], h["base"]), "short": gap(h["sure"], f),
            "sets_filled_up_pct": float(100 * (f[0] > h["base"][0]).mean()), "sets_sure_higher_pct": float(100 * (h["sure"][0] > f[0]).mean()), "changed_pct": h["changed"][0], "wrong_to_right_pct": h["changed"][1], "right_to_wrong_pct": h["changed"][2]}


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); X = f["doc"]; n = len(X); out["cases"] = []; m = blank_random(n, .2, NO)
    h = study(X, f["book"], m, 1000, ROUNDS, True); S = out["main"] = summary(h); out["cases"].append({"book": 1000, "blank": .2, **S})
    out["rounds"] = [{"round": i + 1, "filled": share(v), "gain": gap(v, h["base"]), "short": gap(h["sure"], v)} for i, v in enumerate(h["filled"])]
    out["original_text_added"] = {"hit": share(h["original"]), "gain": gap(h["original"], h["base"]), "over_sure": gap(h["original"], h["sure"])}
    out["sure_then_filled"] = {"hit": share(h["sure_then_filled"]), "short": gap(h["sure"], h["sure_then_filled"])}
    # 2字の組の数：手本、残った字だけ、補い終えた文（1組あたり）
    (c1, c2), k, e = h["counts"]; out["pairs_per_set"] = {"book": float(c2.sum((1, 2)).mean()), "sure": float(k[1].sum((1, 2)).mean()), "filled": float(e[1].sum((1, 2)).mean()), "sure_pct_of_filled": float(100 * k[1].sum() / e[1].sum())}
    # 別の資料を補う：同じ3つの表を、足した資料とは別の資料に使う
    Y = make_texts(f["Q"], n, DOC_LEN, NO, 14); C = find_blanks(Y, blank_random(n, .2, NO + 500000)); r = {nm: per_set(chances(C, *make_table(c1 + a, c2 + b)).argmax(1) == C["true"], C, n) for nm, a, b in (("base", 0, 0), ("sure", *k), ("filled", *e))}
    out["other_document"] = {**{nm: share(v) for nm, v in r.items()}, "gain": gap(r["filled"], r["base"]), "short": gap(r["sure"], r["filled"])}
    write_csv(DATA / "by_set.csv", [{"set": i + 1, "blanks": int(h["base"][1][i]), "base": int(h["base"][0][i]), "sure": int(h["sure"][0][i]), "filled": int(h["filled"][0][0][i])} for i in range(n)])
    del Y, C, h, c1, c2, k, e
    for L, q in ((5000, .2), (40000, .2), (1000, .05)):
        out["cases"].append({"book": L, "blank": q, **summary(study(X, f["book"], m if q == .2 else blank_random(n, q, NO), L))})
    del f, X
    out["other_fields"] = []
    for tag, y, _ in other_fields():
        h = study(y["doc"], y["book"], blank_random(100, .2, tag["seed"]), 1000, 1, True); s = summary(h)
        out["other_fields"].append({**tag, "base": s["base"][0], "sure": s["sure"][0], "filled": s["filled"][0], **flat("gain", s["gain"]), **flat("short", s["short"]), **flat("refilled_short", gap(h["sure"], h["sure_then_filled"]))}); del y, h
    out["remake_range"] = {k: spread(out["other_fields"], k, S[k][0]) for k in ("base", "sure", "filled", "gain", "short")}
    (RES / "a3044_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_case.csv", [{"book": c["book"], "blank": c["blank"], "blanks": c["blanks"], **{k2: v for k in ("base", "filled", "sure", "gain", "sure_gain", "short") for k2, v in flat(k, c[k]).items()}} for c in out["cases"]])
    write_csv(RES / "by_round.csv", [{"round": c["round"], **flat("filled", c["filled"]), **flat("gain", c["gain"]), **flat("short", c["short"])} for c in out["rounds"]])
    write_csv(RES / "other_fields.csv", out["other_fields"])

    A = {c["book"]: c for c in out["cases"] if c["blank"] == .2}; Ls = (1000, 5000, 40000); hatch = dict(color="white", edgecolor=BLUE, hatch="//")
    # ---- 図1：3つの手本の当たり ----
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for j, (k, nm, kw) in enumerate((("base", "もとの手本だけ", dict(color=BLUE)), ("filled", "補った文を足す", dict(color=PURPLE)), ("sure", "確かな字だけ足す", hatch))):
        for i, L in enumerate(Ls):
            p = i + (j - 1) * .28; ax.bar(p, A[L][k][0], width=.26, label=nm if i == 0 else None, **kw); bands(ax, [p], [A[L][k]]); ax.text(p, A[L][k][0] + 1.6, num(A[L][k][0]), ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{L:,}字" for L in Ls]); ax.set_ylim(0, 78); ax.set_xlabel("もとの手本の長さ"); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center")
    ax.set_title("この足し方では、手本1,000字なら上がるが、確かな字だけより低い")
    save(fig, "a3044_by_book.png", SRC + "欠けは20%。補った文は、もとの手本だけの表で補ったもの。細い縦線は95%の幅")

    # ---- 図2：差と幅 ----
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.3)); fig.subplots_adjust(wspace=.3)
    for ax, k, mf, sg, t, h0 in ((axs[0], "gain", PURPLE, 1, "もとの手本だけとの差", 6.6), (axs[1], "short", "white", -1, "確かな字だけ足すときとの差", 2.0)):
        for i, L in enumerate(Ls):
            b = [sg * v for v in A[L][k]]; ax.plot([i, i], b[1:], color=INK, lw=1.4); ax.plot(i, b[0], "o", color=PURPLE, mfc=mf, ms=8); z = sorted(b); sign = lambda v, nd: ("+" if v > 0 else "−") + num(abs(v), nd)
            t2 = sign(b[0], 2) if L < 40000 else f"{sign(b[0], 3)}\n［{sign(z[0], 3)}〜{sign(z[2], 3)}］"; ax.text(i + (.12 if L < 40000 else -.1), b[0] + {1000: 0, 5000: .05 if k == "gain" else 0, 40000: .07}[L] * h0, t2, va="center", ha="left" if L < 40000 else "center", fontsize=10.5)
        ax.axhline(0, color=INK, ls=":", lw=1.4); ax.set_xticks(range(3)); ax.set_xticklabels([f"{L:,}字" for L in Ls]); ax.set_xlim(-.4, 2.8); ax.set_xlabel("もとの手本の長さ"); ax.set_title(t, fontsize=11.5)
    axs[0].set_ylim(-.6, 6); axs[1].set_ylim(-1.6, .4); axs[0].set_ylabel("補った文を足したときの差（ポイント）"); fig.suptitle("手本40,000字では、どちらの差も0をまたぐ", fontsize=13, y=1.02)
    save(fig, "a3044_differences.png", SRC + "欠けは20%。縦線は95%の幅。左右で縦軸の目もりが違う", y=-.06)

    # ---- 図3：くり返し ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); v = [c["filled"] for c in out["rounds"]]; x = range(1, ROUNDS + 1)
    ax.axhline(S["sure"][0], color=BLUE, ls="--", lw=1.8, label="確かな字だけ足す"); ax.plot([0, 1], [S["base"][0], v[0][0]], color=PURPLE, lw=1); ax.plot(x, [u[0] for u in v], color=PURPLE, marker="o", label="補った文を足す"); bands(ax, x, v); ax.plot(0, S["base"][0], "s", color=BLUE, ms=8, label="もとの手本だけ"); bands(ax, [0], [S["base"]])
    for i, u in ((0, S["base"]), (1, v[0]), (2, v[1]), (10, v[9])):
        ax.text(i + (.2 if i < 10 else 0), u[0] - .75, num(u[0], 2), fontsize=9.5, ha="left" if i < 10 else "center")
    ax.text(10, S["sure"][0] + .2, num(S["sure"][0], 2), fontsize=9.5, ha="center"); ax.set_xticks(range(11)); ax.set_ylim(47, 57.5); ax.set_xlabel("補って足すのをくり返した回数（0は足す前）"); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("もとの手本だけの表から補い始めると、10回でも確かな字だけに届かない")
    save(fig, "a3044_rounds.png", SRC + "手本1,000字・欠け20%。縦軸は47%から始めている")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
