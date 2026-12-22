"""2926 幅で切る決まりで、表示の幅12・20・32で切られる見出しの割合（見出しの切り詰め）"""
import json, time
from common import *

NO = 2926
SRC = f"出典：作成者が置いた架空の見出し（乱数の種 2925、記事{NO}）"
KIND = ("全角だけ", "まざる", "半角が多い")
ALT = {"長さのばらつき0.25": dict(sd=.25), "長さのばらつき0.45": dict(sd=.45), "全角だけの見出し1割": dict(kind_p=(.1, .6, .3)),
       "全角だけの見出し5割": dict(kind_p=(.5, .4, .1)), "語が短い（全角1〜6字だけ）": dict(full_len=((1, 3, .5), (4, 6, .5))),
       "語が長い（全角7字以上が4割）": dict(full_len=((1, 3, .25), (4, 6, .35), (7, 10, .25), (11, 15, .15)))}


def r4(x):
    return round_half_up(x, 4)


def mb(v):
    """組ごとの値の平均と散らばりの幅［平均, 下, 上］"""
    return [r4(z) for z in mean_band(v)]


def swing(v):
    """10,000本を1回数えたときの振れ（組ごとの値の10%点と90%点）"""
    return [r4(float(z)) for z in q_inv(v, [.1, .9])]


def pct(x, where=None):
    return 100 * by_set(x, where)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def cols(name, t):
    """［平均, 下, 上］を csv の3列にする"""
    return {name: t[0], name + "_lo": t[1], name + "_hi": t[2]}


def prep(f=None, **kw):
    """場と、前からの幅の合計・全体の幅（半角1字＝1の整数）"""
    f = make_field(**kw) if f is None else f
    c, w = cum_width(f)
    return f, c, w


def field(f):
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check(f))
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def letters(f, i):
    """i 本目の見出しを、字の種類の並びと、語の切れ目の位置（前から何字目の後ろか）で返す"""
    s = [int(x) for x in f["ch"][i, :f["n"][i]]]
    return s, [j + 1 for j in range(len(s)) if f["end"][i, j]]


def wide(s):
    """字の並びの幅を1字ずつ足す（全角1・半角0.5・記号1）"""
    return sum(.5 if x == HALF else 1. for x in s)


def finish(out, t0):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("秒", round(time.time() - t0, 1))


def by_hand(f, m):
    """素朴な作り：1本ずつ、前から字を足していき、「…」の分を残して入る所で止める"""
    out = []
    for i in range(m):
        s, _ = letters(f, i); row = []
        for W in WIDTHS:
            cut = wide(s) > W; q = []
            for x in s:
                if wide(q + [x]) > W - 1:
                    break
                q.append(x)
            row.append((cut, len(q) if cut else len(s)))
        out.append(row)
    return out


def main():
    t0 = time.time(); f, c, w = prep(); out = {"field_check": field(f)}; k = f["kind"]; n = f["n"]
    out["main"], out["by_kind_%"], out["char_rule"], out["kept_chars_share_%"], rows, hand = {}, {}, {}, {}, [], []
    for W in WIDTHS:
        cut = w > 2 * W; v = pct(cut); keep = np.where(cut, keep_width(c, 2 * (W - 1)), n); hand.append((cut, keep))
        out["main"][str(W)] = {"cut_%": mb(v), "one_set_10_90": swing(v), "per_10000": mb(100 * v)}
        out["by_kind_%"][str(W)] = {KIND[j]: mb(pct(cut, k == j)) for j in range(3)}
        out["by_kind_%"][str(W)]["全角だけ−半角が多い（ポイント）"] = mb(pct(cut, k == 0) - pct(cut, k == 2))
        by = pct(n > W); out["char_rule"][str(W)] = {"cut_by_chars_%": mb(by), "chars_minus_width_pt": mb(by - v), "full_only_difference": int(((n > W) != cut)[k == 0].sum())}
        out["kept_chars_share_%"][str(W)] = mb(100 * by_set(keep / n, cut))
        rows.append({"width": W, **cols("all_%", mb(v)), **{a: b for j in range(3) for a, b in cols(("full_only_%", "mixed_%", "mostly_half_%")[j], mb(pct(cut, k == j))).items()}, **cols("cut_by_chars_%", mb(by))})
    write_csv(RES / "cut_share.csv", rows)
    out["kind_share_%"] = {KIND[j]: mb(pct(k == j)) for j in range(3)}; out["mean_width_by_kind"] = {KIND[j]: mb(by_set(w / 2, k == j)) for j in range(3)}
    from math import erf, log, sqrt
    # 長さの式：中央値×exp(ばらつき×標準正規) を四捨五入して W 字を超える割合（全角だけの見出しは幅＝字数）
    out["formula_full_only_%"] = {str(W): r4(50 * (1 - erf(log((W + .5) / LEN_MEDIAN) / LEN_SD / sqrt(2)))) for W in WIDTHS}
    write_csv(DATA / "cut_share_by_set.csv", [{"set": r + 1, **{f"width{W}_%": r4(p[r]) for W, p in ((W, pct(w > 2 * W)) for W in WIDTHS)}} for r in range(SETS)])

    m = 4000; same = by_hand(f, m) == [[(bool(a[i]), int(b[i])) for a, b in hand] for i in range(m)]
    out["by_hand"] = {"headlines": m, "same": same}; assert same
    del f, c, w, hand

    out["variants"] = {}
    for name, kw in ALT.items():
        g = prep(sets=20, **kw); out["variants"][name] = {"mean_width": mb(by_set(g[2] / 2)), **{str(W): mb(pct(g[2] > 2 * W)) for W in WIDTHS}}
    out["variants_range_%"] = {str(W): [min(x[str(W)][0] for x in out["variants"].values()), max(x[str(W)][0] for x in out["variants"].values())] for W in WIDTHS}

    X = np.arange(3); name = [f"幅{W}" for W in WIDTHS]
    # 図1
    fig, ax = plt.subplots(figsize=(7.6, 4.2)); v = [out["main"][str(W)]["cut_%"][0] for W in WIDTHS]
    for i, col in enumerate((BLUE, ORANGE, GRAY)):
        ax.bar(i, v[i], color=col, width=.58, label=f"表示の幅{WIDTHS[i]}（{'小中大'[i]}）"); ax.text(i, v[i] + 1.5, f"{round_half_up(v[i], 1)}%", ha="center", fontsize=12)
    ax.set_xticks(X); ax.set_xticklabels(name); ax.set_ylim(0, 100); ax.set_xlabel("表示の幅"); ax.set_ylabel("切られる見出しの割合（%）"); ax.legend(frameon=False, fontsize=10.5)
    ax.set_title("幅で切ると、幅12で約77%、20で約32%、32で約5%が切られる"); save(fig, "a2926_cut_share.png", SRC + "。100組の平均")

    # 図2
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    for j, col in enumerate((BLUE, ORANGE, GRAY)):
        v = [out["by_kind_%"][str(W)][KIND[j]][0] for W in WIDTHS]; ax.bar(X + (j - 1) * .27, v, color=col, width=.25, label=KIND[j])
        for i in range(3):
            ax.text(i + (j - 1) * .27, v[i] + 1.3, f"{round_half_up(v[i], 1)}", ha="center", fontsize=10)
    ax.set_xticks(X); ax.set_xticklabels(name); ax.set_ylim(0, 108); ax.set_xlabel("表示の幅"); ax.set_ylabel("その種類の中で切られる割合（%）"); ax.legend(title="見出しの種類", frameon=False, fontsize=10.5)
    ax.set_title("同じ幅でも、全角だけの見出しと半角が多い見出しで大きく違う"); save(fig, "a2926_by_kind.png", SRC + "。100組の平均")

    # 図3
    fig, ax = plt.subplots(figsize=(8.2, 4.2)); a = [out["char_rule"][str(W)]["cut_by_chars_%"][0] for W in WIDTHS]; b = [out["main"][str(W)]["cut_%"][0] for W in WIDTHS]
    ax.bar(X - .19, a, color=ORANGE, width=.36, label="文字数で切る（12字・20字・32字）"); ax.bar(X + .19, b, color=BLUE, width=.36, label="幅で切る（幅12・20・32）")
    for i in range(3):
        ax.text(i - .19, a[i] + 1.3, f"{round_half_up(a[i], 1)}", ha="center", fontsize=10.5); ax.text(i + .19, b[i] + 1.3, f"{round_half_up(b[i], 1)}", ha="center", fontsize=10.5)
    ax.set_xticks(X); ax.set_xticklabels(["12", "20", "32"]); ax.set_ylim(0, 108); ax.set_xlabel("切る文字数、または表示の幅"); ax.set_ylabel("切られる見出しの割合（%）"); ax.legend(frameon=False, fontsize=10.5)
    ax.set_title("同じ数なら、文字数で切る方が多く切られる"); save(fig, "a2926_chars_vs_width.png", SRC + "。全部の種類を合わせた割合、100組の平均")
    finish(out, t0)


if __name__ == "__main__":
    main()
