"""3555 同じ資料に付いた札どうしを同じ意味とみてまとめるとき、2回以上と10回以上とで何が入れかわるのか（自由な札）

共通の場（場の種3549）の資料1つに、別々の3人が1枚ずつ札を付ける。3割は脇の中身の札になる（種3555）。
同じ資料に、決めた回数以上一緒に付いた札どうしをまとめて探し、見つかる割合と、関係のない資料の割合を数える。
"""
import csv, json, time
from common import *

SCENE = 3555
REMAKE = [354901, 354902, 354903, 354904, 354905]    # 場を作り直す5通りの種（場面の乱数は、これに100を足した種）
VARIANTS = [("好みに偏りなし", dict(low=0, high=0)), ("好みの偏りを全部1", dict(low=1, high=1)), ("好みの偏りを全部2", dict(low=2, high=2)),
            ("1人で付ける", dict(taggers=1)), ("20人で付ける", dict(taggers=20)), ("人の癖なし", dict(habit=0)),
            ("中身の多さに偏りなし", dict(skew=0)), ("中身の多さの偏り1", dict(skew=1.0)),
            ("付け忘れ0%", dict(miss=0)), ("付け忘れ40%", dict(miss=.4)), ("全部の中身が6通り", dict(counts=(6,)))]
SRC = "出典：作成者が置いた架空の資料と札（乱数の種 3549・3555）"


def band(v):
    return list(mean_band(v))


def spread(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k][0] for r in rows), max(r[k][0] for r in rows)] for k in rows[0]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def flat(name, d):
    """三つ組（値・幅の下・幅の上）を csv の1行にする"""
    r = {"name": name}
    for k, v in d.items():
        r[k], r[k + "_low"], r[k + "_high"] = (float(i) for i in v)
    return r


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def t(x, nd=1):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


WORDS = CONTENTS * FORMS
LINES = (0, 1, 2, 3, 4, 5, 7, 10, 15, 20)               # まとめる線（何回以上一緒に付いたら。0 はまとめない）
KEYS = ("found", "other", "other_side_ok", "labels", "docs", "half")


def three_tags(f, seed, side_share=.3, miss=MISS, taggers=TAGGERS, habit=HABIT, skew=SKEW, **_):
    """1つの資料に、別々の3人が1枚ずつ付ける。side は脇の中身、words は言葉の番号［山×資料×3］（付け忘れは WORDS 番）"""
    rng = np.random.default_rng([seed, 0]); side = pick_content(rng, (PILES, DOCS), skew); bad = side == f["content"]
    while bad.any(): side[bad] = pick_content(rng, int(bad.sum()), skew); bad = side == f["content"]
    first = rng.integers(0, taggers, (PILES, DOCS)); out = []
    for j in range(3):
        c = np.where(rng.random((PILES, DOCS)) < side_share, side, f["content"]); form = choose(f, c, (first + j) % taggers, rng, habit)
        w = c.astype(np.int32) * FORMS + form; out.append(np.where(rng.random((PILES, DOCS)) >= miss, w, WORDS))
    return side, np.stack(out, -1)


def together(w, start):
    """探し始めの札 start と、ほかの札が同じ資料に付いた回数［探し始めの札×言葉］。同じ言葉どうしは数えない"""
    row = np.full(WORDS + 1, -1); row[start] = np.arange(len(start)); W = WORDS + 1; m = np.zeros(len(start) * W, np.int64)
    for i, j in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)):
        a, b = row[w[:, i]], w[:, j]; ok = (a >= 0) & (w[:, i] != b); m += np.bincount(a[ok] * W + b[ok], minlength=len(m))
    return m.reshape(-1, W)


def linked(m, start, line, chain):
    """まとめて探す札［探し始めの札×言葉］。chain なら、つながる札を何段でもたどる（start は全部の言葉）"""
    a = m >= line if line else np.zeros(m.shape, bool)
    if chain:
        x, y = np.nonzero(a[:, :WORDS]); lab = np.arange(WORDS)
        while True:
            new = lab.copy(); np.minimum.at(new, x, lab[y])
            if (new == lab).all(): break
            lab = new
        a[:, :WORDS] = lab[:, None] == lab[None]
    a[np.arange(len(start)), start] = True; a[:, WORDS] = False; return a


def merged(f, side, words, lines, docs=DOCS, chain=False, by="top"):
    """線ごとに、中身200種の平均を山ごとに出す。by：探し始めの言葉（いちばん多い札／好みどおりの言葉）"""
    out = {l: [] for l in lines}
    for p in range(PILES):
        w = words[p, :docs]; c = f["content"][p, :docs].astype(int); s = side[p, :docs].astype(int); tot = np.bincount(c, minlength=CONTENTS); ok = tot > 0; at = np.arange(docs)
        if by == "top": start = np.arange(CONTENTS) * FORMS + np.bincount(w.ravel(), minlength=WORDS + 1)[:WORDS].reshape(CONTENTS, FORMS).argmax(1); per = 1; weight = np.ones((CONTENTS, 1))
        else: start = np.arange(WORDS); per = FORMS; weight = f["like"][p]
        base = np.arange(WORDS) if chain else start; m = together(w, base)
        for l in lines:
            a = linked(m, base, l, chain); a = (a[start] if chain else a).T.copy(); hit = a[w[:, 0]]; hit |= a[w[:, 1]]; hit |= a[w[:, 2]]   # ［資料×探し始めの札］
            n = sum(hit[i:i + 250].view(np.uint8).sum(0, dtype=np.uint8).astype(np.int64) for i in range(0, docs, 250)).reshape(CONTENTS, per)
            good, side_good = (np.stack([np.bincount(x[hit[at, x * per + k]], minlength=CONTENTS) for k in range(per)], 1) for x in (c, s)); g2 = good + side_good
            v = weight * (n > 0); un = 1 - good / np.maximum(n, 1); q = weight * ok[:, None]
            out[l].append((100 * (q * good / np.maximum(tot, 1)[:, None]).sum() / q.sum(), 100 * (v * un).sum() / v.sum(), 100 * (v * (1 - g2 / np.maximum(n, 1))).sum() / v.sum(),
                           (weight * a.sum(0).reshape(CONTENTS, per)).sum() / weight.sum(), (weight * n).sum() / weight.sum(), 100 * (v * (un >= .5)).sum() / v.sum()))
    return {l: np.array(v).T for l, v in out.items()}


def summary(r):
    return {str(l): {k: band(x) for k, x in zip(KEYS, v)} for l, v in r.items()}


def pair(r):
    """2回以上と10回以上の比べ（作り直し・置き方で使う）"""
    d = {f"{k}_{l}": band(r[l][i]) for l in r for i, k in enumerate(KEYS[:3])}; d["found_2_minus_10"] = band(r[2][0] - r[10][0]); d["other_2_minus_10"] = band(r[2][1] - r[10][1])
    if 0 in r: d["found_10_minus_0"] = band(r[10][0] - r[0][0]); d["other_10_minus_0"] = band(r[10][1] - r[0][1])
    return d


def naive(f, side, words, line):
    """1つ目の山を札の組ごとに数える素朴な作り：見つかる割合と関係のない資料の割合"""
    w = [[int(x) for x in r if x < WORDS] for r in words[0]]; n, use = {}, {}
    for r in w:
        for i, a in enumerate(r):
            use[a] = use.get(a, 0) + 1
            for b in r[i + 1:]:
                if a != b: n[a, b] = n.get((a, b), 0) + 1; n[b, a] = n.get((b, a), 0) + 1
    con = f["content"][0].tolist(); found, other = [], []
    for c in range(CONTENTS):
        top = max(range(FORMS), key=lambda k: use.get(c * FORMS + k, 0)) + c * FORMS; g = {top} | {b for (a, b), x in n.items() if a == top and line and x >= line}
        h = [i for i, r in enumerate(w) if g & set(r)]; good = sum(con[i] == c for i in h); found.append(good / con.count(c)); other.append(1 - good / len(h))
    return [100 * sum(found) / CONTENTS, 100 * sum(other) / CONTENTS]


def main():
    t0 = time.time(); out = {"field_check": check()}; f = make_field(); side, w = three_tags(f, SCENE)
    r = merged(f, side, w, LINES); out["lines"] = summary(r); out["main"] = pair({l: r[l] for l in (0, 2, 10)})
    out["piles_both_higher"] = int(((r[2][0] > r[10][0]) & (r[2][1] > r[10][1])).sum())
    lk = merged(f, side, w, (0, 2, 10), by="liking"); out["liking"] = summary(lk); out["liking_pair"] = pair(lk)
    out["naive_pile1"] = {str(l): {"naive": naive(f, side, w, l), "got": [float(r[l][0, 0]), float(r[l][1, 0])]} for l in (0, 2, 10)}
    out["side_share"] = {"0.3": out["main"]}
    for x in (0, .1, .5): sd, q = three_tags(f, SCENE, x); out["side_share"][str(x)] = pair(merged(f, sd, q, (0, 2, 10)))
    out["chain"] = summary(merged(f, side, w, (4, 5, 7, 10), chain=True))
    out["fewer_docs"] = {str(n): pair(merged(f, side, w, (0, 2, 10), docs=n)) for n in (1000, 2500)}
    rows = []
    for s in REMAKE: g = make_field(s); sd, q = three_tags(g, s + 100); rows.append(pair(merged(g, sd, q, (0, 2, 10))))
    out["remake"] = spread(rows); out["variants"] = {}
    for n, kw in VARIANTS:
        if n != "1人で付ける": g = make_field(**kw); sd, q = three_tags(g, SCENE, **kw); out["variants"][n] = pair(merged(g, sd, q, (0, 2, 10)))
    with open(RES / "a3555_main.json", "w", encoding="utf-8") as h: json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(DATA / "by_line.csv", [{"line": int(k), **{a: b for a, b in flat("", v).items() if a != "name"}} for k, v in out["lines"].items()])
    write_csv(RES / "settings.csv", [flat("主な置き方", out["main"])] + [flat(f"脇の中身の札{round(100 * float(k))}%", v) for k, v in out["side_share"].items() if k != "0.3"] + [flat(f"始めの{k}件だけ", v) for k, v in out["fewer_docs"].items()] + [flat(f"作り直し{i + 1}", v) for i, v in enumerate(rows)] + [flat(k, v) for k, v in out["variants"].items()])

    # 図1：線ごとの2つの割合
    L = out["lines"]; fig, ax = plt.subplots(figsize=(8.6, 5)); ks = [str(l) for l in LINES[1:]]; x = np.arange(len(ks))
    for k, c, mk, lab, base, dy in (("found", ORANGE, "o", "見つかる割合", BLUE, 3), ("other", PURPLE, "s", "関係のない資料の割合", PURPLE, -6)):
        v = [L[i][k][0] for i in ks]; ax.plot(x, v, color=c, marker=mk, lw=2, label=lab); ax.axhline(L["0"][k][0], color=base, ls=":", lw=1.4, label=f"まとめないとき：{lab} {t(L['0'][k][0])}%")
        for i, q in enumerate(v): ax.text(i, q + (-7 if k == "found" and i < 2 else 3.2), t(q), ha="left" if k == "other" and i == 2 else "right" if k == "found" and i == 1 else "center", fontsize=9, color=c)
    ax.set_xticks(x); ax.set_xticklabels([f"{i}回" for i in ks]); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("同じ資料に何回以上一緒に付いた札をまとめるか（資料5,000件）"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9, loc="lower left", ncol=2, bbox_to_anchor=(0, .0))
    ax.set_title("見つかる割合はゆっくり、関係のない資料は2回から5回で急に下がる", fontsize=12); fig.tight_layout(); save(fig, "a3555_by_line.png", SRC + "。いちばん多い札から探す。山200通りの平均")

    # 図2：脇の中身の札の割合
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4)); S = out["side_share"]; ks = ["0", "0.1", "0.3", "0.5"]; x = np.arange(4)
    for ax, k, cols, ti in ((axes[0], "found", (BLUE, ORANGE, "white"), "見つかる割合（%）"), (axes[1], "other", ("white", PURPLE, "white"), "関係のない資料の割合（%）")):
        ec = BLUE if k == "found" else PURPLE
        for j, (l, lab) in enumerate(((0, "まとめない"), (2, "2回以上"), (10, "10回以上"))):
            v = [S[i][f"{k}_{l}"][0] for i in ks]; ax.bar(x + (j - 1) * .28, v, .26, color=cols[j], edgecolor=(ec if j == 0 else ORANGE if k == "found" else PURPLE), hatch="//" if j == 2 else None, lw=1.2, label=lab)
            for i, q in zip(x + (j - 1) * .28, v): ax.text(i, q + 1.5, t(q, 0), ha="center", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels(["0%\n（引きかえに\nならない例）", "10%", "30%\n（主な置き方）", "50%"], fontsize=9); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("脇の中身の札がまざる割合"); ax.set_title(ti, fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    fig.suptitle("脇の中身の札がなければ、まとめても関係のない資料は出ない", fontsize=12.5); fig.tight_layout(); save(fig, "a3555_side_share.png", SRC + "。いちばん多い札から探す")

    # 図3：置き方
    rowsf = [("主な置き方", out["main"], None)] + [("始めの1,000件だけ", out["fewer_docs"]["1000"], GRAY)] + [(k, v, GRAY) for k, v in out["variants"].items()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True); y = np.arange(len(rowsf))[::-1]
    for ax, k, c, ti in ((axes[0], "found", ORANGE, "見つかる割合（%）"), (axes[1], "other", PURPLE, "関係のない資料の割合（%）")):
        for i, (n, v, g) in zip(y, rowsf):
            a, b = v[f"{k}_2"][0], v[f"{k}_10"][0]; q = g or c; ax.plot([a, b], [i, i], color=LIGHT, lw=3, zorder=1); ax.plot(a, i, "o", color=q, ms=8); ax.plot(b, i, "o", mfc="white", mec=q, mew=1.6, ms=8); ax.text(a + 3, i, t(a), va="center", fontsize=8.5); ax.text(b - 3, i, t(b), va="center", ha="right", fontsize=8.5)
        ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel(ti)
    axes[0].set_yticks(y); axes[0].set_yticklabels([i[0] for i in rowsf], fontsize=9.5)
    fig.legend([plt.Line2D([], [], marker="o", ls="", color=INK, ms=8), plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=8)], ["2回以上でまとめる", "10回以上でまとめる"], frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(.55, .955))
    fig.suptitle("脇の中身の札が3割なら、流したどの置き方でも2回以上のほうが両方とも高い", fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .95)); save(fig, "a3555_by_setting.png", SRC + "。いちばん多い札から探す。灰色は置き方を変えた確かめ")
    print("done", round(time.time() - t0, 1), out["naive_pile1"])


if __name__ == "__main__":
    main()
