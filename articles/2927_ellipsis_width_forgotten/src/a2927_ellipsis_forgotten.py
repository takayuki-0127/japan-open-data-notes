"""2927 末尾の「…」の幅を数え忘れたときに、はみ出す見出しの本数と量（見出しの切り詰め）"""
import json, time
from common import *

NO = 2927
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


def forget(f, c, w, lb, W=20):
    """「…」の幅を数え忘れて切る。返り値：切られるか、「…」を入れた幅（幅で切る）、同じく（語の切れ目まで戻す）、残る字数2通り"""
    cut = w > 2 * W; k = keep_width(c, 2 * W); r = at(lb, k)
    return cut, at(c, k).astype(int) + 2, at(c, r).astype(int) + 2, k, r


def by_hand(f, m, W):
    """素朴な作り：1本ずつ、幅 W まで字を入れてから「…」を足す"""
    out = []
    for i in range(m):
        s, ends = letters(f, i)
        if wide(s) <= W:
            out.append(None); continue
        k = 0
        while wide(s[:k + 1]) <= W:
            k += 1
        r = max([e for e in ends if e <= k], default=0)
        out.append((wide(s[:k]) + 1, wide(s[:r]) + 1))
    return out


def draw(ax, y, s, x0=0.):
    """見出しの字を、幅のとおりの箱で並べる"""
    x = x0
    for z in s:
        d = .5 if z == HALF else 1.
        ax.add_patch(plt.Rectangle((x, y), d, .62, fc="white", ec=INK, lw=.9)); ax.text(x + d / 2, y + .31, "" if z == 0 else {FULL: "○", HALF: "o", SYM: "・"}[z], ha="center", va="center", fontsize=9); x += d
    return x


def main():
    t0 = time.time(); f, c, w = prep(); out = {"field_check": field(f)}; lb = last_break(f); kind = f["kind"]
    out["widths"], rows, hand = {}, [], {}
    for W in WIDTHS:
        cut, d, db, k, r = forget(f, c, w, lb, W); o, ob = cut & (d > 2 * W), cut & (db > 2 * W); a, b = PER_SET * by_set(o), PER_SET * by_set(ob)
        assert (o == cut).all(); hand[W] = (cut, d, db)
        g = at(c, keep_width(c, 2 * (W - 1))).astype(int) + 2                          # 「…」を数えて切ったとき
        t = {"cut_width_per_10000": mb(a), "cut_width_one_set_10_90": swing(a), "same_as_all_cut": bool((o == cut).all()), "back_per_10000": mb(b), "back_one_set_10_90": swing(b), "back_of_cut_%": mb(pct(ob, cut)),
             "less_by_back_per_10000": mb(a - b), "set1": {"cut_width": int(o[:PER_SET].sum()), "back": int(ob[:PER_SET].sum())},
             "over_1_%": mb(pct(d == 2 * W + 2, cut)), "over_half_%": mb(pct(d == 2 * W + 1, cut)), "over_mean": mb(by_set((d - 2 * W) / 2, cut)),
             "back_over_1_of_cut_%": mb(pct(db == 2 * W + 2, cut)), "back_over_half_of_cut_%": mb(pct(db == 2 * W + 1, cut)),
             "back_exact_break_of_cut_%": mb(pct(r == k, cut)), "back_exact_1_of_cut_%": mb(pct((r == k) & (db == 2 * W + 2), cut)), "back_unused_width_when_fits": mb(by_set((2 * W - db) / 2, cut & ~ob)), "back_nothing_left_of_cut_%": mb(pct(r == 0, cut)),
             "counted_over": int((cut & (g > 2 * W)).sum())}
        out["widths"][str(W)] = t
        rows.append({"width": W, **cols("cut_width_per_10000", t["cut_width_per_10000"]), **cols("back_per_10000", t["back_per_10000"]), **cols("back_of_cut_%", t["back_of_cut_%"]), **cols("over_1_%", t["over_1_%"]), **cols("over_half_%", t["over_half_%"])})
    write_csv(RES / "by_width.csv", rows)
    cut, d, db = hand[20]
    out["over_by_kind"] = {KIND[j]: {"over_1_%": mb(pct(d == 42, cut & (kind == j))), "over_half_%": mb(pct(d == 41, cut & (kind == j))), "back_of_cut_%": mb(pct(db > 40, cut & (kind == j)))} for j in range(3)}
    write_csv(DATA / "back_width_20.csv", [{"shown_width": x / 2, "cut_width_%": r4(100 * (d[cut] == x).mean()), "back_%": r4(100 * (db[cut] == x).mean())} for x in range(int(db[cut].min()), 43)])

    m = 4000; same = all(by_hand(f, m, W) == [(a[1][i] / 2, a[2][i] / 2) if a[0][i] else None for i in range(m)] for W, a in hand.items())
    out["by_hand"] = {"headlines": m, "same": same}; assert same

    # 図に使う1本：語の途中で切れ、戻すと「…」が入る見出しのうち、いちばん前のもの
    cut, d, db, k, r = forget(f, c, w, lb); half = (f["ch"] == HALF).any(1); i = int(np.flatnonzero(cut & (d == 42) & (db <= 40) & (db >= 35) & half & (w <= 56))[0])
    s, _ = letters(f, i); ex = (s, int(k[i]), int(r[i])); g = int(keep_width(c[i:i + 1], 38)[0])
    out["example"] = {"headline_no": i + 1, "width": float(w[i]) / 2, "kept_chars": ex[1], "shown_width": d[i] / 2, "back_chars": ex[2], "back_shown_width": db[i] / 2, "counted_chars": g}
    del f, c, w, lb, hand

    out["variants"] = {}
    for name, kw in ALT.items():
        F = prep(sets=20, **kw); u = forget(*F, last_break(F[0]))
        out["variants"][name] = {"mean_width": mb(by_set(F[2] / 2)), "cut_width_per_10000": mb(PER_SET * by_set(u[0] & (u[1] > 40))), "back_per_10000": mb(PER_SET * by_set(u[0] & (u[2] > 40))), "back_of_cut_%": mb(pct(u[2] > 40, u[0]))}

    # 図1
    fig, ax = plt.subplots(figsize=(9.6, 3.9)); lines = (("もとの見出し", s, None), ("数え忘れて、幅で切る", s[:ex[1]], ORANGE), ("数え忘れて、\n語の切れ目まで戻す", s[:ex[2]], BLUE), ("「…」を数えて、幅で切る", s[:g], GRAY))
    for j, (t, q, col) in enumerate(lines):
        y = 3 - j; x = draw(ax, y, q); ax.text(-.4, y + .31, t, ha="right", va="center", fontsize=10.5)
        if col:
            ax.add_patch(plt.Rectangle((x, y), 1, .62, fc=col, ec=INK, lw=.9)); ax.text(x + .5, y + .31, "…", ha="center", va="center", fontsize=11, color="white")
            z = x + 1; ax.text(max(z, 20) + .4, y + .31, f"幅{z:g}" + ("　はみ出す" if z > 20 else ""), va="center", fontsize=10.5)
        else:
            ax.text(x + .4, y + .31, f"幅{x:g}", va="center", fontsize=10.5)
    ax.plot([20, 20], [-.25, 3.85], color=INK, ls=":", lw=1.6); ax.text(20, 3.92, "表示の幅20", ha="center", fontsize=10.5)
    ax.set_xlim(-.2, 29.5); ax.set_ylim(-.35, 4.25); ax.axis("off"); ax.set_title("「…」の幅1を数え忘れると、切った見出しが表示の幅を超える", y=1.03)
    save(fig, "a2927_example.png", SRC + "。○は全角（幅1）、o は半角（幅0.5）、・は記号（幅1）。場の中の1本", y=.03)

    # 図2
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); X = np.arange(3)
    for z, n, col, t in ((-.19, "cut_width_per_10000", ORANGE, "幅で切る（切られた見出しの全部）"), (.19, "back_per_10000", BLUE, "語の切れ目まで戻す")):
        v = [out["widths"][str(W)][n][0] for W in WIDTHS]; ax.bar(X + z, v, color=col, width=.36, label=t)
        for i in range(3):
            ax.text(i + z, v[i] + 110, f"{round_half_up(v[i], 0):,.0f}本", ha="center", fontsize=10.5)
    ax.set_xticks(X); ax.set_xticklabels([f"幅{W}" for W in WIDTHS]); ax.set_ylim(0, 8600); ax.set_xlabel("表示の幅"); ax.set_ylabel("はみ出す見出し（10,000本のうち）"); ax.legend(frameon=False, fontsize=10.5)
    ax.set_title("「…」を数え忘れても、語の切れ目まで戻すと、はみ出しは約2割に減る"); save(fig, "a2927_overflow_count.png", SRC + "。どちらも「…」の幅を数え忘れた決まり、100組の平均")

    # 図3
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"width_ratios": [1, 1.25]}); ax = axs[0]
    a = [out["over_by_kind"][z]["over_1_%"][0] for z in KIND]; b = [out["over_by_kind"][z]["over_half_%"][0] for z in KIND]
    ax.bar(X, a, color="#c94f1e", width=.6, label="1はみ出す"); ax.bar(X, b, bottom=a, color="#f6b79c", width=.6, label="0.5はみ出す")
    for i in range(3):
        ax.text(i, a[i] / 2, f"{round_half_up(a[i], 1)}%", ha="center", color="white", fontsize=10.5)
        if b[i]: ax.text(i, a[i] + b[i] / 2, f"{round_half_up(b[i], 1)}%", ha="center", va="center", fontsize=10.5)
    ax.set_xticks(X); ax.set_xticklabels(KIND); ax.set_ylim(0, 100); ax.set_ylabel("切られた見出しのうち（%）"); ax.set_title("幅で切る：はみ出す量", fontsize=12); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2, frameon=False, fontsize=10)
    ax = axs[1]; x = np.arange(28, 43); v = np.array([100 * (db[cut] == z).mean() for z in x]); ax.bar(x / 2, v, color=BLUE, width=.42, label="語の切れ目まで戻す")
    ax.axvline(20.25, color=INK, ls=":", lw=1.6); ax.text(20.32, v.max() * 1.12, "ここから\nはみ出す", fontsize=10, va="center"); ax.set_ylim(0, v.max() * 1.25); ax.set_xticks(range(14, 22)); ax.set_xlim(13.6, 21.9)
    ax.set_xlabel("「…」を入れた幅（14未満は省く）"); ax.set_ylabel("切られた見出しのうち（%）"); ax.set_title("語の切れ目まで戻す：「…」を入れた幅", fontsize=12); ax.legend(loc="upper left", frameon=False, fontsize=10)
    fig.tight_layout(); save(fig, "a2927_overflow_amount.png", SRC + "。表示の幅20、「…」の幅を数え忘れた決まり、100組", y=-.03)
    finish(out, t0)


if __name__ == "__main__":
    main()
