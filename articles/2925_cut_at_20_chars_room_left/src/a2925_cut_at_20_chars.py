"""2925 表示の幅20で文字数の20字で切ると、幅に入るのに切られる見出しは何%か（見出しの切り詰め）"""
import json, time
from common import *

NO = 2925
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


PALE = "#dcdbd5"


def cut_chars(f, c, w, N=20, W=20):
    """文字数の N 字で切る。返り値：半角のまざる見出しか、切られるか、幅 W に入るのに切られるか、画面に出る幅（「…」も入れる）"""
    half = (f["ch"] == HALF).any(1); cut = f["n"] > N
    shown = np.where(cut, at(c, np.where(cut, N - 1, 1)).astype(int) + 2, w.astype(int))   # 「…」も1字と数え、前の N−1 字を残す
    return half, cut, cut & (w <= 2 * W), shown


def by_hand(f, m):
    """素朴な作り：1本ずつ字の並びをたどる"""
    out = []
    for i in range(m):
        s, _ = letters(f, i); cut = len(s) > 20
        out.append((HALF in s, cut, cut and wide(s) <= 20, wide(s[:19]) + 1 if cut else wide(s)))
    return out


def main():
    t0 = time.time(); f, c, w = prep(); out = {"field_check": field(f)}
    half, cut, fit, shown = cut_chars(f, c, w); room = cut & (shown < 40); v = pct(fit, half); k = f["kind"]
    assert (shown <= 40).all() and not (~cut & (w > 40)).any()
    out["main"] = {"half_share_%": mb(pct(half)), "cut_%": mb(pct(cut, half)), "needless_%": mb(v), "needless_one_set_10_90": swing(v),
                   "needless_of_cut_%": mb(pct(fit, half & cut)), "needed_%": mb(pct(cut & ~fit, half)), "not_cut_%": mb(pct(~cut, half)),
                   "needless_of_all_%": mb(pct(fit)), "cut_by_chars_all_%": mb(pct(cut)), "cut_by_width_all_%": mb(pct(w > 40))}
    out["room_left"] = {"of_half_%": mb(pct(room, half)), "of_cut_%": mb(pct(room, half & cut)), "mean_unused_width": mb(by_set((40 - shown) / 2, half & cut))}
    out["by_design"] = {"wider_than_20_after_cut": int((shown > 40).sum()), "wide_but_not_cut": int((~cut & (w > 40)).sum()), "full_only_needless": int((fit & ~half).sum())}
    parts = [{"group": g, **cols("not_cut_%", mb(pct(~cut, h))), **cols("needed_%", mb(pct(cut & ~fit, h))), **cols("needless_%", mb(pct(fit, h)))}
             for g, h in (("半角のまざる見出し", half), ("そのうち種類がまざる", half & (k == 1)), ("そのうち種類が半角が多い", half & (k == 2)))]
    write_csv(RES / "by_kind.csv", parts); out["by_kind_needless_%"] = {p["group"]: [p["needless_%"], p["needless_%_lo"], p["needless_%_hi"]] for p in parts}
    out["mixed_kind_without_half_%"] = mb(pct(~half, k == 1))
    out["same_number"] = {}
    for N in (12, 32):
        h, _, fi, _ = cut_chars(f, c, w, N, N); out["same_number"][f"{N}"] = mb(pct(fi, h))

    # 切る字数を増やす（表示の幅は20のまま）
    rows = []
    for N in range(20, 33):
        h, _, fi, sh = cut_chars(f, c, w, N, 20); o = sh > 40
        rows.append({"cut_chars": N, **cols("needless_of_half_%", mb(pct(fi, h))), **cols("needless_of_all_%", mb(pct(fi))), **cols("wider_than_20_of_all_%", mb(pct(o))), **cols("either_of_all_%", mb(pct(fi | o)))})
    write_csv(DATA / "by_cut_chars.csv", rows)
    pick = lambda r, n: [r[n], r[n + "_lo"], r[n + "_hi"]]
    out["by_cut_chars"] = {str(r["cut_chars"]): {n: pick(r, n) for n in ("needless_of_half_%", "needless_of_all_%", "wider_than_20_of_all_%", "either_of_all_%")} for r in rows if r["cut_chars"] in (20, 22, 25, 28, 32)}

    # 余りの幅の分かれ方
    u = (40 - shown)[half & cut]; h = np.bincount(u, minlength=20)
    write_csv(DATA / "unused_width.csv", [{"unused_width": i / 2, "headlines": int(x), "share_%": r4(100 * x / len(u))} for i, x in enumerate(h)])

    # 別の作りとの照らし合わせ
    m = 4000; same = by_hand(f, m) == [(bool(half[i]), bool(cut[i]), bool(fit[i]), shown[i] / 2) for i in range(m)]
    out["by_hand"] = {"headlines": m, "same": same}; assert same
    del f, c, w

    # 置き方を変えた確かめ（20組）
    out["variants"] = {}
    for name, kw in ALT.items():
        g = prep(sets=20, **kw); h2, _, fi, _ = cut_chars(*g)
        out["variants"][name] = {"mean_width": mb(by_set(g[2] / 2)), "needless_%": mb(pct(fi, h2))}

    # 図1
    fig, ax = plt.subplots(figsize=(8.8, 3.9)); y = np.arange(3)[::-1]; left = np.zeros(3)
    for n, col, t, tc in (("not_cut_%", PALE, "切られない（20字以内）", INK), ("needed_%", BLUE, "幅で切っても切られる", "white"), ("needless_%", ORANGE, "幅20に入るのに切られる", "white")):
        v = np.array([p[n] for p in parts]); ax.barh(y, v, left=left, color=col, label=t, height=.6)
        for j in range(3):
            ax.text(left[j] + v[j] / 2, y[j], f"{round_half_up(v[j], 1)}%", ha="center", va="center", color=tc, fontsize=11)
        left += v
    ax.set_yticks(y); ax.set_yticklabels(["半角のまざる\n見出しの全部", "うち、種類が\n「まざる」", "うち、種類が\n「半角が多い」"]); ax.set_xlim(0, 100); ax.set_xlabel("見出しの割合（%）")
    ax.legend(loc="upper center", bbox_to_anchor=(.45, -.2), ncol=3, frameon=False, fontsize=10)
    ax.set_title("20字で切ると、幅20に入る見出しまで切られる"); save(fig, "a2925_needless_cut.png", SRC + "。表示の幅20、100組の平均", y=-.17)

    # 図2
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True); x = [r["cut_chars"] for r in rows]
    for ax, n, t in ((axs[0], "needless_of_all_%", "幅20に入るのに切られる"), (axs[1], "wider_than_20_of_all_%", "幅20をはみ出す")):
        v = [r[n] for r in rows]; ax.bar(x, v, color=ORANGE, width=.7, label="文字数で切る決まり"); ax.set_title(t); ax.set_xlabel("何字で切るか（字）"); ax.set_xticks(range(20, 33, 2))
        ax.plot([19.5, 32.5], [0, 0], color=BLUE, lw=3, clip_on=False, label="幅で切る決まり（作りどおり0%）", zorder=4)
        for N in (20, 25, 28, 32):
            ax.text(N, v[N - 20] + .5, f"{round_half_up(v[N - 20], 1)}", ha="center", fontsize=9.5)
    axs[0].set_ylabel("全部の見出しに対する割合（%）"); axs[0].set_ylim(0, 35); axs[0].legend(loc="upper right", frameon=False, fontsize=10)
    fig.suptitle("切る字数を増やすと、切りすぎが減るかわりに、はみ出しが増える", fontsize=13, y=1.02); fig.tight_layout()
    save(fig, "a2925_more_chars.png", SRC + "。表示の幅は20のまま、100組の平均")

    # 図3
    fig, ax = plt.subplots(figsize=(8.6, 4)); s = 100 * h / len(u); ax.bar(np.arange(20) / 2, s, width=.42, color=ORANGE, label="20字で切られた、半角のまざる見出し")
    m0 = out["room_left"]["mean_unused_width"][0]; ax.axvline(m0, color=INK, ls="--", lw=1.1); ax.text(m0 + .12, s.max() * 1.04, f"平均 {round_half_up(m0, 2)}", fontsize=10.5)
    ax.set_ylim(0, s.max() * 1.25); ax.set_xticks(range(10)); ax.set_xlabel("切って「…」を付けたあとに使わない幅（全角の1字＝1）"); ax.set_ylabel("割合（%）"); ax.legend(loc="upper right", frameon=False, fontsize=10)
    ax.set_title("20字で切った見出しは、幅20のうち平均で5近くを使わない"); save(fig, "a2925_unused_width.png", SRC + "。表示の幅20、100組をまとめた分かれ方")
    finish(out, t0)


if __name__ == "__main__":
    main()
