"""2928 平均の幅が18でも、表示の幅20で切られる見出しは何%か（見出しの切り詰め）"""
import json, time
from common import *

NO = 2928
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
FIELD_LEN = ((.1, 21.35), (.2, 21.0), (.35, 20.2), (.5, 18.85))       # 長さのばらつきと、平均の幅が約18になる中央値


def by_hand(f, m):
    """素朴な作り：1本ずつ字の幅を足す"""
    return [wide(letters(f, i)[0]) for i in range(m)]


def main():
    t0 = time.time(); f, c, w = prep(); out = {"field_check": field(f)}; k = f["kind"]; v = pct(w > 40)
    out["main"] = {"mean_width": mb(by_set(w / 2)), "median_width": float(q_inv(w, .5)) / 2, "sd_width": mb((w / 2).reshape(-1, PER_SET).std(1)), "width_10_90": [float(z) / 2 for z in q_inv(w, [.1, .9])],
                   "cut_%": mb(v), "cut_one_set_10_90": swing(v), "over_18_%": mb(pct(w > 36)), "mean_width_of_cut": mb(by_set(w / 2, w > 40)), "mean_width_of_not_cut": mb(by_set(w / 2, w <= 40))}
    out["by_kind"] = {KIND[j]: {"mean_width": mb(by_set(w / 2, k == j)), "cut_%": mb(pct(w > 40, k == j))} for j in range(3)}
    rows = [{"width": W, **cols("cut_%", mb(pct(w > 2 * W)))} for W in range(16, 41)]; write_csv(RES / "by_display_width.csv", rows)
    out["by_display_width_%"] = {str(r["width"]): [r["cut_%"], r["cut_%_lo"], r["cut_%_hi"]] for r in rows if r["width"] in (18, 20, 22, 24, 25, 26, 28, 32)}
    h = np.bincount(w, minlength=121); write_csv(DATA / "width_hist.csv", [{"width": i / 2, "headlines": int(x)} for i, x in enumerate(h) if x])
    m = 4000; same = by_hand(f, m) == (w[:m] / 2).tolist(); out["by_hand"] = {"headlines": m, "same": same}; assert same
    del f, c, w

    # 平均の幅を約18にそろえて、長さのばらつきを変える（20組ずつ）
    out["same_mean"] = {"sets": 20, "mixed": {}, "full_only": {}}; small = None; rs = []
    for sd, med in FIELD_LEN:
        F, _, x = prep(sets=20, sd=sd, median=med); q = {"median_chars": med, "mean_width": mb(by_set(x / 2)), "sd_width": mb((x / 2).reshape(-1, PER_SET).std(1)), "cut_%": mb(pct(x > 40)),
                                                          "by_kind": {KIND[j]: {"mean_width": mb(by_set(x / 2, F["kind"] == j)), "cut_%": mb(pct(x > 40, F["kind"] == j))} for j in range(3)}}
        out["same_mean"]["mixed"][str(sd)] = q
        if sd == .1: small = [np.bincount(x[F["kind"] == j], minlength=121) / len(x) * 100 for j in range(3)]
        F, _, x = prep(sets=20, sd=sd, median=18 / np.exp(sd * sd / 2), kind_p=(1, 0, 0)); p = {"median_chars": r4(18 / np.exp(sd * sd / 2)), "mean_width": mb(by_set(x / 2)), "sd_width": mb((x / 2).reshape(-1, PER_SET).std(1)), "cut_%": mb(pct(x > 40)), "at_10_chars_%": mb(pct(F["n"] == 10))}
        out["same_mean"]["full_only"][str(sd)] = p
        rs += [{"field": n, "length_sd": sd, **cols("mean_width", z["mean_width"]), **cols("sd_width", z["sd_width"]), **cols("cut_%", z["cut_%"])} for n, z in (("mixed", q), ("full_only", p))]
    write_csv(RES / "same_mean.csv", rs)
    write_csv(DATA / "width_hist_sd01.csv", [{"width": i / 2, **{n: r4(small[j][i]) for j, n in enumerate(("full_only_%", "mixed_%", "mostly_half_%"))}} for i in range(121) if sum(s[i] for s in small)])
    out["variants"] = {}
    for name, kw in ALT.items():
        x = prep(sets=20, **kw)[2]; out["variants"][name] = {"mean_width": mb(by_set(x / 2)), "cut_%": mb(pct(x > 40))}

    # 図1（幅1ごとにまとめる：幅 a を超え a＋1 以下）
    fig, ax = plt.subplots(figsize=(8.8, 4.2)); q = [h[2 * a + 1:2 * a + 3].sum() / 1e4 for a in range(4, 45)]; x = np.arange(4, 45) + .5
    ax.bar(x[:16], q[:16], color=PALE, width=.92, label="幅20に入る"); ax.bar(x[16:], q[16:], color=ORANGE, width=.92, label=f"幅20で切られる（{round_half_up(out['main']['cut_%'][0], 1)}%）")
    ax.axvline(20, color=INK, ls=":", lw=1.6); t = max(q); ax.text(20.3, t * 1.08, "表示の幅20", fontsize=10.5); a = out["main"]["mean_width"][0]
    ax.axvline(a, color=INK, ls="--", lw=1.1); ax.text(a - .3, t * 1.08, f"平均の幅{round_half_up(a, 1)}", fontsize=10.5, ha="right")
    ax.set_ylim(0, t * 1.2); ax.set_xlim(4, 45); ax.set_xlabel("見出し全体の幅（1ごと）"); ax.set_ylabel("見出しの割合（%）"); ax.legend(loc="center right", frameon=False, fontsize=10.5)
    ax.set_title("平均の幅が18でも、幅20を超える見出しは3割ある"); save(fig, "a2928_width_spread.png", SRC + "。100組をまとめた分かれ方、幅45を超える分は省く")

    # 図2
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); sd = [z for z, _ in FIELD_LEN]
    for n, col, t, dy in (("mixed", INK, "3種類のまざった場（全角だけ・まざる・半角が多い）", 1.6), ("full_only", BLUE, "全角だけの見出し", -3.2)):
        y = [out["same_mean"][n][str(z)]["cut_%"][0] for z in sd]; ax.plot(sd, y, color=col, marker="o", lw=2.2, label=t)
        for i, z in enumerate(y):
            ax.text(sd[i], z + dy, f"{round_half_up(z, 1)}", color=col, ha="center", fontsize=10.5)
    ax.set_ylim(0, 40); ax.set_xlim(.05, .55); ax.set_xticks(sd); ax.set_xlabel("長さ（字数）のばらつき"); ax.set_ylabel("幅20で切られる割合（%）"); ax.legend(loc="lower right", frameon=False, fontsize=10.5)
    ax.set_title("平均の幅を約18にそろえても、全角だけの見出しなら切られる割合は大きく動く", fontsize=12.5); save(fig, "a2928_same_mean.png", SRC + "。20組ずつの平均")

    # 図3
    fig, axs = plt.subplots(3, 1, figsize=(8.6, 5.2), sharex=True, sharey=True); g = out["same_mean"]["mixed"]["0.1"]["by_kind"]
    for j, ax in enumerate(axs):
        s = [small[j][2 * a + 1:2 * a + 3].sum() / small[j].sum() * 100 for a in range(4, 34)]; ax.bar(np.arange(4, 34) + .5, s, color=(BLUE, ORANGE, GRAY)[j], width=.92, label=KIND[j]); ax.axvline(20, color=INK, ls=":", lw=1.6); ax.legend(loc="upper left", frameon=False, fontsize=10.5)
        z = g[KIND[j]]; ax.text(25.2, 13, f"平均の幅 {round_half_up(z['mean_width'][0], 1)}\n幅20で切られる {round_half_up(z['cut_%'][0], 1)}%", fontsize=10.5, va="center")
    axs[0].set_ylim(0, 23); axs[0].text(20.25, 20.4, "表示の幅20", fontsize=10); axs[1].set_ylabel("その種類の中の割合（%）"); axs[2].set_xlabel("見出し全体の幅（1ごと）"); axs[0].set_title("長さをほぼそろえても（ばらつき0.1）、種類ごとに幅が離れている")
    fig.tight_layout(); save(fig, "a2928_kinds_apart.png", SRC + "。長さのばらつき0.1、20組をまとめた分かれ方")
    finish(out, t0)


if __name__ == "__main__":
    main()
