"""2933 画面の3通りの大きさで切られる割合を単純に平均した値と、小さい画面での割合の差（見出しの切り詰め）"""
import json, time
from common import *

NO = 2933
SRC = f"出典：作成者が置いた架空の見出し（記事{NO}、乱数の種 2925）"
KINDS = ("全角だけ", "まざる", "半角が多い")
ALT = {"長さのばらつき0.25": dict(sd=.25), "長さのばらつき0.45": dict(sd=.45), "全角だけの見出し1割": dict(kind_p=(.1, .6, .3)),
       "全角だけの見出し5割": dict(kind_p=(.5, .4, .1)), "語が短い（全角1〜6字）": dict(full_len=((1, 3, .5), (4, 6, .5))),
       "語が長い（7字以上4割）": dict(full_len=((1, 3, .25), (4, 6, .35), (7, 10, .25), (11, 15, .15)))}
REMADE = (292501, 292502, 292503)


def R(x, nd=4):
    return round_half_up(x, nd)


def band(v):
    """組ごとの値から［平均, 下, 上］（散らばりの幅）"""
    return [R(z) for z in mean_band(v)]


def spread(v):
    """10,000本の1組を1回数えたときの振れ（10%点〜90%点）"""
    return [R(z) for z in q_inv(v, [.1, .9])]


def pct(x, where=None):
    return 100 * by_set(x, where)


def num(x):
    return PER_SET * by_set(x)


def prep(**kw):
    f = make_field(**kw); c, w = cum_width(f)
    return f, c, w


def field(f):
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check(f))
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def flat(name, b):
    return dict(zip((name, name + "_low", name + "_high"), b))


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))


SHARES = ((6, 3, 1), (5, 3, 2), (7, 2, 1), (4, 3, 3))      # 見る人の割合（小・中・大、合わせて10）
SCREEN = ("小（幅12）", "中（幅20）", "大（幅32）")
COL = (BLUE, ORANGE, GRAY)


def cuts(w):
    """3通りの画面で切られる割合（％）［3×組の数］"""
    return np.array([pct(w > 2 * W) for W in WIDTHS])


def three(g, share=SHARES[0]):
    """小さい画面・単純な平均・重みを付けた平均と、その差"""
    m = g.mean(0); t = np.tensordot(np.array(share) / 10, g, 1)
    return {"small_%": band(g[0]), "plain_mean_%": band(m), "small_minus_plain_pt": band(g[0] - m), "weighted_%": band(t), "small_minus_weighted_pt": band(g[0] - t), "weighted_minus_plain_pt": band(t - m)}


def naive(f, m=2000):
    """別の作り：1本ずつ字の幅を足し、3つの画面で切られるかを数える（合わない数を返す）"""
    _, w = cum_width(f); bad = 0
    for i in range(m):
        s = sum({1: 1.0, 2: .5, 3: 1.0}[int(v)] for v in f["ch"][i, :f["n"][i]])
        bad += sum((s > W) != bool(w[i] > 2 * W) for W in WIDTHS)
    return bad


def main():
    t0 = time.time(); f, c, w = prep(); out = {"field_check": field(f), "naive_2000_mismatch": naive(f)}
    g = cuts(w); m = g.mean(0)
    out["screens_%"] = {str(W): band(g[i]) for i, W in enumerate(WIDTHS)}
    out["main"] = three(g); out["main"]["plain_lower_than_small_%"] = band(100 * (1 - m / g[0])); out["main"]["small_minus_plain_spread"] = spread(g[0] - m)
    out["main"]["plain_minus_middle_pt"] = band(m - g[1])
    sh = [{"share": ":".join(map(str, s)), **flat("weighted_%", three(g, s)["weighted_%"]), **flat("weighted_minus_plain_pt", three(g, s)["weighted_minus_plain_pt"]), **flat("small_minus_weighted_pt", three(g, s)["small_minus_weighted_pt"]),
           **{f"part_{W}_pt": R(s[i] / 10 * g[i].mean()) for i, W in enumerate(WIDTHS)}} for s in SHARES]
    write_csv(RES / "viewer_shares.csv", sh); out["viewer_shares"] = sh
    # 平均の値になる表示の幅：幅を0.5ずつ動かして、切られる割合が平均より上から下に変わる所
    ws = [{"width": x / 2, "cut_%": R(100 * (w > x).mean())} for x in range(24, 65)]; write_csv(DATA / "cut_by_width.csv", ws)
    out["width_of_mean"] = {k: [max(z["width"] for z in ws if z["cut_%"] >= v), min(z["width"] for z in ws if z["cut_%"] < v)] for k, v in (("plain", out["main"]["plain_mean_%"][0]), ("weighted", out["main"]["weighted_%"][0]))}
    out["by_kind"] = {n: {**{f"width{W}_%": band(pct(w > 2 * W, f["kind"] == k)) for W in WIDTHS}, **three(np.array([pct(w > 2 * W, f["kind"] == k) for W in WIDTHS]))} for k, n in enumerate(KINDS)}
    rows = [{"case": "主な場", "sets": SETS, **{k2: v2 for k, v in three(g).items() for k2, v2 in flat(k, v).items()}}]
    for k, kw in ALT.items():
        rows.append({"case": k, "sets": 20, **{k2: v2 for a, v in three(cuts(prep(sets=20, **kw)[2])).items() for k2, v2 in flat(a, v).items()}})
    write_csv(RES / "variants.csv", rows); out["variants"] = rows
    out["remade_fields"] = {str(s): three(cuts(prep(seed=s, sets=30)[2])) for s in REMADE}
    dump(out)

    v = [out["screens_%"][str(W)][0] for W in WIDTHS]; pl, we = out["main"]["plain_mean_%"][0], out["main"]["weighted_%"][0]
    # 図1：3つの画面と2つの平均
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.bar(range(3), v, color=COL, width=.6)
    for i, z in enumerate(v): ax.text(i, z + 1.2, f"{R(z, 1)}%", ha="center", fontsize=11)
    ax.axhline(we, color=INK, lw=1.4, label=f"見る人の割合で重みを付けた平均 {R(we, 1)}%"); ax.axhline(pl, color=INK, lw=1.6, ls=":", label=f"単純な平均 {R(pl, 1)}%")
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{n}\n見る人の{s}割" for n, s in zip(SCREEN, SHARES[0])]); ax.set_ylim(0, 100); ax.set_xlim(-.5, 2.5); ax.set_ylabel("切られる見出しの割合（％）")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("どちらの平均も、見る人の多い小さい画面の値には届かない"); save(fig, "a2933_screens_and_means.png", SRC)

    # 図2：重みを付けた平均の中身
    fig, ax = plt.subplots(figsize=(9, 4.4)); lab = [f"単純な平均\n（重みなし）"] + [f"見る人 {z['share']}" for z in sh]; parts = [[x / 3 for x in v]] + [[z[f"part_{W}_pt"] for W in WIDTHS] for z in sh]
    for i, p in enumerate(parts):
        x = 0
        for j, q in enumerate(p):
            ax.barh(i, q, left=x, color=COL[j], height=.56, edgecolor="white", label=f"{SCREEN[j]}の分" if i == 0 else None)
            if q > 3: ax.text(x + q / 2, i, f"{R(q, 1)}", ha="center", va="center", color="white" if j < 2 else INK, fontsize=10)
            x += q
        ax.text(x + .8, i, f"{R(x, 1)}%", va="center", fontsize=11)
    ax.axvline(v[0], color=INK, lw=1.3, ls="--", label=f"小さい画面だけの値 {R(v[0], 1)}%"); ax.set_yticks(range(5)); ax.set_yticklabels(lab); ax.invert_yaxis(); ax.set_xlim(0, 85); ax.set_xlabel("切られる見出しの割合の平均（％）")
    ax.legend(frameon=False, ncol=4, fontsize=9.5, columnspacing=1.2, handletextpad=.5, loc="upper center", bbox_to_anchor=(.43, -.16)); ax.set_title("小さい画面を見る人が7割でも、平均は小さい画面の値より低い"); save(fig, "a2933_weighted_parts.png", SRC, y=-.1)

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, z in enumerate(rows):
        a, b, d = z["plain_mean_%"], z["small_%"], z["weighted_%"]; ax.plot([a, b], [i, i], color="#d5d4ce", lw=3, zorder=1)
        ax.scatter(a, i, s=60, facecolor="white", edgecolor=INK, zorder=3, label="単純な平均" if i == 0 else None); ax.scatter(d, i, s=60, color=INK, marker="D", zorder=3, label="重みを付けた平均（6:3:1）" if i == 0 else None); ax.scatter(b, i, s=60, color=BLUE, zorder=3, label="小さい画面（幅12）" if i == 0 else None)
        ax.text(b + 1.8, i, f"単純な平均との差 {R(z['small_minus_plain_pt'], 1)}ポイント", va="center", fontsize=10)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([z["case"] for z in rows]); ax.invert_yaxis(); ax.set_xlim(20, 112); ax.set_xticks(range(20, 101, 20)); ax.set_xlabel("切られる見出しの割合（％）")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.42, -.14)); ax.set_title("長さや字のまざり方を変えても、単純な平均は34〜45ポイント低い"); save(fig, "a2933_variants.png", SRC + "。主な場は100組、ほかは20組", y=-.1)
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
