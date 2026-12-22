"""3034 手本を1,000字から40,000字に増やすと、両隣から補った字の当たる割合は何ポイント上がり、どこで鈍るか（欠け文字の補い）

同じ手本の頭から500〜40,000字を使って表を作り、同じ10万か所の欠けを補う。この場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_table, count_book, book_table, blank_runs, find_blanks, chances, ceiling, hit, per_set, rate_band, diff_band, times_band, rounded,
                    round_half_up, field_check, save, FIELD_EXPECTED, DATA, RES, BLUE, ORANGE, INK)

NO = 3034
SRC = "出典：作成者が置いた架空のデータ（記事3034）。"
LENS = (500, 1000, 2000, 4000, 5000, 10000, 20000, 40000)
TWICE = ((500, 1000), (1000, 2000), (2000, 4000), (5000, 10000), (10000, 20000), (20000, 40000))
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


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); Q, X, book = f["Q"], f["doc"], f["book"]; n = len(X); m = blank_runs(n); B = find_blanks(X, m)
    s, a, b, tr = B["s"], B["a"], B["b"], B["true"]
    H, HF, rows = {}, {}, []
    for L in LENS:
        c1, c2 = count_book(book[:, :L]); t = make_table(c1, c2)
        ok = chances(B, *t).argmax(1) == tr
        H[L] = per_set(ok, B, n); HF[L] = hit(X, m, t, "front")
        seen = (c2[s, a, tr] > 0) & (c2[s, tr, b] > 0)          # 本当の字と両隣の2組が、どちらも手本に1回以上出てくる欠け
        zs, zn = per_set(seen * 1., B, n)[0], per_set(~seen * 1., B, n)[0]
        r = {"length": L, "both": share(*H[L]), "front": share(*HF[L]), "pairs_not_in_book_pct": float(100 * (Q * (c2 == 0)).sum((1, 2)).mean()), "kinds_not_in_book_pct": float(100 * (c2 == 0).mean()),
             "seen_pct": share(zs, H[L][1]), "hit_seen": share(per_set(ok & seen, B, n)[0], zs), "hit_unseen": share(per_set(ok & ~seen, B, n)[0], zn)}
        rows.append(r)
    out["by_length"] = rows
    out["main"] = {"up_all": gap(H[40000], H[1000]), "up_to_5000": gap(H[5000], H[1000]), "up_after_5000": gap(H[40000], H[5000]), "ceiling": 100 * ceiling(Q)[0],
                   "share_of_up_to_5000_pct": 100 * float((H[5000][0].sum() - H[1000][0].sum()) / (H[40000][0].sum() - H[1000][0].sum())),
                   "sets_up": int((H[40000][0] > H[1000][0]).sum()), "blanks": int(len(s))}
    out["main"]["left_to_ceiling"] = out["main"]["ceiling"] - rows[-1]["both"][0]
    out["twice"] = [{"from": u, "to": v, "both": gap(H[v], H[u]), "front": gap(HF[v], HF[u])} for u, v in TWICE]
    out["front_up_all"] = gap(HF[40000], HF[1000])
    out["smooth"] = []
    for k in (1., 20.):
        g = {L: hit(X, m, book_table(book, L, k)) for L in (1000, 5000, 40000)}
        out["smooth"].append({"smooth": k, **{f"hit_{L}": share(*g[L]) for L in g}, "up_all": gap(g[40000], g[1000]), "up_to_5000": gap(g[5000], g[1000])})
    del f, book, X
    out["other_fields"] = []
    for kind, v, seed, y in other_fields():
        k = blank_runs(100); g = {L: hit(y["doc"], k, book_table(y["book"], L)) for L in (1000, 5000, 40000)}
        out["other_fields"].append({"kind": kind, "value": v, "seed": seed, **{f"hit_{L}": share(*g[L])[0] for L in g}, **flat("up_all", gap(g[40000], g[1000])), **flat("up_to_5000", gap(g[5000], g[1000])),
                                    **flat("up_after_5000", gap(g[40000], g[5000])), "ceiling": 100 * ceiling(y["Q"])[0]})
        del y
    out["remake_range"] = {k: spread(out["other_fields"], k) for k in ("hit_1000", "hit_5000", "hit_40000", "up_all", "up_to_5000", "up_after_5000", "ceiling")}
    (RES / "a3034_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_length.csv", [{"length": r["length"], **flat("both", r["both"]), **flat("front", r["front"]), "pairs_not_in_book_pct": r["pairs_not_in_book_pct"], **flat("seen_pct", r["seen_pct"]),
                                       **flat("hit_seen", r["hit_seen"]), **flat("hit_unseen", r["hit_unseen"])} for r in rows])
    write_csv(RES / "other_fields.csv", out["other_fields"])
    write_csv(DATA / "by_set.csv", [{"set": i + 1, "blanks": int(H[500][1][i]), **{f"hit_{L}": int(H[L][0][i]) for L in LENS}} for i in range(n)])

    # ---- 図1：手本の長さと当たり ----
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axhline(out["main"]["ceiling"], color=INK, ls=":", lw=1.3, label="上限（置いた表そのものを使う、式の値）")
    for k, col, mk, nm in (("both", BLUE, "o", "両隣から補う"), ("front", ORANGE, "s", "前の字だけから補う")):
        ax.plot(LENS, [r[k][0] for r in rows], color=col, marker=mk, label=nm)
        for r in rows:
            ax.plot([r["length"]] * 2, r[k][1:], color=INK, lw=1)
            if r["length"] != 4000:
                ax.text(r["length"], r[k][0] - 5, num(r[k][0], 1), ha="center", fontsize=9)
    ax.set_xscale("log"); ax.set_xticks(LENS); ax.set_xticklabels(["500", "1,000", "2,000", "4,000", "\n5,000", "10,000", "20,000", "40,000"]); ax.minorticks_off()
    ax.set_ylim(0, 92); ax.set_xlabel("手本の長さ（字、倍々の目もり）"); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("手本を増やすと当たりは上がり、長くなるほど上がり方が小さくなる")
    save(fig, "a3034_hit_by_length.png", SRC + "10万か所。細い縦線は、200組から出した95%の幅", y=-.06)

    # ---- 図2：2倍にして上がる分 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); w = .38
    for d, k, col, nm in ((-w / 2, "both", BLUE, "両隣から補う"), (w / 2, "front", ORANGE, "前の字だけから補う")):
        for i, r in enumerate(out["twice"]):
            v = r[k]; ax.bar(i + d, v[0], width=w, color=col, label=nm if i == 0 else None); ax.plot([i + d] * 2, v[1:], color=INK, lw=1.2)
            ax.text(i + d, v[2] + .12, num(v[0]), ha="center", fontsize=9)
    ax.set_xticks(range(len(TWICE))); ax.set_xticklabels([f"{u:,}→\n{v:,}字" for u, v in TWICE]); ax.set_ylim(0, 7.8); ax.set_ylabel("当たる割合の上がり（ポイント）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("手本を2倍にして上がる分は、長くなるほど小さい")
    save(fig, "a3034_gain_per_doubling.png", SRC + "細い縦線は95%の幅")

    # ---- 図3：手本にない組 ----
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.4)); xs = range(len(LENS)); lab = [f"{L:,}" for L in LENS]
    ax[0].bar(xs, [100 - r["seen_pct"][0] for r in rows], color=BLUE, width=.62, label="1組でも手本にない欠け")
    for i, r in enumerate(rows):
        ax[0].text(i, 101 - r["seen_pct"][0], num(100 - r["seen_pct"][0], 1), ha="center", fontsize=9)
    ax[0].set_ylim(0, 60); ax[0].set_ylabel("欠けのうち（%）"); ax[0].set_title("本当の字と両隣の2組が、手本にそろわない欠け", fontsize=11); ax[0].legend(frameon=False, fontsize=9.5)
    ax[1].plot(xs, [r["hit_seen"][0] for r in rows], color=BLUE, marker="o", label="2組とも手本にある欠け")
    ax[1].plot(xs, [r["hit_unseen"][0] for r in rows], color=BLUE, marker="o", mfc="white", ls="--", label="1組でも手本にない欠け")
    ax[1].set_ylim(0, 100); ax[1].set_ylabel("当たる割合（%）"); ax[1].set_title("分けて見た当たり", fontsize=11); ax[1].legend(frameon=False, fontsize=9.5, loc="center right")
    for q in ax:
        q.set_xticks(xs); q.set_xticklabels(lab, rotation=40, fontsize=9); q.set_xlabel("手本の長さ（字）")
    fig.tight_layout()
    save(fig, "a3034_pairs_not_in_book.png", SRC + "両隣から補う。右の図は、手本の長さごとに、分けた組に入る欠けの顔ぶれが違う")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
