"""3027 基準の長さを200年から1,000年に延ばすと、50年分の木の当たる割合は何ポイント下がるか（年輪の照合）

共通の場（場の種3021）で、木の本当の年を基準の前の200年の中に置き、同じ木のまま基準だけを延ばす。この場面で足す乱数はない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

ART = 3027
SRC = "出典：作成者が置いた架空のデータ（記事3027）。"
REMAKE = [302101, 302102, 302103]        # 場を作り直す確かめの種


def pct(x):
    """割合（%）の平均・幅の下・幅の上"""
    return list(mean_band(np.asarray(x, dtype=float) * 100))


def dif(x, y):
    """同じ回の中で引いた差（ポイント）の平均・幅の下・幅の上"""
    return pct(np.asarray(x, float) - np.asarray(y, float))


def avg(x):
    return list(mean_band(x))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def whisker(ax, x, m):
    """幅［　］を細い線で描く"""
    ax.plot([x, x], [m[1], m[2]], color=INK, lw=1, zorder=5)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field(f):
    """共通の場の確かめの値と照らす"""
    raw = field_check(f); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def hits(x, s, ref):
    """いちばん高い位置が本当の位置とちょうど同じか"""
    return corr_all(x, ref).argmax(1) == s


def dump(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


LENGTHS = (200, 400, 600, 800, 1000)
FRONT = 200                              # 木の本当の年は、基準の前の200年の中に置く


def one(f, n, share, full=True):
    """同じ木のまま基準の長さだけを変える。返り値：長さごとの当たり、選んだ位置、本当の位置、相関のまとめ"""
    s = start_of(f, n, FRONT); x, _ = tree(f, n, share, start=s); c = corr_all(x, f["g"]); r = np.arange(len(s)); true = c[r, s]
    pos = {T: c[:, :T - n + 1].argmax(1) for T in LENGTHS}; c[r, s] = -9
    other = {T: c[:, :T - n + 1].max(1) for T in LENGTHS} if full else None
    return {T: p == s for T, p in pos.items()}, pos, s, true, other


def main():
    t0 = time.time(); f = make_field(); out = {"field_check": check_field(f), "settings": []}
    for n, share in ((50, .4), (80, .4), (120, .4), (50, .6)):
        h, pos, s, true, other = one(f, n, share)
        q = {"years": n, "share": share, "places": {str(T): T - n + 1 for T in LENGTHS}, "hit": {str(T): pct(h[T]) for T in LENGTHS},
             "drop_200_1000": dif(h[200], h[1000]), "drop_200_400": dif(h[200], h[400]), "corr_true": avg(true),
             "corr_best_other": {str(T): avg(other[T]) for T in LENGTHS}, "true_below_other": {str(T): pct(true < other[T]) for T in LENGTHS}}
        steps = {}
        for a, b in zip(LENGTHS, LENGTHS[1:]):
            steps[f"{a}-{b}"] = dif(h[a], h[b])
        q["drop_steps"] = steps; out["settings"].append(q)
        if (n, share) == (50, .4):
            keep = (h, pos, s, true, other)
        print(n, share, round(time.time() - t0, 1), flush=True)
    out["main"] = out["settings"][0]
    h, pos, s, true, other = keep; p = pos[1000]; miss = ~h[1000]
    out["where_1000"] = {"missed": int(miss.sum()), "missed_in_added_places": pct(p[miss] > FRONT - 50), "added_places_share": (951 - 151) / 951 * 100,
                         "missed_distance_median": int(q_inv(np.abs(p - s)[miss], .5)),
                         "200年で当たり1000年で外れ": pct(h[200] & miss), "その回に選んだ所が足した所": pct(p[h[200] & miss] > FRONT - 50),
                         "200年で外れ1000年で当たり": pct(~h[200] & h[1000])}
    # 本当の年が基準に入っていない木（基準の201〜1,000年目だけで照らす）
    x, _ = tree(f, 50, start=s); c = corr_all(x, f["g"][:, FRONT:]); top = c.max(1)
    out["not_in_base"] = {"places": int(c.shape[1]), "best_corr": avg(top), "higher_than_true_corr_of_same_tree": pct(top > true)}
    out["remake"] = []
    for sd in REMAKE:
        g = one(make_field(sd), 50, .4, False)[0]
        out["remake"].append({"seed": sd, **{f"hit_{T}": pct(g[T])[0] for T in LENGTHS}, "drop": dif(g[200], g[1000])[0]})
        print(out["remake"][-1], round(time.time() - t0, 1), flush=True)
    dump(out)
    write_csv(RES / "by_length.csv", [{"years": q["years"], "share": q["share"], "base_years": T, "places": T - q["years"] + 1, "hit": q["hit"][str(T)][0], "hit_lo": q["hit"][str(T)][1],
                                       "hit_hi": q["hit"][str(T)][2], "corr_true": q["corr_true"][0], "corr_best_other": q["corr_best_other"][str(T)][0]} for q in out["settings"] for T in LENGTHS])
    edges = np.append(np.arange(0, 901, 50), 951)
    ok = np.histogram(p[~miss], edges)[0] / RUNS * 100; ng = np.histogram(p[miss], edges)[0] / RUNS * 100
    write_csv(DATA / "chosen_place_1000.csv", [{"from": int(a) + 1, "to": int(b), "hit_pct": float(u), "missed_pct": float(v)} for a, b, u, v in zip(edges, edges[1:], ok, ng)])
    bins = np.arange(-.2, .9001, .025)
    hist = {"true": np.histogram(true, bins)[0] / RUNS * 100, "o200": np.histogram(other[200], bins)[0] / RUNS * 100, "o1000": np.histogram(other[1000], bins)[0] / RUNS * 100}
    write_csv(DATA / "corr_hist.csv", [{"from": float(a), "to": float(b), "true_pct": float(u), "other_200_pct": float(v), "other_1000_pct": float(w)} for a, b, u, v, w in zip(bins, bins[1:], *hist.values())])
    draw(out, edges, ok, ng, bins, hist)
    print("秒", round(time.time() - t0, 1))


def draw(out, edges, ok, ng, bins, hist):
    # 図1：基準の長さと当たる割合
    fig, ax = plt.subplots(figsize=(8, 4.8)); st = {(120, .4): ("^", ":", "120年分"), (50, .6): ("D", "-.", "50年分・共有の強さ0.6"), (80, .4): ("s", "--", "80年分"), (50, .4): ("o", "-", "50年分（主な場）")}
    by = {(q["years"], q["share"]): q for q in out["settings"]}
    for k, (mk, ls, lb) in st.items():
        ax.plot(LENGTHS, [by[k]["hit"][str(T)][0] for T in LENGTHS], color=BLUE, marker=mk, ls=ls, label=lb, mfc="white" if k != (50, .4) else BLUE)
    for T in LENGTHS:
        m = by[(50, .4)]["hit"][str(T)]; whisker(ax, T, m); ax.text(T, m[1] - 2.5, num(m[0]) + "%", ha="center", va="top", fontsize=9)
    ax.set_xticks(LENGTHS); ax.set_xticklabels([f"{T:,}年\n（{T - 49}か所）" for T in LENGTHS], fontsize=9.5); ax.set_xlim(130, 1070); ax.set_ylim(0, 105)
    ax.set_xlabel("基準の長さ（かっこは50年分の木をずらす所の数。本当の年はいつも前の200年の中）"); ax.set_ylabel("正しい位置を選べた割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower left", ncol=2); ax.set_title("基準を延ばすほど、同じ木の当たりは下がる")
    save(fig, f"a{ART}_by_length.png", SRC + "同じ木のまま基準だけを延ばした。ことわりのない線は共有の強さ0.4、10,000回", y=-.03)
    # 図2：本当の位置の相関と、ほかの位置のいちばん高い相関
    fig, ax = plt.subplots(figsize=(8, 4.5)); m = out["main"]
    ax.stairs(hist["true"], bins, color=BLUE, fill=True, alpha=.35, label=f"本当の位置の相関（平均{num(m['corr_true'][0], 4)}。基準の長さで変わらない）")
    ax.stairs(hist["o200"], bins, color=ORANGE, lw=1.8, ls="--", label=f"ほかの位置のいちばん高い相関・基準200年（平均{num(m['corr_best_other']['200'][0], 4)}）")
    ax.stairs(hist["o1000"], bins, color=ORANGE, lw=1.8, label=f"ほかの位置のいちばん高い相関・基準1,000年（平均{num(m['corr_best_other']['1000'][0], 4)}）")
    ax.set_xlabel("相関"); ax.set_ylabel("回の割合（%）"); ax.set_ylim(0, 30); ax.set_xlim(-.1, .8); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("基準を延ばすと、ほかの位置の相関だけが高くなる")
    save(fig, f"a{ART}_corr.png", SRC + "50年分、共有の強さ0.4、10,000回", y=-.03)
    # 図3：1,000年の基準で選んだ位置
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); a, w = edges[:-1] + 1, np.diff(edges)
    ax.bar(a, ok, w, align="edge", color=BLUE, edgecolor="white", lw=.5, label="当たり"); ax.bar(a, ng, w, bottom=ok, align="edge", color=ORANGE, edgecolor="white", lw=.5, label="外れ")
    ax.axvline(152, color=INK, ls=":", lw=1); ax.text(158, (ok + ng).max() * 1.03, "ここから右は、基準を200年から\n延ばして足した所", fontsize=9, va="top")
    ax.set_xlabel("選んだ位置（基準の1番目の年から数えた、木の1番目の輪の年）"); ax.set_ylabel("回の割合（%）"); ax.set_xlim(0, 960); ax.set_ylim(0, (ok + ng).max() * 1.08); ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("1,000年の基準で外れた回は、基準の全体に散らばる")
    save(fig, f"a{ART}_chosen_place.png", SRC + "50年分、共有の強さ0.4、10,000回。50か所ずつ（右端だけ51か所）", y=-.03)


if __name__ == "__main__":
    main()
