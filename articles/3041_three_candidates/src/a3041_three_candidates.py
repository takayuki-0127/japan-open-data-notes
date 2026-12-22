"""3041 候補を3つまで挙げると、もとの字が入っている割合は何ポイント上がるか（欠け文字の補い）

両隣の残った字から50字の見込みを出し、見込みの高い順に1・2・3・4・5・10個を挙げて、消す前の字が入っている欠けを数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, book_table, blank_runs, find_blanks, chances, per_set, rate_band, diff_band,
                    rounded, round_half_up, field_check, save, FIELD_EXPECTED, FIELD_SEED, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3041
SRC = "出典：作成者が置いた架空のデータ（記事3041）。"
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


SIZES = (1, 2, 3, 4, 5, 10)


def ranks(f, B, table, how="both"):
    """欠けごとの、消す前の字の順番（0＝いちばん見込みが高い）と、見込みの表"""
    w = chances(B, *table, how); me = w[np.arange(len(w)), B["true"]]
    return (w > me[:, None]).sum(1), w


def included(rk, B, n):
    """候補を k 個挙げたときの、もとの字が入っている欠けの数（組ごと）"""
    return {k: per_set(rk < k, B, n) for k in SIZES}


def formula(Q):
    """置いた続き方そのものを表に使うときの、もとの字が上位 k 個に入る割合（%）"""
    T = Q / Q.sum(1, keepdims=True); w = -np.sort(-(Q[:, :, None] * T[None]), axis=1)
    return {k: float(100 * w[:, :k].sum()) for k in SIZES}


def summary(h):
    return {"included": {k: share(h[k]) for k in SIZES}, "gain_3_1": gap(h[3], h[1]), "gain_2_1": gap(h[2], h[1]), "gain_3_2": gap(h[3], h[2])}


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); X = f["doc"]; n = len(X); B = find_blanks(X, blank_runs(n))
    out["blanks"] = len(B["s"]); out["formula"] = formula(f["Q"]); out["cases"] = []; R = {}
    for L, how in ((40000, "both"), (5000, "both"), (1000, "both"), (40000, "front"), (40000, "top")):
        rk, w = ranks(f, B, book_table(f["book"], L), how); h = included(rk, B, n); R[L, how] = s = summary(h)
        s["place_pct"] = [float(100 * (rk == i).mean()) for i in range(3)] + [float(100 * (rk >= 3).mean())]
        s["missed_first_in_2_or_3_pct"] = float(100 * ((rk == 1) | (rk == 2)).sum() / (rk > 0).sum())
        if how == "both":
            v = -np.sort(-w, 1)[:, :3]; s["chance_sum_top3_mean"] = float(100 * v.sum(1).mean()); s["chance_mean"] = [float(100 * v[:, i].mean()) for i in range(3)]
        out["cases"].append({"book": L, "how": how, **s})
        if (L, how) == (40000, "both"):
            a = [h[k][0] for k in SIZES]; write_csv(DATA / "by_set.csv", [{"set": i + 1, "blanks": int(h[1][1][i]), **{f"in_top{k}": int(a[j][i]) for j, k in enumerate(SIZES)}} for i in range(n)])
            # 見込みの例：1組目の、はじめの5か所。字は番号で書く
            o = np.argsort(-w[:5], 1, kind="stable")[:, :3]
            out["examples"] = [{"left": int(B["a"][i]), "right": int(B["b"][i]), "true": int(B["true"][i]), "candidates": o[i].tolist(), "chances": [float(100 * w[i, c]) for c in o[i]]} for i in range(5)]
        del w
    M = R[40000, "both"]; out["main"] = {"one": M["included"][1], "three": M["included"][3], "gain": M["gain_3_1"], "second": M["gain_2_1"], "third": M["gain_3_2"]}
    del f, X, B
    out["other_fields"] = []
    for tag, y, _ in other_fields():
        b = find_blanks(y["doc"], blank_runs(100)); s = summary(included(ranks(y, b, book_table(y["book"]))[0], b, 100))
        out["other_fields"].append({**tag, "one": s["included"][1][0], "three": s["included"][3][0], **flat("gain", s["gain_3_1"]), "second": s["gain_2_1"][0], "third": s["gain_3_2"][0]}); del y
    out["remake_range"] = {k: spread(out["other_fields"], k, out["main"][k][0]) for k in ("one", "three", "gain", "second", "third")}
    (RES / "a3041_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_candidates.csv", [{"book": c["book"], "how": c["how"], "candidates": k, **flat("included", c["included"][k])} for c in out["cases"] for k in SIZES])
    write_csv(RES / "other_fields.csv", out["other_fields"])

    # ---- 図1：候補の数と、もとの字が入っている割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(len(SIZES)); b = [M["included"][k] for k in SIZES]
    ax.bar(x, [v[0] for v in b], color=BLUE, width=.62, label="両隣から補う（手本40,000字）"); bands(ax, x, b)
    for i, k in enumerate(SIZES):
        ax.plot([i - .4, i + .4], [out["formula"][k]] * 2, color=INK, ls=":", lw=1.6, label="式の値（手本が限りなくあるとき）" if i == 0 else None); ax.text(i, b[i][0] - 7, num(b[i][0]) + "%", ha="center", color="white", fontsize=11)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}つ" if k < 10 else "10個" for k in SIZES]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("挙げる候補の数"); ax.set_ylabel("もとの字が入っている割合（%）"); ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center")
    ax.set_title("候補を3つ挙げると、もとの字が入っている割合が上がる")
    save(fig, "a3041_by_candidates.png", SRC + "細い縦線は、200組から出した95%の幅。入っている割合は、1つに決めて当たる割合ではない")

    # ---- 図2：もとの字が何番目にいたか ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); Ls = (1000, 5000, 40000)
    sty = (("1つめ", dict(color=BLUE, edgecolor=BLUE), "white"), ("2つめ", dict(color="white", edgecolor=BLUE, hatch="//"), INK), ("3つめ", dict(color="white", edgecolor=BLUE, hatch="...."), INK), ("4つめより後ろ", dict(color="white", edgecolor=BLUE), INK))
    for i, L in enumerate(Ls):
        z = 0
        for (nm, kw, tc), v in zip(sty, R[L, "both"]["place_pct"]):
            ax.barh(i, v, left=z, height=.56, label=nm if i == 0 else None, **kw); ax.text(z + v / 2, i, num(v), ha="center", va="center", color=tc, fontsize=10, bbox=dict(fc="white", ec="none", pad=1) if tc == INK else None); z += v
    ax.set_yticks(range(3)); ax.set_yticklabels([f"手本{L:,}字" for L in Ls]); ax.set_ylim(-.5, 3.1); ax.set_xlim(0, 100); ax.set_xlabel("欠け全体に占める割合（%）"); ax.legend(frameon=False, fontsize=9.5, ncol=4, loc="upper center")
    ax.set_title("もとの字は、見込みの高い順の何番目にいたか")
    save(fig, "a3041_place_of_letter.png", SRC + "両隣から補う")

    # ---- 図3：手がかりごとの違い ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for how, c, mk, nm in (("both", BLUE, "o", "両隣から"), ("front", ORANGE, "s", "前の字だけから"), ("top", GRAY, "^", "よく出る字の順")):
        v = [R[40000, how]["included"][k][0] for k in SIZES]; ax.plot(SIZES, v, color=c, marker=mk, label=nm)
        for k, u in zip(SIZES, v):
            if k in (1, 3, 10):
                ax.text(k + (.12 if k < 10 else 0), u + (3 if u < 10 or (k == 10 and u > 95) else -6.5), num(u), fontsize=9.5, ha=("center" if k == 10 or u < 10 else "left"))
    ax.set_xticks(SIZES); ax.set_xlim(.6, 10.6); ax.set_ylim(0, 105); ax.set_xlabel("挙げる候補の数"); ax.set_ylabel("もとの字が入っている割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(.55, .67))
    ax.set_title("候補を増やしたときの上がり方は、手がかりで違う")
    save(fig, "a3041_by_clue.png", SRC + "手本40,000字")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
