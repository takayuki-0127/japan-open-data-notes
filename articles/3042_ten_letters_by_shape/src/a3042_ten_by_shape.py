"""3042 字の一部が見えて候補が10字に絞れるとき、両隣の字も使うと当たる割合は何ポイント上がるか（欠け文字の補い）

50字をでたらめに10字ずつの形の組に分け、欠けた字の組は必ず分かると置く。組の中で、手本にいちばん多い字を選ぶ場合と、両隣の見込みがいちばん高い字を選ぶ場合を比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_shapes, book_table, blank_runs, find_blanks, chances, per_set, rate_band, diff_band,
                    rounded, round_half_up, field_check, save, FIELD_EXPECTED, FIELD_SEED, DATA, RES, KINDS, RATE50, BLUE, ORANGE, GRAY, INK)

NO = 3042
SRC = "出典：作成者が置いた架空のデータ（記事3042）。"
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


HOWS = ("top", "front", "both")          # 形だけ（組の中で手本にいちばん多い字）、形と前の字、形と両隣


def picked(w, B, n, mask=None):
    """候補 mask の中で、いちばん見込みの高い字を選んだ当たり（組ごと）"""
    return per_set((w if mask is None else w * mask).argmax(1) == B["true"], B, n)


def compare(W, B, n, mask):
    h = {k: picked(W[k], B, n, mask) for k in HOWS}; b = picked(W["both"], B, n)
    return {"shape_only": share(h["top"]), "shape_front": share(h["front"]), "shape_both": share(h["both"]), "both_only": share(b), "gain": gap(h["both"], h["top"]), "gain_by_shape": gap(h["both"], b)}, h, b


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); X = f["doc"]; n = len(X); B = find_blanks(X, blank_runs(n)); N = len(B["s"]); g = make_shapes()
    out["blanks"] = N; out["shapes"] = [np.nonzero(g == k)[0].tolist() for k in range(5)]
    out["formula_shape_only"] = float(100 * sum(RATE50[g == k].max() for k in range(5)))
    M = g[B["true"]][:, None] == g[None]; rng = np.random.default_rng([NO, 21]); me = np.arange(N)
    r = rng.random((N, KINDS)); r[me, B["true"]] = -1; mix = r <= np.partition(r, 9, 1)[:, 9:10]; assert (mix.sum(1) == 10).all() and mix[me, B["true"]].all(); del r
    out["cases"] = []
    for L in (40000, 5000, 1000):
        t = book_table(f["book"], L); W = {k: chances(B, *t, k) for k in HOWS}
        for nm, mask in (("shape", M), ("random9", mix)):
            c, h, b = compare(W, B, n, mask); out["cases"].append({"book": L, "candidates": nm, **c})
            if (L, nm) == (40000, "shape"):
                out["main"] = c; out["sets_gain_positive"] = int((h["both"][0] > h["top"][0]).sum())
                write_csv(DATA / "by_set.csv", [{"set": i + 1, "blanks": int(b[1][i]), "shape_only": int(h["top"][0][i]), "both_only": int(b[0][i]), "shape_both": int(h["both"][0][i])} for i in range(n)])
                k = g[B["true"]]; out["by_shape"] = [{"shape": j, "blanks": int((k == j).sum()), "top_letter": int(np.nonzero(g == j)[0][0]), **{nm2: float(100 * ((W[a] * M).argmax(1) == B["true"])[k == j].mean()) for nm2, a in (("shape_only", "top"), ("shape_both", "both"))}} for j in range(5)]
        if L == 40000:
            # 候補の字数を変える：もとの字と、でたらめに選んだほかの字をまぜる
            q = rng.random((N, KINDS)); q[me, B["true"]] = -1; o = q.argsort(1); del q; out["by_size"] = []
            for c in (2, 5, 10, 20, 30):
                z = np.zeros((N, KINDS), bool); np.put_along_axis(z, o[:, :c], True, 1); u, v = picked(W["top"], B, n, z), picked(W["both"], B, n, z); out["by_size"].append({"size": c, "shape_only": share(u), "shape_both": share(v), "gain": gap(v, u)})
            u, v = picked(W["top"], B, n), picked(W["both"], B, n); out["by_size"].append({"size": 50, "shape_only": share(u), "shape_both": share(v), "gain": gap(v, u)}); del o, z
        del W
    del f, X, B, M, mix
    out["other_fields"] = []
    for tag, y, link in other_fields():
        b = find_blanks(y["doc"], blank_runs(100)); s = make_shapes(link); t = book_table(y["book"])
        c = compare({k: chances(b, *t, k) for k in HOWS}, b, 100, s[b["true"]][:, None] == s[None])[0]
        out["other_fields"].append({**tag, "shape_only": c["shape_only"][0], "both_only": c["both_only"][0], "shape_both": c["shape_both"][0], **flat("gain", c["gain"]), "gain_by_shape": c["gain_by_shape"][0]}); del y
    out["remake_range"] = {k: spread(out["other_fields"], k, out["main"][k][0]) for k in ("shape_only", "both_only", "shape_both", "gain", "gain_by_shape")}
    (RES / "a3042_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_case.csv", [{"book": c["book"], "candidates": c["candidates"], **{k2: v for k in ("shape_only", "both_only", "shape_front", "shape_both", "gain", "gain_by_shape") for k2, v in flat(k, c[k]).items()}} for c in out["cases"]])
    write_csv(RES / "by_size.csv", [{"size": c["size"], **flat("shape_only", c["shape_only"]), **flat("shape_both", c["shape_both"]), **flat("gain", c["gain"])} for c in out["by_size"]])
    write_csv(RES / "other_fields.csv", out["other_fields"])

    S = out["main"]; hatch = dict(color="white", edgecolor=BLUE, hatch="//")
    # ---- 図1：手がかりごとの当たり ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (k, nm, kw) in enumerate((("shape_only", "形だけ", dict(color=GRAY)), ("shape_front", "形と前の字", dict(color=ORANGE)), ("both_only", "両隣だけ（形なし）", hatch), ("shape_both", "形と両隣", dict(color=BLUE)))):
        ax.bar(i, S[k][0], width=.6, label=nm, **kw); bands(ax, [i], [S[k]]); ax.text(i, S[k][0] + 2.5, num(S[k][0]) + "%", ha="center", fontsize=11)
    ax.plot([-.4, .4], [out["formula_shape_only"]] * 2, color=INK, ls=":", lw=1.6, label="形だけの式の値")
    ax.set_xticks(range(4)); ax.set_xticklabels(["形だけ", "形と前の字", "両隣だけ（形なし）", "形と両隣"]); ax.set_ylim(0, 100); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("候補が10字に絞れても、形だけでは4つに1つ")
    save(fig, "a3042_by_clue.png", SRC + "手本40,000字。細い縦線は、200組から出した95%の幅")

    # ---- 図2：候補の字数 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); Z = out["by_size"]; x = [c["size"] for c in Z]
    for k, c, mk, nm in (("shape_both", BLUE, "o", "候補と両隣"), ("shape_only", GRAY, "^", "候補だけ（手本にいちばん多い字）")):
        ax.plot(x, [v[k][0] for v in Z], color=c, marker=mk, label=nm)
        for v in Z:
            ax.text(v["size"] + .5, v[k][0] + 2.5, num(v[k][0]), fontsize=9.5)
    ax.set_xticks(x); ax.set_xlim(0, 54); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("残った候補の字数（50字は、絞れないとき）"); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("候補が少ないほど、どちらの選び方も当たりが上がる")
    save(fig, "a3042_by_size.png", SRC + "候補は、もとの字にでたらめに選んだほかの字をまぜたもの。手本40,000字")

    # ---- 図3：手本の長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); C = {c["book"]: c for c in out["cases"] if c["candidates"] == "shape"}
    for j, (k, nm, kw) in enumerate((("shape_only", "形だけ", dict(color=GRAY)), ("both_only", "両隣だけ（形なし）", hatch), ("shape_both", "形と両隣", dict(color=BLUE)))):
        for i, L in enumerate((1000, 5000, 40000)):
            p = i + (j - 1) * .27; ax.bar(p, C[L][k][0], width=.25, label=nm if i == 0 else None, **kw); bands(ax, [p], [C[L][k]]); ax.text(p, C[L][k][0] + 2, num(C[L][k][0]), ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["1,000字", "5,000字", "40,000字"]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("手本の長さ"); ax.set_ylabel("当たる割合（%）"); ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center")
    ax.set_title("形だけの当たりは、手本を長くしてもほとんど変わらない")
    save(fig, "a3042_by_book.png", SRC + "細い縦線は、200組から出した95%の幅")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
