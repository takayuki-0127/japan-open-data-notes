"""3043 欠けた所の字数（1〜3字）を、両端の字のつながりから当てられる割合（欠け文字の補い）

欠けの字数1・2・3を順に割り当て、左端の字から2つ先・3つ先・4つ先に右端の字が来る割合をくらべて、いちばん大きい字数を選ぶ。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, book_table, powers, rate_band, diff_band,
                    rounded, round_half_up, field_check, save, FIELD_EXPECTED, FIELD_SEED, DATA, RES, DOC_LEN, RATE50, SPACING, BLUE, INK)

NO = 3043
SRC = "出典：作成者が置いた架空のデータ（記事3043）。"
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


def gap_guess(f, L, top):
    """欠けの所を順に1〜top字に割り当て、字数ごとの割合［組×所×top］と、本当の字数［組×所］"""
    n = len(f["doc"]); l = np.arange(SPACING // 2, DOC_LEN - 1 - top, SPACING) - 1; k = np.arange(len(l)) % top + 1; X = f["doc"].astype(np.int64)
    a, b = X[:, l], X[:, l + k + 1]; P = powers(book_table(f["book"], L)[1], top + 1); s = np.arange(n)[:, None]
    return np.stack([P[j + 1][s, a, b] for j in range(top)], -1), np.broadcast_to(k, a.shape), a, b


def tally(w, k, top):
    """字数を当てた割合、本当の字数ごとの当たり、答えた字数の内わけ、見込みが5割以上の所"""
    g = w.argmax(-1) + 1; ok = g == k; c = np.full(len(w), ok.shape[1]); h = ok.sum(1), c; b = share(h); z = (w / w.sum(-1, keepdims=True)).max(-1); q = z >= .5
    r = {"places": int(ok.size), "places_per_set": int(ok.shape[1]), "hit": b, "random": 100 / top, "over_random": [v - 100 / top for v in b],
         "by_true": [share(((ok & (k == j)).sum(1), (k == j).sum(1))) for j in range(1, top + 1)], "answered": [float(100 * (g == j).mean()) for j in range(1, top + 1)],
         "table": [[float(100 * (g[k == j] == i).mean()) for i in range(1, top + 1)] for j in range(1, top + 1)],
         "sure_share": float(100 * q.mean()), "sure_hit": float(100 * ok[q].mean()), "unsure_hit": float(100 * ok[~q].mean()) if (~q).any() else None, "chance_mean": float(100 * z.mean())}
    return r, h, g


def formula(Q, top=3):
    """置いた続き方そのものを使うときの、字数を当てる割合（%）"""
    P = powers((Q / Q.sum(1, keepdims=True))[None], top + 1)[:, 0]
    return float(100 * (RATE50 @ np.maximum.reduce([P[j + 1] for j in range(top)])).sum() / top)


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); out["formula"] = {top: formula(f["Q"], top) for top in (2, 3, 5)}; out["cases"] = []
    for L, top in ((40000, 3), (5000, 3), (1000, 3), (40000, 2), (40000, 5)):
        w, k, a, b = gap_guess(f, L, top); r, h, g = tally(w, k, top); out["cases"].append({"book": L, "top": top, **r})
        if (L, top) == (40000, 3):
            out["main"] = r; out["sets_over_third"] = int((h[0] / h[1] > 1 / 3).sum()); q = w / w.sum(-1, keepdims=True)
            # 例：1組目の、はじめの6か所。字は番号で書く
            out["examples"] = [{"left": int(a[0, i]), "right": int(b[0, i]), "true": int(k[0, i]), "answer": int(g[0, i]), "chances": [float(100 * v) for v in q[0, i]]} for i in range(6)]
            write_csv(DATA / "by_set.csv", [{"set": i + 1, "places": int(h[1][i]), "right": int(h[0][i]), **{f"right_{j}": int(((g[i] == k[i]) & (k[i] == j)).sum()) for j in (1, 2, 3)}, **{f"places_{j}": int((k[i] == j).sum()) for j in (1, 2, 3)}} for i in range(len(w))])
    del f
    out["other_fields"] = []
    for tag, y, _ in other_fields():
        w, k, _, _ = gap_guess(y, 40000, 3); r = tally(w, k, 3)[0]; out["other_fields"].append({**tag, **flat("hit", r["hit"]), **flat("over_third", r["over_random"]), **{f"true{j + 1}": r["by_true"][j][0] for j in range(3)}, "formula": formula(y["Q"])}); del y
    now = {"hit": out["main"]["hit"][0], "over_third": out["main"]["over_random"][0], **{f"true{j + 1}": out["main"]["by_true"][j][0] for j in range(3)}}
    out["remake_range"] = {k: spread(out["other_fields"], k, v) for k, v in now.items()}
    (RES / "a3043_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_case.csv", [{"book": c["book"], "top": c["top"], "places": c["places"], **flat("hit", c["hit"]), "random": c["random"], **flat("over_random", c["over_random"])} for c in out["cases"]])
    write_csv(RES / "answered_by_true.csv", [{"true": j + 1, **{f"answered{i + 1}": out["main"]["table"][j][i] for i in range(3)}} for j in range(3)])
    write_csv(RES / "other_fields.csv", out["other_fields"])

    S = out["main"]
    # ---- 図1：本当の字数ごとの当たり ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); v = [S["hit"], *S["by_true"]]
    ax.bar(range(4), [u[0] for u in v], color=BLUE, width=.6, label="両端の字のつながりから選ぶ"); bands(ax, range(4), v); ax.axhline(100 / 3, color=INK, ls=":", lw=1.6, label="でたらめに選ぶ3分の1")
    for i, u in enumerate(v):
        ax.text(i, u[0] + 2.5, num(u[0]) + "%", ha="center", fontsize=11)
    ax.set_xticks(range(4)); ax.set_xticklabels(["全体", "本当に1字", "本当に2字", "本当に3字"]); ax.set_ylim(0, 80); ax.set_ylabel("字数が当たった割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("字数の当たりは半分ほど。3分の1よりは高い")
    save(fig, "a3043_by_true_count.png", SRC + "手本40,000字。細い縦線は、200組から出した95%の幅")

    # ---- 図2：どの字数と答えたか ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); sty = (("1字と答えた", dict(color=BLUE, edgecolor=BLUE), "white"), ("2字と答えた", dict(color="white", edgecolor=BLUE, hatch="//"), INK), ("3字と答えた", dict(color="white", edgecolor=BLUE), INK))
    for y, j in enumerate((2, 1, 0)):
        z = 0
        for i, (nm, kw, tc) in enumerate(sty):
            u = S["table"][j][i]; ax.barh(y, u, left=z, height=.56, label=nm if y == 0 else None, **kw); ax.text(z + u / 2, y, num(u), ha="center", va="center", color=tc, fontsize=10.5, bbox=dict(fc="white", ec="none", pad=1) if tc == INK else None); z += u
    ax.set_yticks(range(3)); ax.set_yticklabels(["本当に3字", "本当に2字", "本当に1字"]); ax.set_ylim(-.5, 3.1); ax.set_xlim(0, 100); ax.set_xlabel("その字数の所に占める割合（%）"); ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center")
    ax.set_title("本当は2字・3字の所も、4つに1つほどは1字と答える")
    save(fig, "a3043_answers.png", SRC + "両端の字のつながりから選んだ答え。手本40,000字")

    # ---- 図3：ありうる字数の幅 ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); C = {c["top"]: c for c in out["cases"] if c["book"] == 40000}
    for i, top in enumerate((2, 3, 5)):
        c = C[top]; ax.bar(i, c["hit"][0], color=BLUE, width=.55, label="両端の字のつながりから選ぶ" if i == 0 else None); bands(ax, [i], [c["hit"]]); ax.plot([i - .38, i + .38], [c["random"]] * 2, color=INK, ls=":", lw=1.8, label="でたらめに選ぶとき" if i == 0 else None)
        ax.text(i, c["hit"][0] + 2.5, num(c["hit"][0]) + "%", ha="center", fontsize=11); ax.text(i + .4, c["random"], num(c["random"]) + "%", va="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["1〜2字", "1〜3字", "1〜5字"]); ax.set_xlim(-.6, 2.8); ax.set_ylim(0, 100); ax.set_xlabel("ありうる字数"); ax.set_ylabel("字数が当たった割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("ありうる字数が広いほど、当たりもでたらめとの差も小さい")
    save(fig, "a3043_by_range.png", SRC + "手本40,000字。細い縦線は、200組から出した95%の幅")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
