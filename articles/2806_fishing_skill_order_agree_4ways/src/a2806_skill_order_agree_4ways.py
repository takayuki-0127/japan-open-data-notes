"""2806 腕前の順と順位の合い方は、合計・最大・匹数・重い順5匹の合計のうちどれがいちばん高く、何ポイント違うのか？（釣り大会の重さ）

共通の場（場の種2805、選手100人・5時間・1,000大会）で、2人の組4,950組のうち腕前の高い方が物差しでも上になる組の割合を、
4つの物差しで数える。腕前が釣れる速さだけに掛かる置き方（共通の場）と、重さにも掛かる置き方（重さ×腕前）を必ず並べる。
確かめに、重さの山の幅、大会の時間、腕前を重さに掛ける強さ、場の作り直し（種 280601〜280605）を並べる。"""
import json
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, ORANGE, GRAY, INK, GREEN, RES, DATA, save

R = lambda x, n=4: c.round_half_up(x, n)
SE = lambda x: R(np.std(x, ddof=1) / np.sqrt(len(x)))
SRC = "出典：作成者が置いた架空のデータ（記事2806）。架空の釣り大会、乱数の種 2805"
KEYS = ("count", "total", "top5", "max")
JA = {"total": "合計", "max": "1匹の最大", "count": "匹数", "top5": "重い順5匹の合計"}
COL = {"count": ORANGE, "total": BLUE, "top5": GREEN, "max": GRAY}


def agree(s, sk):
    return {q: c.agree_pct(s[q], sk) for q in KEYS}      # 大会ごとの値


def heavier(w, sk, p):
    """腕前を重さにも掛ける：重さ×腕前の p 乗を g の整数に四捨五入（p＝1 で重さ×腕前、p＝0 で共通の場）"""
    return np.where(w > 0, np.floor(w * (sk ** p)[None, :, None] + .5).astype(np.int64), 0)


def means(a):
    return {q: R(a[q].mean()) for q in KEYS}


def best(a):
    return max(KEYS, key=lambda q: a[q].mean())


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def summary(a):
    o = {"agree_pct": means(a), "se": {q: SE(a[q]) for q in KEYS}, "order": sorted(KEYS, key=lambda q: -a[q].mean())}
    for x, y in (("count", "max"), ("count", "total"), ("count", "top5"), ("top5", "total"), ("top5", "max"), ("top5", "count")):
        o[f"{x}_minus_{y}_pt"] = R((a[x] - a[y]).mean()); o[f"{x}_minus_{y}_se"] = SE(a[x] - a[y])
    return o


def main():
    got = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    f = c.make_field(); sk = f["skill"]; w = c.catch(f); s = c.scores(w)
    A = agree(s, sk)
    B = agree(c.scores(heavier(w, sk, 1.0)), sk)
    out["main_speed_only"] = summary(A)
    out["main_speed_and_weight"] = summary(B)
    d = np.sort(sk)[::-1]; i, j = np.triu_indices(100, 1)
    out["formula_max_agree_pct"] = R((d[i] / (d[i] + d[j])).mean() * 100)
    out["pairs"] = int(len(i))
    out["count_tie_pairs_pct"] = R((s["count"][:, i] == s["count"][:, j]).mean() * 100)
    out["tournaments_count_above_max_pct"] = R((A["count"] > A["max"]).mean() * 100)
    out["tournaments_count_is_top_pct"] = R((A["count"] >= np.maximum(np.maximum(A["total"], A["top5"]), A["max"])).mean() * 100)

    rob = []

    def add(name, a):
        rob.append({"variant": name, **means(a), "best": best(a)})
    add("主な置き方（腕前は釣れる速さだけ）", A)
    add("腕前が重さにも掛かる（重さ×腕前）", B)
    for sg in (.3, .9): add(f"重さの山の幅{sg}", agree(c.scores(c.catch(f, sig=sg)), sk))
    hours = {5.0: A}
    for h in (2.5, 10.0):
        hours[h] = agree(c.scores(c.catch(f, hours=h)), sk); add(f"大会の時間{h:g}時間", hours[h])
    for k in range(1, 6):
        g = c.make_field(seed=280600 + k); wg = c.catch(g)
        add(f"場の作り直し{k}（速さだけ）", agree(c.scores(wg), g["skill"]))
        add(f"場の作り直し{k}（重さにも）", agree(c.scores(heavier(wg, g["skill"], 1.0)), g["skill"]))
    power = [(0.0, A)] + [(p, agree(c.scores(heavier(w, sk, p)), sk)) for p in (.1, .2, .3, .4, .5, .75)] + [(1.0, B)]
    out["robust"] = rob
    out["power"] = [{"power": p, "weight_ratio_best_vs_worst": R((1.3 / .7) ** p), **means(a), "best": best(a)} for p, a in power]
    with open(RES / "a2806_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob); wcsv(RES / "power.csv", out["power"])
    wcsv(DATA / "agree_by_tournament.csv", [{"tournament": t + 1, **{f"speed_only_{q}": R(A[q][t]) for q in KEYS},
                                             **{f"speed_and_weight_{q}": R(B[q][t]) for q in KEYS}} for t in range(c.N_TOUR)])

    # 図1：2つの置き方を並べる
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for ax, a, t in ((axes[0], A, "腕前は釣れる速さだけに掛かる（共通の場）"), (axes[1], B, "腕前が重さにも掛かる（重さ×腕前）")):
        v = [a[q].mean() for q in KEYS]
        ax.bar(range(4), v, color=[COL[q] for q in KEYS], width=.62)
        for x, y in enumerate(v): ax.text(x, y + .8, f"{c.round_half_up(y, 2):.2f}%", ha="center", fontsize=10)
        ax.axhline(50, color=INK, ls="--", lw=1.2, label="でたらめなら50%")
        ax.set_xticks(range(4)); ax.set_xticklabels([JA[q].replace("の合計", "\nの合計") for q in KEYS], fontsize=9.5)
        ax.set_title(t, fontsize=11.5); ax.set_ylim(0, 90); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("腕前の高い方が上になる組の割合（%）")
    fig.suptitle("腕前の順といちばん合う物差しは、腕前をどこに掛けるかで入れかわる", y=.99)
    fig.tight_layout()
    save(fig, "a2806_two_settings.png", SRC)

    # 図2：腕前を重さに掛ける強さ
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xs = [p for p, _ in power]
    for q in KEYS: ax.plot(xs, [a[q].mean() for _, a in power], "o-", color=COL[q], ms=5, label=JA[q])
    ax.axhline(50, color=INK, ls="--", lw=1); ax.text(1.0, 50.3, "でたらめなら50%", fontsize=8.5, ha="right", va="bottom")
    ax.set_ylim(48, 76); ax.set_xlabel("腕前を重さに掛ける強さ（0＝掛けない、1＝重さ×腕前）")
    ax.set_ylabel("腕前の高い方が上になる組の割合（%）"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    ax.set_title("腕前を重さにも掛けていくと、匹数は途中でいちばん上でなくなる")
    save(fig, "a2806_power.png", SRC + "。縦の軸は48%から")

    # 図3：大会の時間
    fig, ax = plt.subplots(figsize=(8, 4.2))
    hs = sorted(hours)
    for q in KEYS: ax.plot(hs, [hours[h][q].mean() for h in hs], "o-", color=COL[q], ms=5, label=JA[q])
    ax.axhline(50, color=INK, ls="--", lw=1); ax.text(10, 50.2, "でたらめなら50%", fontsize=8.5, ha="right", va="bottom")
    ax.set_xticks(hs); ax.set_xticklabels(["2.5時間", "5時間（主）", "10時間"]); ax.set_ylim(48, 72)
    ax.set_xlabel("大会の時間"); ax.set_ylabel("腕前の高い方が上になる組の割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("時間を延ばすと匹数と合計は上がり、1匹の最大はほぼ動かない（速さだけの置き方）", fontsize=12)
    save(fig, "a2806_hours.png", SRC + "。縦の軸は48%から")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False), got == c.FIELD_EXPECTED)


if __name__ == "__main__":
    main()
