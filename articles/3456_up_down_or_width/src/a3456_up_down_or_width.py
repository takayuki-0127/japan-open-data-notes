"""3456 9音を口ずさむと、上がる・下がる・同じだけの書き方と、音の幅まで書く書き方とで、1曲に決まる割合はそれぞれ何%なのか？（旋律の探し方）

共通の場（場の種3453）を使う。間違えずに口ずさんだとき、残る曲がちょうど本当の1曲になる回を数える。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の曲の目録（乱数の種 3453）"
BIAS = (("弱い", WEAK), ("主", MAIN), ("強い", STRONG))
REMAKES = tuple(345301 + i for i in range(5))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def pct(v):
    """印（回ごと）の割合（%）と幅。幅は0〜100%で止める"""
    m, lo, hi = mean_band(v)
    return [100 * m, max(100 * lo, 0.0), min(100 * hi, 100.0)]


def times(a, b):
    """平均どうしの比（a÷b）と幅"""
    return list(boot_band(lambda x, y: x / y, a, b))


def lab(x, nd):
    """図に書く数（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


def edge(ax, x, t):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5)


WAYS = (("three", "3通り", THREE, BLUE, "o"), ("five", "5通り", FIVE, GREEN, "^"), ("width", "音の幅", WIDTH, ORANGE, "s"))
CLASS = (("1曲", 1, 1), ("2曲", 2, 2), ("3〜5曲", 3, 5), ("6〜20曲", 6, 20), ("21曲以上", 21, SONGS))


def hit(songs, who, at, n, way, size=SONGS):
    """n 音で1曲に決まったか（回ごと）と、残る曲の数。目録が500曲のときは、選ぶ曲もその中に入れる"""
    w = who % size; r = find(songs[:size], sing(songs, w, at, n), way, w)
    return one(*r), r[0]


def formula(songs, who, at, way, bias):
    """式：ほかの曲のどの所も同じ動きにならない割合（%）"""
    return float(100 * ((1 - chance(sing(songs, who, at, 9), way, bias)) ** ((LEN - 9 + 1) * (SONGS - 1))).mean())


def main():
    out = checked(); out["by_bias"] = {}; rows = []; data = []
    for nm, b in BIAS:
        s, w, a, _ = make_field(bias=b); g = {}; H = {}
        for k, _, way, _, _ in WAYS:
            g[k] = {"by_notes_pct": {}, "formula_9_pct": formula(s, w, a, way, b)}
            for n in range(5, 21):
                h, r = hit(s, w, a, n, way); g[k]["by_notes_pct"][str(n)] = v = pct(h); rows.append({"bias": b, "way": k, "notes": n, "one_pct": v[0], "lo": v[1], "hi": v[2]})
                if n == 9:
                    H[k] = h; g[k]["hits_9"] = int(h.sum()); g[k]["left_9"] = list(mean_band(r)); g[k]["max_9"] = int(r.max()); g[k]["left_class_pct"] = {c: float(100 * ((r >= lo) & (r <= hi)).mean()) for c, lo, hi in CLASS}
                    if b == MAIN: data += [{"way": k, "ask": i + 1, "left": int(r[i]), "one": int(h[i])} for i in range(ASKS)]
        g["width_minus_three_points"] = [100 * x for x in mean_band(H["width"].astype(float) - H["three"])]
        if b == MAIN: out["by_catalog"] = {str(z): {k: pct(hit(s, w, a, 9, way, z)[0]) for k, _, way, _, _ in WAYS} for z in (500, SONGS, SONGS_MAX)}
        out["by_bias"][nm] = g
    out["naive"] = {"kinds_three": 3 ** 8, "songs": SONGS, "places": SONGS * (LEN - 9 + 1), "zero_of_4000_limit_pct": float(100 * (1 - .05 ** (1 / ASKS)))}
    out["remake"] = []
    for z in REMAKES:
        s, w, a, _ = make_field(z); out["remake"].append({"seed": z, **{k: float(100 * hit(s, w, a, 9, way)[0].mean()) for k, _, way, _, _ in WAYS}})
    dump(out, "a3456_main.json"); write(RES / "a3456_by_notes.csv", rows); write(DATA / "a3456_asks.csv", data)
    M = out["by_bias"]["主"]

    # 図1：偏りごとの、9音で1曲に決まる割合
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.5), sharey=True)
    for ax, (nm, _) in zip(axs, BIAS):
        for i, (k, l, _, c, _) in enumerate(WAYS):
            v = out["by_bias"][nm][k]["by_notes_pct"]["9"]; f = out["by_bias"][nm][k]["formula_9_pct"]; ax.bar(i, v[0], .6, color=c, label=f"{l}の書き方"); edge(ax, i, v)
            ax.hlines(f, i - .4, i + .4, color=INK, ls=":", lw=1.4, zorder=6, label="割合の表から出した式の値" if i == 2 else None); ax.text(i, max(v[2], f) + 2, lab(v[0], 2) + "%", ha="center", fontsize=10)
        ax.set_xticks(range(3), [l for _, l, _, _, _ in WAYS]); ax.set_title(f"{nm}偏り" if nm != "主" else "主の偏り"); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
    axs[0].set_ylabel("1曲に決まる割合（%）"); axs[0].legend(frameon=False, fontsize=9, loc="upper left"); fig.suptitle("9音では、3通りの書き方はほぼ決まらず、音の幅の書き方は偏りで大きく動く", fontsize=13); fig.tight_layout()
    save(fig, "a3456_by_bias.png", SRC + "。目録5,000曲、9音、4,000回。細い縦線は95%の幅")

    # 図2：音の数ごと
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); N = list(range(5, 21))
    for k, l, _, c, mk in WAYS: ax.plot(N, [M[k]["by_notes_pct"][str(n)][0] for n in N], "-" + mk, color=c, ms=5.5, label=f"{l}の書き方")
    y = M["width"]["by_notes_pct"]["9"][0]; z = M["three"]["by_notes_pct"]["17"][0]; ax.plot((9, 17), (y, z), ":", color=INK, lw=1.2)
    ax.text(8.8, y + 2, lab(y, 1) + "%", ha="right", fontsize=10); ax.text(17.25, z - 4, lab(z, 1) + "%", fontsize=10)
    ax.set_xticks(N); ax.set(ylim=(0, 104), xlabel="続けて口ずさんだ音の数", ylabel="1曲に決まる割合（%）"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .06))
    ax.set_title("音の幅の9音と同じくらい決まるのに、3通りでは17音要る"); save(fig, "a3456_by_notes.png", SRC + "。目録5,000曲、4,000回、間違えずに口ずさんだとき。主の偏り")

    # 図3：9音で残る曲の分かれ方
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for i, (k, l, _, c, _) in enumerate(WAYS):
        for j, (n, _, _) in enumerate(CLASS):
            v = M[k]["left_class_pct"][n]; ax.bar(j + (i - 1) * .27, v, .26, color=c, label=f"{l}の書き方" if j == 0 else None); ax.text(j + (i - 1) * .27, v + 1.3, lab(v, 1), ha="center", fontsize=9)
    ax.set_xticks(range(5), [c for c, _, _ in CLASS]); ax.set(ylim=(0, 108), xlabel="9音を口ずさんだあとに残る曲", ylabel="口ずさんだ回の割合（%）"); ax.legend(frameon=False, loc="upper center")
    ax.set_title("3通りの書き方では、9音のあとも、ほとんどの回で21曲以上残る"); save(fig, "a3456_left_class.png", SRC + "。目録5,000曲、4,000回、主の偏り")


if __name__ == "__main__":
    main()
