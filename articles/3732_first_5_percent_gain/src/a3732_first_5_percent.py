"""3732 でたらめな形の石で、始めの5%を減らす間に増える丸さは、次の5%を減らす間に増える丸さの何倍なのか？（石の角の取れ方）

石の断面だけの計算。共通の場の10,000個を100回当て（2割軽くする）、5%軽くなるごとの丸さの増えを比べる。"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from common import *

NO = 3732
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。石の断面だけの計算（乱数の種 {FIELD_SEED}）"
# 決まりを1つだけ変えた6通り。scale は欠けの大きさの倍（回数はその分の1）
RULES = {"欠けを半分（0.1%）": dict(scale=.5), "欠けを2倍（0.4%）": dict(scale=2), "始めの面が5つ": dict(faces=5), "始めの面が9つ": dict(faces=9),
         "2割の回は面ごと欠ける": dict(flat=.2), "そのときの広さの0.2%": dict(rest=True)}


def seed_of(k):
    """k＝0 は主な場、1〜5 は作り直しの場の種"""
    return FIELD_SEED * 100 + k if k else FIELD_SEED


def band(v):
    return dict(zip(("value", "band_low", "band_high"), mean_band(v)))


def ratio(a, b):
    return dict(zip(("value", "band_low", "band_high"), ratio_band(a, b)))


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader()
        w.writerows({k: ((f"{x:.6f}" if abs(x) >= 5e-7 else "0.000000") if isinstance(x, float) else x) for k, x in r.items()} for r in rows)


def flat3(name, d):
    return {name: d["value"], name + "_band_low": d["band_low"], name + "_band_high": d["band_high"]}


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def draw(ax, p, i, color, at=(0.0, 0.0), **kw):
    """i 番目の石の形を描く（真ん中は、角の座標のもとの点のまま）"""
    ax.add_patch(Polygon(p[0][i, :p[1][i]] + np.array(at), closed=True, facecolor=color, **kw))


def finish(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


M = (0, 25, 50, 75, 100)                                  # 0.2%の欠けで数えた回。5%ずつ


def scene(k=0, scale=1.0, flat=0.0, rest=False, faces=FACES, more=()):
    s = random_stones(seed=seed_of(k), faces=faces); m = {t: (int(np.floor(t / scale)), int(np.ceil(t / scale))) for t in M + tuple(more)}      # 回数が割り切れない所は、前後の回の丸さの平均
    _, kept = tumble(s, [CHIP * scale] * m[100][1], seed=seed_of(k), flat=flat, rest=rest, marks=tuple(i for x in m.values() for i in x)); r = {t: (roundness(*kept[i]) + roundness(*kept[j])) / 2 if i != j else roundness(*kept[i]) for t, (i, j) in m.items()}
    b = {t: basket_mean(x) for t, x in r.items()}; g = [b[y] - b[x] for x, y in zip(M, M[1:])]
    o = {"round": [band(b[t]) for t in M], "gain": [band(x) for x in g], "ratio_1st_2nd": ratio(g[0], g[1]), "ratio_2nd_3rd": ratio(g[1], g[2]), "ratio_3rd_4th": ratio(g[2], g[3]), "share_first_pct": {n: 100 * x for n, x in ratio(g[0], sum(g)).items()},
         "stones_second_larger_pct": float(((r[25] - r[0]) < (r[50] - r[25])).mean() * 100)}
    return o, r, b, {t: kept[i] for t, (i, _) in m.items()}


def main():
    t0 = time.time(); out = {"field_check": check()}; print("場の確かめ", out["field_check"]["all_equal"])
    P = tuple(range(5, 100, 5)); out["main"], r, b, shapes = scene(more=tuple(t for t in P if t not in M)); print(out["main"]["ratio_1st_2nd"], round(time.time() - t0, 1), flush=True)
    T = tuple(range(0, 101, 5)); out["gain_per_1pct"] = [band(b[y] - b[x]) for x, y in zip(T, T[1:])]
    g1, g2 = r[25] - r[0], r[50] - r[25]; out["gain_quantiles"] = {n: [float(q_inv(g, q)) for q in (.1, .5, .9)] for n, g in (("first", g1), ("second", g2))}
    q = np.argsort(np.argsort(r[0], kind="stable"), kind="stable") * 4 // len(r[0]); out["by_start_quarter"] = [{"round_start": float(r[0][q == i].mean()), "gain_first": float(g1[q == i].mean()), "gain_second": float(g2[q == i].mean()), "ratio": float(g1[q == i].mean() / g2[q == i].mean()), "second_larger_pct": float((g1 < g2)[q == i].mean() * 100)} for i in range(4)]
    out["chip"] = {}
    for c in (.4, .1, .05):
        x, _, bb, _ = scene(scale=c / .2, more=(12.5, 37.5) if c < .2 else ()); out["chip"][str(c)] = x
        if c < .2: h = [bb[12.5] - bb[0], bb[25] - bb[12.5], bb[37.5] - bb[25], bb[50] - bb[37.5]]; x["gain_2.5pct_steps"] = [band(y) for y in h]; x["ratio_2.5pct_1st_2nd"] = ratio(h[0], h[1])
        print(c, x["ratio_1st_2nd"], round(time.time() - t0, 1), flush=True)
    out["rules"] = {n: scene(**RULES[n])[0] for n in ("始めの面が5つ", "始めの面が9つ", "2割の回は面ごと欠ける", "そのときの広さの0.2%")}; out["remake"] = {str(seed_of(k)): scene(k)[0] for k in range(1, 6)}
    out["picture_stone"] = 0 if g1[0] > g2[0] else int(np.flatnonzero(g1 > g2)[0]); finish(out)

    # ---- 表 ----
    write_csv(RES / "gain_by_5pct.csv", [{"from_pct": 5 * j, "to_pct": 5 * j + 5, "round_from": out["main"]["round"][j]["value"], "round_to": out["main"]["round"][j + 1]["value"], **flat3("gain_pt", x)} for j, x in enumerate(out["main"]["gain"])])
    sets = [("主な場（0.2%）", out["main"])] + [(f"欠け{c}%", x) for c, x in out["chip"].items()] + list(out["rules"].items()) + [(f"作り直し（種{k}）", x) for k, x in out["remake"].items()]
    write_csv(RES / "settings.csv", [{"setting": n, "gain_first_pt": x["gain"][0]["value"], "gain_second_pt": x["gain"][1]["value"], **flat3("ratio", x["ratio_1st_2nd"]), "stones_second_larger_pct": x["stones_second_larger_pct"]} for n, x in sets])
    write_csv(DATA / "gain_per_1pct.csv", [{"from_pct": j, "to_pct": j + 1, **flat3("gain_pt", x)} for j, x in enumerate(out["gain_per_1pct"])])
    write_csv(DATA / "gains_per_stone.csv", [{"stone": j, "round_start": float(r[0][j]), "gain_first_5pct": float(g1[j]), "gain_next_5pct": float(g2[j])} for j in range(len(g1))])

    # ---- 図1：同じ石が5%ずつ軽くなる ----
    i = out["picture_stone"]; fig, axes = plt.subplots(1, 5, figsize=(12, 3.1)); fig.subplots_adjust(left=.01, right=.99, bottom=.08, top=.8, wspace=.05)
    for ax, t in zip(axes, M):
        draw(ax, shapes[0], i, "none", edgecolor=INK, ls=":", lw=1.1, label="始めの形"); draw(ax, shapes[t], i, BLUE, alpha=.8, label="残った形"); ax.set_xlim(-.85, .85); ax.set_ylim(-.85, .85); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title((f"{t // 5}%軽い" if t else "始め") + f"\n丸さ {round_half_up(r[t][i], 1)}%", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=8.5, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.1)); fig.suptitle("5%ずつ軽くなる1つの石", y=1.05); save(fig, "a3732_shapes.png", SRC + f"。{i + 1}個目の石。1回に始めの広さの0.2%ずつ欠ける")

    # ---- 図2：5%ごとと1%ごとの増え ----
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.4)); v = [x["value"] for x in out["main"]["gain"]]; ax[0].bar(range(4), v, .6, color=BLUE, label="共通の場（0.2%）")
    for j, x in enumerate(out["main"]["gain"]): ax[0].plot([j, j], [x["band_low"], x["band_high"]], color=INK, lw=1.4); ax[0].text(j, x["value"] + .15, f"{round_half_up(x['value'], 2):.2f}", ha="center", fontsize=10)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["始めの5%", "5〜10%", "10〜15%", "15〜20%"]); ax[0].set_ylim(0, 6.4); ax[0].set_ylabel("丸さの増え（ポイント）"); ax[0].set_xlabel("軽くなった割合"); ax[0].set_title("5%ごとの増え"); ax[0].legend(frameon=False, fontsize=9)
    ax[1].bar(np.arange(20) + .5, [x["value"] for x in out["gain_per_1pct"]], .85, color=BLUE, label="共通の場（0.2%）"); ax[1].set_ylim(0, 2); ax[1].set_xticks(range(0, 21, 5)); ax[1].set_xlabel("軽くなった割合（%）"); ax[1].set_ylabel("1%ごとの丸さの増え（ポイント）"); ax[1].set_title("1%ごとに分けた増え"); ax[1].legend(frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3732_gains.png", SRC + "。10,000個の平均。左の黒い線は平均の幅")

    # ---- 図3：置き方ごとの倍 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.8)); rows = [("主な場（0.2%）", out["main"], BLUE), ("欠け0.05%", out["chip"]["0.05"], ORANGE), ("欠け0.1%", out["chip"]["0.1"], ORANGE), ("欠け0.4%", out["chip"]["0.4"], ORANGE)] + [(n, x, GRAY) for n, x in out["rules"].items()]
    names = {0: "主な場", 1: "欠けの大きさを変えた場", 4: "ほかの決まりを変えた場"}
    for j, (n, x, c) in enumerate(rows):
        z = x["ratio_1st_2nd"]; ax.plot([z["band_low"], z["band_high"]], [j, j], color=INK, lw=1.4); ax.plot(z["value"], j, "o", color=c, ms=8, label=names.get(j)); ax.text(z["value"], j - .25, f"{round_half_up(z['value'], 2):.2f}倍", ha="center", fontsize=9)
    ax.axvline(1, color=INK, ls=":", lw=1); ax.text(1.03, 7.35, "1倍（増えが同じ）", fontsize=8.5); ax.set_yticks(range(len(rows))); ax.set_yticklabels([x[0] for x in rows]); ax.set_ylim(len(rows) - .4, -.7); ax.set_xlim(.8, 4.3); ax.set_xlabel("始めの5%の増え÷次の5%の増え（倍。軸は0.8から）"); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, .92)); ax.set_title("倍は欠けの大きさで動くが、どれも2倍を超える")
    save(fig, "a3732_ratio_rules.png", SRC + "。黒い線は幅（かご50個）")
    print("終わり", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
