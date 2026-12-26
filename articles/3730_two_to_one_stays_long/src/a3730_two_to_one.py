"""3730 縦横2対1の石は、3割軽くなるまで磨いても、長さと幅の比はいくつ残るのか？（石の角の取れ方）

石の断面だけの計算。縦横2対1の四角4,000個に、1回に始めの広さの0.2%ずつ欠けさせ、150回（3割）のあとの、
いちばん広い幅÷いちばん狭い幅を測る。1.5対1・3対1の四角、欠けの大きさ、決まり、作り直しでも数える。"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from common import *

NO = 3730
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


def scene(k=0, long=2.0, n=4000, marks=(0, 150), scale=1.0, flat=0.0, rest=False, faces=None):
    """marks は0.2%の欠けで数えた回。返り値は回ごとの測り値"""
    m = {t: round(t / scale) for t in marks}; T = max(m.values())
    _, kept = tumble(same_stones("box", n, long), [CHIP * scale] * T, seed=seed_of(k), flat=flat, rest=rest, marks=tuple(m.values())); o = {}; raw = {}
    w0 = widths(*kept[0])
    for t, i in m.items():
        p = kept[i]; a, b = widths(*p); r = roundness(*p); s = a / b; raw[t] = (p, a, b, s, r)
        o[str(t)] = {"loss_pct": float(100 - 100 * area(*p).mean()), "slim": band(basket_mean(s)), "slim_min": float(s.min()), "slim_p10": float(q_inv(s, .1)), "slim_p90": float(q_inv(s, .9)), "roundness": band(basket_mean(r)),
                     "wide": float(a.mean()), "thin": float(b.mean()), "wide_shrink_pct": float(100 * (1 - a.mean() / w0[0].mean())), "thin_shrink_pct": float(100 * (1 - b.mean() / w0[1].mean()))}
    return o, raw


def main():
    t0 = time.time(); out = {"field_check": check()}; print("場の確かめ", out["field_check"]["all_equal"]); M = (0, 50, 100, 150, 200, 250)
    out["main"], raw = scene(marks=M); print("主", out["main"]["150"], round(time.time() - t0, 1), flush=True)
    out["long"] = {str(q): scene(long=q, marks=M)[0] for q in (1.5, 3.0)}
    out["chip"] = {str(c): scene(scale=c / .2)[0]["150"] for c in (.4, .1, .05)}
    out["rules"] = {r: scene(**RULES[r])[0]["150"] for r in ("2割の回は面ごと欠ける", "そのときの広さの0.2%")}; print("決まり", round(time.time() - t0, 1), flush=True)
    out["remake"] = {str(seed_of(k)): scene(k)[0]["150"] for k in range(1, 6)}
    out["n10000"] = scene(n=10000)[0]["150"]; finish(out)

    # ---- 表 ----
    write_csv(RES / "by_loss.csv", [{"start": f"{q}対1", "loss_pct": x["loss_pct"], **flat3("slim", x["slim"]), "slim_min": x["slim_min"], "roundness_pct": x["roundness"]["value"], "wide": x["wide"], "thin": x["thin"], "wide_shrink_pct": x["wide_shrink_pct"], "thin_shrink_pct": x["thin_shrink_pct"]}
                                    for q, y in (("1.5", out["long"]["1.5"]), ("2", out["main"]), ("3", out["long"]["3.0"])) for x in y.values()])
    sets = [("主な場（0.2%）", out["main"]["150"])] + [(f"欠け{c}%", x) for c, x in out["chip"].items()] + list(out["rules"].items()) + [(f"作り直し（種{k}）", x) for k, x in out["remake"].items()] + [("10,000個", out["n10000"])]
    write_csv(RES / "settings.csv", [{"setting": n, "loss_pct": x["loss_pct"], **flat3("slim", x["slim"]), "slim_min": x["slim_min"], "roundness_pct": x["roundness"]["value"], "wide_shrink_pct": x["wide_shrink_pct"], "thin_shrink_pct": x["thin_shrink_pct"]} for n, x in sets])
    write_csv(DATA / "slimness_per_stone.csv", [{"stone": i, **{f"loss_{t // 5}pct": float(raw[t][3][i]) for t in M}} for i in range(4000)])

    # ---- 図1：1個目の石の形 ----
    fig, ax = plt.subplots(figsize=(10, 2.3)); fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=.88); W = same_stones("box", 1)[0][0].max(0)
    for j, t in enumerate((0, 50, 100, 150, 250)):
        at = (j * 1.95, 0); draw(ax, raw[0][0], 0, "none", at, edgecolor=INK, ls=":", lw=1.1, label="始めの形" if j == 0 else None); draw(ax, raw[t][0], 0, BROWN, at, alpha=.75, label="残った形" if j == 0 else None)
        ax.text(j * 1.95 + W[0] / 2, -.12, f"{t // 5}%軽い\n比 {raw[t][3][0]:.2f}・丸さ {raw[t][4][0]:.1f}%" if t else f"始め\n比 {raw[0][3][0]:.2f}・丸さ {raw[0][4][0]:.1f}%", ha="center", va="top", fontsize=9)
    ax.set_xlim(-.15, 4 * 1.95 + W[0] + .15); ax.set_ylim(-.5, 1.05); ax.set_aspect("equal"); ax.axis("off"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right"); ax.set_title("角は取れるが、細長さは残る（1回に始めの広さの0.2%ずつ欠ける場）")
    save(fig, "a3730_shapes.png", SRC + "。1個目の石。比は、いちばん広い幅÷いちばん狭い幅")

    # ---- 図2：比と、二つの幅 ----
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3)); x = [t / 5 for t in M]
    for q, y, ls in (("3対1", out["long"]["3.0"], "--"), ("2対1", out["main"], "-"), ("1.5対1", out["long"]["1.5"], ":")):
        v = [y[str(t)]["slim"]["value"] for t in M]; ax[0].plot(x, v, ls, marker="o", ms=4, color=BROWN, lw=2.4 if q == "2対1" else 1.5, label=q)
        ax[0].text(30, v[3] + .08, f"{round_half_up(v[3], 2):.2f}", ha="center", fontsize=9)
    ax[0].axhline(1, color=INK, ls=":", lw=1); ax[0].text(50, 1.03, "円なら1", ha="right", fontsize=8.5); ax[0].set_ylim(.9, 3.4); ax[0].set_ylabel("長さと幅の比の平均（軸は0.9から）"); ax[0].legend(frameon=False, title="始めの縦横", fontsize=9); ax[0].set_title("3割軽くなっても比は1から遠い")
    for key, name, fc in (("wide_shrink_pct", "いちばん広い幅", BROWN), ("thin_shrink_pct", "いちばん狭い幅", "white")):
        v = [out["main"][str(t)][key] for t in M]; ax[1].plot(x, v, "-o", color=BROWN, mfc=fc, ms=6, label=name); ax[1].text(30, v[3] + 1.6, f"{round_half_up(v[3], 1)}%", ha="right", fontsize=9)
    ax[1].set_ylim(0, 40); ax[1].set_ylabel("始めからの縮み（%）"); ax[1].legend(frameon=False, fontsize=9); ax[1].set_title("2対1の石で縮むのは、ほとんど広い幅")
    for a in ax: a.set_xlabel("軽くなった割合（%）"); a.set_xlim(-1, 52)
    fig.tight_layout(); save(fig, "a3730_ratio_and_widths.png", SRC + "。始めの形ごとに4,000個の平均")

    # ---- 図3：決まりを変える ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); rows = [("主な場（0.2%）", out["main"]["150"], BROWN), ("欠け0.05%", out["chip"]["0.05"], GRAY), ("欠け0.1%", out["chip"]["0.1"], GRAY), ("欠け0.4%", out["chip"]["0.4"], GRAY)] + [(n, z, GRAY) for n, z in out["rules"].items()]
    for i, (n, z, c) in enumerate(rows):
        s = z["slim"]["value"]; ax.plot([z["slim_p10"], z["slim_p90"]], [i, i], color=LIGHT, lw=6, solid_capstyle="butt", label="石の10%点〜90%点" if i == 0 else None); ax.plot(s, i, "o", color=c, ms=8, label={0: "主な場の平均", 1: "決まりを変えた場の平均"}.get(i)); ax.text(s, i - .24, f"{round_half_up(s, 4):.4f}", ha="center", fontsize=9)
    ax.axvline(np.sqrt(5), color=INK, ls=":", lw=1, label="始めの比2.2361"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(len(rows) - .5, -.6); ax.set_xlim(1, 2.5); ax.set_xlabel("3割軽くなる回数（150回分）のあとの、長さと幅の比（1が円）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left"); ax.set_title("欠けの大きさや決まりを変えても、比は1.7より大きい")
    save(fig, "a3730_rules.png", SRC + "。どれも3割軽い時点。「そのときの広さの0.2%」だけは、同じ150回で25.94%の減り")
    print("終わり", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
