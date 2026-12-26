"""3731 同じ2割の重さを減らすのに、1回の欠けを始めの0.05%・0.2%・0.8%・2%と大きくすると、円に足りない分は何倍ずつ残るのか？（石の角の取れ方）

石の断面だけの計算。同じ10,000個を、欠けの大きさと回数だけを変えて同じ2割だけ軽くし、
円に足りない分（100−丸さ）を、0.2%で欠けるときを1として比べる。"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from common import *

NO = 3731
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


ASK = (.05, .2, .8, 2.0)                                  # 問いの4つの大きさ（始めの広さに対する %）
ALL = (.025, .05, .1, .2, .4, .8, 1.0, 2.0)


def hits_of(c, loss=20):
    return round(loss / c)


def scene(k=0, sizes=ASK, base=.2, loss=20, flat=0.0, rest=False, faces=FACES, keep=False):
    """欠けの大きさごとの、2割軽くなったときの円に足りない分（かごごと）と、1割の時点の値（回数が割り切れる大きさだけ）"""
    s = random_stones(seed=seed_of(k), faces=faces); v, half, end = {}, {}, {0: s}
    for c in sizes:
        T = hits_of(c, loss); mid = (T // 2,) if T % 2 == 0 else (); e, m = tumble(s, [c / 100] * T, seed=seed_of(k), flat=flat, rest=rest, marks=mid)
        v[c] = basket_mean(100 - roundness(*e)); end[c] = e if keep else None
        if mid: half[c] = basket_mean(100 - roundness(*m[mid[0]]))
    tab = lambda d: {str(c): {"hits": hits_of(c, loss) // (2 if d is half else 1), "lack": band(x), "ratio": ratio(x, d[base])} for c, x in d.items()}
    return {"after_20pct": tab(v), "after_10pct": tab(half)}, v, end


def main():
    t0 = time.time(); out = {"field_check": check()}; print("場の確かめ", out["field_check"]["all_equal"])
    out["main"], v, end = scene(sizes=ALL, keep=True); print({c: x["ratio"]["value"] for c, x in out["main"]["after_20pct"].items()}, round(time.time() - t0, 1), flush=True)
    out["ratio_2_to_0.05"] = ratio(v[2.0], v[.05]); start = random_stones(); out["start_lack"] = band(basket_mean(100 - roundness(*start)))
    out["step_ratios"] = {"0.05/0.025": ratio(v[.05], v[.025]), "0.1/0.05": ratio(v[.1], v[.05]), "0.2/0.1": ratio(v[.2], v[.1]), "0.4/0.2": ratio(v[.4], v[.2]), "0.8/0.4": ratio(v[.8], v[.4]), "2/1": ratio(v[2.0], v[1.0])}
    r = {c: roundness(*end[c]) for c in ASK}; out["stones_small_chip_less_round_pct"] = {f"{a}と{b}": float((r[a] < r[b]).mean() * 100) for a, b in ((.05, .2), (.2, .8), (.8, 2.0), (.05, 2.0))}
    area_loss = {str(c): float(100 - 100 * area(*end[c]).mean()) for c in ASK}; out["loss_check_pct"] = area_loss
    out["rules"] = {"欠けを全部半分（0.1%を1とする）": {str(2 * c): {"ratio": ratio(v[c], v[.1])} for c in (.025, .1, .4, 1.0)}}
    for n in ("始めの面が5つ", "始めの面が9つ", "2割の回は面ごと欠ける", "そのときの広さの0.2%"):
        out["rules"]["欠けを、そのときの広さに対する割合にする" if n.startswith("その") else n] = scene(**RULES[n])[0]["after_20pct"]; print(n, round(time.time() - t0, 1), flush=True)
    out["remake"] = {str(seed_of(k)): scene(k)[0]["after_20pct"] for k in (1, 2, 3)}; finish(out)

    # ---- 表 ----
    write_csv(RES / "by_chip.csv", [{"loss_pct": L, "chip_pct": c, "hits": x["hits"], **flat3("lack_pt", x["lack"]), **flat3("ratio_to_0.2", x["ratio"])} for L, d in ((20, "after_20pct"), (10, "after_10pct")) for c, x in out["main"][d].items()])
    write_csv(RES / "settings.csv", [{"setting": n, "chip_pct_as_asked": c, **flat3("ratio", x["ratio"])} for n, d in [("主な場", {str(c): out["main"]["after_20pct"][str(c)] for c in ASK})] + list(out["rules"].items()) + [(f"作り直し（種{k}）", x) for k, x in out["remake"].items()] for c, x in d.items()])
    write_csv(DATA / "lack_per_basket.csv", [{"basket": i, **{f"chip_{c}pct": float(v[c][i]) for c in ALL}} for i in range(BASKETS)])

    # ---- 図1：同じ石の、欠けの大きさごとの形 ----
    ok = r[.05] > r[.2]; ok &= (r[.2] > r[.8]) & (r[.8] > r[2.0]); i = int(np.flatnonzero(ok)[0]); out["picture_stone"] = i; finish(out)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.5))
    for ax, c in zip(axes, ASK):
        draw(ax, start, i, "none", edgecolor=INK, ls=":", lw=1.1, label="始めの形"); draw(ax, end[c], i, BLUE if c == .2 else ORANGE, alpha=.8)
        ax.set_xlim(-.85, .85); ax.set_ylim(-.85, .85); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"1回{c:g}%×{hits_of(c)}回\n円に足りない分 {round_half_up(100 - r[c][i], 1)}", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, -.12)); fig.subplots_adjust(left=.01, right=.99, bottom=.06, top=.8, wspace=.05); fig.suptitle("同じ石を、同じ2割だけ軽くした形", y=1.04)
    save(fig, "a3731_shapes.png", SRC + f"。{i + 1}個目の石（欠けが小さいほど丸い、平均と同じ順になる最初の石）")

    # ---- 図2：円に足りない分 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5)); d = out["main"]["after_20pct"]
    for j, c in enumerate(ASK):
        z = d[str(c)]; y = z["lack"]["value"]; ax.bar(j, y, .58, color=BLUE if c == .2 else ORANGE, label={.2: "共通の場（0.2%）", .05: "欠けの大きさを変えた場"}.get(c)); ax.plot([j, j], [z["lack"]["band_low"], z["lack"]["band_high"]], color=INK, lw=1.5)
        ax.text(j, y + .2, f"{round_half_up(y, 2):.2f}ポイント\n（{round_half_up(z['ratio']['value'], 2):.2f}倍）", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{c:g}%×{hits_of(c)}回" for c in ASK]); ax.set_ylim(0, 11.8); ax.set_xlabel("1回に欠ける大きさ×回数（どれも2割軽くなる）"); ax.set_ylabel("円に足りない分の平均（ポイント）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("欠けが大きいほど足りない分は多いが、欠けの倍ほどは増えない")
    save(fig, "a3731_lack.png", SRC + "。10,000個。黒い線は平均の幅（かご50個）")

    # ---- 図3：大きさを細かく変えたとき、1割と2割 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); X = np.array(ALL)
    ax.plot(X, [d[str(c)]["lack"]["value"] for c in ALL], "-", color=ORANGE, lw=1.5, zorder=1)
    ax.scatter([c for c in ALL if c != .2], [d[str(c)]["lack"]["value"] for c in ALL if c != .2], color=ORANGE, s=40, zorder=2, label="2割軽くなったとき"); ax.scatter([.2], [d["0.2"]["lack"]["value"]], color=BLUE, s=60, zorder=3, label="2割軽くなったとき（共通の場0.2%）")
    h = out["main"]["after_10pct"]; hc = [c for c in ALL if str(c) in h]; ax.plot(hc, [h[str(c)]["lack"]["value"] for c in hc], "--o", color=ORANGE, mfc="white", lw=1.2, ms=6, label="1割軽くなったとき（0.8%は回数が割り切れず、無い）")
    ax.axhline(out["start_lack"]["value"], color=INK, ls=":", lw=1); ax.text(.024, out["start_lack"]["value"] + .2, "始めの形", fontsize=9); ax.set_xscale("log"); ax.set_xticks(ALL); ax.set_xticklabels([f"{c:g}" for c in ALL]); ax.minorticks_off(); ax.set_ylim(0, 14.5); ax.set_xlabel("1回に欠ける大きさ（始めの広さに対する%。1目盛りの幅は倍率でそろえた）"); ax.set_ylabel("円に足りない分の平均（ポイント）")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("0.025%まで細かくしても、足りない分は残る")
    save(fig, "a3731_by_size.png", SRC + "。10,000個の平均")
    print("終わり", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
