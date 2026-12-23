"""3397 12人が輪になって両隣の2人の平均に合わせると、最初と最後の音の差は、全員の平均に合わせるときと、隣の1人へ順に合わせるときの、どちらに何ミリ秒近いのか？（合奏のそろい）

全員の平均・両隣・隣へ順の3つの決まりを、同じぶれで流して比べる。人数・直す割合・ぶれの形を変えた場も数える。
場面の種は使わない（共通の場の種3393の乱数に、決まりを当てるだけ）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の合奏（記事3397、乱数の種 3393）"
SEEDS = [339301, 339302, 339303, 339304, 339305]
SHAPES = [("主（左右対称の山の形）", "hill"), ("均しい", "flat"), ("時々大きい", "tails"), ("前の拍と似る", "alike"), ("ほかの人と似る", "shared")]


def G(z, *a, **k):
    return gap(play(z, *a, **k))


def band(t):
    """平均（か倍）と幅の下・上を辞書にする"""
    return {"mean": t[0], "low": t[1], "high": t[2]}


def up(t):
    """倍と幅を、何%広いかに直す"""
    return {"mean": (t[0] - 1) * 100, "low": (t[1] - 1) * 100, "high": (t[2] - 1) * 100}


def flat(prefix, d):
    return {prefix + ("" if k == "mean" else "_" + k): v for k, v in d.items()}


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(keys)
        for r in rows:
            w.writerow([round_half_up(r[k], 4) if isinstance(r[k], float) else r[k] for k in keys])


def write_main(out):
    with open(RES / "a3397_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


RULES = [("all", "全員の平均", BLUE, "o"), ("ring", "両隣の2人", GREEN, "s"), ("front", "隣の1人へ順に", ORANGE, "^")]


def three(z, **k):
    """3つの決まりの差と、両隣から見たそれぞれとの違い（同じ回で対にする）"""
    a, r, f = (G(z, to, **k) for to in ("all", "ring", "front"))
    d1, d2 = band(mean_band(r - a)), band(mean_band(f - r)); near = band(mean_band((f - r) - (r - a)))
    word = "どちらとも言えない" if near["low"] <= 0 <= near["high"] else ("全員の平均" if abs(r.mean() - a.mean()) < abs(f.mean() - r.mean()) else "隣へ順")
    if (r - a).mean() < 0 or (f - r).mean() < 0:
        word = "間にない（両隣がいちばん" + ("小さい）" if (r - a).mean() < 0 else "大きい）")
    return a, r, f, d1, d2, near, word


def row(name, value, runs, t):
    a, r, f, d1, d2, near, word = t
    return {name: value, "runs": runs, "all": float(a.mean()), "ring": float(r.mean()), "front": float(f.mean()),
            **flat("ring_minus_all", d1), **flat("front_minus_ring", d2), **flat("nearer_by", near), "near": word}


def main():
    out = start(); z = make_noise()
    t = three(z); a, r, f, d1, d2, near, word = t
    out["main"] = {"all": band(mean_band(a)), "ring": band(mean_band(r)), "front": band(mean_band(f)), "ring_minus_all": d1,
                   "front_minus_ring": d2, "nearer_by": near, "near": word, "ring_over_all": band(ratio_band(r, a))}

    # 隣・向かいとの差（式）
    C, D = cov_by_rule("ring", beats=300), cov_by_rule("all", beats=300)
    dist = [{"apart": m, "ring": float(np.sqrt(C[0, 0] + C[m, m] - 2 * C[0, m])), "all": float(np.sqrt(D[0, 0] + D[m, m] - 2 * D[0, m]))} for m in range(1, 7)]
    out["by_distance_rule"] = dist

    # 直す割合
    share = [row("share_pct", int(round(g * 100)), RUNS, t if g == SHARE else three(z, share=g)) for g in (.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1)]
    out["by_share"] = share
    grow = []
    for g in (.4, .95, 1):
        w = {to: width(play(z, to, g)).mean(1) for to in ("all", "ring", "front")}
        grow += [{"share_pct": int(round(g * 100)), "beat": k, **{to: float(v[k]) for to, v in w.items()}} for k in (10, 50, 100, 200, 300)]
    out["by_beat"] = grow

    # 人数。14人からは13人目より後のぶれを足す
    people = [row("people", n, RUNS, t if n == 12 else three(z, people=n)) for n in (3, 4, 5, 6, 8, 10, 12)]
    zz = np.concatenate([z[:, :, :2000], make_noise(part=2)[:, :, :2000]], 1)
    people += [row("people", n, 2000, three(zz, people=n)) for n in (16, 20, 24)]
    zz = np.concatenate([zz[:, :, :1000], make_noise(part=3)[:, :, :1000]], 1)
    people.append(row("people", 36, 1000, three(zz, people=36))); del zz
    out["by_people"] = people
    o3 = G(z, "others", people=3); out["three_people_ring_equals_others"] = float(np.abs(o3 - G(z, "ring", people=3)).max())

    # ぶれの形、その拍の音だけに付くぶれ
    shape = [row("shape", n, RUNS, t if s == "hill" else three(make_noise(shape=s))) for n, s in SHAPES]
    H = make_noise(part=1); shape.append(row("shape", "その拍の音だけのぶれ10も足す", RUNS, three(z, hand=10 * H))); del H
    out["by_shape"] = shape
    out["remake"] = [row("seed", s, RUNS, three(make_noise(s))) for s in SEEDS]

    write_main(out)
    write_csv(RES / "by_share.csv", share); write_csv(RES / "by_people.csv", people); write_csv(RES / "by_shape.csv", shape)
    write_csv(RES / "remake.csv", out["remake"]); write_csv(DATA / "by_distance.csv", dist); write_csv(DATA / "by_beat.csv", grow)

    # 図1：3つの決まり
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for i, (to, name, c, m) in enumerate(RULES):
        v = out["main"][to]; ax.bar(i, v["mean"], color=c, width=.42)
        ax.errorbar(i, v["mean"], [[v["mean"] - v["low"]], [v["high"] - v["mean"]]], color=INK, lw=1, capsize=3)
        ax.text(i, v["mean"] + 1.5, f"{round_half_up(v['mean'], 4)}", ha="center", fontsize=11)
    for x, lo, hi in ((.29, a.mean(), r.mean()), (1.29, r.mean(), f.mean())):
        ax.annotate("", (x, hi), (x, lo), arrowprops=dict(arrowstyle="<->", color=INK, lw=1)); ax.plot([x - .08, x + .5], [lo, lo], ":", color=INK, lw=.8); ax.plot([x - .08, x + .5], [hi, hi], ":", color=INK, lw=.8)
        ax.text(x + .04, (lo + hi) / 2, f"{round_half_up(hi - lo, 4)}", fontsize=10, va="center", ha="left")
    ax.set_xticks(range(3)); ax.set_xticklabels([v[1] for v in RULES]); ax.set_ylim(0, 86); ax.set_ylabel("最初と最後の音の差の平均（ミリ秒）")
    ax.set_title("両隣に合わせる12人の差は、全員の平均の方に近い\n（直す割合40%・ぶれ10ミリ秒）", fontsize=12)
    save(fig, "a3397_three_rules.png", SRC + "。棒の上の細い線は平均の確かさの幅")

    # 図2：何人離れているか
    fig, ax = plt.subplots(figsize=(7.6, 4.4)); m = [d["apart"] for d in dist]
    ax.plot(m, [d["ring"] for d in dist], "-s", color=GREEN, label="両隣の2人に合わせる"); ax.plot(m, [d["all"] for d in dist], "-o", color=BLUE, label="全員の平均に合わせる")
    for d in dist:
        ax.text(d["apart"], d["ring"] + (1 if d["apart"] > 1 else -2.4), f"{round_half_up(d['ring'], 4)}", ha="center", fontsize=9)
    ax.text(6, dist[5]["all"] - 2.2, f"{round_half_up(dist[5]['all'], 4)}", ha="center", fontsize=9)
    ax.set_ylim(0, 34); ax.set_xlabel("輪の上で何人離れているか（6人離れた人が向かい側）"); ax.set_ylabel("2人の時刻の差の標準偏差（ミリ秒）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("両隣に合わせると、隣とはそろい、遠い人とは開く（式の値）", fontsize=12)
    save(fig, "a3397_by_distance.png", SRC)

    # 図3：人数と割合
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for to, name, c, mk in RULES:
        axes[0].plot([p["people"] for p in people], [p[to] for p in people], "-" + mk, color=c, label=name, ms=5)
        axes[1].plot([p["share_pct"] for p in share], [p[to] for p in share], "-" + mk, color=c, label=name, ms=5)
    axes[0].set_xticks([3, 6, 8, 12, 16, 20, 24, 36]); axes[0].set_xlabel("人数（直す割合40%）"); axes[0].set_title("人数を増やすと、隣へ順の側へ寄る", fontsize=12)
    axes[1].set_xlabel("直す割合（%、12人）"); axes[1].set_title("試した割合では、100%だけ両隣がいちばん大きい", fontsize=12); axes[1].set_xticks(range(10, 101, 10))
    for ax in axes:
        ax.set_ylim(0, None); ax.set_ylabel("最初と最後の音の差の平均（ミリ秒）"); ax.legend(frameon=False, fontsize=9.5)
    axes[1].legend(frameon=False, fontsize=9.5, loc="lower left"); fig.tight_layout()
    save(fig, "a3397_people_share.png", SRC + "。16〜24人は2,000回、36人は1,000回、ほかは4,000回")


if __name__ == "__main__":
    main()
