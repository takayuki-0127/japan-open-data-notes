"""3399 12人のうち並びの6人目だけぶれが3倍のとき、残る11人どうしの差は、全員の平均に合わせる決まりと隣の1人へ順に合わせる決まりとで、それぞれ何%広がるのか？（合奏のそろい）

全員のぶれが同じ場と、6人目だけ3倍の場を同じ乱数で流し、6人目を除いた11人の差を比べる。並ぶ場所も変える。
場面の種は使わない（共通の場の種3393の乱数に、決まりを当てるだけ）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の合奏（記事3399、乱数の種 3393）"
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
    with open(RES / "a3399_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def rest(z, to, who, size, share=SHARE, people=PEOPLE):
    """who 人目だけぶれを size 倍にしたときと、そのままのときの、残りの人どうしの差［回］"""
    s = np.ones(people); s[who - 1] = size; keep = [i for i in range(people) if i != who - 1]
    return gap(play(z, to, share, people, scale=s)[:, keep]), gap(play(z, to, share, people)[:, keep])


def row(name, value, a, c):
    return {name: value, "same_shake": float(c.mean()), "one_changed": float(a.mean()), **flat("wider_pct", up(ratio_band(a, c)))}


def main():
    out = start(); z = make_noise(); ALL, FRONT, RING = "全員の平均", "隣の1人へ順に", "両隣の2人"
    out["main"] = {}
    for to, name in (("all", ALL), ("front", FRONT), ("ring", RING)):
        a, c = rest(z, to, 6, 3); out["main"][to] = {"same_shake": band(mean_band(c)), "one_triple": band(mean_band(a)), "wider_pct": up(ratio_band(a, c)), "largest_change": float(np.abs(a - c).max())}
    s = np.ones(12); s[5] = 3
    x, y = play(z, scale=s), play(z); keep = [i for i in range(12) if i != 5]
    out["all_largest_beat_change"] = float(np.abs(width(x[:, keep]) - width(y[:, keep])).max())
    out["all_rule_11"] = float(gap_by_rule(11)); rt = lambda p: np.sqrt(p.mean())
    out["all_beat200_off"] = {"same_shake": band(boot_band(rt, x_off(y))), "one_triple": band(boot_band(rt, x_off(x)))}; del x, y

    # 並ぶ場所
    place = []
    for w in range(1, 13):
        a, c = rest(z, "front", w, 3); d, e = rest(z, "all", w, 3)
        place.append({**row("place", w, a, c), "all_wider_pct": round_half_up((d.mean() / e.mean() - 1) * 100, 9) + 0.0})
    out["by_place"] = place

    # ぶれの倍率
    size = []
    for k in (0, .5, 1, 2, 3, 5, 10):
        r = {"times": k}
        for to in ("front", "ring", "all"):
            r.update(flat(to + "_wider_pct", up(ratio_band(*rest(z, to, 6, k)))))
        size.append(r)
    out["by_size"] = size

    # ほかの合わせ方
    lin = np.linspace(.1, .9, 12); ways = [row("way", n, *rest(z, to, w, 3)) for n, to, w in
        (("自分を除いた平均・6人目", "others", 6), ("先頭の1人・6人目", "lead", 6), ("先頭の1人・先頭の人自身が3倍", "lead", 1), ("いちばん遅い人・6人目", "slow", 6), ("両隣の2人・6人目", "ring", 6), ("両隣の2人・1人目", "ring", 1))]
    ways.append(row("way", "全員の平均・直す割合が1人目10%〜12人目90%", *rest(z, "all", 6, 3, lin)))
    out["by_way"] = ways
    twelve = [row("rule", n, G(z, to, scale=s), G(z, to)) for to, n in (("all", ALL), ("front", FRONT), ("ring", RING))]
    out["all_12_people"] = twelve
    share = [row("share_pct", int(round(g * 100)), *rest(z, "front", 6, 3, g)) for g in (.1, .2, .4, .7, 1)]
    out["by_share_front"] = share; shape = []
    for n, q in SHAPES:
        v = z if q == "hill" else make_noise(shape=q); a, c = rest(v, "all", 6, 3)
        shape.append({**row("shape", n, *rest(v, "front", 6, 3)), "all_wider_pct": round_half_up((a.mean() / c.mean() - 1) * 100, 9) + 0.0})
    H = 10 * make_noise(part=1); f = lambda to, sc: gap(play(z, to, scale=sc, hand=H)[:, keep]); a, c = f("all", s), f("all", None)
    shape.append({**row("shape", "その拍の音だけのぶれ10も足す", f("front", s), f("front", None)), "all_wider_pct": round_half_up((a.mean() / c.mean() - 1) * 100, 9) + 0.0}); del H
    out["by_shape_front"] = shape
    out["remake"] = [row("seed", s1, *rest(make_noise(s1), "front", 6, 3)) for s1 in SEEDS]

    write_main(out)
    write_csv(RES / "by_place.csv", place); write_csv(RES / "by_size.csv", size); write_csv(RES / "by_way.csv", ways); write_csv(RES / "all_12_people.csv", twelve)
    write_csv(RES / "by_share_front.csv", share); write_csv(RES / "by_shape_front.csv", shape); write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "main_bars.csv", [{"rule": to, "same_shake": v["same_shake"]["mean"], "one_triple": v["one_triple"]["mean"]} for to, v in out["main"].items()])

    # 図1
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, (to, c) in enumerate((("all", BLUE), ("front", ORANGE), ("ring", GREEN))):
        v = out["main"][to]
        for dx, k, kw in ((-.19, "same_shake", dict(color="white", edgecolor=c, lw=1.8)), (.19, "one_triple", dict(color=c, edgecolor=c, lw=1.8))):
            ax.bar(i + dx, v[k]["mean"], width=.34, **kw); ax.errorbar(i + dx, v[k]["mean"], [[v[k]["mean"] - v[k]["low"]], [v[k]["high"] - v[k]["mean"]]], color=INK, lw=1, capsize=3)
            ax.text(i + dx, v[k]["mean"] + 1.5, f"{round_half_up(v[k]['mean'], 4)}", ha="center", fontsize=9)
        p = round_half_up(v["wider_pct"]["mean"], 2) + 0.0; ax.text(i, max(v["same_shake"]["mean"], v["one_triple"]["mean"]) + 7, "0%（作りどおり）" if to == "all" else f"＋{p}%", ha="center", fontsize=11, weight="bold")
    ax.bar(0, 0, color="white", edgecolor=INK, label="全員のぶれが同じ"); ax.bar(0, 0, color=INK, label="6人目だけぶれが3倍")
    ax.set_xticks(range(3)); ax.set_xticklabels(["全員の平均に合わせる", "隣の1人へ順に合わせる", "両隣の2人に合わせる"]); ax.set_ylim(0, 112); ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9.5)
    ax.set_ylabel("6人目を除いた11人の差の平均（ミリ秒）"); ax.set_title("並びの6人目だけぶれが3倍のとき、残る11人どうしの差", fontsize=12)
    save(fig, "a3399_eleven_people.png", SRC + "。棒の上の細い線は平均の確かさの幅")

    # 図2
    fig, ax = plt.subplots(figsize=(8, 4.4)); X = [p["place"] for p in place]
    ax.plot(X, [p["wider_pct"] for p in place], "-^", color=ORANGE, label="隣の1人へ順に合わせる"); ax.plot(X, [p["all_wider_pct"] for p in place], "-o", color=BLUE, label="全員の平均に合わせる（どこでも0%。作りどおり）")
    for p in place:
        ax.text(p["place"] + (.15 if p["place"] == 1 else 0), p["wider_pct"] + {1: -1, 2: -8}.get(p["place"], 3.5), f"{round_half_up(p['wider_pct'], 2) + 0.0:g}", ha="left" if p["place"] == 1 else "center", fontsize=9)
    ax.set_xticks(X); ax.set_ylim(-4, 110); ax.set_xlabel("ぶれが3倍の人は並びの何人目か"); ax.set_ylabel("残る11人の差の広がり（%）"); ax.legend(frameon=False)
    ax.set_title("隣へ順では、ぶれが3倍の人の並ぶ場所で答えが動く", fontsize=12)
    save(fig, "a3399_by_place.png", SRC)

    # 図3
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4)); ax = axes[0]; X = range(len(size))
    for to, n, c, m in (("front", FRONT, ORANGE, "^"), ("ring", RING, GREEN, "s"), ("all", ALL, BLUE, "o")):
        ax.plot(X, [v[to + "_wider_pct"] for v in size], "-" + m, color=c, label=n)
    ax.axhline(0, color=INK, lw=.8, ls=":"); ax.set_xticks(X); ax.set_xticklabels([f"{v['times']:g}倍" for v in size]); ax.set_xlabel("6人目のぶれ（ほかの11人に比べて）"); ax.set_ylabel("残る11人の差の広がり（%）")
    ax.legend(frameon=False); ax.set_title("6人目のぶれの大きさを変える", fontsize=12); ax = axes[1]
    for i, (to, c) in enumerate((("all", BLUE), ("front", ORANGE), ("ring", GREEN))):
        for dx, v, kw in ((-.19, out["main"][to]["wider_pct"]["mean"] + 0.0, dict(color=c, edgecolor=c)), (.19, twelve[i]["wider_pct"], dict(color="white", edgecolor=c, hatch="//"))):
            ax.bar(i + dx, v, width=.34, lw=1.5, **kw); ax.text(i + dx, v + .7, f"{abs(round_half_up(v, 2)):g}", ha="center", fontsize=9.5)
    ax.bar(0, 0, color=INK, label="残る11人どうし"); ax.bar(0, 0, color="white", edgecolor=INK, hatch="//", label="6人目も入れた12人")
    ax.set_xticks(range(3)); ax.set_xticklabels([ALL, FRONT, RING]); ax.set_ylabel("差の広がり（%）"); ax.set_ylim(0, 44); ax.legend(frameon=False, loc="upper right"); ax.set_title("6人目も入れて数えると、向きが入れかわる", fontsize=12); fig.tight_layout()
    save(fig, "a3399_size_and_twelve.png", SRC + "。左の横軸の目盛りの間は、倍率の間に比例しない")


def x_off(x):
    """200拍目の、12人の平均の時刻の2乗［回］"""
    return x[200].mean(0) ** 2


if __name__ == "__main__":
    main()
