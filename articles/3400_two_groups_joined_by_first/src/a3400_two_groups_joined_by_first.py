"""3400 6人ずつの2つの組がそれぞれ組の平均に合わせ、組の1人目どうしだけが互いに合わせると、12人全体の差は、全員の平均に合わせるときより何%広いのか？（合奏のそろい）

2つの組のつなぎ方を3通り（と、つながない場）流し、全員の平均に合わせる場と比べる。向きが逆になる例も180通りで探す。
場面の種は使わない（共通の場の種3393の乱数に、決まりを当てるだけ）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の合奏（記事3400、乱数の種 3393）"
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
    with open(RES / "a3400_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


WAYS = [("two", "1人目は相手の組の1人目だけ、ほかは組の平均（主）"), ("two_both", "1人目は組の平均と相手の1人目の真ん中"), ("to_first", "1人目どうしは互いに、ほかは自分の組の1人目に")]


def groups(noise, way, share=SHARE, people=PEOPLE, scale=None, hand=None):
    """2つの組で合わせる。to_first は、組の1人目どうしが互いに合わせ、ほかの人は自分の組の1人目に合わせる（共通の場にない決まり）"""
    if way != "to_first":
        return play(noise, way, share, people, scale=scale, hand=hand)
    z = noise[:, :people]; beats, n, runs = z.shape; h = n // 2; s = SHAKE * (1 if scale is None else np.reshape(scale, (-1, 1)))
    x = np.zeros((beats + 1, n, runs)); out = x if hand is None else np.zeros_like(x)
    for k in range(beats):
        seen = out[k]; p = np.empty_like(seen); p[:h] = seen[0]; p[h:] = seen[h]; p[0] = seen[h]; p[h] = seen[0]
        x[k + 1] = x[k] + share * (p - seen) + s * z[k]
        if hand is not None:
            out[k + 1] = x[k + 1] + hand[k, :n]
    return out


def row(name, value, z, runs=RUNS, **k):
    r = {name: value, "runs": runs}; c = G(z, **k); r["all"] = float(c.mean())
    for way, _ in WAYS:
        v = gap(groups(z, way, **k)); r[way] = float(v.mean()); r.update(flat(way + "_wider_pct", up(ratio_band(v, c))))
    return r


def search(z):
    """向きが逆になる例を探す（500回。人数・割合・その拍の音だけのぶれ・組の1人目2人のぶれの180通り）"""
    q = z[:, :, :500]; H = make_noise(part=1)[:, :, :500]; rows = []
    for n in (4, 6, 8, 12):
        for g in (.1, .2, .4, .7, 1):
            for h in (0, 10, 30):
                for first in (0, 1, 3):
                    s = np.ones(n); s[[0, n // 2]] = first; k = dict(share=g, people=n, scale=s, hand=h * H if h else None)
                    c = G(q, **k); r = {"people": n, "share_pct": int(round(g * 100)), "hand_ms": h, "first_times": first}
                    for way, _ in WAYS:
                        t = ratio_band(gap(groups(q, way, **k)), c); r.update({way: t[0], way + "_low": t[1], way + "_high": t[2]})
                    rows.append(r)
    return rows


def main():
    out = start(); z = make_noise(); A = G(z); T = play(z, "two"); out["main"] = {"all": band(mean_band(A))}; beat = {"all": width(play(z)).mean(1)}
    for way, name in WAYS:
        x = T if way == "two" else groups(z, way); v = gap(x); beat[way] = width(x).mean(1); out["main"][way] = {"name": name, "gap": band(mean_band(v)), "wider_pct": up(ratio_band(v, A))}
    x = play(z, "apart"); beat["apart"] = width(x).mean(1); del x
    h = T[FIRST:]; ab = lambda v: band(mean_band(np.abs(v).mean(0)))
    out["inside"] = {"within_one_group": band(mean_band(gap(T[:, :6]))), "six_people_all": band(mean_band(G(z, people=6))), "between_group_means": ab(h[:, :6].mean(1) - h[:, 6:].mean(1)),
                     "first_vs_own_five": ab(h[:, 0] - h[:, 1:6].mean(1)), "first_vs_first": ab(h[:, 0] - h[:, 6]),
                     "first_minus_group_mean_gap": band(mean_band(np.abs(h[:, 0] - h[:, 1:6].mean(1)).mean(0) - np.abs(h[:, :6].mean(1) - h[:, 6:].mean(1)).mean(0)))}
    del T, h
    beats = [{"beat": k, **{w: float(v[k]) for w, v in beat.items()}} for k in range(0, 301)]
    out["by_beat"] = [beats[k] for k in (10, 50, 100, 200, 300)]
    out["other_rules"] = {"front": float(G(z, "front").mean()), "ring": float(G(z, "ring").mean())}

    share = [row("share_pct", int(round(g * 100)), z, share=g) for g in (.1, .2, .4, .6, .8, .9, 1)]
    people = [row("people", n, z, people=n) for n in (4, 6, 8, 12)]
    zz = np.concatenate([z[:, :, :2000], make_noise(part=2)[:, :, :2000]], 1); people.append(row("people", 24, zz, 2000, people=24)); del zz
    place = [row("place", n, z if s == "hill" else make_noise(shape=s)) for n, s in SHAPES]
    H = make_noise(part=1) * 10; place.append(row("place", "その拍の音だけのぶれ10も足す", z, hand=H)); del H
    for k, n in ((0, "1人目2人のぶれが0"), (.3, "1人目2人のぶれが0.3倍"), (2, "1人目2人のぶれが2倍")):
        s = np.ones(12); s[[0, 6]] = k; place.append(row("place", n, z, scale=s))
    out["by_share"], out["by_people"], out["by_place"] = share, people, place
    found = search(z); out["search_180"] = {}
    for way, _ in WAYS:
        o = sorted(found, key=lambda r: r[way]); pick = lambda r: {k: r[k] for k in ("people", "share_pct", "hand_ms", "first_times", way, way + "_low", way + "_high")}
        out["search_180"][way] = {"tried": len(found), "below_1": sum(r[way] < 1 for r in found), "below_1_band": sum(r[way + "_high"] < 1 for r in found), "smallest": [pick(r) for r in o[:4]]}
    # いちばん小さかった組を、探すのに使わなかった501〜4,000回目で数え直す
    q, H = z[:, :, 500:], make_noise(part=1)[:, :, 500:]; out["search_again"] = []
    for way, _ in WAYS:
        for r in out["search_180"][way]["smallest"][:2]:
            n = r["people"]; s = np.ones(n); s[[0, n // 2]] = r["first_times"]; k = dict(share=r["share_pct"] / 100, people=n, scale=s, hand=r["hand_ms"] * H if r["hand_ms"] else None)
            out["search_again"].append({"way": way, "people": n, "share_pct": r["share_pct"], "hand_ms": r["hand_ms"], "first_times": r["first_times"], "runs": 3500, **flat("ratio", band(ratio_band(gap(groups(q, way, **k)), G(q, **k))))})
    del q, H
    out["remake"] = [row("seed", s, make_noise(s)) for s in SEEDS]

    write_main(out)
    write_csv(RES / "by_share.csv", share); write_csv(RES / "by_people.csv", people); write_csv(RES / "by_place.csv", place); write_csv(RES / "search_180.csv", found)
    write_csv(RES / "search_again.csv", out["search_again"]); write_csv(RES / "remake.csv", out["remake"]); write_csv(DATA / "by_beat.csv", beats)

    # 図1
    fig, ax = plt.subplots(figsize=(9, 4.8)); m = out["main"]; labs = ["全員の平均に\n合わせる", "1人目は相手の\n1人目だけ、\nほかは組の平均", "1人目は組の平均と\n相手の1人目の\n真ん中", "1人目どうしは互いに、\nほかは自分の組の\n1人目に"]
    for i, v in enumerate([m["all"]] + [m[w]["gap"] for w, _ in WAYS]):
        ax.bar(i, v["mean"], width=.55, color=PURPLE if i else BLUE); ax.errorbar(i, v["mean"], [[v["mean"] - v["low"]], [v["high"] - v["mean"]]], color=INK, lw=1, capsize=3)
        p = f"\n（＋{round_half_up(m[WAYS[i - 1][0]]['wider_pct']['mean'], 2)}%）" if i else ""; ax.text(i, v["mean"] + 1, f"{round_half_up(v['mean'], 4)}{p}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9.5); ax.set_ylim(0, 66); ax.set_ylabel("12人全体の差の平均（ミリ秒）"); ax.set_title("6人ずつの2つの組は、つなぎ方で差が変わる（直す割合40%）", fontsize=12)
    ax.bar(0, 0, color=BLUE, label="1つにまとまる"); ax.bar(0, 0, color=PURPLE, label="2つの組に分かれる"); ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9.5)
    save(fig, "a3400_ways_to_join.png", SRC + "。棒の上の細い線は平均の確かさの幅")

    # 図2
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); X = range(301)
    for w, n, c, ls in (("apart", "2つの組・組どうしは合わせない", PURPLE, "--"), ("two", "2つの組・1人目は相手の1人目だけ（主）", PURPLE, "-"), ("to_first", "2つの組・ほかは自分の組の1人目に", PURPLE, ":"), ("all", "全員の平均に合わせる", BLUE, "-")):
        ax.plot(X, beat[w], ls, color=c, lw=1.6, label=n)
    ax.axvspan(0, 100, color=LIGHT, alpha=.25, lw=0, label="数えない始めの100拍"); ax.set_xlim(0, 300); ax.set_ylim(0, 125); ax.set_xlabel("拍"); ax.set_ylabel("差の、4,000回の平均（ミリ秒）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("つながない2つの組は、拍とともに離れ続ける", fontsize=12); save(fig, "a3400_by_beat.png", SRC)

    # 図3
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, rows, key, lab in ((axes[0], [r for r in share if r["share_pct"] < 100], "share_pct", "直す割合（%、12人）"), (axes[1], people, "people", "2つの組を合わせた人数（直す割合40%）")):
        for (w, n), st in zip(WAYS, ("-D", "--s", ":o")):
            ax.plot([r[key] for r in rows], [r[w + "_wider_pct"] for r in rows], st, color=PURPLE, label=n, mfc=PURPLE if w == "two" else "white")
        ax.axhline(0, color=INK, lw=.8, ls=":"); ax.set_xlabel(lab); ax.set_xticks([r[key] for r in rows])
    axes[0].set_ylabel("全員の平均より何%広いか"); axes[0].set_title("直す割合を変える", fontsize=12); axes[1].set_title("人数を変える", fontsize=12); axes[0].set_ylim(-5, 50); axes[0].legend(frameon=False, fontsize=8.5, loc="upper left"); fig.tight_layout()
    save(fig, "a3400_share_people.png", SRC + "。割合100%は落ち着かないつなぎ方があるため、描いていない")


if __name__ == "__main__":
    main()
