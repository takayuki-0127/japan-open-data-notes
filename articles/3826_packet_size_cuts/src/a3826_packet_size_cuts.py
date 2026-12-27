"""3826 重ね切りの束を平均3枚・6枚・12枚と大きくすると、残る隣が5組以下になるまでの回数は、平均何回ずつになるのか？（札の切り混ぜ）

1回切るごとに残る隣を数え、初めて5組以下になった回数を山ごとに取る。束をもっと小さく・大きくした値も並べ、いちばん少ない所を探す。
"""
import csv, json, time
from math import log
from common import *

SRC = "出典：作成者が置いた架空の札の山（乱数の種 3826）"
PACKS, LINE = (3, 6, 12), 5
WIDE = (1.1, 1.25, 1.5, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 4, 5, 6, 8, 12, 24)     # 束の大きさを細かく分けた確かめ


def clean(v):
    """json に書く形にする（小数は四捨五入で6桁）"""
    if isinstance(v, dict):
        return {str(k): clean(t) for k, t in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(t) for t in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 6)
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head); w.writerows([[clean(v) for v in r] for r in rows])


def checked_field():
    """共通の場の確かめの値と照らし、違えば止める"""
    got = rounded(field_check())
    if got != FIELD_EXPECTED:
        raise RuntimeError("共通の場の確かめの値と違う")
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": True}


def remake_range(main, remakes):
    """作り直し5通りの範囲と、主な値がその中か"""
    r = np.array(remakes, float)
    return [{"main": m, "low": r[:, j].min(), "high": r[:, j].max(), "inside": bool(r[:, j].min() <= m <= r[:, j].max()),
             "each": r[:, j]} for j, m in enumerate(main)]


def cuts(seed, part, pack, line=LINE, even=False, runs=RUNS):
    return times_until(rng_of(seed, part), lambda d, g: overhand(d, g, pack, even), lambda d: left_neighbours(d) <= line, runs)


def by_eye(pack, line=LINE):
    """見当の式：一度も切れ目の入らない組が line 組になる回数"""
    return log(line / 47) / log(1 - 1 / pack)


def back_over(pack, part, runs=RUNS):
    """初めて線以下になった山を、もう1回切ったとき、線より多くへ戻る割合（%）"""
    g = rng_of(3826, part); d = new_decks(runs); back = 0
    while len(d):
        d = overhand(d, g, pack); ok = left_neighbours(d) <= LINE
        if ok.any():
            back += int((left_neighbours(overhand(d[ok], g, pack)) > LINE).sum())
        d = d[~ok]
    return 100 * back / runs


def main():
    out = {"field_check": checked_field()}
    x = [cuts(3826, i, p) for i, p in enumerate(PACKS)]
    out["main"] = [{"pack": p, "times": mean_band(v), "q10": q_inv(v, .1), "q50": q_inv(v, .5), "q90": q_inv(v, .9), "by_eye": by_eye(p),
                    "no_cut_pct_formula": 100 * (1 - 1 / p) ** 47} for p, v in zip(PACKS, x)]
    out["ratio"] = {"6÷3": ratio_band(x[1], x[0]), "12÷6": ratio_band(x[2], x[1])}
    out["remakes"] = remake_range([v.mean() for v in x], [[cuts(s, i, p).mean() for i, p in enumerate(PACKS)] for s in range(382601, 382606)])
    out["back_over_pct"] = {p: back_over(p, 60 + i) for i, p in enumerate(PACKS)}
    rnd = left_neighbours(np.argsort(rng_of(3826, 9).random((RUNS, CARDS)), 1))
    out["random_deck"] = {"formula": random_neighbours(), "within_line_pct": share_band(rnd <= LINE)}
    # 束の大きさを細かく（主な場とは別の乱数）
    w = {p: cuts(3826, 100 + i, p) for i, p in enumerate(WIDE)}
    again = [{p: cuts(s, 100 + WIDE.index(p), p).mean() for p in WIDE if 2 <= p <= 3.5} for s in range(382601, 382606)]
    out["wide"] = [{"pack": p, "times": mean_band(v), "by_eye": by_eye(p)} | ({"remake_low": min(a[p] for a in again), "remake_high": max(a[p] for a in again)} if p in again[0] else {})
                   for p, v in w.items()]
    out["least_pack"] = {"main": min(w, key=lambda p: w[p].mean()), "remakes": [min(a, key=a.get) for a in again]}
    out["lines"] = {l: [mean_band(cuts(3826, i, p, l, runs=5000)) for i, p in enumerate(PACKS)] for l in (3, 10)}
    out["even_packs"] = [mean_band(cuts(3826, i, p, even=True, runs=5000)) for i, p in enumerate(PACKS)]
    out["one_cut"] = []
    for i, p in enumerate((1.1, 1.5, 2.5, 6, 12)):      # 1回だけ切ったあとの、残る隣と、上下が入れかわった組
        d = overhand(new_decks(), rng_of(3826, 200 + i), p); a, b = left_neighbours(d), left_in_order(d)
        out["one_cut"].append({"pack": p, "left": mean_band(a), "turned_over": mean_band(a - b), "not_cut_formula": 47 * (1 - 1 / p)})
    out["riffle_for_compare"] = {c: mean_band(times_until(rng_of(3826, 80 + c), lambda d, g: riffle(d, g, clump=c), lambda d: left_neighbours(d) <= LINE)) for c in (1, 2, 3)}
    (RES / "a3826_main.json").write_text(json.dumps(clean(out), ensure_ascii=False, indent=1), encoding="utf-8")

    write_csv(RES / "by_pack.csv", ["束の平均の枚数", "平均の回数", "幅の下", "幅の上", "見当の式の回数"], [[r["pack"], *r["times"], r["by_eye"]] for r in out["wide"]])
    write_csv(RES / "variants.csv", ["置き方", "束の平均の枚数", "平均の回数", "幅の下", "幅の上"],
              [[n, p, *b] for n, v in (("主な場（5組以下）", [m["times"] for m in out["main"]]), ("3組以下", out["lines"][3]), ("10組以下", out["lines"][10]),
                                      ("束の枚数が同じ出やすさ", out["even_packs"])) for p, b in zip(PACKS, v)])
    write_csv(DATA / "times_counts.csv", ["回数"] + [f"束{p}枚の山の数" for p in PACKS], [[k] + [int((v == k).sum()) for v in x] for k in range(1, max(v.max() for v in x) + 1)])

    # ---- 図1：束の大きさと回数（谷の形） ----
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); m = [r["times"][0] for r in out["wide"]]
    ax.plot(WIDE, m, "-", color=ORANGE, lw=1.6); ax.plot(WIDE, m, "o", color="white", mec=ORANGE, ms=5.5, label="束の大きさを細かく分けた値")
    ax.plot(PACKS, [v.mean() for v in x], "o", color=ORANGE, ms=9, label="主な値（束3・6・12枚）")
    px = np.linspace(1.1, 24, 300); ax.plot(px, [by_eye(p) for p in px], "-", color=INK, lw=1, label="見当の式（一度も切れ目の入らない組が5組になる回数）")
    for p, v, dx, dy in ((3, x[0], -.3, 4.2), (6, x[1], -.6, 3.6), (12, x[2], -1.6, 3)):
        ax.annotate(f"{p}枚：{round_half_up(v.mean(), 1)}回", (p, v.mean()), (p + dx, v.mean() + dy), fontsize=9.5, ha="center")
    ax.annotate(f"1.1枚：{round_half_up(m[0], 1)}回", (1.1, m[0]), (1.17, m[0] - .8), fontsize=9.5)
    ax.annotate(f"24枚：{round_half_up(m[-1], 1)}回", (24, m[-1]), (22, m[-1] - .8), fontsize=9.5, ha="right")
    ax.set_xscale("log"); ax.set_xticks([1.1, 1.5, 2, 3, 4, 6, 8, 12, 24]); ax.set_xticklabels(["1.1", "1.5", "2", "3", "4", "6", "8", "12", "24"]); ax.minorticks_off()
    ax.set_xlabel("束の平均の枚数（目もりは倍ごとに同じ幅）"); ax.set_ylabel("残る隣が5組以下になるまでの回数"); ax.set_ylim(0, 68); ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("束は小さすぎても大きすぎても、回数が多くなる")
    save(fig, "a3826_by_pack.png", SRC + "。どの点も20,000個の山の平均", y=-.03)

    # ---- 図2：山ごとの回数の散らばり ----
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 5.6), sharex=True, sharey=True)
    for ax, p, v in zip(axes, PACKS, x):
        k = np.arange(1, 61); ax.bar(k, [100 * (v == j).mean() for j in k], color=ORANGE, width=.85)
        ax.axvline(v.mean(), color=INK, lw=1); ax.text(.98, .8, f"束{p}枚：平均{round_half_up(v.mean(), 1)}回（10〜90%点 {q_inv(v, .1)}〜{q_inv(v, .9)}回）", transform=ax.transAxes, ha="right", fontsize=10)
    axes[1].set_ylabel("山の割合（%）"); axes[2].set_xlabel("残る隣が初めて5組以下になった回数"); axes[2].set_xlim(0, 60)
    axes[0].set_title("束が大きいほど、山ごとの回数の開きも大きい（縦の線は平均）")
    save(fig, "a3826_spread.png", SRC + "。20,000個ずつ。60回より後の山は図の外")

    # ---- 図3：線・束の決め方を変える ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); sets = [("10組以下", out["lines"][10], "white"), ("5組以下（主な場）", [m["times"] for m in out["main"]], ORANGE),
                                                    ("3組以下", out["lines"][3], "#f7c0a8"), ("5組以下・束の枚数が同じ出やすさ", out["even_packs"], GRAY)]
    for j, (n, v, c) in enumerate(sets):
        for i, b in enumerate(v):
            ax.bar(i + (j - 1.5) * .2, b[0], .19, color=c, edgecolor=ORANGE if c != GRAY else GRAY, lw=1, label=n if i == 0 else None)
            ax.text(i + (j - 1.5) * .2, b[0] + .5, f"{round_half_up(b[0], 1)}", ha="center", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"束の平均{p}枚" for p in PACKS]); ax.set_ylabel("その線に届くまでの平均の回数"); ax.set_ylim(0, 42); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("線の置き方で回数は動くが、3・6・12枚の順は変わらない")
    save(fig, "a3826_lines.png", SRC + "。主な場は20,000個、ほかは5,000個の山の平均", y=-.03)


if __name__ == "__main__":
    t = time.time(); main(); print("秒", round(time.time() - t, 1))
