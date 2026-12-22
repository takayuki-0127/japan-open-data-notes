"""2943 中止の回を数に入れずに「1回あたりの来た人数」を出すと、全部の回で数えるより何人多く見えるのか？（開く人数の下限）

共通の場（場の種2937、200回×2,000期）。開いた回だけの平均と、中止の回を0人として全部の回で割る平均を比べる。
下限を5〜12人に動かしたときの2つの平均・除かれた回の数・除かれた回の平均を数える。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2943、乱数の種 2937）"
REMAKE = (293701, 293702, 293703)          # 場を作り直す確かめの種


def ratio(a, b, k=1.0):
    """期ごとの合計どうしの割り算と、期を束にした引き直しの幅。k=100 なら%"""
    return [k * x for x in boot_band(lambda x, y: x / y, a, b)]


def mean3(v, k=1.0):
    return [k * x for x in mean_band(v)]


def swing(v):
    """1期ごとの値の10%点・真ん中・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(row):
    """幅つきの値（平均・下・上）を3列に広げる"""
    out = {}
    for k, v in row.items():
        if isinstance(v, list):
            out[k], out[k + "_low"], out[k + "_high"] = v
        else:
            out[k] = v
    return out



def count(m=MINIMUM, mean=MEAN, spread=SPREAD, seed=FIELD_SEED):
    raw = make_field(mean, spread, seed=seed)["apply"]; n = np.minimum(raw, CAPACITY); c = come_count(n, seed=seed); h = n >= m
    x, y, t = (c * h).sum(1), h.sum(1), np.full(len(n), PER_TERM); xs, ys, ap = (c * ~h).sum(1), (~h).sum(1), (n * ~h).sum(1); al = c.sum(1)
    b = lambda f, *k: list(boot_band(f, *k))
    r = {"minimum": m, "mean": float(mean), "spread": float(spread),
         "open_only": ratio(x, y), "all_rounds": ratio(x, t), "gap": b(lambda x, y, t: x / y - x / t, x, y, t),
         "stopped_per_term": mean3(ys), "stop_pct": mean3(ys / PER_TERM, 100),
         "stopped_apply_mean": ratio(ap, ys), "stopped_come_if_open": ratio(xs, ys),
         "if_all_open": mean3(al / PER_TERM), "open_only_over_if_all_open": b(lambda x, y, a, t: x / y - a / t, x, y, al, t)}
    # 作りどおりの式：差＝中止の割合×開いた回だけの平均
    S = ys.sum() / t.sum(); r["gap_identity"] = float(S * x.sum() / y.sum())
    r["over_identity"] = float(S * (x.sum() / y.sum() - xs.sum() / ys.sum()))
    p = exact_counts(mean, spread); k = np.minimum(np.arange(len(p)), CAPACITY); o = (1 - CANCEL) * (p[m:] * k[m:]).sum(); s = p[:m].sum()
    r["open_only_formula"], r["all_rounds_formula"], r["gap_formula"] = float(o / (1 - s)), float(o), float(o / (1 - s) - o)
    return r, n, c, h, (x, y)


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    base, n, c, h, (x, y) = count()
    base["gap_swing"] = swing(x / y - x / PER_TERM); base["open_only_swing"] = swing(x / y); base["all_rounds_swing"] = swing(x / PER_TERM); base["stopped_swing"] = swing((~h).sum(1))
    out["main"] = base
    res = {}; out["by_minimum"] = []
    for m in range(5, 13):
        r, _, _, _, xy = count(m); res[m] = xy; out["by_minimum"].append(r)
    # 下限を1人ずつ上げたときの動き（同じ期どうしの差）
    t = np.full(TERMS, PER_TERM); step = []
    for a, b in [(k, k + 1) for k in range(5, 12)] + [(5, 12), (8, 10)]:
        (x0, y0), (x1, y1) = res[a], res[b]
        step.append({"from": a, "to": b, "open_only_change": list(boot_band(lambda p, q, u, v: u / v - p / q, x0, y0, x1, y1)),
                     "all_rounds_change": mean3((x1 - x0) / PER_TERM), "stopped_change_per_term": mean3(y0 - y1),
                     "terms_all_rounds_down_pct": float(100 * (x1 < x0).mean()), "terms_open_only_up_pct": float(100 * (x1 / y1 > x0 / y0).mean())})
    out["steps"] = step
    out["by_mean"] = [count(8, M)[0] for M in (8, 10, 12, 16, 20)]
    out["by_spread"] = [count(8, MEAN, s)[0] for s in (.1, .3, .5)]
    out["remake"] = [{"seed": s, **{k: v for k, v in count(seed=s)[0].items() if k in ("open_only", "all_rounds", "gap", "stopped_come_if_open")}} for s in REMAKE]

    json.dump(out, open(RES / "a2943_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_minimum.csv", [flat(r) for r in out["by_minimum"]])
    write_csv(RES / "by_mean_spread.csv", [flat(r) for r in out["by_mean"] + out["by_spread"]])
    hist = [{"people": k, "open": float((h & (c == k)).sum() / TERMS), "stopped_if_open": float((~h & (c == k)).sum() / TERMS)} for k in range(CAPACITY + 1)]
    write_csv(DATA / "come_people.csv", hist)

    src = SRC; rr = lambda v, k=1: round_half_up(v, k); B = out["by_minimum"]; ms = [r["minimum"] for r in B]
    # 図1：下限を動かすと2つの平均が逆に動く
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); a = [r["open_only"][0] for r in B]; b = [r["all_rounds"][0] for r in B]
    ax.fill_between(ms, b, a, color=LIGHT, alpha=.35, label="多く見える分"); ax.plot(ms, a, "-o", color=BLUE, label="開いた回だけの平均"); ax.plot(ms, b, "--s", color=GRAY, label="全部の回の平均（中止は0人）")
    for m, p, q in zip(ms, a, b):
        ax.text(m, p + .45, f"{rr(p)}", ha="center", fontsize=9); ax.text(m, q - 1.05, f"{rr(q)}", ha="center", fontsize=9)
        if m >= 7: ax.text(m, (p + q) / 2, f"差{rr(p - q)}", ha="center", va="center", fontsize=9)
    ax.axvline(8, color=INK, ls=":", lw=1.2, label="主な置き方の下限（8人）", zorder=0, ymax=.12); ax.set_ylim(0, 17.5); ax.set_xticks(ms); ax.set_xticklabels([f"{m}人" for m in ms]); ax.set_xlabel("下限"); ax.set_ylabel("1回あたりの来た人数（人）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); ax.set_title("下限を上げると、2つの平均は逆の向きに動く")
    save(fig, "a2943_two_means_by_minimum.png", src)

    # 図2：除かれた回の数と平均
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    v = [r["stopped_per_term"][0] for r in B]; axes[0].bar(ms, v, color=ORANGE, width=.65, label="中止になった回")
    for m, p in zip(ms, v): axes[0].text(m, p + 2, f"{rr(p)}", ha="center", fontsize=9)
    axes[0].set_ylabel("除かれた回の数（200回のうち）"); axes[0].set_ylim(0, 160); axes[0].set_title("除かれる回の数", fontsize=12); axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    p, q = [r["stopped_come_if_open"][0] for r in B], [r["open_only"][0] for r in B]; w = .38; X = np.array(ms)
    axes[1].bar(X - w / 2, p, w, color=ORANGE, label="中止になった回（開いたとしたら）"); axes[1].bar(X + w / 2, q, w, color=BLUE, label="開いた回")
    for m, i, j in zip(ms, p, q): axes[1].text(m - w / 2, i + .2, f"{rr(i)}", ha="center", fontsize=7.5); axes[1].text(m + w / 2, j + .2, f"{rr(j)}", ha="center", fontsize=7.5)
    axes[1].set_ylabel("1回あたりの来た人数（人）"); axes[1].set_ylim(0, 17.5); axes[1].set_title("除かれる回と残る回の平均", fontsize=12); axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axes: ax.set_xticks(ms); ax.set_xlabel("下限（人）")
    save(fig, "a2943_excluded_rounds.png", src + "。中止になった回の平均は、開いたとしたら来た人の数")

    # 図3：下限8人のときの来た人の数
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); ks = np.arange(21); o = np.array([r["open"] for r in hist]); s = np.array([r["stopped_if_open"] for r in hist])
    ax.bar(ks, s, color=ORANGE, width=.75, label="中止になった回（開いたとしたら）"); ax.bar(ks, o, bottom=s, color=BLUE, width=.75, label="開いた回")
    top = 27
    for val, lab, ha, dx in [(base["stopped_come_if_open"][0], "中止になった回の平均\n（開いたとしたら）", "right", -.15), (base["open_only"][0], "開いた回だけの平均", "left", .15)]:
        ax.plot([val, val], [0, top - 2.5], color=INK, lw=1.2); ax.text(val + dx, top - 2.4, f"{lab}\n{rr(val)}人", ha=ha, va="center", fontsize=9)
    ax.set_ylim(0, top + 1); ax.set_xticks(range(0, 21, 2)); ax.set_xlabel("当日に来た人の数（人）"); ax.set_ylabel("1期（200回）あたりの回数"); ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("下限8人で除かれるのは、人の少ない側の回だけ")
    save(fig, "a2943_come_people.png", src + "。2,000期の平均。下限は締めの日の人数で決めるので、開いた回にも当日8人未満がある")
    print("秒 %.1f" % (time.time() - t0))


if __name__ == "__main__":
    main()
