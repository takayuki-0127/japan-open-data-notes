"""3842 相手を知らずにめくった2枚が偶然合う組は、10組・20組・40組の遊びで平均何組ずつあり、6枚だけ覚える人では何組ずつになるのか？（札合わせ）

1枚目をめくった時に相手の場所を覚えていなかったのに、2枚目が同じ絵だった組を「偶然合う組」として数える。
"""
import csv, json, sys, time
from common import *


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


def remake_range(main, values):
    """作り直しの範囲と、主な値がその中か"""
    v = [float(x) for x in values]
    return {"main": float(main), "low": min(v), "high": max(v), "inside": bool(min(v) <= main <= max(v)), "each": v}


def show(v, nd):
    """四捨五入して、桁をそろえた字にする"""
    return f"{round_half_up(v, nd):.{nd}f}"


def step(name):
    print(name, "CPU", round(time.process_time(), 1), flush=True)

SEED = 3842
SRC = "出典：作成者が置いた架空の絵札（乱数の種 3842）"
AGAIN = range(384201, 384206)  # 作り直し5通りの種
SIZES = (10, 20, 40)
FADE6 = .119                   # 1手ごとに忘れる割合。20組を1人で取る手数が、6枚覚える人とほぼ同じになる値


def lucky(m, n, seed=SEED, **kw):
    return play((m,), seed=seed, pairs=n, **kw)["lucky"]


def q3(x):
    return [int(v) for v in np.quantile(x, [.1, .5, .9], method="inverted_cdf")]


def main():
    out = {"field_check": checked_field()}; step("場の確かめ")
    x = {(k, n): lucky(m, n) for k, m in (("all", ALL), ("m6", 6)) for n in SIZES}
    out["main"] = [{"keep": k, "pairs": n, "lucky": mean_band(v), "per_100_pairs": 100 * v.mean() / n, "zero_pct": share_band(v == 0), "q10_50_90": q3(v),
                    "most": int(v.max()), **({"formula": exact_all(n)[1]} if k == "all" else {})} for (k, n), v in x.items()]
    step("主な値")
    out["remakes"] = [{"keep": k, "pairs": n, **remake_range(x[k, n].mean(), [lucky(ALL if k == "all" else 6, n, s).mean() for s in AGAIN])} for k, n in x]
    step("作り直し")
    out["memory"] = [{"keep": m, "values": [mean_band(lucky(m, n, runs=10_000)) for n in SIZES]} for m in (3, 5, 8, 12)]
    step("覚える枚数")
    out["rules"] = [{"name": name, "keep": k, "values": [mean_band(lucky(m, n, **kw)) for n in SIZES]} for name, k, m, kw in
                    (("決まった割合で忘れる", "6枚相当", ALL, {"fade": FADE6}), ("2枚目に、覚えている札をめくる", "6枚", 6, {"second": "seen"}),
                     ("2枚目に、覚えている札をめくる", "全部", ALL, {"second": "seen"}), ("1枚目をすぐ覚える", "6枚", 6, {"enter": "at once"}),
                     ("分かった組を後回しにする", "6枚", 6, {"hold": True}))]
    step("決まり")
    (RES / "a3842_main.json").write_text(json.dumps(clean(out), ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [["主な場", {"all": "全部", "m6": "6枚"}[r["keep"]], r["pairs"], RUNS, *r["lucky"]] for r in out["main"]]
    rows += [["主な場", f"{r['keep']}枚", n, 10_000, *v] for r in out["memory"] for n, v in zip(SIZES, r["values"])]
    rows += [[r["name"], r["keep"], n, RUNS, *v] for r in out["rules"] for n, v in zip(SIZES, r["values"])]
    write_csv(RES / "places.csv", ["置き方", "覚える枚数", "組の数", "回数", "偶然合う組", "幅の下", "幅の上"], rows)
    write_csv(DATA / "lucky_counts.csv", ["偶然合う組"] + [f"{'全部' if k == 'all' else '6枚'}・{n}組の回の数" for k, n in x],
              [[i] + [int((v == i).sum()) for v in x.values()] for i in range(max(int(v.max()) for v in x.values()) + 1)])

    # ---- 図1：主な値 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); got = {(r["keep"], r["pairs"]): r for r in out["main"]}; rem = {(r["keep"], r["pairs"]): r for r in out["remakes"]}
    for i, n in enumerate(SIZES):
        for k, d, c in (("all", -.2, BLUE), ("m6", .2, ORANGE)):
            m, lo, hi = got[k, n]["lucky"]; ax.bar(i + d, m, .36, color=c); ax.plot([i + d] * 2, [lo, hi], color=INK, lw=1.6); ax.text(i + d, m + .1, f"{show(m, 2)}組", ha="center", fontsize=11)
            ax.scatter([i + d + .11] * 5, rem[k, n]["each"], s=13, color=GRAY, edgecolor="white", lw=.4, zorder=3)
        z = got["all", n]["formula"]; ax.plot([i - .4, i - .02], [z, z], color=INK, ls=":", lw=1.6)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{n}組{2 * n}枚" for n in SIZES]); ax.set_ylabel("偶然合う組の平均"); ax.set_ylim(0, 4)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Line2D([], [], color=INK, ls=":"), plt.Line2D([], [], color=INK, lw=1.6), plt.Line2D([], [], color=GRAY, marker="o", ls="", ms=5)],
              ["全部覚える人", "6枚覚える人", "式の値（全部覚える人）", "平均の幅", "作り直し5通り"], frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("札を増やしても、全部覚える人の偶然は約0.7組のまま")
    save(fig, "a3842_main.png", SRC + "。20,000回の平均", y=-.03)

    # ---- 図2：回ごとの散らばり ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), sharey=True)
    for ax, k, c, t in ((axes[0], "all", BLUE, "全部覚える人"), (axes[1], "m6", ORANGE, "6枚覚える人")):
        v = x[k, 20]; h = [100 * np.mean(v == i) for i in range(9)]; ax.bar(range(9), h, color=LIGHT, width=.8)
        for i, y in enumerate(h):
            if y >= .5: ax.text(i, y + .8, show(y, 1), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6), zorder=4)
        ax.axvline(v.mean(), color=c, lw=2, label=f"平均 {show(v.mean(), 2)}組"); ax.set_title(t); ax.set_xlabel("1回の遊びで偶然合った組"); ax.set_xticks(range(9)); ax.legend(frameon=False)
    axes[0].set_ylabel("回の割合（%）"); axes[0].set_ylim(0, 56); fig.suptitle("20組の札：全部覚える人では、約半分の回で偶然が1組もない", y=1.0); fig.tight_layout()
    save(fig, "a3842_spread.png", SRC + "。20,000回ずつ。0.5%に満たない所は数字を省いた")

    # ---- 図3：置き方を変える ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.plot(range(3), [got["m6", n]["lucky"][0] for n in SIZES], "o-", color=ORANGE, lw=2.4, label="6枚覚える人（主な場）")
    ax.plot(range(3), [got["all", n]["lucky"][0] for n in SIZES], "o-", color=BLUE, lw=2.4, label="全部覚える人（主な場）")
    for r, mk, lb in ((out["rules"][0], "s--", "決まった割合で忘れる人"), (out["rules"][1], "^:", "2枚目に覚えている札をめくる、6枚の人")):
        v = [t[0] for t in r["values"]]; ax.plot(range(3), v, mk, color=GRAY, lw=1.8, label=lb)
        for i, y in enumerate(v):
            if r is out["rules"][0] and i < 2: ax.text(i, y + .13, show(y, 2), ha="center", fontsize=9.5)
            if r is out["rules"][1]: ax.text(i, y + .11, show(y, 2), ha="center", fontsize=9.5)
    ax.text(2.06, got["m6", 40]["lucky"][0] - .06, "どちらも約3.4", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{n}組" for n in SIZES]); ax.set_xlim(-.2, 2.5); ax.set_ylim(0, 4); ax.set_ylabel("偶然合う組の平均"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("2枚目に何をめくるか、どう忘れるかで、偶然の組は変わる")
    save(fig, "a3842_rules.png", SRC + "。20,000回の平均", y=-.03)


if __name__ == "__main__":
    main(); step("終わり")
