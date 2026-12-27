"""3844 見た札の場所を5%・10%・20%の割合で1つ隣と覚え違えると、取り終える手数は、全部覚える人と8枚覚える人とで何手ずつ延びるのか？（札合わせ）

札を横8枚・縦5枚に並べ、1枚見るたびに決めた割合で、まだ残っている前後左右の隣の1つを、その絵の場所として覚える。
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

SEED = 3844
SRC = "出典：作成者が置いた架空の絵札（乱数の種 3844）"
AGAIN = range(384401, 384406)  # 作り直し5通りの種
SLIPS = (.05, .1, .2)
FADE8 = .0565                  # 1手ごとに忘れる割合。20組を1人で取る手数が、8枚覚える人とほぼ同じになる値


def hands(m, seed=SEED, **kw):
    return play((m,), seed=seed, **kw)["hands"]


def longer(a, b):
    """別々に数えた手数の平均の差（延び）と幅"""
    d = a.mean() - b.mean(); e = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(d), float(d - e), float(d + e)


def q3(x):
    return [int(v) for v in np.quantile(x, [.1, .5, .9], method="inverted_cdf")]


def set_of(m, seed=SEED, slips=SLIPS, **kw):
    """覚え違いなしの手数と、割合ごとの延び"""
    z = hands(m, seed, **kw); x = {s: hands(m, seed, slip=s, **kw) for s in slips}
    return z, x, {"base": mean_band(z), "longer": {f"{round(100 * s)}%": longer(x[s], z) for s in slips}}


def main():
    out = {"field_check": checked_field()}; step("場の確かめ")
    raw = {k: set_of(m) for k, m in (("all", ALL), ("m8", 8))}; out["main"] = {}
    for k, (z, x, r) in raw.items():
        d = r["longer"]
        out["main"][k] = {**r, "hands": {a: mean_band(x[s]) for a, s in zip(d, SLIPS)}, "longer_pct": {a: 100 * v[0] / z.mean() for a, v in d.items()},
                          "q10_50_90": {"0%": q3(z), **{a: q3(x[s]) for a, s in zip(d, SLIPS)}}, "times_20_over_5": d["20%"][0] / d["5%"][0]}
    step("主な値")
    out["remakes"] = {}
    for k, m in (("all", ALL), ("m8", 8)):
        z = [set_of(m, s)[2] for s in AGAIN]
        out["remakes"][k] = {**{a: remake_range(out["main"][k]["longer"][a][0], [t["longer"][a][0] for t in z]) for a in ("5%", "10%", "20%")},
                             "base": remake_range(out["main"][k]["base"][0], [t["base"][0] for t in z]),
                             "times_20_over_5": remake_range(out["main"][k]["times_20_over_5"], [t["longer"]["20%"][0] / t["longer"]["5%"][0] for t in z])}
        step(f"作り直し {k}")
    out["rules"] = []
    for name, kw in (("左右の隣だけと覚え違える", {"ways": 2}), ("1枚目をすぐ覚える", {"enter": "at once"}), ("分かった組を後回しにする", {"hold": True}),
                     ("2枚目に、覚えている札をめくる", {"second": "seen"}), ("新しく見た組から取る", {"order": "new"}), ("古く見た組から取る", {"order": "old"})):
        for m in (ALL, 8):
            out["rules"].append({"name": name, "keep": "全部" if m == ALL else "8枚", **set_of(m, **kw)[2]})
    out["rules"].append({"name": "決まった割合で忘れる", "keep": "8枚相当", **set_of(ALL, fade=FADE8)[2]})
    step("決まり")
    out["pairs"] = [{"pairs": n, "keep": "全部" if m == ALL else "8枚", "runs": 10_000, **set_of(m, pairs=n, runs=10_000)[2]} for n in (10, 40) for m in (ALL, 8)]
    out["memory"] = [{"keep": m, "runs": 10_000, **set_of(m, runs=10_000)[2]} for m in (5, 12)]
    step("組の数")
    (RES / "a3844_main.json").write_text(json.dumps(clean(out), ensure_ascii=False, indent=1), encoding="utf-8")
    cells = lambda r: [r["base"][0]] + [t for a in ("5%", "10%", "20%") for t in r["longer"][a]]
    rows = [["主な場", {"all": "全部", "m8": "8枚"}[k], 20, RUNS, *cells(r)] for k, r in out["main"].items()]
    rows += [[r["name"], r["keep"], 20, RUNS, *cells(r)] for r in out["rules"]] + [["組の数", r["keep"], r["pairs"], r["runs"], *cells(r)] for r in out["pairs"]]
    rows += [["覚える枚数", f"{r['keep']}枚", 20, r["runs"], *cells(r)] for r in out["memory"]]
    write_csv(RES / "places.csv", ["置き方", "覚える枚数", "組の数", "回数", "覚え違いなしの手数"] + [f"{a}の{b}" for a in ("5%", "10%", "20%") for b in ("延び", "延びの幅の下", "延びの幅の上")], rows)
    keys = [(k, s) for k in raw for s in (0, *SLIPS)]; take = {(k, s): raw[k][0] if s == 0 else raw[k][1][s] for k, s in keys}
    write_csv(DATA / "hands_counts.csv", ["手数"] + [f"{'全部' if k == 'all' else '8枚'}・{round(100 * s)}%の回の数" for k, s in keys],
              [[i] + [int((take[q] == i).sum()) for q in keys] for i in range(20, max(int(t.max()) for t in take.values()) + 1)])

    # ---- 図1：延び ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); px = [5, 10, 20]
    for k, c, t in (("m8", ORANGE, "8枚覚える人"), ("all", BLUE, "全部覚える人")):
        d = list(out["main"][k]["longer"].values()); ax.plot([0] + px, [0] + [v[0] for v in d], "o-", color=c, lw=2.2, label=t)
        for i, (a, v) in enumerate(zip(px, d)):
            ax.plot([a, a], v[1:], color=INK, lw=1.8, zorder=3); ax.text(a - .4 if k == "m8" else a + .1, v[0] + (.35 if k == "m8" else -.6), f"{show(v[0], 2)}手", ha="right" if k == "m8" else "left", fontsize=11, color=c)
            ax.scatter([a + .45] * 5, out["remakes"][k][f"{a}%"]["each"], s=13, color=GRAY, zorder=3, label="作り直し5通り" if k == "all" and i == 0 else None)
    ax.plot([], [], color=INK, lw=1.8, label="平均の幅"); ax.set_xticks([0, 5, 10, 20]); ax.set_xlim(0, 22); ax.set_ylim(0, 10); ax.set_xlabel("1枚見るたびに、1つ隣と覚え違える割合（%）"); ax.set_ylabel("手数の延び（手）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("20組の札：覚え違いの割合が4倍になると、延びは5倍を超える"); save(fig, "a3844_longer.png", SRC + "。20,000回の平均の差", y=-.03)

    # ---- 図2：回ごとの散らばり ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True); bx = np.arange(25, 76)
    for ax, k, c, t in ((axes[0], "all", BLUE, "全部覚える人"), (axes[1], "m8", ORANGE, "8枚覚える人")):
        a, b = take[k, 0], take[k, .2]; ax.bar(bx, [100 * np.mean(b == i) for i in bx], color=LIGHT, width=1, label=f"20%で覚え違える（平均{show(b.mean(), 1)}手）")
        ax.step(np.append(bx, 76) - .5, [100 * np.mean(a == i) for i in np.append(bx, 76)], where="post", color=c, lw=1.8, label=f"覚え違いなし（平均{show(a.mean(), 1)}手）")
        ax.set_title(t); ax.set_xlabel("取り終えた手数"); ax.legend(frameon=False, fontsize=9.5)
    axes[0].set_ylabel("回の割合（%）"); fig.suptitle("20組の札：覚え違いがあると、長くかかる回が増える", y=1.0); fig.tight_layout()
    save(fig, "a3844_spread.png", SRC + "。20,000回ずつ。75手を超えた回は図の外")

    # ---- 図3：20%の延びを、置き方ごとに ----
    names = ["主な場"] + [r["name"] for r in out["rules"][::2]] + ["10組", "40組"]
    get = {("主な場", "全部"): out["main"]["all"], ("主な場", "8枚"): out["main"]["m8"], **{(r["name"], r["keep"].replace("相当", "")): r for r in out["rules"]}, **{(f"{r['pairs']}組", r["keep"]): r for r in out["pairs"]}}
    fig, ax = plt.subplots(figsize=(9.4, 6))
    for i, n in enumerate(names):
        for k, d, c in (("全部", -.2, BLUE), ("8枚", .2, ORANGE)):
            if (n, k) not in get: ax.text(.4, i + d, "—（忘れない人なので、主な場と同じ）", va="center", fontsize=8.5); continue
            m = get[n, k]["longer"]["20%"][0]; ax.barh(i + d, m, .36, color=c); ax.text(m + .3, i + d, f"{show(m, 1)}手", va="center", fontsize=9.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(0, 36); ax.set_xlabel("20%で覚え違えたときの、手数の延び（手）")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)], ["全部覚える人", "8枚覚える人（割合で忘れる行は、8枚相当）"], frameon=False, loc="center right")
    ax.set_title("試した置き方の中では、組の数で延びがいちばん大きく変わる"); save(fig, "a3844_rules.png", SRC + "。20,000回（10組・40組は10,000回）の平均の差", y=-.01)


if __name__ == "__main__":
    main(); step("終わり")
