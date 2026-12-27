"""3843 取り終えるまでの手数の真ん中まで来たとき、取れている組は20組のうち平均何組で、10組目を取るのは手数の何%の所なのか、
全部覚える人と5枚だけ覚える人とでどれだけ違うのか？（札合わせ）

1回ごとに、その回の手数の半分までに取れた組と、10組目を取った手が手数の何%の所かを出し、20,000回で平均する。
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

SEED = 3843
SRC = "出典：作成者が置いた架空の絵札（乱数の種 3843）"
AGAIN = range(384301, 384306)  # 作り直し5通りの種
FADE5 = .169                   # 1手ごとに忘れる割合。20組を1人で取る手数が、5枚覚える人とほぼ同じになる値


def q3(x):
    return [float(v) for v in np.quantile(x, [.1, .5, .9], method="inverted_cdf")]


def look(r):
    """真ん中までの組・半分の組を取った所（手数の何%か。1回ごとの割合の平均と、合わせた割合）・残り5組の手数"""
    g, h = r["got_at"], r["hands"]; half = g.shape[1] // 2
    at = (g <= h[:, None] / 2).sum(1); up = (g <= (h[:, None] + 1) // 2).sum(1); p = 100 * g[:, half - 1] / h
    return at, p, {"at_half": mean_band(at), "at_half_q": q3(at), "at_half_round_up": mean_band(up), "odd_hands_pct": 100 * float(np.mean(h % 2)), "half_pct": mean_band(p), "half_pct_q": q3(p), "half_pct_pooled": 100 * g[:, half - 1].mean() / h.mean(),
                   "hands": mean_band(h), "half_hand": float(g[:, half - 1].mean()), "last5_hands": mean_band(h - g[:, -6]), "half_by_middle_pct": share_band(p <= 50)}


def go(m, seed=SEED, **kw):
    return look(play((m,), seed=seed, **kw))


def gap(a, b):
    """別々に数えた2つの平均の差と幅"""
    d = a.mean() - b.mean(); e = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(d), float(d - e), float(d + e)


def curve(r, xs):
    """手数の x% までに取れた組の平均"""
    return [float((r["got_at"] <= r["hands"][:, None] * x / 100 + 1e-9).sum(1).mean()) for x in xs]


def main():
    out = {"field_check": checked_field()}; step("場の確かめ")
    raw = {"all": play((ALL,), seed=SEED), "m5": play((5,), seed=SEED), "m10": play((10,), seed=SEED), "fade5": play((ALL,), seed=SEED, fade=FADE5)}
    v = {k: look(r) for k, r in raw.items()}
    out["main"] = {k: t[2] for k, t in v.items()}
    out["gap"] = {f"{a}_minus_{b}": {"at_half": gap(v[a][0], v[b][0]), "half_pct": gap(v[a][1], v[b][1])} for a, b in (("m5", "all"), ("fade5", "all"))}
    step("主な値")
    rem = {k: [go(m, s, **kw)[2] for s in AGAIN] for k, m, kw in (("all", ALL, {}), ("m5", 5, {}), ("fade5", ALL, {"fade": FADE5}))}
    out["remakes"] = {k: {a: remake_range(out["main"][k][a][0], [t[a][0] for t in z]) for a in ("at_half", "half_pct")} for k, z in rem.items()}
    out["remakes"]["all"]["half_by_middle_runs"] = {"runs": RUNS * len(AGAIN), "hit": int(round(sum(t["half_by_middle_pct"][0] for t in rem["all"]) * RUNS / 100))}
    for a in ("m5", "fade5"):      # 全部覚える人との差（同じ種どうし）
        out["remakes"][f"{a}_minus_all"] = {q: remake_range(out["main"][a][q][0] - out["main"]["all"][q][0], [t[q][0] - u[q][0] for t, u in zip(rem[a], rem["all"])]) for q in ("at_half", "at_half_round_up", "half_pct")}
    step("作り直し")
    out["memory"] = [{"keep": m, "runs": n, **go(m, runs=n)[2]} for m, n in ((0, 3_000), (3, 10_000), (6, 10_000), (8, 10_000), (12, 10_000))]
    out["none_formula_pooled"] = 100 * sum(2 * k - 1 for k in range(11, 21)) / exact_none(20)
    step("覚える枚数")
    out["rules"] = [{"name": name, "keep": "全部" if m == ALL else "5枚", **go(m, **kw)[2]} for name, kw in
                    (("分かった組を後回しにする", {"hold": True}), ("2枚目に、覚えている札をめくる", {"second": "seen"}), ("1枚目をすぐ覚える", {"enter": "at once"})) for m in (ALL, 5)]
    out["pairs"] = [{"pairs": n, "keep": "全部" if m == ALL else "5枚", "runs": 10_000, **go(m, pairs=n, runs=10_000)[2]} for n in (10, 40) for m in (ALL, 5)]
    none = play((0,), seed=SEED, runs=3_000); xs = list(range(0, 101, 5))
    line = {"all": curve(raw["all"], xs), "m5": curve(raw["m5"], xs), "none": curve(none, xs)}
    step("決まり")
    (RES / "a3843_main.json").write_text(json.dumps(clean(out), ensure_ascii=False, indent=1), encoding="utf-8")
    cols = lambda r: [*r["at_half"], *r["half_pct"], r["half_pct_pooled"], r["hands"][0], r["last5_hands"][0]]
    rows = [[n, k, 20, RUNS, *cols(out["main"][a])] for n, k, a in (("主な場", "全部", "all"), ("主な場", "5枚", "m5"), ("主な場", "10枚", "m10"), ("決まった割合で忘れる", "5枚相当", "fade5"))]
    rows += [["主な場", f"{r['keep']}枚", 20, r["runs"], *cols(r)] for r in out["memory"]]
    rows += [[r["name"], r["keep"], 20, RUNS, *cols(r)] for r in out["rules"]] + [["組の数", r["keep"], r["pairs"], r["runs"], *cols(r)] for r in out["pairs"]]
    write_csv(RES / "places.csv", ["置き方", "覚える枚数", "組の数", "回数", "真ん中での組", "組の幅の下", "組の幅の上", "半分の組を取る所（手数の%）", "所の幅の下", "所の幅の上", "合わせた割合（%）", "手数", "残り5組の手数"], rows)
    write_csv(DATA / "progress.csv", ["手数の何%まで", "全部覚える人の組", "5枚覚える人の組", "覚えない人の組"], [[a, *t] for a, *t in zip(xs, line["all"], line["m5"], line["none"])])
    write_csv(DATA / "at_half_counts.csv", ["真ん中での組", "全部覚える人の回の数", "5枚覚える人の回の数"], [[i, int((v["all"][0] == i).sum()), int((v["m5"][0] == i).sum())] for i in range(16)])

    # ---- 図1：手数の進みと取れた組 ----
    fig, ax = plt.subplots(figsize=(8.6, 5))
    for k, c, t in (("all", BLUE, "全部覚える人"), ("m5", ORANGE, "5枚覚える人"), ("none", BROWN, "覚えない人")):
        ax.plot(xs, line[k], color=c, lw=2.4, label=t)
    ax.plot([0, 100], [0, 20], color=GRAY, ls="--", lw=1.2, label="同じ速さで取れるとしたら"); ax.axvline(50, color=INK, ls=":", lw=1.1); ax.axhline(10, color=INK, ls=":", lw=1.1)
    for a, b, k, c in ((55, 2.9, "all", BLUE), (55, 1.7, "m5", ORANGE)): ax.text(a, b, f"真ん中で {show(v[k][0].mean(), 1)}組", color=c, fontsize=11)
    ax.set_xlim(0, 100); ax.set_ylim(0, 20); ax.set_xlabel("その回の手数の何%まで来たか"); ax.set_ylabel("取れた組の平均（20組のうち）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("20組のこの場では、手数の真ん中で取れた組は平均6組ほど"); save(fig, "a3843_progress.png", SRC + "。20,000回（覚えない人は3,000回）の平均", y=-.02)

    # ---- 図2：回ごとの散らばり ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), sharey=True)
    for ax, k, c, t in ((axes[0], "all", BLUE, "全部覚える人"), (axes[1], "m5", ORANGE, "5枚覚える人")):
        h = [100 * np.mean(v[k][0] == i) for i in range(13)]; ax.bar(range(13), h, color=LIGHT, width=.8)
        for i, y in enumerate(h):
            if y >= .5: ax.text(i, y + .8, show(y, 1), ha="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=.6), zorder=4)
        ax.axvline(v[k][0].mean(), color=c, lw=2, label=f"平均 {show(v[k][0].mean(), 2)}組"); ax.set_title(t); ax.set_xticks(range(13)); ax.set_xlabel("手数の真ん中までに取れた組"); ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("回の割合（%）"); axes[0].set_ylim(0, 62); fig.suptitle("真ん中までに取れた組は、5枚覚える人のほうが散らばる", y=1.0); fig.tight_layout()
    save(fig, "a3843_spread.png", SRC + "。20,000回ずつ。0.5%に満たない所は数字を省いた")

    # ---- 図3：覚える枚数と忘れ方 ----
    mem = {r["keep"]: r["at_half"] for r in out["memory"]}; bars = [("覚えない", mem[0], BROWN), ("3枚", mem[3], ORANGE), ("5枚", out["main"]["m5"]["at_half"], ORANGE), ("6枚", mem[6], ORANGE),
            ("8枚", mem[8], ORANGE), ("10枚", out["main"]["m10"]["at_half"], ORANGE), ("12枚", mem[12], ORANGE), ("全部", out["main"]["all"]["at_half"], BLUE), ("割合で\n忘れる", out["main"]["fade5"]["at_half"], GRAY)]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    for i, (n, (m, lo, hi), c) in enumerate(bars):
        i += .4 * (n[:2] == "割合"); ax.bar(i, m, color=c, width=.66); ax.plot([i, i], [lo, hi], color=INK, lw=1.5); ax.text(i, m + .18, show(m, 2), ha="center", fontsize=10)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7, 8.4]); ax.set_xticklabels([b[0] for b in bars]); ax.axhline(10, color=INK, ls=":", lw=1.2); ax.text(-.4, 10.12, "20組の半分", fontsize=9)
    ax.set_ylim(0, 11); ax.set_ylabel("手数の真ん中までに取れた組"); ax.set_title("20組の札：5枚覚える人は全部覚える人より少なく、決まった割合で忘れる人は多い")
    save(fig, "a3843_memory.png", SRC + "。3,000〜20,000回の平均。右端は、手数が5枚の人とほぼ同じになる割合で忘れる人。黒い線は平均の幅", y=-.05)


if __name__ == "__main__":
    main(); step("終わり")
