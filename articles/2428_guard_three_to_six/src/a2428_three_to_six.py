"""2428 見張りを3人から6人に増やすと、見つからずに出口へ着く割合は何%から何%になり、半分になるのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人に、既定の3人（G1〜G3）と6人（G1〜G6）を当てる（どれも90度・距離5・5秒ごとに90度、一瞬の決まり）。
見つからずに着く割合＝1−見つかる割合。
比べる目安：見張りが互いに関係なく見つけると見たときの、1人ずつの「見つからない割合」の掛け算（作りどおりではない目安）。
確かめ：4人・5人（G4・G5・G6 の足し方をすべて）、距離10、止まった向き、通る人を作り直す（make_walkers(seed=242801〜242805)）。
この場面は場面の乱数を使わない（通る人の作り直しだけ seed=2428×100+k）。
"""
import json
import time
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt
from common import (make_walkers, walker_points, guard, seen_points, any_by_walker, field_check, FIELD_EXPECTED,
                    DEFAULT_GUARDS, GUARDS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2428
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。見張りの視界の共通の場（通る人10,000人、乱数 seed 2421）"
ALL6 = tuple(GUARDS)          # G1〜G6
EXTRA = ("G4", "G5", "G6")


def by_guard(pts, turn=5.0, rng_=5.0):
    """見張りごとに、その見張りだけで見つかる人（一瞬の決まり）"""
    return {n: any_by_walker(seen_points(pts, guard(n, turn=turn, rng_=rng_)), pts) for n in ALL6}


def safe_of(by, names):
    f = np.zeros_like(by[names[0]])
    for n in names:
        f |= by[n]
    return float(1.0 - f.mean())


def indep(by, names):
    """互いに関係なく見つけると見たときの、見つからない割合（1人ずつの見つからない割合の掛け算）"""
    return float(np.prod([1.0 - by[n].mean() for n in names]))


def compare(by):
    s3, s6 = safe_of(by, DEFAULT_GUARDS), safe_of(by, ALL6)
    return {"safe3": s3, "safe6": s6, "found3": 1 - s3, "found6": 1 - s6, "diff_pt": s6 - s3,
            "ratio": s6 / s3, "ratio_minus1": s6 / s3 - 1,
            "indep3": indep(by, DEFAULT_GUARDS), "indep6": indep(by, ALL6),
            "indep_ratio": indep(by, ALL6) / indep(by, DEFAULT_GUARDS)}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    wk = make_walkers()
    pts = walker_points(wk)

    # ---- 主な比べ：3人と6人（共通の場） ----
    by = by_guard(pts)
    out["main"] = compare(by)
    out["main"]["by_guard_found"] = {n: float(by[n].mean()) for n in ALL6}
    # 6人で見つかる人のうち、G1〜G3 では見つからず G4〜G6 だけで見つかる人
    f3 = by["G1"] | by["G2"] | by["G3"]; f456 = by["G4"] | by["G5"] | by["G6"]
    out["main"]["new_by_extra_n"] = int((~f3 & f456).sum())
    out["main"]["extra_alone_found"] = float(f456.mean())
    out["main"]["extra_overlap_with_3_n"] = int((f3 & f456).sum())
    # 何人に見つかるか（6人のうち）
    cnt = sum(by[n].astype(np.int64) for n in ALL6)
    out["main"]["n_guards_seeing"] = np.bincount(cnt, minlength=7).tolist()
    # ---- 4人・5人（G4・G5・G6 の足し方すべて） ----
    steps = []
    for k in range(0, 4):
        for add in combinations(EXTRA, k):
            names = DEFAULT_GUARDS + add
            steps.append({"n": len(names), "added": "+".join(add) if add else "なし", "safe": safe_of(by, names),
                          "indep": indep(by, names)})
    out["steps"] = steps
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：距離10・止まった向き ----
    out["range10"] = compare(by_guard(pts, rng_=10.0))
    out["static"] = compare(by_guard(pts, turn=None))
    del pts
    print("variants", round(time.time() - t0, 1))
    # ---- 確かめ：通る人を作り直す ----
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        p = walker_points(make_walkers(seed=sd))
        seeds.append(dict(seed=sd, **compare(by_guard(p))))
        del p
    out["by_seed"] = seeds
    print("seed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    keys = ["safe3", "safe6", "diff_pt", "ratio", "indep3", "indep6", "indep_ratio"]
    pick = lambda d: {k: d[k] for k in keys}
    wcsv(RES / "robust.csv", [dict(variant="共通の場（距離5・回る、seed 2421）", **pick(out["main"])),
                              dict(variant="距離10", **pick(out["range10"])), dict(variant="止まった向き", **pick(out["static"]))]
         + [dict(variant=f"通る人の種{x['seed']}", **pick(x)) for x in seeds])
    wcsv(DATA / "safe_by_guard_set.csv", steps)

    # ---- 図1：見張りの組ごとの見つからずに着く割合 ----
    m = out["main"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(steps))
    v = [s["safe"] * 100 for s in steps]
    cs = [GRAY if s["n"] == 3 else (BLUE if s["n"] == 6 else LIGHT) for s in steps]
    ax.bar(x, v, 0.65, color=cs)
    for xi, vi in zip(x, v):
        ax.text(xi, vi + 0.4, f"{vi:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(m["safe3"] * 50, color=ORANGE, lw=1.2, ls="--")
    ax.text(len(steps) - 0.6, 25.5, f"破線：3人の半分 {m['safe3'] * 50:.3f}%", ha="right", va="center", fontsize=9, color=ORANGE)
    ax.set_xticks(x); ax.set_xticklabels([f"{s['n']}人\n{('G1〜G3' if s['added'] == 'なし' else '+' + s['added'])}" for s in steps], fontsize=8.5)
    ax.set_ylabel("見つからずに出口へ着く割合（%）"); ax.set_ylim(0, 27)
    ax.set_title("3人から6人で23.55% が8.41% になり、半分より小さくなった")
    save(fig, f"a{NO}_safe_by_set.png", SRC + "。90度・距離5、5秒ごとに90度、一瞬入れば見つかる決まり")

    # ---- 図2：実際と、互いに関係なく見つけると見た目安 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    xi = np.arange(len(steps)); w = 0.38
    va = [s["safe"] * 100 for s in steps]; vb = [s["indep"] * 100 for s in steps]
    ax.bar(xi - w / 2, va, w, color=BLUE, label="数えた値")
    ax.bar(xi + w / 2, vb, w, color=LIGHT, label="目安：1人ずつの見つからない割合の掛け算")
    for a, b, c in zip(xi, va, vb):
        ax.text(a - w / 2, b + 0.3, f"{b:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(a + w / 2, c + 0.3, f"{c:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xi); ax.set_xticklabels([f"{s['n']}人\n{('G1〜G3' if s['added'] == 'なし' else '+' + s['added'])}" for s in steps], fontsize=8.5)
    ax.set_ylabel("見つからずに出口へ着く割合（%）"); ax.set_ylim(0, 36)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("数えた値は、互いに関係なく見つけると見た目安より小さい")
    save(fig, f"a{NO}_vs_independent.png", SRC + "。目安は作りどおりではない比べの物差し")

    # ---- 図3：確かめ ----
    var = [("共通の場（距離5・回る）", m), ("距離10", out["range10"]), ("止まった向き", out["static"])] + \
          [(f"通る人の種{x['seed']}", x) for x in seeds]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    yy = np.arange(len(var))[::-1]
    for y, (nm, d) in zip(yy, var):
        ax.plot(d["ratio"], y + 0.12, "o", color=BLUE, ms=7, label="数えた値（6人÷3人）" if y == yy[0] else None)
        ax.plot(d["indep_ratio"], y - 0.12, "s", color=ORANGE, ms=6, label="目安の比（6人÷3人）" if y == yy[0] else None)
        ax.text(d["ratio"] - 0.015, y + 0.12, f"{d['ratio']:.3f}（{d['safe3'] * 100:.2f}→{d['safe6'] * 100:.2f}%）",
                ha="right", va="center", fontsize=8)
    ax.axvline(0.5, color=GRAY, lw=0.9, ls=":")
    ax.text(0.505, yy[0] + 0.55, "半分", fontsize=8.5, color=GRAY)
    ax.set_yticks(yy); ax.set_yticklabels([v[0] for v in var], fontsize=9)
    ax.set_xlim(-0.12, 0.65); ax.set_xlabel("見つからずに着く割合の比（6人÷3人）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("止まった向きを除き、6人では3人の半分より小さくなった", pad=28)
    save(fig, f"a{NO}_checks.png", SRC + "。通る人の作り直しは make_walkers(seed=242801〜242805)")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
