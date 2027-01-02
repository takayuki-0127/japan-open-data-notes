"""4096 濃さが0.6〜1.4倍とばらばらの8杯を、2杯ずつ混ぜて半分に分け直すとき、開きが1.05倍以内になるまで、でたらめな2杯を選ぶと、いちばん濃い杯と薄い杯を選ぶときの何倍の回数がかかるのか？（注ぎ分けの濃さ）

8杯の濃さを0.6〜1.4のどの値も同じ確からしさで決め、2杯を混ぜて半分に分け直すことを、いちばん濃い杯÷いちばん薄い杯が1.05倍以内になるまでくり返す。
"""
import csv, json, random
from common import *

NO = 4096
SRC = f"出典：作成者が置いた架空の8つの杯（記事{NO}。乱数の種 {NO}）"
LINE, EIGHT, SMALL_RUNS = 1.05, 8, 4000


def gen(part=1, seed=None):
    """乱数。主な値は [記事番号, 1]、作り直しは [記事番号×100＋1〜5, 1]、20万回は [記事番号, 2]"""
    return np.random.default_rng([NO if seed is None else NO * 100 + seed, part])


def tidy(v, nd=4):
    """書き出す前に、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, nd)
    return v


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow(tidy(list(r)))


def checked_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def mix(rng, n=EIGHT, pick="any", tol=LINE, runs=RUNS, low=LOW, high=HIGH, slip=0.0, norepeat=False, start=None, cap=2000):
    """2杯を選び、混ぜて分け直す回数。pick：any＝でたらめな2杯、ends＝いちばん濃い杯と薄い杯、one＝いちばん濃い杯とでたらめな1杯。
    slip は分け直すときの片方の量のぶれ。start を渡せば、始めの濃さにそれを使う。cap 回までに終わらない回は欠けにする"""
    c = rng.uniform(low, high, (runs, n)) if start is None else np.array(start, float); q = np.ones((runs, n)); t = np.zeros(runs)
    live = np.flatnonzero(c.max(1) / c.min(1) > tol); prev = np.full((runs, 2), -1)
    for s in range(1, cap):
        x = c[live]
        if pick == "ends":
            a, b = x.argmax(1), x.argmin(1)
        elif pick == "one":
            a = x.argmax(1); b = rng.integers(0, n - 1, len(live)); b = b + (b >= a)
        else:
            a = rng.integers(0, n, len(live)); b = rng.integers(0, n - 1, len(live)); b = b + (b >= a)
            if norepeat:
                while True:
                    same = (np.minimum(a, b) == prev[live, 0]) & (np.maximum(a, b) == prev[live, 1])
                    if not same.any():
                        break
                    k = int(same.sum()); a[same] = rng.integers(0, n, k); w = rng.integers(0, n - 1, k); b[same] = w + (w >= a[same])
                prev[live, 0] = np.minimum(a, b); prev[live, 1] = np.maximum(a, b)
        qa, qb = q[live, a], q[live, b]; m = (c[live, a] * qa + c[live, b] * qb) / (qa + qb); c[live, a] = m; c[live, b] = m
        if slip:
            h = np.clip(.5 * (1 + slip * rng.standard_normal(len(live))), .05, .95); w = qa + qb; q[live, a] = w * h; q[live, b] = w * (1 - h)
        y = c[live]; ok = y.max(1) / y.min(1) <= tol; t[live[ok]] = s; live = live[~ok]
        if not len(live):
            return t
    t[live] = np.nan
    return t


def by_rank(rng, runs=RUNS, n=EIGHT, tol=LINE):
    """濃い順に並べ、1番と8番・2番と7番・3番と6番・4番と5番の順に混ぜる。4組が済んだら並べ直す。混ぜた回数を返す"""
    c = np.sort(rng.uniform(LOW, HIGH, (runs, n)), 1)[:, ::-1]; t = np.zeros(runs); live = np.flatnonzero(c.max(1) / c.min(1) > tol); s = 0
    while len(live):
        i = s % (n // 2)
        if i == 0:
            c[live] = np.sort(c[live], 1)[:, ::-1]
        m = (c[live, i] + c[live, n - 1 - i]) / 2; c[live, i] = m; c[live, n - 1 - i] = m; s += 1
        ok = c[live].max(1) / c[live].min(1) <= tol; t[live[ok]] = s; live = live[~ok]
    return t


def gap_by_step(rng, pick, steps=40, runs=SMALL_RUNS):
    """止めずに混ぜ続けたときの、回数ごとの開き（回×回数）"""
    c = rng.uniform(LOW, HIGH, (runs, EIGHT)); r = np.arange(runs); g = [c.max(1) / c.min(1)]; v = [((c - c.mean(1, keepdims=True)) ** 2).sum(1)]
    for _ in range(steps):
        if pick == "ends":
            a, b = c.argmax(1), c.argmin(1)
        else:
            a = rng.integers(0, EIGHT, runs); b = rng.integers(0, EIGHT - 1, runs); b = b + (b >= a)
        m = (c[r, a] + c[r, b]) / 2; c[r, a] = m; c[r, b] = m; g.append(c.max(1) / c.min(1)); v.append(((c - c.mean(1, keepdims=True)) ** 2).sum(1))
    return np.stack(g, 1), np.stack(v, 1)


def one_by_one(pick, runs, seed):
    """照らし合わせ用の別の作り：別の乱数で、1回ずつ、1杯ずつ入れかえる"""
    r = random.Random(seed); t = []
    for _ in range(runs):
        c = [r.uniform(.6, 1.4) for _ in range(EIGHT)]; k = 0
        while max(c) / min(c) > LINE:
            i, j = r.sample(range(EIGHT), 2) if pick == "any" else (c.index(max(c)), c.index(min(c)))
            c[i] = c[j] = (c[i] + c[j]) / 2; k += 1
        t.append(k)
    return np.array(t, float)


def info(t):
    ok = t[~np.isnan(t)]
    return {"mean": float(ok.mean()), "half": float(half_width(ok)), "q10_50_90": [int(v) for v in np.quantile(ok, (.1, .5, .9), method="inverted_cdf")],
            "min_max": [int(ok.min()), int(ok.max())], "not_finished_runs": int(np.isnan(t).sum()), "zero_runs": int((ok == 0).sum())}


def main():
    out = {"field_check": checked_field()}; main_t = {}
    for p in ("any", "ends"):
        t = main_t[p] = mix(gen(), pick=p); r = [float(mix(gen(1, q), pick=p).mean()) for q in range(1, 6)]
        out[p] = {**info(t), "redo": [min(r), max(r)], "redo_each": r}
    out["times"] = out["any"]["mean"] / out["ends"]["mean"]; r = [a / b for a, b in zip(out["any"]["redo_each"], out["ends"]["redo_each"])]; out["times_redo"] = [min(r), max(r)]
    out["same_start_any_not_more_percent"] = float((main_t["any"] <= main_t["ends"]).mean() * 100)
    # 1. ほかの選び方
    out["other_picks"] = {"直前と同じ2杯は選ばない": info(mix(gen(), norepeat=True)), "いちばん濃い杯と、でたらめな1杯": info(mix(gen(), pick="one")), "濃い順に、両端から内側へ組む": info(by_rank(gen()))}
    # 2. 始めの8杯を、急須から順に1回ずつ注いで作る（3つの形）
    out["poured_start"] = {}; rows = []
    for s in SHAPES:
        a, c = pour(draw(gen(3)), repeat_order(1, EIGHT), EIGHT, shape=s); d = c / a
        x = {p: info(mix(gen(4), pick=p, start=d)) for p in ("any", "ends")}
        out["poured_start"][s] = {**x, "times": x["any"]["mean"] / x["ends"]["mean"], "start_gap": float((d.max(1) / d.min(1)).mean())}
    # 3. 決まりを変える（4,000回）
    out["variants"] = {}
    kinds = [(f"{n}杯", dict(n=n)) for n in (3, 4, 5, 6, 7, 8, 9, 10, 12, 16)] + [(f"線{t}倍", dict(tol=t)) for t in (1.02, 1.1, 1.2)] + [("始めの濃さ0.8〜1.2", dict(low=.8, high=1.2)), ("始めの濃さ0.4〜1.6", dict(low=.4, high=1.6)),
             ("分け直しの量が1割ぶれる", dict(slip=.1)), ("分け直しの量が2割ぶれる", dict(slip=.2))]
    for name, k in kinds:
        a, b = (mix(gen(), pick=p, runs=SMALL_RUNS, **k) for p in ("any", "ends")); a, b = info(a), info(b)
        out["variants"][name] = {"any": a["mean"], "any_half": a["half"], "ends": b["mean"], "ends_half": b["half"], "times": a["mean"] / b["mean"], "not_finished": a["not_finished_runs"] + b["not_finished_runs"]}
        rows.append([name, a["mean"], a["half"], b["mean"], b["half"], a["mean"] / b["mean"]])
    wcsv(RES / "by_setting.csv", ["setting", "any", "any_half", "ends", "ends_half", "times"], rows)
    # 4. 回数ごとの開き
    g = {p: gap_by_step(gen(5), p) for p in ("any", "ends")}; mid = {p: np.quantile(g[p][0], (.1, .5, .9), axis=0) for p in g}
    out["gap_after"] = {p: {str(k): float(g[p][0][:, k].mean()) for k in (0, 1, 2, 3, 4, 5, 6, 8, 10, 20, 30, 40)} for p in g}
    v = g["any"][1].mean(0); out["scatter_left_per_mix"] = {"formula": 6 / 7, "counted_1_to_10": float((v[10] / v[0]) ** .1)}
    wcsv(DATA / "gap_by_step.csv", ["mixes"] + [f"{p}_{q}" for p in g for q in ("q10", "median", "q90", "mean")], [[k] + [w for p in g for w in (*mid[p][:, k], g[p][0][:, k].mean())] for k in range(41)])
    # 5. 1杯ずつの作りとの照らし合わせ
    out["one_by_one_check"] = {p: [float(t.mean()), float(half_width(t))] for p in ("any", "ends") for t in [one_by_one(p, 4000, 11)]}
    top = int(max(t.max() for t in main_t.values())); cnt = {p: np.bincount(main_t[p].astype(int), minlength=top + 1) for p in main_t}
    wcsv(DATA / "count_of_runs.csv", ["mixes", "any", "ends"], [[i, int(cnt["any"][i]), int(cnt["ends"][i])] for i in range(top + 1)])
    (RES / "a4096_main.json").write_text(json.dumps(tidy(out), ensure_ascii=False, indent=1))

    names = {"any": ("でたらめな2杯", BLUE), "ends": ("いちばん濃い杯と薄い杯", ORANGE)}
    # 図1：回数の散らばり
    fig, a = plt.subplots(figsize=(8.8, 4.7))
    for p, (n, col) in names.items():
        a.bar(range(top + 1), cnt[p] / RUNS * 100, 1.0 if p == "any" else .8, color=col, label=f"{n}（平均{round_half_up(out[p]['mean'], 1):.1f}回）")
    a.set_xlim(-.5, top + 1); a.set_xlabel("開きが1.05倍以内になるまでに混ぜた回数"); a.set_ylabel("回の割合（%）"); a.legend(frameon=False)
    a.set_title("終わるまでの回数は、選び方で5倍ほど違い、散らばりも大きく違う（8杯、20,000回）", fontsize=12); save(fig, "a4096_count_of_mixes.png", SRC)
    # 図2：杯の数
    ns = (3, 4, 5, 6, 7, 8, 9, 10, 12, 16); v = out["variants"]; fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.5))
    for p, (n, col) in names.items():
        ax[0].plot(ns, [v[f"{k}杯"][p] for k in ns], "o-", color=col, lw=2, label=n)
    ax[0].set_ylim(0, 82); ax[0].set_ylabel("混ぜた回数の平均"); ax[0].legend(frameon=False, loc="upper left"); ax[0].set_title("混ぜた回数")
    ax[1].plot(ns, [v[f"{k}杯"]["times"] for k in ns], "o-", color=GRAY, lw=2)
    for k in (3, 5, 8, 12, 16):
        ax[1].annotate(f"{round_half_up(v[f'{k}杯']['times'], 1):.1f}倍", (k, v[f"{k}杯"]["times"]), xytext=(0, -17), textcoords="offset points", fontsize=10, ha="center")
    ax[1].set_ylim(0, 8); ax[1].set_ylabel("でたらめ÷濃い杯と薄い杯（倍）"); ax[1].set_title("何倍の回数がかかるか")
    for b in ax:
        b.set_xlabel("杯の数"); b.set_xticks(range(3, 17)); b.set_xlim(2.4, 16.6)
    fig.suptitle("杯が多いほど、選び方で回数が開く（線1.05倍、4,000回ずつ）", y=1.0, fontsize=13); fig.tight_layout(); save(fig, "a4096_by_cups.png", SRC)
    # 図3：回数ごとの開き
    fig, a = plt.subplots(figsize=(8.8, 4.7)); x = np.arange(41)
    for p, (n, col) in names.items():
        a.fill_between(x, mid[p][0], mid[p][2], color=col, alpha=.2, lw=0); a.plot(x, mid[p][1], color=col, lw=2.2, label=f"{n}（線は真ん中、帯は10%点〜90%点）")
    a.axhline(LINE, color=INK, lw=1, ls=":"); a.text(40, LINE + .015, "1.05倍の線", fontsize=9.5, ha="right"); a.set_xlim(0, 40); a.set_ylim(1, 2.3)
    a.set_xlabel("混ぜた回数"); a.set_ylabel("いちばん濃い杯÷いちばん薄い杯（倍）"); a.legend(frameon=False); a.set_title("混ぜるごとの開き（8杯、4,000回）"); save(fig, "a4096_gap_by_step.png", SRC)


if __name__ == "__main__":
    main()
