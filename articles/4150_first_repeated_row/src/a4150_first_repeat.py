"""4150 でたらめな動きで、前に鳴らした並びが初めて出るのは平均何行目か"""
import csv, json
from common import *

NO = 4150
SRC = "出典：作成者が置いた架空の鐘の並び（記事4150。乱数の種 4150）"
N = 20000
r = round_half_up
R4 = lambda x: r(x, 4)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def run(rng, runs, n, J, nosame=False):
    """前の並びが初めて出るまで進める。返り値：その行、同じ並びが前に出た行（0は始めの並び）"""
    T = field(n)[2]; at = np.full((runs, len(T)), -1, dtype=np.int16); at[:, 0] = 0
    x = np.zeros(runs, int); last = np.full(runs, -1); out = np.zeros(runs, int); old = np.zeros(runs, int); al = np.arange(runs); k = 0
    while len(al):
        k += 1; j = rng.integers(len(J), size=len(al))
        if nosame and k > 1:
            j = (last[al] + 1 + rng.integers(len(J) - 1, size=len(al))) % len(J)
        last[al] = j; x[al] = T[x[al], J[j]]; h = at[al, x[al]] >= 0
        out[al[h]] = k; old[al[h]] = at[al[h], x[al[h]]]; al = al[~h]; at[al, x[al]] = k
    return out, old


def fresh(rng, runs, m=720, rows=200):
    """毎回でたらめな並び：始めの並びも含めて、前の並びが初めて出る行"""
    out = []
    for w in rng.integers(m, size=(runs, rows)):
        s = {0}
        for i, v in enumerate(w.tolist(), 1):
            if v in s:
                out.append(i); break
            s.add(v)
    assert len(out) == runs
    return np.array(out)


def fresh_formula(m):
    """毎回でたらめな並び：k 行目までに前の並びが出る割合と、平均"""
    left, keep = 1.0, []
    for k in range(1, m + 2):
        keep.append(left); left *= 1 - k / m
    return 1 - np.array(keep), float(sum(keep))      # [k-1] は k-1 行目までの割合


def count_up(n, J, rows):
    """その行までに前の並びが出る選び方の割合（%）。動きの選び方を全部並べる"""
    T = field(n)[2][:, J]; K = T.shape[1]; W = np.zeros((1, 1), np.int16); o = []
    for k in range(1, rows + 1):
        y = T[W[:, -1]].astype(np.int16); ok = ~(W[:, :, None] == y[:, None, :]).any(1)
        i, j = np.nonzero(ok); W = np.concatenate([W[i], y[i, j][:, None]], 1); o.append(R4(100 * (1 - len(W) / K ** k)))
    return o


def other_way(runs=5000):
    """別の作り：並びを文字の組で持ち、1行ずつ作る"""
    rng = np.random.default_rng([NO, 9]); kinds = [()]
    for i in range(5):
        kinds += [k + (i,) for k in kinds if not k or k[-1] < i - 1]
    kinds = [k for k in kinds if k]; rows = []
    for _ in range(runs):
        s = list("123456"); seen = {"123456"}; k = 0
        while True:
            k += 1
            for i in kinds[int(rng.integers(len(kinds)))]:
                s[i], s[i + 1] = s[i + 1], s[i]
            t = "".join(s)
            if t in seen:
                rows.append(k); break
            seen.add(t)
    a = np.array(rows); return {"runs": runs, "mean": R4(a.mean()), "half": R4(half_width(a)), "by_row_6_pct": R4(100 * (a <= 6).mean())}


def look(a):
    return {"mean": R4(a.mean()), "half": R4(half_width(a)), "median": float(np.median(a)), "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90)), "max": int(a.max())}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    cum, fm = fresh_formula(720); fmed = int(np.argmax(cum >= .5))
    out["fresh_formula"] = {"mean": R4(fm), "median": fmed}
    runs_ = []; pool = []
    for s in [NO] + [NO * 100 + i for i in range(1, 6)]:
        rng = np.random.default_rng([s, 1]); a, old = run(rng, N, 6, move_set()); b = fresh(rng, N); pool.append(a)
        if s == NO:
            A, OLD = a, old
        runs_.append({"run": "主な値" if s == NO else f"作り直し{s - NO * 100}", **{"move_" + k: v for k, v in look(a).items()}, "move_by_row_5_pct": R4(100 * (a <= 5).mean()), "move_by_row_6_pct": R4(100 * (a <= 6).mean()), "move_by_row_7_pct": R4(100 * (a <= 7).mean()),
                      "fresh_mean": R4(b.mean()), "fresh_median": float(np.median(b)), "ratio_of_means": R4(a.mean() / b.mean()), "ratio_to_formula": R4(a.mean() / fm)})
    wcsv(RES / "six_runs.csv", runs_); out["main"] = runs_[0]; z = runs_[1:]
    out["remake"] = {k: [min(x[k] for x in z), max(x[k] for x in z)] for k in ("move_mean", "move_median", "fresh_mean", "ratio_of_means", "ratio_to_formula")}
    p = np.concatenate(pool); out["pooled_120000"] = {"mean": R4(p.mean()), "half": R4(half_width(p)), "ratio_to_formula": R4(p.mean() / fm)}
    out["counted_by_row_pct"] = {str(k): v for k, v in enumerate(count_up(6, move_set(), 6), 1)}
    # どこへ戻ったか
    gap = A - OLD; back = A == 2
    out["where"] = {"to_start_pct": R4(100 * (OLD == 0).mean()), "to_middle_pct": R4(100 * (OLD > 0).mean()), "row_2_pct": R4(100 * back.mean()),
                    "gap_2_pct": R4(100 * (gap == 2).mean()), "gap_3_4_pct": R4(100 * ((gap == 3) | (gap == 4)).mean()), "gap_5_8_pct": R4(100 * ((gap >= 5) & (gap <= 8)).mean()), "gap_9_more_pct": R4(100 * (gap >= 9).mean()), "gap_median": float(np.median(gap)), "gap_mean": R4(gap.mean())}
    wcsv(DATA / "first_repeat_rows.csv", [{"row": k, "move_pct": R4(100 * (A == k).mean()), "fresh_formula_pct": R4(100 * (cum[k] - cum[k - 1]))} for k in range(1, 101)])
    wcsv(DATA / "rows_back.csv", [{"rows_back": k, "pct": R4(100 * (gap == k).mean())} for k in range(2, int(gap.max()) + 1)])
    # 決まり・鐘の数を変える
    rng = np.random.default_rng([NO, 2]); rows = []
    for n, rule, ns in ((5, "all", 0), (7, "all", 0), (6, "all", 1), (6, "two", 0), (6, "one", 0), (6, "two", 1), (6, "one", 1)):
        a, old = run(rng, N, n, move_set(n, rule), ns); f = fresh_formula(math.factorial(n))[1]; g = a - old
        rows.append({"bells": n, "rule": {"all": "全部の動き", "two": "2組以上だけ", "one": "1組だけ"}[rule], "same_move_again": "続けない" if ns else "続けてよい", **look(a), "fresh_formula_mean": R4(f), "ratio_to_formula": R4(a.mean() / f), "to_start_pct": R4(100 * (old == 0).mean()), "gap_2_pct": R4(100 * (g == 2).mean())})
    wcsv(RES / "by_rule.csv", rows); out["rules"] = rows; out["nosame_times"] = R4(rows[2]["mean"] / out["main"]["move_mean"])
    out["other_way"] = other_way()
    with open(RES / "a4150_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1
    X = np.arange(1, 81); h = np.array([(A == k).mean() * 100 for k in X]); q = np.array([(cum[k] - cum[k - 1]) * 100 for k in X]); m = out["main"]["move_mean"]
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); ax.bar(X, h, .85, color=BLUE, label="でたらめな動き"); ax.plot(X, q, color=ORANGE, lw=2.2, label="毎回でたらめな並び（式）")
    for v, c, t, y in ((m, BLUE, f"平均{r(m, 1)}行目", 11.0), (fm, ORANGE, f"平均{r(fm, 1)}行目", 4.2)):
        ax.plot([v, v], [0, y], color=c, ls=":", lw=1.4); ax.text(v + .8, y - .35, t, color=c)
    ax.set_xlim(0, 80); ax.set_ylim(0, 12); ax.set_xlabel("前に鳴らした並びが初めて出た行"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("隣の並びへしか動けないと、前の並びに早く当たる（6つの鐘）"); save(fig, "a4150_spread.png", SRC)
    # 図2
    lab = ["1組だけ", "2組以上だけ", "全部の動き（主）", "全部の動き・続けない", "2組以上だけ・続けない", "毎回でたらめな並び"]
    val = [rows[4]["mean"], rows[3]["mean"], m, rows[2]["mean"], rows[5]["mean"], fm]; col = [PURPLE, GREEN, BLUE, LIGHT, GREEN, ORANGE]
    fig, ax = plt.subplots(figsize=(8.8, 3.9)); Y = np.arange(6)[::-1]
    b = ax.barh(Y, val, .62, color=col); b[4].set_hatch("//"); b[4].set_edgecolor("white")
    for y, v in zip(Y, val):
        ax.text(v + .4, y, f"{r(v, 1)}行目", va="center")
    ax.set_yticks(Y); ax.set_yticklabels(lab); ax.set_xlim(0, 38); ax.set_xlabel("前に鳴らした並びが初めて出る行の平均"); ax.set_title("直前と同じ動きを続けないだけで、初めて出る行は遅くなる")
    save(fig, "a4150_rules.png", SRC)
    # 図3
    w = walk(np.random.default_rng([NO, 3]), 400, 8); f8 = first_repeat(w); k = int(np.flatnonzero(f8 == 8)[0]); w = w[k]; was = int(np.flatnonzero(w[:8] == w[8])[0]); P, C, T = field()
    fig, ax = plt.subplots(figsize=(5.6, 7.2))
    for row in range(9):
        on = row in (was, 8)
        for p in range(6):
            ax.scatter(p, -row, s=330, facecolor=BLUE if on else "white", edgecolor=BLUE if on else GRAY, lw=1.4, zorder=3); ax.text(p, -row - .015, str(P[w[row]][p] + 1), ha="center", va="center", zorder=4, color="white" if on else INK)
        ax.text(-.75, -row, f"{row}行目", ha="right", va="center")
        if on:
            ax.text(5.75, -row, "同じ並び", va="center", color=BLUE)
        if row < 8:
            for q in C[int(np.flatnonzero(T[w[row]] == w[row + 1])[0])]:
                ax.plot([q, q + 1], [-row - .28, -row - .72], color=INK, lw=1.5); ax.plot([q + 1, q], [-row - .28, -row - .72], color=INK, lw=1.5)
    ax.set_xlim(-2.2, 7.4); ax.set_ylim(-8.5, .5); ax.axis("off"); ax.set_title(f"8行目で、{was}行目の並びがもう一度出た回")
    save(fig, "a4150_example.png", SRC + "。平均に近い8行目で出た回のうち始めのもの。×は入れかえる組", y=.06)


main()
