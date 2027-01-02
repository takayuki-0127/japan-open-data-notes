"""使っては近くへ戻す段を、こまめに直すのと1回だけ直すのとで、動かす本の合計は何倍か"""
import csv, json, time
from common import *

NO = 4110
SRC = "作成者が置いた架空の本棚の1段（記事4110）。くり返しの乱数の種 4110"


def fresh(k=1):
    """場面の乱数。置き方を変えるときも、毎回この始めから引き直す"""
    return np.random.default_rng([NO, k])


def remake(k):
    """場の作り直し（k＝1〜5）"""
    return np.random.default_rng([NO * 100 + k, 1])


def m(x):
    """平均と、±1.96×標準誤差"""
    return {"mean": float(np.mean(x)), "pm": half_width(x)}


def deep(v):
    if isinstance(v, dict): return {str(k): deep(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [deep(x) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v)
    return v


def table(path, names, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(names); w.writerows([deep(list(r)) for r in rows])


def field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


USES = 160
EVERY = (10, 20, 40, 80, 160)


def put_back(row, i, near, u):
    """i 番目の本を抜き、元の所の near 冊以内（同じ割合、端を越えたら端）へ戻す"""
    x = row.pop(i); row.insert(min(len(row), max(0, i - near + int(u * (2 * near + 1)))), x)


def use_shelf(g, runs, uses, near=5, every=(160,), pop=None, books=BOOKS):
    """使って戻すことを uses 回続け、every 回ごとに番号の順へ直したときの、動かす本の合計（段ごと）"""
    a = g.random((runs, uses)); b = g.random((runs, uses)); tot = {e: np.zeros(runs, int) for e in every}
    for r in range(runs):
        for e in every:
            row = list(range(1, books + 1))
            for t in range(uses):
                i = int(a[r, t] * books) if pop is None else row.index(bisect_right(pop, a[r, t]) + 1)
                put_back(row, i, near, b[r, t])
                if (t + 1) % e == 0 or t + 1 == uses:
                    tot[e][r] += books - longest_up(row); row = list(range(1, books + 1))
    return tot


def growing(g, runs, near=5, step=5, uses=USES):
    """一度も直さずに使い続けたとき、step 回ごとの、動かすべき本（最少）と左から差し込む回数"""
    a = g.random((runs, uses)); b = g.random((runs, uses)); few = np.zeros((runs, uses // step), int); rows = np.zeros((runs, uses // step, BOOKS), int)
    for r in range(runs):
        row = list(range(1, BOOKS + 1))
        for t in range(uses):
            put_back(row, int(a[r, t] * BOOKS), near, b[r, t])
            if (t + 1) % step == 0: few[r, t // step] = BOOKS - longest_up(row); rows[r, t // step] = row
    return few, np.array([insert_from_left(rows[:, j]) for j in range(uses // step)]).T


def brief(t):
    last = max(t); one = t[last].mean()
    return {e: {"total": m(v), "times": float(v.mean() / one), "one_tidy": float(v.mean() / (last // e))} for e, v in t.items()}


def main():
    out = {"field_check": field()}
    t = use_shelf(fresh(), 2000, USES, 5, EVERY); one = t[160]; out["main"] = brief(t)
    for e in EVERY: out["main"][e]["times_of_each_shelf"] = m(t[e] / one)
    out["fewer_than_once_shelves"] = {e: int((t[e] < one).sum()) for e in EVERY[:-1]}
    re = [brief(use_shelf(remake(i), 2000, USES, 5, EVERY)) for i in range(1, 6)]
    out["remake_times"] = {e: [r[e]["times"] for r in re] for e in EVERY}; out["remake_times_min_max"] = {e: [min(v), max(v)] for e, v in out["remake_times"].items()}
    out["more_runs_20000"] = brief(use_shelf(fresh(11), 20000, USES, 5, EVERY))
    w = 1 / np.arange(1, BOOKS + 1); w = w[np.random.default_rng([4110, 7]).permutation(BOOKS)]; pop = (np.cumsum(w) / w.sum()).tolist(); pop[-1] = 1.1
    V = {f"元の所の±{n}冊以内": brief(use_shelf(fresh(), 800, USES, n, EVERY)) for n in (1, 2, 10)}
    V["どこへでも（±39冊）"] = brief(use_shelf(fresh(), 800, USES, 39, EVERY))
    V["よく使う本に偏る"] = brief(use_shelf(fresh(), 800, USES, 5, EVERY, pop))
    for n in (20, 80): V[f"{n}冊の段"] = brief(use_shelf(fresh(), 500, USES, 5, EVERY, None, n))
    out["variants"] = V
    table(RES / "variants.csv", ["case", "tidy_every_uses", "total_books", "total_pm", "times_of_once"], [[c, e, x["total"]["mean"], x["total"]["pm"], x["times"]] for c, r in ({"主な場": out["main"]} | V).items() for e, x in r.items()])
    out["longer"] = {u: brief(use_shelf(fresh(), 400, u, 5, (20, 40, 80, 160, u))) for u in (320, 640)}
    # 直さずに使い続けた段の乱れ
    near = {n: growing(fresh(), 2000 if n == 5 else 800, n) for n in (1, 5, 39)}; at = list(range(5, USES + 1, 5))
    few, left = near[5]; out["check_growing_equals_once"] = bool((few[:, -1] == one).all())
    out["disorder"] = {u: {"fewest": m(few[:, u // 5 - 1]), "from_left": m(left[:, u // 5 - 1])} for u in (5, 10, 20, 40, 80, 120, 160)}
    d = few.mean(0); l = left.mean(0); out["times_from_disorder"] = {e: float(USES / e * d[e // 5 - 1] / d[-1]) for e in EVERY}
    out["times_if_from_left"] = {e: float(USES / e * l[e // 5 - 1] / l[-1]) for e in EVERY}
    out["total_if_from_left"] = {e: float(USES / e * l[e // 5 - 1]) for e in EVERY}
    out["random_shelf_formula"] = 30.0548
    table(DATA / "disorder_by_uses.csv", ["uses", "fewest_within1", "fewest_within5", "fewest_anywhere", "from_left_within5"], [[u, near[1][0][:, j].mean(), d[j], near[39][0][:, j].mean(), l[j]] for j, u in enumerate(at)])

    # 図1：合計
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); M = out["main"]
    for i, e in enumerate((20, 40, 80, 160)):
        v = M[e]["total"]["mean"]; ax.bar(i, v, 0.6, color=BLUE if e == 160 else ORANGE)
        ax.text(i, v + 2, f"{round_half_up(v, 1)}冊" + ("" if e == 160 else f"（{round_half_up(M[e]['times'], 1)}倍）"), ha="center", fontsize=10.5)
        k = 160 // e; ax.text(i, v / 2, f"{k}回直す\n1回に{round_half_up(v / k, 1)}冊", ha="center", va="center", color="white", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["20回ごと", "40回ごと", "80回ごと", "160回のあと\n1回だけ"]); ax.set_ylim(0, 118); ax.set_ylabel("動かす本の合計（冊、2,000段の平均）")
    ax.set_title("こまめに直すほど、1回分は少なく、合計は多い"); save(fig, "a4110_totals.png", SRC)
    # 図2：乱れの増え方
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); u = [0] + at
    for n, c, s, lab in ((39, GRAY, "--", "どこへでも戻す"), (5, BLUE, "-", "元の所の5冊以内へ戻す（主な場）"), (1, GRAY, ":", "元の所の1冊以内へ戻す")):
        ax.plot(u, [0] + near[n][0].mean(0).tolist(), s, color=c, lw=2.2, label=lab)
    for e in (20, 40, 80, 160):
        v = d[e // 5 - 1]; ax.plot(e, v, "o", color=ORANGE if e < 160 else BLUE, ms=7); ax.text(e + 1, v - 2.0, f"約{round_half_up(v, 0):.0f}冊", fontsize=9.5)
    ax.set_xlim(0, 172); ax.set_ylim(0, 33); ax.set_xticks(range(0, 161, 20)); ax.set_xlabel("直さずに使った回数"); ax.set_ylabel("そこで直すなら動かす本（冊、平均）"); ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_title("乱れは始めに速く増え、あとは増え方がゆるむ"); save(fig, "a4110_disorder.png", SRC)
    # 図3：置き方を変えた倍率
    names = ["主な場"] + list(V); al = {"主な場": out["main"]} | V; fig, ax = plt.subplots(figsize=(8.6, 5)); y = np.arange(len(names))[::-1]
    for e, mk in ((20, "o"), (40, "s"), (80, "^")):
        x = [al[n][e]["times"] for n in names]; ax.plot(x, y, mk, color=ORANGE, ms=8, label=f"{e}回ごと", alpha=1 if e == 20 else 0.75 if e == 40 else 0.5)
        for a_, b_ in zip(x, y): ax.text(a_, b_ + 0.2, f"{round_half_up(a_, 1)}", ha="center", fontsize=8.5)
    ax.axvline(1, color=BLUE, lw=1.5); ax.text(1.03, len(names) - 0.42, "1回だけ＝1倍", color=BLUE, fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(0, 6.2); ax.set_ylim(-0.6, len(names) - 0.1); ax.set_xlabel("動かす本の合計が、160回のあと1回だけ直すときの何倍か"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("何倍かは、段の冊数で大きく動く", pad=12); save(fig, "a4110_variants.png", SRC)
    return out


if __name__ == "__main__":
    t0 = time.process_time(); out = main()
    (RES / f"a{NO}_main.json").write_text(json.dumps(deep(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("場の確かめ", out["field_check"]["all_equal"], "CPU秒", round(time.process_time() - t0, 1))
