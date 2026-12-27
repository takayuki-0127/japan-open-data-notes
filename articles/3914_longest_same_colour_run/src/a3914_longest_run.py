"""3914 3色を同じ個数ずつでたらめに輪にしたとき、同じ色がいちばん長く続く所の個数"""
import csv, json
from common import *

NO = 3914
SRC = f"作成者が置いた架空のデータ（記事{NO}、乱数の種 {NO}）"
SIZES, TIMES = (12, 24, 48), 40_000
r4 = lambda v: round_half_up(v, 4)
band = lambda x, m=1: [r4(v * m) for v in mean_band(x)]
rng = lambda *a: np.random.default_rng([NO, *a])
even = lambda n, c=3: (n // c,) * c


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def at_most(n, m):
    """数え足し：3色 n÷3 個ずつの輪で、同じ色の続きが m 個以下の並びの数（場所0を含む続きから順に足す）"""
    c = n // 3; S = np.zeros((3, c + 1, c + 1, c + 1), object)
    for a in range(c + 1):
        for b in range(c + 1):
            for d in range(c + 1):
                v = (a, b, d)
                for k in range(3):
                    t = 0
                    for L in range(1, min(m, v[k]) + 1):
                        w = list(v); w[k] -= L; w = tuple(w)
                        t += (1 if k else 0) if sum(w) == 0 else sum(S[(j,) + w] for j in range(3) if j != k)
                    S[(k,) + v] = t
    return 3 * sum(L * sum(S[(j, c - L, c, c)] for j in (1, 2)) for L in range(1, min(m, c) + 1))


def exact(n):
    w = ways(even(n)); cum = [0] + [at_most(n, m) for m in range(1, n // 3)] + [w]
    p = [(cum[k + 1] - cum[k]) / w for k in range(n // 3)]                 # p[k]＝いちばん長い続きが k+1 個
    return {"mean": r4(sum((k + 1) * v for k, v in enumerate(p))), "four_or_more_pct": r4(sum(p[3:]) * 100), "five_or_more_pct": r4(sum(p[4:]) * 100),
            "share_pct": {str(k + 1): r4(v * 100) for k, v in enumerate(p)}}


def across(x):
    """つなぎ目をまたぐ続きが、いちばん長い続き（同じ長さで並ぶ場合も入れる）か。輪にすると、ひもの時より長くなるか"""
    n = x.shape[1]; t = np.arange(len(x)); head = np.argmax(x != x[:, :1], 1); tail = np.argmax(x[:, ::-1] != x[:, -1:], 1)
    q = longest_run(x); z = np.where(x[:, 0] == x[:, -1], head + tail, 0)
    return z == q, q > longest_run(x, False)


def main():
    got = rounded(field_check()); same = got == FIELD_EXPECTED
    ex = {n: exact(n) for n in SIZES}
    a = all_rows(); q = longest_run(a); s = longest_run(a, False); first, _ = kinds(a); j, up = across(a)
    all12 = {"mean": r4(q.mean()), "four_or_more_pct": r4((q >= 4).mean() * 100), "four_rows": int((q >= 4).sum()), "string_mean": r4(s.mean()), "string_four_pct": r4((s >= 4).mean() * 100),
             "kinds_mean": r4(q[first].mean()), "kinds_four_pct": r4((q[first] >= 4).mean() * 100), "join_is_longest_pct": r4(j.mean() * 100), "longer_than_string_pct": r4(up.mean() * 100)}
    all12["equal_to_count"] = all12["mean"] == ex[12]["mean"] and all12["four_or_more_pct"] == ex[12]["four_or_more_pct"]
    draws, join = {}, {}
    for n in SIZES + (96,):
        draws[n] = []
        for k in range(6):
            x = random_rows(rng(n, k), TIMES, even(n)); q = longest_run(x); draws[n].append({"mean": band(q), "four_or_more_pct": band(q >= 4, 100)})
            if k == 0:
                o = longest_run(x, False); u, up = across(x)
                join[n] = {"string_mean": band(o), "string_four_pct": band(o >= 4, 100), "join_is_longest_pct": band(u, 100), "longer_than_string_pct": band(up, 100)}
                if n == 24: hits = [r4(v * 100) for v in np.bincount(q, minlength=9)[1:9] / TIMES]
    colours = {}
    for c in (2, 4):
        for n in SIZES:
            q = longest_run(random_rows(rng(n, 50 + c), TIMES, even(n, c))); colours[f"{c}色・{n}個"] = {"mean": band(q), "four_or_more_pct": band(q >= 4, 100)}
    free = {}
    for n in SIZES:
        x = rng(n, 70).integers(0, 3, (TIMES, n)).astype(np.int8); q = longest_run(x); m = band(q >= 4, 100)
        free[n] = {"mean": band(q), "four_or_more_pct": m, "times_of_fixed": r4((q >= 4).mean() * 100 / ex[n]["four_or_more_pct"]), "five_or_more_pct": band(q >= 5, 100),
                   "most_colour_mean": band(np.stack([(x == k).sum(1) for k in range(3)], 1).max(1))}
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": same}, "times": TIMES, "count": ex, "all_12": all12, "draws": draws, "join": join,
               "colours": colours, "free_counts": free}, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_size.csv", ["玉の数", "決め方", "平均（個）", "平均の幅の下", "平均の幅の上", "4個以上の%", "4個以上の幅の下", "4個以上の幅の上"],
              [[n, "3色を同じ個数・数え足し", ex[n]["mean"], "", "", ex[n]["four_or_more_pct"], "", ""] for n in SIZES] +
              [[n, "3色を同じ個数・くり返し" + ("（主）" if k == 0 else f"（作り直し{k}）"), *d["mean"], *d["four_or_more_pct"]] for n in draws for k, d in enumerate(draws[n])] +
              [[int(k.split("・")[1][:-1]), k.split("・")[0] + "を同じ個数", *v["mean"], *v["four_or_more_pct"]] for k, v in colours.items()] +
              [[n, "3色から1個ずつ選ぶ", *v["mean"], *v["four_or_more_pct"]] for n, v in free.items()])
    write_csv(DATA / "share_by_length.csv", ["玉の数", "いちばん長い続き（個）", "輪の%"], [[n, k, v] for n in SIZES for k, v in ex[n]["share_pct"].items()])

    # 図1：長さの分かれ方
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4), sharey=True)
    for ax, n in zip(axs, SIZES):
        v = [ex[n]["share_pct"].get(str(k), 0) for k in range(1, 9)]; b = ax.bar(range(1, 9), v, color=ORANGE, width=0.75)
        for r in b[:3]: r.set_alpha(0.4)
        for k, u in enumerate(v):
            if u >= 0.05: ax.text(k + 1, u + 1, f"{round_half_up(u, 1):.1f}", ha="center", fontsize=9)
        ax.set_title(f"{n}個の輪\n平均{round_half_up(ex[n]['mean'], 2)}個・4個以上は{round_half_up(ex[n]['four_or_more_pct'], 1)}%", fontsize=12); ax.set_xlabel("いちばん長い続き（個）"); ax.set_xticks(range(1, 9)); ax.set_ylim(0, 62)
    axs[0].set_ylabel("でたらめに作った輪の割合（%）"); axs[0].text(4.75, 24, "4個は1色の\n全部。ここが上限", fontsize=9)
    fig.tight_layout(); save(fig, f"a{NO}_share_by_length.png", SRC + "。値は数え足し。濃い棒が4個以上。48個の9個以上は図の外")

    # 図2：個数を決めるか決めないか
    fig, ax = plt.subplots(figsize=(8, 4.3)); p = np.arange(3)
    A = [ex[n]["four_or_more_pct"] for n in SIZES]; B = [free[n]["four_or_more_pct"] for n in SIZES]
    ax.bar(p - 0.2, A, 0.38, color=ORANGE, label="3色を同じ個数ずつ使う（主な場）"); ax.bar(p + 0.2, [b[0] for b in B], 0.38, color=GRAY, label="1個ずつ、3色から同じ割合で選ぶ")
    ax.errorbar(p + 0.2, [b[0] for b in B], [[b[0] - b[1] for b in B], [b[2] - b[0] for b in B]], fmt="none", ecolor=INK, capsize=3)
    for k in range(3): ax.text(k - 0.2, A[k] + 1.5, f"{round_half_up(A[k], 1)}%", ha="center"); ax.text(k + 0.2, B[k][0] + 1.5, f"{round_half_up(B[k][0], 1)}%", ha="center")
    ax.set_xticks(p); ax.set_xticklabels([f"{n}個の輪" for n in SIZES]); ax.set_ylim(0, 90); ax.set_ylabel("同じ色が4個以上続く輪（%）"); ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("個数を決めずに選ぶと、12個の輪では約4倍になる"); save(fig, f"a{NO}_fixed_or_free.png", SRC + f"。灰色は{TIMES:,}本ずつ、線は平均±1.96×標準誤差")

    # 図3：平均と同じ向きの輪の例
    fig, axs = plt.subplots(1, 3, figsize=(11, 4))
    for ax, n, s in zip(axs, SIZES, (0.2, 0.12, 0.062)):
        x = random_rows(rng(n, 0), 50, even(n)); q = longest_run(x); k = int(np.argmax(q == int(round_half_up(ex[n]["mean"], 0)))); L = q[k]
        z = np.concatenate([x[k], x[k]]); at = next(i for i in range(n) if (z[i:i + L] == z[i]).all()); draw_ring(ax, x[k], f"{n}個：いちばん長い続きは{L}個", s, tuple((at + i) % n for i in range(L)))
    save(fig, f"a{NO}_examples.png", SRC + "。いちばん長い続きが平均に近い輪を、引いた順に見て初めの1本を選んだ。場所0が真上、右回り。縁の太い玉がその続き", y=0.05)
    print(same, json.dumps([ex, all12, draws, join, colours, free], ensure_ascii=False))


if __name__ == "__main__":
    main()
