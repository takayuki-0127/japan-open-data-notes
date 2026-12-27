"""3915 同じ色の隣がなくなるまでの入れかえの回数：どの2個でもよい時と、となりどうしだけの時"""
import csv, itertools, json
from common import *

NO = 3915
SRC = f"作成者が置いた架空のデータ（記事{NO}、乱数の種 {NO}）"
r4 = lambda v: round_half_up(v, 4)
band = lambda x, m=1: [r4(v * m) for v in mean_band(x)]
rng = lambda *a: np.random.default_rng([NO, *a])
even = lambda n, c=3: (n // c,) * c


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def fewest(near):
    """12個の全部の並び：同じ色の隣がない並びから入れかえを1回ずつ広げた、最少の回数"""
    a = all_rows(); w = 3 ** np.arange(11, -1, -1); at = np.full(3 ** 12, -1); at[a @ w] = np.arange(len(a))
    d = np.full(len(a), -1); now = np.flatnonzero(same_next(a) == 0); d[now] = 0; k = 0
    pairs = [(i, (i + 1) % 12) for i in range(12)] if near else list(itertools.combinations(range(12), 2))
    while len(now):
        k += 1; new = []
        for i, j in pairs:
            y = a[now].copy(); y[:, [i, j]] = y[:, [j, i]]; new.append(at[y @ w])
        new = np.unique(np.concatenate(new)); now = new[d[new] < 0]; d[now] = k
    return a, d, at, w


def repair(x, r, near, one=False, cap=2000):
    """1か所ずつ直す人：同じ色の隣を1か所でたらめに選び、その2個のどちらかを動かす入れかえのうち、同じ色の隣がいちばん少なくなるものを選ぶ（同点は同じ割合）"""
    x = x.copy(); T, n = x.shape; k = np.zeros(T, int); live = np.flatnonzero(same_next(x) > 0)
    while len(live) and k.max() < cap:
        y = x[live]; m = len(live); t = np.arange(m); bad = y == np.roll(y, 1, 1)
        i = np.argmax(np.where(bad, r.random(bad.shape), -1), 1); h = (i - 1) % n; best = np.full(m, 9999.); pick = np.zeros((m, 2), int)
        C = [(i, (i + 1) % n), (h, (h - 1) % n)] if near else [(q, np.full(m, j)) for j in range(n) for q in ((i,) if one else (i, h))]
        for q, j in C:
            s = same_next(swap(y, q, j)) + r.random(m) * .5 + (y[t, q] == y[t, j]) * 1000; u = s < best; best[u] = s[u]; pick[u, 0] = q[u]; pick[u, 1] = j[u]
        x[live] = swap(y, pick[:, 0], pick[:, 1]); k[live] += 1; live = live[same_next(x[live]) > 0]
    assert not len(live)
    return k


def repair_whole(x, r, cap=2000):
    """輪の全部を見て直す人（となりどうしだけ）：n か所の入れかえを全部試し、同じ色の隣がいちばん少なくなるものを選ぶ（同点は同じ割合）"""
    x = x.copy(); T, n = x.shape; k = np.zeros(T, int); live = np.flatnonzero(same_next(x) > 0)
    while len(live) and k.max() < cap:
        y = x[live]; m = len(live); t = np.arange(m); s = np.zeros((m, n))
        for i in range(n):
            q, j = np.full(m, i), np.full(m, (i + 1) % n); s[:, i] = same_next(swap(y, q, j)) + r.random(m) * .5 + (y[:, i] == y[:, (i + 1) % n]) * 1000
        i = s.argmin(1); x[live] = swap(y, i, (i + 1) % n); k[live] += 1; live = live[same_next(x[live]) > 0]
    assert not len(live)
    return k


def walk_check(a, d, near, rows):
    """別の書き方の確かめ：1本ずつ文字列で、入れかえを1回ずつ広げて最少の回数を探す"""
    ok = 0
    for t in rows:
        s = "".join(NAMES[c] for c in a[t]); seen = {s}; now = [s]; k = 0
        while not any(all(z[i] != z[i - 1] for i in range(12)) for z in now):
            new = set()
            for z in now:
                for i, j in ([(i, (i + 1) % 12) for i in range(12)] if near else itertools.combinations(range(12), 2)):
                    if z[i] != z[j]:
                        l = list(z); l[i], l[j] = l[j], l[i]; new.add("".join(l))
            now = list(new - seen); seen |= new; k += 1
        ok += k == d[t]
    return ok


def tail(k):
    top = np.sort(k)[::-1]; c = len(k) // 10
    return {"middle": int(q_inv(k, .5)), "p90": int(q_inv(k, .9)), "max": int(k.max()), "slow_tenth_mean": r4(top[:c].mean()), "slow_tenth_share_pct": r4(top[:c].sum() / k.sum() * 100), "zero_pct": r4((k == 0).mean() * 100)}


def main():
    got = rounded(field_check()); same = got == FIELD_EXPECTED
    best, tab = {}, {}
    for nm, near in (("any", False), ("near", True)):
        a, d, at, w = fewest(near); tab[nm] = d; rows = rng(12, 99).choice(np.flatnonzero(d <= (2 if not near else 4)), 60, replace=False)
        best[nm] = {"mean": r4(d.mean()), "max": int(d.max()), "share_pct": {str(k): r4(v / len(d) * 100) for k, v in enumerate(np.bincount(d))}, "walk_check": f"{walk_check(a, d, near, rows)}／60本で一致"}
    draws, keep = {}, {}
    for n, T in ((12, 20000), (24, 10000), (48, 2000)):
        draws[n] = []
        for s in range(6 if n < 48 else 1):
            r = rng(n, s); x = random_rows(r, T, even(n)); u = repair(x, r, False); v = repair(x, r, True); e = v - u
            draws[n].append({"times": T, "any": band(u), "near": band(v), "ratio": r4(v.mean() / u.mean()), "difference": band(e), "any_tail": tail(u), "near_tail": tail(v), "near_fewer_pct": r4((v < u).mean() * 100), "same_pct": r4((v == u).mean() * 100)})
            if s == 0:
                keep[n] = (u, v)
                if n == 12:
                    z = at[x @ w]; reach = {"any_at_fewest_pct": r4((u == tab["any"][z]).mean() * 100), "near_at_fewest_pct": r4((v == tab["near"][z]).mean() * 100), "never_below": bool((u >= tab["any"][z]).all() and (v >= tab["near"][z]).all())}
    one, four, whole = {}, {}, {}
    for n in (12, 24):
        r = rng(n, 90); x = random_rows(r, 5000, even(n)); one[n] = band(repair(x, r, False, True))
        r = rng(n, 91); x = random_rows(r, 5000, even(n, 4)); u = repair(x, r, False); v = repair(x, r, True); four[n] = {"any": band(u), "near": band(v), "ratio": r4(v.mean() / u.mean())}
        r = rng(n, 93); x = random_rows(r, 5000, even(n)); v = repair_whole(x, r); u = repair(x, r, True); whole[n] = {"near_whole": band(v), "near_one_place": band(u), "max": int(v.max())}
    r = rng(24, 92); x = random_rows(r, 1000, even(24)); u = np.min([repair(x, r, False) for _ in range(20)], 0); v = np.stack([repair(x, r, True) for _ in range(60)])
    again = {"rings": 1000, "any_20_times": band(u), "near_60_times": band(v.min(0)), "near_20_times": band(v[:20].min(0)), "ratio": r4(v.min(0).mean() / u.mean())}
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": same}, "fewest_12": best, "draws": draws, "reach_12": reach, "one_side_only": one, "four_colours": four,
               "whole_ring": whole, "retry_24": again}, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "swaps_by_size.csv", ["玉の数", "回", "輪の数", "どの2個でも（平均）", "どの2個でもの幅の下", "どの2個でもの幅の上", "となりだけ（平均）", "となりだけの幅の下", "となりだけの幅の上", "何倍か"],
              [[n, "主" if k == 0 else f"作り直し{k}", d["times"], *d["any"], *d["near"], d["ratio"]] for n in draws for k, d in enumerate(draws[n])])
    write_csv(DATA / "swaps_histogram.csv", ["玉の数", "入れかえ（回）", "どの2個でも（輪の数）", "となりだけ（輪の数）"],
              [[n, k, int((u == k).sum()), int((v == k).sum())] for n, (u, v) in keep.items() if n < 48 for k in range(max(u.max(), v.max()) + 1)])

    # 図1：平均の回数
    A = [draws[n][0]["any"] for n in (12, 24)]; B = [draws[n][0]["near"] for n in (12, 24)]
    fig, ax = plt.subplots(figsize=(8, 4.6)); p = np.arange(2)
    for v, d, c, l in ((A, -0.2, GREEN, "どの2個でも入れかえてよい"), (B, 0.2, LIGHT, "となりどうしだけ")):
        ax.bar(p + d, [b[0] for b in v], 0.38, color=c, label=l, yerr=[[b[0] - b[1] for b in v], [b[2] - b[0] for b in v]], ecolor=INK, capsize=3)
        for q, b in zip(p + d, v): ax.text(q, b[2] + 0.35, f"{round_half_up(b[0], 2):.2f}回", ha="center")
    z = [(-0.2, best["any"]["mean"]), (0.2, best["near"]["mean"]), (0.8, again["any_20_times"][0]), (1.2, again["near_60_times"][0])]
    ax.plot([q for q, _ in z], [v for _, v in z], "o", color=GRAY, mec=INK, ms=7, label="12個：本当の最少。24個：同じ輪をやり直した中の最少", ls="none")
    ax.set_xticks(p); ax.set_xticklabels(["12個の輪", "24個の輪"]); ax.set_ylabel("同じ色の隣がなくなるまでの入れかえ（回）"); ax.set_ylim(0, 13); ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("24個の「となりだけ」も、60回やり直した中の最少なら7回ほど"); save(fig, f"a{NO}_mean_swaps.png", SRC + "。棒は1か所ずつ直す人の平均、線は平均±1.96×標準誤差")

    # 図2：24個の回数の分かれ方
    u, v = keep[24]; m = 40; fig, axs = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    for ax, k, c, l in ((axs[0], u, GREEN, "どの2個でも"), (axs[1], v, LIGHT, "となりどうしだけ")):
        h = np.bincount(np.minimum(k, m), minlength=m + 1) / len(k) * 100; ax.bar(range(m + 1), h, color=c, label=l); ax.axvline(k.mean(), color=INK, ls=":", lw=1.3)
        ax.text(k.mean() + 0.5, h.max() * 0.9, f"平均{round_half_up(k.mean(), 2):.2f}回", fontsize=10); ax.legend(frameon=False, loc="center right"); ax.set_ylabel("輪の割合（%）"); ax.set_ylim(0, h.max() * 1.1)
    axs[1].set_xlabel("同じ色の隣がなくなるまでの入れかえ（回。40は40回以上）"); axs[0].set_title("24個の輪：となりだけは、遅い側に長く伸びる"); fig.tight_layout()
    save(fig, f"a{NO}_spread_24.png", SRC + "。1か所ずつ直す人、10,000本")

    # 図3：12個の輪を直す1例
    a, d1 = all_rows(), tab["any"]; d2 = tab["near"]; r = rng(12, 0); x = random_rows(r, 200); z = at[x @ w]; k = int(np.argmax((d1[z] == 2) & (d2[z] == 3)))

    def path(row, near, d):
        out = [(row, ())]
        while d[at[row @ w]]:
            for i, j in ([(i, (i + 1) % 12) for i in range(12)] if near else itertools.combinations(range(12), 2)):
                y = row.copy(); y[i], y[j] = y[j], y[i]
                if d[at[y @ w]] == d[at[row @ w]] - 1: break
            out[-1] = (row, (i, j)); row = y; out.append((row, ()))
        return out
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.8))
    for ax in axs.ravel(): ax.axis("off")
    for line, near, d in ((0, False, d1), (1, True, d2)):
        P = path(x[k].astype(np.int8), near, d)
        for q, (row, mk) in enumerate(P): draw_ring(axs[line, q], row, ("始め" if q == 0 else f"{q}回のあと") + f"：同じ色の隣{int(same_next(row[None])[0])}か所", 0.2, mk)
    fig.subplots_adjust(hspace=0.45); fig.text(0.5, 0.955, "どの2個でもよいなら、最少2回", ha="center", fontsize=13); fig.text(0.5, 0.485, "となりどうしだけなら、最少3回", ha="center", fontsize=13)
    save(fig, f"a{NO}_example.png", SRC + "。最少が2回と3回になる輪を、引いた順に見て初めの1本を選んだ。場所0が真上、右回り。縁の太い2個を次に入れかえる", y=0.07)
    print(same, json.dumps([best, draws, reach, one, four, whole, again], ensure_ascii=False))


if __name__ == "__main__":
    main()
