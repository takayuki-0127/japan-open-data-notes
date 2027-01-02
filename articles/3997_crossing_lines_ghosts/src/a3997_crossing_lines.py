"""3997 2人が書いた声の向きの線が交わる所を鳥の居場所と読むと、居場所は何か所に出るか（鳥の声の聞き分け）"""
import csv, json
from common import *
NO = 3997
SRC = "出典：作成者が置いた架空の林（乱数の種 3997。記事3997）"
NS = (3, 5, 10)
r4 = lambda v: round_half_up(v, 4)
pct = lambda v: r4(100 * float(v))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def ms(x):
    """1回を1つの単位にした平均と、平均±1.96×標準誤差"""
    x = np.asarray(x, float); h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return [r4(x.mean()), r4(x.mean() - h), r4(x.mean() + h)]


def cross(rng, R, n, sep=100., area=200., err=0., cut=200., tw=None, T=300., detail=False):
    """R 回、n 羽ずつ置き、2人の線が円の中で交わる所を全部の組（鳥×鳥）で調べる。返り値は、交わる所の数と、そのうち同じ鳥の線どうしの数。
    2人は (−sep÷2, 0) と (sep÷2, 0)。引く順は、距離・向き・（ずれ2人分）・（時刻）"""
    d, a = places(rng, R, n, area); x, y = d * np.cos(np.radians(a)), d * np.sin(np.radians(a))
    A = np.arctan2(y, x + sep / 2) + np.radians(err) * rng.standard_normal((R, n))
    B = np.arctan2(y, x - sep / 2) + np.radians(err) * rng.standard_normal((R, n))
    A, B = A[:, :, None], B[:, None, :]; den = np.sin(B - A)
    with np.errstate(divide="ignore", invalid="ignore"):
        ra, rb = sep * np.sin(B) / den, sep * np.sin(A) / den
    X, Y = -sep / 2 + ra * np.cos(A), ra * np.sin(A)
    ok = (ra > 0) & (rb > 0) & (np.hypot(X, Y) <= cut * (1 + 1e-9))
    if tw is not None:                                       # 時刻の差が tw 秒以内の線だけを組にする
        s = T * rng.random((R, n)); ok &= np.abs(s[:, :, None] - s[:, None, :]) <= tw
    if detail: return ok, X, Y, x, y
    return ok.sum((1, 2)), np.einsum("rii->ri", ok).sum(1)


def sides(rng, M, sep=100., R=200.):
    """2羽の組を、2人を結ぶ線の同じ側・反対側に分け、違う鳥の線どうしが円の中で交わる割合と、1組に何か所できるかを数える"""
    d, a = places(rng, M, 2, R); x, y = d * np.cos(np.radians(a)), d * np.sin(np.radians(a)); s = y[:, 0] * y[:, 1] > 0

    def meet(i, j):
        """1人目が鳥 i を、2人目が鳥 j を指した線"""
        A, B = np.arctan2(y[:, i], x[:, i] + sep / 2), np.arctan2(y[:, j], x[:, j] - sep / 2)
        den = np.sin(B - A); ra, rb = sep * np.sin(B) / den, sep * np.sin(A) / den
        return (ra > 0) & (rb > 0) & (np.hypot(-sep / 2 + ra * np.cos(A), ra * np.sin(A)) <= R)
    p, q = meet(0, 1), meet(1, 0); two = p.astype(int) + q
    return {"same_side_pct": pct(p[s].mean()), "other_side_pct": pct(p[~s].mean()), "same_side_pairs": int(s.sum()), "other_side_pairs": int((~s).sum()),
            "same_side_extra_0_1_2": np.bincount(two[s], minlength=3).tolist(), "other_side_extra_0_1_2": np.bincount(two[~s], minlength=3).tolist()}


def third(rng, R, n, where, limits, err=0.):
    """3人目の線も使う。2人の線が交わる所のうち、3人目のどれかの線から limits m 以内のものだけを残す。
    返り値は、limits ごとの [残った数, 残った同じ鳥の線の交わり]（回ごと）"""
    out = [[] for _ in limits]
    for i in range(0, R, 1000):
        ok, X, Y, x, y = cross(rng, min(1000, R - i), n, err=err, detail=True)
        C = np.arctan2(y - where[1], x - where[0]) + np.radians(err) * rng.standard_normal(x.shape)
        near = np.full(X.shape, np.inf); own = np.eye(n, dtype=bool)
        with np.errstate(invalid="ignore"):
            for k in range(n):
                c, s = np.cos(C[:, k])[:, None, None], np.sin(C[:, k])[:, None, None]; u, v = X - where[0], Y - where[1]
                along, off = u * c + v * s, np.abs(v * c - u * s)
                near = np.fmin(near, np.where(along > 0, off, np.hypot(u, v)))
        for j, l in enumerate(limits):
            keep = ok & (near <= l + 1e-6); out[j].append((keep.sum((1, 2)), (keep & own).sum((1, 2))))
    return [np.concatenate([p[0] for p in o]) for o in out], [np.concatenate([p[1] for p in o]) for o in out]


def one_by_one(rng, R, n):
    """別の作り：1組ずつ、線を式 a＋s×b の形で書いて連立の式を解く"""
    tot = []
    for _ in range(R):
        P = []
        while len(P) < n:                                    # 四角の中に置き、円の外は捨てる
            p = (rng.random(2) * 2 - 1) * 200
            if p @ p <= 40000: P.append(p)
        k = 0
        for i, p in enumerate(P):
            for q in P:
                a, b = p - (-50, 0), q - (50, 0); m = -a[0] * b[1] + b[0] * a[1]
                if abs(m) < 1e-12: continue
                s, t = (-100 * b[1]) / m, (-100 * a[1]) / m
                if s > 0 and t > 0:
                    z = np.array([-50, 0]) + s * a; k += z @ z <= 40000 * (1 + 1e-9)
        tot.append(k)
    return ms(tot)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", out["field_check"]["all_equal"])
    # 主な値（種＝記事の番号）と、作り直し5通り（種＝番号×10＋1〜5）
    r = np.random.default_rng(NO); out["main"] = {}; keep = {}
    for n in NS:
        x, o = cross(r, 40000, n); keep[n] = x
        q = np.quantile(x, (.1, .5, .9), method="inverted_cdf")
        out["main"][n] = {"spots": ms(x), "own": r4(o.mean()), "extra": r4((x - o).mean()), "times": r4(x.mean() / n), "p10_50_90": [int(v) for v in q], "min_max": [int(x.min()), int(x.max())], "just_n_pct": pct((x == n).mean())}
    rem = [[r4(cross(rr, 40000, n)[0].mean()) for n in NS] for k in range(1, 6) for rr in [np.random.default_rng(NO * 10 + k)]]
    out["remake"] = {"runs": rem, "range": {n: [min(v[j] for v in rem), max(v[j] for v in rem)] for j, n in enumerate(NS)}}
    # 余分が1つできる割合（100万組）と、組の数から出す式
    r = np.random.default_rng(NO * 10 + 6); x, o = cross(r, 1000000, 2); e = (x - o) / 2; g = float(e.mean())
    out["ghost_share"] = {"pct": pct(g), "half_width": pct(1.96 * e.std() / 1000), **sides(r, 1000000)}
    line = lambda n, share=1.: n + n * (n - 1) * g * share
    out["formula"] = {n: r4(line(n)) for n in (1, 2, 3, 5, 7, 10, 15, 20)}
    # 決まりを1つ変える（2万回ずつ）
    S = [("主な場と同じ置き方で引き直し", {}), ("2人の間50m", dict(sep=50.)), ("2人の間200m", dict(sep=200.)), ("2人の間300m", dict(sep=300.)), ("鳥は半径100mの中", dict(area=100., cut=100.)), ("鳥は半径400mの中", dict(area=400., cut=400.)), ("遠さの線を引かない（2kmまで）", dict(cut=2000.)),
         ("向きの読みが5度ずれる", dict(err=5.)), ("向きの読みが10度ずれる", dict(err=10.)), ("時刻の差が2秒以内", dict(tw=2.)), ("時刻の差が10秒以内", dict(tw=10.)), ("時刻の差が30秒以内", dict(tw=30.))]
    out["settings"] = {}
    for name, kw in S[1:] + S[:1]:
        v = [cross(r, 20000, n, **kw) for n in NS]; out["settings"][name] = {n: {"spots": r4(x.mean()), "own": r4(o.mean())} for n, (x, o) in zip(NS, v)}
        if "tw" in kw:
            p = 1 - (1 - kw["tw"] / 300) ** 2
            for n in NS: out["settings"][name][n]["formula"] = r4(line(n, p))
    # 3人目の線も使う（種＝番号×10＋7、2万回）
    r = np.random.default_rng(NO * 10 + 7); L = (2, 5, 10, 20); out["third"] = {}
    for name, where, err in (("三角の頂点に立つ", (0., 50 * 3 ** .5), 0.), ("2人と一直線に立つ", (150., 0.), 0.), ("三角の頂点に立つ・向きが5度ずれる", (0., 50 * 3 ** .5), 5.)):
        out["third"][name] = {}
        for n in NS:
            a, b = third(r, 20000, n, where, L, err); out["third"][name][n] = {f"{l}m": {"spots": r4(x.mean()), "own": r4(y.mean())} for l, x, y in zip(L, a, b)}
    # 別の作りとの照らし合わせ（種＝番号×10＋8）
    r = np.random.default_rng(NO * 10 + 8); out["other_way"] = {n: one_by_one(r, 2000, n) for n in NS}

    json.dump(out, open(RES / "a3997_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "spots.csv", ["birds", "spots_mean", "mean_low", "mean_high", "formula", "own", "extra", "times", "p10", "p50", "p90"], [(n, *v["spots"], out["formula"][n], v["own"], v["extra"], v["times"], *v["p10_50_90"]) for n, v in out["main"].items()])
    write(RES / "settings.csv", ["setting", "birds", "spots_mean", "own_mean"], [(s, n, w["spots"], w["own"]) for s, v in out["settings"].items() for n, w in v.items()] + [(f"3人目が{s}・{l}以内", n, w["spots"], w["own"]) for s, v in out["third"].items() for n, z in v.items() for l, w in z.items()])

    # 図1：1回の地図。5羽で、数が平均にいちばん近い（11か所の）始めの回
    ok, X, Y, x, y = cross(np.random.default_rng(NO * 10 + 9), 200, 5, detail=True); near = round(out["main"][5]["spots"][0])
    pick = [i for i in np.flatnonzero(ok.sum((1, 2)) == near)][0]; out["map"] = {"run": int(pick) + 1, "spots": int(ok[pick].sum())}
    json.dump(out, open(RES / "a3997_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rows = [("本当の居場所" if i == j else "余分", i + 1, j + 1, r4(X[pick, i, j]), r4(Y[pick, i, j])) for i in range(5) for j in range(5) if ok[pick, i, j]]
    write(DATA / "map_one_run.csv", ["kind", "bird_of_person1", "bird_of_person2", "x_m", "y_m"], rows)
    fig, ax = plt.subplots(figsize=(7.4, 7.2)); z = np.linspace(0, 2 * np.pi, 400); ax.plot(200 * np.cos(z), 200 * np.sin(z), color=GRAY, lw=1)
    for px in (-50, 50):
        for i in range(5):
            u = np.array([x[pick, i] - px, y[pick, i]]); u = u / np.hypot(*u); far = -px * u[0] + np.sqrt((px * u[0]) ** 2 - px * px + 200 ** 2)
            ax.plot([px, px + far * u[0]], [0, far * u[1]], color=LIGHT, lw=1.1, zorder=1)
    g_ = np.array([q[3:] for q in rows if q[0] == "余分"]); t_ = np.array([q[3:] for q in rows if q[0] != "余分"])
    ax.scatter(*t_.T, s=95, color=BLUE, zorder=4, label=f"本当の居場所（{len(t_)}か所）"); ax.scatter(*g_.T, s=70, marker="X", color=BROWN, zorder=4, label=f"余分の居場所（{len(g_)}か所）")
    ax.scatter([-50, 50], [0, 0], s=90, marker="^", color=INK, zorder=5, label="聞く2人（100m離れる）"); ax.set_aspect("equal"); ax.set_xlim(-212, 212); ax.set_ylim(-212, 212); ax.set_xlabel("東西の位置（m）"); ax.set_ylabel("南北の位置（m）")
    ax.set_title("5羽の林で、2人の線が交わる所\n（交わる所が平均に近い11か所だった始めの回）"); fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.53, -.005), fontsize=10); fig.subplots_adjust(bottom=.13)
    save(fig, "a3997_map.png", SRC.replace("3997。", "39979。"))

    # 図2：羽数ごとの積み上げ
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); X_ = np.arange(3); v = [out["main"][n] for n in NS]
    ax.bar(X_, NS, .5, color=BLUE, label="本当の居場所"); ax.bar(X_, [w["extra"] for w in v], .5, bottom=NS, color=BROWN, label="余分の居場所")
    for i, (n, w) in enumerate(zip(NS, v)):
        ax.plot([i - .33, i + .33], [out["formula"][n]] * 2, ls=":", color=INK, lw=1.6, label="式の値" if i == 0 else None); ax.text(i, w["spots"][0] + 1, f"{round_half_up(w['spots'][0], 1)}か所（{round_half_up(w['times'], 1)}倍）", ha="center")
    ax.set_xticks(X_); ax.set_xticklabels([f"{n}羽" for n in NS]); ax.set_ylim(0, 43); ax.set_ylabel("線が交わる所（か所、4万回の平均）"); ax.set_title("羽数が増えると、余分は「羽数×（羽数−1）」で増える"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a3997_spots.png", SRC)

    # 図3：10羽で、余分を減らす手がかり
    T3 = out["third"]["三角の頂点に立つ"][10]; T5 = out["third"]["三角の頂点に立つ・向きが5度ずれる"][10]; Q = out["settings"]
    bars = [("線だけ", out["main"][10]["spots"][0], 10.), ("時刻の差が30秒以内", *Q["時刻の差が30秒以内"][10].values()), ("時刻の差が10秒以内", *Q["時刻の差が10秒以内"][10].values()), ("時刻の差が2秒以内", *Q["時刻の差が2秒以内"][10].values()), ("3人目の線から20m以内", *T3["20m"].values()), ("3人目の線から5m以内", *T3["5m"].values()), ("向きが5度ずれる・線だけ", *Q["向きの読みが5度ずれる"][10].values()), ("向きが5度ずれる・3人目から20m以内", *T5["20m"].values()), ("向きが5度ずれる・3人目から5m以内", *T5["5m"].values())]
    fig, ax = plt.subplots(figsize=(9.4, 5.2)); Y_ = np.arange(len(bars))[::-1]
    ax.barh(Y_, [b[2] for b in bars], .62, color=BLUE, label="本当の鳥の線の交わり"); ax.barh(Y_, [b[1] - b[2] for b in bars], .62, left=[b[2] for b in bars], color=BROWN, label="余分の居場所")
    for y_, b in zip(Y_, bars): ax.text(b[1] + .5, y_, f"{round_half_up(b[1], 1)}か所", va="center", fontsize=10)
    ax.axvline(10, color=INK, ls=":", lw=1.3); ax.text(10.2, len(bars) - .42, "本当は10羽", fontsize=9.5, va="bottom"); ax.set_yticks(Y_); ax.set_yticklabels([b[0] for b in bars]); ax.set_xlim(0, 43); ax.set_ylim(-.6, len(bars) + .1); ax.set_xlabel("線が交わる所（か所、平均）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("10羽の林で、交わる所をしぼる手がかり", pad=12)
    save(fig, "a3997_clues.png", "出典：作成者が置いた架空の林（乱数の種 3997・39976・39977。記事3997）")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=0).replace("\n", " "))


if __name__ == "__main__":
    main()
