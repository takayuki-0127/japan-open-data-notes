"""3998 重なった歌のうちはっきり大きい声だけ聞き取れるとき、聞き取れた歌の何%が遠い鳥のものか（鳥の声の聞き分け）"""
import csv, json
from common import *
NO = 3998
SRC = "出典：作成者が置いた架空の林（乱数の種 3998。記事3998）"
NS = (5, 10, 20)
FAR = HEAR * np.sqrt(.5)                                     # 遠い半分の広さの始まり（約70.7m）
r4 = lambda v: round_half_up(v, 4)
pct = lambda a, b: r4(100 * float(a) / float(b))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def ratio(a, b):
    """合わせた割合（a の合計÷b の合計）と、朝を単位にした幅。%"""
    a, b = 100. * np.asarray(a, float), np.asarray(b, float); q = a.sum() / b.sum()
    h = 1.96 * np.std(a - q * b, ddof=1) / b.mean() / np.sqrt(len(a)); return [r4(q), r4(q - h), r4(q + h)]


def ms(x):
    x = np.asarray(x, float); h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)); return [r4(x.mean()), r4(x.mean() - h), r4(x.mean() + h)]


def hear(rng, R, n, q=3., spread=0., T=600., song=2., near=3., drop=20., total=False):
    """R 回の朝。歌ごとに、重なったどの相手より q デシベル以上大きければ聞き取れる。引く順は、歌・居場所・（声のばらつき）。
    total=True なら、重なった相手の声を強さで足した大きさと比べる。返り値は朝ごとの数"""
    d, w, t = mornings(rng, R, n, T, song=song); dist, _ = places(rng, R, n, HEAR)
    lv = -drop * np.log10(np.maximum(dist, near) / 50.) + (spread * rng.standard_normal((R, n)) if spread else 0)
    x = line_up(d, t, T, song); L = lv[d, w]; N = len(x); top = np.full(N, -np.inf); power = np.zeros(N); k = 1
    while True:                                              # k 個あとの歌とも重なる限り、相手の大きさを比べる
        j = np.flatnonzero(x[k:] - x[:-k] < song)
        if not len(j): break
        top[j] = np.maximum(top[j], L[j + k]); top[j + k] = np.maximum(top[j + k], L[j]); power[j] += 10 ** (L[j + k] / 10); power[j + k] += 10 ** (L[j] / 10); k += 1
    lim = 10 * np.log10(np.maximum(power, 1e-300)) if total else top
    inside = (t >= 0) & (t < T); ok = inside & (L >= lim + q); far = dist[d, w] > FAR; alone = np.isinf(top)
    b = lambda m: np.bincount(d[m], minlength=R)
    got = np.zeros((R, n), bool); got[d[ok], w[ok]] = True; isfar = dist > FAR
    return {"ok": b(ok), "ok_far": b(ok & far), "all": b(inside), "all_far": b(inside & far), "ok_alone": b(ok & alone), "ok_far_alone": b(ok & far & alone),
            "birds_near": (~isfar).sum(1), "birds_far": isfar.sum(1), "got_near": (got & ~isfar).sum(1), "got_far": (got & isfar).sum(1)}


share = lambda v: pct(v["ok_far"].sum(), v["ok"].sum())


def one_by_one(rng, R, n):
    """別の作り：1羽ずつ歌を作り、1曲ずつ全部の歌と比べる（10分、3デシベル）"""
    a = np.zeros(R); b = np.zeros(R)
    for i in range(R):
        S = []; D = []
        for _ in range(n):
            while True:                                      # 四角の中に置き、円の外は捨てる
                p = (rng.random(2) * 2 - 1) * 100
                if p @ p <= 1e4: break
            D.append(max(3., float(np.hypot(*p)))); t = -200.; s = []
            while t < 602.:
                t += rng.exponential(18.); s.append(t); t += 2.
            S.append(np.array(s))
        for j in range(n):
            for t in S[j]:
                if 0 <= t < 600:
                    heard = all(20 * np.log10(D[k] / D[j]) >= 3. for k in range(n) if k != j and (np.abs(S[k] - t) < 2).any())
                    b[i] += heard; a[i] += heard and D[j] > FAR
    return ratio(a, b)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", out["field_check"]["all_equal"])
    r = np.random.default_rng(NO); out["main"] = {}; keep = {}
    for n in NS:
        v = keep[n] = hear(r, 6000, n); s = {k: float(x.sum()) for k, x in v.items()}; u = v["ok"] > 0
        out["main"][n] = {"far_pct": ratio(v["ok_far"], v["ok"]), "far_pct_mean_of_mornings": r4(100 * (v["ok_far"][u] / v["ok"][u]).mean()), "far_pct_p10_50_90": [r4(x) for x in np.quantile(100 * v["ok_far"][u] / v["ok"][u], (.1, .5, .9), method="inverted_cdf")], "mornings_with_song": int(u.sum()),
                          "sung_far_pct": pct(s["all_far"], s["all"]), "heard_pct": pct(s["ok"], s["all"]), "near_heard_pct": pct(s["ok"] - s["ok_far"], s["all"] - s["all_far"]), "far_heard_pct": pct(s["ok_far"], s["all_far"]), "alone_formula_pct": r4(100 * alone_formula(n)),
                          "songs_heard": r4(s["ok"] / 6000), "songs_heard_far": r4(s["ok_far"] / 6000), "overlapped_heard": int(s["ok"] - s["ok_alone"]), "overlapped_heard_far": int(s["ok_far"] - s["ok_far_alone"]), "alone_only_far_pct": pct(s["ok_far_alone"], s["ok_alone"]),
                          "birds_near": r4(s["birds_near"] / 6000), "birds_far": r4(s["birds_far"] / 6000), "got_near": ms(v["got_near"]), "got_far": ms(v["got_far"]), "missed_far": ms(v["birds_far"] - v["got_far"])}
    rem = [[share(hear(rr, 6000, n)) for n in NS] for k in range(1, 6) for rr in [np.random.default_rng(NO * 10 + k)]]
    out["remake"] = {"runs": rem, "range": {n: [min(v[j] for v in rem), max(v[j] for v in rem)] for j, n in enumerate(NS)}}
    # 決まりを1つ変える（種＝番号×10＋6、2,500朝）
    r = np.random.default_rng(NO * 10 + 6); out["settings"] = {}
    for name, kw in {"少しでも大きければ聞き取れる": dict(q=0.), "6デシベル以上大きい声だけ": dict(q=6.), "10デシベル以上大きい声だけ": dict(q=10.), "鳥ごとに声が4デシベルばらつく": dict(spread=4.), "鳥ごとに声が8デシベルばらつく": dict(spread=8.), "歌1秒": dict(song=1.), "歌3秒": dict(song=3.), "近い鳥の線1m": dict(near=1.), "近い鳥の線10m": dict(near=10.), "距離2倍で約9デシベル下がる": dict(drop=30.), "相手の声を合わせた大きさと比べる": dict(total=True)}.items():
        out["settings"][name] = {n: share(hear(r, 2500, n, **kw)) for n in NS}
    # 聞く長さを延ばす（種＝番号×10＋7）：聞き取れた歌だけから鳥を数える
    r = np.random.default_rng(NO * 10 + 7); out["longer"] = {}
    for m, R in ((5, 2000), (10, 2000), (20, 2000), (60, 800)):
        out["longer"][m] = {}
        for n in NS:
            v = hear(r, R, n, T=m * 60.); out["longer"][m][n] = {"mornings": R, "far_pct": share(v), "birds_near": r4(v["birds_near"].mean()), "birds_far": r4(v["birds_far"].mean()), "got_near": r4(v["got_near"].mean()), "got_far": r4(v["got_far"].mean()), "near_got_pct": pct(v["got_near"].sum(), v["birds_near"].sum()), "far_got_pct": pct(v["got_far"].sum(), v["birds_far"].sum())}
    r = np.random.default_rng(NO * 10 + 8); out["other_way"] = {n: one_by_one(r, m, n) for n, m in ((5, 1500), (10, 800), (20, 400))}

    json.dump(out, open(RES / "a3998_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "far_share.csv", ["setting", "birds5_pct", "birds10_pct", "birds20_pct"], [("主な場（3デシベル・歌2秒）", *[out["main"][n]["far_pct"][0] for n in NS])] + [(k, *v.values()) for k, v in out["settings"].items()])
    write(RES / "birds_heard.csv", ["minutes", "birds", "mornings", "near_birds", "far_birds", "near_heard", "far_heard", "near_heard_pct", "far_heard_pct"], [(m, n, w["mornings"], w["birds_near"], w["birds_far"], w["got_near"], w["got_far"], w["near_got_pct"], w["far_got_pct"]) for m, v in out["longer"].items() for n, w in v.items()])
    write(DATA / "mornings.csv", ["birds", "morning", "songs", "songs_heard", "songs_heard_far", "far_birds", "far_birds_heard"], [(n, i + 1, *[int(keep[n][k][i]) for k in ("all", "ok", "ok_far", "birds_far", "got_far")]) for n in NS for i in range(1000)])

    # 図1：聞き取れた歌の内わけ
    M = out["main"]; X = np.arange(3); far = [M[n]["far_pct"][0] for n in NS]
    fig, ax = plt.subplots(figsize=(8, 4.8)); ax.bar(X, far, .5, color=BLUE, label="遠い半分の広さ（70.7〜100m）の鳥"); ax.bar(X, [100 - f for f in far], .5, bottom=far, color=LIGHT, label="近い半分の広さ（0〜70.7m）の鳥")
    for i, f in enumerate(far): ax.text(i, f / 2 if f > 12 else f + 2, f"{round_half_up(f, 1)}%", ha="center", va="center" if f > 12 else "bottom", color="white" if f > 12 else INK, fontsize=12)
    ax.axhline(50, color=INK, ls=":", lw=1.4, label="歌った数での割合（約50%）"); ax.set_xticks(X); ax.set_xticklabels([f"{n}羽" for n in NS]); ax.set_ylim(0, 100); ax.set_ylabel("聞き取れた歌の中の割合（%）"); ax.set_title("聞き取れた歌がだれの声か（3デシベル・歌2秒・10分）")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.08), fontsize=10); save(fig, "a3998_far_share.png", SRC, y=-.09)

    # 図2：決まりを変えたときの動き
    L = ["主な場"] + list(out["settings"]); fig, ax = plt.subplots(1, 3, figsize=(11.5, 5.2), sharey=True); fig.subplots_adjust(wspace=.08); Y = np.arange(len(L))[::-1]
    for q, n in zip(ax, NS):
        v = [M[n]["far_pct"][0]] + [w[n] for w in out["settings"].values()]; q.barh(Y, v, .62, color=[BLUE] + [GRAY] * (len(v) - 1)); q.axvline(50, color=INK, ls=":", lw=1.2); q.set_title(f"{n}羽"); q.set_xlim(0, 57); q.set_xlabel("遠い鳥の歌の割合（%）")
        for y_, f in zip(Y, v): q.text(f + .8, y_, f"{round_half_up(f, 1)}", va="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=.6))
    ax[0].set_yticks(Y); ax[0].set_yticklabels(L); fig.suptitle("決まりを1つ変えたときの、遠い鳥の歌の割合（点線は歌った数での約50%）", y=.99, fontsize=13)
    save(fig, "a3998_settings.png", SRC.replace("3998。", "3998・39986。"))

    # 図3：聞き取れた歌から数えた鳥
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.4)); fig.subplots_adjust(wspace=.22)
    for q, n in zip(ax, NS):
        g = [out["longer"][m][n] for m in (5, 10, 20, 60)]; X = np.arange(4)
        q.plot(X, [w["near_got_pct"] for w in g], "-o", color=LIGHT, lw=2.2, label="近い半分の鳥"); q.plot(X, [w["far_got_pct"] for w in g], "--s", color=BLUE, lw=2.2, label="遠い半分の鳥"); q.axhline(100, color=INK, ls=":", lw=1.2, label="いる鳥の全部")
        q.set_xticks(X); q.set_xticklabels(["5分", "10分", "20分", "60分"]); q.set_ylim(0, 108); q.set_title(f"{n}羽"); q.set_xlabel("聞く長さ")
    ax[0].set_ylabel("1回でも聞き取れた鳥の割合（%）"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.1)); save(fig, "a3998_birds_heard.png", SRC.replace("3998。", "39987。"), y=-.12)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
