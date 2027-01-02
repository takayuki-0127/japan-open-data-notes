"""4000 聞こえた節の種類を羽数と読むと、5羽・10羽・20羽は何羽に見えるか（鳥の声の聞き分け）"""
import csv, json, math
from common import *
NO = 4000
SRC = "出典：作成者が置いた架空の林（乱数の種 4000。記事4000）"
NS = (5, 10, 20)
KINDS = 40                                                   # 節の全体の種類
r4 = lambda v: round_half_up(v, 4)
pct = lambda v: r4(100 * float(v))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def ms(x):
    x = np.asarray(x, float); h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)); return [r4(x.mean()), r4(x.mean() - h), r4(x.mean() + h)]


def heard(rng, R, n, v, tot=KINDS, k=60, share=0.):
    """R 回。n 羽が tot 種類の中から違う v 種類ずつ持ち、k 回（数の並びなら回ごと）聞いて、聞こえた種類を数える。
    引く順は、持つ節・（share の割合で1羽目と同じ節にする）・歌った鳥・歌った節"""
    o = np.zeros(R, int)
    for i in range(R):
        rep = rng.random((n, tot)).argsort(1)[:, :v]
        if share: rep = np.where(rng.random((n, v)) < share, rep[0][None, :], rep)
        m = k if isinstance(k, int) else int(k[i])
        o[i] = len(np.unique(rep[rng.integers(0, n, m), rng.integers(0, v, m)]))
    return o


def formula(n, v, k=60, tot=KINDS):
    """式：1つの節を持つ羽数 j の割合から、k 回のうち1回も聞こえない割合を足し合わせる"""
    p = v / tot; return tot * (1 - sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) * (1 - j / (n * v)) ** k for j in range(n + 1)))


def clear_songs(rng, R, n, T=600.):
    """R 回の朝の、重ならない歌。返り値は (朝, 鳥)"""
    d, w, t = mornings(rng, R, n, T); ok = clear(d, t, T) & (t >= 0) & (t < T); return d[ok], w[ok]


def real_singers(rng, R, n, v, T):
    """別の作り：重ならない歌を、実際に歌った鳥の節で数える（鳥を引き直さない）。返り値は (重ならない歌の数, 聞こえた種類)"""
    d, w = clear_songs(rng, R, n, T); rep = rng.random((R, n, KINDS)).argsort(2)[:, :, :v]; z = rep[d, w, rng.integers(0, v, len(d))]
    return np.bincount(d, minlength=R), np.bincount(np.unique(d * 1000 + z) // 1000, minlength=R)


def one_by_one(rng, R, n, v):
    """別の作り：1回ずつ聞き、まだ聞いていない節なら書き足す"""
    o = []
    for _ in range(R):
        own = [rng.choice(KINDS, v, replace=False) for _ in range(n)]; seen = set()
        for _ in range(60): b = own[int(rng.random() * n)]; seen.add(int(b[int(rng.random() * v)]))
        o.append(len(seen))
    return ms(o)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", out["field_check"]["all_equal"])
    # 主な値（種＝記事の番号、1万回）と作り直し
    r = np.random.default_rng(NO); keep = {v: {n: heard(r, 10000, n, v) for n in NS} for v in (1, 3)}
    out["main"] = {v: {n: {"kinds": ms(x), "formula": r4(formula(n, v)), "times": r4(x.mean() / n), "p10_50_90": [int(q) for q in np.quantile(x, (.1, .5, .9), method="inverted_cdf")], "just_n_pct": pct((x == n).mean()), "more_pct": pct((x > n).mean()), "less_pct": pct((x < n).mean())} for n, x in w.items()} for v, w in keep.items()}
    rem = [[r4(heard(rr, 10000, n, v).mean()) for v in (1, 3) for n in NS] for k in range(1, 6) for rr in [np.random.default_rng(NO * 10 + k)]]
    out["remake"] = {"runs": rem, "range": {f"{v}種類・{n}羽": [min(q[j] for q in rem), max(q[j] for q in rem)] for j, (v, n) in enumerate((v, n) for v in (1, 3) for n in NS)}}
    # 決まりを1つ変える（種＝番号×10＋6、1,000回）
    r = np.random.default_rng(NO * 10 + 6); out["settings"] = {}
    for name, kw in {"全体100種類": dict(tot=100), "全体20種類": dict(tot=20), "30回聞く": dict(k=30), "120回聞く": dict(k=120), "300回聞く": dict(k=300), "節の半分は1羽目と同じ": dict(share=.5)}.items():
        out["settings"][name] = {v: {n: {"kinds": r4(heard(r, 1000, n, v, **kw).mean()), **({} if "share" in kw else {"formula": r4(formula(n, v, kw.get("k", 60), kw.get("tot", KINDS)))})} for n in NS} for v in (1, 2, 3, 6)}
    out["settings"]["主な場（40種類・60回）"] = {v: {n: {"kinds": r4(heard(r, 1000, n, v).mean()), "formula": r4(formula(n, v))} for n in NS} for v in (2, 6)}
    # 10分の重ならない歌だけ（1,000朝）。聞けた数だけを取り、歌った鳥は引き直す
    out["clear_only"] = {}
    for n in NS:
        d, _ = clear_songs(r, 1000, n); q = np.bincount(d, minlength=1000)
        out["clear_only"][n] = {"songs": r4(q.mean()), **{f"{v}種類": ms(heard(r, 1000, n, v, k=q)) for v in (1, 3)}}
    # 実際に歌った鳥で数え、聞く長さを延ばす（種＝番号×10＋7）
    r = np.random.default_rng(NO * 10 + 7); out["clear_longer"] = {}
    for m, R in ((5, 3000), (10, 3000), (20, 3000), (60, 1000)):
        out["clear_longer"][m] = {}
        for n in NS:
            z = {v: real_singers(r, R, n, v, m * 60.) for v in (1, 3)}
            out["clear_longer"][m][n] = {"mornings": R, "songs": r4(z[3][0].mean()), **{f"{v}種類": ms(z[v][1]) for v in (1, 3)}}
    # 同じ「15種類」になる羽数と持ち数（平均は式、割合は種＝番号×10＋8 で1万回ずつ）
    r = np.random.default_rng(NO * 10 + 8); out["fifteen"] = {}
    for v in range(1, 7):
        n = min(range(1, 41), key=lambda q: abs(formula(q, v) - 15)); x = heard(r, 10000, n, v); out["fifteen"][v] = {"birds": n, "formula": r4(formula(n, v)), "kinds": ms(x), "just15_pct": pct((x == 15).mean()), "p10_90": [int(q) for q in np.quantile(x, (.1, .9), method="inverted_cdf")]}
    # 作り直しの外に出た1種類の5羽・10羽を、回数を増やして数える（種＝番号×10＋9、10万回）
    r = np.random.default_rng(NO * 10 + 9); out["more_runs"] = {n: ms(heard(r, 100000, n, 1)) for n in (5, 10)}
    r = np.random.default_rng(NO * 100 + 1); out["other_way"] = {v: {n: one_by_one(r, 1500, n, v) for n in NS} for v in (1, 3)}

    json.dump(out, open(RES / "a4000_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "main.csv", ["kinds_per_bird", "birds", "kinds_mean", "mean_low", "mean_high", "formula", "times", "less_pct", "just_pct", "more_pct"], [(v, n, *w["kinds"], w["formula"], w["times"], w["less_pct"], w["just_n_pct"], w["more_pct"]) for v, q in out["main"].items() for n, w in q.items()])
    write(RES / "settings.csv", ["setting", "kinds_per_bird", "birds", "kinds_mean"], [(k, v, n, w["kinds"]) for k, q in out["settings"].items() for v, z in q.items() for n, w in z.items()] + [("10分の重ならない歌だけ", v, n, w[f"{v}種類"][0]) for n, w in out["clear_only"].items() for v in (1, 3)])
    write(RES / "clear_longer.csv", ["minutes", "birds", "mornings", "clear_songs", "kinds_1", "kinds_3"], [(m, n, w["mornings"], w["songs"], w["1種類"][0], w["3種類"][0]) for m, q in out["clear_longer"].items() for n, w in q.items()])
    write(DATA / "distribution.csv", ["kinds_per_bird", "birds", "kinds_heard", "runs"], [(v, n, i, int(c)) for v in (1, 3) for n in NS for i, c in enumerate(np.bincount(keep[v][n])) if c])

    # 図1：羽数と、見えた羽数
    M = out["main"]; X = range(1, 26); fig, ax = plt.subplots(figsize=(8.4, 5)); ax.plot(X, X, ls=":", color=INK, lw=1.6, label="本当の羽数")
    for v, ls, mk in ((3, "--", "s"), (1, "-", "o")):
        ax.plot(X, [formula(n, v) for n in X], ls=ls, color=BLUE, lw=2, label=f"1羽が{v}種類（線は式、点は数えた値）"); ax.scatter(NS, [M[v][n]["kinds"][0] for n in NS], color=BLUE, marker=mk, s=46, zorder=4)
        for n in NS: ax.annotate(f"{round_half_up(M[v][n]['kinds'][0], 1)}", (n, M[v][n]["kinds"][0]), xytext=(0, 9 if v == 3 else -17), textcoords="offset points", ha="center", fontsize=10.5)
    ax.set_xlim(0, 25.5); ax.set_ylim(0, 31); ax.set_xticks((0, 5, 10, 15, 20, 25)); ax.set_xlabel("本当の羽数"); ax.set_ylabel("聞こえた節の種類（＝見えた羽数）"); ax.set_title("節の種類を羽数と読むと（全体40種類・60回聞く）"); ax.legend(frameon=False, loc="upper left"); save(fig, "a4000_kinds.png", SRC)

    # 図2：重ならない歌だけのとき（1羽が3種類）
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); X = np.arange(3); a = [M[3][n]["kinds"][0] for n in NS]
    ax.bar(X - .2, a, .38, color=BLUE, label="60回聞けたとき"); b = [out["clear_only"][n]["3種類"][0] for n in NS]; ax.bar(X + .2, b, .38, color=GRAY, label="10分の、重ならない歌だけ")
    for i, (p, q, n) in enumerate(zip(a, b, NS)):
        ax.text(i - .2, p + .4, f"{round_half_up(p, 1)}", ha="center"); ax.text(i + .2, q + .4, f"{round_half_up(q, 1)}", ha="center"); ax.plot([i - .42, i + .42], [n, n], ls=":", color=INK, lw=1.8, label="本当の羽数" if i == 0 else None)
    ax.set_xticks(X); ax.set_xticklabels([f"{n}羽\n（重ならない歌 平均{round_half_up(out['clear_only'][n]['songs'], 1)}回）" for n in NS]); ax.set_ylim(0, 31); ax.set_ylabel("聞こえた節の種類"); ax.set_title("1羽が3種類持つ林で、使う歌を変えると"); ax.legend(frameon=False, loc="upper left"); save(fig, "a4000_clear_only.png", SRC.replace("4000。", "4000・40006。"))

    # 図3：15種類が聞こえた林の、羽数と持ち数
    F = out["fifteen"]; fig, ax = plt.subplots(figsize=(8, 4.6)); V = list(F); b = [F[v]["birds"] for v in V]; ax.bar(V, b, .6, color=BLUE)
    for v, n in zip(V, b): ax.text(v, n + .4, f"{n}羽\n（平均{round_half_up(F[v]['kinds'][0], 1)}種類）", ha="center", fontsize=10)
    ax.set_xlabel("1羽が持つ節の種類"); ax.set_xticks(V); ax.set_ylim(0, 24); ax.set_ylabel("聞こえる種類の平均が15に近い羽数"); ax.set_title(f"聞こえた「15種類」は、{b[0]}羽の林でも{b[-1]}羽の林でも出る"); save(fig, "a4000_fifteen.png", SRC.replace("4000。", "40008。"))
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
