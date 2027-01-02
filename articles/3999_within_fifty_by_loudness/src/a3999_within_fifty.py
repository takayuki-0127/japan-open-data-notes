"""3999 声の大きさで50m以内と決めると、鳥ごとの声のばらつきで、数えた羽数は本当の何倍になるか（鳥の声の聞き分け）"""
import csv, json, math
from common import *
NO = 3999
SRC = "出典：作成者が置いた架空の林（乱数の種 3999。記事3999）"
SD = (2, 4, 6)                                               # 鳥ごとの声のばらつき（デシベル）
LINE = 50.                                                   # 線を引く距離（m）
r4 = lambda v: round_half_up(v, 4)
pct = lambda a, b: r4(100 * float(a) / float(b))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def ratio(a, b, k=1.):
    """合わせた割合（a の合計÷b の合計）と、朝を単位にした幅"""
    a, b = k * np.asarray(a, float), np.asarray(b, float); q = a.sum() / b.sum()
    h = 1.96 * np.std(a - q * b, ddof=1) / b.mean() / np.sqrt(len(a)); return [r4(q), r4(q - h), r4(q + h)]


def ms(x):
    x = np.asarray(x, float); h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)); return [r4(x.mean()), r4(x.mean() - h), r4(x.mean() + h)]


Z = np.linspace(-8, 8, 160001); P = np.exp(-Z * Z / 2); P /= P.sum()


def formula(s, R=200., line=LINE, near=0., drop=20., up=0.):
    """式（数値の足し算）：数えた羽数÷本当。大きさの線を距離に直し、その2乗を平均する（鳥のいる半径 R で頭打ち、近い near m には鳥がいない）。
    up は、線を何デシベル上げるか"""
    e = np.clip(line * 10 ** ((s * Z - up) / drop), near, R)
    return float((P * (e ** 2 - near ** 2)).sum() / (min(line, R) ** 2 - near ** 2))


def closed(s, R=200.):
    """別の作り：同じ値を、積み上げずに1本の式で出す"""
    a = s * math.log(10) / 10; c = math.log(R * R / LINE ** 2) / a; F = lambda x: .5 * (1 + math.erf(x / math.sqrt(2)))
    return math.exp(a * a / 2) * F(c - a) + (R / LINE) ** 2 * (1 - F(c))


def morning(rng, M, s, R=200., n=80, up=0., each=0., times=1):
    """M 回の朝。引く順は、距離・鳥ごとのばらつき・（1回ごとのばらつきの、times 回の平均）。返り値は朝×鳥の (距離, 50m以内と決めたか)"""
    d = np.sqrt(R * R * rng.random((M, n))); v = -20 * np.log10(np.maximum(d, 1e-6) / 50) + s * rng.standard_normal((M, n))
    if each: v = v + each / math.sqrt(times) * rng.standard_normal((M, n))   # times 回の平均のばらつきは、1回の1÷√times
    return d, v >= up


def tell(d, h, line=LINE):
    t = d <= line; a, b, o, m = h.sum(1), t.sum(1), (h & ~t).sum(1), (t & ~h).sum(1); q = lambda x: [int(v) for v in np.quantile(x, (.1, .5, .9), method="inverted_cdf")]
    return {"times": ratio(a, b), "count": ms(a), "true": r4(b.mean()), "outside_pct": ratio(o, a, 100.), "missed_pct": ratio(m, b, 100.), "count_p10_50_90": q(a), "true_p10_50_90": q(b),
            "more_pct": pct((a > b).sum(), len(a)), "same_pct": pct((a == b).sum(), len(a)), "less_pct": pct((a < b).sum(), len(a))}


def one_by_one(rng, M, s):
    """別の作り：1羽ずつ四角の中に置き、円の外は捨てる。大きさは距離の比の対数でなく、線の距離との比べで決める"""
    a = b = 0
    for _ in range(M * 80):
        while True:
            x, y = rng.random() * 400 - 200, rng.random() * 400 - 200
            if x * x + y * y <= 40000: break
        d = math.hypot(x, y); b += d <= 50; a += d <= 50 * 10 ** (rng.normal(0, s) / 20)
    return r4(a / b), a, b


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", out["field_check"]["all_equal"])
    # 主な値（種＝記事の番号、2万朝）。距離を10mごとに分けた数も取る
    r = np.random.default_rng(NO); out["main"] = {}; bands = {}; E = np.arange(0, 201, 10)
    for s in SD:
        d, h = morning(r, 20000, s); out["main"][s] = {**tell(d, h), "formula": r4(formula(s)), "formula_closed": r4(closed(s))}
        bands[s] = (np.histogram(d[h], E)[0] / 20000, np.histogram(d, E)[0] / 20000)
    rem = [[ratio(h.sum(1), (d <= LINE).sum(1))[0] for s in SD for d, h in [morning(rr, 20000, s)]] for k in range(1, 6) for rr in [np.random.default_rng(NO * 10 + k)]]
    out["remake"] = {"runs": rem, "range": {s: [min(v[j] for v in rem), max(v[j] for v in rem)] for j, s in enumerate(SD)}}
    # 平均の羽数が合うように線を上げる（式で探し、主な値の続きの乱数で数える）
    out["line_up"] = {}
    for s in SD:
        lo, hi = 0., 20.
        for _ in range(50):
            m = (lo + hi) / 2; lo, hi = (m, hi) if formula(s, up=m) > 1 else (lo, m)
        out["line_up"][s] = {"up_db": r4(lo)}
    for s in SD: out["line_up"][s].update(tell(*morning(r, 20000, s, up=round_half_up(out["line_up"][s]["up_db"], 3))))
    # 置き方を変えた式
    f = lambda **k: {s: r4(formula(s, **k)) for s in SD}
    out["formula"] = {"鳥は半径200mまで": f(), **{f"鳥は半径{R}mまで": f(R=float(R)) for R in (50, 55, 60, 70, 80, 100, 150, 400, 1000)}, "20m以内には鳥がいない": f(near=20.), "30m以内には鳥がいない": f(near=30.), "距離が2倍で約9デシベル下がる": f(drop=30.)}
    out["formula_by_sd"] = {s: r4(formula(s)) for s in (0, 1, 2, 3, 4, 5, 6, 8)}
    # 逆になる例を数える（種＝番号×10＋6）。広さあたりの鳥の数を同じにすると、半径60m で7羽（四捨五入）
    r = np.random.default_rng(NO * 10 + 6); out["small_wood"] = {R: {s: tell(*morning(r, 20000, s, R=float(R), n=n)) for s in SD} for R, n in ((60, 7), (100, 20))}
    # 1回ごとにも声が4デシベルばらつき、何回かの平均で決める（種＝番号×10＋7）
    r = np.random.default_rng(NO * 10 + 7); out["each_song"] = {}
    for k in (1, 5, 20): out["each_song"][k] = {s: {"times": ratio(h.sum(1), (d <= LINE).sum(1)), "formula": r4(formula(math.hypot(s, 4 / math.sqrt(k))))} for s in SD for d, h in [morning(r, 20000, s, each=4., times=k)]}
    r = np.random.default_rng(NO * 10 + 8); out["other_way"] = {s: dict(zip(("times", "counted", "true"), one_by_one(r, 4000, s))) for s in SD}

    json.dump(out, open(RES / "a3999_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "main.csv", ["spread_db", "times", "times_low", "times_high", "formula", "count_mean", "true_mean", "outside_pct", "missed_pct", "more_pct", "same_pct", "less_pct"], [(s, *v["times"], v["formula"], v["count"][0], v["true"], v["outside_pct"][0], v["missed_pct"][0], v["more_pct"], v["same_pct"], v["less_pct"]) for s, v in out["main"].items()])
    write(RES / "settings_formula.csv", ["setting", "spread2", "spread4", "spread6"], [(k, *v.values()) for k, v in out["formula"].items()])
    write(DATA / "by_distance.csv", ["spread_db", "from_m", "to_m", "birds_per_morning", "counted_per_morning"], [(s, int(E[i]), int(E[i + 1]), r4(bands[s][1][i]), r4(bands[s][0][i])) for s in SD for i in range(20)])

    # 図1：数えた羽数の内わけ
    M = out["main"]; X = np.arange(3); tot = [M[s]["count"][0] for s in SD]; bad = [t * M[s]["outside_pct"][0] / 100 for t, s in zip(tot, SD)]; good = [t - b for t, b in zip(tot, bad)]
    fig, ax = plt.subplots(figsize=(8, 4.8)); ax.bar(X, good, .5, color=BLUE, label="本当に50m以内の鳥"); ax.bar(X, bad, .5, bottom=good, color=BROWN, label="本当は50mの外の鳥")
    for i, s in enumerate(SD): ax.text(i, tot[i] + .25, f"{round_half_up(tot[i], 1)}羽（{round_half_up(M[s]['times'][0], 2):.2f}倍）", ha="center")
    ax.axhline(5, color=INK, ls=":", lw=1.4, label="本当に50m以内にいる鳥（平均5羽）"); ax.set_xticks(X); ax.set_xticklabels([f"{s}デシベル" for s in SD]); ax.set_xlabel("鳥ごとの声の大きさのばらつき"); ax.set_ylabel("「50m以内」と数えた鳥（羽、平均）"); ax.set_ylim(0, 13.5); ax.set_title("鳥が半径200mの林にいるとき"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a3999_count.png", SRC)

    # 図2：鳥のいる広さと倍率（式）
    R = list(range(50, 205, 5)); fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for s, ls in zip(SD, ("-", "--", ":")):
        v = [formula(s, R=float(q)) for q in R]; ax.plot(R, v, ls=ls, color=BLUE, lw=2.2, label=f"ばらつき{s}デシベル（式）")
    pts = [(R_, v["times"][0]) for R_, w in ((60, out["small_wood"][60]), (100, out["small_wood"][100]), (200, M)) for v in w.values()]
    ax.scatter(*zip(*pts), s=34, color=GRAY, zorder=4, label="数えた値"); ax.axhline(1, color=INK, lw=1); ax.text(201, .97, "1倍（本当と同じ）", ha="right", va="top", fontsize=9.5); ax.axvline(60, color=GRAY, lw=1, ls="--"); ax.text(61.5, 2.25, "半径60mの林", fontsize=9.5)
    ax.set_xlim(48, 204); ax.set_ylim(0, 2.45); ax.set_xlabel("鳥がいる林の半径（m）"); ax.set_ylabel("数えた羽数÷本当（倍）"); ax.set_title("多く数えるか少なく数えるかは、外の広さで入れかわる"); ax.legend(frameon=False, loc="lower right"); save(fig, "a3999_wood_size.png", SRC.replace("3999。", "3999・39996。"))

    # 図3：距離ごとの、数えた鳥（4デシベル）
    c, a = bands[4]; x = E[:-1] + 5; fig, ax = plt.subplots(figsize=(8.8, 4.8)); ax.bar(x, a, 9, color=LIGHT, label="その距離にいる鳥の全部"); ax.bar(x[:5], c[:5], 9, color=BLUE, label="「50m以内」と数えた鳥（本当に中）"); ax.bar(x[5:], c[5:], 9, color=BROWN, label="「50m以内」と数えた鳥（本当は外）")
    ax.axvline(50, color=INK, ls=":", lw=1.4); ax.text(48.5, 9.2, "50m", fontsize=10, ha="right"); ax.set_ylim(0, 10); ax.set_xlabel("本当の距離（m、10mごと）"); ax.set_ylabel("鳥（羽、1朝の平均）"); ax.set_title("外の輪ほど鳥が多く、その一部が「中」に入ってくる（ばらつき4デシベル）"); ax.set_xticks(range(0, 201, 25)); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(.29, 1.0)); save(fig, "a3999_by_distance.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
