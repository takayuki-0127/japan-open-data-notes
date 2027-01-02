"""4117 影の長さを1cmのぶれで読むときの時刻の外れと、3回読んで平均したときの縮み方"""
import csv, json, time
from common import *

SEED = 4117
SRC = "作成者が置いた架空の庭（北緯35度・棒1m。乱数の種 4117）"
R4 = lambda x: round_half_up(x, 4)
SEASONS = (("夏", SUMMER), ("春", SPRING), ("冬", WINTER))
MONTHS12 = (15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349)


def errors(seed, day, minute, reads=1, mean="time", n=20000, noise=0.01, phi=PHI, stick=STICK, blur=0.0):
    """南中の minute 分前の影を reads 回読む。返り値：時刻の外れ（分。負は南中に寄って読んだ）"""
    h = -minute / 4
    dec = sun(day, h)[0]
    v = sun_vector(h, dec, phi)
    rng = np.random.default_rng(seed)
    z = rng.normal(0, noise, (n, reads))
    if blur:                                   # 影の先を、ぼけの幅のどこかで読む
        up = height_of(v) + rng.uniform(-1, 1, (n, reads)) * blur
        x = stick / np.tan(up * RAD) + z
    else:
        x = np.hypot(*shadow_tip(v, stick)) + z
    if mean == "length":
        x = x.mean(1, keepdims=True)
    a = angle_from_length(np.maximum(x, 1e-6), dec, phi, stick).mean(1)
    return a * 4 - minute


def row(seed, day, minute, **k):
    e1, e3, l3 = (errors(seed, day, minute, **k), errors(seed, day, minute, reads=3, **k),
                  errors(seed, day, minute, reads=3, mean="length", **k))
    m = np.abs(e1).mean()
    return {"one_read_min": R4(m), "half_width_min": R4(half_width(np.abs(e1))), "three_time_mean_min": R4(np.abs(e3).mean()),
            "three_length_mean_min": R4(np.abs(l3).mean()), "ratio_time_mean": R4(np.abs(e3).mean() / m),
            "ratio_length_mean": R4(np.abs(l3).mean() / m), "bias_min": R4(e1.mean()),
            "noon_pct": R4((e1 <= -minute + 1e-9).mean() * 100)}


def length_at(day, minute, phi=PHI):
    h = -minute / 4
    return float(np.hypot(*shadow_tip(sun_vector(h, sun(day, h)[0], phi))))


def formula(day, minute, noise=0.01, phi=PHI):
    """式の見込み：ぶれ÷影の伸びる速さ×0.798（分）。速さは前後0.01分の差から"""
    speed = abs(length_at(day, minute + .01, phi) - length_at(day, minute - .01, phi)) / .02
    return noise / speed * math.sqrt(2 / math.pi)


def blur_width(day, minute):
    h = -minute / 4
    a = float(height_of(sun_vector(h, sun(day, h)[0])))
    return a, 100 / math.tan((a - SUN_HALF) * RAD) - 100 / math.tan((a + SUN_HALF) * RAD)


def crosscheck(day, minute, n=4000):
    """別の作り：高さの式から長さを出し、読んだ長さになる時刻を、南中から8時間前までの間で半分ずつ狭めて探す"""
    h0 = -minute / 4
    dec = math.radians(float(sun(day, h0)[0])); p = math.radians(PHI)
    def length(m):
        up = math.sin(p) * math.sin(dec) + math.cos(p) * math.cos(dec) * math.cos(math.radians(m / 4))
        return math.sqrt(1 - up * up) / up if up > 1e-6 else 1e9
    total = 0.0
    for z in np.random.default_rng([SEED, 1]).normal(0, .01, (20000, 1))[:n, 0]:
        want = length(minute) + z
        lo, hi = 0.0, 480.0
        if want <= length(0):
            hi = 0.0
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if length(mid) < want else (lo, mid)
        total += abs((lo + hi) / 2 - minute)
    same = np.abs(errors([SEED, 1], day, minute)[:n]).mean()
    return {"day": day, "minute": minute, "reads": n, "other_way_min": R4(total / n), "this_way_min": R4(same)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    M = [SEED, 1]
    out["main"] = [{"season": n, "day": q, "minutes_before_noon": m, **row(M, q, m), "formula_one_read_min": R4(formula(q, m)),
                    "sun_height_deg": R4(blur_width(q, m)[0]), "blur_width_cm": R4(blur_width(q, m)[1])}
                   for m in (10, 30, 60, 120, 240) for n, q in SEASONS]
    re = [[(n, m, row([SEED * 100 + i, 1], q, m)) for m in (30, 240) for n, q in SEASONS] for i in range(1, 6)]
    out["remake_range"] = [{"season": re[0][j][0], "minutes_before_noon": re[0][j][1],
                            **{f"{k}_{s}": f(r[j][2][k] for r in re) for k in ("one_read_min", "ratio_time_mean", "ratio_length_mean")
                               for s, f in (("low", min), ("high", max))}} for j in range(6)]
    # 決まりを変える
    rows = []
    for name, k in (("ぶれ1cm（主）", {}), ("ぶれ5mm", {"noise": .005}), ("ぶれ2cm", {"noise": .02}), ("棒2m・ぶれ1cm", {"stick": 2.0}),
                    ("北緯26度", {"phi": 26.0}), ("北緯43度", {"phi": 43.0}), ("影の先のぼけも入れる・ぶれ1cm", {"blur": SUN_HALF})):
        for m in (30, 240):
            for n, q in SEASONS:
                rows.append({"case": name, "season": n, "minutes_before_noon": m, **row(M, q, m, **k)})
    wcsv(RES / "by_rule.csv", rows)
    # 読む回数
    cnt = []
    for m in (10, 30, 240):
        for n, q in SEASONS:
            base = np.abs(errors(M, q, m)).mean()
            for k in (1, 2, 3, 5, 10, 20):
                a, b = errors(M, q, m, reads=k), errors(M, q, m, reads=k, mean="length")
                cnt.append({"season": n, "minutes_before_noon": m, "reads": k, "ratio_time_mean": R4(np.abs(a).mean() / base),
                            "ratio_length_mean": R4(np.abs(b).mean() / base), "root_ratio": R4(1 / math.sqrt(k)),
                            "bias_time_mean_min": R4(a.mean()), "bias_length_mean_min": R4(b.mean())})
    wcsv(RES / "by_reads.csv", cnt)
    # 月ごと
    mon = [{"month": i + 1, "day": d, **{f"before_{m}min": R4(np.abs(errors([SEED, 2], d, m, n=4000)).mean()) for m in (30, 180)}}
           for i, d in enumerate(MONTHS12)]
    wcsv(RES / "by_month.csv", mon)
    # 南中からの時間ごと
    T = [5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150, 180, 210, 240]
    cur = [{"season": n, "minutes_before_noon": m, "one_read_min": R4(np.abs(errors(M, q, m)).mean()), "formula_min": R4(formula(q, m))}
           for n, q in SEASONS for m in T]
    wcsv(DATA / "by_time.csv", cur)
    out["crosscheck"] = [crosscheck(SPRING, 30), crosscheck(SUMMER, 240)]
    json.dump(out, open(RES / "a4117_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    g = {(r["season"], r["minutes_before_noon"]): r for r in out["main"]}
    # 図1
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, m, nd in zip(axes, (30, 240), (2, 2)):
        for j, (key, c, ec, lab) in enumerate((("one_read_min", BLUE, BLUE, "1回読む"), ("three_time_mean_min", LIGHT, LIGHT, "3回読み、時刻にしてから平均"),
                                               ("three_length_mean_min", "white", BLUE, "3回読み、長さを平均してから時刻に"))):
            v = [g[(n, m)][key] for n, _ in SEASONS]
            b = ax.bar(np.arange(3) + (j - 1) * .27, v, .25, color=c, edgecolor=ec, label=lab)
            for x, y in zip(np.arange(3) + (j - 1) * .27, v):
                ax.text(x, y + max(g[(n, m)]["one_read_min"] for n, _ in SEASONS) * .015, f"{round_half_up(y, nd):.2f}", ha="center", fontsize=9)
        ax.set_xticks(range(3), ["夏", "春", "冬"]); ax.set_ylabel("時刻の外れの平均（分）")
        ax.set_ylim(0, max(g[(n, m)]["one_read_min"] for n, _ in SEASONS) * 1.12)
    axes[0].set_title("南中の30分前"); axes[1].set_title("南中の4時間前（1cmで読めたとすれば）")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.0), frameon=False, fontsize=9.5)
    fig.suptitle("南中の30分前は数分、4時間前は1分以内（縦の目盛りは左右で違う）", y=1.06, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .95)); save(fig, "a4117_one_and_three.png", SRC + "。長さのぶれ1cm、2万回。影の先のぼけは入れていない")
    # 図2
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, (n, q) in zip(axes, SEASONS):
        c = [r for r in cur if r["season"] == n]
        ax.plot(T, [r["one_read_min"] for r in c], "-o", color=BLUE, ms=4, label="数えた値"); ax.plot(T, [r["formula_min"] for r in c], ":", color=INK, label="式の見込み")
        ax.set_ylim(0, 14); ax.set_xlim(0, 245); ax.set_xticks([0, 60, 120, 180, 240]); ax.set_title(f"{n}（{q}日目）", fontsize=12); ax.set_xlabel("南中の何分前か")
    axes[0].set_ylabel("1回読んだ外れの平均（分）"); axes[0].legend(frameon=False)
    fig.suptitle("南中に近づくと外れは大きくなり、15分前より内側では式から大きく離れる", y=1.02)
    fig.tight_layout(); save(fig, "a4117_by_time.png", SRC + "。長さのぶれ1cm、2万回。式の線が14分を超える所は描いていない")
    # 図3
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, m in zip(axes, (10, 30)):
        c = [r for r in cnt if r["season"] == "春" and r["minutes_before_noon"] == m]; k = [r["reads"] for r in c]
        ax.plot(k, [r["ratio_time_mean"] for r in c], "-o", color=LIGHT, lw=2.5, label="時刻にしてから平均")
        ax.plot(k, [r["ratio_length_mean"] for r in c], "-o", color=BLUE, mfc="white", label="長さを平均してから時刻に")
        ax.plot(k, [r["root_ratio"] for r in c], ":", color=INK, label="1÷√回数")
        ax.set_ylim(0, 1.05); ax.set_xticks([1, 3, 5, 10, 20]); ax.set_xlabel("読む回数"); ax.set_title(f"春、南中の{m}分前", fontsize=12)
    axes[0].set_ylabel("1回だけ読んだ外れとの比"); axes[1].legend(frameon=False, fontsize=9.5)
    fig.suptitle("読む回数を増やしたときの縮み方は、平均の順で違う", y=1.02)
    fig.tight_layout(); save(fig, "a4117_by_reads.png", SRC + "。長さのぶれ1cm、2万回")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
