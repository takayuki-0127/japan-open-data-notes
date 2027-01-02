"""4119 影の先が太陽の幅でぼけるとき、棒を長くすると時刻の外れは何割に縮むか"""
import csv, json, time
from common import *

SEED = 4119
SRC = "作成者が置いた架空の庭（北緯35度。乱数の種 4119）"
R4 = lambda x: round_half_up(x, 4)
STICKS = (0.5, 1.0, 2.0, 4.0)
MONTHS12 = (15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349)


def reads(seed, n=100000, half=SUN_HALF, noise=0.005, phi=PHI, sticks=STICKS):
    """でたらめな日と時刻 n 組を、長さの違う棒で読む。どの棒でも同じ組・同じ乱数。返り値：南中からの分、棒ごとの外れ（分）"""
    rng = np.random.default_rng(seed)
    d, h = random_reads(rng, n, phi)
    dec = sun(d, h)[0]
    up = height_of(sun_vector(h, dec, phi)) + rng.uniform(-1, 1, n) * half    # ぼけの上の端から下の端までの、どこを先と読むか
    z = rng.normal(0, 1, n) * noise
    return np.abs(h) * 4, [(angle_from_length(np.maximum(s / np.tan(up * RAD) + z, 1e-6), dec, phi, s) - np.abs(h)) * 4 for s in sticks]


def line(seed, **k):
    _, e = reads(seed, **k)
    m = [np.abs(x).mean() for x in e]
    name = [f"{s:g}m" for s in STICKS]
    return {**{f"miss_{a}_min": R4(x) for a, x in zip(name, m)}, "half_width_1m_min": R4(half_width(np.abs(e[1]))),
            **{f"ratio_{a}_over_1m": R4(x / m[1]) for a, x in zip(name, m) if a != "1m"}}


def width_cm(day, hour, phi=PHI, stick=1.0):
    a = float(height_of(sun_vector(hour * 15.0, sun(day, hour * 15.0)[0], phi)))
    return a, 100 * stick * (1 / math.tan((a - SUN_HALF) * RAD) - 1 / math.tan((a + SUN_HALF) * RAD))


def crosscheck(n=3000):
    """別の作り：太陽の高さの式だけで長さを出し、その長さになる時刻を、半分ずつ狭めて探す（同じ組・同じ乱数）"""
    rng = np.random.default_rng([SEED, 1]); N = 100000
    d, h = random_reads(rng, N); u = rng.uniform(-1, 1, N); z = rng.normal(0, 1, N) * .005
    p = math.radians(PHI); out = {}
    for s in (1.0, 2.0):
        t = 0.0
        for i in range(n):
            dec = math.radians(float(sun(d[i], h[i])[0]))
            up = lambda x: math.asin(math.sin(p) * math.sin(dec) + math.cos(p) * math.cos(dec) * math.cos(math.radians(x)))
            want = math.atan2(s, max(s / math.tan(up(h[i]) + math.radians(u[i] * SUN_HALF)) + z[i], 1e-6))
            lo, hi = 0.0, 180.0
            if want >= up(0):
                hi = 0.0
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if up(mid) > want else (lo, mid)
            t += abs((lo + hi) / 2 - abs(h[i])) * 4
        out[f"other_way_{s:g}m_min"] = R4(t / n)
    e = reads([SEED, 1])[1]
    return {"reads": n, **out, "this_way_1m_min": R4(np.abs(e[1][:n]).mean()), "this_way_2m_min": R4(np.abs(e[2][:n]).mean())}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    M = [SEED, 1]
    out["main"] = line(M)
    out["remake"] = [line([SEED * 100 + i, 1]) for i in range(1, 6)]
    out["million_reads"] = line([SEED * 100 + 11, 1], n=1000000)
    rows = []
    for name, k in (("ぼけ＋ぶれ5mm（主）", {}), ("ぼけなし・ぶれ5mm", {"half": 0.0}), ("ぼけだけ", {"noise": 0.0}), ("ぼけ＋ぶれ2mm", {"noise": .002}),
                    ("ぼけ＋ぶれ1cm", {"noise": .01}), ("ぼけ＋ぶれ2cm", {"noise": .02}), ("ぼけの真ん中半分で読む＋ぶれ5mm", {"half": SUN_HALF / 2}),
                    ("北緯26度", {"phi": 26.0}), ("北緯43度", {"phi": 43.0})):
        rows.append({"case": name, **line(M, **k)})
    wcsv(RES / "by_rule.csv", rows)
    t, e = reads(M)
    band = []
    for lo, hi in ((0, 60), (60, 120), (120, 240), (240, 480)):
        k = (t >= lo) & (t < hi); m = [np.abs(x[k]).mean() for x in e]
        band.append({"from_min": lo, "to_min": hi, "reads": int(k.sum()), **{f"miss_{s:g}m_min": R4(x) for s, x in zip(STICKS, m)}, "ratio_2m_over_1m": R4(m[2] / m[1])})
    wcsv(RES / "by_time.csv", band)
    wid = [{"season": n, "day": q, **{f"width_h{x}_cm": R4(width_cm(q, x)[1]) for x in (0, 2, 4)}, **{f"height_h{x}_deg": R4(width_cm(q, x)[0]) for x in (0, 2, 4)}}
           for n, q in (("夏", SUMMER), ("春", SPRING), ("冬", WINTER))]
    wcsv(RES / "blur_width.csv", wid)
    wcsv(DATA / "blur_width_by_month.csv", [{"month": i + 1, "day": d, **{f"noon_width_lat{p:g}_cm": R4(width_cm(d, 0, p)[1]) for p in (26.0, 35.0, 43.0)}}
                                            for i, d in enumerate(MONTHS12)])
    fine = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
    cur = {k: [np.abs(x).mean() for x in reads(M, sticks=fine, **a)[1]] for k, a in (("both", {}), ("no_blur", {"half": 0.0}), ("blur_only", {"noise": 0.0}))}
    wcsv(DATA / "by_stick.csv", [{"stick_m": s, **{f"{k}_min": R4(v[i]) for k, v in cur.items()}} for i, s in enumerate(fine)])
    out["crosscheck"] = crosscheck()
    json.dump(out, open(RES / "a4119_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    ax.plot(fine, cur["both"], "-o", color=BLUE, lw=2.2); ax.plot(fine, cur["no_blur"], "--o", color=GRAY); ax.plot(fine, cur["blur_only"], ":", color=INK)
    ax.text(3.2, 1.47, "ぼけ＋ぶれ5mm", color=BLUE); ax.text(2.6, .53, "ぼけなし・ぶれ5mm", color="#77766f"); ax.text(1.55, 1.24, "ぼけだけ（式どおり、棒の長さで変わらない）", color=INK, fontsize=10)
    for s in (1.0, 2.0, 4.0):
        y = cur["both"][fine.index(s)]; ax.text(s + (.06 if s == 4 else .12 if s == 1 else 0), y + (0 if s == 4 else .13), f"{round_half_up(y, 2):.2f}分", ha="left" if s == 4 else "center", va="center", color=BLUE)
    ax.set_xlim(.3, 4.4); ax.set_ylim(0, 2.5); ax.set_xticks([.5, 1, 2, 3, 4]); ax.set_xlabel("棒の長さ（m）"); ax.set_ylabel("時刻の外れの平均（分）")
    ax.set_title("棒を2倍に伸ばしても、外れは0.87倍にしか縮まない")
    save(fig, "a4119_by_stick.png", SRC + "。でたらめな日と時刻10万組")
    # 図2
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    pick = [rows[i] for i in (3, 0, 4, 5, 1)]; lab = ["ぼけ＋\nぶれ2mm", "ぼけ＋\nぶれ5mm", "ぼけ＋\nぶれ1cm", "ぼけ＋\nぶれ2cm", "ぼけなし・\nぶれ5mm"]
    for j, (k, a) in enumerate((("ratio_2m_over_1m", 1.0), ("ratio_4m_over_1m", .45))):
        y = [r[k] for r in pick]; x = np.arange(5) + (j - .5) * .38
        ax.bar(x, y, .36, color=[BLUE if i == 1 else GRAY for i in range(5)], alpha=a)
        for p, q in zip(x, y):
            ax.text(p, q + .015, f"{'2m' if j == 0 else '4m'}\n{round_half_up(q, 2):.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(5), lab); ax.set_ylim(0, 1.15); ax.set_ylabel("棒1mの外れとの比")
    ax.set_title("長い棒の得は、読みのぶれが大きいときに出る")
    save(fig, "a4119_by_noise.png", SRC + "。濃い棒が2m、薄い棒が4m")
    # 図3
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    for ax, x, tt in zip(axes, (0, 2, 4), ("南中", "南中から2時間", "南中から4時間")):
        y = [r[f"width_h{x}_cm"] for r in wid]; ax.bar(range(3), y, .55, color=BLUE)
        for i, q in enumerate(y):
            ax.text(i, q + max(y) * .02, f"{round_half_up(q, 1):.1f}", ha="center")
        ax.set_xticks(range(3), ["夏", "春", "冬"]); ax.set_ylim(0, max(y) * 1.12); ax.set_title(tt, fontsize=12)
    axes[0].set_ylabel("ぼけの幅（cm）"); fig.suptitle("1mの棒の、影の先のぼけの幅（式どおり。縦の目盛りは3つで違う）", y=1.02)
    fig.tight_layout(); save(fig, "a4119_blur_width.png", "作成者が置いた架空の庭（北緯35度・棒1m）。太陽の上の端と下の端が作る影の先の間")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
