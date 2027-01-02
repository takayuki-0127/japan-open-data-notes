"""4118 午前と午後の同じ長さの影から決めた真南の外れ"""
import csv, json, time
from common import *

SEED = 4118
SRC = "作成者が置いた架空の庭（北緯35度・棒1m。乱数の種 4118）"
R4 = lambda x: round_half_up(x, 4)
HOURS = (1, 2, 3, 4)
SEASONS = (("夏", SUMMER), ("春", SPRING), ("秋", AUTUMN), ("冬", WINTER))


def south(seed, hour, n=200, noise=0.005, phi=PHI, drift=True, blur=0.0, habit=False):
    """南中の hour 時間前に影の先へ印を付け、午後に影が同じ長さになった所へ印を付ける。
    2つの印の向きの真ん中を南北の線とする。返り値：太陽が低くない日と、日×くり返しの外れ（度。正は東へそれる）"""
    hh = hour * 15.0
    dec = lambda x: sun(d, x)[0] if drift else sun(d, 0.0)[0]
    d = np.repeat(DAYS, n)
    rng = np.random.default_rng(seed)
    r = rng.normal(0, noise, (4, len(d)))
    u1 = rng.uniform(-1, 1, len(d)) * blur if blur else np.zeros(len(d))      # ぼけのどこを先と読むか（度）
    u2 = u1 if habit or not blur else rng.uniform(-1, 1, len(d)) * blur
    v = sun_vector(np.full(len(d), -hh), dec(-hh), phi)
    def tip_of(v, u):
        t = shadow_tip(v)
        return t if not blur else t / np.hypot(t[:, 0], t[:, 1])[:, None] / np.tan((height_of(v) + u) * RAD)[:, None]
    m1 = tip_of(v, u1) + r[:2].T
    want = np.hypot(m1[:, 0], m1[:, 1])
    if blur:                                                                # 午後に、読んだ長さが want になる太陽の高さ
        want = 1 / np.tan((np.arctan2(1.0, want) / RAD - u2) * RAD)
    h2 = np.full(len(d), hh)
    for _ in range(4):
        h2 = angle_from_length(want, dec(h2), phi)
    m2 = tip_of(sun_vector(h2, dec(h2), phi), u2) + r[2:].T
    e = ((shadow_turn(m1) + shadow_turn(m2)) / 2).reshape(len(DAYS), n)
    ok = height_of(sun_vector(-hh, sun(DAYS, -hh)[0], phi)) > LOW
    return DAYS[ok], e[ok]


def line(seed, **k):
    res = [south(seed, x, **k) for x in HOURS]
    miss = [np.abs(e).mean() for _, e in res]
    return {**{f"h{x}_deg": R4(m) for x, m in zip(HOURS, miss)}, "ratio_1h_over_3h": R4(miss[0] / miss[2]),
            **{f"h{x}_lean_deg": R4(np.abs(e.mean(1)).mean()) for x, (_, e) in zip(HOURS, res)}, "days_4h": len(res[3][0])}


def crosscheck(hour, every=6, n=20):
    """別の作り：午後を1秒ずつ進め、影の長さが初めて午前の印に届いた時に印を付ける"""
    rng = np.random.default_rng([SEED, 9]); total = []
    for day in range(1, 366, every):
        h = np.arange(0, (hour + 2.0) * 15, 1 / 240)
        t = shadow_tip(sun_vector(h, sun(day, h)[0])); L = np.hypot(t[:, 0], t[:, 1])
        a = shadow_tip(sun_vector(-15.0 * hour, sun(day, -15.0 * hour)[0]))
        for _ in range(n):
            p = a + rng.normal(0, .005, 2)
            q = t[int(np.argmax(L >= math.hypot(*p)))] + rng.normal(0, .005, 2)
            total.append(abs(math.degrees(math.atan2(p[0], p[1])) + math.degrees(math.atan2(q[0], q[1]))) / 2)
    same = south([SEED, 1], hour)[1][::every]
    return {"hour": hour, "days": len(range(1, 366, every)), "repeats": n, "other_way_deg": R4(np.mean(total)), "this_way_deg_same_days_200": R4(np.abs(same).mean())}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    M = [SEED, 1]
    res = {x: south(M, x) for x in HOURS}
    zero = {x: south(M, x, n=1, noise=0.0) for x in HOURS}
    out["main"] = line(M)
    out["remake"] = [line([SEED * 100 + i, 1]) for i in range(1, 6)]
    out["season"] = [{"season": n, "day": q, **{f"h{x}_deg": R4(np.abs(e[d == q]).mean()) for x, (d, e) in res.items()},
                      **{f"h{x}_signed_no_noise_deg": R4(e[d == q].mean()) for x, (d, e) in zero.items()}} for n, q in SEASONS]
    # 同じ日に10組の印を付けて平均する
    out["ten_pairs_average"] = {f"h{x}_deg": R4(np.abs(e.reshape(len(e), 20, 10).mean(2)).mean()) for x, (_, e) in res.items()}
    # 影の時計にしたときの時刻のずれ（丸ごと回して、日と時刻の表で平均）
    _, h, _, v = day_grid()
    out["dial_minutes"] = {f"h{x}": R4(np.abs(dial_error(turned(v, float(np.abs(res[x][1]).mean())), h)).mean()) for x in HOURS}
    rows = []
    for name, k in (("ぶれ5mm（主）", {}), ("ぶれ0（太陽の南北の動きだけ）", {"noise": 0.0, "n": 1}), ("ぶれ1mm", {"noise": .001}), ("ぶれ2mm", {"noise": .002}),
                    ("ぶれ10mm", {"noise": .01}), ("太陽の南北の動きを止める", {"drift": False}), ("北緯26度", {"phi": 26.0}), ("北緯43度", {"phi": 43.0}),
                    ("影の先のぼけも入れる（午前と午後で別々の所を読む）", {"blur": SUN_HALF}),
                    ("影の先のぼけも入れる（午前と午後で同じ所を読む）", {"blur": SUN_HALF, "habit": True})):
        rows.append({"case": name, **line(M, **k)})
    wcsv(RES / "by_rule.csv", rows)
    small = [line([SEED * 100 + i, 1], noise=.001) for i in range(11, 21)]
    out["noise_1mm_10seeds"] = {f"h{x}_{s}": f(r[f"h{x}_deg"] for r in small) for x in HOURS for s, f in (("low", min), ("high", max))}
    out["crosscheck"] = [crosscheck(1), crosscheck(3)]
    json.dump(out, open(RES / "a4118_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(DATA / "by_day.csv", [{"day": int(d), **{f"h{x}_miss_deg": R4(np.abs(res[x][1][i]).mean()) for x in HOURS},
                                **{f"h{x}_no_noise_signed_deg": R4(zero[x][1][i].mean()) for x in HOURS}} for i, d in enumerate(DAYS)])

    # 図1
    fig, ax = plt.subplots(figsize=(8, 4.4))
    m = [out["main"][f"h{x}_deg"] for x in HOURS]; z = [rows[1][f"h{x}_deg"] for x in HOURS]
    ax.bar(range(4), m, .6, color=ORANGE, label="ぶれ5mm"); ax.plot(range(4), z, "-o", color=INK, label="ぶれ0（太陽が南北へ動く分だけ）")
    for i, y in enumerate(m):
        ax.text(i, y + .008, f"{round_half_up(y, 3):.3f}度", ha="center")
    ax.set_xticks(range(4), [f"{x}時間前後" for x in HOURS]); ax.set_ylim(0, .45); ax.set_ylabel("真南からの外れの平均（度）"); ax.set_xlabel("南中から、印を付けた時までの時間")
    ax.legend(frameon=False); ax.set_title("ぶれ5mmなら離すほどよい。ぶれ0なら、わずかに逆")
    save(fig, "a4118_by_hour.png", SRC + "。365日×200回。影の先のぼけは入れていない")
    # 図2
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, c, ls in ((4, GRAY, "-"), (0, ORANGE, "-"), (3, GRAY, "--"), (2, GRAY, ":")):
        y = [rows[i][f"h{x}_deg"] for x in HOURS]
        ax.plot(HOURS, y, ls, marker="o", color=c, label=rows[i]["case"].replace("（主）", ""))
    ax.plot(HOURS, z, "-", color=INK, marker="o", label="ぶれ0")
    ax.set_ylim(0, .82); ax.set_xticks(HOURS, [f"{x}時間" for x in HOURS]); ax.set_xlabel("南中から、印を付けた時までの時間"); ax.set_ylabel("真南からの外れの平均（度）")
    ax.legend(frameon=False); ax.set_title("印のぶれが小さいと、離しても外れは縮まなくなる")
    save(fig, "a4118_by_noise.png", SRC + "。影の先のぼけは入れていない")
    # 図3
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(DAYS, np.abs(res[1][1]).mean(1), color=ORANGE, lw=1, alpha=.55); ax.plot(DAYS, np.abs(res[3][1]).mean(1), color=ORANGE, lw=1.8)
    ax.plot(DAYS, zero[3][1][:, 0], color=INK); ax.axhline(0, color=GRAY, lw=.8)
    ax.text(172, .72, "1時間前後（外れの平均）", color=ORANGE, ha="center"); ax.text(172, .23, "3時間前後（外れの平均）", color=ORANGE, ha="center")
    ax.text(262, -.14, "3時間前後・ぶれ0の寄り（正は東、負は西）", ha="center", fontsize=10)
    ax.set_xlim(1, 365); ax.set_ylim(-.17, .79); ax.set_xlabel("年の何日目か"); ax.set_ylabel("真南からの外れ（度）")
    ax.set_title("外れは夏に大きく冬に小さい。寄りは春に東、秋に西")
    save(fig, "a4118_by_day.png", SRC + "。ぶれ5mm、1日200回")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
