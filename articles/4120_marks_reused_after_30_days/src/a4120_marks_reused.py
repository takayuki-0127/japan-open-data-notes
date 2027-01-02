"""4120 時計を見て付けた印を30日後に使うときの、時計の時刻とのずれ"""
import csv, json, time
from common import *

SEED = 4120
SRC = "作成者が置いた架空の庭（北緯35度・棒1m。乱数なし）"
R4 = lambda x: round_half_up(x, 4)
MONTHS12 = (15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349)


def wrap(day):
    return (day - 1) % 365 + 1


def marks_of(day, fine=1.0, phi=PHI):
    """時計を見て fine 分ごとに付けた印。時計の12時からの分、影の向き、影の先の点（太陽の高さが1度より上の間）"""
    f = np.arange(-450, 450 + 1e-9, fine)
    h = (f + float(sun(day)[1])) / 4
    v = sun_vector(h, sun(day, h)[0], phi); k = height_of(v) > 1
    return f[k], unwound(v[k], h[k]), shadow_tip(v[k])


def unwound(v, h):
    a = np.unwrap(shadow_turn_of(v) * RAD) / RAD
    return a - 360 * np.round(np.interp(0, h, a) / 360)


def use(marks, day, step=10.0, phi=PHI, span=240):
    """印を day 日目に使う。返り値：使う時計の時刻、向きで読んだ差、先の点で読んだ差（分。正は進み）"""
    t = np.arange(-span, span + 1e-9, step)
    h = (t + float(sun(day)[1])) / 4
    v = sun_vector(h, sun(day, h)[0], phi); ok = height_of(v) > LOW
    f, turn, tip = marks
    by_turn = np.interp(unwound(v[ok], h[ok]), turn, f)
    p = shadow_tip(v[ok])
    by_tip = f[((p[:, None] - tip[None]) ** 2).sum(-1).argmin(1)]
    return t[ok], by_turn - t[ok], by_tip - t[ok]


def reuse(gap, step=10.0, fine=1.0, phi=PHI, span=240):
    r = [[np.abs(x).mean() for x in use(marks_of(d, fine, phi), wrap(d + gap), step, phi, span)[1:]] for d in DAYS]
    a = np.array(r); return a[:, 0], a[:, 1]


def reuse_with_noise(seed, gap=30, noise=0.005, blur=0.0, reads=20):
    """使う日の読みだけに、影の先のぶれ（東西・南北、m）と、ぼけのどこを先と読むかの散り（太陽の半径、度）を入れる。印は正しい。reads 回の平均"""
    rng = np.random.default_rng(seed); out = np.empty((365, 2))
    for i, d in enumerate(DAYS):
        f, turn, tip = marks_of(d); day = wrap(d + gap); t = np.arange(-240, 241, 10.0)
        h = (t + float(sun(day)[1])) / 4; v = sun_vector(h, sun(day, h)[0]); ok = height_of(v) > LOW
        v, h, t = v[ok], h[ok], t[ok]; p = shadow_tip(v)[None]; n = (reads, len(t))
        long = 1 / np.tan((height_of(v) + rng.uniform(-1, 1, n) * blur) * RAD) / np.hypot(p[..., 0], p[..., 1])
        q = p * long[..., None] + rng.normal(0, noise, n + (2,))
        base = unwound(v, h); a = base + (shadow_turn(q) - base + 180) % 360 - 180
        by_tip = f[((q[:, :, None] - tip[None, None]) ** 2).sum(-1).argmin(-1)]
        out[i] = np.abs(np.interp(a, turn, f) - t).mean(), np.abs(by_tip - t).mean()
    return out[:, 0], out[:, 1]


def summ(a, b):
    return {"turn_min": R4(a.mean()), "tip_min": R4(b.mean()), "turn_better_days": int((a < b).sum()), "turn_better_pct": R4((a < b).mean() * 100),
            "turn_low": R4(a.min()), "turn_high": R4(a.max()), "tip_low": R4(b.min()), "tip_high": R4(b.max())}


def runs(mask):
    w = np.where(mask)[0] + 1
    return [[int(x), int(y)] for x, y in zip(w[np.r_[True, np.diff(w) > 1]], w[np.r_[np.diff(w) > 1, True]])]


def crosscheck(day, gap=30):
    """別の作り：高さと向きを1点ずつ三角の式で出し、印を1つずつ見ていく。向きは、はさむ2つの印から割り出す"""
    def place(d, clock):
        ha = (clock + float(sun(d)[1])) / 4
        de = math.radians(float(sun(d, ha)[0])); p = math.radians(PHI); x = math.radians(ha)
        up = math.asin(math.sin(p) * math.sin(de) + math.cos(p) * math.cos(de) * math.cos(x))
        turn = math.degrees(math.atan2(math.sin(x) * math.cos(de), math.cos(x) * math.cos(de) * math.sin(p) - math.sin(de) * math.cos(p)))
        L = 1 / math.tan(up)
        return math.degrees(up), turn, L * math.sin(math.radians(turn)), L * math.cos(math.radians(turn))
    m = [(c, *q) for c in range(-450, 451) for q in [place(day, c)] if q[0] > 1]
    a = b = n = 0
    for t in range(-240, 241, 10):
        up, turn, x, y = place(wrap(day + gap), t)
        if up <= LOW:
            continue
        n += 1
        b += abs(min(m, key=lambda q: (q[3] - x) ** 2 + (q[4] - y) ** 2)[0] - t)
        for p, q in zip(m, m[1:]):
            if p[2] <= turn <= q[2]:
                a += abs(p[0] + (turn - p[2]) / (q[2] - p[2]) - t); break
        else:
            a += abs((m[0][0] if turn < m[0][2] else m[-1][0]) - t)
    return R4(a / n), R4(b / n)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    a, b = reuse(30); ahead = sun(DAYS)[1]
    out["main"] = summ(a, b)
    out["turn_better_runs"] = runs(a < b)
    gapmin = np.abs(np.roll(ahead, -30) - ahead)
    out["clock_part"] = {"mean_min": R4(gapmin.mean()), "max_min": R4(gapmin.max())}
    out["by_start"] = [{"name": n, "day": d, "turn_min": R4(a[d - 1]), "tip_min": R4(b[d - 1]), "clock_part_min": R4(gapmin[d - 1])}
                       for n, d in (("春", 80), ("夏", 172), ("秋", 266), ("10月中ごろ", 290), ("冬", 356))]
    lo, hi = 289, 365
    late = np.r_[np.arange(289, 366), np.arange(1, 21)] - 1
    rest = np.setdiff1d(np.arange(365), late)
    out["late_period"] = {"days": len(late), "turn_better_days": int((a < b)[late].sum()), "turn_min": R4(a[late].mean()), "tip_min": R4(b[late].mean()),
                          "rest_days": len(rest), "rest_turn_better_days": int((a < b)[rest].sum()), "rest_turn_min": R4(a[rest].mean()), "rest_tip_min": R4(b[rest].mean())}
    rows = [{"case": "30日後（主）", **out["main"]}]
    for name, g, k in (("7日後", 7, {}), ("14日後", 14, {}), ("60日後", 60, {}), ("90日後", 90, {}), ("180日後", 180, {}),
                       ("30日後・北緯26度", 30, {"phi": 26.0}), ("30日後・北緯43度", 30, {"phi": 43.0}), ("30日後・10時〜14時だけ", 30, {"span": 120}),
                       ("30日後・印を0.5分ごと", 30, {"fine": .5}), ("30日後・5分おきに読む", 30, {"step": 5.0})):
        rows.append({"case": name, **summ(*reuse(g, **k))})
    for i, (name, k) in enumerate((("30日後・使う日の読みに5mmのぶれ", {}), ("30日後・使う日の読みに5mmのぶれと、影の先のぼけ", {"blur": SUN_HALF}))):
        x, y = reuse_with_noise([SEED, i + 1], **k); rows.append({"case": name, **summ(x, y)})
        out[("noise_5mm", "noise_5mm_and_blur")[i]] = {"turn_better_runs": runs(x < y), "late_turn_better_days": int((x < y)[late].sum())}
    wcsv(RES / "by_rule.csv", rows)
    # 15日・30日おきに付け直す
    again = []
    for every in (15, 30):
        x, y = [], []
        for d in DAYS:
            s = 1 + (d - 1) // every * every
            _, p, q = use(marks_of(s), int(d)); x.append(np.abs(p).mean()); y.append(np.abs(q).mean())
        again.append({"every_days": every, "turn_min": R4(np.mean(x)), "tip_min": R4(np.mean(y)), "turn_day_max": R4(max(x)), "tip_day_max": R4(max(y))})
    wcsv(RES / "marked_again.csv", again)
    out["by_month_start"] = [{"month": i + 1, "day": d, "turn_min": R4(a[d - 1]), "tip_min": R4(b[d - 1])} for i, d in enumerate(MONTHS12)]
    out["crosscheck"] = [{"day": d, "other_way_turn_tip": list(crosscheck(d)), "this_way_turn_tip": [R4(a[d - 1]), R4(b[d - 1])]} for d in (80, 172, 266, 290, 356)]
    json.dump(out, open(RES / "a4120_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(DATA / "by_start_day.csv", [{"day": int(d), "turn_min": R4(a[i]), "tip_min": R4(b[i]), "clock_part_min": R4(gapmin[i])} for i, d in enumerate(DAYS)])

    # 図1
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.fill_between(DAYS, 0, 1, where=a < b, transform=ax.get_xaxis_transform(), color=GRAY, alpha=.25, lw=0, step="mid")
    ax.plot(DAYS, a, color=ORANGE, lw=2); ax.plot(DAYS, b, color=GREEN, lw=2)
    ax.text(112, 41.5, "影の向きで読む", color=ORANGE); ax.text(28, 9.5, "影の先の点で読む", color=GREEN)
    ax.text(314.5, 39, "灰色：\n向きの方が\nよい日", ha="center", fontsize=9)
    ax.set_xlim(1, 365); ax.set_ylim(0, 46); ax.set_xlabel("印を付けた日（年の何日目か）"); ax.set_ylabel("30日後の、時計とのずれの平均（分）")
    ax.set_title("先の点の方がよい日が多いが、10月中ごろ〜1月中ごろの印は多くの日で逆")
    save(fig, "a4120_by_start_day.png", SRC + "。時計の8時〜16時の10分おき")
    # 図2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.5, 1]}); g = [rows[i] for i in (1, 2, 0, 3, 4, 5)]
    for j, (k, c, l) in enumerate((("turn_min", ORANGE, "影の向き"), ("tip_min", GREEN, "影の先の点"))):
        y = [r[k] for r in g]; x = np.arange(6) + (j - .5) * .38; axes[0].bar(x, y, .36, color=c, label=l)
        for p, q in zip(x, y):
            axes[0].text(p, q + 1, f"{round_half_up(q, 1):.1f}", ha="center", fontsize=8.5)
    axes[0].set_xticks(range(6), ["7日後", "14日後", "30日後", "60日後", "90日後", "180日後"]); axes[0].set_ylabel("時計とのずれの平均（分）"); axes[0].legend(frameon=False); axes[0].set_title("使う日が遠いほど", fontsize=12)
    q = [rows[6], rows[0], rows[7]]; y = [r["turn_better_pct"] for r in q]; axes[1].bar(range(3), y, .55, color=[GRAY, ORANGE, GRAY])
    for i, s in enumerate(y):
        axes[1].text(i, s + 1, f"{round_half_up(s, 0):.0f}%", ha="center")
    axes[1].set_xticks(range(3), ["北緯26度", "北緯35度", "北緯43度"]); axes[1].set_ylabel("向きの方がよい始めの日（%）"); axes[1].set_ylim(0, 50); axes[1].set_title("30日後、緯度を変えると", fontsize=12)
    fig.tight_layout(); save(fig, "a4120_by_gap_latitude.png", "作成者が置いた架空の庭（左は北緯35度、棒1m。乱数なし）。始めの日365通り")
    # 図3
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, d in zip(axes, (80, 290)):
        f, _, tip = marks_of(d); k = (f >= -240) & (f <= 240); ax.plot(tip[k, 0], tip[k, 1], color=INK, lw=1.2); w = k & (f % 60 == 0)
        ax.plot(tip[w, 0], tip[w, 1], "o", color=INK, ms=4, label=f"印（{d}日目）")
        for c, p in zip(f[w][::2], tip[w][::2]):
            ax.annotate(f"{int(12 + c / 60)}時", p, xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8)
        f2, _, t2 = marks_of(d + 30); k = (f2 >= -240) & (f2 <= 240); w = k & (f2 % 60 == 0)
        ax.plot(t2[k, 0], t2[k, 1], color=GREEN, lw=1.2); ax.plot(t2[w, 0], t2[w, 1], "o", color=GREEN, ms=4, label=f"30日後（{d + 30}日目）の影の先")
        ax.plot(0, 0, "^", color=BROWN); ax.set_aspect("equal"); ax.set_ylim(*((-.15, 1.5) if d == 80 else (-.3, 4.6))); ax.set_xlabel("東へ（m。負は西）"); ax.legend(frameon=False, fontsize=9, loc="upper center")
        ax.set_title(f"{d}日目の印：向き {round_half_up(a[d - 1], 1)}分・先の点 {round_half_up(b[d - 1], 1)}分", fontsize=11.5)
    axes[0].set_ylabel("北へ（m）"); fig.tight_layout()
    save(fig, "a4120_two_examples.png", SRC + "。点は時計の8時から16時の1時間おき。三角は棒の根元")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
