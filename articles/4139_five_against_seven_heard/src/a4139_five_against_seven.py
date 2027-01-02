"""4139 5つと7つに分ける打を重ね、手がぶれるとき、別々に聞こえる打がちょうど11回になる周の割合"""
import csv, itertools, json, time
from common import *

NO = 4139
SRC = "出典：作成者が置いた架空の型（記事4139）。"
R4 = lambda x: round_half_up(x, 4)


def pct(x):
    """割合（%）"""
    return R4(float(np.mean(x)) * 100)


def pm(x, scale=1.0):
    """平均の幅（±1.96×標準誤差）"""
    return R4(half_width(x) * scale)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

RUNS = 40000


def claps(rng, a, b, people, runs=RUNS, shake=SHAKE):
    """1周の打の時刻（回×打、秒）。a つに分ける組と b つに分ける組が、people 人ずつ"""
    base = np.concatenate([np.repeat(split_times(a), people), np.repeat(split_times(b), people)])
    return base + shake * rng.standard_normal((runs, len(base)))


def from_first(times, lap=LAP_SEC, width=TOGETHER):
    """もう1つの決まり：まとまりの始めの打から width 秒以上たった打を、次の新しい打と数える。
    1周でいちばん長い間の次の打から数え始める"""
    t = np.sort(times % lap, axis=1); n = t.shape[1]
    gap = np.diff(np.concatenate([t, t[:, :1] + lap], axis=1), axis=1)
    order = (gap.argmax(1)[:, None] + 1 + np.arange(n)) % n
    t = np.take_along_axis(t, order, 1); t = (t - t[:, :1]) % lap
    count, first = np.ones(len(t), int), np.zeros(len(t))
    for i in range(1, n):
        new = t[:, i] - first >= width
        count += new; first = np.where(new, t[:, i], first)
    return count


def side(x):
    """標準の山の形で、x より小さい割合"""
    return (1 + math.erf(x / math.sqrt(2))) / 2


def near_places(a, b, shake=SHAKE, width=TOGETHER):
    """1人ずつのとき、そろう所と、いちばん近い2か所とで、1つに聞こえる割合（式）"""
    sd = shake * math.sqrt(2); d = LAP_SEC / (a * b)
    return [side((width - g) / sd) - side((-width - g) / sd) for g in (0, d, d)]


def summary(h, standard):
    return {"exact": pct(h == standard), "exact_pm": pm(h == standard, 100), "fewer": pct(h < standard), "more": pct(h > standard), "mean": R4(h.mean())}


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    make = lambda seed, a, b, n, **kw: claps(np.random.default_rng(seed + [a, b, n]), a, b, n, **kw)
    first, again = [NO, 1], [[NO * 100 + i, 1] for i in range(1, 6)]

    # ---- 分け方と人数 ----
    rows, spread = [], []
    for a, b in ((5, 7), (3, 4), (7, 8)):
        std = a + b - math.gcd(a, b)
        for n in ((1, 2, 3, 4, 5, 6, 7, 8, 10, 12) if (a, b) == (5, 7) else (1, 2, 3, 6, 10)):
            h = sounds(make(first, a, b, n)); r = {"parts": f"{a}対{b}", "people": n, "standard": std, **summary(h, std)}
            if n in (1, 3, 6) and (a, b) != (7, 8) or (a, b) == (5, 7) and n in (4, 5):
                v = [sounds(make(s, a, b, n)) for s in again]
                r |= {"remake_min": min(pct(q == std) for q in v), "remake_max": max(pct(q == std) for q in v),
                      "remake_mean_min": min(R4(q.mean()) for q in v), "remake_mean_max": max(R4(q.mean()) for q in v)}
            else:
                r |= {"remake_min": "", "remake_max": "", "remake_mean_min": "", "remake_mean_max": ""}
            rows.append(r)
            if (a, b) == (5, 7):
                spread += [{"people": n, "sounds": int(q), "laps": int((h == q).sum()), "percent": pct(h == q)} for q in np.unique(h)]
    out["by_people"] = rows
    wcsv(RES / "by_people.csv", rows); wcsv(DATA / "sounds_5_7.csv", spread)

    # ---- 1人ずつは、近い3か所の式でほぼ出る ----
    p0, p1, p2 = near_places(5, 7)
    lined = p0 * (1 - p1) * (1 - p2); other = (1 - p0) * (p1 * (1 - p2) + p2 * (1 - p1))
    t = make(first, 5, 7, 1); h = sounds(t); d = np.abs(t[:, 0] - t[:, 5]) < TOGETHER
    out["one_person_formula"] = {"lined_up_pair_heard_as_one": R4(p0 * 100), "next_nearest_heard_as_one": R4(p1 * 100), "exact": R4((lined + other) * 100),
                                 "exact_and_lined_up_pair_is_one": R4(lined * 100), "exact_but_another_pair_is_one": R4(other * 100),
                                 "counted_exact_and_lined_up_pair_is_one": pct((h == 11) & d), "counted_exact_but_another_pair_is_one": pct((h == 11) & ~d)}

    # ---- 1つに聞こえる決まりとぶれを変える（5対7） ----
    rules = []
    for name, kw, width in (("主な決まり（30ミリ秒・ぶれ20ミリ秒）", {}, .03), ("ぶれ10ミリ秒", {"shake": .01}, .03), ("ぶれ30ミリ秒", {"shake": .03}, .03),
                            ("つながる幅20ミリ秒", {}, .02), ("つながる幅40ミリ秒", {}, .04), ("つながる幅50ミリ秒", {}, .05)):
        for n in (1, 3, 6):
            rules.append({"rule": name, "people": n, "laps": RUNS, **summary(sounds(make(first, 5, 7, n, **kw), width=width), 11)})
    for n in (1, 3, 6):
        rules.append({"rule": "まとまりの始めの打から30ミリ秒で切る", "people": n, "laps": 8000, **summary(from_first(make(first, 5, 7, n, runs=8000)), 11)})
    out["rules_5_7"] = rules
    wcsv(RES / "rules_5_7.csv", rules)
    big = []
    for n in (1, 3, 6):                                # 始めの打から切る決まりを、別の種5つで4万周ずつ
        v = [from_first(make(s, 5, 7, n)) for s in again]; q = np.concatenate(v)
        big.append({"people": n, "laps": len(q), "exact_laps": int((q == 11).sum()), "exact": pct(q == 11), "fewest": int(q.min()), "mean": R4(q.mean())})
    out["from_first_200000"] = big

    # ---- 別の作り：1周ずつ、時刻を並べて間を数える ----
    rng = np.random.default_rng([NO, 9]); c = 0
    for _ in range(4000):
        t = sorted((x + rng.normal(0, .02)) % 2 for m in (5, 7) for i in range(m) for x in [2 * i / m] * 3)
        c += sum((t[(i + 1) % len(t)] - t[i]) % 2 >= .03 for i in range(len(t))) == 11
    out["one_lap_at_a_time"] = {"laps": 4000, "people": 3, "exact": R4(c / 40)}

    # ---- 図1：3人ずつの1周 ----
    t = make(first, 5, 7, 3); h = sounds(t); e = int(np.flatnonzero(h == 13)[0]); u = t[e]
    hb = int(from_first(u[None])[0]); out["example"] = {"lap": e + 1, "sounds": int(h[e]), "from_first": hb}
    fig, ax = plt.subplots(figsize=(9, 3.6)); s = np.sort(u % LAP_SEC)
    cut = np.flatnonzero(np.diff(np.append(s, s[0] + LAP_SEC)) >= TOGETHER); s2 = np.concatenate([s, s + LAP_SEC])
    for i, k in enumerate(cut):
        lo, hi_ = s2[k + 1], s2[cut[i + 1] if i + 1 < len(cut) else cut[0] + len(s)]
        o = -LAP_SEC if lo > LAP_SEC - .1 else 0       # 周の始めにかかるまとまりは、左の端に描く
        ax.plot([lo + o - .006, hi_ + o + .006], [0, 0], color=BROWN, lw=9, solid_capstyle="butt")
    for m, off, yy, col in ((5, 0, 2, BLUE), (7, 15, 1, ORANGE)):
        ax.plot(split_times(m), [yy] * m, "|", ms=26, color=INK, mew=.8)
        for j in range(3):
            ax.plot(u[off + j:off + 3 * m:3], [yy + .16 * (j - 1)] * m, "o", ms=5.5, color=col)
    ax.set_xlim(-.1, LAP_SEC + .0); ax.set_ylim(-.6, 2.6); ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["5つに分ける3人", "7つに分ける3人", "1つに聞こえるまとまり"])
    ax.set_xlabel("1周の中の時刻（秒。縦の線はぶれがないときの打）"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_title(f"3人ずつの1周の例：別々に聞こえる打は{int(h[e])}回")
    save(fig, f"a{NO}_one_lap.png", SRC + "平均の約13回と同じ回数になった周のうち、いちばん早く出たもの", y=-.06)

    # ---- 図2：回数の散らばり ----
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.8), sharex=True)
    for ax, n in zip(axes, (1, 3, 6)):
        q = [r for r in spread if r["people"] == n]; r = next(r for r in rows if r["parts"] == "5対7" and r["people"] == n)
        for z in q:
            k = z["sounds"]
            ax.bar(k, z["percent"], .78, color=BLUE if k == 11 else "white", edgecolor=BLUE if k == 11 else GRAY, hatch=None if k == 11 else "///" if k < 11 else "\\\\\\", lw=.8)
        ax.text(11, r["exact"] + 1.5, f"{round_half_up(r['exact'], 1):.1f}%", ha="center", fontsize=10, zorder=5, bbox=dict(fc="white", ec="none", pad=1))
        ax.axvline(r["mean"], color=INK, ls=":", lw=1.5); ax.set_ylim(0, 66 if n == 1 else 38); ax.set_ylabel("周（%）")
        ax.set_title(f"1組{n}人（平均{round_half_up(r['mean'], 2):.2f}回）", fontsize=11, loc="left")
    axes[2].set_xlabel("別々に聞こえる打の数（青はちょうど11回、斜線は11回より少ない周と多い周、点線は平均）"); axes[2].set_xticks(range(5, 20)); axes[2].set_xlim(4.5, 19.5)
    fig.suptitle("平均が11回でも、ちょうど11回の周が多いとは限らない", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_spread.png", SRC + "40,000周ずつ。打の間が30ミリ秒たたなければ、つながって1つに聞こえると決めた")

    # ---- 図3：人数と決まり ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); five = [r for r in rows if r["parts"] == "5対7"]
    ax.plot([r["people"] for r in five], [r["exact"] for r in five], "o-", color=BLUE, label="前の打から30ミリ秒たたない打をつなげる")
    ax.plot([r["people"] for r in big], [r["exact"] for r in big], "s--", color=GRAY, label="まとまりの始めの打から30ミリ秒で切る（1・3・6人）")
    for r in five:
        up = r["people"] in (1, 6, 7, 8, 10, 12)
        ax.text(r["people"] + .12, r["exact"] + (1.6 if up else -3.6), f"{round_half_up(r['exact'], 1):.1f}", fontsize=9)
    ax.set_xticks(range(1, 13)); ax.set_ylim(-1.5, 66); ax.set_xlabel("1組の人数"); ax.set_ylabel("ちょうど11回に聞こえる周（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("人数を増やすと、下がってから上がり、また下がる")
    save(fig, f"a{NO}_by_people.png", SRC + "青は40,000周ずつ、灰色は200,000周ずつ")
    dump(out); print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
