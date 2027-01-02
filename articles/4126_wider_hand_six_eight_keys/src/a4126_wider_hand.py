"""4126 指の届く幅を5鍵から6鍵・8鍵に広げると、最少の置き直しは何割ずつ減るか"""
import csv, json, time
from common import *

NO = 4126
SRC = "作成者が置いた架空の旋律（乱数の種 4125）"
WIDE = (4, 5, 6, 7, 8, 9, 10, 12)


R4 = lambda x: round_half_up(x, 4)


def stat(x):
    """平均と幅（±1.96×標準誤差）"""
    return {"mean": R4(np.mean(x)), "pm": R4(half_width(x))}


def remakes(**k):
    """場を作り直した5通りの旋律"""
    return [melody(np.random.default_rng([NO * 100 + i, 1]), **k) for i in range(1, 6)]


def span(v):
    return {"min": R4(min(v)), "max": R4(max(v)), "values": [R4(x) for x in v]}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def finish(out, t0):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def one_step(x, leap, step, far):
    """いまの鍵から次の鍵へ移る割合（22鍵の外へ出るときは逆へ動く）"""
    to = {}
    for d, p in [(j, (1 - leap) * q) for j, q in enumerate(step)] + [(j, leap / len(far)) for j in far]:
        for s in (1, -1):
            y = x + s * d
            if not 0 <= y < KEYS: y = x - s * d
            to[y] = to.get(y, 0) + p / 2
    return to


def by_share(width=WIDTH, leap=LEAP, step=STEP, far=(3, 4, 5, 6, 7), notes=NOTES):
    """旋律を引かずに、割合だけをたどって出した最少の置き直しの平均（曲が限りなく多いときの値）"""
    to = [one_step(x, leap, step, far) for x in range(KEYS)]
    now = {(x, x, x): 1 / 8 for x in range(7, 15)}; total = 0.
    for _ in range(notes - 1):
        new = {}
        for (x, lo, hi), p in now.items():
            for y, q in to[x].items():
                a, b = min(lo, y), max(hi, y)
                if b - a >= width: total += p * q; a = b = y
                new[y, a, b] = new.get((y, a, b), 0) + p * q
        now = new
    return total


def less(a, b):
    """a から b へ何%減ったか（合計どうし）と、その幅"""
    r = b.sum() / a.sum(); pm = 196 * (b - r * a).std(ddof=1) / a.mean() / math.sqrt(len(a))
    return {"percent": R4(100 - 100 * r), "pm": R4(pm)}


def row_of(name, m):
    v = {w: fewest(m, w) for w in WIDE}; r = {"case": name, "tunes": len(m)}
    for w in WIDE: r[f"moves_{w}"] = R4(v[w].mean())
    for w in WIDE: r[f"less_percent_{w}"] = less(v[5], v[w])["percent"]
    return r


def main():
    t0 = time.time(); out = {"field_check": check_field()}; m = field(); v = {w: fewest(m, w) for w in WIDE}
    out["main"] = {str(w): {"moves": stat(v[w]), "less_than_5": less(v[5], v[w]), "one_over_width_percent": R4(100 - 500 / w),
                            "no_less_tunes_percent": R4((v[w] >= v[5]).mean() * 100)} for w in WIDE}
    some = v[5] > 0; assert some.all()
    out["per_tune_mean_percent"] = {str(w): R4((1 - v[w] / v[5]).mean() * 100) for w in (6, 8)}
    p = {w: (1 - v[w] / v[5]) * 100 for w in (6, 8)}
    out["per_tune_spread_percent"] = {str(w): {"p10": R4(np.percentile(p[w], 10)), "median": R4(np.median(p[w])), "p90": R4(np.percentile(p[w], 90)), "max": R4(p[w].max()),
                                               "under_10_tunes_percent": R4((p[w] < 10).mean() * 100), "over_half_tunes_percent": R4((p[w] >= 50).mean() * 100)} for w in (6, 8)}
    out["step_by_step"] = [{"from": w, "to": w + 1, "fewer": R4((v[w] - v[w + 1]).mean()), "percent": less(v[w], v[w + 1])["percent"]} for w in range(4, 9)]
    rows = [row_of("この場", m)]; rows += [row_of(f"作り直し{i}", x) for i, x in enumerate(remakes(), 1)]
    rows += [row_of(n, melody(np.random.default_rng([NO, 2]), **k)) for n, k in WALKS.items() if k]
    rows.append(row_of("4万曲", melody(np.random.default_rng([NO, 4]), 40000)))
    L = melody(np.random.default_rng([NO, 3]), 2000, 256); rows += [row_of(f"{t}音の曲", L[:, :t]) for t in (16, 32, 64, 128, 256)]
    wcsv(RES / "by_case.csv", rows)
    out["remake"] = {k: span([r[k] for r in rows[1:6]]) for k in rows[0] if k not in ("case", "tunes", "less_percent_5")}
    out["by_share_only"] = {str(w): R4(by_share(w)) for w in WIDE}
    out["by_share_less_percent"] = {str(w): R4(100 - 100 * by_share(w) / by_share(5)) for w in (4, 6, 8)}
    mid = {w: follow(m, width=w) for w in (5, 6, 8)}
    out["middle_finger"] = {str(w): {"moves": R4(mid[w].mean()), "less_percent": less(mid[5], mid[w])["percent"]} for w in mid}
    far = np.abs(np.diff(m, axis=1)) >= 3; out["where"] = {}
    for w in (5, 6, 7, 8):
        n = places(m, w)[:, 1:]; out["where"][str(w)] = {"at_leap": R4((n & far).sum(1).mean()), "not_leap": R4((n & ~far).sum(1).mean())}
    for k in ("at_leap", "not_leap"): out[f"where_less_percent_{k}"] = {str(w): R4(100 - 100 * out["where"][str(w)][k] / out["where"]["5"][k]) for w in (6, 8)}
    out["check"] = {"all_places_not_equal": {str(w): int((search(m, w)[0] != v[w]).sum()) for w in (6, 8)}}
    wcsv(DATA / "by_width.csv", [{"width": w, "moves": R4(v[w].mean()), "pm": R4(half_width(v[w])), "by_share_only": out["by_share_only"][str(w)], "less_percent": less(v[5], v[w])["percent"]} for w in WIDE])
    wcsv(DATA / "where_moved.csv", [{"width": int(w), **x} for w, x in out["where"].items()])
    finish(out, t0)

    # 図1：幅ごとの回数
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    for r in rows:
        if r["case"] in list(WALKS)[1:]: ax.plot(WIDE, [r[f"moves_{w}"] for w in WIDE], color=GRAY, lw=1, label="歩き方を変えた5通り" if r["case"] == list(WALKS)[1] else None)
    y = [v[w].mean() for w in WIDE]; ax.plot(WIDE, y, "o-", color=BLUE, lw=2.2, label="この場")
    ax.plot(WIDE, [v[5].mean() * 5 / w for w in WIDE], ":", color=INK, lw=1.3, label="幅に反比例するとした線")
    for w in (5, 6, 8): ax.annotate(f"{round_half_up(v[w].mean(), 1)}回", (w, v[w].mean()), xytext=(-6, -16), textcoords="offset points", ha="right", fontsize=10, color=BLUE, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xlim(3.5, 12.5); ax.set_ylim(0, 20); ax.set_xticks(WIDE); ax.set_xlabel("手の幅（鍵の数）"); ax.set_ylabel("最少の置き直し（1曲の平均、回）")
    ax.set_title("6鍵で2割あまり、8鍵で約5割減る"); ax.legend(frameon=False)
    save(fig, "a4126_moves_by_width.png", SRC + "。64音、歩き方ごとに4,000曲", y=-.03)

    # 図2：とんだ音・とばない音の内わけ
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    for i, w in enumerate((5, 6, 8)):
        p, q = out["where"][str(w)]["at_leap"], out["where"][str(w)]["not_leap"]
        ax.bar(i, p, .55, color=BLUE, edgecolor="white", hatch="///", label="3鍵以上とんだ音で" if i == 0 else None); ax.bar(i, q, .55, bottom=p, color=BLUE, edgecolor="white", label="とばない音で" if i == 0 else None)
        for yy, t in ((p / 2, p), (p + q / 2, q)): ax.text(i, yy, f"{round_half_up(t, 1)}回", ha="center", va="center", color=INK, fontsize=11, bbox=dict(fc="white", ec="none", pad=1.5))
        ax.text(i, p + q + .15, f"計 {round_half_up(v[w].mean(), 1)}回", ha="center")
    ax.set_xticks(range(3), ["5鍵", "6鍵", "8鍵"]); ax.set_ylim(0, 10.8); ax.set_xlabel("手の幅"); ax.set_ylabel("最少の置き直し（1曲の平均、回）")
    ax.set_title("とんだ音でも、とばない音でも減る"); ax.legend(frameon=False, loc="upper right")
    save(fig, "a4126_leap_or_not.png", SRC + "。64音、4,000曲", y=-.03)

    # 図3：歩き方ごとの減る割合
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); by = {r["case"]: r for r in rows}; names = list(WALKS) + ["16音の曲", "256音の曲"]
    for i, n in enumerate(names):
        for w, mk in ((6, "o"), (8, "s")):
            x = by[n][f"less_percent_{w}"]; ax.plot(x, i, mk, color=BLUE if i == 0 else GRAY, ms=8, label=f"{w}鍵に広げる" if i == 0 else None); ax.text(x + 1, i, f"{round_half_up(x, 1)}%", va="center", fontsize=9.5)
    ax.set_yticks(range(len(names)), [n.split("（")[0] for n in names]); ax.invert_yaxis(); ax.set_xlim(0, 70); ax.set_xlabel("5鍵のときより減る割合（%）")
    ax.set_title("減る割合は、歩き方と曲の長さで数ポイント動く"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.16), ncol=2)
    save(fig, "a4126_less_by_walk.png", SRC + "ほか。16音・256音は2,000曲、ほかは4,000曲", y=-.13)


if __name__ == "__main__":
    main()
