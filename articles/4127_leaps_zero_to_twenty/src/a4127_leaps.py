"""4127 3〜7鍵とぶ音が0%・10%・20%と増えると、最少の置き直しは何回ずつか"""
import csv, json, time
from common import *

NO = 4127
SRC = "作成者が置いた架空の旋律（乱数の種 4125）"
LEAPS = (0, .05, .10, .20, .40)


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


def far_only(rng, low, many, leap=LEAP):
    """とぶ幅だけを変えた旋律（low 鍵から many 通り）。ほかの引き方は共通の場と同じ"""
    x = rng.integers(7, 15, TUNES); u = rng.random((TUNES, NOTES - 1, 3)); out = [x]
    for i in range(NOTES - 1):
        a, b, c = u[:, i].T
        d = np.where(a < leap, low + np.floor(b * many).astype(int), np.where(b < STEP[0], 0, np.where(b < STEP[0] + STEP[1], 1, 2)))
        y = np.where(c < .5, x + d, x - d); x = np.where((y < 0) | (y >= KEYS), 2 * x - y, y); out.append(x)
    return np.stack(out, 1)


def parts(m):
    """置き直しを、とんだ音の所と、とばない音の所に分ける"""
    move = np.abs(np.diff(m, axis=1)); new = places(m)[:, 1:]; far = move >= 3
    r = {"leaps_per_tune": R4(far.sum(1).mean()), "moved_at_leap": R4((new & far).sum(1).mean()), "moved_not_leap": R4((new & ~far).sum(1).mean()),
         "moved_share_not_leap_percent": R4(new[~far].mean() * 100)}
    if far.any():
        r["moved_share_leap_percent"] = R4(new[far].mean() * 100); r["leap_part_of_moves_percent"] = R4((new & far).sum() / new.sum() * 100)
        r["by_distance_percent"] = {str(k): R4(new[move == k].mean() * 100) for k in range(3, 8)}
    return r


def row_of(name, seed, w=WIDTH, tunes=TUNES, **k):
    r = {"case": name, "tunes": tunes}
    for p in LEAPS:
        x = fewest(melody(np.random.default_rng(seed), tunes, leap=p, **k), w); r[f"moves_{round(p * 100)}"] = R4(x.mean()); r[f"pm_{round(p * 100)}"] = R4(half_width(x))
    return r


def main():
    t0 = time.time(); out = {"field_check": check_field()}; m = field()
    rows = [row_of("この場", FIELD_SEED)]; rows += [row_of(f"作り直し{i}", [NO * 100 + i, 1]) for i in range(1, 6)]
    for n, k in WALKS.items():
        if k: rows.append(row_of(n.split("（")[0], [NO, 2], **{a: b for a, b in k.items() if a != "leap"}))
    rows.append(row_of("4万曲", [NO, 4], tunes=40000)); rows += [row_of(f"手の幅{w}鍵", FIELD_SEED, w) for w in (6, 8)]
    wcsv(RES / "by_case.csv", rows); q = rows[0]
    out["main"] = {str(round(p * 100)): {"mean": q[f"moves_{round(p * 100)}"], "pm": q[f"pm_{round(p * 100)}"]} for p in LEAPS}
    def rise(r): return {"0_to_10": R4(r["moves_10"] - r["moves_0"]), "10_to_20": R4(r["moves_20"] - r["moves_10"]), "20_to_40_per_10": R4((r["moves_40"] - r["moves_20"]) / 2)}
    out["rise_per_10_points"] = {r["case"]: rise(r) for r in rows}
    out["ratio_to_0"] = {k: R4(q[f"moves_{k}"] / q["moves_0"]) for k in (10, 20)}
    out["remake"] = {f"moves_{k}": span([r[f"moves_{k}"] for r in rows[1:6]]) for k in (0, 5, 10, 20, 40)}
    out["by_share_only"] = {str(round(p * 100)): R4(by_share(leap=p)) for p in LEAPS}
    out["parts"] = {str(round(p * 100)): parts(melody(np.random.default_rng(FIELD_SEED), leap=p)) for p in LEAPS}

    # とぶ幅を3〜4鍵だけ・5〜7鍵だけにする（とぶ割合は10%のまま）
    def near_far(s): return [fewest(far_only(np.random.default_rng(s), a, b)) for a, b in ((3, 2), (5, 3))]
    a, b = near_far(FIELD_SEED); out["leap_size"] = {"3〜7鍵（この場）": {"mean": q["moves_10"], "pm": q["pm_10"], "by_share_only": out["by_share_only"]["10"]},
        "3〜4鍵だけ": {**stat(a), "by_share_only": R4(by_share(far=(3, 4)))}, "5〜7鍵だけ": {**stat(b), "by_share_only": R4(by_share(far=(5, 6, 7)))}}
    re = [near_far([NO * 100 + i, 1]) for i in range(1, 6)]
    out["leap_size_remake"] = {"3〜4鍵だけ": span([x[0].mean() for x in re]), "5〜7鍵だけ": span([x[1].mean() for x in re])}
    out["leap_size_parts"] = {"3〜4鍵だけ": parts_short(far_only(np.random.default_rng(FIELD_SEED), 3, 2)), "5〜7鍵だけ": parts_short(far_only(np.random.default_rng(FIELD_SEED), 5, 3))}
    out["check"] = {"far_only_same_as_field": bool((far_only(np.random.default_rng(FIELD_SEED), 3, 5) == m).all()),
                    "all_places_not_equal": {str(round(p * 100)): int((lambda z: (search(z)[0] != fewest(z)).sum())(melody(np.random.default_rng(FIELD_SEED), leap=p))) for p in (0, .2)}}
    wcsv(DATA / "moves_by_leap.csv", [{"leap_percent": k, "moves": q[f"moves_{k}"], "pm": q[f"pm_{k}"], "by_share_only": out["by_share_only"][str(k)], "leaps_per_tune": out["parts"][str(k)]["leaps_per_tune"],
         "moved_at_leap": out["parts"][str(k)]["moved_at_leap"], "moved_not_leap": out["parts"][str(k)]["moved_not_leap"]} for k in (0, 5, 10, 20, 40)])
    wcsv(DATA / "moved_by_distance.csv", [{"distance": k, "at_10_percent": out["parts"]["10"]["by_distance_percent"][str(k)], "at_20_percent": out["parts"]["20"]["by_distance_percent"][str(k)]} for k in range(3, 8)])
    finish(out, t0)

    # 図1
    xs = (0, 5, 10, 20, 40); fig, ax = plt.subplots(figsize=(8.8, 4.9))
    for i, r in enumerate(rows[6:11]): ax.plot(xs, [r[f"moves_{k}"] for k in xs], color=GRAY, lw=1, label="歩き方を変えた5通り" if i == 0 else None)
    ax.plot(xs, [q[f"moves_{k}"] for k in xs], "o-", color=BLUE, lw=2.2, label="この場")
    ax.plot(xs, [q["moves_0"] + out["parts"][str(k)]["leaps_per_tune"] for k in xs], ":", color=INK, lw=1.3, label="とぶ音の数だけ増えるとした線")
    for k in (0, 10, 20): ax.annotate(f"{round_half_up(q[f'moves_{k}'], 1)}回", (k, q[f"moves_{k}"]), xytext=(9, -15), textcoords="offset points", fontsize=10, color=BLUE, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xlim(-1, 42); ax.set_ylim(0, 33); ax.set_xticks(xs); ax.set_xlabel("3〜7鍵とぶ音の割合（%）"); ax.set_ylabel("最少の置き直し（1曲の平均、回）")
    ax.set_title("とぶ音が10ポイント増えるごとに、3.4〜3.8回ずつ増える"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a4127_moves_by_leap.png", SRC + "ほか。64音、手の幅5鍵、4,000曲", y=-.03)
    # 図2
    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    for i, k in enumerate((0, 10, 20)):
        p = out["parts"][str(k)]; a, b = p["moved_at_leap"], p["moved_not_leap"]
        ax.bar(i, b, .55, color=BLUE, edgecolor="white", label="とばない音で" if i == 0 else None); ax.bar(i, a, .55, bottom=b, color=BLUE, edgecolor="white", hatch="///", label="3鍵以上とんだ音で" if i == 0 else None)
        ax.text(i, b / 2, f"{round_half_up(b, 1)}回", ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1.5))
        if a: ax.text(i, b + a / 2, f"{round_half_up(a, 1)}回", ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1.5))
        ax.text(i, a + b + .2, f"計 {round_half_up(q[f'moves_{k}'], 1)}回", ha="center")
    ax.set_xticks(range(3), ["0%", "10%", "20%"]); ax.set_ylim(0, 15); ax.set_xlabel("3〜7鍵とぶ音の割合"); ax.set_ylabel("最少の置き直し（1曲の平均、回）")
    ax.set_title("とぶ音が増えると、とばない音での置き直しは減る"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a4127_where_moved.png", SRC + "。64音、4,000曲", y=-.03)
    # 図3
    fig, ax = plt.subplots(figsize=(7.8, 4.2)); y = [out["parts"]["10"]["moved_share_not_leap_percent"]] + [out["parts"]["10"]["by_distance_percent"][str(k)] for k in range(3, 8)]
    ax.bar(range(6), y, .6, color=BLUE, hatch=["", *["///"] * 5], edgecolor="white")
    for i, t in enumerate(y): ax.text(i, t + 1.5, f"{round_half_up(t, 1)}%", ha="center", fontsize=10)
    ax.set_xticks(range(6), ["0〜2鍵\n（とばない）", *[f"{k}鍵" for k in range(3, 8)]]); ax.set_ylim(0, 112); ax.set_ylabel("その音で置き直した割合（%）"); ax.set_xlabel("前の音から動いた鍵の数")
    ax.set_title("3鍵とんだ音の約7割は、今の手のまま弾ける"); save(fig, "a4127_moved_by_distance.png", SRC + "。とぶ音10%、4,000曲。5鍵以上は手の幅5鍵では必ず置き直す", y=-.06)


def parts_short(m):
    r = parts(m); r.pop("by_distance_percent"); return r


if __name__ == "__main__":
    main()
