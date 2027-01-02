"""4128 何音先まで見て手の場所を決めれば、置き直しは最少の1割増し以内に収まるか"""
import csv, json, time
from common import *

NO = 4128
SRC = "作成者が置いた架空の旋律（乱数の種 4125）"
LOOKS = tuple(range(17))
LINES = (20, 10, 5)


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


def hand_track(tune, look=None):
    """1曲を1音ずつ進めて、手の場所の列を返す（図と確かめ用。決まりを書き直した別の作り）。
    look が数なら、手の外の音が来たとき先の look 音まで見て置く。None なら終わりまで見る（最少）"""
    at = None; row = []
    for i, x in enumerate(tune):
        if at is None or not at <= x <= at + 4:
            got = [x]
            for y in tune[i + 1:] if look is None else tune[i + 1:i + 1 + look]:
                if max(got + [y]) - min(got + [y]) > 4: break
                got.append(y)
            at = math.floor((max(got) - 4 + min(got)) / 2)
        row.append(at)
    return row


def moves(row):
    return sum(a != b for a, b in zip(row, row[1:]))


def draw_track(ax, tune, row, color, title):
    """横に音の順、縦に鍵の番号。手の場所を5鍵ぶんの帯で描き、置き直しの所に縦の線を引く"""
    start = 0
    for i in range(1, len(tune) + 1):
        if i == len(tune) or row[i] != row[i - 1]:
            ax.fill_between([start + .5, i + .5], row[start] - .5, row[start] + 4.5, color=color, alpha=.7 if color == LIGHT else .35, lw=0)
            if i < len(tune): ax.axvline(i + .5, color=color, lw=1)
            start = i
    ax.plot(range(1, len(tune) + 1), tune, "o", color=INK, ms=3.2)
    ax.set_xlim(0, len(tune) + 1); ax.set_ylim(min(min(tune), min(row)) - 1.5, max(max(tune), max(row) + 4) + 1.5)
    ax.set_ylabel("鍵の番号"); ax.set_title(title, loc="left", fontsize=12)


def over(a, b):
    """a の合計が最少 b の合計より何%多いかと、その幅"""
    r = a.sum() / b.sum(); return R4(100 * r - 100), R4(196 * (a - r * b).std(ddof=1) / b.mean() / math.sqrt(len(a)))


def every_note(m, look):
    """手の中の音でも毎音ごとに先の look 音を見直し、いまの場所では続きが足りないとき、いちばん長く続く所へ移る（確かめの決まり）"""
    n, t = m.shape; p = np.full(n, FAR); count = np.zeros(n, dtype=np.int64)
    for i in range(t):
        lo, hi, live = m[:, i].copy(), m[:, i].copy(), np.ones(n, dtype=bool)
        for j in range(i + 1, min(i + look, t - 1) + 1):
            a, b = np.minimum(lo, m[:, j]), np.maximum(hi, m[:, j]); live &= b - a <= WIDTH - 1
            lo, hi = np.where(live, a, lo), np.where(live, b, hi)
        out = (p > lo) | (hi > p + WIDTH - 1); count += out & (p != FAR)
        p = np.where(out, (hi - WIDTH + 1 + lo) // 2, p)
    return count


def row_of(name, m, looks=LOOKS, w=WIDTH, pick="middle"):
    b = fewest(m, w); r = {"case": name, "tunes": len(m), "fewest": R4(b.mean())}
    got = {k: over(follow(m, "ahead", k, w, pick), b) for k in looks}
    for lim in LINES: r[f"within_{lim}_percent"] = next((k for k in looks if got[k][0] <= lim), None)
    for k in LOOKS: r[f"over_{k}"] = got[k][0] if k in got else ""
    return r


def main():
    t0 = time.time(); out = {"field_check": check_field()}; m = field(); b = fewest(m)
    runs = {k: follow(m, "ahead", k) for k in LOOKS}
    out["main"] = {str(k): {"moves": stat(x), "over_percent": over(x, b)[0], "pm": over(x, b)[1]} for k, x in runs.items()}
    rows = [row_of("この場", m)]; rows += [row_of(f"作り直し{i}", x) for i, x in enumerate(remakes(), 1)]
    for p, n in (("low", "置ける所の低い側に置く"), ("high", "置ける所の高い側に置く"), ("near", "前の場所に近い側に置く")): rows.append(row_of(n, m, pick=p))
    rows += [row_of(n.split("（")[0], melody(np.random.default_rng([NO, 2]), **k)) for n, k in WALKS.items() if k]
    rows += [row_of(f"手の幅{w}鍵", m, w=w) for w in (4, 6, 7, 8)]
    rows.append(row_of("4万曲", melody(np.random.default_rng([NO, 3]), 40000), (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16)))
    wcsv(RES / "by_case.csv", rows)
    out["lines"] = [{k: r[k] for k in ("case", "within_20_percent", "within_10_percent", "within_5_percent")} for r in rows]
    out["remake"] = {str(k): span([r[f"over_{k}"] for r in rows[1:6]]) for k in LOOKS}
    out["four_ahead"] = {r["case"]: r["over_4"] for r in rows}
    out["per_tune"] = {str(k): {"equal_to_fewest_percent": R4((x == b).mean() * 100), "within_10_percent_tunes": R4((x <= b * 1.1 + 1e-9).mean() * 100), "extra_max": int((x - b).max())} for k, x in runs.items() if k in (0, 2, 4, 6, 8)}
    out["every_note"] = {str(k): dict(zip(("over_percent", "pm"), over(every_note(m, k), b))) for k in (0, 1, 2, 3, 4, 5, 6, 8, 12, 16)}
    out["all_ahead_not_equal_to_fewest"] = int((follow(m, "ahead", NOTES) != b).sum())
    T = m[:300].tolist()
    out["check"] = {"look_0_not_equal_to_middle": int((runs[0] != follow(m, "middle")).sum()), "tunes": 300,
                    "one_by_one_not_equal": {str(k): int(sum(moves(hand_track(t, k)) != x for t, x in zip(T, runs[k]))) for k in (0, 1, 4, 8)}}
    wcsv(DATA / "over_by_look.csv", [{"look": k, "moves": R4(runs[k].mean()), "over_percent": out["main"][str(k)]["over_percent"], "pm": out["main"][str(k)]["pm"],
         "remake_min": out["remake"][str(k)]["min"], "remake_max": out["remake"][str(k)]["max"]} for k in LOOKS])
    pick = int(np.flatnonzero((b == 9) & (runs[0] == 14) & (runs[4] == 10))[0]); out["example_tune"] = pick + 1; tune = m[pick].tolist()
    ra, rc, rd = hand_track(tune, 0), hand_track(tune, 4), hand_track(tune)
    wcsv(DATA / "example_tune.csv", [{"note": i + 1, "key": x, "place_look_0": p, "place_look_4": q, "place_fewest": s} for i, (x, p, q, s) in enumerate(zip(tune, ra, rc, rd))])
    finish(out, t0)

    # 図1
    fig, ax = plt.subplots(figsize=(9, 4.9)); y = [out["main"][str(k)]["over_percent"] for k in LOOKS]
    ax.bar(LOOKS, y, .7, color=[ORANGE] + [LIGHT] * 16)
    for k in LOOKS: ax.text(k, y[k] + .8, f"{round_half_up(y[k], 1)}", ha="center", fontsize=9, zorder=5, bbox=dict(fc="white", ec="none", pad=.6))
    for lim in LINES: ax.axhline(lim, color=INK, lw=1, ls=":"); ax.text(16.6, lim + .5, f"{lim}%増し", ha="right", fontsize=9.5)
    ax.axhline(0, color=BLUE, ls=":", lw=2); ax.set_xticks(LOOKS); ax.set_ylim(0, 60); ax.set_xlim(-.7, 16.8)
    ax.set_xlabel("何音先まで見るか（0は外れた音を中指で取る）"); ax.set_ylabel("最少より多い分（%）"); ax.set_title("4音先は、1割増しの線のすぐ内側")
    save(fig, "a4128_over_by_look.png", SRC + "。64音、手の幅5鍵、4,000曲。青の点線は最少", y=-.03)
    # 図2
    fig, ax = plt.subplots(figsize=(9.4, 5.8)); by = {r["case"]: r for r in rows}
    names = ["この場", "置ける所の低い側に置く", "置ける所の高い側に置く", "前の場所に近い側に置く", "細かい", "大きい", "向きを続ける", "行き来する", "真ん中へ戻る", "手の幅4鍵", "手の幅6鍵", "手の幅7鍵", "手の幅8鍵"]
    for i, n in enumerate(names):
        for lim, mk, c in ((20, "^", GRAY), (10, "o", LIGHT), (5, "s", BLUE)):
            k = by[n][f"within_{lim}_percent"]; ax.plot(k, i, mk, color=c, ms=13, mec=INK, mew=.6, label=f"{lim}%増し以内" if i == 0 else None); ax.text(k, i, str(k), ha="center", va="center", fontsize=8, color="white" if lim == 5 else INK)
    ax.axvline(4, color=INK, ls=":", lw=1, zorder=0); ax.set_yticks(range(len(names)), names); ax.invert_yaxis(); ax.set_xlim(0, 14.5); ax.set_xticks(range(0, 15, 2)); ax.set_xlabel("線に初めて入る、先の音の数")
    ax.set_title("1割増しに入る数は、置き方・歩き方・手の幅で3〜9音先"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.4, -.1), ncol=3)
    save(fig, "a4128_lines_by_case.png", SRC + "ほか。それぞれ4,000曲。縦の点線は4音先", y=-.05)
    # 図3
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.6), sharex=True)
    for ax, r, c, t in zip(axes, (ra, rc, rd), (ORANGE, LIGHT, BLUE), ("先を見ない（中指で取り直す）", "4音先まで見て置く", "続けて弾ける所まで弾く（最少）")): draw_track(ax, tune, r, c, f"{t}：{moves(r)}回")
    axes[2].set_xlabel("何音目か（帯は5本の指が乗る鍵、縦の線は置き直し）"); fig.tight_layout()
    save(fig, "a4128_one_tune.png", SRC + f"。14・10・9回の曲（どれも平均に近い）のうち、番号がいちばん若い曲（{pick + 1}曲目）")


if __name__ == "__main__":
    main()
