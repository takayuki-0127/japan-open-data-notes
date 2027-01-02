"""4125 手の外の音を親指か小指で取って進む先を広く空けるのは、旋律が前と同じ向きへ何割続くと、中指で取り直すより置き直しが少なくなるのか"""
import csv, json, time
from common import *

NO = 4125
SRC = "作成者が置いた架空の旋律（乱数の種 4125）"
NAMES = ("中指で取る", "人差し指か薬指で取る", "親指か小指で取る")
KEYS3 = ("middle", "index_or_ring", "thumb_or_little")
R4 = lambda x: round_half_up(x, 4)


def stat(x):
    """平均と幅（±1.96×標準誤差）"""
    return {"mean": R4(np.mean(x)), "pm": R4(half_width(x))}


def span(v):
    return {"min": R4(min(v)), "max": R4(max(v)), "values": [R4(x) for x in v]}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


# ---- 取り方 ----
def fingers(k, w=WIDTH):
    """外れた音を取る指（0がいちばん低い鍵の指）。返り値：上へ外れたとき、下へ外れたとき。
    k=0 なら中指、1 なら両端から2本目（人差し指か薬指）、2 なら両端（親指か小指）。手の幅が変わっても両端は両端のまま"""
    return ((w // 2, w // 2), (1, w - 2), (0, w - 1))[k]


def lean(m, k, w=WIDTH, sides=False):
    """手の外の音を fingers(k, w) の指で取る。始めの音はどれも中指。返り値：置き直しの回数。
    sides が True なら、続く2回の置き直しが同じ側へ外れた割合も返す"""
    a, b = fingers(k, w); p = m[:, 0] - w // 2; n = np.zeros(len(m), dtype=np.int64)
    last = np.zeros(len(m), dtype=np.int64); same = pairs = 0
    for i in range(1, m.shape[1]):
        x = m[:, i]; up, down = x > p + w - 1, x < p
        p = np.where(up, x - a, np.where(down, x - b, p))
        side = up.astype(int) - down
        both = (side != 0) & (last != 0); pairs += both.sum(); same += (both & (side == last)).sum()
        last = np.where(side != 0, side, last); n += up | down
    return (n, same / pairs) if sides else n


def lean_by_hand(tune, k, w=WIDTH):
    """同じ決まりを、手が乗る鍵の一覧で1曲ずつ書き直した別の作り"""
    keys = list(range(tune[0] - w // 2, tune[0] - w // 2 + w)); n = 0
    for x in tune[1:]:
        if x in keys: continue
        up = x > keys[-1]
        if k == 0: keys = list(range(x - w // 2, x - w // 2 + w))
        elif up: keys = list(range(x - 2 + k, x - 2 + k + w))            # 下に残る鍵は 2-k 個
        else: keys = list(range(x + 3 - k - w, x + 3 - k))               # 上に残る鍵は 2-k 個
        n += 1
    return n


def same_way(m):
    """1曲ごとの、動いた音のうち、1つ前に動いた向きと同じ向きだった割合（同じ音のくり返しはとばして数える）"""
    d = np.sign(np.diff(m, axis=1)); last = np.zeros(len(m), dtype=int); same = np.zeros(len(m)); n = np.zeros(len(m))
    for i in range(d.shape[1]):
        v = d[:, i]; ok = (v != 0) & (last != 0)
        n += ok; same += ok & (v == last); last = np.where(v != 0, v, last)
    return same / n


# ---- 曲を引かずに、割合だけをたどる平均 ----
def expected(ks, w=WIDTH, notes=NOTES, leap=LEAP, step=STEP, keep=.5, center=0.):
    """（音の場所・前の向き・手の中の何本目か）の割合を1音ずつ進めて、置き直しの平均を出す"""
    c = w // 2; pr = np.r_[np.array(step) * (1 - leap), np.full(5, leap / 5)]; out = []
    for k in ks:
        N = KEYS * 3 * w; T = np.zeros((N, N)); cost = np.zeros(N)
        for x in range(KEYS):
            for way in (-1, 0, 1):
                up = (keep if way > 0 else 1 - keep if way < 0 else .5) - center * (x - (KEYS - 1) / 2)
                up = min(1., max(0., up))
                for s, q in ((1, up), (-1, 1 - up)):
                    for z in range(8):
                        t = s if 0 <= x + s * z < KEYS else -s
                        for o in range(w):
                            i = (x * 3 + way + 1) * w + o; e = o + t * z
                            if not 0 <= e < w:
                                e = fingers(k, w)[0 if e >= w else 1]; cost[i] += q * pr[z]
                            T[i, ((x + t * z) * 3 + (t if z else way) + 1) * w + e] += q * pr[z]
        v = np.zeros(N)
        for x in range(7, 15): v[(x * 3 + 1) * w + c] = 1 / 8
        total = 0.
        for _ in range(notes - 1): total += v @ cost; v = v @ T
        out.append(float(total))
    return out


def crossing(a, b, **k):
    """続ける割合を上げていき、取り方 b の平均が a を下回りはじめる所（3割〜99%の間を半分ずつせばめる）"""
    def gap(p):
        x = expected((a, b), keep=p, **k); return x[1] - x[0]
    lo, hi = .3, .99
    assert gap(lo) > 0 > gap(hi)
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return R4((lo + hi) / 2 * 100)


def runs(rng, length, tunes=TUNES, notes=NOTES):
    """同じ向きへちょうど length 回動いたら、逆へ向きをかえる旋律（動く大きさの割合は共通の場と同じ。
    始めの向きと、始めに残っている回数はでたらめ。22鍵の外へ出る所では、そこで向きをかえて数え直す）"""
    x = rng.integers(7, 15, tunes); way = rng.integers(0, 2, tunes) * 2 - 1; left = rng.integers(1, length + 1, tunes)
    u = rng.random((tunes, notes - 1, 2)); out = np.empty((tunes, notes), dtype=np.int64); out[:, 0] = x
    for i in range(1, notes):
        a, b = u[:, i - 1, 0], u[:, i - 1, 1]
        d = np.where(b < STEP[0], 0, np.where(b < STEP[0] + STEP[1], 1, 2))
        d = np.where(a < LEAP, 3 + np.floor(b * 5).astype(int), d)
        turn = left == 0; way = np.where(turn, -way, way); left = np.where(turn, length, left)
        off = (x + way * d < 0) | (x + way * d >= KEYS)
        way = np.where(off, -way, way); left = np.where(off, length, left)
        x = x + way * d; left = left - (d > 0); out[:, i] = x
    return out


# ---- 図の道具 ----
def track(tune, k):
    """1曲の、音ごとの手の場所（いちばん低い指の鍵）"""
    p = tune[0] - 2; row = [p]
    for x in tune[1:]:
        if x > p + 4: p = x - (2 - k)
        elif x < p: p = x - (2 + k)
        row.append(p)
    return row


def draw_track(ax, tune, row, color, title):
    """横に音の順、縦に鍵の番号。手の場所を5鍵ぶんの帯で描き、置き直しの所に縦の線を引く"""
    start = 0
    for i in range(1, len(tune) + 1):
        if i == len(tune) or row[i] != row[i - 1]:
            ax.fill_between([start + .5, i + .5], row[start] - .5, row[start] + 4.5, color=color, alpha=.35, lw=0)
            if i < len(tune): ax.axvline(i + .5, color=color, lw=1)
            start = i
    ax.plot(range(1, len(tune) + 1), tune, "o", color=INK, ms=3.2)
    ax.set_xlim(0, len(tune) + 1); ax.set_ylim(min(row) - 1.5, max(row) + 5.5)
    ax.set_ylabel("鍵の番号"); ax.set_title(title, loc="left", fontsize=12)


def main():
    t0 = time.time(); out = {"field_check": check_field()}

    # 続ける割合を3割から95%まで（同じ種の4,000曲。5割が共通の場そのもの）
    rows = []; kept = {}
    for p in (30, 40, 50, 60, 65, 70, 75, 80, 85, 90, 95):
        m = melody(np.random.default_rng(FIELD_SEED), keep=p / 100); kept[p] = m
        v = [lean(m, k) for k in (0, 1, 2)]; e = expected((0, 1, 2), keep=p / 100); d = v[2] - v[0]
        r = {"keep_percent": p, "counted_same_way_percent": R4(same_way(m).mean() * 100), "fewest": R4(fewest(m).mean())}
        for n, x, y in zip(KEYS3, v, e): r.update({n: R4(x.mean()), n + "_pm": R4(half_width(x)), n + "_expected": R4(y)})
        r.update(thumb_minus_middle=R4(d.mean()), thumb_minus_middle_pm=R4(half_width(d)), thumb_fewer_percent=R4((d < 0).mean() * 100),
                 same_count_percent=R4((d == 0).mean() * 100), middle_fewer_percent=R4((d > 0).mean() * 100),
                 edge=R4(follow(m, "edge").mean()))
        rows.append(r)
    wcsv(RES / "by_keep.csv", rows); by = {r["keep_percent"]: r for r in rows}; out["by_keep"] = rows
    m50 = kept[50]; out["same_as_common"] = bool((m50 == field()).all() and (lean(m50, 0) == follow(m50, "middle")).all() and (lean(m50, 2) == follow(m50, "cross")).all())

    # 作り直し5通り（70・75・80%）
    out["remake"] = {}
    for p in (50, 70, 75, 80):
        a = [melody(np.random.default_rng([NO * 100 + i, 1]), keep=p / 100) for i in range(1, 6)]
        v = [[lean(x, k).mean() for x in a] for k in (0, 1, 2)]
        out["remake"][str(p)] = {**{n: span(x) for n, x in zip(KEYS3, v)}, "thumb_minus_middle": span([c - b for b, c in zip(v[0], v[2])]),
                                 "thumb_fewer_percent": span([(lean(x, 2) < lean(x, 0)).mean() * 100 for x in a])}

    # 入れかわる所（割合だけをたどった平均で）
    cases = [("この場", {}), ("細かい", WALKS["細かい（隣70%・とぶ5%）"]), ("大きい", WALKS["大きい（2つ隣60%・とぶ20%）"]), ("真ん中へ戻る", dict(center=.04)),
             ("とぶ0%", dict(leap=0.)), ("とぶ20%", dict(leap=.2)), ("とぶ40%", dict(leap=.4)),
             ("16音", dict(notes=16)), ("256音", dict(notes=256)), ("手の幅4鍵", dict(w=4)), ("手の幅6鍵", dict(w=6)), ("手の幅7鍵", dict(w=7)), ("手の幅8鍵", dict(w=8))]
    cr = [{"case": n, "thumb_below_middle_percent": crossing(0, 2, **k), "index_below_middle_percent": crossing(0, 1, **k),
           "thumb_below_index_percent": crossing(1, 2, **k)} for n, k in cases]
    wcsv(RES / "crossing.csv", cr); out["crossing"] = cr
    m = melody(np.random.default_rng([NO, 2]), keep=cr[0]["thumb_below_middle_percent"] / 100)
    out["counted_same_way_at_crossing_percent"] = R4(same_way(m).mean() * 100)

    # 手の幅ごとに、入れかわる所の割合で旋律を4,000曲作り、差が0の近くに来るか・楽譜で数えた割合はいくつかを見る
    wi = []
    for w in (4, 5, 6, 7, 8):
        q = next(r["thumb_below_middle_percent"] for r in cr if r["case"] == ("この場" if w == 5 else f"手の幅{w}鍵"))
        x = melody(np.random.default_rng([NO, 2]), keep=q / 100); a, b = lean(x, 0, w), lean(x, 2, w)
        wi.append({"width": w, "keep_percent": q, "counted_same_way_percent": R4(same_way(x).mean() * 100), "middle": R4(a.mean()), "thumb_or_little": R4(b.mean()),
                   "thumb_minus_middle": R4((b - a).mean()), "thumb_minus_middle_pm": R4(half_width(b - a)),
                   "by_hand_not_equal": int(sum(lean_by_hand(t, k, w) != n[i] for k, n in ((0, a), (2, b)) for i, t in enumerate(x[:100].tolist())))})
    wcsv(RES / "crossing_width.csv", wi); out["crossing_width"] = wi

    # 決まった数だけ同じ向きへ動いて折り返す旋律
    ru = []
    for L in (2, 3, 4, 5, 6, 8, 12):
        x = runs(np.random.default_rng([NO, 5]), L); v = [lean(x, k) for k in (0, 1, 2)]; d = v[2] - v[0]
        re = []
        for i in range(1, 6):
            y = runs(np.random.default_rng([NO * 100 + i, 5]), L); re.append((lean(y, 2) - lean(y, 0)).mean())
        ru.append({"run_length": L, "counted_same_way_percent": R4(same_way(x).mean() * 100), **{n: R4(y.mean()) for n, y in zip(KEYS3, v)},
                   "thumb_minus_middle": R4(d.mean()), "thumb_minus_middle_pm": R4(half_width(d)), "remake_difference_min": R4(min(re)), "remake_difference_max": R4(max(re)),
                   "thumb_fewer_percent": R4((d < 0).mean() * 100)})
    wcsv(RES / "fixed_runs.csv", ru); out["fixed_runs"] = ru
    # 手の幅を変えると、同じ折り返しの旋律でも順が逆になる
    rw = []
    for w in (4, 5, 6, 8):
        for L in (3, 4, 5, 8):
            x = runs(np.random.default_rng([NO, 5]), L); a, b = lean(x, 0, w), lean(x, 2, w)
            rw.append({"width": w, "run_length": L, "middle": R4(a.mean()), "thumb_or_little": R4(b.mean()), "thumb_minus_middle": R4((b - a).mean()), "thumb_minus_middle_pm": R4(half_width(b - a))})
    wcsv(RES / "fixed_runs_width.csv", rw); out["fixed_runs_width"] = rw

    # 1曲ごと：75%の旋律を、数えた続く割合で分ける
    m = kept[75]; s = same_way(m) * 100; a, c = lean(m, 0), lean(m, 2); d = c - a; g = []
    for lo, hi in ((0, 60), (60, 65), (65, 70), (70, 75), (75, 80), (80, 101)):
        q = (s >= lo) & (s < hi)
        g.append({"counted_from": lo, "counted_below": min(hi, 100), "tunes": int(q.sum()), "middle": R4(a[q].mean()), "thumb_or_little": R4(c[q].mean()),
                  "thumb_fewer_percent": R4((d[q] < 0).mean() * 100), "same_count_percent": R4((d[q] == 0).mean() * 100), "middle_fewer_percent": R4((d[q] > 0).mean() * 100)})
    wcsv(RES / "by_counted_share.csv", g); out["by_counted_share_keep75"] = g
    out["difference_keep75"] = {"min": int(d.min()), "p10_p50_p90": [int(x) for x in np.percentile(d, [10, 50, 90], method="inverted_cdf")], "max": int(d.max()),
                                "counted_share_p10_p50_p90": [R4(x) for x in np.percentile(s, [10, 50, 90])]}
    # 次も同じ側へ外れた割合
    out["next_out_same_side_percent"] = {str(p): {n: R4(lean(kept[p], k, sides=True)[1] * 100) for k, n in enumerate(KEYS3)} for p in (50, 75, 90)}

    # 別の作り
    T = [kept[p][:100].tolist() for p in (50, 75, 90)]
    out["check"] = {"tunes": 300, "not_equal": {n: int(sum(lean_by_hand(t, k) != x for p, q in zip((50, 75, 90), T) for t, x in zip(q, lean(kept[p][:100], k)))) for k, n in enumerate(KEYS3)}}

    m = kept[90]; a, c = lean(m, 0), lean(m, 2); pick = int(np.flatnonzero((a == 21) & (c == 18))[0]); tune = m[pick].tolist()
    ra, rc = track(tune, 0), track(tune, 2); out["example_tune"] = pick + 1
    wcsv(DATA / "example_tune.csv", [{"note": i + 1, "key": x, "place_middle": p, "place_thumb_or_little": q} for i, (x, p, q) in enumerate(zip(tune, ra, rc))])
    wcsv(DATA / "difference_keep75.csv", [{"thumb_minus_middle": int(i), "percent": R4((d == i).mean() * 100)} for i in range(d.min(), d.max() + 1)])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f: json.dump(out, f, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))

    # 図1：続ける割合と3つの取り方
    fig, ax = plt.subplots(figsize=(9, 5)); x = [r["keep_percent"] for r in rows]
    for n, k, col, ls, mk in (("中指で取る", "middle", ORANGE, "-", "o"), ("人差し指か薬指で取る", "index_or_ring", PURPLE, "--", "s"), ("親指か小指で取る", "thumb_or_little", PURPLE, "-", "o"),
                              ("最少（続けて弾ける所まで弾く）", "fewest", BLUE, "-", "o")):
        ax.plot(x, [r[k] for r in rows], ls, marker=mk, ms=5, color=col, label=n)
    q = cr[0]["thumb_below_middle_percent"]; ax.axvline(q, color=INK, ls=":", lw=1.2); ax.text(q - .8, 2, f"約{round_half_up(q, 0):.0f}%で\n入れかわる", ha="right", fontsize=10)
    ax.set_ylim(0, 28); ax.set_xticks(range(30, 100, 10)); ax.set_xlabel("前に動いた向きを、そのまま続ける割合（%）"); ax.set_ylabel("置き直しの回数（1曲の平均）")
    ax.set_title("向きを続ける割合が約75%を超えると、親指か小指で取る方が少ない")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, frameon=False, fontsize=10)
    save(fig, "a4125_by_keep.png", SRC + "。割合ごとに4,000曲、64音、手の幅5鍵", y=-.09)

    # 図2：1曲の例
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    draw_track(axes[0], tune, ra, ORANGE, "外れた音を中指で取る：21回"); draw_track(axes[1], tune, rc, PURPLE, "外れた音を親指か小指で取る：18回")
    axes[1].set_xlabel("何音目か（帯は5本の指が乗る鍵、縦の線は置き直し）"); fig.tight_layout()
    save(fig, "a4125_one_tune.png", SRC + f"。9割続ける4,000曲のうち、2つの回数が平均に近い21回と18回の曲で、番号がいちばん若い曲（{pick + 1}曲目）")

    # 図3：入れかわる所
    fig, ax = plt.subplots(figsize=(8.6, 5.2)); y = np.arange(len(cr))[::-1]
    for r, yy in zip(cr, y):
        base = r["case"] == "この場"; v = r["thumb_below_middle_percent"]
        ax.plot(v, yy, "o", color=PURPLE if base else GRAY, ms=9 if base else 7); ax.text(v + .8, yy, f"{round_half_up(v, 1)}%", va="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=1), zorder=3)
    ax.axvline(cr[0]["thumb_below_middle_percent"], color=INK, ls=":", lw=1); ax.set_yticks(y, [r["case"] for r in cr]); ax.set_xlim(50, 100)
    ax.set_xlabel("親指か小指で取る方が少なくなりはじめる、続ける割合（%）"); ax.set_title("歩き方と手の幅を変えると、入れかわる所は約67%から約83%まで動く")
    save(fig, "a4125_crossing.png", "作成者が置いた架空の旋律の決まりから計算。「この場」は手の幅5鍵・64音・とぶ音10%。横軸は50%から", y=-.03)


if __name__ == "__main__":
    main()
