"""3589 番号の帯が2か所に分かれ、間が200番あいているとき、見えた番号のいちばん広いすき間で帯を分けると、正しい所で分けられる回は、5枚・20枚・40枚で何%ずつなのか？（通し番号）

共通の場の番号のうち1,000より大きいものに200を足し、1〜1,000番と1,201〜2,200番の2つの帯にする。
見えた番号を小さい順に並べ、いちばん広いすき間が帯のあきをまたぐ回を数える。
"""
import json
from common import *

NO = 3589                                 # 記事の番号（場面の乱数の種）
REMAKES = [(358500 + i, 100 + i) for i in range(1, 6)]      # 作り直し5通り（場の種、場面の乱数の番号）
EB = dict(ecolor=INK, elinewidth=1, capsize=3)
SRC = "出典：作成者が置いた架空のデータ（%s）"


def rng(k):
    return np.random.default_rng([NO, k])


def B(v):
    """平均と幅［平均, 下, 上］"""
    return list(mean_band(v))


def P(v):
    """割合・外れを%で［平均, 下, 上］"""
    return [100 * t for t in mean_band(v)]


def span(vals):
    return [float(min(vals)), float(max(vals))]


def r2(v, nd=2):
    return "%.*f" % (nd, round_half_up(v, nd))


def bars(q):
    """幅つきの図のための、上下の長さ"""
    q = np.asarray(q, float).reshape(-1, 3); return np.array([q[:, 0] - q[:, 1], q[:, 2] - q[:, 0]])


def wcsv(path, rows):
    """値が［平均, 下, 上］の列は、_low・_high の列に分けて書く"""
    out = []
    for r in rows:
        q = {}
        for k, v in r.items():
            if isinstance(v, list): q[k], q[k + "_low"], q[k + "_high"] = v
            else: q[k] = v
        out.append(q)
    ks = list(out[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in out:
            f.write(",".join("%.6f" % r[k] if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


FIRST, GAP = 1000, 200                    # 1つ目の帯の枚数と、間のあき
COUNTS = (3, 5, 7, 10, 12, 15, 20, 30, 40)
SHORT = (5, 10, 20, 40)


def open_gap(x, first=FIRST, gap=GAP):
    """1つ目の帯より後ろの番号を、あきの分だけ後ろへずらす"""
    return x + np.where(x > first, gap, 0)


def widest(y, first=FIRST, gap=GAP):
    """いちばん広いすき間が、番号のあきをまたぐ回（同じ広さが2つ以上なら分けられない）、両方の帯が見えた回、同じ広さの回、いちばん広いすき間"""
    s = np.sort(y, 1); g = np.diff(s, axis=1); top = g.max(1); j = g.argmax(1); i = np.arange(len(y)); tie = (g == top[:, None]).sum(1) > 1
    return ~tie & (s[i, j] <= first) & (s[i, j + 1] > first + gap), (s[:, 0] <= first) & (s[:, -1] > first + gap), tie, top


def rows_for(x, ns, first=FIRST, gap=GAP, total=TOTAL):
    y = open_gap(x, first, gap); out = []
    for n in ns:
        ok, both, tie, top = widest(y[:, :n], first, gap)
        out.append({"cards": n, "right_pct": P(ok), "both_bands_seen_pct": P(both), "right_when_both_pct": P(ok[both]), "same_width_pct": P(tie)})
    return out


def inside(x, n):
    """帯の中のいちばん広いすき間と、帯をまたぐすき間。正しく分けられた回の、またぐすき間と、分けない見込み"""
    y = open_gap(x)[:, :n]; s = np.sort(y, 1); g = np.diff(s, axis=1); over = (s[:, :-1] <= FIRST) & (s[:, 1:] > FIRST + GAP)
    ok = widest(y)[0]; across = (g * over).max(1); e = from_max(y)
    return {"cards": n, "widest_inside": B(np.where(over, 0, g).max(1)), "across": B(across[over.any(1)]), "across_when_right": B(across[ok]),
            "unsplit_over_pct": P(e / TOTAL - 1), "unsplit_miss_when_right_pct": P(miss(e[ok]))}


def main():
    out = start_results(); x = draw_field()
    main_rows = rows_for(x, COUNTS); out["main"] = main_rows; out["why"] = [inside(x, n) for n in SHORT]
    rem = []
    for s, _ in REMAKES:
        z = draw_field(s); rem.append({"seed": s, **{"right_%d" % r["cards"]: r["right_pct"][0] for r in rows_for(z, COUNTS)}, **{"no_gap_%d" % r["cards"]: r["right_pct"][0] for r in rows_for(z, SHORT, gap=0)}})
    out["remake"] = {k: span([q[k] for q in rem]) for k in rem[0] if k != "seed"}
    gaps = []
    for g in (0, 50, 100, 200, 400, 1000):
        gaps += [{"gap": g, "first_band": FIRST, "total": TOTAL, **r} for r in rows_for(x, SHORT, gap=g)]
    bands = []
    for f in (400, 1600):
        bands += [{"gap": GAP, "first_band": f, "total": TOTAL, **r} for r in rows_for(x, SHORT, first=f)]
    sizes = []
    for N in (500, 10000):
        z = draw_field(total=N)
        for g in (N // 10, GAP): sizes += [{"gap": g, "first_band": N // 2, "total": N, **r} for r in rows_for(z, (5, 10, 15, 20, 40), first=N // 2, gap=g)]
    out.update(by_gap=gaps, by_band=bands, by_total=sizes); finish(out, "a3589_main.json")
    wcsv(RES / "by_cards.csv", main_rows); wcsv(RES / "other_settings.csv", gaps + bands + sizes); wcsv(RES / "gap_inside_and_across.csv", out["why"]); wcsv(RES / "remake.csv", rem)
    y = open_gap(x); wcsv(DATA / "first_run_40_cards.csv", [{"order": i + 1, "number": int(v), "band": 1 if v <= FIRST else 2} for i, v in enumerate(y[0])])

    src = SRC % "乱数の種 3585"
    # 図1：枚数と、正しい所で分けられる回
    fig, ax = plt.subplots(figsize=(9, 5.4)); get = lambda g: [r["right_pct"][0] for r in gaps if r["gap"] == g]
    for g, dy in ((0, 0), (50, 0), (100, 0), (400, 0)):
        ax.plot(SHORT, get(g), "-o", color=GRAY, lw=1.2, ms=4); ax.text(40.8, get(g)[-1] + dy, "あき%d番" % g if g else "あきなし", color=GRAY, fontsize=10, va="center")
    m = np.array([r["right_pct"] for r in main_rows]); ax.errorbar(COUNTS, m[:, 0], bars(m), fmt="-o", color=PINK, lw=2.2, ms=6, **EB)
    ax.text(40.8, m[-1, 0], "あき200番", color=PINK, fontsize=11, va="center")
    for n, dy, dx in ((5, 3, 0), (15, -6, 0), (20, -6, 0.9), (40, -6, -0.6)):
        v = m[COUNTS.index(n), 0]; ax.text(n + dx, v + dy, r2(v) + "%", color=PINK, ha="center", fontsize=10)
    ax.set_xlim(0, 47); ax.set_ylim(0, 105); ax.set_xticks([3, 5, 10, 15, 20, 30, 40]); ax.set_xlabel("見えた札の枚数"); ax.set_ylabel("正しい所で分けられる回（%）")
    ax.set_title("あき200番の場では、枚数を増やすと一度下がってから上がる"); save(fig, "a3589_by_cards.png", src + "。100,000回。細い線は割合の確かさの幅（95%）。あきなしは、1,000番と1,001番の間をまたぐ回")

    # 図2：帯の中のすき間と、またぐすき間
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); w = np.arange(4)
    for d, k, st, lab in ((-.2, "across", dict(color=PINK), "帯をまたぐすき間（両方の帯が見えた回）"), (.2, "widest_inside", dict(color="white", edgecolor=PINK, lw=1.6), "帯の中のいちばん広いすき間")):
        q = [r[k] for r in out["why"]]; ax.bar(w + d, [t[0] for t in q], .38, yerr=bars(q), error_kw=EB, label=lab, **st)
        for i, t in enumerate(q): ax.text(i + d, t[2] + 12, r2(t[0], 1), ha="center", fontsize=9.5)
    ax.axhline(GAP, color=INK, lw=1, ls="-"); ax.text(3.45, GAP + 10, "あき200番", ha="left", fontsize=9.5); ax.set_xlim(-.5, 4.0)
    ax.set_xticks(w); ax.set_xticklabels(["%d枚" % n for n in SHORT]); ax.set_ylabel("すき間の広さの平均（番）"); ax.set_ylim(0, 960); ax.legend(frameon=False, fontsize=10)
    ax.set_title("5枚から10枚では、またぐすき間のほうが大きく縮む"); save(fig, "a3589_gaps.png", src + "。100,000回の平均")

    # 図3：1回目の見え方
    fig, ax = plt.subplots(figsize=(9.4, 3.9)); show = []
    for i, n in enumerate((5, 20, 40)):
        s = np.sort(y[0, :n]); g = np.diff(s); j = int(g.argmax()); yy = 2 - i; good = bool(widest(y[:1, :n])[0][0]); show.append({"cards": n, "from": int(s[j]), "to": int(s[j + 1]), "right": good})
        for a, b in ((1, 1000), (1201, 2200)): ax.plot([a, b], [yy, yy], color=LIGHT, lw=9, solid_capstyle="butt", zorder=1)
        ax.plot(s, [yy] * n, "|", color=INK, ms=15, mew=1.3, zorder=3); ax.annotate("", (s[j + 1], yy + .3), (s[j], yy + .3), arrowprops=dict(arrowstyle="<->", color=PINK, lw=1.8, shrinkA=0, shrinkB=0))
        ax.text((s[j] + s[j + 1]) / 2, yy + .37, "%s番の次が%s番（%s）" % (format(s[j], ","), format(s[j + 1], ","), "あきをまたぐ" if good else "帯の中"), ha="center", fontsize=9.5, color=PINK)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["5枚", "20枚", "40枚"]); ax.set_ylim(-.4, 2.75); ax.set_xlim(0, 2230); ax.set_xticks([1, 500, 1000, 1201, 1700, 2200]); ax.set_xticklabels(["1", "500", "1,000", "1,201", "1,700", "2,200"]); ax.set_xlabel("札の番号（水色が帯。1,001〜1,200番はあき）")
    ax.set_title("1回目に見えた番号と、いちばん広いすき間"); save(fig, "a3589_first_run.png", src + "。1回目だけの見え方で、割合を表す図ではない", y=-.06)
    out["first_run"] = show; finish(out, "a3589_main.json")


if __name__ == "__main__":
    main()
