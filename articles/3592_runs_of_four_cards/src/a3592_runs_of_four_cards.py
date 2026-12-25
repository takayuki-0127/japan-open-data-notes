"""3592 続き番号の札が4枚ずつかたまって40枚見えると、最大の番号から直した見込みは何%少なく出て、かたまりを1枚と数えて直すと、外れはばらばらの40枚と同じに戻るのか？（通し番号）

4枚続きを10か所、重ならないように置く。40枚と数えて直した見込みと、10枚と数えて直した見込みを、ばらばらの40枚と比べる。
"""
import json
from common import *

NO = 3592                                 # 記事の番号（場面の乱数の種）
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


SIZE, SPOTS = 4, 10                       # 1かたまりの枚数と、かたまりの数


def runs_of(u, size, total=TOTAL):
    """続き番号 size 枚のかたまりを、重ならないように置く（重ならない置き方は、どれも同じ確率）"""
    m = u.shape[1]; st = np.sort(pick_cards(u, total - m * (size - 1)), 1) + np.arange(m) * (size - 1)
    return (st[:, :, None] + np.arange(size)).reshape(len(u), -1)


def loose(r, width):
    """続き番号でなく、width 番の幅の中にでたらめに4枚ずつ散らばる。幅の位置は番号の中に収まる所をでたらめに選ぶ"""
    st = np.floor(r.random((RUNS, SPOTS)) * (TOTAL - width + 1)).astype(int); q = pick_cards(r.random((RUNS * SPOTS, SIZE)), width).reshape(RUNS, SPOTS, SIZE)
    return (st[:, :, None] + q).reshape(RUNS, -1)


def from_spots(x, m):
    """かたまりを1枚と数えて直した見込み：いちばん大きい番号×（1＋1÷かたまりの数）−1"""
    return x.max(1) * (1 + 1 / m) - 1


def by_sum(size, m, total=TOTAL):
    """計算：いちばん大きい番号の割合を式で出し、全部足した値［札の枚数で直した多さ・外れ・届かない回、かたまりの数で直した多さ・外れ・届かない回］（%）"""
    left = total - m * (size - 1); v = np.arange(0, left + 1, dtype=float); c = np.ones(left + 1)
    for i in range(m): c *= np.clip(v - i, 0, None) / (left - i)
    p = np.diff(c); top = np.arange(1, left + 1) + m * (size - 1); out = []
    for n in (m * size, m):
        e = top * (1 + 1 / n) - 1; out += [100 * float((p * e).sum() / total - 1), 100 * float((p * np.abs(e - total)).sum() / total), 100 * float(p[e < total].sum())]
    return out


def measure(x, m, apart, total=TOTAL):
    a, b = from_max(x), from_spots(x, m); ma, mb = miss(a, total), miss(b, total)
    return {"cards": x.shape[1], "spots": m, "less_pct": P(1 - a / total), "miss_pct": P(ma), "spots_more_pct": P(b / total - 1), "spots_miss_pct": P(mb), "times_apart": list(ratio_band(ma, apart)), "spots_times_apart": list(ratio_band(mb, apart)), "not_reach_pct": P(a < total), "spots_not_reach_pct": P(b < total)}


def with_sum(q, size, m, total=TOTAL):
    s = by_sum(size, m, total); q.update(less_by_sum_pct=-s[0], miss_by_sum_pct=s[1], not_reach_by_sum_pct=s[2], spots_more_by_sum_pct=s[3], spots_miss_by_sum_pct=s[4], spots_not_reach_by_sum_pct=s[5]); return q


def same_as(curve, target):
    ns = sorted(curve)
    for a, b in zip(ns, ns[1:]):
        if curve[a] > target >= curve[b]: return float(a + (curve[a] - target) / (curve[a] - curve[b]) * (b - a))


def main():
    out = start_results(); f = draw_field(); apart = miss(from_max(f)); x = runs_of(rng(0).random((RUNS, SPOTS)), SIZE); M = with_sum(measure(x, SPOTS, apart), SIZE, SPOTS); out["main"] = M
    s = by_sum(1, DRAW); out["apart_40"] = {"more_pct": P(from_max(f) / TOTAL - 1), "miss_pct": P(apart), "miss_by_sum_pct": s[1], "not_reach_pct": P(from_max(f) < TOTAL), "not_reach_by_sum_pct": s[2]}
    out["one_of_each_spot"] = {"miss_pct": P(miss(from_max(x.reshape(RUNS, SPOTS, SIZE)[:, :, 0])))}
    cm = {n: float(100 * miss(from_max(f[:, :n])).mean()) for n in range(2, 41)}; ca = {n: float(100 * miss(from_mean(f[:, :n])).mean()) for n in range(2, 41)}
    out["same_miss_as_apart_cards"] = {"from_max": same_as(cm, M["miss_pct"][0]), "from_mean": same_as(ca, float(100 * miss(from_mean(x)).mean()))}
    keep = ("less_pct", "miss_pct", "spots_more_pct", "spots_miss_pct", "times_apart", "spots_times_apart"); rem = []
    for i, (sd, k) in enumerate(REMAKES, 1):
        ap = miss(from_max(draw_field(sd))); q = measure(runs_of(rng(k).random((RUNS, SPOTS)), SIZE), SPOTS, ap); w = measure(loose(rng(10000 * i + 660), 600), SPOTS, ap)
        rem.append({"seed": sd, **{t: q[t][0] for t in keep}, "loose600_miss_pct": w["miss_pct"][0], "loose600_less_pct": w["less_pct"][0], "loose600_spots_miss_pct": w["spots_miss_pct"][0]})
    out["remake"] = {t: span([q[t] for q in rem]) for t in rem[0] if t != "seed"}
    size = [{"name": "%d枚ずつ×%dか所" % (a, m), **(M if (a, m) == (SIZE, SPOTS) else with_sum(measure(runs_of(rng(0).random((RUNS, m)), a), m, apart), a, m))} for a, m in ((2, 20), (4, 10), (8, 5), (10, 4))]
    size.append({"name": "4枚ずつ×40か所", **with_sum(measure(runs_of(rng(71).random((RUNS, 40)), 4), 40, apart), 4, 40)})
    wide = []
    for w in (40, 200, 600):
        y = loose(rng(60 + w), w); z = np.sort(y, 1); wide.append({"name": "4枚が%d番の幅の中" % w, **measure(y, SPOTS, apart), "same_card_twice_pct": P((z[:, 1:] == z[:, :-1]).any(1))})
    total = []
    for N in (500, 10000):
        ap = miss(from_max(draw_field(total=N)), N); total.append({"name": "札%s枚" % format(N, ",").replace(",", ""), **with_sum(measure(runs_of(rng(0).random((RUNS, SPOTS)), SIZE, N), SPOTS, ap, N), SIZE, SPOTS, N), "apart_miss_pct": P(ap)})
    out.update(by_size=size, loose=wide, by_total=total); finish(out, "a3592_main.json")
    wcsv(RES / "by_size.csv", size); wcsv(RES / "loose.csv", wide); wcsv(RES / "by_total.csv", total); wcsv(RES / "remake.csv", rem)
    wcsv(DATA / "first_run_cards.csv", [{"order": i + 1, "runs_of_four": int(a), "apart": int(b)} for i, (a, b) in enumerate(zip(x[0], np.sort(f[0])))])

    src = SRC % "乱数の種 3585・3592"; H = dict(color="white", edgecolor=BLUE, hatch="///", lw=1.3); O = dict(color="white", edgecolor=BLUE, lw=1.6); F = dict(color=BLUE)
    # 図1：1回目の見え方
    fig, ax = plt.subplots(figsize=(9.6, 3.3))
    for yy, v in ((1, x[0]), (0, f[0])):
        ax.plot([1, TOTAL], [yy, yy], color=LIGHT, lw=8, solid_capstyle="butt", zorder=1); ax.plot(v, [yy] * 40, "|", color=INK, ms=17, mew=1, zorder=3); t = int(v.max())
        ax.annotate("最大 %s番" % format(t, ","), (t, yy + .16), (t, yy + .42), ha="center", fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_yticks([1, 0]); ax.set_yticklabels(["4枚ずつ\n10か所", "ばらばらの\n40枚"]); ax.set_ylim(-.4, 1.7); ax.set_xlim(0, 2060); ax.set_xticks([1, 500, 1000, 1500, 2000]); ax.set_xticklabels(["1", "500", "1,000", "1,500", "2,000"]); ax.set_xlabel("札の番号")
    ax.set_title("同じ40枚でも、4枚ずつの続き番号では見る場所が10か所しかない"); save(fig, "a3592_first_run.png", src + "。1回目だけの見え方", y=-.08)

    # 図2：少なく出る分と外れ
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7)); names = ["40枚と\n数えて直す", "10枚と\n数えて直す", "ばらばらの\n40枚"]; neg = lambda q: [-q[0], -q[2], -q[1]]
    for ax, qs, t, lim in ((axes[0], (neg(M["less_pct"]), M["spots_more_pct"], out["apart_40"]["more_pct"]), "見込みの多い（＋）・少ない（−）（%）", (-8, 1.4)), (axes[1], (M["miss_pct"], M["spots_miss_pct"], out["apart_40"]["miss_pct"]), "外れ（%）", (0, 8.6))):
        for i, (q, st) in enumerate(zip(qs, (F, H, O))):
            ax.bar(i, q[0], .6, yerr=bars(q), error_kw=EB, **st); s = r2(abs(q[0])) + "%"; s = (("＋" if q[0] >= 0 else "−") + s) if ax is axes[0] else s; ax.text(i, q[1] - .2 if q[0] < -.5 else q[2] + .12, s, ha="center", va="top" if q[0] < -.5 else "bottom", fontsize=11)
        ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_title(t, fontsize=12); ax.set_ylim(*lim)
    fig.suptitle("10枚と数えると少なく出る分はほぼ消えるが、外れは戻らない", y=1.0); fig.tight_layout(); save(fig, "a3592_bias_and_miss.png", src + "。100,000回の平均。左の2本は4枚ずつの続き番号")

    # 図3：かたまり方を変える
    fig, ax = plt.subplots(figsize=(10, 5)); rows = size[:3] + wide + [size[4]]; w = np.arange(len(rows)); lab = ["2枚続き\n20か所", "4枚続き\n10か所", "8枚続き\n5か所", "40番の幅に\n4枚×10か所", "200番の幅に\n4枚×10か所", "600番の幅に\n4枚×10か所", "4枚続き\n40か所"]
    for dx, k, st, name in ((-.2, "miss_pct", F, "札の枚数で直す"), (.2, "spots_miss_pct", H, "かたまりの数で直す")):
        ax.bar(w + dx, [r[k][0] for r in rows], .38, label=name, **st)
        for i, r in zip(w, rows): ax.text(i + dx, r[k][0] + .2, r2(r[k][0], 1), ha="center", fontsize=9.5)
    v = out["apart_40"]["miss_pct"][0]; ax.axhline(v, color=INK, lw=1.1, ls="--", label="ばらばらの40枚（%s%%）" % r2(v)); ax.set_xticks(w); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylabel("外れ（%）"); ax.set_ylim(0, 16.8); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("外れは、かたまりの数と、かたまり方で大きく動く"); save(fig, "a3592_by_shape.png", src + "。100,000回の平均")


if __name__ == "__main__":
    main()
