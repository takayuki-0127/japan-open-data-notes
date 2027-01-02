"""3987：毎日の気温が1度高いと、寒い年と暖かい年で咲く日が何日ずつ早まるか"""
import csv, json
from contextlib import contextmanager
import common
from common import *

NO = 3987
OFFS = (-2, 0, 2)
NAMES = ("寒い年", "ふつうの年", "暖かい年")
COLORS = (PURPLE, BLUE, ORANGE)
HOT = {40: "8月11日", 25: "7月27日", 10: "7月12日", -5: "6月27日", -10: "6月22日", -15: "6月17日", -20: "6月12日", -31: "6月1日"}   # いちばん寒い日（0日目から数えて）→半年あとのいちばん暑い日
SRC = f"作成者が置いた架空の気温（記事{NO}、場の乱数の種{FIELD_SEED}・場面の乱数の種{NO}）"
def mean_ci(x):
    x = np.asarray(x, dtype=float).ravel()
    return {"mean": float(x.mean()), "ci": 1.96 * float(x.std(ddof=1)) / sqrt(x.size)}


def pct_ci(b):
    b = np.asarray(b, dtype=float).ravel()
    return {"mean": 100 * float(b.mean()), "ci": 196 * float(b.std(ddof=1)) / sqrt(b.size)}


def tidy(v):
    """書き出す前に、小数を四捨五入で4桁にそろえる"""
    if isinstance(v, dict): return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, 4)
    if isinstance(v, np.integer): return int(v)
    return v


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(tidy(rows))


def finish(out):
    out = tidy(out)
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f: json.dump(out, f, ensure_ascii=False, indent=1)
    print("共通の場の確かめ", out["field_check"]["all_equal"])


def field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


@contextmanager
def wave(mean=T_MEAN, swing=T_SWING, cold=T_COLD):
    """季節の波（1年の平均・夏冬の振れ・いちばん寒い日）だけを入れかえる"""
    keep = common.T_MEAN, common.T_SWING, common.T_COLD
    common.T_MEAN, common.T_SWING, common.T_COLD = mean, swing, cold
    try: yield
    finally: common.T_MEAN, common.T_SWING, common.T_COLD = keep


def three(rng, years, base=T_BASE, need=T_NEED, **k):
    """寒い・ふつう・暖かい年の、（1度高いと早まる日数, もとの咲く日）"""
    o = []
    for da in OFFS:
        T = weather(rng, years, year_sd=0., **k) + da
        a = bloom_day(warm_sum(T, base), need); o.append((a - bloom_day(warm_sum(T + 1, base), need), a))
    return o


def inside_day(total, need=T_NEED):
    """1日の中は同じ速さで足すと見て、届いた時刻を日より細かく出す"""
    d = bloom_day(total, need); i = np.arange(len(d)); now = total[i, d]; before = np.where(d > 0, total[i, d - 1], 0)
    return d + (need - before) / (now - before)


def cross(rng, bases, years):
    """足し始める線ごとの、早まる日数（寒い年, 暖かい年）。どの線でも同じ日々のゆれを使う"""
    T = weather(rng, years, year_sd=0.); o = []
    for b in bases:
        o.append([(bloom_day(warm_sum(T + da, b)) - bloom_day(warm_sum(T + da + 1, b))).mean() for da in (-2, 2)])
    return np.array(o)


def even(bases, v):
    """寒い年と暖かい年の早まる日数が同じになる線（となりの2つの線の間をまっすぐ結ぶ）"""
    d = v[:, 0] - v[:, 1]; k = int(np.where((d[:-1] > 0) & (d[1:] <= 0))[0][0])
    return float(bases[k] + (bases[k + 1] - bases[k]) * d[k] / (d[k] - d[k + 1]))


def main():
    out = {"field_check": field()}
    # ---- 主な値：2万年 ----
    o = three(np.random.default_rng(NO), 20000); rows = []
    for nm, da, (d, a) in zip(NAMES, OFFS, o):
        lo, hi = np.quantile(d, [.05, .95], method="inverted_cdf")
        rows.append({"year": nm, "offset": da, "bloom": a.mean(), "bloom_plus1": (a - d).mean(), "earlier": mean_ci(d), "p5": int(lo), "p95": int(hi)})
    out["main"] = rows; out["warm_minus_cold"] = o[2][0].mean() - o[0][0].mean()
    r5 = np.array([[d.mean() for d, a in three(np.random.default_rng([NO * 100 + i, 1]), 4000)] for i in range(1, 6)])
    out["remake"] = {"low": r5.min(0), "high": r5.max(0)}
    more = []
    r = np.random.default_rng([398701, 9])
    for nm, da in zip(NAMES, OFFS):
        T = weather(r, 40000, year_sd=0.) + da; A, B = warm_sum(T), warm_sum(T + 1); del T
        more.append({"year": nm, "years": 40000, "earlier": mean_ci(bloom_day(A) - bloom_day(B)), "earlier_inside_day": mean_ci(inside_day(A) - inside_day(B))}); del A, B
    out["more_years"] = more
    # ---- 置き方を変えた値 ----
    var = []
    def add(kind, name, seed, w=None, **k):
        r = np.random.default_rng([NO, seed])
        if w is None: v = three(r, 4000, **k)
        else:                                   # 季節の波を変える時は、3つの年に同じ日々のゆれを使う
            with wave(**w): T = weather(r, 4000, year_sd=0.)
            v = [(bloom_day(warm_sum(T + da)) - bloom_day(warm_sum(T + da + 1)), bloom_day(warm_sum(T + da))) for da in OFFS]
        e = [d.mean() for d, a in v]
        var.append({"kind": kind, "setting": name, "cold": e[0], "usual": e[1], "warm": e[2], "warm_minus_cold": e[2] - e[0], "usual_bloom": v[1][1].mean()})
    for nm, k in (("線0度・合計600", dict(base=0., need=600.)), ("線0度・合計300", dict(base=0.)), ("線8度・合計150", dict(base=8., need=150.)), ("合計150", dict(need=150.)), ("合計450", dict(need=450.)),
                  ("日々のゆれ2度", dict(day_sd=2.)), ("日々のゆれ5度", dict(day_sd=5.)), ("前の日のゆれが残らない", dict(keep=0.))): add("足し方とゆれ", nm, 2, **k)
    for nm, w in (("平均5度・振れ9度・いちばん暑い日が6月1日ごろ", (5., 9., -31)), ("振れ8度", (14., 8., 25)), ("平均17度・振れ14度", (17., 14., 25)), ("平均12度", (12., 11., 25)), ("平均16度", (16., 11., 25))):
        add("季節の波", nm, 5, w=dict(zip(("mean", "swing", "cold"), w)))
    for c in HOT: add("いちばん暑い日の置き場所だけ", f"いちばん暑い日が{HOT[c]}ごろ", 6, w=dict(cold=c))
    for c in (0, -10, -20, -31): add("平均5度・振れ9度で、いちばん暑い日の置き場所", f"平均5度・振れ9度で、いちばん暑い日が{HOT.get(c, '7月2日')}ごろ", 7, w=dict(mean=5., swing=9., cold=c))
    out["settings"] = var
    # ---- 寒い年と暖かい年が同じになる「足し始める線」（合計300のまま）----
    bases = np.arange(0, 7.01, .5); v = cross(np.random.default_rng([NO, 9]), bases, 8000)
    out["by_base"] = [{"base": b, "cold": x[0], "warm": x[1], "warm_minus_cold": x[1] - x[0]} for b, x in zip(bases, v)]
    ev = [even(bases, cross(np.random.default_rng([NO, 9, i]), bases, 4000)) for i in range(1, 6)]
    out["even_base"] = {"base": even(bases, v), "remake_low": min(ev), "remake_high": max(ev)}
    # ---- 早まる日数の目安 ----
    guide = []
    for nm, base, need, w in (("もと", 5., 300., {}), ("線0度・合計600", 0., 600., {}), ("線0度・合計300", 0., 300., {}), ("線8度・合計150", 8., 150., {}), ("平均5度・振れ9度・いちばん暑い日が6月1日ごろ", 5., 300., dict(mean=5., swing=9., cold=-31)), ("振れ8度", 5., 300., dict(swing=8.))):
        with wave(**w):
            for yn, da in zip(NAMES, OFFS):
                T = weather(np.random.default_rng([NO, 8]), 8000, year_sd=0.) + da; b = bloom_day(warm_sum(T, base), need); k = int(round(b.mean()))
                n = ((T > base) & (np.arange(DAYS) <= b[:, None])).sum(1).mean(); near = np.maximum(T[:, k - 15:k] - base, 0).mean()
                guide.append({"setting": nm, "year": yn, "earlier": (b - bloom_day(warm_sum(T + 1, base), need)).mean(), "days_over_line": n, "last15_per_day": near, "ratio": n / near})
    out["guide"] = guide
    # ---- 1日ずつ足して、届いたら止める別の作り ----
    T = weather(np.random.default_rng([NO, 3]), 300); b = bloom_day(warm_sum(T)); same = 0
    for y in range(300):
        s, d = 0., -1
        while s < 300: d += 1; s += max(T[y, d] - 5, 0)
        same += d == b[y]
    out["check_day_by_day"] = {"years": 300, "same": int(same)}
    finish(out)
    write_csv(RES / "main.csv", [{**{k: x for k, x in r.items() if k != "earlier"}, "earlier": r["earlier"]["mean"], "earlier_ci": r["earlier"]["ci"]} for r in rows])
    write_csv(RES / "settings.csv", var); write_csv(RES / "guide.csv", guide); write_csv(DATA / "by_base.csv", out["by_base"])
    n = 25; h = [np.bincount(np.clip(d, 0, n - 1), minlength=n) for d, a in o]
    write_csv(DATA / "earlier_days_count.csv", [{"days": i, "cold_years": h[0][i], "usual_years": h[1][i], "warm_years": h[2][i]} for i in range(n)])

    # ---- 図1：足した合計の進み ----
    r = np.random.default_rng([NO, 10]); T = weather(r, 4000, year_sd=0.); fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True); x = np.arange(DAYS)
    for ax, da, nm, col in ((axes[0], -2, "寒い年", PURPLE), (axes[1], 2, "暖かい年", ORANGE)):
        a, b = warm_sum(T + da).mean(0), warm_sum(T + da + 1).mean(0); i, j = int((a >= 300).argmax()), int((b >= 300).argmax()); q = rows[0 if da < 0 else 2]
        ax.plot(x, a, color=col, lw=2.4, label=nm); ax.plot(x, b, color=col, lw=1.8, ls="--", label="毎日1度高い"); ax.axhline(300, color=GRAY, lw=1); ax.text(62, 306, "合計300", fontsize=9, color=GRAY)
        ax.plot([j, i], [300, 300], color=INK, lw=3); ax.set_xlim(60, 150); ax.set_ylim(0, 450); ax.set_xlabel("1月1日からの日数（日目）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0, .66))
        ax.set_title(f"{nm}：平均{round_half_up(q['earlier']['mean'], 1)}日早まる", fontsize=12)
    axes[0].set_ylabel("5度を超えた分の合計"); fig.tight_layout(); save(fig, "a3987_sum_lines.png", SRC + "。線は4,000年の平均の進み、題の日数は2万年の平均。足し始める線5度・合計300")

    # ---- 図2：置き方で向きが変わる ----
    pick = [{"setting": "もと（線5度・合計300）", "cold": rows[0]["earlier"]["mean"], "warm": rows[2]["earlier"]["mean"]}] + [q for q in var if q["kind"] in ("足し方とゆれ", "季節の波")]
    fig, ax = plt.subplots(figsize=(9.5, 6)); ys = np.arange(len(pick))[::-1]
    for y, q in zip(ys, pick):
        ax.plot([q["cold"], q["warm"]], [y, y], color=GRAY, lw=2, zorder=1)
    ax.scatter([q["cold"] for q in pick], ys, color=PURPLE, s=55, label="寒い年", zorder=2); ax.scatter([q["warm"] for q in pick], ys, color=ORANGE, s=55, label="暖かい年", zorder=2)
    ax.set_yticks(ys); ax.set_yticklabels([q["setting"] + ("　※" if q["cold"] > q["warm"] else "") for q in pick], fontsize=9.5); ax.set_xlim(0, 13); ax.set_xlabel("毎日1度高いと早まる日数（日）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("※の置き方では、寒い年の方が大きく早まる"); save(fig, "a3987_settings.png", SRC + "。もとは2万年、ほかは4,000年の平均")

    # ---- 図3：足し始める線と、いちばん暑い日の置き場所 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True); e = out["even_base"]["base"]; ax = axes[0]
    ax.plot(bases, v[:, 0], color=PURPLE, marker="o", lw=2.2, label="寒い年"); ax.plot(bases, v[:, 1], color=ORANGE, marker="o", lw=2.2, label="暖かい年"); ax.axvline(e, color=INK, ls=":", lw=1.3)
    ax.text(e + .12, 11.5, f"約{round_half_up(e, 1)}度で同じ", fontsize=10); ax.set_ylim(0, 12.5); ax.set_xlabel("足し始める線（度。合計300のまま）"); ax.set_ylabel("毎日1度高いと早まる日数（日）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("足し始める線だけを動かす", fontsize=12); ax = axes[1]; q = [r for r in var if r["kind"] == "いちばん暑い日の置き場所だけ"][::-1]; xs = [c + 183 for c in HOT][::-1]
    ax.plot(xs, [r["cold"] for r in q], color=PURPLE, marker="o", lw=2.2, label="寒い年"); ax.plot(xs, [r["warm"] for r in q], color=ORANGE, marker="o", lw=2.2, label="暖かい年")
    k = [i for i, c in enumerate(list(HOT)[::-1]) if c in (-31, -15, 10, 25, 40)]; ax.set_xticks([xs[i] for i in k]); ax.set_xticklabels([list(HOT.values())[::-1][i] for i in k], fontsize=9.5)
    ax.set_xlabel("季節の波の、いちばん暑い日の置き場所"); ax.set_title("季節の波のいちばん暑い日だけを動かす", fontsize=12); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); save(fig, "a3987_by_base_and_wave.png", SRC + "。左は8,000年（どの線でも同じ日々のゆれ）、右は4,000年の平均。主な場は線5度・7月27日ごろ")


if __name__ == "__main__":
    main()
