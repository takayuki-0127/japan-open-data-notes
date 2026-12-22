"""2946 締めに向けて増える申し込みを毎日同じ数ずつと見込み、7日前に中止を決めたときの、中止の多さ（開く人数の下限）"""
import json, time
from common import *

NO = 2946
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2937）"
REMADE = (293701, 293702, 293703)
FLAT, SHARE, ADD = "毎日同じ数と見る", "本当の来方の割合で割る", "残りの平均を足す"


def R(x, nd=4):
    """四捨五入。計算の細かいずれで5の手前に落ちないよう、先に小数9桁にそろえる"""
    return round_half_up(round(float(x), 9), nd)


def band(t, k=1):
    """（平均, 下, 上）を k 倍して四捨五入で並べる（割合は k=100 で％）"""
    return [R(k * z) for z in t]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def boot_many(fns, *cols, reps=2000):
    """boot_band と同じ引き直しを1回だけ行い、いくつもの割り算の値の幅をまとめて出す"""
    c = [np.asarray(x, float) for x in cols]; g = np.random.default_rng(1); n = len(c[0]); r = np.empty((reps, len(fns)))
    for b in range(reps):
        i = g.integers(0, n, n); s = [x[i].sum() for x in c]; r[b] = [f(*s) for f in fns]
    t = [x.sum() for x in c]
    return [(float(f(*t)), float(np.quantile(r[:, k], .025)), float(np.quantile(r[:, k], .975))) for k, f in enumerate(fns)]


def ways(e, m, M=MEAN, tau=TAU):
    """7日前の終わりの数 e から、締めの日の数を見込んで下限に届かないと見る回（3通り）"""
    s = share_until(7, tau)
    return {FLAT: e / share_until(7, None) < m, SHARE: e / s < m, ADD: e + M * (1 - s) < m}


def one(M=MEAN, m=MINIMUM, tau=TAU, sp=SPREAD, seed=FIELD_SEED):
    n = make_field(M, sp, seed=seed)["apply"]; e = early_count(n, 7, tau, seed=seed); real = n < m; k0 = real.sum(1); rows = []
    for name, w in ways(e, m, M, tau).items():
        k = w.sum(1); a, b, c = (mean_band(v) for v in (k / 200, (k - k0) / 200, k - k0)); miss = mean_band((real & ~w).mean(1))
        q, u = boot_many([lambda x, y, z: x / y, lambda x, y, z: z / x], k, k0, (w & ~real).sum(1))
        rows.append({"mean": M, "minimum": m, "tau": "毎日同じ" if tau is None else tau, "spread": sp, "way": name, "decide_at_or_below": int(e[w].max()) if w.any() else None,
                     "real_stop_pct": R(100 * real.mean()), "decide_pct": R(100 * a[0]), "decide_lo": R(100 * a[1]), "decide_hi": R(100 * a[2]),
                     "diff_pt": R(100 * b[0]), "diff_lo": R(100 * b[1]), "diff_hi": R(100 * b[2]), "diff_sessions": R(c[0]), "sessions_lo": R(c[1]), "sessions_hi": R(c[2]),
                     "ratio": R(q[0]), "ratio_lo": R(q[1]), "ratio_hi": R(q[2]), "would_reach_pct": R(100 * u[0]), "reach_lo": R(100 * u[1]), "reach_hi": R(100 * u[2]),
                     "missed_pct": R(100 * miss[0]), "missed_lo": R(100 * miss[1]), "missed_hi": R(100 * miss[2]), "term_q10": int(q_inv(k - k0, .1)), "term_q90": int(q_inv(k - k0, .9))})
    return rows, n, e


def main():
    t0 = time.time(); out = {"field_check": field()}
    rows, n, e = one(); real = n < MINIMUM; s7 = share_until(7); write_csv(RES / "main_ways.csv", rows)
    out["main"] = {"ways": rows, "real_stop_pct": band(mean_band(real.mean(1)), 100), "real_stop_sessions": band(mean_band(real.sum(1))), "decide_sessions": band(mean_band(ways(e, 8)[FLAT].sum(1))),
                   "share_until_7_pct": R(100 * s7), "flat_share_pct": R(100 * share_until(7, None)), "rest_mean": R(MEAN * (1 - s7)), "early_mean": R(e.mean()), "flat_forecast_mean": R(e.mean() / share_until(7, None)), "apply_mean": R(n.mean()),
                   "decide_formula_pct": {k: R(100 * exact_stop(r["decide_at_or_below"] + 1, MEAN * s7)) for k, r in zip((FLAT, SHARE, ADD), rows)}, "real_formula_pct": R(100 * exact_stop())}
    # 7日前の終わりの数ごとに：回の数、締めまでに届いた割合、残り4日に来た人の平均と2つの割り算の見込み
    by = []
    for k in range(0, 13):
        x = e == k; hit = boot_band(lambda a, b: a / b, (x & ~real).sum(1), x.sum(1)); by.append({"early": k, "sessions_per_term": R(x.sum() / TERMS), "reached_per_term": R((x & ~real).sum() / TERMS), "not_reached_per_term": R((x & real).sum() / TERMS),
            "reach_pct": R(100 * hit[0]), "reach_lo": R(100 * hit[1]), "reach_hi": R(100 * hit[2]), "rest_actual": R((n - e)[x].mean()), "rest_flat": R(k / share_until(7, None) - k), "rest_share": R(k / s7 - k), "rest_add": R(MEAN * (1 - s7))})
    write_csv(RES / "by_early_count.csv", by); out["by_early_count"] = by
    var = []
    for kw in [dict(m=m) for m in (5, 6, 10, 12)] + [dict(tau=t) for t in (5, 20, None)] + [dict(M=M) for M in (8, 12, 16)] + [dict(sp=c) for c in (.1, .5)]: var += one(**kw)[0]
    write_csv(RES / "variants.csv", var); out["variants"] = var
    rem = []
    for sd in REMADE: rem += [{"seed": sd, **{k: r[k] for k in ("way", "real_stop_pct", "decide_pct", "diff_pt", "diff_lo", "diff_hi")}} for r in one(seed=sd)[0]]
    write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem
    d, w = day_weights(); f = day_weights(None)[1]
    write_csv(DATA / "arrival.csv", [{"day_before": int(a), "arrive_mean": R(10 * b), "arrive_total": R(10 * c), "flat_total": R(10 * g)} for a, b, c, g in zip(d, w, np.cumsum(w), np.cumsum(f))])
    dump(out)

    # 図1：中止と決めた回の内わけ
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); lab = ["締めの日まで待つ\n（本当に届かない回）", "毎日同じ数と見る\n（6人以下で中止）", "本当の来方の\n割合で割る\n（5人以下で中止）", "残りの平均を足す\n（4人以下で中止）"]
    W = [real] + list(ways(e, 8).values()); a = np.array([100 * (x & real).mean() for x in W]); b = np.array([100 * (x & ~real).mean() for x in W])
    ax.bar(range(4), a, color=ORANGE, width=.6, label="待っても下限に届かない回"); ax.bar(range(4), b, bottom=a, color=BLUE, width=.6, label="待てば下限に届いた回")
    ax.axhline(a[0], color=GRAY, lw=1.2, label="本当に届かない回の割合")
    for i in range(4):
        ax.text(i, max(a[i] + b[i], a[0]) + 1, f"{R(a[i] + b[i], 1):.1f}%", ha="center", fontsize=11); ax.text(i, a[i] / 2, f"{R(a[i], 1):.1f}%", ha="center", va="center", fontsize=9.5)
        if i: ax.text(i, a[i] + b[i] / 2, f"{R(b[i], 1):.1f}%", ha="center", va="center", fontsize=9.5, color="white")
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 66); ax.set_ylabel("中止と決める回の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("7日前の見込みで中止と決める回")
    save(fig, f"a{NO}_decided_and_reached.png", SRC + "。下限8人、見込みの平均10人")

    # 図2：来方の平均と、毎日同じと見た来方
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); c, g = 10 * np.cumsum(w), 10 * np.cumsum(f)
    ax.plot(d, c, "-o", color=BLUE, ms=4, label="この場の来方（締めに向けて増える）"); ax.plot(d, g, "-s", color=GRAY, ms=4, label="毎日同じ数ずつと見た来方"); ax.axvline(7, color=INK, lw=.8, ls="--")
    i = int(np.flatnonzero(d == 7)[0]); ax.annotate(f"7日前の終わり {R(c[i], 2):.2f}人（{R(10 * c[i], 1):.1f}%）", (7, c[i]), xytext=(23.5, 7.9), fontsize=10, color=INK, arrowprops=dict(arrowstyle="-", color=GRAY)); ax.annotate(f"7日前の終わり {R(g[i], 2):.2f}人（{R(10 * g[i], 1):.1f}%）", (7, g[i]), xytext=(23.5, 9.5), fontsize=10, color=INK, arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_xlim(31, 2); ax.set_ylim(0, 12.5); ax.set_xticks([30, 25, 20, 15, 10, 7, 3]); ax.set_xticklabels([f"{k}日前" for k in (30, 25, 20, 15, 10, 7, 3)]); ax.set_ylabel("それまでに来た申し込みの平均（人）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("同じ10人でも、7日前までに来ている人数が違う")
    save(fig, f"a{NO}_arrival.png", SRC + "。合計が平均10人の回")

    # 図3：7日前の人数ごとの回の数
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); x = np.arange(13); lo = np.array([r["not_reached_per_term"] for r in by]); hi = np.array([r["reached_per_term"] for r in by])
    ax.bar(x, lo, color=ORANGE, width=.7, label="締めの日に下限に届かなかった回"); ax.bar(x, hi, bottom=lo, color=BLUE, width=.7, label="締めの日に下限に届いた回")
    for k in range(3, 8): ax.text(k, lo[k] + hi[k] + .4, f"{R(by[k]['reach_pct'], 0):.0f}%", ha="center", fontsize=9)
    for q, t, y in ((4.5, "残りの平均を足す：4人以下で中止", 32.2), (5.5, "本当の来方の割合で割る：5人以下で中止", 34.6), (6.5, "毎日同じ数と見る：6人以下で中止", 37)):
        ax.plot([q, q], [0, y], color=GRAY, lw=1.2); ax.text(q - .1, y, t, fontsize=9, va="top", ha="right")
    ax.set_xticks(x); ax.set_xticklabels([f"{k}人" for k in x]); ax.set_ylim(0, 38); ax.set_xlabel("7日前の終わりまでに来ていた申し込みの数"); ax.set_ylabel("200回あたりの回の数"); ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, .9)); ax.set_title("7日前の人数と、締めの日に届いたかどうか")
    save(fig, f"a{NO}_by_early_count.png", SRC + "。棒の上の数字は、締めの日に届いた割合。13人以上は略")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
