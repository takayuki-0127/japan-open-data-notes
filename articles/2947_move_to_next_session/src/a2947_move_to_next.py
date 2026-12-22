"""2947 中止の回の申し込んだ人を次の回へ移したとき、次の回が開く割合の上がり方（開く人数の下限）"""
import json, time
from common import *

NO = 2947
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2937・2947）"
REMADE = (293701, 293702, 293703)
ROUNDS = 20                      # 1つの講座が続く回数。40万回を2万講座に分ける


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


def carry(n, m, move, again=True):
    """20回続く講座：中止の回の人のうち move の割合が次の回へ移る。again=False なら移るのは1回だけ。
    返り値：開いたか、その回の人数（移った人を足したもの）、移ってきた人の数［どれも講座×回］"""
    x = n.reshape(-1, ROUNDS); g = np.random.default_rng([NO, 4]); new = np.zeros(len(x), np.int64)
    held = np.zeros(x.shape, bool); tot = np.zeros(x.shape, np.int64); got = np.zeros(x.shape, np.int64)
    for t in range(ROUNDS):
        got[:, t] = new; tot[:, t] = x[:, t] + new; held[:, t] = tot[:, t] >= m
        new = np.where(held[:, t], 0, g.binomial(tot[:, t] if again else x[:, t], move))
    return held, tot, got


def same_rate(F):
    """同じ講座の20回は見込みが同じ、とした申し込みの数"""
    return np.random.default_rng([NO, 5]).poisson(np.repeat(F["rate"].reshape(-1, ROUNDS)[:, :1], ROUNDS, 1))


def chain_formula(m=MINIMUM, mean=MEAN, spread=SPREAD):
    """全員が何度でも移るときの式：持ち越した人数の割合を1回ずつ追い、中止の次の回が開く割合と、全部の回が開く割合を出す"""
    p = exact_counts(mean, spread); c = np.zeros(m); c[0] = 1; nxt_open = prev_stop = all_open = 0.0; carried = None
    for t in range(ROUNDS):
        tot = np.array([sum(c[k] * p[j - k] for k in range(j + 1)) for j in range(m)]); st = tot.sum(); all_open += 1 - st
        if carried is not None:                     # 前の回が中止だったときの、持ち越しの人数の割合から
            prev_stop += carried.sum(); nxt_open += sum(carried[k] * (1 - p[:m - k].sum()) for k in range(m))
        carried = tot; c = tot.copy(); c[0] += 1 - st
    return nxt_open / prev_stop, all_open / ROUNDS


def one(move=1.0, m=MINIMUM, M=MEAN, again=True, same=False, seed=FIELD_SEED):
    F = make_field(M, seed=seed); n = same_rate(F) if same else F["apply"]
    H0, T0, _ = carry(n, m, 0.0, again); H1, T1, G1 = carry(n, m, move, again); cols = []
    for h in (H0, H1): prev = ~h[:, :-1]; cols += [(prev & h[:, 1:]).sum(1), prev.sum(1)]
    a, b, d = boot_many([lambda a, b, c, d: a / b, lambda a, b, c, d: c / d, lambda a, b, c, d: c / d - a / b], *cols)
    p = ~H1[:, :-1]; al = mean_band(H1.mean(1) - H0.mean(1)); x0, x1 = mean_band(H0.mean(1)), mean_band(H1.mean(1))
    r = {"move": move, "minimum": m, "mean": M, "again": "何度でも" if again else "1回だけ", "same_rate_in_course": "同じ" if same else "回ごとに別",
         "next_before_pct": R(100 * a[0]), "next_before_lo": R(100 * a[1]), "next_before_hi": R(100 * a[2]), "next_after_pct": R(100 * b[0]), "next_after_lo": R(100 * b[1]), "next_after_hi": R(100 * b[2]),
         "next_diff_pt": R(100 * d[0]), "next_diff_lo": R(100 * d[1]), "next_diff_hi": R(100 * d[2]), "all_before_pct": R(100 * x0[0]), "all_after_pct": R(100 * x1[0]), "all_after_lo": R(100 * x1[1]), "all_after_hi": R(100 * x1[2]),
         "all_diff_pt": R(100 * al[0]), "all_diff_lo": R(100 * al[1]), "all_diff_hi": R(100 * al[2]), "moved_people_mean": R(G1[:, 1:][p].mean()), "over_capacity_pct": R(100 * (T1[:, 1:][p] > CAPACITY).mean())}
    return r, (H0, T0, H1, T1, G1, cols)


def main():
    t0 = time.time(); out = {"field_check": field()}
    r, (H0, T0, H1, T1, G1, cols) = one(); p0, p1 = ~H0[:, :-1], ~H1[:, :-1]; f = chain_formula()
    short = np.maximum(MINIMUM - G1[:, 1:][p1], 0)
    out["main"] = {**r, "stops_with_next_per_course_before": R(cols[1].mean()), "stops_with_next_per_course_after": R(cols[3].mean()), "stops_per_course_before": R((~H0).sum(1).mean()), "stops_per_course_after": R((~H1).sum(1).mean()),
                   "over_capacity_people_per_course": R(np.maximum(T1 - CAPACITY, 0).sum(1).mean()), "over_capacity_people_per_course_before": R(np.maximum(T0 - CAPACITY, 0).sum(1).mean()),
                   "over_capacity_before_pct": R(100 * (T0[:, 1:][p0] > CAPACITY).mean()), "still_needed_mean": R(short.mean()), "next_people_before": R(T0[:, 1:][p0].mean()), "next_people_after": R(T1[:, 1:][p1].mean()),
                   "open_after_open_pct": R(100 * H1[:, 1:][~p1].mean()), "formula": {"next_before_pct": R(100 * (1 - exact_stop())), "next_after_pct": R(100 * f[0]), "all_after_pct": R(100 * f[1])}}
    out["main"]["formula_inside_band"] = r["next_after_lo"] <= out["main"]["formula"]["next_after_pct"] <= r["next_after_hi"] and r["all_after_lo"] <= out["main"]["formula"]["all_after_pct"] <= r["all_after_hi"]
    # 素朴に1回ずつ追う作りとの照らし（はじめの2,000講座）
    ok = True
    for i, v in enumerate(make_field()["apply"].reshape(-1, ROUNDS)[:2000]):
        c = 0
        for j, k in enumerate(v):
            c += int(k); ok &= bool(H1[i, j]) == (c >= MINIMUM); c = 0 if c >= MINIMUM else c
    out["plain_trace_2000_courses_equal"] = bool(ok); assert ok
    var = [r] + [one(**k)[0] for k in (dict(move=.5), dict(move=.3), dict(move=.1), dict(again=False), dict(m=5), dict(m=12), dict(M=8), dict(M=6), dict(same=True), dict(move=.5, same=True))]
    write_csv(RES / "variants.csv", var); out["variants"] = var
    rem = [{"seed": sd, **{k: v for k, v in one(seed=sd)[0].items() if k.startswith(("next_", "all_"))}} for sd in REMADE]
    write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem
    a, b = T0[:, 1:][p0], T1[:, 1:][p1]; ks = np.arange(0, 41)
    hist = [{"people": int(k), "before_pct": R(100 * (a == k).mean()), "after_pct": R(100 * (b == k).mean())} for k in ks]; write_csv(DATA / "next_people.csv", hist)
    g = [{"moved_people": k, "share_pct": R(100 * (G1[:, 1:][p1] == k).mean()), "next_open_pct": R(100 * (H1[:, 1:][p1 & (G1[:, 1:] == k)]).mean()), "next_open_formula_pct": R(100 * (1 - exact_stop(MINIMUM - k)))} for k in range(0, 8)]
    write_csv(RES / "by_moved_people.csv", g); out["by_moved_people"] = g
    dump(out)

    # 図1：中止の次の回だけで見るか、全部の回で見るか
    fig, ax = plt.subplots(figsize=(8, 4.4)); A = [r["next_before_pct"], r["all_before_pct"]]; B = [r["next_after_pct"], r["all_after_pct"]]; x = np.arange(2)
    for off, v, c, l in ((-.19, A, BLUE, "移さない"), (.19, B, ORANGE, "全員を次の回へ移す")):
        ax.bar(x + off, v, width=.36, color=c, label=l)
        for i in range(2): ax.text(i + off, v[i] + 1.2, f"{R(v[i], 1):.1f}%", ha="center", fontsize=11)
    ax.set_xticks(x); ax.set_xticklabels(["中止の回の、すぐ次の回だけ", "全部の回"], fontsize=11); ax.set_ylim(0, 119); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("開いた割合（%）"); ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper right"); ax.set_title("移したときの、開く割合の上がり方")
    save(fig, f"a{NO}_next_and_all.png", SRC + "。20回続く2万講座、下限8人")

    # 図2：次の回の人数の広がり
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.4), sharex=True, sharey=True, gridspec_kw={"hspace": .16})
    for ax, k, t in ((axes[0], "before_pct", f"移さない：平均{R(a.mean(), 1):.1f}人"), (axes[1], "after_pct", f"全員を移す：平均{R(b.mean(), 1):.1f}人")):
        v = np.array([h[k] for h in hist]); col = np.where(ks < MINIMUM, ORANGE, np.where(ks > CAPACITY, GRAY, BLUE)); ax.bar(ks, v, color=col, width=.8); ax.axvline(MINIMUM - .5, color=INK, ls=":", lw=1.6); ax.text(22, 8.2, t, fontsize=11)
        ax.set_ylabel("回の割合（%）")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Patch(color=ORANGE, label="中止になった回"), Patch(color=BLUE, label="開いた回"), Patch(color=GRAY, label="開いた回のうち、定員20人を超えた回"), Line2D([], [], color=INK, ls=":", lw=1.6, label="下限8人")], frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0), columnspacing=1.2, handlelength=1.4)
    axes[1].set_xlim(-.7, 35.5); axes[1].set_xticks(range(0, 36, 5)); axes[1].set_xlabel("中止の回のすぐ次の回の申し込みの数（移ってきた人を足す）")
    save(fig, f"a{NO}_next_people.png", SRC + "。36人以上は略")

    # 図3：移る人の割合ごとの上がり
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); V = [v for v in var if v["minimum"] == 8 and v["mean"] == MEAN and v["again"] == "何度でも" and v["same_rate_in_course"] != "同じ"]; V.sort(key=lambda v: v["move"]); x = np.arange(len(V))
    for off, k, c, l in ((-.19, "next", BLUE, "中止の回のすぐ次の回だけで見た上がり"), (.19, "all", GRAY, "全部の回で見た上がり")):
        y = np.array([v[k + "_diff_pt"] for v in V]); e = np.array([[v[k + "_diff_pt"] - v[k + "_diff_lo"], v[k + "_diff_hi"] - v[k + "_diff_pt"]] for v in V]).T; ax.bar(x + off, y, width=.36, color=c, label=l, yerr=e, capsize=3, ecolor=INK)
        for i in range(len(V)): ax.text(i + off, y[i] + .8, f"{R(y[i], 1):.1f}", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["1割が移る", "3割が移る", "5割が移る", "全員が移る"]); ax.set_ylim(0, 34); ax.set_ylabel("開く割合の上がり（ポイント）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("移る人の割合と、開く割合の上がり")
    save(fig, f"a{NO}_by_move_share.png", SRC + "。黒い線は幅")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
