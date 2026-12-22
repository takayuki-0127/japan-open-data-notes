"""2854 1つ前と入れかえる並べ方が、前へ戻す並べ方より探す回数が少なくなるまでに、使う回数は何回要るのか？（前に戻す並べ方）

でたらめな並びから始め、「1回ごと」と「始めからの合計」の2通りで追いつく時点を数える。種 2854、1,000回のくり返し。"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *


def R6(o):
    """書き出すとき、小数を6桁に四捨五入する"""
    if isinstance(o, dict):
        return {str(k): R6(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [R6(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    return round_half_up(o, 6) if isinstance(o, (float, np.floating)) else o


def band(v):
    """回ごとの値の平均と幅"""
    return dict(zip(("mean", "lo", "hi"), mean_band(v)))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in R6(r)) + "\n")


def f_(x, nd):
    return f"{round_half_up(x, nd):,.{nd}f}"


def checked():
    got = field_check()
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def cross(d, every):
    """平均の差 d（時点×回、d[i] は i×every 回の時点）が、最後に正から0以下になる時点。回を束にして引き直した500回の幅つき"""
    def one(c):
        w = np.where(c > 0)[0]
        return int(w[-1] + 1) * every if len(w) else 0
    g = np.random.default_rng(2); n = d.shape[1]
    b = [one(d[:, g.integers(0, n, n)].mean(1)) for _ in range(500)]
    return {"at": one(d.mean(1)), "lo": int(np.quantile(b, .025)), "hi": int(np.quantile(b, .975))}


SEED, N_RUN, EVERY = 2854, 1000, 50
SRC = "出典：作成者が置いた架空の一覧（物100、1,000回のくり返し、乱数の種 2854）"
AT = (0, 500, 1000, 2000, 3000, 5000)


def follow(p, uses, seed=SEED):
    """でたらめな並びから2つの並べ方を同時に進める。50回ごとに、今の並びで次の1回を探す回数の見込みと、
    そこまでの合計の差（1つ前と入れかえる−前へ戻す）を残す。探す回数を全部は残さず、メモリを軽くする"""
    F = make_field(p=p, seed=seed, runs=N_RUN, uses=uses); x = F["x"]
    f, s = Shelf(F["pos0"], "front"), Shelf(F["pos0"], "swap"); m = uses // EVERY
    ef, es, gap = np.empty((m, N_RUN)), np.empty((m, N_RUN)), np.zeros((m + 1, N_RUN), np.int32)
    g = np.zeros(N_RUN, np.int64); each = np.empty(uses + 1); each[0] = 0
    for t in range(uses):
        if t % EVERY == 0:
            i = t // EVERY; ef[i] = ((f.pos + 1.0) * p).sum(1); es[i] = ((s.pos + 1.0) * p).sum(1); gap[i] = g
        a = f.use(x[t])[0]; b = s.use(x[t])[0]; g += b; g -= a; each[t + 1] = g.mean()
    gap[m] = g
    return ef, es, gap, each


def summary(ef, es, gap, each):
    """2通りの「追いつく」時点など"""
    m = len(ef); pk = int(each.argmax())
    return {"per_use": cross(es - ef, EVERY), "total": cross(gap, EVERY), "total_exact_use": int(np.where(each > 0)[0][-1] + 1),
            "gap_max": float(each[pk]), "gap_max_at": pk, "uses": m * EVERY,
            "front_at": {t: ef[t // EVERY].mean() for t in AT if t < m * EVERY}, "swap_at": {t: es[t // EVERY].mean() for t in AT if t < m * EVERY},
            "last_check_at": (m - 1) * EVERY, "front_last": band(ef[-1]), "swap_last": band(es[-1]), "gap_end": band(gap[-1]),
            "runs_swap_total_not_more_pct_at_end": float((gap[-1] <= 0).mean() * 100)}


def main():
    t0 = time.time(); out = {"field_check": checked(), "settings": {}}
    sets = (("6割（主）", shares(), 10_000), ("3割", shares(100, .3), 30_000), ("9割", shares(100, .9), 25_000), ("2段の割合（6割）", shares_two_level(), 10_000))
    for name, p, uses in sets:
        got = follow(p, uses); s = summary(*got); s["formula_front"] = front_mean(p); s["formula_sorted"] = sorted_mean(p)
        if name == "6割（主）":
            ef, es, gap, each = got; d = es - ef
            s["runs_total_not_more_pct"] = {t: float((gap[t // EVERY] <= 0).mean() * 100) for t in (2050, 4000, 6500, 10_000)}
            s["per_use_diff_at"] = {t: band(d[t // EVERY]) for t in (1000, 2000, 2050, 3000)}
            s["total_gap_at"] = {t: band(gap[t // EVERY]) for t in (1000, 2050, 4000, 6450, 6500, 10_000)}
        out["settings"][name] = s; del got; print(name, round(time.time() - t0, 1), flush=True)
    out["remake"] = {}
    for sd in (285401, 285402):
        s = summary(*follow(shares(), 10_000, sd)); out["remake"][sd] = {k: s[k] for k in ("per_use", "total", "total_exact_use")}
    (RES / "a2854_main.json").write_text(json.dumps(R6(out), ensure_ascii=False, indent=1), encoding="utf-8")
    S = out["settings"]
    wcsv(RES / "catch_up.csv", ["setting", "per_use", "per_use_lo", "per_use_hi", "total", "total_lo", "total_hi"],
         [[k, *v["per_use"].values(), *v["total"].values()] for k, v in S.items()])
    wcsv(DATA / "by_time.csv", ["uses_done", "front_next", "swap_next", "total_gap_swap_minus_front"],
         [[i * EVERY, ef[i].mean(), es[i].mean(), gap[i].mean()] for i in range(len(ef))])

    a, b = S["6割（主）"]["per_use"]["at"], S["6割（主）"]["total"]["at"]; n = np.arange(len(ef)) * EVERY
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(n, ef.mean(1), color=ORANGE, lw=2.2, label="前へ戻す"); ax.plot(n, es.mean(1), color=BLUE, lw=2.2, label="1つ前と入れかえる")
    ax.axvline(a, color=INK, lw=1, ls="--"); ax.text(a + 120, 40, f"約{a:,}回で\n1回ごとの見込みが追いつく", fontsize=10, va="center")
    ax.set_xlim(0, 10_000); ax.set_ylim(0, 55); ax.set_xlabel("でたらめな並びから使った回数（回）"); ax.set_ylabel("次の1回を探す回数の見込み（番目）")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}"); ax.legend(frameon=False, fontsize=10); ax.set_title("1回ごとに見る：前へ戻すほうが先に落ち着き、あとで抜かれる")
    save(fig, "a2854_per_use.png", SRC + "。50回ごとの平均", y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.4)); g = gap.mean(1); n2 = np.arange(len(g)) * EVERY
    ax.fill_between(n2, 0, g, where=g >= 0, color=ORANGE, alpha=.25, lw=0); ax.fill_between(n2, 0, g, where=g <= 0, color=BLUE, alpha=.25, lw=0)
    ax.plot(n2, g, color=INK, lw=1.8); ax.axhline(0, color=GRAY, lw=1)
    for v, tx, dy in ((a, f"約{a:,}回\n差がいちばん開くころ", 1500), (b, f"約{b:,}回\n合計が追いつく", 2600)):
        ax.axvline(v, color=INK, lw=1, ls="--"); ax.text(v + 120, g.max() * 1.13 if v == a else dy, tx, fontsize=10, va="center")
    ax.set_xlim(0, 10_000); ax.set_ylim(g.min() * 1.1, g.max() * 1.3); ax.set_xlabel("でたらめな並びから使った回数（回）")
    ax.set_ylabel("探す回数の合計の差\n（1つ前と入れかえる−前へ戻す、回）", linespacing=1.6); ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}"); ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_title("始めからの合計で見る：たまった差を返すまで、さらにかかる")
    save(fig, "a2854_total_gap.png", SRC + "。0より上は1つ前と入れかえるほうが多い", y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.4)); ks = ["3割", "6割（主）", "9割", "2段の割合（6割）"]; w = .36
    for j, (key, col, lb) in enumerate((("per_use", LIGHT, "1回ごと"), ("total", BLUE, "始めからの合計"))):
        y = [S[k][key]["at"] for k in ks]; er = [[S[k][key]["at"] - S[k][key]["lo"] for k in ks], [S[k][key]["hi"] - S[k][key]["at"] for k in ks]]
        ax.bar(np.arange(4) + (j - .5) * w, y, w * .95, color=col, label=lb, yerr=er, ecolor=INK, capsize=3)
        for i, v in enumerate(y):
            ax.text(i + (j - .5) * w, v + er[1][i] + 350, f"{v:,}", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["上位1割が3割", "6割（主）", "9割", "2段の割合（6割）"]); ax.set_ylim(0, 25_000); ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_ylabel("追いつくまでに使った回数（回）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("3割・6割・9割と偏りが強いほど、どちらの見方でも遅い")
    save(fig, "a2854_by_skew.png", SRC + "。50回刻み。細い線は引き直しの幅", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
