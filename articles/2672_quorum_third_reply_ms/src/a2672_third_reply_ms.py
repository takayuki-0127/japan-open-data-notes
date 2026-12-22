"""2672 書く返事を過半数そろうまで待つと、5台では3番目に早い返事を待つことになり、1台の返事を待つより何ms延びるのか？（台の多数決）

reply_ms(2672, n=5)：書くたびに5台の返事の時間を引く（1台の返事＝4ms×exp(0.6z)、200,000回）。
「1台の返事」は2つの意味で並べる：
  ① 5台に送って、いちばん早い1台の返事で答える決まり（主な比べ。過半数は3番目に早い返事）
  ② 1台だけの仕組み（5台のうち1台目の返事をそのまま使う。平均は式で4ms×exp(0.6²/2)）
式：k 番目に早い返事の平均・分位点を、1台の返事の分布から数値で積分して出す（台が独立のとき）。
確かめ：3台（reply_ms(267201, n=3)）、ばらつき s＝0.3・0.9、台が1%で止まっている置き方（seed 267202）。
"""
import csv
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (reply_ms, field_check, FIELD_EXPECTED, round_half_up, q_inv, REPLY_MEDIAN_MS, REPLY_SIGMA, WRITES,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2672
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。返事の時間は乱数 seed 2672"
ZG = np.linspace(-9, 9, 180_001)
_erf = np.vectorize(math.erf)
PHI = 0.5 * (1 + _erf(ZG / math.sqrt(2)))
PDF = np.exp(-ZG ** 2 / 2) / math.sqrt(2 * math.pi)


def r(x, nd=4):
    return round_half_up(x, nd)


def kth_mean(k, n, sigma, median=REPLY_MEDIAN_MS):
    """k 番目に早い返事の平均（式、数値積分）"""
    c = math.factorial(n) / (math.factorial(k - 1) * math.factorial(n - k))
    dens = c * PHI ** (k - 1) * (1 - PHI) ** (n - k) * PDF
    return float(np.trapezoid(median * np.exp(sigma * ZG) * dens, ZG))


def kth_quantile(k, n, sigma, q, median=REPLY_MEDIAN_MS):
    """k 番目に早い返事の分位点（式）：P(Bin(n,u)≥k)＝q となる u を探し、1台の分布の u 分位点に直す"""
    def cdf(u):
        return sum(math.comb(n, j) * u ** j * (1 - u) ** (n - j) for j in range(k, n + 1))
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < q else (lo, mid)
    u = (lo + hi) / 2
    zl, zh = -12.0, 12.0
    for _ in range(200):
        zm = (zl + zh) / 2
        if 0.5 * (1 + math.erf(zm / math.sqrt(2))) < u:
            zl = zm
        else:
            zh = zm
    return median * math.exp(sigma * (zl + zh) / 2)


def summarize(x, n, sigma):
    xs = np.sort(x, axis=1)
    maj = n // 2 + 1
    first, kth, single = xs[:, 0], xs[:, maj - 1], x[:, 0]
    d = {"n": n, "sigma": sigma, "majority_rank": maj,
         "first_mean": r(first.mean()), "kth_mean": r(kth.mean()), "single_mean": r(single.mean()),
         "kth_minus_first_mean": r(kth.mean() - first.mean()), "kth_minus_single_mean": r(kth.mean() - single.mean()),
         "first_median": r(q_inv(first, .5)), "kth_median": r(q_inv(kth, .5)), "single_median": r(q_inv(single, .5)),
         "first_p99": r(q_inv(first, .99)), "kth_p99": r(q_inv(kth, .99)), "single_p99": r(q_inv(single, .99)),
         "kth_longer_than_single_pct": r((kth > single).mean() * 100, 2),
         "formula_first_mean": r(kth_mean(1, n, sigma)), "formula_kth_mean": r(kth_mean(maj, n, sigma)),
         "formula_single_mean": r(REPLY_MEDIAN_MS * math.exp(sigma ** 2 / 2)),
         "formula_kth_minus_first": r(kth_mean(maj, n, sigma) - kth_mean(1, n, sigma)),
         "formula_kth_minus_single": r(kth_mean(maj, n, sigma) - REPLY_MEDIAN_MS * math.exp(sigma ** 2 / 2)),
         "formula_first_p99": r(kth_quantile(1, n, sigma, .99)), "formula_kth_p99": r(kth_quantile(maj, n, sigma, .99)),
         "formula_single_p99": r(kth_quantile(1, 1, sigma, .99)),
         "formula_kth_median": r(kth_quantile(maj, n, sigma, .5))}
    if n == 5:
        d["fifth_p99"] = r(q_inv(xs[:, 4], .99))
        d["second_mean"] = r(xs[:, 1].mean())
    return d, first, kth, single


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    x = reply_ms(NO, n=5)
    m, first, third, single = summarize(x, 5, REPLY_SIGMA)
    out["main"] = m

    checks = []
    c3, *_ = summarize(reply_ms(NO * 100 + 1, n=3), 3, REPLY_SIGMA)
    c3["setting"] = "3台（2番目）"; checks.append(c3)
    sig = {}
    for s in (0.3, 0.9):
        cs, *_ = summarize(reply_ms(NO, n=5, sigma=s), 5, s)
        cs["setting"] = f"5台・ばらつき s＝{s}"; checks.append(cs); sig[s] = cs
    sig[REPLY_SIGMA] = m
    out["checks"] = checks

    # 台が1%で止まっている置き方：止まっている台は返事をしない（書くたびに独立に1%）
    rng = np.random.default_rng(NO * 100 + 2)
    down = rng.random((WRITES, 5)) < 0.01
    xd = np.where(down, np.inf, x)
    xds = np.sort(xd, axis=1)
    ok3 = np.isfinite(xds[:, 2]); ok1 = np.isfinite(xds[:, 0])
    out["with_down_1pct"] = {"seed": NO * 100 + 2, "cannot_write_count": int((~ok3).sum()),
                             "first_mean": r(xds[ok1, 0].mean()), "third_mean": r(xds[ok3, 2].mean()),
                             "third_minus_first_mean": r(xds[ok3, 2].mean() - xds[ok1, 0].mean()),
                             "third_p99": r(q_inv(xds[ok3, 2], .99)),
                             "writes_with_a_down_machine_pct": r(down.any(1).mean() * 100, 2)}

    def wcsv(path, rws):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rws[0].keys())); w.writeheader(); w.writerows(rws)
    keys = ["n", "sigma", "majority_rank", "first_mean", "kth_mean", "single_mean", "kth_minus_first_mean",
            "kth_minus_single_mean", "first_p99", "kth_p99", "single_p99", "formula_first_mean", "formula_kth_mean",
            "formula_single_mean", "formula_kth_minus_first", "formula_kth_minus_single"]
    wcsv(RES / "settings.csv", [{k: c[k] for k in keys} for c in [m] + checks])
    edges = np.round(np.logspace(np.log10(0.2), np.log10(80), 61), 6)
    h = {k: np.histogram(v, bins=edges)[0] for k, v in (("first", first), ("third", third), ("single", single))}
    wcsv(DATA / "reply_hist.csv", [{"lo_ms": edges[i], "hi_ms": edges[i + 1], "first": int(h["first"][i]),
                                    "third": int(h["third"][i]), "single": int(h["single"][i])} for i in range(len(edges) - 1)])

    # 図1：返事の時間の分布（いちばん早い1台・3番目・1台だけの仕組み）
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for k, col, lab, mean in (("first", GREEN, "5台でいちばん早い1台", m["first_mean"]),
                              ("third", BLUE, "5台で3番目（過半数がそろう時）", m["kth_mean"]),
                              ("single", ORANGE, "1台だけの仕組み", m["single_mean"])):
        ax.stairs(h[k] / WRITES * 100, edges, color=col, lw=1.8, label=f"{lab}：平均 {mean:.3f}ms")
        ax.axvline(mean, color=col, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("返事がそろうまでの時間（ms、目盛りは対数）")
    ax.set_ylabel("書く回数の割合（%）")
    ax.set_title("書くたびの返事の時間（200,000回、点線は平均）")
    ax.set_ylim(0, 15.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, f"a{NO}_reply_dist.png", SRC + "。もとの数は data/reply_hist.csv")

    # 図2：平均・中央値・99%点（シミュレーションと式）
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 4.0))
    names = ["いちばん\n早い1台", "3番目\n（過半数）", "1台だけの\n仕組み"]
    cols = [GREEN, BLUE, ORANGE]
    for ax, (ttl, sk, fk) in zip(axs, (("平均", ("first_mean", "kth_mean", "single_mean"),
                                         ("formula_first_mean", "formula_kth_mean", "formula_single_mean")),
                                        ("中央値", ("first_median", "kth_median", "single_median"), None),
                                        ("99%点", ("first_p99", "kth_p99", "single_p99"),
                                         ("formula_first_p99", "formula_kth_p99", "formula_single_p99")))):
        v = [m[k] for k in sk]
        ax.bar(range(3), v, 0.6, color=cols)
        for i in range(3):
            ax.text(i, v[i] * 1.02 + 0.05, f"{v[i]:.3f}", ha="center", fontsize=8.5)
        if fk:
            ax.scatter(range(3), [m[k] for k in fk], color=INK, marker="_", s=300, zorder=3, label="式")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylim(0, max(v) * 1.2)
        ax.set_title(ttl); ax.set_ylabel("ms")
    fig.tight_layout()
    save(fig, f"a{NO}_mean_median_p99.png", SRC + "。黒い横線は式（台が独立のときの数値積分）")

    # 図3：ばらつき s を変えたとき
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ss = np.linspace(0.05, 1.0, 60)
    ax.plot(ss, [kth_mean(1, 5, s) for s in ss], color=GREEN, label="いちばん早い1台（式）")
    ax.plot(ss, [kth_mean(3, 5, s) for s in ss], color=BLUE, label="3番目（式）")
    ax.plot(ss, [REPLY_MEDIAN_MS * math.exp(s * s / 2) for s in ss], color=ORANGE, label="1台だけの仕組み（式）")
    for s in (0.3, 0.6, 0.9):
        c = sig[s]
        ax.scatter([s, s, s], [c["first_mean"], c["kth_mean"], c["single_mean"]], color=INK, s=18, zorder=3)
        ax.text(s + 0.015, c["kth_mean"] - 0.35, f"差 +{c['kth_minus_first_mean']:.3f}／{c['kth_minus_single_mean']:+.3f}", fontsize=8)
    ax.set_xlabel("1台の返事のばらつき s（右に長い形の広がり）")
    ax.set_ylabel("平均（ms）"); ax.set_ylim(0, 7.2)
    ax.set_title("ばらつきが大きいほど、3番目は1台だけより短く、いちばん早い1台より長い")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, f"a{NO}_sigma_sweep.png", SRC + "。黒点はシミュレーション（差は3番目−いちばん早い1台／3番目−1台だけ）")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=1))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
