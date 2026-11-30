"""1668 組み立てられない版が5% まざると、半分ずつに分けて確かめる探し方はどうなるか（企画73の共通の場）"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, LIGHT

SRC = "出典：架空のプログラムの変更の履歴（作成者が置いた決まりと乱数、共通の場 seed 1665、くり返し seed 1668）"
N = 400              # 変更の件数（版0〜400）
TEST_MIN = 15.0      # 1回の確かめ（組み立て5分＋試験10分）
FAIL_MIN = 5.0       # 組み立てられなかった試し（組み立ての5分だけ）
RATES = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
BASE_RATE = 0.05
N_SEARCH = 10_000


def q(x, p):
    """小さい順に並べて累積の割合が初めて p 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x))
    k = int(np.ceil(p * len(s))) - 1
    return s[max(k, 0)].item()


# ---------- 共通の場の確かめ ----------
def field_check():
    rng = np.random.default_rng(1665)
    cost = rng.integers(1, 31, size=20)
    lines = np.clip(np.rint(np.exp(rng.normal(np.log(20), 1.0, size=400))), 1, 2000)
    p = 0.75 ** np.arange(20)
    p = p / p.sum()

    def bis(c, n):
        lo, hi, k = 0, n, 0
        while hi - lo > 1:
            m = (lo + hi) // 2
            k += 1
            if m >= c:
                hi = m
            else:
                lo = m
        return k
    b400 = [bis(c, 400) for c in range(1, 401)]
    b800 = [bis(c, 800) for c in range(1, 801)]
    lin = [(401 - c) if c >= 2 else 399 for c in range(1, 401)]
    return {
        "cost": cost.tolist(), "cost_sum": int(cost.sum()),
        "lines_min": float(lines.min()), "lines_max": float(lines.max()),
        "lines_median_200th": float(np.sort(lines)[199]), "lines_sum": float(lines.sum()),
        "prior_rank1_pct": float(p[0] * 100), "prior_rank2_pct": float(p[1] * 100),
        "halving400_mean": float(np.mean(b400)), "halving400_min": int(min(b400)), "halving400_max": int(max(b400)),
        "halving800_mean": float(np.mean(b800)),
        "linear400_mean": float(np.mean(lin)),
        "numpy": np.__version__,
    }


# ---------- 1回の探し ----------
def search(cause, unbuild, remember=True):
    """unbuild[v] が True の版 v は組み立てられない（v=1〜399。0 と 400 は確かめない）"""
    lo, hi = 0, N
    checks = fails = 0
    known_bad = set()
    while hi - lo > 1:
        m = (lo + hi) // 2
        tested = False
        # m, m+1, m-1, m+2, m-2, ... の順に lo+1〜hi-1 の中で試す
        order = [m]
        for d in range(1, hi - lo):
            order += [m + d, m - d]
        for v in order:
            if v <= lo or v >= hi:
                continue
            if remember and v in known_bad:
                continue
            if unbuild[v]:
                fails += 1
                known_bad.add(v)
                continue
            checks += 1
            if v >= cause:
                hi = v
            else:
                lo = v
            tested = True
            break
        if not tested:
            break
    resolved = (hi - lo == 1)
    assert lo < cause <= hi
    return checks, fails, resolved, hi - lo


def clean(row):
    out = {}
    for k, v in row.items():
        if isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif v is None or (isinstance(v, float) and np.isnan(v)):
            out[k] = None
        else:
            out[k] = float(v)
    return out


def formula_unresolved(rate):
    """絞り切れる ⇔ 版 c−1 と版 c がどちらも確かめられる（版0・版400 は分かっている）"""
    ok = 0.0
    for c in range(1, N + 1):
        a = 1.0 if c - 1 == 0 else (1 - rate)
        b = 1.0 if c == N else (1 - rate)
        ok += a * b
    return 1 - ok / N


def main():
    fc = field_check()
    rng = np.random.default_rng(1668)
    causes = np.empty(N_SEARCH, dtype=int)
    U = np.empty((N_SEARCH, N + 1))
    for s in range(N_SEARCH):
        causes[s] = rng.integers(1, N + 1)
        u = np.ones(N + 1)            # 版0・版400 は組み立てを試さない（1 にしておく）
        u[1:N] = rng.random(N - 1)
        U[s] = u

    rows, sim5 = [], None
    for remember in (True, False):
        for rate in RATES:
            if not remember and rate not in (0.05, 0.20):
                continue
            out = np.array([search(causes[s], U[s] < rate, remember) for s in range(N_SEARCH)])
            checks, fails, resolved, rng_left = out[:, 0], out[:, 1], out[:, 2].astype(bool), out[:, 3]
            time = checks * TEST_MIN + fails * FAIL_MIN
            row = {
                "rate_pct": rate * 100, "remember_failed": remember,
                "checks_mean": checks.mean(), "checks_max": int(checks.max()),
                "fails_mean": fails.mean(), "fails_max": int(fails.max()),
                "time_mean_min": time.mean(), "time_test_part_min": (checks * TEST_MIN).mean(),
                "time_fail_part_min": (fails * FAIL_MIN).mean(),
                "time_p50_min": q(time, 0.5), "time_p90_min": q(time, 0.9), "time_max_min": float(time.max()),
                "unresolved_pct": (~resolved).mean() * 100,
                "unresolved_formula_pct": formula_unresolved(rate) * 100,
                "range_left_mean_when_unresolved": float(rng_left[~resolved].mean()) if (~resolved).any() else None,
                "range_left_max": int(rng_left.max()),
                "checks_mean_when_resolved": checks[resolved].mean(),
            }
            rows.append(row)
            if remember and rate == BASE_RATE:
                ub = U < rate
                c_un = np.array([(causes[s] < N) and ub[s, causes[s]] for s in range(N_SEARCH)])
                p_un = np.array([(causes[s] - 1 > 0) and ub[s, causes[s] - 1] for s in range(N_SEARCH)])
                sim5 = pd.DataFrame({"cause": causes, "checks": checks, "failed_builds": fails,
                                     "time_min": time, "resolved": resolved.astype(int),
                                     "range_left": rng_left, "cause_version_unbuildable": c_un.astype(int),
                                     "prev_version_unbuildable": p_un.astype(int)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "by_rate.csv", index=False, float_format="%.6f")
    sim5.to_csv(DATA / "sim_searches_5pct.csv", index=False)

    base = df[(df.rate_pct == 0) & df.remember_failed].iloc[0]
    r5 = df[(df.rate_pct == 5) & df.remember_failed].iloc[0]
    un = sim5[sim5.resolved == 0]
    rl = un.range_left.value_counts().sort_index()
    why = {
        "cause_only": int(((un.cause_version_unbuildable == 1) & (un.prev_version_unbuildable == 0)).sum()),
        "prev_only": int(((un.cause_version_unbuildable == 0) & (un.prev_version_unbuildable == 1)).sum()),
        "both": int(((un.cause_version_unbuildable == 1) & (un.prev_version_unbuildable == 1)).sum()),
    }
    # 絞り切れた探しだけで比べた回数と、確かめた版の数の差
    res = {
        "field_check": fc,
        "settings": {"n_changes": N, "test_min": TEST_MIN, "fail_build_min": FAIL_MIN, "rates_pct": [r * 100 for r in RATES],
                     "n_search": N_SEARCH, "seed_field": 1665, "seed_sim": 1668},
        "base_0pct": clean(base),
        "rate_5pct": clean(r5),
        "diff_5pct_vs_0": {
            "checks": float(r5.checks_mean - base.checks_mean),
            "time_min": float(r5.time_mean_min - base.time_mean_min),
            "time_ratio": float(r5.time_mean_min / base.time_mean_min),
        },
        "diff_20pct_vs_0_time_min": float(df[(df.rate_pct == 20) & df.remember_failed].iloc[0].time_mean_min - base.time_mean_min),
        "unresolved_5pct": {
            "n": int(len(un)), "range_left_counts": {str(int(k)): int(v) for k, v in rl.items()},
            "why_counts": why,
            "share_of_searches_with_any_failed_build_pct": float((sim5.failed_builds > 0).mean() * 100),
        },
    }
    with open(RES / "a1668_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # ---------- 図 ----------
    d = df[df.remember_failed].reset_index(drop=True)
    lab = [f"{r:g}%" for r in d.rate_pct]
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x, d.time_test_part_min, color=BLUE, label="確かめた版（1回15分）")
    ax.bar(x, d.time_fail_part_min, bottom=d.time_test_part_min, color=ORANGE, label="組み立てられなかった試し（1回5分）")
    for i, r in d.iterrows():
        ax.text(i, r.time_mean_min + 2, f"{r.time_mean_min:.1f}分", ha="center", fontsize=9)
    ax.set_xticks(x, lab)
    ax.set_xlabel("組み立てられない版の割合")
    ax.set_ylabel("1回の探しの時間の平均（分）")
    ax.set_ylim(0, d.time_mean_min.max() * 1.45)
    ax.set_title("組み立てられない版がまざったときの探しの時間（10,000回の平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    save(fig, "a1668_time_by_rate.png", SRC)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x, d.unresolved_pct, color=BLUE, label="シミュレーション（10,000回）")
    ax.plot(x, d.unresolved_formula_pct, "o", color=ORANGE, label="式（版 c−1 と版 c のどちらかが組み立てられない）")
    for i, r in d.iterrows():
        ax.text(i + 0.12, r.unresolved_pct + 1.0, f"{r.unresolved_pct:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x, lab)
    ax.set_xlabel("組み立てられない版の割合")
    ax.set_ylabel("1件まで絞れずに終わった割合（%）")
    ax.set_ylim(0, max(d.unresolved_pct.max(), d.unresolved_formula_pct.max()) * 1.18)
    ax.set_title("1件まで絞れずに終わった探しの割合")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1668_unresolved.png", SRC)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ks = list(rl.index.astype(int))
    ax.bar([str(k) for k in ks], rl.values, color=BLUE)
    for i, v in enumerate(rl.values):
        ax.text(i, v + rl.values.max() * 0.02, f"{v}回", ha="center", fontsize=9)
    ax.set_xlabel("絞れずに残った範囲の件数（この中のどれかが原因）")
    ax.set_ylabel("探しの数（10,000回のうち）")
    ax.set_ylim(0, rl.values.max() * 1.18)
    ax.set_title("組み立てられない版5%：絞れずに終わったときに残った件数")
    save(fig, "a1668_range_left.png", SRC)


if __name__ == "__main__":
    main()
