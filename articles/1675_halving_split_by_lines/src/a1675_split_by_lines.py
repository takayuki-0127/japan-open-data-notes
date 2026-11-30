"""1675 大きな変更ほど原因になりやすいとき、件数で半分に分けるのと、行数の合計で半分に分けるのとで、
確かめる回数の平均といちばん多い回数はどう違うのか？

企画73の共通の場（変更の履歴400件と、場の種で引いた変更ごとの行数）を作り、確かめの値と照らしてから数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, FIG, DATA, BLUE, ORANGE, GRAY, INK, GREEN

NO = 1675
FIELD_SEED = 1665          # 共通の場を作る乱数（企画の最初の記事番号）
SIM_SEED = NO              # 場面の乱数（記事番号）
N_CHANGES = 400
CHECK_MIN = 15             # 1回の確かめ：組み立て5分＋試験10分
N_SIM = 10_000
N_FIELDS = 200             # 確かめ：行数の引き直し（ばらつきごと）
SIGMAS = [0.5, 1.0, 1.5, 2.0]
SOURCE = "出典：架空の変更の履歴（企画73の共通の場。作成者が置いた400件と行数、原因は行数に比例して1件、場の種1665・seed 1675）"


# ---------- 共通の場 ----------
def build_field():
    rng = np.random.default_rng(FIELD_SEED)
    cost = rng.integers(1, 31, size=20)          # 設定の候補の手間（順位1→20）
    lines = np.clip(np.rint(np.exp(rng.normal(np.log(20), 1.0, size=400))), 1, 2000)  # 変更ごとの行数
    prior = 0.75 ** np.arange(20)
    prior = prior / prior.sum()
    return cost, lines, prior


def quantile(values, q):
    """小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(values))
    idx = int(np.ceil(round(q * len(s), 9))) - 1
    return s[max(idx, 0)].item()


def linear_checks(cause, n):
    k = 0
    for v in range(n - 1, 0, -1):
        k += 1
        if v < cause:
            return k
    return k


def search(cause, n, cum=None):
    """半分ずつの探し方。cum が None なら件数で真ん中（共通の場の基本）、
    cum（行数の累積和、cum[v]＝変更1〜v の行数の合計）があれば行数の合計で半分に分ける"""
    lo, hi, k = 0, n, 0
    while hi - lo > 1:
        if cum is None:
            m = (lo + hi) // 2
        else:
            half = (cum[hi] - cum[lo]) / 2
            cand = np.arange(lo + 1, hi)                 # lo+1〜hi-1
            diff = np.abs((cum[cand] - cum[lo]) - half)
            m = int(cand[np.argmin(diff)])               # 同点は小さい m（argmin は最初の1つ）
        k += 1
        if m >= cause:
            hi = m
        else:
            lo = m
    assert hi == cause
    return k


def field_check(lines_cost):
    cost, lines, prior = lines_cost
    bis400 = [search(c, 400) for c in range(1, 401)]
    out = {
        "cost": cost.tolist(), "cost_sum": int(cost.sum()), "cost_mean": float(cost.mean()),
        "prior_rank1_pct": float(prior[0] * 100), "prior_rank2_pct": float(prior[1] * 100),
        "lines_min": int(lines.min()), "lines_max": int(lines.max()),
        "lines_median_np": float(np.median(lines)), "lines_median_rule": quantile(lines, 0.5),
        "lines_sum": int(lines.sum()),
        "linear_mean_400": float(np.mean([linear_checks(c, 400) for c in range(1, 401)])),
        "halving_mean_400": float(np.mean(bis400)), "halving_min_400": int(min(bis400)),
        "halving_max_400": int(max(bis400)),
        "halving_mean_800": float(np.mean([search(c, 800) for c in range(1, 801)])),
    }
    expect = {"cost_sum": 285, "linear_mean_400": 200.4975, "halving_mean_400": 8.72,
              "halving_min_400": 8, "halving_max_400": 9, "halving_mean_800": 9.72,
              "lines_min": 1, "lines_max": 281, "lines_sum": 14411}
    exp_cost = [7, 2, 1, 14, 15, 9, 17, 20, 14, 25, 17, 28, 12, 6, 22, 3, 6, 12, 26, 29]
    ok = all(abs(out[key] - v) < 1e-9 for key, v in expect.items()) and out["cost"] == exp_cost \
        and round(out["prior_rank1_pct"], 2) == 25.08 and round(out["prior_rank2_pct"], 2) == 18.81 \
        and out["lines_median_rule"] == 23
    out["matches_common_field"] = bool(ok)
    return out


def checks_all(lines):
    """原因1〜n ごとに、件数で分ける・行数で分ける の確かめる回数"""
    n = len(lines)
    cum = np.concatenate([[0.0], np.cumsum(lines)])
    a = np.array([search(c, n) for c in range(1, n + 1)])
    b = np.array([search(c, n, cum) for c in range(1, n + 1)])
    return a, b


def weighted_quantile(values, w, q):
    """見込み w の重みで、小さい順に累積が初めて q 以上になる値"""
    order = np.argsort(values, kind="stable")
    v, cw = np.asarray(values)[order], np.cumsum(np.asarray(w)[order])
    return v[np.searchsorted(cw, q - 1e-12)].item()


def entropy_bits(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def describe(checks, w):
    return {"mean": float((checks * w).sum()), "min": int(checks.min()), "max": int(checks.max()),
            "q10": weighted_quantile(checks, w, 0.1), "q50": weighted_quantile(checks, w, 0.5),
            "q90": weighted_quantile(checks, w, 0.9),
            "time_min_mean": float((checks * w).sum() * CHECK_MIN), "time_min_max": int(checks.max()) * CHECK_MIN}


def main():
    t0 = time.time()
    field = build_field()
    fc = field_check(field)
    print("field check:", fc["matches_common_field"], fc)
    lines = field[1]
    n = N_CHANGES
    p_lines = lines / lines.sum()                    # 原因は行数に比例
    p_unif = np.full(n, 1 / n)

    a, b = checks_all(lines)
    per = pd.DataFrame({"change": np.arange(1, n + 1), "lines": lines.astype(int), "p_cause_pct": p_lines * 100,
                        "checks_by_count": a, "checks_by_lines": b})
    per.to_csv(DATA / "per_change.csv", index=False)

    exact = {
        "cause_by_lines": {"by_count": describe(a, p_lines), "by_lines": describe(b, p_lines),
                           "lower_bound_bits": entropy_bits(p_lines)},
        "cause_uniform": {"by_count": describe(a, p_unif), "by_lines": describe(b, p_unif),
                          "lower_bound_bits": entropy_bits(p_unif)},
    }
    exact["diff_mean_lines_minus_count_cause_by_lines"] = exact["cause_by_lines"]["by_lines"]["mean"] - exact["cause_by_lines"]["by_count"]["mean"]
    exact["diff_mean_lines_minus_count_cause_uniform"] = exact["cause_uniform"]["by_lines"]["mean"] - exact["cause_uniform"]["by_count"]["mean"]
    # 確かめる回数ごとの見込み（原因は行数に比例）
    dist = []
    for name, ch in [("by_count", a), ("by_lines", b)]:
        for k in sorted(set(ch.tolist())):
            sel = ch == k
            dist.append({"split": name, "checks": int(k), "changes": int(sel.sum()),
                         "share_pct_cause_by_lines": float(p_lines[sel].sum() * 100),
                         "share_pct_cause_uniform": float(sel.sum() * 100 / n)})
    dist = pd.DataFrame(dist)
    dist.to_csv(RES / "checks_dist.csv", index=False)

    # 行数で分けると回数が多くなる変更と少なくなる変更
    diff = b - a
    small = lines <= quantile(lines, 0.5)
    groups = {
        "share_changes_more_pct": float((diff > 0).mean() * 100),
        "share_changes_fewer_pct": float((diff < 0).mean() * 100),
        "share_changes_same_pct": float((diff == 0).mean() * 100),
        "mean_checks_by_lines_small_half": float(b[small].mean()),
        "mean_checks_by_lines_large_half": float(b[~small].mean()),
        "mean_checks_by_count_small_half": float(a[small].mean()),
        "mean_checks_by_count_large_half": float(a[~small].mean()),
        "lines_of_max_checks_by_lines": sorted(set(lines[b == b.max()].astype(int).tolist())),
        "n_changes_at_max_by_lines": int((b == b.max()).sum()),
        "share_pct_cause_at_max_by_lines": float(p_lines[b == b.max()].sum() * 100),
        "share_pct_cause_over9_by_lines": float(p_lines[b > 9].sum() * 100),
        "n_changes_over9_by_lines": int((b > 9).sum()),
    }

    # ---- シミュレーション（原因を行数に比例して10,000回） ----
    rng = np.random.default_rng(SIM_SEED)
    causes = rng.choice(n, size=N_SIM, p=p_lines) + 1
    sa, sb = a[causes - 1], b[causes - 1]
    sim = {"by_count": {"mean": float(sa.mean()), "max": int(sa.max()), "q90": quantile(sa, 0.9)},
           "by_lines": {"mean": float(sb.mean()), "max": int(sb.max()), "q90": quantile(sb, 0.9)},
           "share_by_lines_more_pct": float((sb > sa).mean() * 100),
           "share_by_lines_fewer_pct": float((sb < sa).mean() * 100)}
    pd.DataFrame({"sim": np.arange(1, N_SIM + 1), "cause": causes, "lines": lines[causes - 1].astype(int),
                  "checks_by_count": sa, "checks_by_lines": sb}).to_csv(DATA / "sim_searches.csv", index=False)

    # ---- 確かめ：行数のばらつきを変えて引き直す（seed 1675 から） ----
    rows = []
    for s in SIGMAS:
        for f in range(N_FIELDS):
            ln = np.clip(np.rint(np.exp(rng.normal(np.log(20), s, size=n))), 1, 2000)
            pa, pb = checks_all(ln)
            pl = ln / ln.sum()
            rows.append({"sigma": s, "field": f + 1,
                         "mean_by_count": float((pa * pl).sum()), "mean_by_lines": float((pb * pl).sum()),
                         "max_by_count": int(pa.max()), "max_by_lines": int(pb.max()),
                         "mean_by_lines_if_uniform": float(pb.mean()),
                         "lower_bound_bits": entropy_bits(pl)})
    rob = pd.DataFrame(rows)
    rob.to_csv(DATA / "robust_fields.csv", index=False)
    rs = rob.groupby("sigma").agg(
        mean_by_count=("mean_by_count", "mean"), mean_by_lines=("mean_by_lines", "mean"),
        max_by_count_mean=("max_by_count", "mean"), max_by_lines_mean=("max_by_lines", "mean"),
        max_by_lines_lo=("max_by_lines", "min"), max_by_lines_hi=("max_by_lines", "max"),
        mean_by_lines_if_uniform=("mean_by_lines_if_uniform", "mean"),
        lower_bound_bits=("lower_bound_bits", "mean")).reset_index()
    rob["lines_better"] = rob.mean_by_lines < rob.mean_by_count
    rob["lines_max_larger"] = rob.max_by_lines > rob.max_by_count
    share = rob.groupby("sigma").agg(share_lines_mean_smaller_pct=("lines_better", "mean"),
                                     share_lines_max_larger_pct=("lines_max_larger", "mean")).reset_index()
    share[["share_lines_mean_smaller_pct", "share_lines_max_larger_pct"]] *= 100
    rs = rs.merge(share, on="sigma")
    rs.to_csv(RES / "robust_sigma.csv", index=False)

    summary = pd.DataFrame([
        {"cause": c, "split": s, **exact[c][s], "lower_bound_bits": exact[c]["lower_bound_bits"]} for c in ["cause_by_lines", "cause_uniform"]
        for s in ["by_count", "by_lines"]])
    summary.to_csv(RES / "by_split.csv", index=False)

    out = {"no": NO, "field_check": fc, "n_changes": n, "check_min": CHECK_MIN, "n_sim": N_SIM,
           "exact": exact, "groups": groups, "sim": sim, "n_fields_per_sigma": N_FIELDS,
           "robust_sigma": rs.to_dict(orient="records")}
    with open(RES / "a1675_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：平均といちばん多い回数 ----
    e = exact["cause_by_lines"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    labels = ["件数で\n真ん中", "行数の合計で\n半分"]
    vals = [e["by_count"]["mean"], e["by_lines"]["mean"]]
    axes[0].bar([0, 1], vals, color=[BLUE, ORANGE], width=0.55)
    axes[0].axhline(e["lower_bound_bits"], color=GRAY, ls="--", lw=1)
    axes[0].text(1.35, e["lower_bound_bits"] - 0.35, f"見込みの偏りから\n出る下の目安\n{e['lower_bound_bits']:.3f}回",
                 fontsize=8, color=GRAY, va="top", ha="left")
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.2, f"{v:.3f}回", ha="center", fontsize=9)
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(labels)
    axes[0].set_xlim(-0.5, 2.2)
    axes[0].set_ylim(0, 13); axes[0].set_ylabel("確かめる回数（回）")
    axes[0].set_title("平均", fontsize=11)
    mx = [e["by_count"]["max"], e["by_lines"]["max"]]
    axes[1].bar([0, 1], mx, color=[BLUE, ORANGE], width=0.55)
    for i, v in enumerate(mx):
        axes[1].text(i, v + 0.2, f"{v}回", ha="center", fontsize=9)
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 13); axes[1].set_title("いちばん多い回数", fontsize=11)
    fig.suptitle("行数で分けると平均は減り、いちばん多い回数は増えた（式どおり）", fontsize=13)
    fig.tight_layout()
    save(fig, "a1675_mean_vs_max.png", SOURCE)

    # ---- 図2：変更の行数と確かめる回数 ----
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    jit = (np.arange(n) % 5 - 2) * 0.06
    ax.scatter(lines, a + jit, s=10, color=BLUE, alpha=0.6, label="件数で真ん中")
    ax.scatter(lines, b + jit, s=10, color=ORANGE, alpha=0.6, label="行数の合計で半分")
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"])
    ax.set_xlabel("その変更の行数（目盛りは10倍ずつ）")
    ax.set_ylabel("その変更が原因のときの確かめる回数（回）")
    ax.set_ylim(0, b.max() + 1.5)
    ax.set_title("行数で分けると、小さな変更が原因のときに回数が増える")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "a1675_lines_vs_checks.png", SOURCE)

    # ---- 図3：行数のばらつきを変えた確かめ ----
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    x = np.arange(len(SIGMAS))
    axes[0].bar(x - 0.18, rs.mean_by_count, width=0.36, color=BLUE, label="件数で真ん中")
    axes[0].bar(x + 0.18, rs.mean_by_lines, width=0.36, color=ORANGE, label="行数の合計で半分")
    axes[0].set_title("平均（行数に比例した見込みで）", fontsize=11)
    axes[1].bar(x - 0.18, rs.max_by_count_mean, width=0.36, color=BLUE)
    axes[1].bar(x + 0.18, rs.max_by_lines_mean, width=0.36, color=ORANGE)
    axes[1].set_title("いちばん多い回数（行数の引き直しの平均）", fontsize=11)
    for axx in axes:
        axx.set_xticks(x); axx.set_xticklabels([f"{s}" for s in SIGMAS])
        axx.set_xlabel("行数のばらつき（対数の標準偏差。基本は1.0）")
        axx.set_ylim(0, max(rs.max_by_lines_mean.max(), 12) * 1.15)
    axes[0].set_ylabel("確かめる回数（回）")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle(f"行数を引き直した{N_FIELDS}通りずつでも、同じ向きだった", fontsize=13)
    fig.tight_layout()
    save(fig, "a1675_robust_sigma.png", SOURCE)

    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
