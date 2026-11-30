"""1665 400件の変更の中の原因を、1件ずつ確かめるのと半分ずつに分けて確かめるのとで、
確かめる回数は何回違い、変更が800件に増えると、それぞれ何回増えるのか？

企画73の共通の場（変更の履歴400件、設定の候補20か所）を作り、確かめの値と照らしてから数える。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, FIG, DATA, BLUE, ORANGE, GRAY, INK, GREEN

NO = 1665
FIELD_SEED = 1665          # 共通の場を作る乱数（企画の最初の記事番号）
SIM_SEED = NO              # 場面の乱数（記事番号）
CHECK_MIN = 15             # 1回の確かめ：組み立て5分＋試験10分
N_SIM = 10_000
SOURCE = "出典：架空の変更の履歴（企画73の共通の場。作成者が置いた400件・800件、原因は同じ割合で1件、seed 1665）"
SOURCE_SKEW = "出典：架空の変更の履歴（企画73の共通の場。原因の位置の置き方は作成者がこの記事で足したもの、seed 1665）"


# ---------- 共通の場 ----------
def build_field():
    rng = np.random.default_rng(FIELD_SEED)
    cost = rng.integers(1, 31, size=20)          # 設定の候補の手間（順位1→20）
    lines = np.clip(np.rint(np.exp(rng.normal(np.log(20), 1.0, size=400))), 1, 2000)  # 変更ごとの行数
    prior = 0.75 ** np.arange(20)
    prior = prior / prior.sum()
    return cost, lines, prior


def halving_checks(cause, n):
    """半分ずつ：lo=0（良い）, hi=n（悪い）。m=(lo+hi)//2 を確かめる"""
    lo, hi, k = 0, n, 0
    while hi - lo > 1:
        m = (lo + hi) // 2
        k += 1
        if m >= cause:
            hi = m
        else:
            lo = m
    assert hi == cause
    return k


def linear_checks(cause, n):
    """1件ずつ：新しい方から版 n-1, n-2, ... を確かめ、初めて良い版 v で原因 v+1。版1まで悪ければ原因1"""
    k = 0
    for v in range(n - 1, 0, -1):
        k += 1
        if v < cause:          # 良い版
            assert v + 1 == cause
            return k
    assert cause == 1
    return k


def oldest_first_checks(cause, n):
    """確かめ：古い方から版1, 2, ... を確かめ、初めて悪い版 v で原因 v。版 n-1 まで良ければ原因 n"""
    k = 0
    for v in range(1, n):
        k += 1
        if v >= cause:
            return k
    return k


def quantile(values, q):
    """小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(values))
    idx = int(np.ceil(q * len(s))) - 1
    return s[max(idx, 0)].item()


def table_for(n):
    causes = np.arange(1, n + 1)
    lin = np.array([linear_checks(c, n) for c in causes])
    bis = np.array([halving_checks(c, n) for c in causes])
    old = np.array([oldest_first_checks(c, n) for c in causes])
    return pd.DataFrame({"cause": causes, "linear_checks": lin, "halving_checks": bis, "oldest_first_checks": old})


def summarize(df, weights=None):
    w = np.ones(len(df)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    out = {}
    for col in ["linear_checks", "halving_checks", "oldest_first_checks"]:
        out[col + "_mean"] = float((df[col] * w).sum())
    return out


def main():
    cost, lines, prior = build_field()
    field_check = {
        "cost": cost.tolist(), "cost_sum": int(cost.sum()), "cost_mean": float(cost.mean()),
        "cost_expected": [7, 2, 1, 14, 15, 9, 17, 20, 14, 25, 17, 28, 12, 6, 22, 3, 6, 12, 26, 29],
        "lines_min": float(lines.min()), "lines_max": float(lines.max()),
        "lines_median": float(np.median(lines)), "lines_sum": float(lines.sum()),
        "prior_rank1": float(prior[0]), "prior_rank2": float(prior[1]),
    }
    field_check["cost_matches"] = field_check["cost"] == field_check["cost_expected"]

    tabs = {n: table_for(n) for n in (400, 800)}
    for n, df in tabs.items():
        df.to_csv(DATA / f"per_cause_{n}.csv", index=False)
    field_check["halving_mean_400"] = float(tabs[400]["halving_checks"].mean())
    field_check["linear_mean_400"] = float(tabs[400]["linear_checks"].mean())
    field_check["halving_mean_800"] = float(tabs[800]["halving_checks"].mean())
    field_check["matches_expected"] = (
        field_check["cost_matches"] and field_check["cost_sum"] == 285
        and abs(field_check["halving_mean_400"] - 8.72) < 1e-9
        and abs(field_check["linear_mean_400"] - 200.4975) < 1e-9
        and abs(field_check["halving_mean_800"] - 9.72) < 1e-9
        and field_check["lines_min"] == 1 and field_check["lines_max"] == 281
        and field_check["lines_median"] == 23 and field_check["lines_sum"] == 14411)

    # ---- 式どおり（原因の番号ごとに数え上げ） ----
    exact = {}
    for n, df in tabs.items():
        d = {"n": n}
        for col, name in [("linear_checks", "linear"), ("halving_checks", "halving"), ("oldest_first_checks", "oldest_first")]:
            v = df[col].to_numpy()
            d[name + "_mean"] = float(v.mean())
            d[name + "_min"] = int(v.min())
            d[name + "_max"] = int(v.max())
            for q in (0.1, 0.5, 0.9):
                d[f"{name}_q{int(q*100)}"] = quantile(v, q)
            d[name + "_minutes_mean"] = float(v.mean() * CHECK_MIN)
        vc = df["halving_checks"].value_counts().sort_index()
        d["halving_count_share"] = {int(k): float(c / n) for k, c in vc.items()}
        d["linear_over_halving"] = d["linear_mean"] / d["halving_mean"]
        exact[n] = d
    inc = {
        "linear_increase": exact[800]["linear_mean"] - exact[400]["linear_mean"],
        "halving_increase": exact[800]["halving_mean"] - exact[400]["halving_mean"],
        "linear_ratio_800_400": exact[800]["linear_mean"] / exact[400]["linear_mean"],
        "linear_increase_minutes": (exact[800]["linear_mean"] - exact[400]["linear_mean"]) * CHECK_MIN,
        "halving_increase_minutes": (exact[800]["halving_mean"] - exact[400]["halving_mean"]) * CHECK_MIN,
    }

    # ---- 10,000回の乱数（原因を同じ割合で選ぶ） ----
    rng = np.random.default_rng(SIM_SEED)
    sim = {}
    sim_rows = []
    for n in (400, 800):
        causes = rng.integers(1, n + 1, size=N_SIM)
        df = tabs[n].set_index("cause")
        lin = df.loc[causes, "linear_checks"].to_numpy()
        bis = df.loc[causes, "halving_checks"].to_numpy()
        sim[n] = {
            "n": n, "runs": N_SIM,
            "linear_mean": float(lin.mean()), "halving_mean": float(bis.mean()),
            "linear_q10": quantile(lin, 0.1), "linear_q50": quantile(lin, 0.5), "linear_q90": quantile(lin, 0.9),
            "halving_q10": quantile(bis, 0.1), "halving_q50": quantile(bis, 0.5), "halving_q90": quantile(bis, 0.9),
            "linear_minutes_mean": float(lin.mean() * CHECK_MIN), "halving_minutes_mean": float(bis.mean() * CHECK_MIN),
            "halving_fewer_share": float((bis < lin).mean()), "linear_fewer_share": float((lin < bis).mean()),
            "tie_share": float((lin == bis).mean()),
        }
        for i, c in enumerate(causes):
            sim_rows.append((n, i + 1, int(c), int(lin[i]), int(bis[i])))
    pd.DataFrame(sim_rows, columns=["n", "run", "cause", "linear_checks", "halving_checks"]).to_csv(
        DATA / "sim_causes.csv", index=False)

    # 式での「どちらが少ないか」
    for n in (400, 800):
        df = tabs[n]
        exact[n]["halving_fewer_share"] = float((df["halving_checks"] < df["linear_checks"]).mean())
        exact[n]["linear_fewer_share"] = float((df["linear_checks"] < df["halving_checks"]).mean())
        exact[n]["tie_share"] = float((df["linear_checks"] == df["halving_checks"]).mean())

    # ---- 確かめ1：変更の件数を変える ----
    rows = []
    for n in (50, 100, 200, 400, 800, 1600, 3200, 6400):
        df = table_for(n)
        rows.append({
            "n": n, "linear_mean": float(df["linear_checks"].mean()), "halving_mean": float(df["halving_checks"].mean()),
            "halving_min": int(df["halving_checks"].min()), "halving_max": int(df["halving_checks"].max()),
            "log2_n": float(np.log2(n)), "linear_formula_half_n": (n + 1) / 2,
            "linear_over_halving": float(df["linear_checks"].mean() / df["halving_checks"].mean()),
        })
    by_n = pd.DataFrame(rows)
    by_n.to_csv(RES / "by_n.csv", index=False)

    # ---- 確かめ2：原因の位置の偏り ----
    skew_rows = []
    for n in (400, 800):
        df = tabs[n]
        c = df["cause"].to_numpy().astype(float)
        cases = {
            "uniform": np.ones(n),
            "newer_linear": c,                  # 番号に比例（新しい方ほど）
            "newer_cubic": c ** 3,              # 番号の3乗に比例
            "older_linear": n + 1 - c,          # 古い方ほど
        }
        for name, w in cases.items():
            s = summarize(df, w)
            ww = w / w.sum()
            newest_10pct = float(ww[c > n * 0.9].sum())
            skew_rows.append({"n": n, "cause_weight": name, "newest_10pct_share": newest_10pct,
                              "linear_mean": s["linear_checks_mean"], "halving_mean": s["halving_checks_mean"],
                              "oldest_first_mean": s["oldest_first_checks_mean"],
                              "linear_over_halving": s["linear_checks_mean"] / s["halving_checks_mean"]})
    skew = pd.DataFrame(skew_rows)
    skew.to_csv(RES / "cause_skew.csv", index=False)
    sk = skew.set_index(["n", "cause_weight"])
    skew_inc = {name: {
        "linear_increase": float(sk.loc[(800, name), "linear_mean"] - sk.loc[(400, name), "linear_mean"]),
        "halving_increase": float(sk.loc[(800, name), "halving_mean"] - sk.loc[(400, name), "halving_mean"])}
        for name in ["uniform", "newer_linear", "newer_cubic", "older_linear"]}

    main_json = {"no": NO, "field_check": field_check, "check_minutes": CHECK_MIN,
                 "exact": {str(k): v for k, v in exact.items()}, "increase_400_to_800": inc,
                 "sim": {str(k): v for k, v in sim.items()}, "skew_increase_400_to_800": skew_inc}
    with open(RES / "a1665_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # ---------- 図 ----------
    # 図1：原因の番号ごとの確かめる回数（400件）
    df = tabs[400]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(df["cause"], df["linear_checks"], color=ORANGE, lw=1.8, label="1件ずつ（新しい方から）")
    ax.step(df["cause"], df["halving_checks"], where="mid", color=BLUE, lw=1.8, label="半分ずつ")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 9, 20, 50, 100, 200, 399])
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v:g}"))
    ax.set_xlim(0, 401)
    ax.set_xlabel("原因の変更の番号（1＝いちばん古い、400＝いちばん新しい）")
    ax.set_ylabel("確かめる回数（対数の目盛り）")
    ax.set_title("400件の履歴：原因の位置ごとの確かめる回数（式どおり）")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a1665_per_cause.png", SOURCE)

    # 図2：400件→800件で増えた平均の回数
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    labels = ["400件", "800件"]
    for ax, key, color, title in [(axes[0], "linear_mean", ORANGE, "1件ずつ（新しい方から）"),
                                  (axes[1], "halving_mean", BLUE, "半分ずつ")]:
        vals = [exact[400][key], exact[800][key]]
        bars = ax.bar(labels, vals, color=color, width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}回", ha="center", va="bottom", fontsize=10)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.set_title(title)
        ax.set_ylabel("確かめる回数の平均")
    fig.suptitle("変更が2倍になったときの確かめる回数の平均（式どおり、原因は同じ割合）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1665_400_800.png", SOURCE)

    # 図3：原因の位置の偏りを変えた確かめ（400件と800件）
    names = {"uniform": "同じ割合", "older_linear": "古い方ほど\n多い", "newer_linear": "新しい方ほど\n多い", "newer_cubic": "新しい方に\n強く偏る"}
    order = ["older_linear", "uniform", "newer_linear", "newer_cubic"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    x = np.arange(len(order))
    for ax, key, title in [(axes[0], "linear_mean", "1件ずつ（新しい方から）"), (axes[1], "halving_mean", "半分ずつ")]:
        for j, (n, color) in enumerate([(400, GRAY), (800, INK)]):
            vals = [sk.loc[(n, o), key] for o in order]
            bars = ax.bar(x + (j - 0.5) * 0.38, vals, width=0.38, color=color if key == "linear_mean" else (GRAY if n == 400 else BLUE),
                          label=f"{n}件")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}" if key == "linear_mean" else f"{v:.2f}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([names[o] for o in order])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.set_title(title)
        ax.set_ylabel("確かめる回数の平均")
        ax.legend(frameon=False, loc="upper center", ncol=2)
    axes[0].set_xlabel("原因の位置の置き方")
    axes[1].set_xlabel("原因の位置の置き方")
    fig.suptitle("原因の位置の置き方を変えた確かめ（式どおり）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1665_skew.png", SOURCE_SKEW)


if __name__ == "__main__":
    main()
