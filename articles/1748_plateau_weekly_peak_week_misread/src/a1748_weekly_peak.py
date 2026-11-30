"""1748 新規を週で数えると、週ごとの振れで、山の位置を何週読み違えるのか？
企画79の共通の場（common.py）。週で数える場面：1か月＝30日、1週＝7日、週の平均＝月の式の平均×7÷30、1〜257週。場面の種 1748。"""
import json
import numpy as np
import pandas as pd
import common as c

SEED = 1748
SCALE = 7 / 30
BLOCKS = [1, 2, 4]                        # 確かめ：何週ずつまとめて数えるか
CEILS = [50000, 200000, 800000]           # 確かめ：天井（200,000 が共通の場）
SRC = "出典：架空の会員制のサービス（企画79の共通の場を週で数えた道、作成者が乱数で作成、共通の場 seed 1737、場面 seed 1748）"


def own_mean(path, ceil):
    """その道の、前の週までの累積から出した週の新規の平均（その道の「振れのない山」を出すため）"""
    cum = np.asarray(path["cum"], float)
    prev = np.concatenate([[0.0], cum[:-1]])
    a, b = c.means(prev, ceil, c.P_OUT, c.Q_NB, SCALE)
    return a + b


def block_peak(x, b):
    """b 週ずつ（1〜b週、b+1〜2b週、…。端の余りは使わない）に足して、いちばん多いまとまりの真ん中の週"""
    n = (len(x) // b) * b
    s = np.asarray(x[:n], float).reshape(-1, b).sum(1)
    j = int(np.argmax(s))
    return j * b + (b + 1) / 2


def analyze(runs, ceil, blocks):
    res = []
    for i, r in enumerate(runs):
        mu = own_mean(r, ceil)
        true_pk = c.peak_index(mu)
        row = {"run": i + 1, "own_mean_peak_week": true_pk, "own_mean_peak_value": float(mu.max()),
               "observed_peak_week": c.peak_index(r["new"]), "observed_peak_value": int(r["new"].max())}
        for b in blocks:
            row[f"block{b}_peak_mid_week"] = block_peak(r["new"], b)
            row[f"block{b}_err_weeks"] = row[f"block{b}_peak_mid_week"] - true_pk
        row["n_ties_at_peak"] = int((r["new"] == r["new"].max()).sum())
        res.append(row)
    return pd.DataFrame(res)


def summarize(df, b, ref=None):
    e = df[f"block{b}_err_weeks"].to_numpy()
    ae = np.abs(e)
    out = {"block_weeks": b, "err_q10": float(c.quantile_step(e, .1)), "err_q50": float(c.quantile_step(e, .5)),
           "err_q90": float(c.quantile_step(e, .9)), "abs_err_mean": float(ae.mean()),
           "abs_err_q50": float(c.quantile_step(ae, .5)), "abs_err_q90": float(c.quantile_step(ae, .9)),
           "abs_err_max": float(ae.max()),
           "share_abs_err_0_pct": 100 * np.mean(ae == 0), "share_abs_err_le1_pct": 100 * np.mean(ae <= 1),
           "share_abs_err_ge2_pct": 100 * np.mean(ae >= 2), "share_abs_err_ge4_pct": 100 * np.mean(ae >= 4)}
    if ref is not None:
        d = df[f"block{b}_peak_mid_week"].to_numpy() - ref
        out.update({"vs_expected_q10": float(c.quantile_step(d, .1)), "vs_expected_q50": float(c.quantile_step(d, .5)),
                    "vs_expected_q90": float(c.quantile_step(d, .9))})
    return out


def main():
    chk = c.field_check()
    ex = c.expected_path(n=c.WEEKS, scale=SCALE)
    ex_pk = c.peak_index(ex["new"]); ex_pv = float(ex["new"].max())
    # 山のまわりの平らさ：式の道で、山との差が1週の振れの目安（山の平均の平方根）より小さい週
    sd_pk = float(np.sqrt(ex_pv))
    flat = np.nonzero(ex["new"] >= ex_pv - sd_pk)[0] + 1
    flat2 = np.nonzero(ex["new"] >= ex_pv - 2 * sd_pk)[0] + 1

    runs = c.make_runs(SEED, n=c.WEEKS, scale=SCALE)
    df = analyze(runs, c.CEIL, BLOCKS)
    df.to_csv(c.RES / "runs_peak_weeks.csv", index=False, float_format="%.6f")
    summ = [summarize(df, b, ex_pk) for b in BLOCKS]
    own_counts = {int(k): int(v) for k, v in df["own_mean_peak_week"].value_counts().sort_index().items()}
    obs_counts = {int(k): int(v) for k, v in df["observed_peak_week"].value_counts().sort_index().items()}

    # 確かめ：天井を変える（週で数える。天井ごとに種1748の生成器を作り直す）
    ceil_rows = []
    for K in CEILS:
        rr = runs if K == c.CEIL else c.make_runs(SEED, n=c.WEEKS, scale=SCALE, ceil=K)
        e = c.expected_path(n=c.WEEKS, ceil=K, scale=SCALE)
        dd = df if K == c.CEIL else analyze(rr, K, [1])
        s = summarize(dd, 1)
        pv = float(e["new"].max())
        s.update({"ceil": K, "expected_peak_week": c.peak_index(e["new"]), "expected_peak_value": pv,
                  "noise_over_peak_pct": 100 * np.sqrt(pv) / pv,
                  "flat_weeks_within_1sd": int((e["new"] >= pv - np.sqrt(pv)).sum())})
        ceil_rows.append(s)
    ceil_df = pd.DataFrame(ceil_rows)
    ceil_df.to_csv(c.RES / "by_ceiling.csv", index=False, float_format="%.6f")
    pd.DataFrame(summ).to_csv(c.RES / "by_block.csv", index=False, float_format="%.6f")

    ex1 = runs[0]
    mu1 = own_mean(ex1, c.CEIL)
    pd.DataFrame({"week": np.arange(1, c.WEEKS + 1), "expected_new": ex["new"], "expected_cum": ex["cum"],
                  "run1_new": ex1["new"], "run1_cum": ex1["cum"], "run1_own_mean": mu1}).to_csv(
        c.DATA / "weekly_expected_and_run1.csv", index=False, float_format="%.6f")

    out = {"field_check": chk,
           "kbrief_scene12_check": {"expected_peak_week": ex_pk, "expected_peak_value": ex_pv, "kbrief": [55, 3155]},
           "expected": {"peak_week": ex_pk, "peak_value": ex_pv, "sd_guide_at_peak": sd_pk,
                        "weeks_within_1sd": [int(flat[0]), int(flat[-1])], "n_weeks_within_1sd": int(flat.size),
                        "weeks_within_2sd": [int(flat2[0]), int(flat2[-1])], "n_weeks_within_2sd": int(flat2.size),
                        "cum_at_peak": float(ex["cum"][ex_pk - 1]), "new_at_peak_minus4": float(ex["new"][ex_pk - 5]),
                        "new_at_peak_plus4": float(ex["new"][ex_pk + 3]),
                        "peak_minus_new_at_peak_minus4": ex_pv - float(ex["new"][ex_pk - 5]),
                        "peak_minus_new_at_peak_plus4": ex_pv - float(ex["new"][ex_pk + 3])},
           "runs": {"n": len(runs), "seed": SEED, "by_block": summ, "own_mean_peak_week_counts": own_counts,
                    "observed_peak_week_counts": obs_counts,
                    "runs_with_ties_at_peak": int((df["n_ties_at_peak"] > 1).sum())},
           "run1": {"own_mean_peak_week": int(df.loc[0, "own_mean_peak_week"]),
                    "observed_peak_week": int(df.loc[0, "observed_peak_week"]),
                    "observed_peak_value": int(df.loc[0, "observed_peak_value"])},
           "by_ceiling": ceil_rows}
    with open(c.RES / "a1748_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)

    # ---- 図 ----
    plt = c.plt
    w = np.arange(1, c.WEEKS + 1)
    lo, hi = 30, 85
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.bar(w[lo - 1:hi], ex1["new"][lo - 1:hi], color=c.LIGHT, label="1回目の道の週の新規")
    ax.plot(w[lo - 1:hi], mu1[lo - 1:hi], color=c.BLUE, lw=1.8, label="その道の振れのない平均")
    pk_o, pk_t = out["run1"]["observed_peak_week"], out["run1"]["own_mean_peak_week"]
    ax.bar([pk_o], [ex1["new"][pk_o - 1]], color=c.ORANGE, label=f"いちばん多い週（{pk_o}週目）")
    ax.axvline(pk_t, color=c.INK, lw=1, ls="--", label=f"平均の山（{pk_t}週目）")
    ax.set_ylim(0, None); ax.set_xlabel("週目"); ax.set_ylabel("週の新規（人）")
    ax.set_title("山のまわりは平らで、いちばん多い週は振れで動く（例：1回目の道）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    c.save(fig, "a1748_example_run.png", SRC, y=-0.13)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    e1 = df["block1_err_weeks"].to_numpy().astype(int)
    ks = np.arange(e1.min(), e1.max() + 1)
    ax.bar(ks, [100 * np.mean(e1 == k) for k in ks], color=c.BLUE)
    ax.set_ylim(0, None); ax.set_xlabel("いちばん多い週 − その道の平均の山の週（週）"); ax.set_ylabel("1,000回のうちの割合（%）")
    ax.set_title("週で数えたときの、山の位置の読み違い（1,000回）")
    c.save(fig, "a1748_err_hist.png", SRC)

    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.0))
    axs[0].bar([f"{b}週ずつ" for b in BLOCKS], [s["share_abs_err_ge2_pct"] for s in summ], color=c.BLUE)
    axs[0].set_ylim(0, 100); axs[0].set_ylabel("2週以上読み違えた回（%）"); axs[0].set_title("まとめて数える週の数\n（まとまりの真ん中の週で比べる）", fontsize=10)
    axs[1].bar([f"{K // 10000}万人" for K in CEILS], [s["share_abs_err_ge2_pct"] for s in ceil_rows], color=c.ORANGE)
    axs[1].set_ylim(0, 100); axs[1].set_title("天井（1週ずつ数える）\n ", fontsize=10)
    fig.suptitle("山の位置を2週以上読み違えた回の割合（1,000回）", fontsize=12, y=1.04)
    c.save(fig, "a1748_err_by_block_ceiling.png", SRC)


if __name__ == "__main__":
    main()
