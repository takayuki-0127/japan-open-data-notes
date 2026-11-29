"""1361 速さの率を「作った数」ではなく「良品の数」から出すと、効率は本当よりどれだけ低く出るのか？（架空のデータ）

架空の工場の12台（包装機・印刷機・成形機 各4台）を250日動かす。台ごとに稼働・速さ・不良の割合の平均を置き、
日ごとに振らせる。1日の計画した時間は900分。
正しい出し方：速さの率＝作った数÷（仕様の速さ×動いていた時間）、良品の率＝良品÷作った数。
誤った出し方：速さの率＝良品÷（仕様の速さ×動いていた時間）。良品の率は同じ。
効率＝稼働の率×速さの率×良品の率。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1361
SRC = "架空の工場の12台（作成者が置いた稼働・速さ・不良の割合からの乱数、seed 1361）"
PLAN = 900.0
NDAY = 250
KINDS = ["包装機"] * 4 + ["印刷機"] * 4 + ["成形機"] * 4
NAMES = [f"{k}{c}" for k, c in zip(KINDS, "ABCDABCDABCD")]
SPEC = np.array([120.0] * 4 + [80.0] * 4 + [30.0] * 4)   # 仕様の速さ（個/分）


def make_factories(rng, F, prange, drange):
    """F 工場 × 12台 × 250日。台ごとの平均を置き、日ごとに振らせる。"""
    M = len(SPEC)
    A_i = rng.uniform(0.80, 0.95, (F, M)); P_i = rng.uniform(*prange, (F, M)); d_i = rng.uniform(*drange, (F, M))
    A = np.clip(A_i[..., None] + rng.normal(0, 0.04, (F, M, NDAY)), 0.5, 1.0)
    P = np.clip(P_i[..., None] + rng.normal(0, 0.03, (F, M, NDAY)), 0.5, 1.0)
    d = np.clip(d_i[..., None] * (1 + rng.normal(0, 0.3, (F, M, NDAY))), 0.0, 0.5)
    run = PLAN * A
    made = np.round(SPEC[None, :, None] * run * P).astype(np.int64)
    bad = rng.binomial(made, d)
    good = made - bad
    return run, made, good, (A_i, P_i, d_i)


def rates(run, made, good, axis=-1):
    spec = SPEC[None, :] if run.ndim == 3 else SPEC
    R = run.sum(axis); Mk = made.sum(axis); G = good.sum(axis)
    plan = PLAN * run.shape[axis]
    A = R / plan
    P = Mk / (spec * R)
    Pw = G / (spec * R)
    Q = G / Mk
    return A, P, Pw, Q


def spearman(a, b):
    ra = a.argsort(-1).argsort(-1).astype(float); rb = b.argsort(-1).argsort(-1).astype(float)
    ra -= ra.mean(-1, keepdims=True); rb -= rb.mean(-1, keepdims=True)
    return (ra * rb).sum(-1) / np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1))


def factory_metrics(run, made, good):
    A, P, Pw, Q = rates(run, made, good)
    E = A * P * Q; Ew = A * Pw * Q
    return {"under_points_mean": 100 * (E - Ew).mean(-1),
            "under_points_max": 100 * (E - Ew).max(-1),
            "spearman_eff": spearman(E, Ew),
            "worst_eff_changed": E.argmin(-1) != Ew.argmin(-1),
            "best_eff_changed": E.argmax(-1) != Ew.argmax(-1),
            "slowest_changed": P.argmin(-1) != Pw.argmin(-1),
            "n_rank_changed_eff": (E.argsort(-1).argsort(-1) != Ew.argsort(-1).argsort(-1)).sum(-1),
            "n_rank_changed_speed": (P.argsort(-1).argsort(-1) != Pw.argsort(-1).argsort(-1)).sum(-1)}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    base_p, base_d = (0.78, 0.96), (0.01, 0.10)

    # ---- 例の工場（1つ） ----
    run, made, good, (A_i, P_i, d_i) = make_factories(rng, 1, base_p, base_d)
    run, made, good = run[0], made[0], good[0]
    A, P, Pw, Q = rates(run, made, good)
    E, Ew = A * P * Q, A * Pw * Q
    mt = pd.DataFrame({"machine": NAMES, "spec_per_min": SPEC, "A": A, "P_made": P, "P_good": Pw, "Q": Q,
                       "eff_true": E, "eff_wrong": Ew, "eff_wrong_over_true": Ew / E,
                       "under_points": 100 * (E - Ew),
                       "good_based_eff_check": good.sum(1) / (SPEC * PLAN * NDAY)})
    mt["rank_true"] = (-mt.eff_true).rank().astype(int); mt["rank_wrong"] = (-mt.eff_wrong).rank().astype(int)
    mt["speed_rank_true"] = (-mt.P_made).rank().astype(int); mt["speed_rank_wrong"] = (-mt.P_good).rank().astype(int)
    mt.round(5).to_csv(RES / "example_factory_machines.csv", index=False)
    days = pd.DataFrame({"machine": np.repeat(NAMES, NDAY), "day": np.tile(np.arange(1, NDAY + 1), len(NAMES)),
                         "run_min": run.ravel().round(3), "made": made.ravel(), "good": good.ravel()})
    days.to_csv(DATA / "example_factory_days.csv", index=False)
    # 日ごとに見ても、誤った効率÷本当の効率＝その日の良品の率（式どおり）
    Ad = run / PLAN; Pd = made / (SPEC[:, None] * run); Pwd = good / (SPEC[:, None] * run); Qd = good / made
    day_ratio_err = float(np.abs(Ad * Pwd * Qd / (Ad * Pd * Qd) - Qd).max())

    # 損失の内訳（12台の1日あたりの平均、分）
    def loss(A_, P_, Q_):
        r = A_ * PLAN
        return {"stop": PLAN - r, "speed": r * (1 - P_), "quality": r * P_ * (1 - Q_), "good_time": r * P_ * Q_}
    lt = {k: float(np.mean(v)) for k, v in loss(A, P, Q).items()}
    lw = {k: float(np.mean(v)) for k, v in loss(A, Pw, Q).items()}
    loss_tab = {"true": {k: round(v, 3) for k, v in lt.items()}, "wrong": {k: round(v, 3) for k, v in lw.items()},
                "speed_share_true_pct": round(100 * lt["speed"] / (lt["stop"] + lt["speed"] + lt["quality"]), 3),
                "speed_share_wrong_pct": round(100 * lw["speed"] / (lw["stop"] + lw["speed"] + lw["quality"]), 3),
                "defect_time_true": round(lt["quality"], 3),
                "speed_minus_true_speed_wrong": round(lw["speed"] - lt["speed"], 3)}
    ex = {"eff_true_mean": round(float(E.mean()), 5), "eff_wrong_mean": round(float(Ew.mean()), 5),
          "under_points_range": [round(float(mt.under_points.min()), 3), round(float(mt.under_points.max()), 3)],
          "under_points_mean": round(float(mt.under_points.mean()), 3),
          "ratio_equals_Q_max_abs_err": float(np.abs(mt.eff_wrong_over_true - mt.Q).max()),
          "day_ratio_equals_dayQ_max_abs_err": day_ratio_err,
          "Q_range": [round(float(Q.min()), 4), round(float(Q.max()), 4)],
          "n_rank_changed_eff": int((mt.rank_true != mt.rank_wrong).sum()),
          "n_rank_changed_speed": int((mt.speed_rank_true != mt.speed_rank_wrong).sum()),
          "worst_true": NAMES[int(E.argmin())], "worst_wrong": NAMES[int(Ew.argmin())],
          "slowest_true": NAMES[int(P.argmin())], "slowest_wrong": NAMES[int(Pw.argmin())],
          "spearman_eff": round(float(spearman(E, Ew)), 4), "loss": loss_tab}

    # ---- 1,000工場 × 置き方9通り ----
    F = 1000
    rows = []
    for pr in [(0.88, 0.96), (0.78, 0.96), (0.65, 0.96)]:
        for dr in [(0.005, 0.03), (0.01, 0.10), (0.02, 0.20)]:
            out_m = {k: [] for k in ["under_points_mean", "under_points_max", "spearman_eff", "worst_eff_changed",
                                     "best_eff_changed", "slowest_changed", "n_rank_changed_eff", "n_rank_changed_speed"]}
            for b in range(F // 250):
                r_, m_, g_, _ = make_factories(rng, 250, pr, dr)
                fm = factory_metrics(r_, m_, g_)
                for kk in out_m:
                    out_m[kk].append(fm[kk])
            fm = {kk: np.concatenate(v) for kk, v in out_m.items()}
            rows.append({"speed_low": pr[0], "speed_high": pr[1], "defect_low": dr[0], "defect_high": dr[1],
                         "under_points_mean": round(float(fm["under_points_mean"].mean()), 3),
                         "under_points_max_mean": round(float(fm["under_points_max"].mean()), 3),
                         "spearman_eff_mean": round(float(fm["spearman_eff"].mean()), 4),
                         "share_worst_eff_changed": round(float(fm["worst_eff_changed"].mean()), 4),
                         "share_best_eff_changed": round(float(fm["best_eff_changed"].mean()), 4),
                         "share_slowest_changed": round(float(fm["slowest_changed"].mean()), 4),
                         "mean_n_rank_changed_eff": round(float(fm["n_rank_changed_eff"].mean()), 3),
                         "mean_n_rank_changed_speed": round(float(fm["n_rank_changed_speed"].mean()), 3)})
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "grid.csv", index=False)
    rr = lambda s: [round(float(s.min()), 4), round(float(s.max()), 4)]
    base_row = grid[(grid.speed_low == 0.78) & (grid.defect_high == 0.10)].iloc[0].to_dict()
    gsum = {"factories_per_case": F, "base": base_row,
            "under_points_mean_range": rr(grid.under_points_mean),
            "share_slowest_changed_range": rr(grid.share_slowest_changed),
            "share_worst_eff_changed_range": rr(grid.share_worst_eff_changed),
            "share_best_eff_changed_range": rr(grid.share_best_eff_changed),
            "spearman_eff_mean_range": rr(grid.spearman_eff_mean)}
    out = {"example_factory": ex, "grid_summary": gsum}
    json.dump(out, open(RES / "a1361_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- 図1：例の工場の12台の本当の効率と誤った効率 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    x = np.arange(len(NAMES))
    ax.bar(x - .2, mt.eff_true * 100, width=.4, color=BLUE, label="本当の効率（作った数から速さ）")
    ax.bar(x + .2, mt.eff_wrong * 100, width=.4, color=ORANGE, label="良品の数から速さを出した効率")
    ax.set_xticks(x); ax.set_xticklabels(NAMES, rotation=45, ha="right", fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("効率（%、250日）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("例の工場の12台（橙＝青×その台の良品の率）", fontsize=11)
    save(fig, "a1361_example_factory.png", SRC)

    # ---- 図2：損失の内訳（12台の1日あたりの平均、分） ----
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    parts = [("stop", "止まった時間", GRAY), ("speed", "速さの損失", ORANGE), ("quality", "不良の分", GREEN),
             ("good_time", "良品を作った時間", BLUE)]
    for j, (lab, d_) in enumerate([("本当の出し方", lt), ("良品の数から速さ", lw)]):
        left = 0.0
        for key, name, col in parts:
            ax.barh(j, d_[key], left=left, color=col, label=name if j == 0 else None)
            ax.text(left + d_[key] / 2, j, f"{d_[key]:.3f}", ha="center", va="center", fontsize=7.5, color="white")
            left += d_[key]
    ax.set_yticks([0, 1]); ax.set_yticklabels(["本当の出し方", "良品の数から速さ"]); ax.invert_yaxis()
    ax.set_xlim(0, PLAN * 1.0); ax.set_xlabel("1日900分の内訳（12台の平均、分）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(.5, -.28), ncol=4)
    ax.set_title("不良の分が速さの損失にも入り、良品を作った時間が減って見える", fontsize=11)
    save(fig, "a1361_loss_breakdown.png", SRC, y=-0.30)

    # ---- 図3：置き方9通りで、いちばん遅く見える台が入れかわった工場の割合 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    dcols = [LIGHT, BLUE, INK]
    for k_, (dl, dh) in enumerate([(0.005, 0.03), (0.01, 0.10), (0.02, 0.20)]):
        sub = grid[grid.defect_high == dh]
        xs = np.arange(3) + (k_ - 1) * .26
        ax.bar(xs, sub.share_slowest_changed * 100, width=.24, color=dcols[k_], label=f"不良の割合 {dl * 100:g}〜{dh * 100:g}%")
        for xx, v in zip(xs, sub.share_slowest_changed * 100):
            ax.text(xx, v + 1, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([f"台ごとの速さの率 {a:.2f}〜0.96" for a in [0.88, 0.78, 0.65]], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("工場の割合（%、各1,000工場）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("速さの率がいちばん低く見える台が、本当にいちばん低い台と違った工場", fontsize=11)
    save(fig, "a1361_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
