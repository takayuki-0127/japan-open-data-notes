"""1676 原因が設定の外にある見込みもあるとき、設定の候補を何分探して見つからなければ外を調べる手順に
切りかえるのがよく、残る見込みの下がり方からその時間は読めるのか？

企画73の共通の場（設定の候補20か所・手間・見込み・見落とし20%）を作り、確かめの値と照らしてから数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, FIG, DATA, BLUE, ORANGE, GRAY, INK, GREEN

NO = 1676
FIELD_SEED = 1665          # 共通の場を作る乱数（企画の最初の記事番号）
SIM_SEED = NO              # 場面の乱数（記事番号）
N_SIM = 10_000
MAX_CHECKS = 500           # 1回の探しの確かめの打ち切り
MISS = 0.2                 # 原因がある候補で「ここではない」と出る割合
P_SETTINGS = 0.6           # 原因が設定の候補にある見込み（場面12だけ）
OUT_MIN = 120              # 設定の外を調べる決まった手順の時間
T_GRID = np.arange(0, 301)  # 切りかえるまでに設定を探す時間 T（分）
SOURCE = "出典：架空の設定の候補20か所と設定の外（企画73の共通の場と場面12の置き方。場の種1665・seed 1676）"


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


def wquantile(values, w, q):
    order = np.argsort(values, kind="stable")
    v, cw = np.asarray(values)[order], np.cumsum(np.asarray(w)[order])
    return v[np.searchsorted(cw, q - 1e-12)].item()


def halving_checks(cause, n):
    lo, hi, k = 0, n, 0
    while hi - lo > 1:
        m = (lo + hi) // 2
        k += 1
        if m >= cause:
            hi = m
        else:
            lo = m
    return k


def field_check(field):
    cost, lines, prior = field
    bis400 = [halving_checks(c, 400) for c in range(1, 401)]
    lin400 = np.mean([399 if c == 1 else 401 - c for c in range(1, 401)])
    out = {
        "cost": cost.tolist(), "cost_sum": int(cost.sum()), "cost_mean": float(cost.mean()),
        "prior_rank1_pct": float(prior[0] * 100), "prior_rank2_pct": float(prior[1] * 100),
        "prior_sum": float(prior.sum()),
        "lines_min": int(lines.min()), "lines_max": int(lines.max()),
        "lines_median_rule": quantile(lines, 0.5), "lines_sum": int(lines.sum()),
        "linear_mean_400": float(lin400), "halving_mean_400": float(np.mean(bis400)),
        "halving_min_400": int(min(bis400)), "halving_max_400": int(max(bis400)),
        "halving_mean_800": float(np.mean([halving_checks(c, 800) for c in range(1, 801)])),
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


# ---------- 設定の探しの道すじ ----------
def settings_path(prior, cost, miss=MISS, max_checks=MAX_CHECKS):
    """見つからないかぎり (b)「見込み÷手間」の順で確かめていく道すじ（見つからなければいつも同じ）。
    返り値：各確かめの候補（0始まり）、その候補を確かめるのが何回目か、手間、終わった時刻（設定の時間の累計）、
    確かめる前の候補ごとの見込み（設定の中の重み）"""
    w = prior.astype(float).copy()
    nth = np.zeros(len(w), dtype=int)
    cand, times, costs, ends, w_before = [], [], [], [], []
    t = 0
    for _ in range(max_checks):
        score = w / cost
        i = int(np.flatnonzero(score == score.max())[0])        # 同点は順位の小さい候補
        w_before.append(w.copy())
        nth[i] += 1
        cand.append(i); times.append(nth[i]); costs.append(int(cost[i]))
        t += int(cost[i]); ends.append(t)
        w[i] *= miss
    return np.array(cand), np.array(times), np.array(costs), np.array(ends), np.array(w_before)


def evaluate(prior, cost, p_set=P_SETTINGS, out_min=OUT_MIN, miss=MISS, t_grid=T_GRID):
    """T ごとの見つかるまでの時間の分布（式どおり）。
    切りかえの決まり：設定の確かめを始める前に、設定に使った時間の合計が T 分以上で、まだ外を調べていなければ外を調べる"""
    cand, nth, costs, ends, w_before = settings_path(prior, cost, miss)
    starts = ends - costs
    # 設定にある原因が、j 番目の確かめで見つかる見込み（設定にあるとして）
    p_find = prior[cand] * (1 - miss) * miss ** (nth - 1)
    left = max(0.0, 1 - p_find.sum())                                  # 500回で見つからない見込み（打ち切り）
    rows, dists = [], {}
    for T in t_grid:
        J = int((starts < T).sum())                             # 外を調べる前に済ませる設定の確かめの数
        t_out_end = (ends[J - 1] if J > 0 else 0) + out_min
        vals = np.concatenate([ends + out_min * (np.arange(len(ends)) >= J), [t_out_end]])
        wts = np.concatenate([p_set * p_find, [1 - p_set]])
        mean = float((vals * wts).sum() / wts.sum())
        rows.append({"T": int(T), "checks_before_switch": J, "switch_at_min": int(ends[J - 1]) if J > 0 else 0,
                     "mean_min": mean, "q50_min": wquantile(vals, wts / wts.sum(), 0.5),
                     "q90_min": wquantile(vals, wts / wts.sum(), 0.9)})
        dists[int(T)] = (vals, wts)
    df = pd.DataFrame(rows)
    # 残る見込みの下がり方：j 番目の確かめを始める前（それまで見つからない）に、原因が設定にある見込み
    w_set = p_set * w_before.sum(axis=1)                        # 0.6×設定の中の重み（未正規化）
    post_set = w_set / (w_set + (1 - p_set))
    # 読み方①：外の「見込み÷手間」が、設定のいちばん大きい「見込み÷手間」以上になったら切りかえる
    best_ratio_set = p_set * (w_before / cost).max(axis=1)
    j_idx = int(np.flatnonzero((1 - p_set) / out_min >= best_ratio_set)[0])
    # 読み方②：原因が設定にある見込みが50%を下回ったら切りかえる
    j_half = int(np.flatnonzero(post_set < 0.5)[0])
    path = pd.DataFrame({"check_no": np.arange(1, len(cand) + 1), "candidate_rank": cand + 1, "nth_time": nth,
                         "cost_min": costs, "start_min": starts, "end_min": ends,
                         "post_settings_before_pct": post_set * 100,
                         "best_ratio_settings": best_ratio_set, "ratio_outside": (1 - p_set) / out_min,
                         "p_find_given_settings_pct": p_find * 100})
    return df, dists, path, {"j_index_rule": j_idx, "T_index_rule": int(starts[j_idx]),
                             "j_half_rule": j_half, "T_half_rule": int(starts[j_half]),
                             "truncated_prob": float(left)}


def summarize_rule(df, T):
    r = df[df["T"] == T].iloc[0]
    return {"T": int(T), "checks_before_switch": int(r.checks_before_switch), "mean_min": float(r.mean_min),
            "q50_min": int(r.q50_min), "q90_min": int(r.q90_min)}


def main():
    t0 = time.time()
    field = build_field()
    fc = field_check(field)
    print("field check:", fc["matches_common_field"], fc)
    cost, _, prior = field

    df, dists, path, rules = evaluate(prior, cost)
    df.to_csv(RES / "by_T.csv", index=False)
    path.to_csv(DATA / "settings_path.csv", index=False)
    best_mean = df.mean_min.min()
    best_T = df[np.isclose(df.mean_min, best_mean)]["T"]
    best_q90 = df.q90_min.min()
    best_q90_T = df[df.q90_min == best_q90]["T"]
    best_q50 = df.q50_min.min()
    best_q50_T = df[df.q50_min == best_q50]["T"]

    T_best = int(best_T.min())
    exact = {
        "best_mean": {"T_min": T_best, "T_max": int(best_T.max()), **summarize_rule(df, T_best)},
        "best_q90": {"T_min": int(best_q90_T.min()), "T_max": int(best_q90_T.max()), "q90_min": int(best_q90),
                     "mean_min_at_T_min": float(df[df["T"] == best_q90_T.min()].mean_min.iloc[0])},
        "best_q50": {"T_min": int(best_q50_T.min()), "T_max": int(best_q50_T.max()), "q50_min": int(best_q50)},
        "T0_outside_first": summarize_rule(df, 0),
        "T300": summarize_rule(df, 300),
        "index_rule": summarize_rule(df, rules["T_index_rule"]),
        "half_rule": summarize_rule(df, rules["T_half_rule"]),
        "truncated_prob_given_settings": rules["truncated_prob"],
    }
    for key in ["T0_outside_first", "T300", "index_rule", "half_rule"]:
        exact[key]["extra_vs_best_min"] = exact[key]["mean_min"] - best_mean
    exact["post_settings_at_index_switch_pct"] = float(path.post_settings_before_pct.iloc[rules["j_index_rule"]])
    exact["post_settings_at_best_switch_pct"] = float(
        path.post_settings_before_pct.iloc[exact["best_mean"]["checks_before_switch"]])
    exact["post_settings_at_half_switch_pct"] = float(path.post_settings_before_pct.iloc[rules["j_half_rule"]])
    exact["ratio_outside"] = (1 - P_SETTINGS) / OUT_MIN
    # 照らし：原因がいつも設定にあるとき（外を置かない共通の場の (b) の順）の平均
    exact["settings_only_mean_min"] = float((path.p_find_given_settings_pct / 100 * path.end_min).sum())
    exact["first_8_ranks"] = path.candidate_rank.head(8).tolist()
    # 見込みの下がり方（時刻ごと）
    marks = {}
    for tm in [0, 30, 60, 90, 120, 180, 240, 300]:
        j = int((path.start_min < tm).sum())
        marks[str(tm)] = float(path.post_settings_before_pct.iloc[j])
    exact["post_settings_pct_after_minutes"] = marks

    # ---- シミュレーション（10,000回、seed 1676。同じ乱数をすべての T で使う） ----
    rng = np.random.default_rng(SIM_SEED)
    in_set = rng.random(N_SIM) < P_SETTINGS
    which = rng.choice(20, size=N_SIM, p=prior)
    need = rng.geometric(1 - MISS, size=N_SIM)                  # 原因の候補を何回目に確かめて見つかるか
    cand, nth, costs, ends, _ = settings_path(prior, cost)
    starts = ends - costs
    pos = np.full(N_SIM, -1)
    for s in range(N_SIM):
        if in_set[s]:
            hit = np.flatnonzero((cand == which[s]) & (nth == need[s]))
            if len(hit):
                pos[s] = hit[0]
    truncated = int((in_set & (pos < 0)).sum())
    sim_rows = []
    sim_times = {}
    for T in [0, 30, 60, exact["best_mean"]["T"], rules["T_index_rule"], rules["T_half_rule"], 120, 180, 240, 300]:
        if T in sim_times:
            continue
        J = int((starts < T).sum())
        t_out_end = (ends[J - 1] if J > 0 else 0) + OUT_MIN
        tt = np.where(in_set, ends[np.maximum(pos, 0)] + OUT_MIN * (pos >= J), t_out_end).astype(float)
        tt = tt[~(in_set & (pos < 0))]
        sim_times[T] = tt
        ex = df[df["T"] == T].iloc[0]
        sim_rows.append({"T": int(T), "sim_mean_min": float(tt.mean()), "sim_q50_min": quantile(tt, 0.5),
                         "sim_q90_min": quantile(tt, 0.9), "exact_mean_min": float(ex.mean_min),
                         "exact_q50_min": int(ex.q50_min), "exact_q90_min": int(ex.q90_min)})
    sim = pd.DataFrame(sim_rows).sort_values("T")
    sim.to_csv(RES / "sim_check.csv", index=False)
    pd.DataFrame({"sim": np.arange(1, N_SIM + 1), "in_settings": in_set.astype(int),
                  "candidate_rank": np.where(in_set, which + 1, 0), "found_on_nth_check_of_it": np.where(in_set, need, 0),
                  "check_no_in_path": np.where(in_set, pos + 1, 0),
                  "time_min_T_best": np.where(in_set, ends[np.maximum(pos, 0)] + OUT_MIN * (pos >= exact["best_mean"]["checks_before_switch"]),
                                              (ends[exact["best_mean"]["checks_before_switch"] - 1]
                                               if exact["best_mean"]["checks_before_switch"] > 0 else 0) + OUT_MIN)}
                 ).to_csv(DATA / "sim_searches.csv", index=False)

    # ---- 確かめ：設定にある見込み・外の手順の時間を変える（式どおり） ----
    rob = []
    for ps in [0.4, 0.6, 0.8]:
        for om in [60, 120, 240]:
            d, _, pth, rl = evaluate(prior, cost, p_set=ps, out_min=om)
            bm = d.mean_min.min()
            bt = d[np.isclose(d.mean_min, bm)]["T"]
            idx = d[d["T"] == rl["T_index_rule"]].iloc[0]
            half = d[d["T"] == rl["T_half_rule"]].iloc[0] if rl["T_half_rule"] <= 300 else None
            rob.append({"p_settings": ps, "outside_min": om, "best_T_min": int(bt.min()), "best_T_max": int(bt.max()),
                        "best_mean_min": float(bm), "best_checks_before_switch": int(d[d["T"] == bt.min()].checks_before_switch.iloc[0]),
                        "index_T": rl["T_index_rule"], "index_mean_min": float(idx.mean_min),
                        "index_extra_min": float(idx.mean_min - bm),
                        "half_T": rl["T_half_rule"],
                        "half_mean_min": float(half.mean_min) if half is not None else None,
                        "half_extra_min": float(half.mean_min - bm) if half is not None else None,
                        "T0_extra_min": float(d.mean_min.iloc[0] - bm),
                        "T300_extra_min": float(d.mean_min.iloc[-1] - bm),
                        "post_settings_at_best_pct": float(pth.post_settings_before_pct.iloc[
                            int(d[d["T"] == bt.min()].checks_before_switch.iloc[0])])})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    out = {"no": NO, "field_check": fc, "p_settings": P_SETTINGS, "outside_min": OUT_MIN, "miss": MISS,
           "n_sim": N_SIM, "sim_truncated": truncated, "exact": exact,
           "first_checks": path.head(12)[["check_no", "candidate_rank", "nth_time", "cost_min", "start_min",
                                          "end_min", "post_settings_before_pct"]].to_dict(orient="records"),
           "robust_summary": {"index_extra_max_min": float(rob.index_extra_min.max()),
                              "half_extra_max_min": float(rob.half_extra_min.max()),
                              "best_T_range": [int(rob.best_T_min.min()), int(rob.best_T_min.max())],
                              "post_settings_at_best_range_pct": [float(rob.post_settings_at_best_pct.min()),
                                                                  float(rob.post_settings_at_best_pct.max())]}}
    with open(RES / "a1676_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：T ごとの見つかるまでの時間 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.step(df["T"], df.mean_min, where="post", color=BLUE, label="平均")
    ax.step(df["T"], df.q50_min, where="post", color=GREEN, label="50%点（真ん中）")
    ax.step(df["T"], df.q90_min, where="post", color=ORANGE, label="90%点（長引いた1割）")
    ax.axvline(T_best, color=INK, ls=":", lw=1)
    ax.text(T_best + 3, df.q90_min.max() * 1.02, f"平均がいちばん短い T＝{T_best}分〜", fontsize=8.5, color=INK)
    ax.set_ylim(0, df.q90_min.max() * 1.12)
    ax.set_xlim(0, 300)
    ax.set_xlabel("設定を探して見つからなければ外に切りかえるまでの時間 T（分）")
    ax.set_ylabel("見つかるまでの時間（分）")
    ax.set_title("切りかえる時間 T と、見つかるまでの時間（式どおり）")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "a1676_time_by_T.png", SOURCE)

    # ---- 図2：残る見込みの下がり方 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    pth = path[path.start_min <= 300]
    ax.step(pth.start_min, pth.post_settings_before_pct, where="post", color=BLUE, label="原因が設定にある見込み")
    ax.axhline(50, color=GRAY, ls="--", lw=1)
    ax.axvline(rules["T_index_rule"], color=ORANGE, ls="-", lw=1.2,
               label=f"見込み÷手間で外が上回る所（{rules['T_index_rule']}分）")
    ax.axvline(rules["T_half_rule"], color=GRAY, ls="-", lw=1.2, label=f"見込みが50%を下回る所（{rules['T_half_rule']}分）")
    ax.axvline(T_best, color=INK, ls=":", lw=1.2, label=f"平均がいちばん短い T（{T_best}分〜）")
    ax.set_ylim(0, 100); ax.set_xlim(0, 300)
    ax.set_xlabel("設定を探した時間（分、見つからなかったとき）")
    ax.set_ylabel("原因が設定にある見込み（%）")
    ax.set_title("見つからないまま探すと、設定にある見込みは下がっていく")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    save(fig, "a1676_posterior_drop.png", SOURCE)

    # ---- 図3：確かめ（9通り）の、読み方ごとの延び ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(rob))
    ax.bar(x - 0.2, rob.index_extra_min, width=0.4, color=ORANGE, label="見込み÷手間で外が上回ったら切りかえる")
    ax.bar(x + 0.2, rob.half_extra_min, width=0.4, color=GRAY, label="設定にある見込みが50%を下回ったら切りかえる")
    for i, r in enumerate(rob.itertuples()):
        ax.text(i - 0.2, r.index_extra_min + 0.6, f"{r.index_extra_min:.1f}", ha="center", fontsize=7.5, color=ORANGE)
        ax.text(i + 0.2, r.half_extra_min + 0.6, f"{r.half_extra_min:.1f}", ha="center", fontsize=7.5, color=GRAY)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(r.p_settings*100)}%\n{int(r.outside_min)}分" for r in rob.itertuples()], fontsize=8.5)
    ax.set_xlabel("設定にある見込み（上）と外の手順の時間（下）")
    ax.set_ylabel("いちばん短い平均からの延び（分）")
    ax.set_ylim(0, rob.half_extra_min.max() * 1.2)
    ax.set_title("見込み÷手間で読むと、9通りとも延びは1.5分以内（式どおり）")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    save(fig, "a1676_robust_extra.png", SOURCE)

    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=1))
    print(rob.to_string())
    print(sim.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
