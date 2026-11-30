"""1641 60マスを平均の目3.5で割った見込みと、実際の平均の手数のずれ（すごろく）

企画71の共通の場：架空のすごろく盤（0〜60、3マス戻る5か所・1回休み3か所・近道2本）、サイコロ1つ。
手数は番（1回休みの番も1番）で数える。上がりの決まりは、既定の「ちょうど60」と「越えてもよい」。
特別なマスの3種類（戻る・休み・近道）と上がりの決まりを入れたり外したりした16通りを、
状態の移り変わりの表（式どおり）と100,000回の遊び（seed 1641）で数える。
確かめに「越えた分だけ戻る」決まり（場面で足したもの）も数える。
"""
import itertools
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save
from a1641_board import make_board, table, summarize_pmf, simulate, quantile_int, BACK, REST, LADDER

SEED = 1641
N_GAMES = 100_000
EST = 60 / 3.5
SRC = "出典：架空のすごろく盤（作成者が置いた盤。表は式どおり、遊びは乱数 seed 1641 で100,000回）"
RULE_JA = {"exact": "ちょうど60", "over": "越えてもよい", "bounce": "越えた分だけ戻る"}


def r3(x):
    return float(round(float(x), 3))


def r2(x):
    return float(round(float(x), 2))


def label(back, rest, ladder):
    parts = [n for f, n in zip((back, rest, ladder), ("戻る", "休み", "近道")) if f]
    if len(parts) == 3:
        return "基本の盤"
    return "無地の盤" if not parts else "+".join(parts) + "だけ"


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    rows, pmfs, sims = [], {}, {}
    conds = [(b, r, l, rule) for rule in ("exact", "over")
             for b, r, l in itertools.product((1, 0), repeat=3)]
    conds += [(1, 1, 1, "bounce"), (0, 0, 0, "bounce")]
    for b, r, l, rule in conds:
        board = make_board(60, bool(b), bool(r), bool(l))
        fin, _ = table(board, rule)
        s = summarize_pmf(fin)
        sim = simulate(board, rule, 1, N_GAMES, rng)
        tu = sim["turns"]
        key = (b, r, l, rule)
        pmfs[key] = fin
        sims[key] = sim
        cdf = np.cumsum(fin)
        rows.append({
            "board": label(b, r, l), "back3": b, "rest": r, "shortcut": l, "rule": RULE_JA[rule],
            "table_mean": s["mean"], "table_p10": s["p10"], "table_p50": s["p50"], "table_p90": s["p90"],
            "table_within_17_share": float(cdf[16]), "table_turns_until_1e-12": s["table_turns"],
            "sim_mean": float(tu.mean()), "sim_p10": quantile_int(tu, 0.1), "sim_p50": quantile_int(tu, 0.5),
            "sim_p90": quantile_int(tu, 0.9), "sim_within_17_share": float(np.mean(tu <= 17)),
            "sim_mean_rolls": float(sim["rolls"].mean()), "sim_truncated": sim["truncated"],
            "gap_vs_estimate": s["mean"] - EST, "ratio_vs_estimate": s["mean"] / EST,
        })
    df = pd.DataFrame(rows)
    df.to_csv(RES / "conditions.csv", index=False, float_format="%.6f")

    m = {(int(x.back3), int(x.rest), int(x.shortcut), k): x.table_mean
         for x in df.itertuples() for k, v in RULE_JA.items() if v == x.rule}

    # ---- それぞれの決まりの効き目（ほかの決まりの入れ方8通りでの幅） ----
    eff = []
    for name in ("exact", "back3", "rest", "shortcut"):
        vals = []
        for b, r, l in itertools.product((1, 0), repeat=3):
            if name == "exact":
                vals.append(("・".join([label(b, r, l)]), m[(b, r, l, "exact")] - m[(b, r, l, "over")]))
        if name != "exact":
            idx = {"back3": 0, "rest": 1, "shortcut": 2}[name]
            for rule in ("exact", "over"):
                for others in itertools.product((1, 0), repeat=2):
                    on = list(others); on.insert(idx, 1)
                    off = list(others); off.insert(idx, 0)
                    oth = [n for i, n in enumerate(("戻る", "休み", "近道")) if i != idx]
                    ctx = RULE_JA[rule] + "・" + ("".join(f"{n}{'あり' if v else 'なし'}" for n, v in zip(oth, others)))
                    vals.append((ctx, m[tuple(on) + (rule,)] - m[tuple(off) + (rule,)]))
        for ctx, v in vals:
            eff.append({"rule_added": name, "context": ctx, "effect_on_mean": v})
    eff = pd.DataFrame(eff)
    eff.to_csv(RES / "rule_effects.csv", index=False, float_format="%.6f")
    eff_sum = {k: {"min": float(g.effect_on_mean.min()), "max": float(g.effect_on_mean.max()), "n": int(len(g))}
               for k, g in eff.groupby("rule_added")}

    base = df[(df.back3 == 1) & (df["rest"] == 1) & (df.shortcut == 1) & (df.rule == "ちょうど60")].iloc[0]
    plain = df[(df.back3 == 0) & (df["rest"] == 0) & (df.shortcut == 0) & (df.rule == "ちょうど60")].iloc[0]
    base_o = df[(df.back3 == 1) & (df["rest"] == 1) & (df.shortcut == 1) & (df.rule == "越えてもよい")].iloc[0]
    plain_o = df[(df.back3 == 0) & (df["rest"] == 0) & (df.shortcut == 0) & (df.rule == "越えてもよい")].iloc[0]
    sp = [(k, df.loc[(df.back3 == k[0]) & (df["rest"] == k[1]) & (df.shortcut == k[2]) & (df.rule == "ちょうど60"), "table_mean"].iloc[0])
          for k in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]]

    decomp = {
        "estimate_60_div_3_5": EST,
        "step1_plain_over_minus_estimate": plain_o.table_mean - EST,
        "step2_exact_rule_on_plain": plain.table_mean - plain_o.table_mean,
        "step3_specials_on_exact": base.table_mean - plain.table_mean,
        "total_base_exact_minus_estimate": base.table_mean - EST,
        "alt_step2_specials_on_over": base_o.table_mean - plain_o.table_mean,
        "alt_step3_exact_rule_on_base": base.table_mean - base_o.table_mean,
        "exact_rule_share_of_total": (plain.table_mean - plain_o.table_mean) / (base.table_mean - EST),
    }
    singles = {label(*k): {"exact_mean": v, "vs_plain": v - plain.table_mean} for k, v in sp}

    main_json = {
        "estimate": EST,
        "base_exact": {c: base[c] for c in ["table_mean", "table_p10", "table_p50", "table_p90", "table_within_17_share",
                                            "sim_mean", "sim_p10", "sim_p50", "sim_p90", "sim_within_17_share", "sim_truncated",
                                            "sim_mean_rolls", "table_turns_until_1e-12"]},
        "plain_exact_table_mean": plain.table_mean, "plain_over_table_mean": plain_o.table_mean,
        "base_over_table_mean": base_o.table_mean,
        "base_bounce_table_mean": df[(df.board == "基本の盤") & (df.rule == "越えた分だけ戻る")].table_mean.iloc[0],
        "plain_bounce_table_mean": df[(df.board == "無地の盤") & (df.rule == "越えた分だけ戻る")].table_mean.iloc[0],
        "decomposition": decomp,
        "single_special_kind_exact": singles,
        "rule_effect_range": eff_sum,
        "max_abs_sim_minus_table_mean": float((df.sim_mean - df.table_mean).abs().max()),
        "quantile_mismatch_conditions": int(((df.sim_p10 != df.table_p10) | (df.sim_p50 != df.table_p50) | (df.sim_p90 != df.table_p90)).sum()),
        "total_truncated": int(df.sim_truncated.sum()),
        "n_games_per_condition": N_GAMES, "seed": SEED,
    }
    main_json = json.loads(json.dumps(main_json, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    main_json["rounded"] = {
        "estimate": r3(EST), "base_exact_mean": r3(base.table_mean), "plain_exact_mean": r3(plain.table_mean),
        "plain_over_mean": r3(plain_o.table_mean), "base_over_mean": r3(base_o.table_mean),
        "base_sim_mean": r3(base.sim_mean), "gap_total": r3(base.table_mean - EST),
        "gap_pct": r2((base.table_mean / EST - 1) * 100),
        "within_17_pct": r2(base.table_within_17_share * 100), "within_17_sim_pct": r2(base.sim_within_17_share * 100),
        "exact_rule_share_pct": r2(decomp["exact_rule_share_of_total"] * 100),
        **{f"decomp_{k}": r3(v) for k, v in decomp.items() if k.startswith(("step", "alt"))},
        **{f"effect_{k}_min": r3(v["min"]) for k, v in eff_sum.items()},
        **{f"effect_{k}_max": r3(v["max"]) for k, v in eff_sum.items()},
        "base_bounce_gap_vs_estimate": r3(main_json["base_bounce_table_mean"] - EST),
        "plain_bounce_gap_vs_estimate": r3(main_json["plain_bounce_table_mean"] - EST),
        "table_turns_until_1e-12": int(base["table_turns_until_1e-12"]),
        "max_abs_sim_minus_table_mean": r3(main_json["max_abs_sim_minus_table_mean"]),
        "base_bounce_mean": r3(main_json["base_bounce_table_mean"]), "plain_bounce_mean": r3(main_json["plain_bounce_table_mean"]),
        **{f"single_{k}_exact_mean": r3(v["exact_mean"]) for k, v in singles.items()},
        **{f"single_{k}_vs_plain": r3(v["vs_plain"]) for k, v in singles.items()},
    }
    (RES / "a1641_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 番の分布（表）----
    T = max(len(pmfs[(1, 1, 1, "exact")]), len(pmfs[(1, 1, 1, "over")]))
    dist = pd.DataFrame({"turn": np.arange(1, T + 1)})
    for key, nm in [((1, 1, 1, "exact"), "base_exact"), ((1, 1, 1, "over"), "base_over"),
                    ((0, 0, 0, "exact"), "plain_exact"), ((0, 0, 0, "over"), "plain_over")]:
        f = np.zeros(T); f[:len(pmfs[key])] = pmfs[key]
        dist[nm + "_share"] = f
        tu = sims[key]["turns"]
        dist[nm + "_sim_share"] = np.bincount(tu, minlength=T + 1)[1:T + 1] / N_GAMES
    dist.to_csv(RES / "turn_distribution.csv", index=False, float_format="%.8f")

    # ---- data ----
    sq = []
    for s in range(61):
        kind, dst = "", ""
        if s in BACK: kind, dst = "3マス戻る", BACK[s]
        elif s in REST: kind = "1回休み"
        elif s in LADDER: kind, dst = "近道", LADDER[s]
        elif s == 0: kind = "スタート"
        elif s == 60: kind = "上がり"
        sq.append({"square": s, "kind": kind, "dest": dst})
    pd.DataFrame(sq).to_csv(DATA / "board_base.csv", index=False)
    sb = sims[(1, 1, 1, "exact")]
    pd.DataFrame({"game": np.arange(1, N_GAMES + 1), "turns": sb["turns"], "rolls": sb["rolls"]}).to_csv(
        DATA / "games_base_exact.csv", index=False)

    # ---- 図1：基本の盤の手数の分布 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    tt = dist.turn.values
    lim = 60
    ax.bar(tt[:lim], dist.base_exact_share[:lim] * 100, color=BLUE, width=0.8, label="ちょうど60で上がる（既定）")
    ax.plot(tt[:lim], dist.base_over_share[:lim] * 100, color=ORANGE, marker="o", ms=3, lw=1.2, label="越えてもよい")
    ax.axvline(EST, color=INK, ls="--", lw=1)
    ax.text(EST - 0.6, ax.get_ylim()[1] * 0.97, f"60÷3.5＝{EST:.3f}番", fontsize=9, ha="right")
    ax.axvline(base.table_mean, color=BLUE, ls=":", lw=1.2)
    ax.text(base.table_mean + 0.4, ax.get_ylim()[1] * 0.80, f"平均{base.table_mean:.3f}番", fontsize=9, color=BLUE)
    ax.set_xlabel("上がるまでの番の数"); ax.set_ylabel("遊びの割合（%）"); ax.set_ylim(0, None)
    ax.set_title("基本の盤：上がるまでの番の数（表の計算）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1641_dist.png", SRC)

    # ---- 図2：見込みから実際へ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = ["60÷3.5の見込み", "無地・越えてもよい", "基本・越えてもよい", "無地・ちょうど60", "基本・ちょうど60（既定）"]
    vals = [EST, plain_o.table_mean, base_o.table_mean, plain.table_mean, base.table_mean]
    cols = [GRAY, LIGHT, LIGHT, BLUE, BLUE]
    b = ax.barh(names[::-1], vals[::-1], color=cols[::-1])
    for rect, v in zip(b, vals[::-1]):
        ax.text(v + 0.2, rect.get_y() + rect.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 26); ax.set_xlabel("上がるまでの番の数の平均（表の計算）")
    ax.set_title("平均の手数：上がりの決まりで大きく動き、基本の盤と無地の盤はほぼ同じ")
    save(fig, "a1641_means.png", SRC)

    # ---- 図3：決まりごとの効き目の幅 ----
    fig, ax = plt.subplots(figsize=(8, 4.0))
    order = ["exact", "back3", "rest", "shortcut"]
    lab = {"exact": "ちょうど60の決まり\n（盤8通り）", "back3": "3マス戻る5か所\n（ほか8通り）",
           "rest": "1回休み3か所\n（ほか8通り）", "shortcut": "近道2本\n（ほか8通り）"}
    for i, k in enumerate(order):
        v = eff[eff.rule_added == k].effect_on_mean.values
        ax.scatter(v, np.full(len(v), i), color=[ORANGE, BLUE, GREEN, INK][i], s=28, alpha=0.8)
        ax.plot([v.min(), v.max()], [i, i], color=GRAY, lw=1, zorder=0)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_yticks(range(4)); ax.set_yticklabels([lab[k] for k in order]); ax.invert_yaxis()
    ax.set_xlabel("入れたときの平均の番の数の変わり方（番、表の計算）")
    ax.set_title("それぞれの決まりを入れたときの平均の変わり方（ほかの決まりの入れ方ごと）")
    save(fig, "a1641_effects.png", SRC)

    print(json.dumps(main_json["rounded"], ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
