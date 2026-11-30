"""A1713 朝の平均の待ちが5秒ほどでも、30秒以上待つ人は何%いて、0秒で乗れる人と待つ人はどう分かれているのか"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, check_field, run_morning, gen_morning_day, first_ge, save, FIG, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, DAYS, N_MORNING, PER_FLOOR, TOP)

SCENE_SEED = 1713
SRC = "出典：架空の事務所の建物とエレベーター4台（作成者が置いた値。共通の場 seed 1713、作り直しは seed 1713 の別の生成器）"


def summary(w):
    waited = w[w > 0]
    return {"n": int(len(w)), "mean": float(w.mean()), "share_zero_pct": float((w == 0).mean() * 100),
            "share_gt0_pct": float((w > 0).mean() * 100), "share_ge20_pct": float((w >= 20).mean() * 100),
            "share_ge30_pct": float((w >= 30).mean() * 100), "n_ge30": int((w >= 30).sum()), "n_zero": int((w == 0).sum()),
            "two_x_mean": float(2 * w.mean()), "share_ge40_pct": float((w >= 40).mean() * 100),
            "max": float(w.max()),
            "q50": first_ge(w, 0.5), "q75": first_ge(w, 0.75), "q90": first_ge(w, 0.9), "q95": first_ge(w, 0.95),
            "q99": first_ge(w, 0.99),
            "waited_mean": float(waited.mean()), "waited_q50": first_ge(waited, 0.5), "waited_q90": first_ge(waited, 0.9),
            "ge30_among_waited_pct": float((waited >= 30).mean() * 100),
            "share_ge_2x_mean_pct": float((w >= 2 * w.mean()).mean() * 100)}


def main():
    field = make_field()
    out = {"field_check": check_field(field)}
    r = run_morning(field["morning"])
    w = r["wait"]
    out["field"] = summary(w)
    out["field"]["no_open_time_share_pct"] = float(r["no_open_share"].mean() * 100)
    out["field"]["depart_mean"] = float(r["depart"].mean()); out["field"]["arrive_mean"] = float(r["arrive"].mean())
    # 人ごとの記録
    rows = []
    k = 0
    for day, (t, f) in enumerate(field["morning"], 1):
        for j in range(len(t)):
            rows.append((day, int(t[j]), int(f[j]), w[k], r["depart"][k], r["arrive"][k])); k += 1
    df = pd.DataFrame(rows, columns=["day", "arrive_tick", "dest", "wait_s", "to_depart_s", "to_arrive_s"])
    df.to_csv(DATA / "field_morning_people.csv", index=False)
    # 日ごと
    g = df.groupby("day")["wait_s"]
    daily = pd.DataFrame({"mean": g.mean(), "share_ge30_pct": g.apply(lambda s: (s >= 30).mean() * 100),
                          "share_gt0_pct": g.apply(lambda s: (s > 0).mean() * 100), "max": g.max()})
    daily["no_open_time_share_pct"] = r["no_open_share"] * 100
    daily.to_csv(RES / "field_daily.csv")
    out["field_daily"] = {"ge30_min_pct": float(daily["share_ge30_pct"].min()), "ge30_max_pct": float(daily["share_ge30_pct"].max()),
                          "mean_min": float(daily["mean"].min()), "mean_max": float(daily["mean"].max()),
                          "days_with_ge30_zero": int((daily["share_ge30_pct"] == 0).sum())}
    # 10分ごと
    df["slot"] = df["arrive_tick"] // 6000
    gs = df.groupby("slot")["wait_s"]
    slot = pd.DataFrame({"mean": gs.mean(), "share_gt0_pct": gs.apply(lambda s: (s > 0).mean() * 100),
                         "share_ge30_pct": gs.apply(lambda s: (s >= 30).mean() * 100)})
    slot.index = [f"8:{10*i:02d}" for i in slot.index]
    slot.to_csv(RES / "field_by_10min.csv")
    out["field_by_10min"] = slot.to_dict(orient="index")
    # 待ちの分かれ方（0秒と5秒ごと。待ちは0.1秒の刻みなので、0秒より長い人は0.1秒以上）
    hist = []
    hist.append(("0秒", int((w == 0).sum())))
    edges = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55]
    for a, b in zip(edges[:-1], edges[1:]):
        hist.append((f"{a if a else 0.1}〜{b}", int(((w > a if a == 0 else w >= a) & (w < b)).sum())))
    hist_df = pd.DataFrame(hist, columns=["bin", "people"]); hist_df["share_pct"] = hist_df["people"] / len(w) * 100
    hist_df.to_csv(RES / "field_wait_hist.csv", index=False)
    # 作り直した200組（場面の種）
    rng = np.random.default_rng(SCENE_SEED)
    sets = []
    for s in range(200):
        days = [gen_morning_day(rng) for _ in range(DAYS)]
        ww = run_morning(days)["wait"]
        sets.append((s + 1, ww.mean(), (ww > 0).mean() * 100, (ww >= 30).mean() * 100, ww.max()))
    sdf = pd.DataFrame(sets, columns=["set", "mean", "share_gt0_pct", "share_ge30_pct", "max"])
    sdf.to_csv(RES / "sets200.csv", index=False)
    out["sets200"] = {c: {"mean": float(sdf[c].mean()), "min": float(sdf[c].min()), "max": float(sdf[c].max()),
                          "q05": first_ge(sdf[c], 0.05), "q95": first_ge(sdf[c], 0.95)}
                      for c in ["mean", "share_gt0_pct", "share_ge30_pct", "max"]}
    out["sets200"]["share_ge30_le_field_pct"] = float((sdf["share_ge30_pct"] <= out["field"]["share_ge30_pct"]).mean() * 100)
    # 頑健性：各階の人数 60・100人（場面の生成器で200組のあとに30日ずつ）
    rob = {}
    for per in (60, 100):
        n = per * (TOP - 1)
        days = [gen_morning_day(rng, n) for _ in range(DAYS)]
        rob[str(per)] = summary(run_morning(days)["wait"])
    rob["80"] = out["field"]
    out["robust_per_floor"] = rob
    with open(RES / "a1713_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：待ちの分かれ方
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = [BLUE] + [ORANGE if e >= 30 else LIGHT for e in edges[:-1]]
    ax.bar(range(len(hist_df)), hist_df["share_pct"], color=cols)
    for i, v in enumerate(hist_df["share_pct"]):
        ax.text(i, v + 0.6, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(hist_df))); ax.set_xticklabels(hist_df["bin"], rotation=40, fontsize=8.5)
    ax.set_xlabel("待ち（秒。「5〜10」は5秒以上10秒未満）"); ax.set_ylabel("人の割合（%）"); ax.set_ylim(0, 60)
    ax.set_title(f"朝の待ち：0秒が{out['field']['share_zero_pct']:.2f}%、30秒以上が{out['field']['share_ge30_pct']:.2f}%（平均{out['field']['mean']:.3f}秒）")
    save(fig, "a1713_wait_hist.png", SRC + "。場の30日分の朝26,400人", y=-0.08)
    # 図2：200組の30秒以上の割合
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.hist(sdf["share_ge30_pct"], bins=np.arange(1.6, 2.81, 0.1), color=LIGHT, edgecolor="white")
    ax.axvline(out["field"]["share_ge30_pct"], color=ORANGE, lw=2)
    ax.text(out["field"]["share_ge30_pct"], ax.get_ylim()[1] * 0.92, f" 場の30日 {out['field']['share_ge30_pct']:.2f}%", color=ORANGE, fontsize=9)
    ax.set_xlabel("30秒以上待った人の割合（%）"); ax.set_ylabel("組の数")
    ax.set_title(f"作り直した200組（30日分ずつ）：{out['sets200']['share_ge30_pct']['min']:.2f}〜{out['sets200']['share_ge30_pct']['max']:.2f}%")
    save(fig, "a1713_sets200_ge30.png", SRC, y=-0.06)
    # 図3：各階の人数を変えた確かめ
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    keys = ["60", "80", "100"]; lab = ["各階60人\n（660人）", "各階80人\n（880人・場）", "各階100人\n（1,100人）"]
    for ax, key, ttl, col in [(axes[0], "share_gt0_pct", "0秒より長く待った人（%）", BLUE), (axes[1], "share_ge30_pct", "30秒以上待った人（%）", ORANGE)]:
        vals = [rob[k][key] for k in keys]
        ax.bar(range(3), vals, color=col)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02 + 0.2, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=9); ax.set_title(ttl, fontsize=11); ax.set_ylim(0, max(vals) * 1.2)
    fig.suptitle("各階の人数を変えると（どれも30日分の朝）", fontsize=12, y=1.04)
    save(fig, "a1713_robust_per_floor.png", SRC, y=-0.04)


if __name__ == "__main__":
    main()
