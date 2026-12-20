"""2318 10人で数えた観察会と1人で数えた観察会の数をそのまま比べると、群れは何倍活発に見えるのか？（流れ星の数）

企画127の共通の場（場の種2313、1,000組×10夜）をそのまま使う。夜ごとの見える限界の明るさ・雲もそのまま。群れの活発さは同じ。
群れの星だけを数える。10人＝u_obs の列0〜9（方位36度おき、高さ50度）、1人＝列0（方位0度）。
主：10人の誰か1人でも÷1人。従：10人の合計÷1人。確かめ：3人（列0・3・6、方位0・108・216度）、5人（列0・2・4・6・8、方位0・72・144・216・288度）。
比べ方：①1,000組×10夜の合計どうしの比（主）、②同じ夜の2つの記録の比（夜ごと）、③別々の観察会（組 r の10人と組 r+1 の1人、同じ夜の番号）の比。
この場面は場面の乱数を使わない（記事の種2318は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, seen_matrix, coverage_one, coverage_group, field_check, q_inv, FIELD_EXPECTED,
                    LM_PER_NIGHT, CLOUD_PER_NIGHT, NIGHTS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2318
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の流れ星の観察会、共通の場（1,000組×10夜、乱数 seed 2313）"
R = 1000
GROUPS = {"n1": [0], "n3": [0, 3, 6], "n5": [0, 2, 4, 6, 8], "n10": list(range(10))}


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    union = {g: np.zeros((R, NIGHTS)) for g in GROUPS}
    ssum = {g: np.zeros((R, NIGHTS)) for g in GROUPS}
    hour_u = {g: np.zeros(8) for g in GROUPS}; hour_s10 = np.zeros(8)
    vis = np.zeros((R, NIGHTS))
    for r, nights in enumerate(iter_field()):
        for k, nt in enumerate(nights):
            sh = nt["shower"]
            visible, seen = seen_matrix(nt, LM_PER_NIGHT[k], CLOUD_PER_NIGHT[k])   # 10人、j 番目は方位36×j 度
            vis[r, k] = (visible & sh).sum()
            hr = (nt["minute"] // 60).astype(int)
            for g, cols in GROUPS.items():
                s = seen[:, cols]
                u = s.any(1) & sh
                union[g][r, k] = u.sum(); ssum[g][r, k] = s[sh].sum()
                hour_u[g] += np.bincount(hr[u], minlength=8)[:8]
            hour_s10 += np.bincount(hr[sh], weights=seen[sh].sum(1), minlength=8)[:8]
    print("field", round(time.time() - t0, 1))

    one = union["n1"]
    c1 = coverage_one()
    res = {}
    for g, cols in GROUPS.items():
        azs = [36.0 * j for j in cols]
        cg = coverage_group(azs)
        res[g] = {"n_obs": len(cols), "cols": cols, "az": azs,
                  "union_per_night": float(union[g].mean()), "sum_per_night": float(ssum[g].mean()),
                  "union_over_one": float(union[g].sum() / one.sum()), "sum_over_one": float(ssum[g].sum() / one.sum()),
                  "union_over_visible": float(union[g].sum() / vis.sum()),
                  "formula_coverage_group": cg, "formula_union_over_one": cg / c1, "formula_sum_over_one": float(len(cols))}
    # 夜ごとの比（同じ夜の2つの記録）と、別々の観察会（組 r の10人と組 r+1 の1人）
    u10 = union["n10"]; s10 = ssum["n10"]
    one_next = np.roll(one, -1, axis=0)
    ok = (one > 0).ravel(); ok2 = (one_next > 0).ravel()   # 1人の記録が0個の夜は比が出せないので外す
    same_u = (u10 / np.maximum(one, 1)).ravel()[ok]; same_s = (s10 / np.maximum(one, 1)).ravel()[ok]
    sep_u = (u10 / np.maximum(one_next, 1)).ravel()[ok2]
    out["main"] = {
        "visible_per_night": float(vis.mean()), "coverage_one_formula": c1, "groups": res,
        "one_zero_nights": int((one == 0).sum()),
        "night_ratio_same_night_union10": summ(same_u), "night_ratio_same_night_sum10": summ(same_s),
        "night_ratio_separate_meetings_union10": summ(sep_u),
        "group_ratio_union10": summ(u10.sum(1) / one.sum(1)),
        "hourly": [{"hour_index": i, "label": f"{(20 + i) % 24}時台", "one": float(hour_u["n1"][i] / (R * NIGHTS)),
                    "union10": float(hour_u["n10"][i] / (R * NIGHTS)), "sum10": float(hour_s10[i] / (R * NIGHTS)),
                    "union10_over_one": float(hour_u["n10"][i] / hour_u["n1"][i]),
                    "sum10_over_one": float(hour_s10[i] / hour_u["n1"][i])} for i in range(8)],
    }
    by_night = []
    for k in range(NIGHTS):
        by_night.append({"night": k + 1, "lm": LM_PER_NIGHT[k], "cloud": CLOUD_PER_NIGHT[k],
                         "one_per_night": float(one[:, k].mean()), "union10_per_night": float(u10[:, k].mean()),
                         "sum10_per_night": float(s10[:, k].mean()),
                         "union10_over_one": float(u10[:, k].sum() / one[:, k].sum()),
                         "sum10_over_one": float(s10[:, k].sum() / one[:, k].sum()),
                         "same_night_ratio_q10": float(q_inv((u10[:, k] / np.maximum(one[:, k], 1))[one[:, k] > 0], 0.1)),
                         "same_night_ratio_q90": float(q_inv((u10[:, k] / np.maximum(one[:, k], 1))[one[:, k] > 0], 0.9))})
    out["by_night"] = by_night
    out["main"]["nights_ratio_over8_same"] = int((same_u > 8).sum()); out["main"]["nights_ratio_over8_separate"] = int((sep_u > 8).sum())
    out["main"]["nights_used_same"] = int(ok.sum()); out["main"]["nights_used_separate"] = int(ok2.sum())
    clear = [k for k in range(NIGHTS) if CLOUD_PER_NIGHT[k] == 0]
    cloudy = [k for k in range(NIGHTS) if CLOUD_PER_NIGHT[k] > 0]
    out["main"]["clear_nights_union10_over_one"] = float(u10[:, clear].sum() / one[:, clear].sum())
    out["main"]["cloudy_nights_union10_over_one"] = float(u10[:, cloudy].sum() / one[:, cloudy].sum())

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_people.csv", [{"group": g, "n_obs": v["n_obs"], "az": " ".join(f"{a:g}" for a in v["az"]),
                                  "union_per_night": v["union_per_night"], "sum_per_night": v["sum_per_night"],
                                  "union_over_one": v["union_over_one"], "sum_over_one": v["sum_over_one"],
                                  "formula_union_over_one": v["formula_union_over_one"]} for g, v in res.items()])
    wcsv(RES / "by_night.csv", by_night)
    wcsv(DATA / "hourly_counts.csv", out["main"]["hourly"])
    bins = np.arange(0, 13.01, 0.25)
    h_same = np.histogram(np.clip(same_u, 0, 12.99), bins)[0]; h_sep = np.histogram(np.clip(sep_u, 0, 12.99), bins)[0]
    wcsv(DATA / "night_ratio_hist.csv", [{"bin_lo": float(bins[i]), "bin_hi": float(bins[i + 1]), "same_night": int(h_same[i]),
                                          "separate_meetings": int(h_sep[i])} for i in range(len(bins) - 1)])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：1時間ごとの数（同じ群れを3つの数え方で） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    hrs = np.arange(8)
    lab = [f"{(20 + i) % 24}時" for i in hrs]
    hh = out["main"]["hourly"]
    for key, col, nm in [("sum10", ORANGE, "10人の1人ずつの合計"), ("union10", BLUE, "10人の誰か1人でも"), ("one", GRAY, "1人の記録")]:
        v = [h[key] for h in hh]
        ax.plot(hrs, v, "o-", color=col, label=nm)
        ax.text(7.15, v[-1], f"{v[-1]:.1f}", fontsize=8.5, color=col, va="center")
    pk = int(np.argmax([h["one"] for h in hh]))
    ax.annotate(f"{hh[pk]['label']}：\n誰か1人でもは1人の{hh[pk]['union10_over_one']:.2f}倍\n合計は{hh[pk]['sum10_over_one']:.2f}倍",
                xy=(pk, hh[pk]["union10"]), xytext=(pk + 0.3, 8.5), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.set_xticks(hrs); ax.set_xticklabels(lab); ax.set_xlabel("時間（その時刻からの1時間）")
    ax.set_ylabel("1時間に数えた群れの星（10,000夜の平均）"); ax.set_ylim(0, max(h["sum10"] for h in hh) * 1.12); ax.set_xlim(-0.3, 7.7)
    ax.set_title("同じ群れでも、数え方で活発さが3倍・10倍に見える")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_hourly_profile.png", SRC + "。夜ごとの見える限界・雲はそのまま")

    # ---- 図2：夜ごとの比の散らばり ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ctr = (bins[:-1] + bins[1:]) / 2
    ax.bar(ctr, h_same / h_same.sum() * 100, width=0.25, color=BLUE, alpha=0.85, label="同じ夜・同じ空の2つの記録")
    ax.step(bins[:-1], h_sep / h_sep.sum() * 100, where="post", color=ORANGE, lw=1.6, label="別々の観察会（同じ置き方の別の夜）")
    ax.axvline(res["n10"]["union_over_one"], color=INK, ls="--", lw=1)
    ax.text(res["n10"]["union_over_one"] + 0.15, (h_same / h_same.sum() * 100).max() * 0.95,
            f"合計どうしの比 {res['n10']['union_over_one']:.3f}倍", fontsize=8.5)
    ax.set_xlim(0, 8); ax.set_xlabel("10人の誰か1人でも÷1人の記録（1夜ごと）"); ax.set_ylabel("夜の割合（%）")
    ax.set_title("1夜どうしで比べると、倍率は夜で大きく振れる")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, f"a{NO}_night_ratio_hist.png", SRC + f"。10,000夜。8倍を超える夜（同じ夜{out['main']['nights_ratio_over8_same']}夜、別々{out['main']['nights_ratio_over8_separate']}夜）は図の外")

    # ---- 図3：人数ごとの倍率と式 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    gs = ["n3", "n5", "n10"]; x = np.arange(len(gs)); w = 0.26
    v_u = [res[g]["union_over_one"] for g in gs]; v_f = [res[g]["formula_union_over_one"] for g in gs]
    v_s = [res[g]["sum_over_one"] for g in gs]
    for off, v, col, nm in [(-w, v_u, BLUE, "誰か1人でも÷1人"), (0, v_f, LIGHT, "誰か1人でも÷1人（雲なしの式）"),
                            (w, v_s, ORANGE, "1人ずつの合計÷1人")]:
        ax.bar(x + off, v, w, color=col, label=nm)
        for xi, vv in zip(x, v):
            ax.text(xi + off, vv + 0.12, f"{vv:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{res[g]['n_obs']}人" for g in gs])
    ax.set_ylabel("1人の記録の何倍か"); ax.set_ylim(0, 11.5)
    ax.set_title("人数を増やしても、誰か1人でもは3倍あまりで止まる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_by_people.png", SRC + "。3人は方位0・108・216度、5人は72度おき、10人は36度おき")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
