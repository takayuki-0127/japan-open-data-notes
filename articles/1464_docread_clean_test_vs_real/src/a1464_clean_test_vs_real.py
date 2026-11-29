"""1464 試しに用意したきれいな書類で測った正しさは、本番の書類（かすれ・折れ・手書きのまざり）でどれだけ下がるのか？（架空のデータ）

作成者が置いた架空の紙の伝票（20欄・120文字。欄の長さは8文字と4文字を交互に10ずつ。欄の値はすべて架空の品番と数字）。
1文字ごとの読み違えの確率を、印字0.2%・手書き2%と置き、紙の条件で掛け算で上げる。
  かすれ：印字の字は5倍、手書きの字は2倍。
  折れ：折り目のかかる連続4欄の字は8倍。
  手書きのまざり：手書きのまざる伝票では、決まった8欄（4文字の欄のうち8つ）が手書き。
  紙ごとの読みにくさ：どの伝票にも、平均1の対数正規の倍率（対数の標準偏差0.3）を掛ける。
試しの束：きれいな伝票300枚（すべて印字・かすれなし・折れなし）。
本番の束：1か月5,000枚。かすれ15%・折れ20%・手書きのまざり35%（伝票ごとに別々のくじ）。
正しさ：文字の正しさ（読み違えのない文字の割合）、欄の正しさ（欄の字がすべて正しい割合）、100枚あたりの誤った欄の数。
確かめ1：試しの束に手書きとかすれを本番と同じ割合で入れ、折れだけ入れない場合。
確かめ2：本番の条件を1つずつだけ入れた場合（どの条件でどれだけ下がるか）。
確かめ3：本番の3つの条件の割合（かすれ5・15・30%×折れ10・20・40%×手書き15・35・60%）の27通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1464
SRC = "架空の伝票の読み取り（作成者が置いた文字ごとの読み違えの確率と紙の条件からの乱数、seed 1464）"
LENS = np.array([8, 4] * 10)          # 20欄・120文字
N_FIELDS, N_CHARS = len(LENS), int(LENS.sum())
FIELD_OF_CHAR = np.repeat(np.arange(N_FIELDS), LENS)
HAND_FIELDS = np.array([1, 3, 5, 7, 9, 11, 13, 15])   # 手書きになる8欄（4文字の欄）
P_PRINT, P_HAND = 0.002, 0.02
K_BLUR_PRINT, K_BLUR_HAND, K_FOLD = 5.0, 2.0, 8.0
FOLD_WIDTH = 4
LEGIBLE_SD = 0.3
N_TEST, N_PROD = 300, 5000
REPS = 200
ONE_REPS, GRID_REPS = 60, 15
PROD = {"blur": 0.15, "fold": 0.20, "hand": 0.35}
CLEAN = {"blur": 0.0, "fold": 0.0, "hand": 0.0}


def r(x, d=4):
    return round(float(x), d) + 0.0


def make_batch(rng, n, blur, fold, hand):
    """n枚の伝票の、文字ごとの読み違えの確率（n×120）と条件を返す"""
    is_blur = rng.random(n) < blur
    is_fold = rng.random(n) < fold
    is_hand = rng.random(n) < hand
    hand_char = np.zeros((n, N_CHARS), bool)
    hand_field = np.zeros((n, N_FIELDS), bool)
    hand_field[np.ix_(is_hand, HAND_FIELDS)] = True
    hand_char = hand_field[:, FIELD_OF_CHAR]
    p = np.where(hand_char, P_HAND, P_PRINT)
    p = p * np.where(is_blur[:, None], np.where(hand_char, K_BLUR_HAND, K_BLUR_PRINT), 1.0)
    start = rng.integers(0, N_FIELDS - FOLD_WIDTH + 1, n)
    fidx = np.arange(N_FIELDS)[None, :]
    fold_field = is_fold[:, None] & (fidx >= start[:, None]) & (fidx < start[:, None] + FOLD_WIDTH)
    p = p * np.where(fold_field[:, FIELD_OF_CHAR], K_FOLD, 1.0)
    leg = np.exp(rng.normal(-LEGIBLE_SD ** 2 / 2, LEGIBLE_SD, n))
    p = np.minimum(p * leg[:, None], 0.5)
    return p, is_blur, is_fold, is_hand


def read_batch(rng, p):
    wrong_char = rng.random(p.shape) < p
    wrong_field = np.zeros((p.shape[0], N_FIELDS), bool)
    np.logical_or.reduceat(wrong_char, np.r_[0, np.cumsum(LENS)[:-1]], axis=1, out=wrong_field)
    return wrong_char, wrong_field


def measure(rng, n, cond):
    p, b, f, h = make_batch(rng, n, cond["blur"], cond["fold"], cond["hand"])
    wc, wf = read_batch(rng, p)
    return {"char_acc": 1 - wc.mean(), "field_acc": 1 - wf.mean(), "wrong_fields_per100": wf.sum() / n * 100}, (p, b, f, h, wc, wf)


def summarize(rows, label):
    d = pd.DataFrame(rows)
    out = {"set": label}
    for k in ["char_acc", "field_acc", "wrong_fields_per100"]:
        out[k + "_mean"] = r(d[k].mean(), 5 if "acc" in k else 3)
        out[k + "_p10"] = r(d[k].quantile(0.1), 5 if "acc" in k else 3)
        out[k + "_p90"] = r(d[k].quantile(0.9), 5 if "acc" in k else 3)
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "fields": N_FIELDS, "chars": N_CHARS, "p_print": P_PRINT, "p_hand": P_HAND,
           "blur_mult_print": K_BLUR_PRINT, "blur_mult_hand": K_BLUR_HAND, "fold_mult": K_FOLD, "fold_fields": FOLD_WIDTH,
           "legibility_log_sd": LEGIBLE_SD, "test_sheets": N_TEST, "prod_sheets": N_PROD, "reps": REPS, "prod_shares": PROD}

    # 主：きれいな試しの束と本番の束（各200回）
    test_rows, prod_rows, mixtest_rows = [], [], []
    keep = None
    for i in range(REPS):
        m, _ = measure(rng, N_TEST, CLEAN)
        test_rows.append(m)
        m, extra = measure(rng, N_PROD, PROD)
        prod_rows.append(m)
        if i == 0:
            keep = extra
        m, _ = measure(rng, N_TEST, {"blur": PROD["blur"], "fold": 0.0, "hand": PROD["hand"]})
        mixtest_rows.append(m)
    sets = [summarize(test_rows, "試し：きれいな伝票300枚"),
            summarize(mixtest_rows, "試し：手書き・かすれを本番の割合で入れ、折れなしの300枚"),
            summarize(prod_rows, "本番：1か月5,000枚")]
    st = pd.DataFrame(sets)
    st.to_csv(RES / "test_vs_prod.csv", index=False)
    res["test_vs_prod"] = sets
    t, mx, pr = sets
    res["drop"] = {
        "field_acc_drop_points": r((t["field_acc_mean"] - pr["field_acc_mean"]) * 100, 3),
        "char_acc_drop_points": r((t["char_acc_mean"] - pr["char_acc_mean"]) * 100, 3),
        "wrong_fields_ratio": r(pr["wrong_fields_per100_mean"] / t["wrong_fields_per100_mean"], 3),
        "mixtest_field_acc_gap_points": r((mx["field_acc_mean"] - pr["field_acc_mean"]) * 100, 3),
        "mixtest_wrong_fields_ratio": r(pr["wrong_fields_per100_mean"] / mx["wrong_fields_per100_mean"], 3),
        "test_p10_above_prod_p90": bool(t["field_acc_p10"] > pr["field_acc_p90"]),
    }

    # 本番1か月（1回目）の中身：条件ごとの欄の正しさ
    p, b, f, h, wc, wf = keep
    groups = []
    for name, mask in [("条件なし", ~b & ~f & ~h), ("かすれだけ", b & ~f & ~h), ("折れだけ", ~b & f & ~h),
                       ("手書きのまざりだけ", ~b & ~f & h), ("2つ以上", (b.astype(int) + f + h) >= 2)]:
        groups.append({"group": name, "sheets": int(mask.sum()), "share": r(mask.mean()),
                       "field_acc": r(1 - wf[mask].mean(), 5), "wrong_fields_per100": r(wf[mask].sum() / max(mask.sum(), 1) * 100, 2)})
    gdf = pd.DataFrame(groups)
    gdf.to_csv(RES / "prod_by_condition.csv", index=False)
    res["prod_by_condition"] = groups
    # 誤った欄はどの条件の伝票から出たか
    wrong_per_sheet = wf.sum(axis=1)
    res["prod_wrong_share_from_clean_sheets"] = r(wrong_per_sheet[~b & ~f & ~h].sum() / wrong_per_sheet.sum())
    sheet = pd.DataFrame({"sheet": np.arange(N_PROD), "blur": b.astype(int), "fold": f.astype(int), "hand": h.astype(int),
                          "wrong_chars": wc.sum(axis=1), "wrong_fields": wrong_per_sheet})
    sheet.to_csv(DATA / "prod_month1_sheets.csv", index=False)

    # 確かめ2：条件を1つずつだけ本番の割合で入れる（各200回）
    one = []
    for name, cond in [("条件なし（きれい）", CLEAN), ("かすれだけ15%", {"blur": 0.15, "fold": 0, "hand": 0}),
                       ("折れだけ20%", {"blur": 0, "fold": 0.20, "hand": 0}),
                       ("手書きのまざりだけ35%", {"blur": 0, "fold": 0, "hand": 0.35}), ("3つとも（本番）", PROD)]:
        rows = [measure(rng, N_PROD, cond)[0] for _ in range(ONE_REPS)]
        s = summarize(rows, name)
        one.append({"condition": name, "field_acc_mean": s["field_acc_mean"], "wrong_fields_per100_mean": s["wrong_fields_per100_mean"]})
    od = pd.DataFrame(one)
    base_w = od.wrong_fields_per100_mean.iloc[0]
    od["added_wrong_fields_per100"] = (od.wrong_fields_per100_mean - base_w).round(3)
    od.to_csv(RES / "one_condition.csv", index=False)
    res["one_condition"] = od.to_dict(orient="records")
    res["sum_of_single_additions"] = r(od.added_wrong_fields_per100.iloc[1:4].sum(), 3)
    res["all_three_addition"] = r(od.added_wrong_fields_per100.iloc[4], 3)

    # 確かめ3：本番の割合の27通り（各40回）
    grid = []
    for kb in [0.05, 0.15, 0.30]:
        for kf in [0.10, 0.20, 0.40]:
            for kh in [0.15, 0.35, 0.60]:
                rows = [measure(rng, N_PROD, {"blur": kb, "fold": kf, "hand": kh})[0] for _ in range(GRID_REPS)]
                fa = np.mean([x["field_acc"] for x in rows])
                grid.append({"blur": kb, "fold": kf, "hand": kh, "field_acc": r(fa, 5),
                             "drop_points": r((t["field_acc_mean"] - fa) * 100, 3),
                             "wrong_fields_ratio": r(np.mean([x["wrong_fields_per100"] for x in rows]) / t["wrong_fields_per100_mean"], 3)})
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid27.csv", index=False)
    res["grid27"] = {"drop_points_min": float(gd.drop_points.min()), "drop_points_max": float(gd.drop_points.max()),
                     "wrong_fields_ratio_min": float(gd.wrong_fields_ratio.min()), "wrong_fields_ratio_max": float(gd.wrong_fields_ratio.max()),
                     "field_acc_min": float(gd.field_acc.min()), "field_acc_max": float(gd.field_acc.max())}

    # 図1：試しと本番の欄の正しさ（200回の分布）
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labels = ["試し：きれい\n300枚", "試し：手書き・かすれ入り\n折れなし300枚", "本番\n5,000枚"]
    vals = [[x["field_acc"] * 100 for x in rws] for rws in (test_rows, mixtest_rows, prod_rows)]
    bp = ax.boxplot(vals, whis=(10, 90), showfliers=False, widths=0.5, patch_artist=True)
    for patch, col in zip(bp["boxes"], [LIGHT, GREEN, ORANGE]):
        patch.set_facecolor(col)
    for med in bp["medians"]:
        med.set_color(INK)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(labels)
    for i, s in enumerate(sets):
        ax.text(i + 1.3, s["field_acc_mean"] * 100, f"平均{s['field_acc_mean']*100:.3f}%", va="center", fontsize=8.5)
    ax.set_ylabel("欄の正しさ（%）")
    ax.set_title("きれいな試しで測った欄の正しさは、本番より高く出た（200回）")
    save(fig, "a1464_test_vs_prod.png", "出典：" + SRC + "。箱は25〜75%、ひげは10〜90%")

    # 図2：条件を1つずつ入れたときの、100枚あたりの誤った欄
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ys = od.wrong_fields_per100_mean.values
    cols = [GRAY, BLUE, BLUE, BLUE, ORANGE]
    ax.bar(range(len(ys)), ys, 0.6, color=cols)
    for i, v in enumerate(ys):
        ax.text(i, v + 0.8, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(ys)))
    ax.set_xticklabels(["条件なし", "かすれだけ\n15%", "折れだけ\n20%", "手書きの\nまざりだけ35%", "3つとも\n（本番）"])
    ax.set_ylim(0, max(ys) * 1.18)
    ax.set_ylabel("100枚あたりの誤った欄の数")
    ax.set_title("どの条件で誤りが増えたか（5,000枚×60回の平均）")
    save(fig, "a1464_by_condition.png", "出典：" + SRC)

    # 図3：27通りの下がり幅
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    gd2 = gd.sort_values("drop_points").reset_index(drop=True)
    colmap = {0.15: LIGHT, 0.35: BLUE, 0.60: ORANGE}
    ax.bar(range(len(gd2)), gd2.drop_points, 0.75, color=[colmap[h] for h in gd2.hand])
    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=f"手書きのまざり{int(h*100)}%") for h, c in colmap.items()]
    ax.axhline(res["drop"]["field_acc_drop_points"], color=INK, lw=1, ls="--")
    ax.text(0.3, res["drop"]["field_acc_drop_points"] + 0.15, "基本の置き方", fontsize=8.5)
    ax.set_xticks([])
    ax.set_xlabel("本番の条件の割合の27通り（下がり幅の小さい順）")
    ax.set_ylabel("欄の正しさの下がり幅（ポイント）")
    ax.set_ylim(0, gd2.drop_points.max() * 1.12)
    ax.legend(handles=handles, fontsize=8.5, frameon=False, loc="upper left")
    ax.set_title("本番の条件の割合で、下がり幅はこれだけ動いた")
    save(fig, "a1464_grid27.png", "出典：" + SRC + "。各15回の平均")

    res["run_sec"] = round(time.time() - t0, 1)
    (RES / "a1464_main.json").write_text(json.dumps({k: v for k, v in res.items() if k != "run_sec"},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
