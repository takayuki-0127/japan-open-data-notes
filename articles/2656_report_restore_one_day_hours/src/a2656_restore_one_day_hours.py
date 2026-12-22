"""2656 隠した投稿を人が確かめて戻すまでに平均1日かかると、外れない投稿が誤って隠されていた時間は、
30日で合わせて何時間になるのか？（通報の数）

企画155の共通の場（場の種2649）。線3件で誤って隠した外れない投稿に、戻すまでの時間を
np.random.default_rng(2656).exponential(1.0, 件数)（投稿の番号順、平均1日の右に長い形）で引く。
暦の30日の中で隠した投稿について、隠していた時間＝min(戻すまでの時間, 30−暦の隠した時刻)。
確かめ：戻すまでを一定1日、平均0.5日・2日（同じ乱数を0.5倍・2倍）、戻さない場合（30日の終わりまで）。
隠していた間に見られなかった数の見込み＝V×(F(t＋隠していた時間)−F(t))。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, frac_viewed, field_check, FIELD_EXPECTED, round_half_up, q_inv,
                    DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2656
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の投稿のできる場（場の種2649）"


def summ(name, dur_day, V, t):
    """隠していた時間（日）から、合計・平均の時間と見られなかった数の見込み"""
    h = dur_day * 24
    lost = V * (frac_viewed(t + dur_day) - frac_viewed(t))
    return {"variant": name, "posts": int(len(h)), "hours_sum": float(h.sum()), "hours_mean": float(h.mean()),
            "hours_median": float(np.median(h)), "hours_q90": float(q_inv(h, 0.9)), "hours_max": float(h.max()),
            "views_lost_sum": float(lost.sum()), "views_lost_mean": float(lost.mean()),
            "views_lost_median": float(np.median(lost))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    V, bad, s = F["V"], F["bad"], F["s"]
    hid, j, t = hide_count(F, 3)
    m = hid & ~bad                                   # 誤って隠した投稿（投稿の番号順）
    nfh = int(m.sum())
    delay = np.random.default_rng(NO).exponential(1.0, nfh)   # 戻すまでの時間（日）
    cal = (s + t)[m]                                 # 暦の隠した時刻
    inw = cal < DAYS
    left = DAYS - cal[inw]                           # 30日の終わりまでの時間
    Vw, tw, dw = V[m][inw], t[m][inw], delay[inw]

    var = [summ("戻すまで平均1日（右に長い形、主な値）", np.minimum(dw, left), Vw, tw),
           summ("戻すまで一定1日", np.minimum(np.ones_like(dw), left), Vw, tw),
           summ("戻すまで平均0.5日（同じ乱数を0.5倍）", np.minimum(dw * 0.5, left), Vw, tw),
           summ("戻すまで平均2日（同じ乱数を2倍）", np.minimum(dw * 2.0, left), Vw, tw),
           summ("戻さない（30日の終わりまで）", left, Vw, tw)]
    main_ = dict(var[0])
    main_.update({"false_hide_all": nfh, "false_hide_in30": int(inw.sum()), "false_hide_after30": int((~inw).sum()),
                  "delay_mean_day_all": float(delay.mean()), "delay_mean_day_in30": float(dw.mean()),
                  "clipped_by_day30": int((dw > left).sum()),
                  "hours_sum_without_clip": float(dw.sum() * 24),
                  "share_of_never_restore_pct": var[0]["hours_sum"] / var[4]["hours_sum"] * 100})
    out["main"] = main_
    out["robust"] = var
    # 見られなかった数の、右に長い形と一定1日の比べ（見られ方の形から：隠していた d 日に失う割合は e^(−t)×(1−e^(−d)) に比例）
    out["views_lost_compare"] = {
        "formula_mean_1_minus_exp_d_exp1": 0.5, "formula_1_minus_exp_1": float(1 - np.exp(-1.0)),
        "formula_ratio": float(0.5 / (1 - np.exp(-1.0))),
        "counted_mean_1_minus_exp_d_exp1": float((1 - np.exp(-np.minimum(dw, left))).mean()),
        "counted_mean_1_minus_exp_d_const1": float((1 - np.exp(-np.minimum(1.0, left))).mean()),
        "counted_ratio_views_lost": var[0]["views_lost_sum"] / var[1]["views_lost_sum"]}

    # 暦の隠した日ごとの合計時間（主な値）
    dur = np.minimum(dw, left) * 24
    day = np.floor(cal[inw]).astype(int)
    by_day = [{"day": d + 1, "posts": int((day == d).sum()), "hours_sum": float(dur[day == d].sum()),
               "hours_mean": float(dur[day == d].mean()) if (day == d).any() else 0.0} for d in range(DAYS)]
    out["by_hide_day"] = by_day

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rs):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rs[0].keys()); f.write(",".join(ks) + "\n")
            for x in rs:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", var)
    wcsv(RES / "by_hide_day.csv", by_day)
    idx = np.flatnonzero(m)[inw]
    wcsv(DATA / "posts_hidden_hours.csv",
         [{"post": int(i) + 1, "V": int(v), "hide_cal_day": float(c), "delay_day": float(d), "hidden_hours": float(h)}
          for i, v, c, d, h in zip(idx, Vw, cal[inw], dw, dur)])

    # ---- 図1：1件ごとの隠していた時間 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(dur, bins=np.arange(0, dur.max() + 6, 6), color=BLUE, alpha=0.9)
    ax.axvline(main_["hours_mean"], color=ORANGE, lw=1.3)
    ax.axvline(main_["hours_median"], color=INK, lw=1, ls="--")
    yt = ax.get_ylim()[1]
    ax.text(main_["hours_mean"] + 2, yt * 0.9, f"平均 {round_half_up(main_['hours_mean'], 3):.3f}時間", color=ORANGE, fontsize=9)
    ax.text(main_["hours_median"] - 2, yt * 0.78, f"中央値 {round_half_up(main_['hours_median'], 3):.3f}時間",
            ha="right", fontsize=9)
    ax.set_xlabel("誤って隠されていた時間（時間。6時間ごと）"); ax.set_ylabel("投稿の数")
    ax.set_title(f"戻すまで平均1日の置き方で、誤って隠した{main_['posts']:,}件の隠されていた時間", fontsize=11.5)
    save(fig, f"a{NO}_hours_hist.png", SRC + "。線3件、暦の30日の中で隠した投稿")

    # ---- 図2：置き方ごとの合計時間 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    lab = ["平均0.5日", "平均1日\n（主な値）", "一定1日", "平均2日", "戻さない"]
    order = [2, 0, 1, 3, 4]
    vals = [var[i]["hours_sum"] for i in order]
    cols = [BLUE, ORANGE, BLUE, BLUE, GRAY]
    ax.bar(range(5), [v / 10_000 for v in vals], color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, (v + max(vals) * 0.015) / 10_000, f"{round_half_up(v, 1):,.1f}時間", ha="center", fontsize=9)
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylim(0, max(vals) * 1.12 / 10_000)
    ax.set_ylabel("誤って隠されていた時間の合計（万時間）")
    ax.set_title("戻すまでの時間の置き方ごとの、30日の合計", fontsize=12)
    save(fig, f"a{NO}_hours_by_variant.png", SRC + f"。暦の30日の中で隠した{main_['posts']:,}件")

    # ---- 図3：暦の隠した日ごとの合計 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    ax.bar([r["day"] for r in by_day], [r["hours_sum"] for r in by_day], color=BLUE, width=0.75)
    ax.set_xlabel("暦の隠した日（1日目＝0〜1日）"); ax.set_ylabel("誤って隠されていた時間の合計（時間）")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("隠した日ごとの合計：30日目は30日の終わりで切れるので短い", fontsize=12)
    save(fig, f"a{NO}_hours_by_day.png", SRC + "。戻すまで平均1日の置き方")
    print(json.dumps({"main": main_, "robust": var, "day30": by_day[-3:]}, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
