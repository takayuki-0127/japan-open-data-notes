"""2289 1試合に2回まで見直しを求められるとき、120回の判定のうち審判の誤り約4.8回のうち、何回が正しく直るのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン＝90,000試合）に既定の見直しの決まり
（1試合1チーム2回まで、q≥0.5 なら求める、当たっても外れても回数は1減る、見直す人1人）を当て、
1試合あたり（両チーム合わせて）の審判の誤りの数と正しく直った誤りの数を数える。
直らなかった誤りを「q＜0.5で求めなかった」「q≥0.5だが回数が残っていなかった」「求めたが見直す人が読み違えた」に分ける。
確かめ：回数1回・3回、q の線0.3〜0.8、場の種228901〜228905（各200シーズン）。
場面の乱数は使わない（場面の種2289は場そのものの種と同じ。場に決まりを当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, review, field_check, FIELD_EXPECTED, ERR_K, N_SCENES, LATE_T,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2289
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。架空の球技のリーグ、共通の場の乱数 seed 2289、1,000シーズン＝90,000試合）"
KEYS = ["games", "err", "fixed", "no_ask", "no_left", "misread", "bad", "chal", "over", "chal_wrong",
        "err_late", "fixed_late", "no_ask_late", "no_left_late", "misread_late"]


def tally(F, R, thr, acc):
    W, ch, ov = F["wrong"], R["chal"], R["over"]
    q_ok = F["q"] >= thr
    parts = {"err": W, "fixed": ov & W, "no_ask": W & ~q_ok, "no_left": W & q_ok & ~ch,
             "misread": W & ch & ~ov, "bad": ov & ~W, "chal": ch, "over": ov, "chal_wrong": ch & W}
    acc["games"] += W.shape[0]
    for k, m in parts.items():
        acc[k] += int(m.sum())
    for k in ["err", "fixed", "no_ask", "no_left", "misread"]:
        acc[k + "_late"] += int((parts[k] & F["late"]).sum())


def per_game(acc):
    n = acc["games"]
    out = {k: acc[k] / n for k in KEYS if k != "games"}
    out["games"] = n
    out["fixed_share_of_err"] = acc["fixed"] / acc["err"]
    out["over_rate"] = acc["over"] / acc["chal"]
    out["sum_check"] = (acc["fixed"] + acc["no_ask"] + acc["no_left"] + acc["misread"]) == acc["err"]
    return out


def new_acc():
    return {k: 0 for k in KEYS}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    thrs = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    variants = {"limit2": dict(limit=2), "limit1": dict(limit=1), "limit3": dict(limit=3)}
    for th in thrs:
        if th != 0.5:
            variants[f"thr{th}"] = dict(threshold=th)
    accs = {k: new_acc() for k in variants}
    # 1試合ごとの誤りの数・直った数の分布（既定）
    max_n = 30
    hist_err = np.zeros(max_n + 1, np.int64); hist_fixed = np.zeros(max_n + 1, np.int64)
    # 時刻の区切り（0.1刻み）ごとの誤り・直った・回数切れ（既定）
    tb = np.linspace(0, 1, 11)
    by_t = {k: np.zeros(10, np.int64) for k in ["err", "fixed", "no_ask", "no_left", "misread"]}
    # チームごとの残りの回数（既定、試合の終わり）
    left_hist = np.zeros(3, np.int64)
    for F in iter_field():
        for name, kw in variants.items():
            R = review(F, **kw)
            tally(F, R, kw.get("threshold", 0.5), accs[name])
            if name == "limit2":
                W, ch, ov = F["wrong"], R["chal"], R["over"]
                q_ok = F["q"] >= 0.5
                ne = W.sum(axis=1); nf = (ov & W).sum(axis=1)
                hist_err += np.bincount(np.minimum(ne, max_n), minlength=max_n + 1)
                hist_fixed += np.bincount(np.minimum(nf, max_n), minlength=max_n + 1)
                ti = np.minimum((F["t"] * 10).astype(int), 9)
                for k, m in {"err": W, "fixed": ov & W, "no_ask": W & ~q_ok, "no_left": W & q_ok & ~ch,
                             "misread": W & ch & ~ov}.items():
                    by_t[k] += np.bincount(ti[m], minlength=10)
                left_hist += np.bincount(R["left_home"], minlength=3) + np.bincount(R["left_away"], minlength=3)
        print("chunk", int(F["season"][0]), round(time.time() - t0, 1))

    res = {k: per_game(a) for k, a in accs.items()}
    base = res["limit2"]
    # 式：誤りの数の期待値＝120×0.16×E[c³]＝120×0.16÷4
    formula_err = N_SCENES * ERR_K / 4
    out["main"] = {
        "unit": "1試合あたり（両チーム合わせて）。割合は数の合計÷数の合計",
        "rule": "2回まで・q≥0.5・当たっても減る・見直す人1人",
        "formula_err_per_game": formula_err,
        **base,
        "not_fixed": base["err"] - base["fixed"],
        "breakdown_share_of_err": {k: base[k] / base["err"] for k in ["fixed", "no_ask", "no_left", "misread"]},
        "late_share": {k: accs["limit2"][k + "_late"] / accs["limit2"][k] for k in ["err", "fixed", "no_ask", "no_left", "misread"]},
        "team_game_left_at_end": {str(i): int(left_hist[i]) for i in range(3)},
        "team_game_left_at_end_share": {str(i): float(left_hist[i] / left_hist.sum()) for i in range(3)},
    }
    out["by_time_tenth"] = [{"t_from": round(tb[i], 1), "t_to": round(tb[i + 1], 1),
                             **{k + "_per_game": float(by_t[k][i] / accs["limit2"]["games"]) for k in by_t},
                             **{k + "_share_of_err": float(by_t[k][i] / by_t["err"][i]) for k in ["fixed", "no_left"]}}
                            for i in range(10)]
    out["limits"] = {k: res[k] for k in ["limit1", "limit2", "limit3"]}
    out["thresholds"] = {str(th): res["limit2" if th == 0.5 else f"thr{th}"] for th in thrs}
    fixed_by_thr = {th: out["thresholds"][str(th)]["fixed"] for th in thrs}
    out["threshold_max_fixed_at"] = max(fixed_by_thr, key=fixed_by_thr.get)
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：場の種 228901〜228905（各200シーズン） ----
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        a = new_acc()
        for F in iter_field(seed=sd, seasons=200):
            tally(F, review(F), 0.5, a)
        r = per_game(a); r["seed"] = sd; r["seasons"] = 200
        seeds.append(r)
        print("seed", sd, round(time.time() - t0, 1))
    out["seeds"] = seeds
    out["seeds_fixed_range"] = [min(s["fixed"] for s in seeds), max(s["fixed"] for s in seeds)]
    out["seeds_err_range"] = [min(s["err"] for s in seeds), max(s["err"] for s in seeds)]
    out["seeds_share_range"] = [min(s["fixed_share_of_err"] for s in seeds), max(s["fixed_share_of_err"] for s in seeds)]

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    cols = ["err", "fixed", "no_ask", "no_left", "misread", "bad", "chal", "over", "fixed_share_of_err", "over_rate"]

    def wcsv(path, rows, keys):
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    rows = []
    for name in ["limit1", "limit2", "limit3"]:
        rows.append({"variant": name, **{k: res[name][k] for k in cols}})
    for th in thrs:
        rows.append({"variant": f"threshold_{th}", **{k: out["thresholds"][str(th)][k] for k in cols}})
    for s in seeds:
        rows.append({"variant": f"seed_{s['seed']}_200seasons", **{k: s[k] for k in cols}})
    wcsv(RES / "robust.csv", rows, ["variant"] + cols)
    with open(DATA / "by_time_tenth.csv", "w", encoding="utf-8") as f:
        f.write("t_from,t_to,err,fixed,no_ask,no_left,misread\n")
        for i in range(10):
            f.write(f"{tb[i]:.1f},{tb[i + 1]:.1f}," + ",".join(str(int(by_t[k][i])) for k in ["err", "fixed", "no_ask", "no_left", "misread"]) + "\n")
    with open(DATA / "per_game_counts.csv", "w", encoding="utf-8") as f:
        f.write("count,games_err,games_fixed\n")
        for i in range(max_n + 1):
            f.write(f"{i},{int(hist_err[i])},{int(hist_fixed[i])}\n")

    # ---- 図1：誤り4.8回の内わけ ----
    fig, ax = plt.subplots(figsize=(9, 3.4))
    parts = [("正しく直った", base["fixed"], BLUE), ("q＜0.5で求めなかった", base["no_ask"], LIGHT),
             ("回数が残っていなかった", base["no_left"], ORANGE), ("見直す人が読み違えた", base["misread"], GRAY)]
    left = 0.0
    for lab, v, col in parts:
        ax.barh([0], [v], left=left, color=col, height=0.5)
        if v >= 0.45:
            ax.text(left + v / 2, 0, f"{v:.4f}回", ha="center", va="center", fontsize=9,
                    color="white" if col in (BLUE, ORANGE) else INK)
        else:
            ax.text(left + v / 2, 0.3, f"{v:.4f}回", ha="center", va="bottom", fontsize=9)
        left += v
    ax.barh([1], [base["bad"]], color=GREEN, height=0.5)
    ax.text(base["bad"] + 0.05, 1, f"正しい判定を覆した {base['bad']:.4f}回", va="center", fontsize=9)
    ax.set_yticks([0, 1]); ax.set_yticklabels([f"審判の誤り\n{base['err']:.4f}回", "正しい判定"])
    ax.set_ylim(-0.45, 1.75)
    ax.set_xlim(0, 5.3); ax.set_xlabel("1試合あたりの回数（両チーム合わせて）")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts], [p[0] for p in parts],
              loc="upper right", ncol=2, fontsize=9, frameon=False)
    ax.set_title("2回まで見直せるとき、審判の誤りのうち正しく直るのは何回か（90,000試合の平均）")
    save(fig, f"a{NO}_breakdown.png", SRC)

    # ---- 図2：試合の時刻ごとの内わけ ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(10); bottom = np.zeros(10)
    g = accs["limit2"]["games"]
    for lab, k, col in [("正しく直った", "fixed", BLUE), ("q＜0.5で求めなかった", "no_ask", LIGHT),
                        ("回数が残っていなかった", "no_left", ORANGE), ("見直す人が読み違えた", "misread", GRAY)]:
        v = by_t[k] / g
        ax.bar(x, v, bottom=bottom, color=col, width=0.75, label=lab)
        bottom += v
    ax.set_xticks(x); ax.set_xticklabels([f"{tb[i]:.1f}〜" for i in range(10)], fontsize=9)
    ax.set_xlabel("判定の時刻（試合の時間の割合）"); ax.set_ylabel("1試合あたりの誤りの数")
    ax.set_ylim(0, bottom.max() * 1.3)
    ax.legend(fontsize=9, ncol=2, frameon=False, loc="upper left")
    ax.set_title("試合の後ろほど、回数が残っておらず直らない誤りが増える")
    save(fig, f"a{NO}_by_time.png", SRC)

    # ---- 図3：回数と q の線を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    lv = [res["limit1"]["fixed"], res["limit2"]["fixed"], res["limit3"]["fixed"]]
    ax.bar([0, 1, 2], lv, color=[LIGHT, BLUE, LIGHT], width=0.55)
    for i, v in enumerate(lv):
        ax.text(i, v + 0.05, f"{v:.4f}回", ha="center", fontsize=9)
    ax.axhline(base["err"], color=GRAY, ls="--", lw=1)
    ax.text(2.3, base["err"] - 0.25, f"誤り {base['err']:.4f}回", ha="right", fontsize=9, color=GRAY)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1回まで", "2回まで\n（既定）", "3回まで"])
    ax.set_ylim(0, 5.3); ax.set_ylabel("1試合あたりの正しく直った誤り"); ax.set_title("回数の上限を変える", fontsize=12)
    ax = axes[1]
    fv = [out["thresholds"][str(th)]["fixed"] for th in thrs]
    ax.plot(thrs, fv, "o-", color=BLUE)
    for th, v in zip(thrs, fv):
        ax.text(th, v + 0.09, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(thrs); ax.set_xlabel("求める q の線（q がこの値以上なら求める）")
    ax.set_ylim(0, 2.6); ax.set_ylabel("1試合あたりの正しく直った誤り"); ax.set_title("q の線を変える（2回まで）", fontsize=12)
    save(fig, f"a{NO}_limits_thresholds.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
