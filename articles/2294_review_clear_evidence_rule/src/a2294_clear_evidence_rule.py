"""2294 「映像ではっきりしない限り元のまま」とする決まりでは、際どい場面の誤りの何%が見直しても残るのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン＝90,000試合）で、既定の決まり（見直す人が「誤り」と読めば覆す）と、
はっきりの決まり（見直す人が「誤り」と読み、かつ映像の見え方 v≥0.5 のときだけ覆す）を比べる。
際どい場面＝c≥0.75。数える量：際どい場面で、見直しを求めた誤りのうち覆らなかった割合。
どちらの決まりでも回数は当たっても外れても1減るので、求める場面は2つの決まりで同じ（作りどおり）。
確かめ：はっきりの線 v≥0.3・0.7、際どさの区切り c≥0.5・0.9、場の種 229401〜229405（200シーズンずつ）。
この場面は場面の乱数を使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (iter_field, review, field_check, FIELD_EXPECTED, REV_K, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2294
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画125の共通の場（場の種2289、1,000シーズン）"
RULES = {"default": dict(), "clear0.3": dict(clear_rule=True, clear_v=0.3),
         "clear0.5": dict(clear_rule=True, clear_v=0.5), "clear0.7": dict(clear_rule=True, clear_v=0.7)}
C_CUTS = (0.5, 0.75, 0.9)
C_BINS = (0.0, 0.25, 0.5, 0.75, 1.0)


def new_acc():
    return dict(games=0, err=0, chal=0, over=0, fixed=0, bad=0, chal_wrong=0,
                cut={c: dict(n=0, kept=0, misread=0, unclear=0, c_sum=0.0) for c in C_CUTS},
                bins={i: dict(n=0, kept=0, c_sum=0.0) for i in range(len(C_BINS) - 1)})


def add(acc, F, R, kw):
    W = F["wrong"]
    acc["games"] += W.shape[0]; acc["err"] += int(W.sum()); acc["chal"] += int(R["chal"].sum())
    acc["over"] += int(R["over"].sum()); acc["fixed"] += int((R["over"] & W).sum())
    acc["bad"] += int((R["over"] & ~W).sum()); acc["chal_wrong"] += int((R["chal"] & W).sum())
    cw = R["chal"] & W
    misread = F["rev_err"][..., 0]                       # 見直す人（1人）が本当の判定を逆に読んだ
    unclear = (~misread) & (F["v"] < kw.get("clear_v", 0.0)) if kw.get("clear_rule") else np.zeros_like(W)
    for c0 in C_CUTS:
        m = cw & (F["c"] >= c0)
        a = acc["cut"][c0]
        a["n"] += int(m.sum()); a["kept"] += int((m & ~R["over"]).sum())
        a["misread"] += int((m & ~R["over"] & misread).sum()); a["unclear"] += int((m & ~R["over"] & unclear).sum())
        a["c_sum"] += float(F["c"][m].sum())
    for i in range(len(C_BINS) - 1):
        lo, hi = C_BINS[i], C_BINS[i + 1]
        m = cw & (F["c"] >= lo) & ((F["c"] < hi) if hi < 1.0 else True)
        b = acc["bins"][i]
        b["n"] += int(m.sum()); b["kept"] += int((m & ~R["over"]).sum()); b["c_sum"] += float(F["c"][m].sum())


def formula_kept(c_mean, kw):
    """求めた誤りが覆らない割合（式）。v は0〜1の一様で、求めるかどうかと関係しない。
    既定：読み違い 0.3c(1−v) の平均＝0.15c。はっきりの決まり（線 b）：1−(1−b)(1−0.15c(1−b))"""
    if not kw.get("clear_rule"):
        return REV_K * c_mean * 0.5
    b = kw["clear_v"]
    return 1.0 - (1.0 - b) * (1.0 - REV_K * c_mean * (1.0 - b) / 2.0)


def finish(acc, kw):
    n = acc["games"]
    d = dict(games=n, err=acc["err"], chal=acc["chal"], over=acc["over"], fixed=acc["fixed"], bad=acc["bad"],
             chal_wrong=acc["chal_wrong"], mean_err=acc["err"] / n, mean_chal=acc["chal"] / n,
             mean_fixed=acc["fixed"] / n, mean_bad=acc["bad"] / n, mean_chal_wrong=acc["chal_wrong"] / n,
             over_rate=acc["over"] / acc["chal"], fixed_share_of_chal_wrong=acc["fixed"] / acc["chal_wrong"],
             correct_of_over=acc["fixed"] / acc["over"])
    d["close"] = {}
    for c0, a in acc["cut"].items():
        cm = a["c_sum"] / a["n"]
        d["close"][f"c>={c0}"] = dict(n=a["n"], kept=a["kept"], kept_rate=a["kept"] / a["n"],
                                      kept_misread_rate=a["misread"] / a["n"], kept_unclear_rate=a["unclear"] / a["n"],
                                      mean_c=cm, formula_kept_rate=formula_kept(cm, kw), per_game_n=a["n"] / n)
    d["bins"] = []
    for i, b in acc["bins"].items():
        cm = b["c_sum"] / b["n"]
        d["bins"].append(dict(c_lo=C_BINS[i], c_hi=C_BINS[i + 1], n=b["n"], kept=b["kept"], kept_rate=b["kept"] / b["n"],
                              mean_c=cm, formula_kept_rate=formula_kept(cm, kw)))
    return d


def run(seed, seasons, rules):
    acc = {k: new_acc() for k in rules}
    same_chal = True
    for F in iter_field(seed=seed, seasons=seasons):
        base = None
        for k, kw in rules.items():
            R = review(F, **kw)
            if base is None:
                base = R["chal"]
            else:
                same_chal = same_chal and bool(np.array_equal(base, R["chal"]))
            add(acc[k], F, R, kw)
        del F
    return {k: finish(acc[k], rules[k]) for k in rules}, same_chal


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    res, same = run(2289, 1000, RULES)
    d, c5 = res["default"], res["clear0.5"]
    out["main"] = {
        "unit": "際どい場面＝c≥0.75。残る割合＝求めた誤り（際どい場面）のうち覆らなかった数÷求めた誤り（際どい場面）の数。"
                "回数は1試合あたり（両チーム合わせて）",
        "chal_same_in_all_rules": same,
        "kept_rate_close_default": d["close"]["c>=0.75"]["kept_rate"],
        "kept_rate_close_clear0.5": c5["close"]["c>=0.75"]["kept_rate"],
        "rules": res,
    }
    seeds = []
    srules = {"default": RULES["default"], "clear0.5": RULES["clear0.5"]}
    for k in range(1, 6):
        sd = NO * 100 + k
        r, _ = run(sd, 200, srules)
        seeds.append({"seed": sd, "seasons": 200,
                      "kept_rate_close_default": r["default"]["close"]["c>=0.75"]["kept_rate"],
                      "kept_rate_close_clear0.5": r["clear0.5"]["close"]["c>=0.75"]["kept_rate"],
                      "mean_fixed_default": r["default"]["mean_fixed"], "mean_fixed_clear0.5": r["clear0.5"]["mean_fixed"],
                      "mean_bad_default": r["default"]["mean_bad"], "mean_bad_clear0.5": r["clear0.5"]["mean_bad"]})
    out["robust_seeds"] = seeds

    # ---- csv ----
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rule", "c_cut", "n_chal_wrong", "kept_rate", "kept_misread_rate", "kept_unclear_rate", "formula_kept_rate",
                    "mean_fixed", "mean_bad", "over_rate"])
        for k, r in res.items():
            for c0 in C_CUTS:
                x = r["close"][f"c>={c0}"]
                w.writerow([k, c0, x["n"], x["kept_rate"], x["kept_misread_rate"], x["kept_unclear_rate"],
                            x["formula_kept_rate"], r["mean_fixed"], r["mean_bad"], r["over_rate"]])
        for s in seeds:
            w.writerow([f"seed{s['seed']}_default", 0.75, "", s["kept_rate_close_default"], "", "", "",
                        s["mean_fixed_default"], s["mean_bad_default"], ""])
            w.writerow([f"seed{s['seed']}_clear0.5", 0.75, "", s["kept_rate_close_clear0.5"], "", "", "",
                        s["mean_fixed_clear0.5"], s["mean_bad_clear0.5"], ""])
    with open(DATA / "kept_by_c_bin.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["rule", "c_lo", "c_hi", "n_chal_wrong", "kept_rate", "mean_c", "formula_kept_rate"])
        for k, r in res.items():
            for b in r["bins"]:
                w.writerow([k, b["c_lo"], b["c_hi"], b["n"], b["kept_rate"], b["mean_c"], b["formula_kept_rate"]])

    # ---- 図1：際どい場面で残る割合（内わけ） ----
    labels = ["既定\n（読めば覆す）", "はっきりの線\nv≥0.3", "はっきりの線\nv≥0.5", "はっきりの線\nv≥0.7"]
    keys = ["default", "clear0.3", "clear0.5", "clear0.7"]
    x = np.arange(4)
    mis = np.array([100 * res[k]["close"]["c>=0.75"]["kept_misread_rate"] for k in keys])
    unc = np.array([100 * res[k]["close"]["c>=0.75"]["kept_unclear_rate"] for k in keys])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(x, mis, color=ORANGE, width=0.6, label="見直す人が読み違えた")
    ax.bar(x, unc, bottom=mis, color=BLUE, width=0.6, label="「誤り」と読んだが映像がはっきりしない")
    for i in range(4):
        ax.text(x[i], mis[i] + unc[i] + 1.5, f"{mis[i] + unc[i]:.2f}%", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x, labels); ax.set_ylim(0, 100)
    ax.set_ylabel("求めた誤りのうち覆らなかった割合（%）")
    ax.set_title("際どい場面（c≥0.75）で、求めても残る誤り")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    save(fig, f"a{NO}_kept_close_by_rule.png", SRC)

    # ---- 図2：際どさの区切りごとに残る割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    mids = [(b["c_lo"] + b["c_hi"]) / 2 for b in d["bins"]]
    for k, lab, col in (("default", "既定", ORANGE), ("clear0.5", "はっきりの決まり（v≥0.5）", BLUE)):
        ax.plot(mids, [100 * b["kept_rate"] for b in res[k]["bins"]], "o-", color=col, label=f"{lab}（数えた値）")
        ax.plot(mids, [100 * b["formula_kept_rate"] for b in res[k]["bins"]], "x:", color=GRAY)
    ax.plot([], [], "x:", color=GRAY, label="式（v は一様、読み違い0.3c(1−v)）")
    ax.set_xticks(mids, ["0〜0.25", "0.25〜0.5", "0.5〜0.75", "0.75〜1"])
    ax.set_xlabel("際どさ c の区切り"); ax.set_ylabel("求めた誤りのうち覆らなかった割合（%）")
    ax.set_ylim(0, 100); ax.set_title("際どいほど残るが、はっきりの決まりでは約半分が残る")
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 0.2))
    fig.tight_layout()
    save(fig, f"a{NO}_kept_by_c_bin.png", SRC)

    # ---- 図3：全体の直った誤りと正しい判定を覆した数 ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    short = ["既定", "v≥0.3", "v≥0.5", "v≥0.7"]
    fx = [res[k]["mean_fixed"] for k in keys]; bd = [res[k]["mean_bad"] for k in keys]
    ax[0].bar(x, fx, color=[ORANGE, LIGHT, BLUE, LIGHT], width=0.6)
    for i in range(4):
        ax[0].text(x[i], fx[i] + 0.04, f"{fx[i]:.4f}", ha="center", fontsize=9)
    ax[0].set_xticks(x, short); ax[0].set_ylabel("1試合あたりの回数"); ax[0].set_title("正しく直った誤り")
    ax[0].set_ylim(0, 2.5)
    ax[1].bar(x, bd, color=[ORANGE, LIGHT, BLUE, LIGHT], width=0.6)
    for i in range(4):
        ax[1].text(x[i], bd[i] + 0.002, f"{bd[i]:.4f}", ha="center", fontsize=9)
    ax[1].set_xticks(x, short); ax[1].set_ylabel("1試合あたりの回数"); ax[1].set_title("正しい判定を覆した数")
    ax[1].set_ylim(0, 0.105)
    for a in ax:
        a.set_xlabel("決まり（v は覆すのに要る映像の見え方の線）")
    fig.tight_layout()
    save(fig, f"a{NO}_fixed_and_bad.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(out["main"]["kept_rate_close_default"], out["main"]["kept_rate_close_clear0.5"], same)
    print(f"{time.time() - t0:.1f}秒")


if __name__ == "__main__":
    main()
