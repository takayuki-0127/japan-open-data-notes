"""2296 見直しの回数を2回から3回に増やすと、直る判定は何回増え、3回目の1回で直る数は1回目の何割なのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン＝90,000試合）で、1試合1チームの上限を2回（既定）と3回で比べる。
各チームが試合の中で何回目に求めたかを時刻の順に数え、1回目・2回目・3回目で直った誤り（覆った×誤り）を分ける。
既定では当たっても外れても回数が1減るので、1回目・2回目に求める場面は上限2回と3回で同じになる（作りどおり）。
確かめ：q の線0.7、当たれば回数が残る決まりとの組み合わせ、4回まで、場の種 229601〜229605（200シーズンずつ）。
この場面は場面の乱数を使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (iter_field, review, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2296
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画125の共通の場（場の種2289、1,000シーズン）"
MAXK = 4
RULES = {
    "lim1": dict(limit=1), "lim2": dict(limit=2), "lim3": dict(limit=3), "lim4": dict(limit=4),
    "th0.7_lim2": dict(limit=2, threshold=0.7), "th0.7_lim3": dict(limit=3, threshold=0.7),
    "keep_lim2": dict(limit=2, keep_on_success=True), "keep_lim3": dict(limit=3, keep_on_success=True),
}


def order_of(F, chal):
    """求めた場面ごとに、そのチームの試合の中で何回目か（1始まり、求めていない場面は0）"""
    ah = F["against_is_home"]
    ch, ca = chal & ah, chal & ~ah
    oh, oa = np.cumsum(ch, axis=1), np.cumsum(ca, axis=1)
    return np.where(ch, oh, 0) + np.where(ca, oa, 0)


def new_acc():
    z = lambda: np.zeros(MAXK + 2, dtype=np.int64)   # 添字 k＝k回目（k≥5 はまとめて最後）
    return dict(games=0, err=0, chal=0, over=0, fixed=0, bad=0, k_chal=z(), k_fixed=z(), k_bad=z(), k_tsum=np.zeros(MAXK + 2),
                k_wrong=z())


def add(acc, F, R):
    W = F["wrong"]; o = np.minimum(order_of(F, R["chal"]), MAXK + 1)
    acc["games"] += W.shape[0]; acc["err"] += int(W.sum()); acc["chal"] += int(R["chal"].sum())
    acc["over"] += int(R["over"].sum()); acc["fixed"] += int((R["over"] & W).sum()); acc["bad"] += int((R["over"] & ~W).sum())
    acc["k_chal"] += np.bincount(o[R["chal"]], minlength=MAXK + 2)
    acc["k_fixed"] += np.bincount(o[R["over"] & W], minlength=MAXK + 2)
    acc["k_bad"] += np.bincount(o[R["over"] & ~W], minlength=MAXK + 2)
    acc["k_wrong"] += np.bincount(o[R["chal"] & W], minlength=MAXK + 2)
    acc["k_tsum"] += np.bincount(o[R["chal"]], weights=F["t"][R["chal"]], minlength=MAXK + 2)


def finish(acc):
    n = acc["games"]
    d = dict(games=n, mean_err=acc["err"] / n, mean_chal=acc["chal"] / n, mean_over=acc["over"] / n,
             mean_fixed=acc["fixed"] / n, mean_bad=acc["bad"] / n, over_rate=acc["over"] / acc["chal"])
    d["by_order"] = []
    for k in range(1, MAXK + 1):
        c = int(acc["k_chal"][k])
        d["by_order"].append(dict(order=k, chal_per_game=c / n, fixed_per_game=acc["k_fixed"][k] / n,
                                  bad_per_game=acc["k_bad"][k] / n,
                                  fixed_per_chal=(acc["k_fixed"][k] / c) if c else None,
                                  wrong_per_chal=(acc["k_wrong"][k] / c) if c else None,
                                  mean_t=(acc["k_tsum"][k] / c) if c else None))
    return d


def run(seed, seasons, rules):
    acc = {k: new_acc() for k in rules}
    same12 = True
    for F in iter_field(seed=seed, seasons=seasons):
        orders = {}
        for k, kw in rules.items():
            R = review(F, **kw)
            add(acc[k], F, R)
            if k in ("lim2", "lim3"):
                o = order_of(F, R["chal"]); orders[k] = (np.where(o <= 2, o, 0), R["over"] & (o <= 2) & (o > 0))
        if "lim2" in orders and "lim3" in orders:
            same12 = same12 and bool(np.array_equal(orders["lim2"][0], orders["lim3"][0])
                                     and np.array_equal(orders["lim2"][1], orders["lim3"][1]))
        del F
    return {k: finish(acc[k]) for k in rules}, same12


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    res, same12 = run(2289, 1000, RULES)
    l2, l3 = res["lim2"], res["lim3"]
    f3 = l3["by_order"]
    out["main"] = {
        "unit": "1試合あたり（両チーム合わせて）。k回目＝そのチームがその試合で k 回目に求めた見直し",
        "first_two_identical_lim2_lim3": same12,
        "lim2": l2, "lim3": l3,
        "gain_fixed_lim3_minus_lim2": l3["mean_fixed"] - l2["mean_fixed"],
        "gain_chal_lim3_minus_lim2": l3["mean_chal"] - l2["mean_chal"],
        "gain_bad_lim3_minus_lim2": l3["mean_bad"] - l2["mean_bad"],
        "ratio_third_over_first_fixed": f3[2]["fixed_per_game"] / f3[0]["fixed_per_game"],
        "ratio_second_over_first_fixed": f3[1]["fixed_per_game"] / f3[0]["fixed_per_game"],
        "lim1_mean_fixed": res["lim1"]["mean_fixed"],
    }
    rob = {}
    for a, b, name in (("lim2", "lim3", "default"), ("th0.7_lim2", "th0.7_lim3", "threshold0.7"),
                       ("keep_lim2", "keep_lim3", "keep_on_success"), ("lim3", "lim4", "lim3_to_lim4")):
        A, B = res[a], res[b]
        rob[name] = dict(from_rule=a, to_rule=b, fixed_from=A["mean_fixed"], fixed_to=B["mean_fixed"],
                         gain_fixed=B["mean_fixed"] - A["mean_fixed"], chal_from=A["mean_chal"], chal_to=B["mean_chal"],
                         bad_from=A["mean_bad"], bad_to=B["mean_bad"],
                         first_fixed_to=B["by_order"][0]["fixed_per_game"],
                         last_fixed_to=B["by_order"][int(RULES[b]["limit"]) - 1]["fixed_per_game"])
    rob["lim4_by_order"] = res["lim4"]["by_order"]
    out["robust"] = rob
    out["rules"] = {k: v for k, v in res.items() if k not in ("lim2", "lim3")}
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        r, s12 = run(sd, 200, {"lim2": RULES["lim2"], "lim3": RULES["lim3"]})
        seeds.append({"seed": sd, "seasons": 200, "fixed_lim2": r["lim2"]["mean_fixed"], "fixed_lim3": r["lim3"]["mean_fixed"],
                      "gain_fixed": r["lim3"]["mean_fixed"] - r["lim2"]["mean_fixed"],
                      "ratio_third_over_first": r["lim3"]["by_order"][2]["fixed_per_game"] / r["lim3"]["by_order"][0]["fixed_per_game"],
                      "first_two_identical": s12})
    out["robust_seeds"] = seeds

    # ---- csv ----
    with open(DATA / "by_order.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rule", "order", "chal_per_game", "fixed_per_game", "bad_per_game", "fixed_per_chal", "wrong_per_chal", "mean_t"])
        for k, r in res.items():
            for b in r["by_order"]:
                if b["chal_per_game"] > 0:
                    w.writerow([k, b["order"], b["chal_per_game"], b["fixed_per_game"], b["bad_per_game"],
                                b["fixed_per_chal"], b["wrong_per_chal"], b["mean_t"]])
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "fixed_from", "fixed_to", "gain_fixed", "chal_from", "chal_to", "bad_from", "bad_to"])
        for name in ("default", "threshold0.7", "keep_on_success", "lim3_to_lim4"):
            x = rob[name]
            w.writerow([name, x["fixed_from"], x["fixed_to"], x["gain_fixed"], x["chal_from"], x["chal_to"], x["bad_from"], x["bad_to"]])
        for s in seeds:
            w.writerow([f"seed{s['seed']}", s["fixed_lim2"], s["fixed_lim3"], s["gain_fixed"], "", "", "", ""])

    # ---- 図1：何回目で直ったか ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    cols = [ORANGE, BLUE, GREEN]
    for j, (k, lab) in enumerate((("lim2", "上限2回（既定）"), ("lim3", "上限3回"))):
        bottom = 0.0
        for i in range(int(RULES[k]["limit"])):
            v = res[k]["by_order"][i]["fixed_per_game"]
            ax.barh(j, v, left=bottom, color=cols[i], height=0.55, label=f"{i + 1}回目" if j == 1 else None)
            ax.text(bottom + v / 2, j, f"{v:.4f}", ha="center", va="center", color="white", fontsize=10)
            bottom += v
        ax.text(bottom + 0.04, j, f"計 {bottom:.4f}回", va="center", fontsize=10, color=INK)
    ax.set_yticks([0, 1], ["上限2回（既定）", "上限3回"]); ax.set_xlim(0, 3.3)
    ax.set_xlabel("1試合あたり（両チーム合わせて）の正しく直った誤り（回）")
    ax.set_title("3回目で足された分は1回目の0.6倍あまり")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.invert_yaxis()
    fig.tight_layout()
    save(fig, f"a{NO}_fixed_by_order.png", SRC)

    # ---- 図2：k回目の見直しの数と、1回あたりの直る割合・時刻 ----
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
    ks = [1, 2, 3]; bo = l3["by_order"][:3]
    ax[0].bar(ks, [b["chal_per_game"] for b in bo], color=GRAY, width=0.6)
    ax[0].set_title("求めた数"); ax[0].set_ylabel("1試合あたり（両チーム合わせて）")
    ax[1].bar(ks, [100 * b["fixed_per_chal"] for b in bo], color=ORANGE, width=0.6)
    ax[1].set_title("1回あたり正しく直った割合"); ax[1].set_ylabel("%"); ax[1].set_ylim(0, 100)
    ax[2].bar(ks, [b["mean_t"] for b in bo], color=BLUE, width=0.6)
    ax[2].set_title("求めた時刻の平均"); ax[2].set_ylabel("試合の時間の割合 t"); ax[2].set_ylim(0, 1)
    for a, key, fmt in ((ax[0], "chal_per_game", "{:.4f}"), (ax[1], "fixed_per_chal", "{:.2%}"), (ax[2], "mean_t", "{:.3f}")):
        for k, b in zip(ks, bo):
            v = b[key]; y = 100 * v if key == "fixed_per_chal" else v
            a.text(k, y * 1.02 + (2 if key == "fixed_per_chal" else 0.02), fmt.format(v), ha="center", fontsize=9)
        a.set_xticks(ks, ["1回目", "2回目", "3回目"])
    ax[0].set_ylim(0, 2.3)
    fig.suptitle("上限3回のときの、1回目・2回目・3回目", y=1.02)
    fig.tight_layout()
    save(fig, f"a{NO}_order_detail.png", SRC)

    # ---- 図3：置き方を変えたときの、1回足した分 ----
    cases = [("default", "既定\n（2→3回）"), ("threshold0.7", "q の線0.7\n（2→3回）"),
             ("keep_on_success", "当たれば残る\n（2→3回）"), ("lim3_to_lim4", "既定\n（3→4回）")]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(cases))
    g = [rob[c]["gain_fixed"] for c, _ in cases]
    ax.bar(x, g, color=[ORANGE, LIGHT, LIGHT, GRAY], width=0.6)
    for i, v in enumerate(g):
        ax.text(x[i], v + 0.015, f"+{v:.4f}", ha="center", fontsize=10)
    ax.set_xticks(x, [c[1] for c in cases]); ax.set_ylim(0, 0.9)
    ax.set_ylabel("正しく直った誤りの増え（1試合あたり）")
    ax.set_title("上限を1回足したときの、直る数の増え")
    fig.tight_layout()
    save(fig, f"a{NO}_gain_checks.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(out["main"]["gain_fixed_lim3_minus_lim2"], out["main"]["ratio_third_over_first_fixed"], same12)
    print(f"{time.time() - t0:.1f}秒")


if __name__ == "__main__":
    main()
