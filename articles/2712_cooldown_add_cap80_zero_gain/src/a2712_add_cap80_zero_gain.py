"""2712 足して重ねる決まりで上限80%に届くと、道具を1つ足すごとの使える回数の伸びは、何個目から0になるのか？（技の待ち時間）

企画160の共通の場（場の種2709）の道具の並び（10,000人×10個、10〜50%）を手に入れた順に足して重ね（上限80%）、
技3（待ち時間20秒）の使える回数の平均（100,000回の戦い）を道具0〜10個で出し、1個足すごとの伸びを数える。
「伸びが0になる最初の道具」＝それより後の伸びがすべて0になる最初の道具の番号。
確かめに、掛けて重ねる決まり、技1・技2・技4、道具を1種類だけにした場合、場の作り直しを数える。
この場面は新しい乱数を使わない。場の作り直しの種は 271201〜271205。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, uses_alone, reduced_ms, factor_mul, field_check, FIELD_EXPECTED, CD_MS, SKILLS, CAP_PCT, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2712
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の技に待ち時間があるゲーム、共通の場の乱数 seed 2709"
CD3 = 20000
K = 10


def table_add(L, cd):
    """足した割合 0・10・…・80%（上限）ごとの使える回数の平均"""
    return np.array([uses_alone(L, reduced_ms(cd, (100 - s) / 100)).mean() for s in range(0, CAP_PCT + 1, 10)])


def zero_from(m_k):
    """m_k：人×(0〜K個) の回数の平均。それより後の伸びがすべて0 になる最初の道具の番号（1始まり）。伸びが最後まで0 にならなければ K＋1"""
    gain = np.diff(m_k, axis=1)
    nz = gain > 0
    last_pos = np.where(nz.any(axis=1), K - np.argmax(nz[:, ::-1], axis=1), 0)   # 伸びが0 より大きい最後の道具の番号
    return last_pos + 1, gain


def run_add(L, items, cd):
    tab = table_add(L, cd)
    cs = np.concatenate([np.zeros((len(items), 1), dtype=np.int64), np.cumsum(items, axis=1)], axis=1)   # 人×11
    m_k = tab[np.minimum(cs, CAP_PCT) // 10]
    zf, gain = zero_from(m_k)
    reach = (cs[:, 1:] >= CAP_PCT)
    kcap = np.where(reach.any(axis=1), reach.argmax(axis=1) + 1, K + 1)
    over = np.where(reach.any(axis=1), cs[:, -1] - CAP_PCT, 0)                       # 10個の合計のうち上限を超えた分（ポイント）
    return {"tab": tab, "cs": cs, "m_k": m_k, "zero_from": zf, "gain": gain, "kcap": kcap, "over": over}


def dist(x):
    v, c = np.unique(x, return_counts=True)
    return {int(a): float(b / len(x) * 100) for a, b in zip(v, c)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    L, items = F["L_ms"], F["items"]

    # ---- 主な値：技3、足して重ねる ----
    A = run_add(L, items, CD3)
    zf = A["zero_from"]
    main_ = {"cd_ms": CD3, "mean_by_total_pct": {int(s): float(v) for s, v in zip(range(0, 81, 10), A["tab"])},
             "reach_share_pct": float((A["kcap"] <= K).mean() * 100),
             "zero_from_equals_kcap_plus1": bool((zf == A["kcap"] + 1).all()),
             "zero_from_dist_pct": dist(zf), "zero_from_mean": float(zf.mean()), "zero_from_median": int(q_inv(zf, 0.5)),
             "kcap_dist_pct": dist(A["kcap"]),
             "gain_mean_by_item": [float(x) for x in A["gain"].mean(axis=0)],
             "gain_share_zero_by_item_pct": [float(x) for x in ((A["gain"] == 0).mean(axis=0) * 100)],
             "mean_uses_by_items": [float(x) for x in A["m_k"].mean(axis=0)],
             "share_gain_zero_from_item_le4_pct": float((zf <= 4).mean() * 100),
             "items_wasted_mean": float((K - A["kcap"]).mean()),
             "over_points_mean": float(A["over"].mean()),
             "reach_item_over_points_mean": float((A["cs"][np.arange(len(items)), A["kcap"]] - CAP_PCT).mean())}
    # 上限に届いた道具の、届く前の伸び（その道具1個の伸び）
    g_reach = A["gain"][np.arange(len(items)), A["kcap"] - 1]
    main_["gain_at_reach_item_mean"] = float(g_reach.mean())
    main_["share_reach_item_biggest_gain_pct"] = float((g_reach >= A["gain"].max(axis=1)).mean() * 100)
    # 道具1種類だけ（式どおり）
    fixed = []
    for p in (10, 20, 30, 40, 50):
        r = run_add(L, np.full((1, K), p), CD3)
        fixed.append({"item_pct": p, "kcap": int(r["kcap"][0]), "zero_from": int(r["zero_from"][0]),
                      "formula_zero_from": int(-(-CAP_PCT // p)) + 1})
    main_["single_kind"] = fixed
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：掛けて重ねる（上限80%） ----
    fm = np.concatenate([np.ones((len(items), 1)), np.cumprod(1 - items / 100, axis=1)], axis=1)
    fm = np.maximum(fm, (100 - CAP_PCT) / 100)
    reach_m = fm[:, 1:] <= (100 - CAP_PCT) / 100 + 1e-12
    kcap_m = np.where(reach_m.any(axis=1), reach_m.argmax(axis=1) + 1, K + 1)
    # 掛けた残る割合は人ごとに違うので、回数の平均は値ごとにまとめて数える
    uf, inv = np.unique(np.round(fm, 12), return_inverse=True)
    tab_m = np.array([uses_alone(L, reduced_ms(CD3, f)).mean() for f in uf])
    m_km = tab_m[inv.reshape(fm.shape)]
    zf_m, gain_m = zero_from(m_km)
    out["multiply"] = {"reach_share_pct": float((kcap_m <= K).mean() * 100), "not_reach_n": int((kcap_m > K).sum()),
                       "kcap_dist_pct": dist(kcap_m), "kcap_mean_reached": float(kcap_m[kcap_m <= K].mean()),
                       "zero_from_dist_pct": dist(zf_m),
                       "gain_mean_by_item": [float(x) for x in gain_m.mean(axis=0)],
                       "mean_uses_by_items": [float(x) for x in m_km.mean(axis=0)]}
    print("mul", round(time.time() - t0, 1))

    # ---- 確かめ2：技ごと（足して重ねる） ----
    by_skill = []
    for name, c in zip(SKILLS, CD_MS):
        r = run_add(L, items, int(c))
        by_skill.append({"skill": name, "cd_ms": int(c), "zero_from_mean": float(r["zero_from"].mean()),
                         "zero_from_median": int(q_inv(r["zero_from"], 0.5)),
                         "share_zero_from_before_kcap_plus1_pct": float((r["zero_from"] < r["kcap"] + 1).mean() * 100),
                         "mean_no_item": float(r["tab"][0]), "mean_at_cap": float(r["tab"][-1]),
                         "zero_from_dist": " ".join(f"{k}:{v:.2f}" for k, v in dist(r["zero_from"]).items())})
    out["by_skill"] = by_skill

    # ---- 確かめ3：場の作り直し（技3） ----
    ref = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        r = run_add(Fk["L_ms"], Fk["items"], CD3)
        d = dist(r["zero_from"])
        ref.append({"seed": NO * 100 + k, "zero_from_mean": float(r["zero_from"].mean()),
                    "zero_from_median": int(q_inv(r["zero_from"], 0.5)),
                    "share_3": d.get(3, 0.0), "share_4": d.get(4, 0.0), "share_5": d.get(5, 0.0), "share_6plus": float(sum(v for k_, v in d.items() if k_ >= 6)),
                    "reach_share_pct": float((r["kcap"] <= K).mean() * 100)})
    out["refield"] = ref
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = [{"item_no": i + 1, "gain_mean_add": main_["gain_mean_by_item"][i], "gain_zero_share_add_pct": main_["gain_share_zero_by_item_pct"][i],
             "mean_uses_add": main_["mean_uses_by_items"][i + 1], "gain_mean_mul": out["multiply"]["gain_mean_by_item"][i],
             "mean_uses_mul": out["multiply"]["mean_uses_by_items"][i + 1],
             "zero_from_share_add_pct": main_["zero_from_dist_pct"].get(i + 1, 0.0),
             "reach_share_mul_pct": out["multiply"]["kcap_dist_pct"].get(i + 1, 0.0)} for i in range(K)]
    wcsv(RES / "by_item.csv", rows)
    wcsv(RES / "by_skill.csv", by_skill)
    wcsv(RES / "refield.csv", ref)
    with open(DATA / "players_zero_from.csv", "w", encoding="utf-8") as f:
        f.write("player," + ",".join(f"item{i + 1}_pct" for i in range(K)) + ",reach_item_add,zero_from_add,reach_item_mul\n")
        for p in range(len(items)):
            f.write(f"{p + 1}," + ",".join(str(int(x)) for x in items[p]) + f",{A['kcap'][p]},{zf[p]},{kcap_m[p]}\n")

    # ---- 図1：伸びが0になる最初の道具の番号 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    xs = np.arange(1, K + 1)
    ys = [main_["zero_from_dist_pct"].get(int(i), 0.0) for i in xs]
    ax.bar(xs, ys, color=BLUE, width=0.65)
    for x_, y_ in zip(xs, ys):
        if y_ > 0:
            ax.text(x_, y_ + 0.8, f"{y_:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{i}個目" for i in xs], fontsize=9)
    ax.set_ylim(0, max(ys) * 1.15)
    ax.set_xlabel("伸びが0になる最初の道具（上限80%に届いた道具の次）"); ax.set_ylabel("人の割合（%）")
    ax.set_title("足して重ねる：伸びが0になる最初の道具（10,000人）")
    save(fig, f"a{NO}_zero_from_dist.png", SRC)

    # ---- 図2：道具の番号ごとの伸びの平均（技3） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ga = main_["gain_mean_by_item"]; gm = out["multiply"]["gain_mean_by_item"]
    ax.bar(xs - 0.18, ga, width=0.36, color=BLUE, label="足して重ねる")
    ax.bar(xs + 0.18, gm, width=0.36, color=ORANGE, label="掛けて重ねる（確かめ）")
    for x_, y_ in zip(xs, ga):
        ax.text(x_ - 0.18, y_ + 0.15, f"{y_:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{i}個目" for i in xs], fontsize=9)
    ax.set_ylim(0, max(max(ga), max(gm)) * 1.15)
    ax.set_xlabel("足した道具（手に入れた順）"); ax.set_ylabel("1個足したときの回数の伸びの平均")
    ax.set_title("技3（20秒）：道具1個ごとの使える回数の伸び（10,000人の平均）")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, f"a{NO}_gain_by_item.png", SRC + "。回数は100,000回の戦いの平均")

    # ---- 図3：足した割合ごとの回数の平均と伸び ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    tot = list(range(0, 81, 10)); tv = A["tab"]
    ax.plot(tot, tv, color=BLUE, marker="o", lw=1.6)
    for s, v in zip(tot, tv):
        ax.text(s, v + 0.9, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.plot([80, 100], [tv[-1], tv[-1]], color=GRAY, ls="--", lw=1.2)
    ax.text(90, tv[-1] - 2.2, "上限80%から先は同じ", ha="center", fontsize=9, color=GRAY)
    ax.set_xlim(-3, 103); ax.set_ylim(0, 34)
    ax.set_xticks(range(0, 101, 10)); ax.set_xticklabels([f"{s}%" for s in range(0, 101, 10)], fontsize=9)
    ax.set_xlabel("道具の割合の合計"); ax.set_ylabel("使える回数の平均")
    ax.set_title("技3（20秒）：足した割合と使える回数の平均（100,000回）")
    save(fig, f"a{NO}_mean_by_total.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
