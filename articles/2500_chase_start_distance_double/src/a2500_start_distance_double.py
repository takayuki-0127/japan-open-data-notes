"""2500 始めの距離を10から20に倍にすると追いつく時間も倍になるのか、曲がれる速さに上限があるとどう変わるのか？（追いかける敵）

企画142の共通の場（場の種2493）の1,000通りの方角・始めの向き・逃げ道の形はそのまま、始めの距離だけを全部10 と20 にする。
相手の方を向く決まり・速さの比1.5・毎刻み。曲がり放題と、曲がれる速さ15度/秒（57.3度/秒より下でないと効かないため）で、
両方で追いついた道だけの平均どうしの比を出す。
確かめ：上限30・10度/秒、基本の置き方（横に10 と20）、追いついたとする距離0.01。
この場面は新しい乱数を使わない（場面の種2500 は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, one_path, chase, field_check, q_inv, FIELD_EXPECTED, KINDS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2500
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の平らな面、共通の場（1,000通り、乱数 seed 2493）の方角・向き・形で始めの距離だけ10・20"


def at_distance(P, D):
    th = np.arctan2(P["y0"], P["x0"])
    return dict(P, x0=D * np.cos(th), y0=D * np.sin(th), D=np.full(len(th), float(D)))


def compare(a, b, kind):
    ok = ~np.isnan(a) & ~np.isnan(b)
    r = b[ok] / a[ok]
    return {"n_both": int(ok.sum()), "not_caught_10": int(np.isnan(a).sum()), "not_caught_20": int(np.isnan(b).sum()),
            "mean_10": float(np.mean(a[ok])), "mean_20": float(np.mean(b[ok])), "ratio": float(np.mean(b[ok]) / np.mean(a[ok])),
            "mean_of_ratio": float(np.mean(r)), "median_ratio": float(q_inv(r, 0.5)),
            "q10_ratio": float(q_inv(r, 0.1)), "q90_ratio": float(q_inv(r, 0.9)),
            "share_ratio_over2_pct": float(100 * np.mean(r > 2)),
            "ratio_by_kind": [float(np.mean(b[ok & (kind == k)]) / np.mean(a[ok & (kind == k)])) for k in range(3)]}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field(); kind = P["kind"]
    P10, P20 = at_distance(P, 10.0), at_distance(P, 20.0)
    T = {}
    res = {}
    for turn in [None, 30, 15, 10]:
        T[turn] = (chase(P10, turn=turn)["T"], chase(P20, turn=turn)["T"])
        res[turn] = compare(*T[turn], kind)
        B10 = chase(one_path(D=10.0), turn=turn)["T"][0]; B20 = chase(one_path(D=20.0), turn=turn)["T"][0]
        res[turn]["basic_10"] = float(B10); res[turn]["basic_20"] = float(B20); res[turn]["basic_ratio"] = float(B20 / B10)
        print("turn", turn, round(time.time() - t0, 1))
    out["main"] = {"no_limit": res[None], "turn15": res[15]}
    out["turn30"] = res[30]; out["turn10"] = res[10]

    # ---- 確かめ：追いついたとする距離0.01（曲がり放題） ----
    a = chase(P10, catch_r=0.01)["T"]; b = chase(P20, catch_r=0.01)["T"]
    out["catch001"] = compare(a, b, kind)
    B10 = chase(one_path(D=10.0), catch_r=0.01)["T"][0]; B20 = chase(one_path(D=20.0), catch_r=0.01)["T"][0]
    out["catch001"].update(basic_10=float(B10), basic_20=float(B20), basic_ratio=float(B20 / B10))
    print("catch0.01", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = []
    for name, r in [("曲がり放題", res[None]), ("上限30度/秒", res[30]), ("上限15度/秒", res[15]), ("上限10度/秒", res[10]),
                    ("曲がり放題・距離0.01で追いつく", out["catch001"])]:
        rows.append({"variant": name, "n_both": r["n_both"], "not_caught_10": r["not_caught_10"], "not_caught_20": r["not_caught_20"],
                     "mean_10": r["mean_10"], "mean_20": r["mean_20"], "ratio": r["ratio"], "median_ratio": r["median_ratio"],
                     "ratio_straight": r["ratio_by_kind"][0], "ratio_circle": r["ratio_by_kind"][1], "ratio_zigzag": r["ratio_by_kind"][2],
                     "basic_10": r["basic_10"], "basic_20": r["basic_20"], "basic_ratio": r["basic_ratio"]})
    wcsv(RES / "by_turn.csv", rows)
    with open(DATA / "paths_10_20.csv", "w", encoding="utf-8") as f:
        f.write("path,kind,T10_no_limit,T20_no_limit,T10_turn15,T20_turn15\n")
        for i in range(len(kind)):
            f.write(f"{i + 1},{int(kind[i])},{T[None][0][i]:.2f},{T[None][1][i]:.2f},{T[15][0][i]:.2f},{T[15][1][i]:.2f}\n")

    # ---- 図1：上限ごとの比 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    names = ["曲がり放題", "上限30度/秒", "上限15度/秒", "上限10度/秒"]
    v = [res[None]["ratio"], res[30]["ratio"], res[15]["ratio"], res[10]["ratio"]]
    ax.bar(range(4), v, color=[BLUE, LIGHT, ORANGE, GRAY], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.04, f"{vv:.3f}倍", ha="center", fontsize=9.5)
    ax.axhline(2, color=INK, lw=1, ls="--")
    ax.text(3.45, 2.06, "ちょうど2倍", fontsize=8.5, ha="right", color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(names)
    ax.set_ylabel("距離20 の平均÷距離10 の平均"); ax.set_ylim(0, 2.45)
    ax.set_title("距離を倍にしても時間は2倍ちょうどにならず、上限15度/秒では1.8倍")
    save(fig, f"a{NO}_ratio_by_turn.png", SRC + "。両方で追いついた道だけ")

    # ---- 図2：形ごとの比 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(3); w = 0.36
    for j, (turn, c, lab) in enumerate([(None, BLUE, "曲がり放題"), (15, ORANGE, "上限15度/秒")]):
        vv = res[turn]["ratio_by_kind"]
        ax.bar(x + (j - 0.5) * w, vv, width=w, color=c, label=lab)
        for xi, y in zip(x, vv):
            ax.text(xi + (j - 0.5) * w, y + 0.06, f"{y:.3f}", ha="center", fontsize=8.5)
    ax.axhline(2, color=INK, lw=1, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([f"{k}（{int((kind == i).sum())}本）" for i, k in enumerate(KINDS)])
    ax.set_ylabel("距離20 の平均÷距離10 の平均"); ax.set_ylim(0, 2.6)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("逃げ道の形ごとの比")
    save(fig, f"a{NO}_ratio_by_kind.png", SRC + "。両方で追いついた道だけ")

    # ---- 図3：道ごとの距離10 と20 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, turn, tt in [(axes[0], None, "曲がり放題"), (axes[1], 15, "上限15度/秒")]:
        a, b = T[turn]
        ok = ~np.isnan(a) & ~np.isnan(b)
        for k, c in zip(range(3), [BLUE, ORANGE, GREEN]):
            m = ok & (kind == k)
            ax.scatter(a[m], b[m], s=8, color=c, alpha=0.6, label=KINDS[k])
        mx_a, mx_b = float(a[ok].max()) * 1.05, float(b[ok].max()) * 1.05
        xx = np.array([0, mx_a])
        ax.plot(xx, 2 * xx, color=INK, lw=0.8, ls="--", label="2倍の線")
        ax.set_xlim(0, mx_a); ax.set_ylim(0, mx_b)
        ax.set_xlabel("始めの距離10 で追いついた時刻（秒）"); ax.set_title(tt, fontsize=12)
    axes[0].set_ylabel("始めの距離20 で追いついた時刻（秒）"); axes[1].set_ylabel("始めの距離20 で追いついた時刻（秒）")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("道ごとの追いついた時刻（両方で追いついた道）", y=1.02)
    save(fig, f"a{NO}_per_path.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
