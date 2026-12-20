"""2497 曲がれる速さが1秒90度の敵は、速さの比1.5でも、円を描いて逃げる相手の円の半径がいくつより小さいと追いつけないのか？（追いかける敵）

企画142の共通の場（場の種2493）の決まり（刻み0.01秒・相手の方を向く・毎刻み・距離1で追いつく・200秒まで）で、
敵は原点、印は (10, 0) から左回りに半径 R の円を速さ1で回る。印の始めの向きを72通り（5度おき）。
曲がれる速さ90度/秒、速さの比1.5 で、半径ごとに200秒までに追いついた割合を数える。
確かめ：上限なし、曲がれる速さ15・10度、追いついたとする距離0.02（60秒まで）。
この場面は乱数を使わない（逃げ道は置き方で決まる。場の種2493 は field_check だけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (chase, field_check, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2497
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の平らな面、敵は原点・印は (10, 0) から左回りの円、始めの向き72通り"
RS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.637, 0.75, 0.9, 0.955, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]
NB = 72                        # 始めの向き（5度おき）
RHO = 1.5 / np.deg2rad(90)     # 敵が90度/秒でいちばん小さく回れる円の半径
R_PREY = 1.0 / np.deg2rad(90)  # 印の回る速さが90度/秒を超える半径


def circles(Rs):
    """半径ごとに72通りの始めの向きを並べた逃げ道（半径の順、その中で向きの順）"""
    psi = np.tile(np.arange(NB) * 2 * np.pi / NB, len(Rs))
    R = np.repeat(np.asarray(Rs, float), NB)
    n = len(psi)
    return dict(x0=np.full(n, 10.0), y0=np.zeros(n), psi=psi, kind=np.ones(n, int), R=R,
                sgn=np.ones(n), L=np.ones(n), a=np.ones(n), D=np.full(n, 10.0))


def by_R(res, Rs, lims=(200,)):
    T = res["T"].reshape(len(Rs), NB); tm = res["turn_max"].reshape(len(Rs), NB)
    rows = []
    for i, R in enumerate(Rs):
        t = T[i]
        row = {"R": float(R)}
        for lim in lims:
            row[f"caught_pct_by{lim}"] = float(100 * np.mean(t <= lim))
        ok = ~np.isnan(t)
        row["T_mean"] = float(np.mean(t[ok])) if ok.any() else float("nan")
        row["T_min"] = float(np.min(t[ok])) if ok.any() else float("nan")
        row["T_max"] = float(np.max(t[ok])) if ok.any() else float("nan")
        row["turn_max_deg_s"] = float(tm[i].max())
        rows.append(row)
    return rows


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    C = circles(RS)

    # ---- 主な比べ：曲がれる速さ90度/秒と上限なし（距離1、200秒まで） ----
    r90 = by_R(chase(C, turn=90), RS, lims=(20, 200))
    rno = by_R(chase(C), RS)
    print("main", round(time.time() - t0, 1))
    tm90 = [r["turn_max_deg_s"] for r in r90]
    out["main"] = {
        "turn_deg_s": 90, "n_dirs": NB, "R_list": RS,
        "R_min_turning_circle_chaser": float(RHO), "R_prey_turn_over_90": float(R_PREY),
        "need_turn_at_dist1_deg_s": float(np.rad2deg(1.0)),
        "all_caught_turn90": bool(all(r["caught_pct_by200"] == 100 for r in r90)),
        "all_caught_no_limit": bool(all(r["caught_pct_by200"] == 100 for r in rno)),
        "turn_max_turn90_range": [float(min(tm90)), float(max(tm90))],
        "same_T_as_no_limit": bool(all(abs(a["T_mean"] - b["T_mean"]) < 1e-9 for a, b in zip(r90, rno))),
        "by_R_turn90": r90, "by_R_no_limit": rno,
    }

    # ---- 確かめ1：曲がれる速さ15度・10度（距離1、200秒まで） ----
    r15 = by_R(chase(C, turn=15), RS, lims=(20, 60, 200))
    r10 = by_R(chase(C, turn=10), RS, lims=(20, 60, 200))
    out["turn15"] = r15; out["turn10"] = r10
    print("turn15/10", round(time.time() - t0, 1))

    # ---- 確かめ2：追いついたとする距離0.02（60秒まで）。90度と上限なし ----
    s90 = by_R(chase(C, turn=90, catch_r=0.02, t_max=60), RS, lims=(20, 60))
    sno = by_R(chase(C, catch_r=0.02, t_max=60), RS, lims=(20, 60))
    out["catch002"] = {"turn90": s90, "no_limit": sno}
    print("catch0.02", round(time.time() - t0, 1))

    rows = []
    for i, R in enumerate(RS):
        rows.append({"R": float(R),
                     "caught_pct_turn90": r90[i]["caught_pct_by200"], "T_mean_turn90": r90[i]["T_mean"],
                     "turn_max_turn90": r90[i]["turn_max_deg_s"], "caught_pct_no_limit": rno[i]["caught_pct_by200"],
                     "T_mean_no_limit": rno[i]["T_mean"],
                     "caught_pct_turn15": r15[i]["caught_pct_by200"], "caught_pct_turn10": r10[i]["caught_pct_by200"],
                     "caught_pct_by20_turn90": r90[i]["caught_pct_by20"], "caught_pct_by20_turn15": r15[i]["caught_pct_by20"],
                     "caught_pct_by20_turn10": r10[i]["caught_pct_by20"],
                     "caught_pct_by20_r002_turn90": s90[i]["caught_pct_by20"], "caught_pct_by60_r002_turn90": s90[i]["caught_pct_by60"],
                     "caught_pct_by20_r002_no_limit": sno[i]["caught_pct_by20"], "caught_pct_by60_r002_no_limit": sno[i]["caught_pct_by60"]})
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_radius.csv", rows)
    wcsv(DATA / "caught_by_radius.csv", [{k: r[k] for k in ("R", "caught_pct_turn90", "caught_pct_by20_r002_turn90",
                                                             "caught_pct_by20_r002_no_limit", "turn_max_turn90", "T_mean_turn90")} for r in rows])

    x = np.arange(len(RS)); xl = [f"{R:g}" for R in RS]
    # ---- 図1：半径ごとの追いついた割合 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(x, [r["caught_pct_turn90"] for r in rows], "o-", color=BLUE, label="90度/秒・距離1で追いつく（200秒まで）")
    ax.plot(x, [r["caught_pct_by20_r002_turn90"] for r in rows], "s-", color=ORANGE, label="90度/秒・距離0.02で追いつく（20秒まで）")
    ax.plot(x, [r["caught_pct_by20_r002_no_limit"] for r in rows], "^--", color=GRAY, label="上限なし・距離0.02で追いつく（20秒まで）")
    i955 = RS.index(0.955)
    ax.axvline(i955, color=INK, lw=0.8, ls=":")
    ax.text(i955 - 0.15, 5, "敵がいちばん小さく\n回れる半径0.955", fontsize=8.5, color=INK, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=8.5)
    ax.set_xlabel("印が回る円の半径 R（目盛りは等間隔に並べた）"); ax.set_ylabel("追いついた割合（72通りのうち、%）")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("距離1で追いつく場では、どの半径でも72通りとも追いつく")
    save(fig, f"a{NO}_caught_by_radius.png", SRC + "。速さの比1.5")

    # ---- 図2：敵が回した向きの最大 ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(x, [r["turn_max_turn90"] for r in rows], color=BLUE, width=0.6, label="敵が回した向きの最大（90度/秒の上限のとき）")
    ax.axhline(90, color=ORANGE, lw=1.5, label="曲がれる速さの上限90度/秒")
    ax.axhline(np.rad2deg(1.0), color=INK, lw=1, ls="--", label="印の速さ1÷距離1＝57.3度/秒")
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=8.5)
    ax.set_xlabel("印が回る円の半径 R（目盛りは等間隔に並べた）"); ax.set_ylabel("度/秒"); ax.set_ylim(0, 128)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("相手の方を向く敵が要る曲がる速さは、90度/秒の上限にかからない")
    save(fig, f"a{NO}_turn_max.png", SRC + "。72通りのうちの最大")

    # ---- 図3：曲がれる速さを下げたとき ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(x, [r["caught_pct_by20_turn90"] for r in rows], "o-", color=BLUE, label="90度/秒")
    ax.plot(x, [r["caught_pct_by20_turn15"] for r in rows], "s-", color=ORANGE, label="15度/秒")
    ax.plot(x, [r["caught_pct_by20_turn10"] for r in rows], "^-", color=GREEN, label="10度/秒")
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=8.5)
    ax.set_xlabel("印が回る円の半径 R（目盛りは等間隔に並べた）"); ax.set_ylabel("20秒までに追いついた割合（%）")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("曲がれる速さを15度・10度/秒に下げると、20秒までに追いつけない向きが出る")
    save(fig, f"a{NO}_lower_turn.png", SRC + "。距離1で追いつく、速さの比1.5")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
