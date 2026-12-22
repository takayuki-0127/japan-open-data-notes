"""2743 動く向きに1単位先を見る先回りを足すと、遅れは何単位減り、向きを変えるたびの揺れは何倍になるのか？（カメラの遅れ）

企画162の共通の場（場の種2733、1秒60コマ）のまま。毎コマ10%（LERP10）と、毎コマ10%＋先回り1（lead=1.0）を比べる。
遅れ（距離）：rec_walk() の5秒以降の平均（落ち着いた値）と、rec_pace() の5秒以降の平均。
まっすぐ歩くときは、印−カメラ の横の差（向き付き）も出す（先回りではカメラが印より先へ出る）。
向きを変えるたびの揺れ：rec_pace() の向きの入れかわり19回それぞれの前後0.5秒（変わりを見る真ん中のコマの時刻が
入れかわり−0.5秒より後・＋0.5秒以下）の、画面の横の速さの変わりの絶対値の合計を19回で平均。
確かめ：先回り0.5・2、10通りの記録、前後の幅0.25秒・1秒、1回の入れかわりでいちばん大きい1コマの速さの変わり（別の数え方）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, run, lag, shake, cam_speed, events, rec_walk, rec_pace, field_check, FIELD_EXPECTED,
                    LERP10, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2743
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画162の共通の場、乱数 seed 2733"
R = lambda x, nd=4: round_half_up(x, nd)


def lead_m(l):
    return LERP10 if l == 0 else {"kind": "lerp", "a": 0.1, "lead": float(l)}


def steady_mean(S, t_from=5.0):
    m = S["T"][0] >= t_from
    return float(lag(S)[:, m].mean())


def turn_shake(S, rec, half=0.5):
    """向きの入れかわりごとの前後 half 秒の、横の速さの変わりの絶対値の合計（平均）と、1コマでいちばん大きい変わり（平均）"""
    tt = events(rec, "turn")
    dv = np.abs(np.diff(cam_speed(S)[..., 0], axis=1))
    tm = S["T"][:, 1:-1]
    sums, maxs = [], []
    for te in tt:
        m = (tm[0] > te - half) & (tm[0] <= te + half)
        sums.append(float(dv[0][m].sum())); maxs.append(float(dv[0][m].max()))
    return np.array(sums), np.array(maxs), len(tt)


def one(l, recs):
    Sw = run(rec_walk(), "60", lead_m(l))
    Sp = run(rec_pace(), "60", lead_m(l))
    Sr = run(recs, "60", lead_m(l))
    m = Sw["T"][0] >= 5
    sx = (Sw["P"][0, m, 0] - Sw["C"][0, m, 0])
    ts, tmax, nt = turn_shake(Sp, rec_pace(), 0.5)
    r = {"lead": l, "walk_lag": steady_mean(Sw), "walk_signed_x": float(sx.mean()),
         "walk_signed_x_min": float(sx.min()), "walk_signed_x_max": float(sx.max()),
         "pace_lag": steady_mean(Sp), "turns": nt, "turn_shake": float(ts.mean()),
         "turn_shake_min": float(ts.min()), "turn_shake_max": float(ts.max()),
         "turn_max_step": float(tmax.mean()),
         "pace_shake_x": float(shake(Sp, 0).mean()),
         "recs_lag": float(lag(Sr).mean()), "recs_shake_x": float(shake(Sr, 0).mean())}
    for h in (0.25, 1.0):
        r[f"turn_shake_half{h}"] = float(turn_shake(Sp, rec_pace(), h)[0].mean())
    return r, Sw, Sp


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    recs = make_records()
    res, keep = [], {}
    for l in (0.0, 0.5, 1.0, 2.0):
        r, Sw, Sp = one(l, recs)
        res.append(r); keep[l] = (Sw, Sp)
    base, ld = res[0], res[2]
    main = {"walk_lag": R(base["walk_lag"], 6), "walk_lag_lead": R(ld["walk_lag"], 6),
            "walk_lag_drop": R(base["walk_lag"] - ld["walk_lag"], 6),
            "walk_signed_x": R(base["walk_signed_x"], 6), "walk_signed_x_lead": R(ld["walk_signed_x"], 6),
            "pace_lag": R(base["pace_lag"]), "pace_lag_lead": R(ld["pace_lag"]),
            "pace_lag_drop": R(base["pace_lag"] - ld["pace_lag"]),
            "turns": base["turns"], "turn_shake": R(base["turn_shake"]), "turn_shake_lead": R(ld["turn_shake"]),
            "turn_ratio": R(ld["turn_shake"] / base["turn_shake"]),
            "turn_max_step": R(base["turn_max_step"]), "turn_max_step_lead": R(ld["turn_max_step"]),
            "turn_max_step_ratio": R(ld["turn_max_step"] / base["turn_max_step"]),
            "turn_ratio_half0.25": R(ld["turn_shake_half0.25"] / base["turn_shake_half0.25"]),
            "turn_ratio_half1.0": R(ld["turn_shake_half1.0"] / base["turn_shake_half1.0"]),
            "pace_shake_x": R(base["pace_shake_x"]), "pace_shake_x_lead": R(ld["pace_shake_x"]),
            "pace_shake_ratio": R(ld["pace_shake_x"] / base["pace_shake_x"]),
            "recs_lag": R(base["recs_lag"]), "recs_lag_lead": R(ld["recs_lag"]),
            "recs_lag_drop": R(base["recs_lag"] - ld["recs_lag"]),
            "recs_shake_x": R(base["recs_shake_x"]), "recs_shake_x_lead": R(ld["recs_shake_x"]),
            "recs_shake_ratio": R(ld["recs_shake_x"] / base["recs_shake_x"])}
    out["main"] = main
    rows = []
    for r in res:
        rows.append({"lead": r["lead"], "walk_lag": R(r["walk_lag"], 6), "walk_signed_x": R(r["walk_signed_x"], 6),
                     "pace_lag": R(r["pace_lag"]), "turn_shake": R(r["turn_shake"]),
                     "turn_ratio": R(r["turn_shake"] / base["turn_shake"]),
                     "turn_shake_min": R(r["turn_shake_min"]), "turn_shake_max": R(r["turn_shake_max"]),
                     "turn_shake_half0.25": R(r["turn_shake_half0.25"]), "turn_shake_half1.0": R(r["turn_shake_half1.0"]),
                     "turn_max_step": R(r["turn_max_step"]), "pace_shake_x": R(r["pace_shake_x"]),
                     "recs_lag": R(r["recs_lag"]), "recs_shake_x": R(r["recs_shake_x"]),
                     "recs_shake_ratio": R(r["recs_shake_x"] / base["recs_shake_x"])})
    out["by_lead"] = rows

    # 図のもと：まっすぐ歩く最初の3秒の横の差、行き来して歩く30秒の入れかわりの前後1.5秒の画面の横の速さ
    Sw0, Sp0 = keep[0.0]; Sw1, Sp1 = keep[1.0]
    T = Sw0["T"][0]; m = T <= 3.0
    walk_tr = [{"t": R(T[k], 6), "signed_x_lead0": R(Sw0["P"][0, k, 0] - Sw0["C"][0, k, 0], 6),
                "signed_x_lead1": R(Sw1["P"][0, k, 0] - Sw1["C"][0, k, 0], 6)} for k in np.nonzero(m)[0]]
    v0 = cam_speed(Sp0)[0, :, 0]; v1 = cam_speed(Sp1)[0, :, 0]
    Tp = Sp0["T"][0, :-1]
    te = 30.0
    mm = (Tp >= te - 1.5) & (Tp <= te + 1.5)
    pace_tr = [{"t": R(Tp[k], 6), "mark_vx": R((Sp0["P"][0, k + 1, 0] - Sp0["P"][0, k, 0]) * 60, 6),
                "cam_vx_lead0": R(v0[k], 6), "cam_vx_lead1": R(v1[k], 6)} for k in np.nonzero(mm)[0]]
    out["trace"] = {"walk_first_sec": 3.0, "pace_turn_at": te}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_lead.csv", rows)
    write_csv(DATA / "walk_first3s.csv", walk_tr)
    write_csv(DATA / "pace_turn30s.csv", pace_tr)
    figs(rows, walk_tr, pace_tr, main)
    print(json.dumps(main, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def figs(rows, walk_tr, pace_tr, main):
    # 図1：まっすぐ歩く最初の3秒、印−画面の真ん中（横、向き付き）
    t = [r["t"] for r in walk_tr]
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.plot(t, [r["signed_x_lead0"] for r in walk_tr], color=BLUE, lw=1.6, label="毎コマ10%")
    ax.plot(t, [r["signed_x_lead1"] for r in walk_tr], color=ORANGE, lw=1.6, label="毎コマ10%＋先回り1")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.text(3.0, main["walk_signed_x"] + 0.05, f"{main['walk_signed_x']:.1f}（印が先）", ha="right", fontsize=9, color=BLUE)
    ax.text(3.0, main["walk_signed_x_lead"] - 0.13, f"{main['walk_signed_x_lead']:.1f}（画面の真ん中が先）", ha="right",
            fontsize=9, color=ORANGE)
    ax.set_xlabel("歩き出しからの秒"); ax.set_ylabel("印の横の位置−画面の真ん中（単位）")
    ax.set_ylim(-0.7, 0.85)
    ax.legend(fontsize=9, frameon=False, loc="upper center", ncol=2)
    ax.set_title("まっすぐ歩く印：遅れの距離は0.6から0.4へ、向きは逆になる", fontsize=11)
    save(fig, f"a{NO}_walk_signed.png", SRC + "。1秒に4単位まっすぐ歩く印、1秒60コマ")

    # 図2：行き来して歩く印の30秒の入れかわりの前後、画面の横の速さ
    t = np.array([r["t"] for r in pace_tr]) - 30.0
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.step(t, [r["mark_vx"] for r in pace_tr], where="post", color=GRAY, lw=1.2, label="印の横の速さ")
    ax.plot(t, [r["cam_vx_lead0"] for r in pace_tr], color=BLUE, lw=1.6, label="画面（毎コマ10%）")
    ax.plot(t, [r["cam_vx_lead1"] for r in pace_tr], color=ORANGE, lw=1.6, label="画面（毎コマ10%＋先回り1）")
    ax.axvspan(-0.5, 0.5, color=LIGHT, alpha=0.35, lw=0, label="揺れを数える前後0.5秒")
    ax.set_xlabel("向きの入れかわり（30秒）からの秒"); ax.set_ylabel("横の速さ（単位/秒）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_title(f"向きを変えるたびの揺れ：{main['turn_shake']:.4f}→{main['turn_shake_lead']:.4f}（{main['turn_ratio']:.4f}倍）",
                 fontsize=11)
    save(fig, f"a{NO}_turn_speed.png", SRC + "。右へ3秒・左へ3秒を行き来して歩く印、1秒60コマ")

    # 図3：先回りの長さを変える
    ls = [r["lead"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.9))
    ax[0].plot(ls, [r["walk_lag"] for r in rows], "o-", color=BLUE, label="まっすぐ歩く（5秒以降）")
    ax[0].plot(ls, [r["pace_lag"] for r in rows], "s-", color=ORANGE, label="行き来して歩く（5秒以降）")
    ax[0].plot(ls, [r["recs_lag"] for r in rows], "^-", color=GREEN, label="10通りの記録（60秒）")
    ax[0].set_xlabel("先回りの長さ（単位）"); ax[0].set_ylabel("遅れの距離の平均（単位）")
    ax[0].set_ylim(0, 1.6); ax[0].set_xticks(ls); ax[0].legend(fontsize=8, frameon=False, loc="upper center")
    ax[0].set_title("遅れの距離", fontsize=11)
    ax[1].plot(ls, [r["turn_shake"] for r in rows], "o-", color=INK)
    for r in rows:
        ax[1].annotate(f"{r['turn_shake']:.4f}", (r["lead"], r["turn_shake"]), textcoords="offset points",
                       xytext=(-8, -4) if r["lead"] == 2.0 else (8, -14), ha="right" if r["lead"] == 2.0 else "left",
                       fontsize=8)
    ax[1].set_xlabel("先回りの長さ（単位）"); ax[1].set_ylabel("向きを変えるたびの揺れ（19回の平均）")
    ax[1].set_ylim(0, max(r["turn_shake"] for r in rows) * 1.2); ax[1].set_xticks(ls)
    ax[1].set_title("向きを変えるたびの揺れ", fontsize=11)
    fig.tight_layout()
    save(fig, f"a{NO}_by_lead.png", SRC + "。先回り0は毎コマ10%だけ。1秒60コマ")


if __name__ == "__main__":
    main()
