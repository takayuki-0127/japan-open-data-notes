"""2740 横4単位の枠の中では動かない決まりにすると、行き来して歩く印で、画面が動く時間と揺れはどれだけ減り、遅れのいちばん大きい値はどれだけ増えるのか？（カメラの遅れ）

企画162の共通の場（場の種2733）。rec_pace()（1秒4単位で右へ3秒・左へ3秒をくり返す。向きの入れかわり19回）を、
毎コマ10%を詰める追いかけ方（LERP10）と、枠4＋毎コマ10%（WINDOW0）で、1秒60コマで追う。
画面が動いた＝1コマの横の動きが0.001単位を超えたコマの割合。揺れ＝共通の場の shake（横、60秒）。
遅れ＝印と画面の真ん中の距離（60秒の最大と平均）。
確かめ：枠2・6、10通りの記録。揺れの数え方による違いを見るため、作成者が足した別の数え方も並べる。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, rec_pace, run, lag, cam_speed, shake, moving_share, events, field_check, FIELD_EXPECTED,
                    LERP10, WINDOW0, MOVE_EPS, REC_SEC, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2740
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画162の共通の場（乱数 seed 2733）"


def window(w):
    return {"kind": "window", "w": w, "a": 0.1}


def tv_lower_bound(S, rec, row=0):
    """揺れの下限：画面の横の速さを、最初の値・向きの入れかわりの直前のコマ・最後の値だけで見たときの変わりの合計÷60秒。
    速さが向きの入れかわりの間で行ったり来たりしなければ、揺れはこの値と同じになる"""
    v = cam_speed(S)[row, :, 0]; T = S["T"][row, :-1]
    idx = [0] + [int(np.searchsorted(T, te - 1e-9)) - 1 for te in events(rec, "turn")] + [len(v) - 1]
    pts = v[idx]
    return float(np.abs(np.diff(pts)).sum() / REC_SEC)


def alt_measures(S, row=None):
    """別の数え方（作成者が足したもの、横、60秒）。row=None なら全部の行の平均"""
    v = cam_speed(S)[..., 0]
    dt = np.diff(S["T"], axis=1)
    acc = np.diff(v, axis=1) / dt[:, 1:]                       # 画面の速さの変わり÷コマの時間（単位/秒²）
    step = np.diff(S["C"][..., 0], axis=1)
    sg = np.where(np.abs(step) > MOVE_EPS, np.sign(step), 0)
    rev = []
    for s in sg:
        nz = s[s != 0]
        rev.append(int((np.diff(nz) != 0).sum()))
    res = {"acc_rms": np.sqrt((acc ** 2).mean(1)), "acc_max": np.abs(acc).max(1),
           "path_per_sec": np.abs(step).sum(1) / REC_SEC, "reversals": np.array(rev, float)}
    return {k: float(x.mean()) for k, x in res.items()}


def summ(S):
    L = lag(S)
    return {"moving_share_pct": float(moving_share(S).mean() * 100), "shake": float(shake(S, 0).mean()),
            "lag_max": float(L.max()), "lag_mean": float(L.mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rp = rec_pace()
    out["turns"] = int(len(events(rp, "turn")))

    S = {"every10": run(rp, "60", LERP10), "window4": run(rp, "60", WINDOW0),
         "window2": run(rp, "60", window(2.0)), "window6": run(rp, "60", window(6.0))}
    pace = {}
    for k, Sx in S.items():
        d = summ(Sx)
        d["shake_lower_bound"] = tv_lower_bound(Sx, rp)
        d["first_cam_speed"] = float(cam_speed(Sx)[0, 0, 0])
        d.update({"alt_" + a: b for a, b in alt_measures(Sx).items()})
        pace[k] = d
    out["pace"] = pace
    a, b = pace["every10"], pace["window4"]
    out["main"] = {"moving_drop_pt": a["moving_share_pct"] - b["moving_share_pct"],
                   "shake_change_pct": (b["shake"] / a["shake"] - 1) * 100,
                   "lag_max_increase": b["lag_max"] - a["lag_max"],
                   "formula_window_lag_max": 4.0 / 2 + 0.9 * 4.0 * (1 / 60) / 0.1,
                   "formula_shake_window": (4.0 + 19 * 8.0) / REC_SEC,
                   "formula_shake_lerp": (4.0 - 0.4 + 19 * 8.0) / REC_SEC,   # 最初のコマの画面の速さは0.1×4=0.4 から始まる
                   "stationary_sec_window4": (1 - b["moving_share_pct"] / 100) * REC_SEC}
    st = np.abs(np.diff(S["window4"]["C"][0, :, 0])) <= MOVE_EPS
    runs, cnt = [], 0
    for x in st:
        if x:
            cnt += 1
        elif cnt:
            runs.append(cnt); cnt = 0
    if cnt:
        runs.append(cnt)
    out["window4_stationary_runs"] = {"n_runs": len(runs), "first_run_frames": runs[0], "other_runs_frames_min": int(min(runs[1:])),
                                      "other_runs_frames_max": int(max(runs[1:])), "total_frames": int(sum(runs))}
    out["ratio_window4_over_every10"] = {k: (b[k] / a[k] if a[k] else None) for k in
                                        ("moving_share_pct", "shake", "alt_acc_rms", "alt_acc_max", "alt_path_per_sec",
                                         "alt_reversals", "lag_max", "lag_mean")}

    # ---- 10通りの記録 ----
    recs = make_records()
    SR = {"every10": run(recs, "60", LERP10), "window4": run(recs, "60", WINDOW0)}
    recd = {}
    for k, Sx in SR.items():
        d = summ(Sx); d.update({"alt_" + a_: b_ for a_, b_ in alt_measures(Sx).items()})
        recd[k] = d
    recd["shake_change_pct"] = (recd["window4"]["shake"] / recd["every10"]["shake"] - 1) * 100
    recd["moving_drop_pt"] = recd["every10"]["moving_share_pct"] - recd["window4"]["moving_share_pct"]
    out["records"] = recd

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    wcsv(RES / "pace_by_setting.csv", [{"setting": k, **v} for k, v in pace.items()])
    wcsv(RES / "records.csv", [{"setting": k, **recd[k]} for k in ("every10", "window4")])
    ts = []
    T = S["every10"]["T"][0]
    vl = cam_speed(S["every10"])[0, :, 0]; vw = cam_speed(S["window4"])[0, :, 0]
    for k in range(len(T)):
        if T[k] > 15 + 1e-9:
            break
        ts.append({"t": round(float(T[k]), 6), "mark_x": float(S["every10"]["P"][0, k, 0]),
                   "cam_x_every10": float(S["every10"]["C"][0, k, 0]), "cam_x_window4": float(S["window4"]["C"][0, k, 0]),
                   "cam_speed_every10": float(vl[k]) if k < len(vl) else "", "cam_speed_window4": float(vw[k]) if k < len(vw) else ""})
    wcsv(DATA / "pace_first_15s.csv", ts)

    # ---- 図1：印と画面の真ん中の位置（最初の15秒） ----
    tt = np.array([r["t"] for r in ts])
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(tt, [r["mark_x"] for r in ts], color=INK, lw=1.2, label="印")
    ax.plot(tt, [r["cam_x_every10"] for r in ts], color=ORANGE, lw=1.6, label="毎コマ10%")
    ax.plot(tt, [r["cam_x_window4"] for r in ts], color=BLUE, lw=1.6, label="枠4＋毎コマ10%")
    mw = np.abs(np.diff([r["cam_x_window4"] for r in ts])) <= MOVE_EPS
    for k in np.nonzero(mw)[0]:
        ax.axvspan(tt[k], tt[k + 1], color=LIGHT, alpha=0.35, lw=0)
    ax.set_xlim(0, 15); ax.set_ylim(-0.5, 15)
    ax.set_xlabel("秒"); ax.set_ylabel("横の位置（単位）")
    ax.set_title("行き来して歩く印と画面の真ん中（薄い青＝枠4で画面が止まっているコマ）", fontsize=11.5)
    ax.legend(frameon=False, loc="upper center", ncol=3)
    save(fig, f"a{NO}_position_first_15s.png", SRC)

    # ---- 図2：画面の横の速さ ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    tv = tt[:len(ts)]
    ax.plot(tv, [r["cam_speed_every10"] for r in ts], color=ORANGE, lw=1.5, label=f"毎コマ10%（揺れ{a['shake']:.4f}）")
    ax.plot(tv, [r["cam_speed_window4"] for r in ts], color=BLUE, lw=1.5, label=f"枠4＋毎コマ10%（揺れ{b['shake']:.4f}）")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlim(0, 15); ax.set_ylim(-5.8, 5.8)
    ax.set_xlabel("秒"); ax.set_ylabel("画面の横の速さ（単位/秒）")
    ax.set_title("向きを変えるたび、どちらも速さは＋4から−4へ（またはその逆へ）変わる", fontsize=11.5)
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=9.5)
    save(fig, f"a{NO}_cam_speed_first_15s.png", SRC)

    # ---- 図3：数え方ごとの比（枠4÷毎コマ10%） ----
    r = out["ratio_window4_over_every10"]
    items = [("moving_share_pct", "画面が動いたコマの割合"), ("shake", "揺れ（この記事の数え方：\n速さの変わりの絶対値の合計）"),
("alt_acc_rms", "別の数え方：速さの変わり÷コマの時間\nの二乗平均の平方根"),
             ("alt_acc_max", "別の数え方：速さの変わり÷コマの時間\nの最大"), ("alt_path_per_sec", "画面が動いた距離（1秒あたり）"),
             ("alt_reversals", "画面の向きが入れかわった回数"), ("lag_max", "遅れの最大")]
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    y = np.arange(len(items))
    vals = [r[k] for k, _ in items]
    cs = [BLUE if k in ("shake",) else (ORANGE if k == "lag_max" else GRAY) for k, _ in items]
    ax.barh(y, vals, color=cs, height=0.6)
    for yy, v in zip(y, vals):
        ax.text(max(v, 1) + 0.05, yy, f"{v:.4f}倍", va="center", fontsize=9)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([lb for _, lb in items], fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.2)
    ax.set_xlabel("枠4＋毎コマ10% ÷ 毎コマ10%（行き来して歩く印、60秒）")
    ax.set_title("何で数えるかで「減ったか」が変わる", fontsize=12)
    save(fig, f"a{NO}_ratio_by_measure.png", SRC + "。灰色は作成者が足した別の数え方")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
