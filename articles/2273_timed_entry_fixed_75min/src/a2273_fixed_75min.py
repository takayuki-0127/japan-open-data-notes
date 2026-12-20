"""2273 見て回る時間を全員75分と置いて館内の人数を見込むと、開館からの2時間と閉館前の1時間で、本当の人数とどれだけずれるのか？（時間指定の入場）

企画123の共通の場（場の種2265、60日）を使う。
本当＝共通の場の館内の人数（1人ずつ見て回る時間が違う）。
見込み＝同じ entry のまま、exit を entry＋4,500秒（全員75分）にした館内の人数。
1分ごと（511点）の（見込み−本当）を、9:00〜11:00（121点）・16:30〜17:30（61点）・10:30〜16:30（361点）で数える。
この場面は場面の乱数を使わない（場面の種2273は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, iter_field, build_day, count_inside, room_s, field_check, FIELD_EXPECTED, GRID, EXIT_WALK_S,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2273）。架空の展示館、共通の場の種2265、60日"
FIX_S = 4500
WIN = {"open_2h": (0, 7200), "close_1h": (27000, 30600), "mid": (5400, 27000)}
WIN_JA = {"open_2h": "開館から2時間（9:00〜11:00）", "close_1h": "閉館前1時間（16:30〜17:30）",
          "mid": "10:30〜16:30"}


def hm(s):
    s = int(s)
    return f"{9 + s // 3600}:{(s % 3600) // 60:02d}"


def run(fix_s=FIX_S, sd_p=None, fix_mean=False):
    """60日分の本当と見込みの館内の人数（60×511）。sd_p は人ごとの係数の振れを変えるとき。
    fix_mean=True なら見込みの時間を、その場の60日の見て回る時間の平均（秒の整数に四捨五入）にする"""
    true, ents, durs = [], [], []
    for u, za, zp, zr in iter_field():
        rooms = None if sd_p is None else room_s(zp[:2400], zr[:2400], sd_p=sd_p)
        p = build_day(u, za, zp, zr, rooms=rooms)
        true.append(count_inside(p["entry"], p["exit"]))
        ents.append(p["entry"]); durs.append(p["dur"])
    all_dur = np.concatenate(durs)
    if fix_mean:
        fix_s = int(np.floor(all_dur.mean() + 0.5))
    fixed = [count_inside(e, e + fix_s) for e in ents]
    return np.array(true), np.array(fixed), fix_s, float(all_dur.mean() / 60)


def win_stats(true, fixed):
    diff = fixed - true
    mc = diff.mean(axis=0)
    out = {}
    for k, (a, b) in WIN.items():
        m = (GRID >= a) & (GRID <= b)
        g = GRID[m]
        i_max, i_min = int(np.argmax(mc[m])), int(np.argmin(mc[m]))
        out[k] = {"from_s": a, "to_s": b, "n_points": int(m.sum()),
                  "mean_curve_mean": float(mc[m].mean()),
                  "mean_curve_max": float(mc[m][i_max]), "mean_curve_max_time_s": int(g[i_max]),
                  "mean_curve_min": float(mc[m][i_min]), "mean_curve_min_time_s": int(g[i_min]),
                  "abs_mean": float(np.abs(diff[:, m]).mean()),
                  "daily_abs_mean_q10": float(np.quantile(np.abs(diff[:, m]).mean(axis=1), 0.1, method="inverted_cdf")),
                  "daily_abs_mean_q90": float(np.quantile(np.abs(diff[:, m]).mean(axis=1), 0.9, method="inverted_cdf")),
                  "true_mean": float(true[:, m].mean()), "fixed_mean": float(fixed[:, m].mean())}
    return out, mc


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    true, fixed, fix_s, mean_dur = run()
    ws, mc = win_stats(true, fixed)
    pk_t, pk_f = true.max(axis=1), fixed.max(axis=1)
    out["main"] = {"fix_s": fix_s, "mean_dur_min_field": mean_dur, "windows": ws,
                   "peak_true_mean": float(pk_t.mean()), "peak_fixed_mean": float(pk_f.mean()),
                   "peak_fixed_minus_true_mean": float((pk_f - pk_t).mean()),
                   "inside_at_1730_true_mean": float(true[:, -1].mean()), "inside_at_1730_fixed_mean": float(fixed[:, -1].mean()),
                   "first_minute_fixed_le_true_s": int(GRID[np.argmax(mc < 0)])}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = []
    for name, kw in [("全員75分（主な比べ）", None), ("全員を場の平均（4,503秒＝75.05分）", dict(fix_mean=True)),
                     ("人ごとの係数の振れ0.15", dict(sd_p=0.15)), ("人ごとの係数の振れ0.5", dict(sd_p=0.5))]:
        if kw is None:
            w, fs, md = ws, fix_s, mean_dur
        else:
            t2, f2, fs, md = run(**kw)
            w, _ = win_stats(t2, f2)
        rob.append({"variant": name, "fix_s": fs, "mean_dur_min_true": md,
                    "open_mean": w["open_2h"]["mean_curve_mean"], "open_max": w["open_2h"]["mean_curve_max"],
                    "open_min": w["open_2h"]["mean_curve_min"], "open_abs": w["open_2h"]["abs_mean"],
                    "close_mean": w["close_1h"]["mean_curve_mean"], "close_max": w["close_1h"]["mean_curve_max"],
                    "close_min": w["close_1h"]["mean_curve_min"], "close_abs": w["close_1h"]["abs_mean"],
                    "mid_abs": w["mid"]["abs_mean"]})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / "a2273_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "windows.csv", [{"window": k, **{kk: vv for kk, vv in v.items()}} for k, v in ws.items()])
    tm, fm = true.mean(axis=0), fixed.mean(axis=0)
    wcsv(DATA / "inside_mean_curve.csv", [{"time_s": int(g), "time": hm(g), "true_mean": float(a), "fixed_mean": float(b),
                                           "diff_mean": float(b - a)} for g, a, b in zip(GRID, tm, fm)])

    # ---- 図1：60日の平均の館内の人数（本当と全員75分の見込み） ----
    xh = GRID / 3600 + 9
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for k, c in [("open_2h", "#e8eef7"), ("close_1h", "#e8eef7")]:
        a, b = WIN[k]
        ax.axvspan(a / 3600 + 9, b / 3600 + 9, color=c, zorder=0)
    ax.plot(xh, tm, color=BLUE, lw=1.6, label="本当（1人ずつ違う時間）")
    ax.plot(xh, fm, color=ORANGE, lw=1.3, label="見込み（全員75分）")
    ax.set_xlim(9, 17.5); ax.set_ylim(0, max(tm.max(), fm.max()) * 1.12)
    ax.set_xticks(range(9, 18)); ax.set_xticklabels([f"{h}:00" for h in range(9, 18)])
    ax.set_ylabel("館内の人数（60日の平均）"); ax.set_xlabel("時刻（1分ごと）")
    ax.text(10, ax.get_ylim()[1] * 0.97, "開館から2時間", ha="center", va="top", fontsize=9, color=INK)
    ax.text(17, ax.get_ylim()[1] * 0.97, "閉館前1時間", ha="center", va="top", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower center")
    ax.set_title("全員75分と置くと、30分ごとの館内の波が角ばって大きくなる")
    save(fig, "a2273_inside_true_vs_fixed.png", SRC)

    # ---- 図2：（見込み−本当）の60日の平均 ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for k in ("open_2h", "close_1h"):
        a, b = WIN[k]
        ax.axvspan(a / 3600 + 9, b / 3600 + 9, color="#e8eef7", zorder=0)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.plot(xh, mc, color=INK, lw=1.2)
    o, c = ws["open_2h"], ws["close_1h"]
    for v, t, va in [(o["mean_curve_max"], o["mean_curve_max_time_s"], "bottom"), (o["mean_curve_min"], o["mean_curve_min_time_s"], "top"),
                     (c["mean_curve_max"], c["mean_curve_max_time_s"], "bottom"), (c["mean_curve_min"], c["mean_curve_min_time_s"], "top")]:
        ax.plot(t / 3600 + 9, v, "o", color=ORANGE, ms=5)
        ax.text(t / 3600 + 9, v + (3 if va == "bottom" else -3), f"{round_half_up(v, 1):+.1f}人（{hm(t)}）", ha="center", va=va, fontsize=8.5)
    ax.set_xlim(9, 17.5); ax.set_ylim(min(mc.min(), 0) * 1.35, mc.max() * 1.35)
    ax.set_xticks(range(9, 18)); ax.set_xticklabels([f"{h}:00" for h in range(9, 18)])
    ax.set_ylabel("見込み−本当（人、60日の平均）"); ax.set_xlabel("時刻（1分ごと）")
    ax.set_title("見込みは館内の波の高い所で多く、低い所で少なく外れる")
    save(fig, "a2273_diff_curve.png", SRC + "。網かけは9:00〜11:00と16:30〜17:30")

    # ---- 図3：1分ごとの外れの絶対値の平均（時間帯ごと、確かめ） ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(rob)); wd = 0.26
    cols = [("open_abs", "9:00〜11:00", BLUE), ("mid_abs", "10:30〜16:30", LIGHT), ("close_abs", "16:30〜17:30", ORANGE)]
    for i, (key, lab, col) in enumerate(cols):
        v = [r[key] for r in rob]
        ax.bar(x + (i - 1) * wd, v, wd, color=col, label=lab)
        for xi, vv in zip(x, v):
            ax.text(xi + (i - 1) * wd, vv + 0.5, f"{round_half_up(vv, 1):.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["全員75分\n（主な比べ）", "全員を場の平均\n（4,503秒）", "人ごとの振れ\n0.15", "人ごとの振れ\n0.5"], fontsize=9)
    ax.set_ylabel("1分ごとの｜見込み−本当｜の平均（人）"); ax.set_ylim(0, max(max(r[k] for r in rob) for k, _, _ in cols) * 1.2)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    ax.set_title("外れの大きさは、平均を合わせても残り、人ごとの振れで動く")
    save(fig, "a2273_abs_by_window.png", SRC + "。60日×各時間帯の1分ごとの点で平均")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
