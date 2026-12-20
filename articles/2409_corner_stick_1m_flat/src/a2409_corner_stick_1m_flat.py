"""2409 幅1mの通路どうしが直角に曲がる角を、平らに回して運べる細い板の長さは何mまでなのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。a＝b＝1.0m、直角、細い板（w＝0）。
数える量＝lmax(1, 1, 0)（向きを0.1°刻みで変え、いちばん狭い所の前後±0.1°を0.001°刻みで見直す）。
比べる式＝(1^(2/3)＋1^(2/3))^(3/2)＝2√2。読み違い（幅の合計2m、対角線√2m）と並べる。
この場面は乱数を使わない（場面の種2409は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (lmax, env, stick_formula, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2409
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の建物の曲がり角（企画135の共通の場、乱数 seed 2409）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.9f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な値 ----
    g, th = lmax(1.0, 1.0, 0.0, return_theta=True)
    g, th = float(g), float(th)
    fm = float(stick_formula(1.0, 1.0))
    out["main"] = {"a": 1.0, "b": 1.0, "w": 0.0, "turn_deg": 90.0,
                   "lmax_grid": g, "theta_min_deg": th, "formula": fm, "grid_minus_formula": g - fm,
                   "two_sqrt2": float(2 * np.sqrt(2)),
                   "misread_sum_of_widths": 2.0, "misread_diagonal": float(np.sqrt(2)),
                   "lmax_minus_sum": g - 2.0, "lmax_minus_diagonal": g - float(np.sqrt(2)),
                   "lmax_over_sum": g / 2.0, "lmax_over_diagonal": g / float(np.sqrt(2)),
                   "env_at_10deg": float(env(10.0, 1.0, 1.0, 0.0)), "env_at_30deg": float(env(30.0, 1.0, 1.0, 0.0))}

    # ---- 確かめ1：向きの刻み ----
    steps = []
    for st, fn, name in [(0.1, 0.001, "0.1°→0.001°（主）"), (0.5, 0.001, "0.5°→0.001°"), (1.0, 0.001, "1°→0.001°"),
                         (0.5, 0.5, "0.5°だけ（見直しなし）"), (1.0, 1.0, "1°だけ（見直しなし）")]:
        v, t = lmax(1.0, 1.0, 0.0, step=st, fine=fn, return_theta=True)
        steps.append({"variant": name, "step_deg": st, "fine_deg": fn, "lmax": float(v), "theta_min_deg": float(t),
                      "minus_formula": float(v) - fm})
    out["check_step"] = steps

    # ---- 確かめ2：板の幅 ----
    widths = []
    for w in [0.0, 0.05, 0.1, 0.2, 0.3]:
        v, t = lmax(1.0, 1.0, w, return_theta=True)
        widths.append({"w": w, "lmax": float(v), "theta_min_deg": float(t), "formula_2sqrt2_minus_2w": fm - 2 * w,
                       "minus_formula": float(v) - (fm - 2 * w), "shorter_than_thin": fm - float(v)})
    out["check_board_width"] = widths

    # ---- 確かめ3：通路の幅（a＝b）0.8〜1.8m ----
    by_a = []
    for k in range(11):
        a = round(0.8 + 0.1 * k, 1)
        v, t = lmax(a, a, 0.0, return_theta=True)
        by_a.append({"a_eq_b": a, "lmax": float(v), "theta_min_deg": float(t), "lmax_over_a": float(v) / a,
                     "formula_2sqrt2_a": float(stick_formula(a, a)), "minus_formula": float(v) - float(stick_formula(a, a))})
    out["check_corridor_width"] = by_a
    out["check_corridor_width_ratio_range"] = [min(r["lmax_over_a"] for r in by_a), max(r["lmax_over_a"] for r in by_a)]
    out["max_abs_grid_minus_formula_corridor"] = max(abs(r["minus_formula"]) for r in by_a)

    # ---- 向きごとの env（図1のもと） ----
    thetas = np.round(np.arange(5.0, 85.0 + 1e-9, 0.5), 1)
    env_rows = [{"theta_deg": float(x), "env_w0": float(env(x, 1.0, 1.0, 0.0)), "env_w01": float(env(x, 1.0, 1.0, 0.1))}
                for x in thetas]

    # ---- 書き出し ----
    out["run_note"] = "乱数を使わない場面（field_check だけ場の種2409で場を作る）"
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "check_step.csv", steps)
    wcsv(RES / "check_board_width.csv", widths)
    wcsv(DATA / "lmax_by_corridor_width.csv", by_a)
    wcsv(DATA / "env_by_angle.csv", env_rows)

    # ---- 図1：向きごとの置ける長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(thetas, [r["env_w0"] for r in env_rows], color=BLUE, lw=2, label="細い板（幅0）")
    ax.plot(thetas, [r["env_w01"] for r in env_rows], color=GREEN, lw=1.5, ls="--", label="幅0.1m の板")
    ax.plot([th], [g], "o", color=ORANGE, ms=7, zorder=5)
    ax.annotate(f"いちばん狭い：45°で{g:.6f}m", (th, g), xytext=(48, 0.6), fontsize=9.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.axhline(2.0, color=GRAY, lw=1, ls=":"); ax.text(84, 2.03, "幅の合計 2m", ha="right", va="bottom", fontsize=9, color=GRAY)
    ax.axhline(np.sqrt(2), color=GRAY, lw=1, ls=":"); ax.text(84, 1.44, "対角線 √2≒1.414m", ha="right", va="bottom", fontsize=9, color=GRAY)
    ax.set_xlim(0, 90); ax.set_ylim(0, 6.5)
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel("回る途中の向き θ（入る通路の向きから測った度）")
    ax.set_ylabel("その向きで置ける最も長い長さ（m）")
    ax.set_title("幅1m どうしの直角の角：向き45°がいちばん狭い")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    save(fig, f"a{NO}_env_by_angle.png", SRC + "。長い辺を内側の角に当てた置き方")

    # ---- 図2：読み違いと並べる ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = ["対角線で見る\n（√2m）", "幅の合計で見る\n（1m＋1m）", "細い板の上限\n（向きを変えて探す）",
            "幅0.05m の板", "幅0.1m の板"]
    vals = [np.sqrt(2), 2.0, g, widths[1]["lmax"], widths[2]["lmax"]]
    cols = [GRAY, GRAY, BLUE, LIGHT, LIGHT]
    ax.bar(range(5), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:.6f}m" if i >= 2 else f"{v:.3f}m", ha="center", fontsize=9)
    ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 3.4); ax.set_ylabel("運べる長さ（m）")
    ax.set_title("幅1m の直角の角：見積もり方で上限は1.4〜2.8m と違う")
    save(fig, f"a{NO}_compare_readings.png", SRC + "。灰色は読み違いの見積もり")

    # ---- 図3：通路の幅と上限 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xa = [r["a_eq_b"] for r in by_a]
    ax.plot(xa, [r["lmax"] for r in by_a], "o", color=BLUE, ms=6, label="向きを変えて探した上限")
    xx = np.linspace(0, 1.9, 50)
    ax.plot(xx, 2 * np.sqrt(2) * xx, color=GRAY, lw=1, label="式：2√2 × 通路の幅")
    ax.set_xlim(0, 1.9); ax.set_ylim(0, 5.5)
    ax.set_xlabel("通路の幅（両側とも同じ、m）"); ax.set_ylabel("細い板の上限（m）")
    ax.set_title("両側の幅が同じなら、上限は幅に比例する")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_by_corridor_width.png", SRC)
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
