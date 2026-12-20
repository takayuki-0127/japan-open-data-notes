"""2412 幅0.4mの棚は、幅を考えない細い板の上限より何m短い長さまでしか曲がれないのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。a＝b＝1.0m、直角。棚＝床に映した形が L×0.4m の長方形の物。
数える量＝lmax(1, 1, 0)−lmax(1, 1, 0.4)。比べる式：a＝b なら 2w（45°で最も狭い）。
「幅0.4m だから0.4m 短い」という読み違いと並べる。基準の角（1.0m・1.4m）と曲がる角度60°でも数える。
この場面は乱数を使わない（場面の種2412は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (lmax, env, field_check, FIELD_EXPECTED, A_IN, B_OUT, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2412
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の建物の曲がり角（企画135の共通の場、乱数 seed 2409）"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.9f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def sym_formula(a, w, turn):
    """a＝b の角で、向き turn/2（左右対称の所）の env：2(a − w cos(γ/2))/sin(γ/2)"""
    h = np.radians(turn / 2)
    return float(2 * (a - w * np.cos(h)) / np.sin(h))


def shorten(a, b, w, turn=90.0):
    l0, t0 = lmax(a, b, 0.0, turn=turn, return_theta=True)
    l1, t1 = lmax(a, b, w, turn=turn, return_theta=True)
    r = {"a": a, "b": b, "turn_deg": turn, "w": w, "lmax_thin": float(l0), "lmax_w": float(l1),
         "shorter_m": float(l0) - float(l1), "shorter_over_w": (float(l0) - float(l1)) / w,
         "theta_thin_deg": float(t0), "theta_w_deg": float(t1)}
    if a == b:
        r["formula_shorter"] = sym_formula(a, 0.0, turn) - sym_formula(a, w, turn)
    return r


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な値 ----
    m = shorten(1.0, 1.0, 0.4)
    m["formula_2w"] = 0.8
    m["misread_w"] = 0.4
    m["shorter_minus_misread"] = m["shorter_m"] - 0.4
    base = shorten(A_IN, B_OUT, 0.4)
    base["minus_2w"] = base["shorter_m"] - 0.8
    t60 = shorten(1.0, 1.0, 0.4, turn=60.0)
    out["main"] = {"square_1x1": m, "base_corner_1x14": base, "turn60_1x1": t60}

    # ---- 確かめ：幅0.1〜0.9m ----
    rows = []
    for k in range(1, 10):
        w = round(0.1 * k, 1)
        s = shorten(1.0, 1.0, w); b = shorten(A_IN, B_OUT, w); g = shorten(1.0, 1.0, w, turn=60.0)
        rows.append({"w": w, "sq_shorter": s["shorter_m"], "sq_formula_2w": 2 * w, "sq_minus_2w": s["shorter_m"] - 2 * w,
                     "sq_theta_w_deg": s["theta_w_deg"],
                     "base_lmax_w": b["lmax_w"], "base_shorter": b["shorter_m"], "base_shorter_over_w": b["shorter_over_w"],
                     "base_theta_w_deg": b["theta_w_deg"],
                     "t60_lmax_w": g["lmax_w"], "t60_shorter": g["shorter_m"], "t60_formula": g["formula_shorter"],
                     "t60_shorter_over_w": g["shorter_over_w"]})
    out["check_width"] = rows
    out["check_width_sq_max_abs_minus_2w"] = max(abs(r["sq_minus_2w"]) for r in rows)
    out["check_width_base_over_w_range"] = [min(r["base_shorter_over_w"] for r in rows), max(r["base_shorter_over_w"] for r in rows)]
    out["check_width_t60_max_abs_minus_formula"] = max(abs(r["t60_shorter"] - r["t60_formula"]) for r in rows)
    out["run_note"] = "乱数を使わない場面（field_check だけ場の種2409で場を作る）"

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "main_three_corners.csv", [{k: r[k] for k in ("a", "b", "turn_deg", "w", "lmax_thin", "lmax_w", "shorter_m", "shorter_over_w", "theta_thin_deg", "theta_w_deg")}
          for r in (m, base, t60)])
    wcsv(DATA / "shorter_by_width.csv", rows)

    thetas = np.round(np.arange(10.0, 80.0 + 1e-9, 0.5), 1)
    env_rows = [{"theta_deg": float(x), "env_thin": float(env(x, 1.0, 1.0, 0.0)), "env_w04": float(env(x, 1.0, 1.0, 0.4))} for x in thetas]
    wcsv(DATA / "env_by_angle.csv", env_rows)

    # ---- 図1：向きごとの置ける長さ（細い板と幅0.4m の棚） ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(thetas, [r["env_thin"] for r in env_rows], color=BLUE, lw=2, label="細い板（幅0）")
    ax.plot(thetas, [r["env_w04"] for r in env_rows], color=ORANGE, lw=2, label="幅0.4m の棚")
    ax.annotate("", xy=(45, m["lmax_w"]), xytext=(45, m["lmax_thin"]), arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
    ax.text(46.5, (m["lmax_w"] + m["lmax_thin"]) / 2 + 0.12, f"{m['shorter_m']:.6f}m 短い（幅0.4m の2倍）", va="center", fontsize=9,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.text(45, m["lmax_thin"] + 0.12, f"{m['lmax_thin']:.6f}m", ha="center", va="bottom", fontsize=9, color=BLUE)
    ax.text(45, m["lmax_w"] - 0.12, f"{m['lmax_w']:.6f}m", ha="center", va="top", fontsize=9, color=ORANGE)
    ax.set_xlim(0, 90); ax.set_ylim(0, 6.5); ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel("回る途中の向き θ（入る通路の向きから測った度）"); ax.set_ylabel("その向きで置ける最も長い長さ（m）")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("幅1m どうしの直角の角：棚の幅0.4m で上限は0.8m 下がる")
    save(fig, f"a{NO}_env_thin_vs_shelf.png", SRC + "。長い辺を内側の角に当てた置き方")

    # ---- 図2：物の幅と短くなる長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xw = [r["w"] for r in rows]
    ax.plot(xw, [r["t60_shorter"] for r in rows], "^-", color=GREEN, ms=5, label="1m と1m、曲がる角度60°")
    ax.plot(xw, [r["base_shorter"] for r in rows], "s-", color=ORANGE, ms=5, label="基準の角（1.0m と1.4m、直角）")
    ax.plot(xw, [r["sq_shorter"] for r in rows], "o-", color=BLUE, ms=5, label="1m と1m、直角（式どおり 2×幅）")
    ax.plot([0, 1.0], [0, 1.0], color=GRAY, lw=1, ls=":", label="読み違い：幅と同じだけ短い")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 3.3)
    ax.set_xlabel("物の幅（m）"); ax.set_ylabel("細い板の上限より短くなる長さ（m）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("短くなる長さは直角の角で幅の2倍ほど、曲がる角度60°では約3.5倍")
    save(fig, f"a{NO}_shorter_by_width.png", SRC)

    # ---- 図3：幅0.4m の棚で短くなる長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = ["読み違い\n（幅の分だけ）", "1m と1m\n直角", "基準の角\n（1.0m と1.4m、直角）", "1m と1m\n曲がる角度60°"]
    v = [0.4, m["shorter_m"], base["shorter_m"], t60["shorter_m"]]
    ax.bar(range(4), v, color=[GRAY, BLUE, ORANGE, GREEN], width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.03, f"{vv:.6f}m" if i else "0.4m", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel("細い板の上限より短くなる長さ（m）")
    ax.set_title("幅0.4m の棚：細い板の上限から引く長さ")
    save(fig, f"a{NO}_shelf_04_bars.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
