"""2417 通路の角が直角でなく120度に開いていると、平らに回して運べる長さは何m延びるのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。「120度に開いている」＝2つの通路の向きの間の角が120°で、曲がる角度 γ＝60°。
a＝b＝1.0m の角で、γ＝90°（直角）と γ＝60°の平らに回して通れる長さの上限 lmax を、
細い板（w＝0、主）と幅0.4m の板（従）で比べ、基準の角（1.0m・1.4m）での5,000個の通れる数も並べる。
比べる式：a＝b なら向き θ＝γ/2 で最も狭く、上限＝2(a − w cos(γ/2))/sin(γ/2)（細い板は 2a/sin(γ/2)）。
この場面は場面の乱数を使わない（場面の種2417は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lmax, env, field_check, FIELD_EXPECTED, A_IN, B_OUT,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2417）。企画135の共通の場、乱数 seed 2409"


def sym_formula(a, w, turn):
    """a＝b の角の上限（式）：2(a − w cos(γ/2))/sin(γ/2)"""
    h = np.radians(turn / 2)
    return 2 * (a - w * np.cos(h)) / np.sin(h)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L, w, t = make_field()

    # ---- 主な比べ：a＝b＝1.0m、γ＝90°と60° ----
    main = {}
    for key, ww in [("stick", 0.0), ("w04", 0.4)]:
        l90, th90 = lmax(1.0, 1.0, ww, turn=90, return_theta=True)
        l60, th60 = lmax(1.0, 1.0, ww, turn=60, return_theta=True)
        main[key] = {"w": ww, "lmax_90": float(l90), "lmax_60": float(l60), "gain": float(l60 - l90),
                     "gain_pct": float(100 * (l60 / l90 - 1)),
                     "theta_90": float(th90), "theta_60": float(th60),
                     "formula_90": float(sym_formula(1.0, ww, 90)), "formula_60": float(sym_formula(1.0, ww, 60)),
                     "grid_minus_formula_90": float(l90 - sym_formula(1.0, ww, 90)),
                     "grid_minus_formula_60": float(l60 - sym_formula(1.0, ww, 60))}
    lb90 = lmax(A_IN, B_OUT, w, turn=90); lb60 = lmax(A_IN, B_OUT, w, turn=60)
    p90 = L <= lb90; p60 = L <= lb60
    main["base_corner"] = {"a": A_IN, "b": B_OUT, "pass_90": int(p90.sum()), "pass_60": int(p60.sum()),
                           "gain_n": int(p60.sum() - p90.sum()), "pass_90_not_60": int((p90 & ~p60).sum()),
                           "pass_60_not_90": int((p60 & ~p90).sum()), "w_of_pass_90_not_60_min": float(w[p90 & ~p60].min()),
                           "stick_90": float(lmax(A_IN, B_OUT, 0.0, turn=90)), "stick_60": float(lmax(A_IN, B_OUT, 0.0, turn=60))}
    # 式で、延びが0になる物の幅（a＝b＝1.0m）：2(1−w c60)/s60 ＝ 2(1−w c90)/s90 を w について解く
    h60, h90 = np.radians(30), np.radians(45)
    main["w_gain_zero_formula"] = float((2 / np.sin(h60) - 2 / np.sin(h90)) / (2 / np.tan(h60) - 2 / np.tan(h90)))
    main["pocket_depth_90"] = float(1.0 / np.cos(np.radians(45))); main["pocket_depth_60"] = float(1.0 / np.cos(np.radians(30)))
    out["main"] = main
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ1：開き100〜150°（曲がる角度80〜30°）と直角 ----
    by_open = []
    for op in [90, 100, 110, 120, 130, 140, 150]:
        g = 180 - op
        s = float(lmax(1.0, 1.0, 0.0, turn=g)); b4 = float(lmax(1.0, 1.0, 0.4, turn=g))
        pb = int((L <= lmax(A_IN, B_OUT, w, turn=g)).sum())
        by_open.append({"opening_deg": op, "turn_deg": g, "stick": s, "stick_formula": float(sym_formula(1.0, 0.0, g)),
                        "w04": b4, "w04_formula": float(sym_formula(1.0, 0.4, g)),
                        "stick_gain_vs_90": s - main["stick"]["lmax_90"], "w04_gain_vs_90": b4 - main["w04"]["lmax_90"],
                        "base_pass_n": pb})
    out["by_opening"] = by_open

    # ---- 確かめ2：幅の組を変える（細い板と幅0.4m） ----
    by_pair = []
    for a, b in [(1.0, 1.0), (1.0, 1.4), (0.9, 1.5), (0.8, 1.8), (1.2, 1.2)]:
        r = {"a": a, "b": b}
        for key, ww in [("stick", 0.0), ("w04", 0.4)]:
            v90 = float(lmax(a, b, ww, turn=90)); v60 = float(lmax(a, b, ww, turn=60))
            r[f"{key}_90"] = v90; r[f"{key}_60"] = v60; r[f"{key}_gain"] = v60 - v90
        r["pass_90"] = int((L <= lmax(a, b, w, turn=90)).sum()); r["pass_60"] = int((L <= lmax(a, b, w, turn=60)).sum())
        by_pair.append(r)
    out["by_pair"] = by_pair

    # ---- 確かめ3：物の幅0〜0.8m（a＝b＝1.0m） ----
    by_w = []
    for ww in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]:
        v90 = float(lmax(1.0, 1.0, ww, turn=90)); v60 = float(lmax(1.0, 1.0, ww, turn=60))
        by_w.append({"w": ww, "lmax_90": v90, "lmax_60": v60, "gain": v60 - v90,
                     "formula_gain": float(sym_formula(1.0, ww, 60) - sym_formula(1.0, ww, 90))})
    out["by_width"] = by_w
    out["max_abs_grid_minus_formula"] = float(max([abs(r["stick"] - r["stick_formula"]) for r in by_open] +
                                                  [abs(r["w04"] - r["w04_formula"]) for r in by_open] +
                                                  [abs(r["gain"] - r["formula_gain"]) for r in by_w]))
    # 幅で分けた基準の角の通れる数
    by_wbin = []
    edges = np.round(np.arange(0.3, 1.01, 0.1), 2)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (w >= lo - 1e-9) & ((w < hi - 1e-9) if hi < 1.0 else (w <= hi + 1e-9))
        by_wbin.append({"w_from": float(lo), "w_to": float(hi), "n": int(m.sum()),
                        "pass_90": int((p90 & m).sum()), "pass_60": int((p60 & m).sum())})
    out["base_by_width_bin"] = by_wbin
    out["sec"] = round(time.time() - t0, 2)

    # ---- 書き出し ----
    with open(RES / "a2417_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "sec"}, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_opening.csv", by_open)
    wcsv(RES / "by_pair.csv", by_pair)
    wcsv(RES / "by_width.csv", by_w)
    wcsv(RES / "base_by_width_bin.csv", by_wbin)
    rows = []
    for g in (90, 60):
        th = np.round(np.arange(1.0, g - 0.5, 0.5), 3)
        for x in th:
            rows.append({"turn_deg": g, "theta_deg": float(x), "theta_over_turn": float(x / g),
                         "env_stick": float(env(x, 1.0, 1.0, 0.0, g)), "env_w04": float(env(x, 1.0, 1.0, 0.4, g))})
    wcsv(DATA / "env_curves.csv", rows)

    # ---- 図1：向きごとに置ける長さ（細い板と幅0.4m、直角と開き120°） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, key, ttl in [(axes[0], "env_stick", "細い板（幅0）"), (axes[1], "env_w04", "幅0.4m の板")]:
        for g, col, lab in [(90, BLUE, "直角（曲がる角度90°）"), (60, ORANGE, "開き120°（曲がる角度60°）")]:
            rr = [r for r in rows if r["turn_deg"] == g]
            ax.plot([r["theta_over_turn"] for r in rr], [r[key] for r in rr], color=col, lw=2, label=lab)
            v = main["stick" if key == "env_stick" else "w04"][f"lmax_{g}"]
            ax.axhline(v, color=col, lw=0.8, ls="--")
            ax.text(0.98, v - 0.1, f"いちばん狭い所 {v:.3f}m", color=col, fontsize=8.5, ha="right", va="top")
        ax.set_ylim(0, 8); ax.set_xlim(0, 1)
        ax.set_xlabel("曲がる途中の向き（曲がる角度に対する割合）"); ax.set_title(ttl)
    axes[0].set_ylabel("その向きで置ける最も長い長さ（m）")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper center")
    fig.suptitle("通路の幅1.0m どうしの角：どちらも曲がる途中の真ん中の向きで最も狭い", y=1.02)
    save(fig, "a2417_env_curves.png", SRC + "。破線はいちばん狭い所（平らに回して通れる長さの上限）")

    # ---- 図2：開きの角度ごとの上限と5,000個の通れる数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ops = [r["opening_deg"] for r in by_open]
    ax = axes[0]
    ax.plot(ops, [r["stick"] for r in by_open], "o-", color=BLUE, label="細い板")
    ax.plot(ops, [r["w04"] for r in by_open], "s-", color=ORANGE, label="幅0.4m の板")
    for r in by_open:
        if r["opening_deg"] in (90, 120):
            ax.text(r["opening_deg"] + 1.5, r["stick"] - 0.05, f"{r['stick']:.3f}", fontsize=8.5, color=BLUE, va="top")
            ax.text(r["opening_deg"] + 1.5, r["w04"] - 0.05, f"{r['w04']:.3f}", fontsize=8.5, color=ORANGE, va="top")
    ax.set_ylim(0, None); ax.set_xticks(ops)
    ax.set_xlabel("2つの通路の向きの間の角（開き、度）"); ax.set_ylabel("平らに回して通れる長さの上限（m）")
    ax.set_title("通路の幅1.0m どうし"); ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    pbn = [r["base_pass_n"] for r in by_open]
    ax.bar(ops, pbn, width=6, color=[ORANGE if o == 120 else (BLUE if o == 90 else LIGHT) for o in ops])
    for o, v in zip(ops, pbn):
        ax.text(o, v + 40, f"{v:,}", ha="center", fontsize=8.5)
    ax.set_ylim(0, 5000); ax.set_xticks(ops)
    ax.set_xlabel("2つの通路の向きの間の角（開き、度）"); ax.set_ylabel("5,000個のうち通れる数")
    ax.set_title("基準の角（1.0m・1.4m）の5,000個")
    fig.suptitle("開くほど上限は延び、通れる数も増える", y=1.02)
    save(fig, "a2417_by_opening.png", SRC + "。開き90°が直角の角")

    # ---- 図3：物の幅ごとの延び ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ws = [r["w"] for r in by_w]
    ax.bar(ws, [r["gain"] for r in by_w], width=0.04, color=[BLUE if x == 0 else (ORANGE if x == 0.4 else LIGHT) for x in ws],
           label="向きを変えて探した上限の差")
    ax.plot(ws, [r["formula_gain"] for r in by_w], "o", color=INK, ms=4, label="式：2(1 − w cos(γ/2))/sin(γ/2) の差")
    for x, r in zip(ws, by_w):
        yy = r["gain"] + 0.06 if r["gain"] >= 0 else r["gain"] - 0.06
        ax.text(x, yy, f"{r['gain']:.3f}", ha="center", va="bottom" if r["gain"] >= 0 else "top", fontsize=7.5, rotation=90)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(ws); ax.set_xticklabels([f"{x:g}" for x in ws], fontsize=8.5)
    ax.set_ylim(min(r["gain"] for r in by_w) - 0.25, max(r["gain"] for r in by_w) * 1.3)
    ax.set_xlabel("物の幅 w（m）"); ax.set_ylabel("開き120°で延びる長さ（m）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("幅のある物ほど延びは小さく、幅0.8m を超えると逆に短くなる（通路の幅1.0m どうし）", fontsize=11.5)
    save(fig, "a2417_gain_by_width.png", SRC)
    print("done", out["sec"])


if __name__ == "__main__":
    main()
