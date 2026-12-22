"""2707 送る量が10分ごとに平均の1.5倍と0.5倍を行き来すると、1時間の平均の量から見込んだ届く割合は、
本当の届く割合より何ポイント高いのか？（送信のぶつかり）

make_swing(2707)（1,000台、0〜10分が1.5倍、10〜20分が0.5倍…、20時間）。好きな時に送る、送り直しなし。
「平均から見込んだ届く割合」＝e^(−2×0.16667)＝71.653%（1時間の平均の量で式に入れた値）。
本当の届く割合の目安＝(1.5×e^(−2×1.5G)＋0.5×e^(−2×0.5G))÷2。
確かめ（場を作り直す。seed=270700+k、20時間）：k=1 1.2倍と0.8倍、k=2 1.8倍と0.2倍、k=3 1分ごとに1.5倍と0.5倍、
k=4・5 主な場の作り直し。行き来のない場（1.0倍）は共通の場（場の種2697）の値を使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_swing, collide, field_check, FIELD_EXPECTED, round_half_up, MSG_MS, N_DEV,
                    RATE_PER_MIN, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2707
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の、たくさんの機器が1つの通り道へ短い知らせを送る場（企画159、送る量の行き来の種{NO}）"
R = round_half_up
G = N_DEV * RATE_PER_MIN / 60000 * MSG_MS


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def formula_true(hi, lo, g=G):
    return (hi * np.exp(-2 * hi * g) + lo * np.exp(-2 * lo * g)) / (hi + lo) * 100


def measure(S, hi, lo, seg_min, seed):
    ok = np.concatenate([~collide(t) for t in S])
    pred = np.exp(-2 * G) * 100
    seg_ms = seg_min * 60000.0
    hi_ok = hi_n = lo_ok = lo_n = 0
    for t in S:
        h = ~collide(t); is_hi = (np.floor(t / seg_ms).astype(np.int64) % 2) == 0
        hi_ok += int(h[is_hi].sum()); hi_n += int(is_hi.sum()); lo_ok += int(h[~is_hi].sum()); lo_n += int((~is_hi).sum())
    return {"seed": seed, "hi": hi, "lo": lo, "seg_min": seg_min, "hours": len(S), "n_msg": int(len(ok)),
            "pred_from_mean_pct": pred, "sim_pct": ok.mean() * 100, "gap_pt": pred - ok.mean() * 100,
            "formula_true_pct": formula_true(hi, lo), "formula_gap_pt": pred - formula_true(hi, lo),
            "hi_seg_deliv_pct": hi_ok / hi_n * 100, "lo_seg_deliv_pct": lo_ok / lo_n * 100 if lo_n else None,
            "formula_hi_seg_pct": np.exp(-2 * hi * G) * 100, "formula_lo_seg_pct": np.exp(-2 * lo * G) * 100,
            "hi_seg_msg_share_pct": hi_n / (hi_n + lo_n) * 100,
            "mean_of_seg_rates_pct": (hi_ok / hi_n + (lo_ok / lo_n if lo_n else 0)) / 2 * 100}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    S = make_swing(NO)
    m = measure(S, 1.5, 0.5, 10, NO)
    # 1分ごとの届く割合（20時間の平均）と知らせの数
    per_min = []
    okm = np.zeros(60, np.int64); nm = np.zeros(60, np.int64)
    for t in S:
        c = ~collide(t); mi = np.floor(t / 60000).astype(np.int64)
        okm += np.bincount(mi[c], minlength=60); nm += np.bincount(mi, minlength=60)
    for k in range(60):
        okc, n = int(okm[k]), int(nm[k])
        per_min.append({"minute": k, "n_msg_per_hour": n / len(S), "deliv_pct": okc / n * 100})
    out["main"] = m

    rows = []
    # 行き来なし（共通の場）
    ok0 = np.concatenate([~collide(r["t"]) for r in F])
    rows.append({"seed": 2697, "hi": 1.0, "lo": 1.0, "seg_min": 0, "hours": len(F), "n_msg": int(len(ok0)),
                 "pred_from_mean_pct": np.exp(-2 * G) * 100, "sim_pct": ok0.mean() * 100,
                 "gap_pt": np.exp(-2 * G) * 100 - ok0.mean() * 100, "formula_true_pct": np.exp(-2 * G) * 100,
                 "formula_gap_pt": 0.0})
    for k, hi, lo, seg in [(1, 1.2, 0.8, 10), (2, 1.8, 0.2, 10), (3, 1.5, 0.5, 1), (4, 1.5, 0.5, 10), (5, 1.5, 0.5, 10)]:
        rows.append(measure(make_swing(NO * 100 + k, hi=hi, lo=lo, seg_min=seg), hi, lo, seg, NO * 100 + k))
    out["robust"] = rows

    # 式の目安の曲線（行き来の大きさ a：hi=1+a、lo=1−a）
    curve = [{"amp": a, "hi": 1 + a, "lo": 1 - a, "formula_gap_pt": np.exp(-2 * G) * 100 - formula_true(1 + a, 1 - a)}
             for a in np.round(np.arange(0, 0.951, 0.05), 2)]

    keys = ["seed", "hi", "lo", "seg_min", "hours", "n_msg", "pred_from_mean_pct", "sim_pct", "gap_pt", "formula_true_pct", "formula_gap_pt"]
    wcsv(RES / "robust.csv", [{k: x[k] for k in keys} for x in [m] + rows])
    wcsv(RES / "per_minute.csv", per_min)
    wcsv(DATA / "formula_gap_curve.csv", curve)

    # ---- 図1：1分ごとの届く割合 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    mins = np.array([r["minute"] for r in per_min]); dv = np.array([r["deliv_pct"] for r in per_min])
    ax.bar(mins + 0.5, dv, width=0.9, color=[ORANGE if (k // 10) % 2 == 0 else BLUE for k in mins])
    ax.axhline(m["pred_from_mean_pct"], color=INK, ls="--", lw=1.2, label=f"平均の量から見込んだ割合 {m['pred_from_mean_pct']:.3f}%")
    ax.axhline(m["sim_pct"], color=INK, ls=":", lw=1.6, label=f"20時間まとめた本当の届く割合 {m['sim_pct']:.3f}%")
    ax.legend(fontsize=9, frameon=True, framealpha=0.95, loc="lower right")
    ax.set_xlim(0, 61); ax.set_ylim(0, 100); ax.set_xticks(range(0, 61, 10))
    ax.set_xlabel("1時間の中の分（橙＝1.5倍の10分、青＝0.5倍の10分）"); ax.set_ylabel("届く割合（%、20時間の平均）")
    ax.set_title("多い10分は約61%、少ない10分は約85%が届く")
    save(fig, f"a{NO}_per_minute.png", SRC + "。1,000台・平均1分に1回・20時間")

    # ---- 図2：行き来の大きさと差 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot([c["amp"] for c in curve], [c["formula_gap_pt"] for c in curve], "--", color=GRAY, label="目安（でたらめに送る場の式）")
    pts = [rows[0], rows[1], m, rows[2]]
    ax.plot([p["hi"] - 1 for p in pts], [p["gap_pt"] for p in pts], "o", color=ORANGE, label="数えた値（10分ごと）")
    ax.plot([rows[3]["hi"] - 1], [rows[3]["gap_pt"]], "s", color=BLUE, label="数えた値（1分ごと）")
    offs = {1.0: (8, 10), 1.2: (-20, 12), 1.5: (-80, 8), 1.8: (-95, 4)}
    for p in pts:
        lbl = "行き来なし" if p["hi"] == 1.0 else f"{p['hi']}倍と{p['lo']}倍"
        ax.annotate(f"{lbl}\n{p['gap_pt']:.3f}ポイント", (p["hi"] - 1, p["gap_pt"]), textcoords="offset points",
                    xytext=offs[p["hi"]], fontsize=8.5)
    ax.set_xlim(-0.05, 1.0); ax.set_ylim(-1, 16)
    ax.set_xlabel("行き来の大きさ（多い時間が平均の何倍か − 1）"); ax.set_ylabel("見込み − 本当の届く割合（ポイント）")
    ax.set_title("行き来が大きいほど、平均の量からの見込みは高すぎる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_gap_by_swing.png", SRC + "。行き来なしは共通の場（場の種2697）")

    # ---- 図3：知らせの数で重みをつける ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    lab = ["多い10分\n（知らせの75%）", "少ない10分\n（知らせの25%）", "20時間まとめた\n本当の届く割合", "平均の量から\n見込んだ割合"]
    val = [m["hi_seg_deliv_pct"], m["lo_seg_deliv_pct"], m["sim_pct"], m["pred_from_mean_pct"]]
    b = ax.bar(lab, val, color=[ORANGE, BLUE, GRAY, LIGHT], width=0.55)
    for bb, v in zip(b, val):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.3f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 100); ax.set_ylabel("届く割合（%）")
    ax.set_title("届きにくい10分に知らせが多いので、全体は多い10分に引っぱられる")
    save(fig, f"a{NO}_weighted.png", SRC + "。20時間")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({"all_equal": out["field_check"]["all_equal"], "sim": R(m["sim_pct"], 3), "gap": R(m["gap_pt"], 3),
                      "sec": round(time.time() - t0, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
