"""2678 音の長さの平均が同じ0.8秒でも、3秒の長い音が少しまざると、新しい音を鳴らさない決まりで消える割合はどれだけ変わるのか？（同時に鳴る音）

企画157の共通の場（場の種2673）：1秒に40・上限32・新しい音を鳴らさない決まり・10,000場面。
np.random.default_rng(2678) で来た音と同じ形の一様乱数を1回引き、share 未満の音を長さ3.0秒にする。
ほかの音は共通の場の長さに c＝(0.8−share×3)÷(1−share)÷0.8 を掛けて0.1〜3秒に収める（平均がほぼ0.8秒のまま）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, loss_formula, field_check, FIELD_EXPECTED, RES, DATA, save,
                    DUR_MEAN, DUR_RANGE, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2678
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空のゲームの効果音、企画157の共通の場（乱数 seed 2673、長い音の置き方は seed {NO}）"
LONG = 3.0


def mixed_dur(dur, u, share):
    c = (DUR_MEAN - share * LONG) / (1 - share) / DUR_MEAN
    lng = u < share
    return np.where(lng, LONG, np.clip(dur * c, *DUR_RANGE)), lng, c


def run(t, dur, cnt, limit, lng=None):
    o = simulate(t, dur, limit, "drop", imp=lng)
    dm = float(dur[cnt].mean())
    r = {"limit": limit, "dur_mean": dm, "dur_sd": float(dur[cnt].std()), "loss_pct": float(loss_pct(o)),
         "formula_pct": loss_formula(limit, 40 * dm) * 100}
    if lng is not None and o["n_imp"].sum() > 0:
        r["long_share_pct"] = float(o["n_imp"].sum() / o["n"].sum() * 100)
        r["loss_long_pct"] = float(o["lost_imp"].sum() / o["n_imp"].sum() * 100)
        r["loss_short_pct"] = float((o["lost"].sum() - o["lost_imp"].sum()) / (o["n"].sum() - o["n_imp"].sum()) * 100)
    return r, o


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    t, cnt = F["t"], np.isfinite(F["t"]) & (F["t"] >= 0)
    u = np.random.default_rng(NO).random(t.shape)
    print("field", round(time.time() - t0, 1))

    rows, keep = [], {}
    base, ob = run(t, F["dur"], cnt, 32)
    rows.append(dict(variant="共通の場（長い音を足さない）", share_pct=0.0, c=1.0, **base))
    keep["base"] = ob
    for share in (0.02, 0.05, 0.10):
        d, lng, c = mixed_dur(F["dur"], u, share)
        r, o = run(t, d, cnt, 32, lng)
        rows.append(dict(variant=f"3秒の音{share * 100:.0f}%", share_pct=share * 100, c=c, **r))
        if share == 0.05:
            keep["mix5"], d5, lng5 = o, d, lng
        print("share", share, round(time.time() - t0, 1))
    const = np.where(np.isfinite(t), DUR_MEAN, DUR_MEAN)
    r, _ = run(t, const, cnt, 32)
    rows.append(dict(variant="どの音も0.8秒", share_pct=0.0, c=None, **r))
    print("const", round(time.time() - t0, 1))
    for row in rows:
        row["diff_from_base_pt"] = row["loss_pct"] - base["loss_pct"]
        row["sim_minus_formula_pt"] = row["loss_pct"] - row["formula_pct"]

    lim = []
    for K in (24, 40):
        a, _ = run(t, F["dur"], cnt, K)
        b, _ = run(t, d5, cnt, K, lng5)
        lim.append({"limit": K, "base_loss_pct": a["loss_pct"], "base_formula_pct": a["formula_pct"],
                    "mix5_loss_pct": b["loss_pct"], "mix5_formula_pct": b["formula_pct"], "diff_pt": b["loss_pct"] - a["loss_pct"]})
        print("K", K, round(time.time() - t0, 1))
    m5 = rows[2]
    lim.insert(1, {"limit": 32, "base_loss_pct": base["loss_pct"], "base_formula_pct": base["formula_pct"],
                   "mix5_loss_pct": m5["loss_pct"], "mix5_formula_pct": m5["formula_pct"], "diff_pt": m5["diff_from_base_pt"]})

    sb = keep["base"]["lost"] / keep["base"]["n"] * 100
    s5 = keep["mix5"]["lost"] / keep["mix5"]["n"] * 100
    ds = s5 - sb
    out["main"] = {"base": rows[0], "mix5": m5, "diff_pt": m5["diff_from_base_pt"],
                   "scene_diff_pt_mean": float(ds.mean()), "scene_diff_pt_q10": float(np.quantile(ds, 0.1, method="inverted_cdf")),
                   "scene_diff_pt_q90": float(np.quantile(ds, 0.9, method="inverted_cdf")),
                   "scene_mix5_higher_pct": float((ds > 0).mean() * 100)}
    out["variants"] = rows
    out["by_limit"] = lim

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rs, ks):
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(ks) + "\n")
            for x in rs:
                f.write(",".join("" if x.get(k) is None else (f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "variants.csv", rows, ["variant", "share_pct", "c", "dur_mean", "dur_sd", "loss_pct", "formula_pct", "diff_from_base_pt",
                                      "sim_minus_formula_pt", "loss_long_pct", "loss_short_pct"])
    wcsv(RES / "by_limit.csv", lim, ["limit", "base_loss_pct", "base_formula_pct", "mix5_loss_pct", "mix5_formula_pct", "diff_pt"])
    # 長さの分かれ方（数えた音、0.1秒ごと）
    bins = np.round(np.arange(0.1, 3.0001 + 0.1, 0.1), 1)
    hb, _ = np.histogram(F["dur"][cnt], bins=bins)
    h5, _ = np.histogram(d5[cnt], bins=bins)
    with open(DATA / "dur_hist.csv", "w", encoding="utf-8") as f:
        f.write("from_s,to_s,base_count,mix5_count\n")
        for i in range(len(hb)):
            f.write(f"{bins[i]:.1f},{bins[i + 1]:.1f},{hb[i]},{h5[i]}\n")

    # ---- 図1：長さの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    mid = (bins[:-1] + bins[1:]) / 2
    tot = cnt.sum()
    ax.bar(mid - 0.022, hb / tot * 100, width=0.044, color=BLUE, label=f"共通の場（平均{base['dur_mean']:.3f}秒）")
    ax.bar(mid + 0.022, h5 / tot * 100, width=0.044, color=ORANGE, label=f"3秒の音5%をまぜる（平均{m5['dur_mean']:.3f}秒）")
    ax.set_xlabel("1つの音の長さ（秒、0.1秒ごと。3秒の音は右端の組）"); ax.set_ylabel("数えた音のうちの割合（%）")
    ax.set_xlim(0, 3.1); ax.legend(frameon=False, fontsize=9)
    ax.set_title("平均はほぼ同じで、形だけが違う2つの長さ")
    save(fig, f"a{NO}_dur_shape.png", SRC)

    # ---- 図2：置き方ごとの消える割合と式の値 ----
    order = [rows[4], rows[0], rows[1], rows[2], rows[3]]
    labs = ["どの音も\n0.8秒", "共通の場", "3秒の音\n2%", "3秒の音\n5%", "3秒の音\n10%"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xx = np.arange(len(order))
    v = [r["loss_pct"] for r in order]
    ax.bar(xx, v, color=[GRAY, BLUE, LIGHT, ORANGE, LIGHT], width=0.6, label="シミュレーション（10,000場面）")
    ax.plot(xx, [r["formula_pct"] for r in order], "o", color=INK, ms=5, label="式：席がないと帰る待ちの式（平均だけで決まる）")
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.3, f"{vv:.3f}%", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("鳴らずに消えた音の割合（%）"); ax.set_ylim(0, max(v) * 1.25)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(facecolor=LIGHT, label="棒：シミュレーション（10,000場面）"),
                       Line2D([], [], marker="o", color=INK, ls="", label="点：席がないと帰る待ちの式（平均だけで決まる）")],
              frameon=False, fontsize=9, loc="upper left")
    ax.set_title("長さの形を変えても、消える割合はほとんど変わらない")
    save(fig, f"a{NO}_loss_by_shape.png", SRC + "。1秒に40・上限32・新しい音を鳴らさない決まり")

    # ---- 図3：上限ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = [r["limit"] for r in lim]
    ax.plot(xs, [r["base_loss_pct"] for r in lim], "o-", color=BLUE, label="共通の場")
    ax.plot(xs, [r["mix5_loss_pct"] for r in lim], "s--", color=ORANGE, label="3秒の音5%をまぜる")
    for r in lim:
        ax.text(r["limit"] + 0.5, r["base_loss_pct"] + 0.8, f"差 {r['diff_pt']:+.3f}pt", fontsize=9)
    ax.set_xticks(xs); ax.set_xlabel("同時に鳴らせる数の上限"); ax.set_ylabel("鳴らずに消えた音の割合（%）")
    ax.set_ylim(0, max(r["base_loss_pct"] for r in lim) * 1.15); ax.set_xlim(22, 44); ax.legend(frameon=False, fontsize=9)
    ax.set_title("上限24・32・40 のどれでも、2本の線はほぼ重なる")
    save(fig, f"a{NO}_by_limit.png", SRC + "。1秒に40・新しい音を鳴らさない決まり")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
