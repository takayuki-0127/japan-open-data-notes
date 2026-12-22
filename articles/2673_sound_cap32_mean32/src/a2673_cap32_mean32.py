"""2673 1秒に40の音が来て1つ平均0.8秒鳴る場面では、同時に鳴る数の平均は32なのに、上限32では鳴らずに消える音は何%なのか？（同時に鳴る音）

企画157の共通の場（場の種2673）のまま、上限32・新しい音を鳴らさない決まりで10,000場面を流し、鳴らずに消えた音の割合を数える。
比べる式は席がないと帰る待ちの式（上限32、a＝40×長さの平均）。
確かめ：上限16〜64、場を作り直す（種 267301〜267303）、ならしなし、長さのばらつき（対数のばらつき0.25・1.0）。
場面のくり返しの乱数（長さのばらつきを変える確かめの z）は記事の番号2673を種にする。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, scene_pct, loss_formula, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DUR_MEAN, DUR_RANGE, RATE)

NO = 2673
SRC = f"出典：作成者が置いた架空のゲームの効果音のデータ（記事{NO}、企画157の共通の場、乱数 seed 2673）"
R4 = lambda x: round_half_up(x, 4)


def counted(F):
    return np.isfinite(F["t"]) & (F["t"] >= 0)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    F = make_field()
    c = counted(F)
    dm = float(F["dur"][c].mean())
    a = RATE * dm
    o = simulate(F["t"], F["dur"], 32, "drop")
    sp = scene_pct(o)
    main_ = {
        "rate_per_s": RATE, "limit": 32, "dur_mean_s": dm, "offered_mean_a": a,
        "n_total": int(o["n"].sum()), "lost_total": int(o["lost"].sum()),
        "loss_pct": loss_pct(o), "formula_pct": loss_formula(32, a) * 100, "formula_pct_a32": loss_formula(32, 32.0) * 100,
        "sim_minus_formula_pt": loss_pct(o) - loss_formula(32, a) * 100,
        "scene_pct_mean": float(np.nanmean(sp)), "scene_pct_q10": float(q_inv(sp, 0.1)), "scene_pct_q50": float(q_inv(sp, 0.5)),
        "scene_pct_q90": float(q_inv(sp, 0.9)), "scene_pct_min": float(np.nanmin(sp)), "scene_pct_max": float(np.nanmax(sp)),
        "scene_zero_share_pct": float((sp == 0).mean() * 100),
        "lost_per_scene_mean": float(o["lost"].mean()), "n_per_scene_mean": float(o["n"].mean()),
    }
    out["main"] = main_
    np.savetxt(DATA / "scene_loss.csv", np.c_[np.arange(1, len(sp) + 1), o["n"], o["lost"], np.round(sp, 6)],
               delimiter=",", fmt=["%d", "%d", "%d", "%.6f"], header="scene,n,lost,loss_pct", comments="")

    # 上限を変える
    rows = []
    for K in range(16, 65, 4):
        oK = o if K == 32 else simulate(F["t"], F["dur"], K, "drop")
        rows.append({"limit": K, "loss_pct": loss_pct(oK), "formula_pct": loss_formula(K, a) * 100})
    out["by_limit"] = rows
    with open(RES / "by_limit.csv", "w") as f:
        f.write("limit,loss_pct,formula_pct\n")
        for r in rows:
            f.write(f"{r['limit']},{r['loss_pct']:.6f},{r['formula_pct']:.6f}\n")

    # 確かめ：場を作り直す・ならしなし・長さのばらつき
    rob = [{"case": "base", "loss_pct": loss_pct(o), "dur_mean_s": dm, "formula_pct": loss_formula(32, a) * 100}]
    del o
    for k in (1, 2, 3):
        G = make_field(seed=NO * 100 + k)
        cg = counted(G)
        og = simulate(G["t"], G["dur"], 32, "drop")
        d = float(G["dur"][cg].mean())
        rob.append({"case": f"refield_{NO * 100 + k}", "loss_pct": loss_pct(og), "dur_mean_s": d,
                    "formula_pct": loss_formula(32, RATE * d) * 100})
        del G, og
    G = make_field(warm=0.0)
    og = simulate(G["t"], G["dur"], 32, "drop")
    rob.append({"case": "no_warmup", "loss_pct": loss_pct(og), "dur_mean_s": float(G["dur"][counted(G)].mean()),
                "formula_pct": loss_formula(32, RATE * float(G["dur"][counted(G)].mean())) * 100})
    del G, og
    rng = np.random.default_rng(NO)
    z = rng.standard_normal(F["t"].shape)
    for sig in (0.25, 1.0):
        mu = np.log(DUR_MEAN) - sig ** 2 / 2
        d = np.clip(np.exp(mu + sig * z), *DUR_RANGE)
        og = simulate(F["t"], d, 32, "drop")
        dmm = float(d[c].mean())
        rob.append({"case": f"dur_logsd_{sig}", "loss_pct": loss_pct(og), "dur_mean_s": dmm,
                    "formula_pct": loss_formula(32, RATE * dmm) * 100})
        del d, og
    d = np.full_like(F["dur"], dm)
    og = simulate(F["t"], d, 32, "drop")
    rob.append({"case": "dur_all_equal_mean", "loss_pct": loss_pct(og), "dur_mean_s": dm, "formula_pct": loss_formula(32, a) * 100})
    del d, og, z
    out["robust"] = rob
    with open(RES / "robust.csv", "w") as f:
        f.write("case,loss_pct,dur_mean_s,formula_pct\n")
        for r in rob:
            f.write(f"{r['case']},{r['loss_pct']:.6f},{r['dur_mean_s']:.6f},{r['formula_pct']:.6f}\n")

    # 図1：上限ごとの消える割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    Ks = [r["limit"] for r in rows[:13]]
    ax.plot(Ks, [r["loss_pct"] for r in rows[:13]], "o-", color=BLUE, label="数えた値（10,000場面）")
    ax.plot(Ks, [r["formula_pct"] for r in rows[:13]], "--", color=ORANGE, label="席がないと帰る待ちの式")
    ax.axvline(a, color=GRAY, lw=1, ls=":")
    ax.text(a + 0.6, 45, f"同時に鳴る数の平均の見込み {a:.3f}\n（上限なし、40×{dm:.6f}）", fontsize=8.5, color=INK, va="top")
    ax.annotate(f"上限32：{main_['loss_pct']:.3f}%", (32, main_["loss_pct"]), (40, 20), fontsize=9.5,
                arrowprops=dict(arrowstyle="->", color=INK))
    ax.set_xlabel("同時に鳴らせる数の上限")
    ax.set_ylabel("鳴らずに消えた音の割合（%）")
    ax.set_ylim(0, None)
    ax.set_xticks(Ks)
    ax.set_title("平均が上限と同じ32でも、1割あまりが鳴らずに消える")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a2673_loss_by_limit.png", SRC + "。1秒に40、新しい音を鳴らさない決まり", y=-0.03)

    # 図2：場面ごとの消える割合
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.hist(sp, bins=np.arange(0, 26, 1), color=LIGHT, edgecolor=BLUE)
    ax.axvline(main_["loss_pct"], color=ORANGE, lw=1.5)
    ax.text(main_["loss_pct"] + 3.2, ax.get_ylim()[1] * 0.85, f"全場面を合わせて {main_['loss_pct']:.3f}%", color=ORANGE, fontsize=9)
    ax.set_xlabel("場面ごとの鳴らずに消えた音の割合（%、1場面＝10秒）")
    ax.set_ylabel("場面の数")
    ax.set_title("同じ置き方の10,000場面でも、消える割合は0%から25%近くまで振れる")
    save(fig, "a2673_scene_hist.png", SRC + "。上限32", y=-0.03)

    # 図3：確かめ
    labels = {"base": "共通の場", "refield_267301": "作り直し1", "refield_267302": "作り直し2", "refield_267303": "作り直し3",
              "no_warmup": "ならしなし", "dur_logsd_0.25": "ばらつき小\n（0.25）", "dur_logsd_1.0": "ばらつき大\n（1.0）",
              "dur_all_equal_mean": "長さを\nすべて同じに"}
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(rob))
    ax.bar(x - 0.2, [r["loss_pct"] for r in rob], 0.4, color=BLUE, label="数えた値")
    ax.bar(x + 0.2, [r["formula_pct"] for r in rob], 0.4, color=ORANGE, label="式（その置き方の長さの平均で）")
    for i, r in enumerate(rob):
        ax.text(i - 0.2, r["loss_pct"] + 0.2, f"{r['loss_pct']:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[r["case"]] for r in rob], fontsize=8.5)
    ax.set_ylabel("鳴らずに消えた音の割合（%）")
    ax.set_ylim(0, 18)
    ax.set_title("どの置き方でも式の値に近い（ならしなしは始めが空なので低い）", fontsize=12)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    save(fig, "a2673_robust.png", SRC + "。作り直しは seed 267301〜267303、長さのばらつきの乱数は seed 2673", y=-0.03)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a2673_main.json", "w") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["main"], ensure_ascii=False, indent=1))
    print("field all_equal", out["field_check"]["all_equal"], "sec", out["run_sec"])


if __name__ == "__main__":
    main()
