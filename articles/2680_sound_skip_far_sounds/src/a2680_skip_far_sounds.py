"""2680 遠い音（全体の4割）を鳴らさない決まりにすると、消える割合は何%から何%に下がり、それは上限を何個増やしたのと同じなのか？（同時に鳴る音）

企画157の共通の場（場の種2673）：1秒に40・上限32・新しい音を鳴らさない決まり・10,000場面。遠い音は共通の場の far（4割）。
遠い音の来た時刻を inf にして compact で詰め、近い音だけを上限32 で流す。
「上限を何個増やしたのと同じ」＝遠い音も鳴らす置き方で上限を33〜51 と流し、消える割合が近い音だけの値以下になる最小の上限−32。
確かめの遠い音2割・6割は np.random.default_rng(2680) の一様乱数で置き直す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, loss_formula, field_check, compact, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2680
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空のゲームの効果音、企画157の共通の場（乱数 seed 2673）"


def near_only(t, dur, far, limit):
    tn, dn = compact(np.where(far, np.inf, t), dur)
    o = simulate(tn, dn, limit)
    return o


def formula_equiv(target, a, k0=32, kmax=200):
    for k in range(k0, kmax + 1):
        if loss_formula(k, a) <= target:
            return k
    return None


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    t, dur = F["t"], F["dur"]
    cnt = np.isfinite(t) & (t >= 0)
    dm = float(dur[cnt].mean())
    print("field", round(time.time() - t0, 1))

    # 遠い音も鳴らす（共通の場）：上限32〜51
    sweep = []
    for K in range(32, 52):
        o = simulate(t, dur, K)
        sweep.append({"limit": K, "loss_pct": float(loss_pct(o)), "formula_pct": loss_formula(K, 40 * dm) * 100,
                      "lost_per_scene": float(o["lost"].mean())})
        if K == 32:
            base = o
        print("K", K, round(time.time() - t0, 1))
    base_pct = sweep[0]["loss_pct"]

    def summarize(far, limit, label):
        on = near_only(t, dur, far, limit)
        n_all = int(cnt.sum())
        n_near = int(on["n"].sum())
        near_dm = float(dur[cnt & ~far].mean())
        near_rate = n_near / n_all * 40
        r = {"variant": label, "limit": limit, "far_share_pct": (1 - n_near / n_all) * 100,
             "n_all": n_all, "n_near": n_near, "near_loss_pct": float(loss_pct(on)),
             "near_lost_per_scene": float(on["lost"].mean()),
             "all_view_not_played_pct": float((n_all - n_near + on["lost"].sum()) / n_all * 100),
             "near_rate_per_s": near_rate, "near_dur_mean": near_dm,
             "formula_near_pct": loss_formula(limit, near_rate * near_dm) * 100}
        r["formula_equiv_limit"] = formula_equiv(r["formula_near_pct"] / 100, 40 * dm, limit)
        r["formula_equiv_extra"] = r["formula_equiv_limit"] - limit
        return r, on

    m, on = summarize(F["far"], 32, "遠い音4割（共通の場の far）")
    m["base_loss_pct"] = base_pct
    eq = [s for s in sweep[1:] if s["loss_pct"] <= m["near_loss_pct"]]
    m["equiv_limit"] = eq[0]["limit"] if eq else None
    m["equiv_extra"] = m["equiv_limit"] - 32 if eq else None
    m["equiv_limit_loss_pct"] = eq[0]["loss_pct"] if eq else None
    prev = [s for s in sweep if s["limit"] == m["equiv_limit"] - 1][0]
    m["equiv_prev_limit"] = prev["limit"]
    m["equiv_prev_loss_pct"] = prev["loss_pct"]
    m["formula_base_pct"] = sweep[0]["formula_pct"]
    out["main"] = m
    with open(DATA / "scene_near.csv", "w", encoding="utf-8") as f:
        f.write("scene,n_all,lost_all_played,n_near,lost_near_only\n")
        for s in range(len(on["n"])):
            f.write(f"{s + 1},{int(base['n'][s])},{int(base['lost'][s])},{int(on['n'][s])},{int(on['lost'][s])}\n")
    del on
    print("main", round(time.time() - t0, 1))

    rob = [m]
    u = np.random.default_rng(NO).random(t.shape)
    for p in (0.2, 0.4, 0.6):
        r, _ = summarize(u < p, 32, f"遠い音{p * 10:.0f}割（seed {NO} で置き直し）")
        rob.append(r)
        print("far", p, round(time.time() - t0, 1))
    del u
    o24 = simulate(t, dur, 24)
    r, _ = summarize(F["far"], 24, "上限24（遠い音4割、共通の場の far）")
    r["base_loss_pct"] = float(loss_pct(o24))
    rob.append(r)
    print("K24", round(time.time() - t0, 1))
    out["robust"] = rob
    out["sweep_all_sounds"] = sweep

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = ["variant", "limit", "far_share_pct", "near_loss_pct", "all_view_not_played_pct", "near_rate_per_s", "near_dur_mean",
          "formula_near_pct", "formula_equiv_limit", "formula_equiv_extra"]
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / "sweep_all_sounds.csv", "w", encoding="utf-8") as f:
        f.write("limit,loss_pct,formula_pct,lost_per_scene\n")
        for s in sweep:
            f.write(f"{s['limit']},{s['loss_pct']:.6f},{s['formula_pct']:.6f},{s['lost_per_scene']:.6f}\n")

    # ---- 図1：消える割合と、鳴らない音全体 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    labs = ["遠い音も鳴らす\n（鳴らずに消えた）", "遠い音を鳴らさない\n（近い音のうち消えた）", "遠い音を鳴らさない\n（全部の音のうち鳴らない）"]
    near_lost_all = m["near_loss_pct"] * m["n_near"] / m["n_all"]
    ax.bar(0, base_pct, color=BLUE, width=0.6)
    ax.bar(1, m["near_loss_pct"], color=ORANGE, width=0.6)
    ax.bar(2, m["far_share_pct"], color=LIGHT, width=0.6, label="遠い音（鳴らさないと決めた音）")
    ax.bar(2, near_lost_all, bottom=m["far_share_pct"], color=ORANGE, width=0.6, label="近い音で鳴らずに消えた音")
    for i, vv in enumerate([base_pct, m["near_loss_pct"], m["all_view_not_played_pct"]]):
        ax.text(i, vv + 1.0, f"{vv:.3f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("割合（%）"); ax.set_ylim(0, m["all_view_not_played_pct"] * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("消える割合は下がるが、鳴らない音は4割あまりになる")
    save(fig, f"a{NO}_near_only.png", SRC + "。1秒に40・上限32・新しい音を鳴らさない決まり・10,000場面")

    # ---- 図2：遠い音も鳴らす置き方で上限を増やす ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ks_ = [s["limit"] for s in sweep]
    ax.plot(ks_, [s["loss_pct"] for s in sweep], "o-", color=BLUE, ms=4, label="遠い音も鳴らす置き方（上限を変える）")
    ax.axhline(m["near_loss_pct"], color=ORANGE, ls="--", lw=1.2, label=f"遠い音を鳴らさない・上限32：{m['near_loss_pct']:.3f}%")
    e = m["equiv_limit"]
    ax.annotate(f"上限{e}：{m['equiv_limit_loss_pct']:.3f}%", xy=(e, m["equiv_limit_loss_pct"]), xytext=(e + 0.5, 0.04),
                arrowprops=dict(arrowstyle="->", color=INK), fontsize=9)
    ax.annotate(f"上限{e - 1}：{m['equiv_prev_loss_pct']:.3f}%", xy=(e - 1, m["equiv_prev_loss_pct"]), xytext=(e - 9, 0.6),
                arrowprops=dict(arrowstyle="->", color=INK), fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(range(32, 52, 2)); ax.set_xlabel("同時に鳴らせる数の上限"); ax.set_ylabel("鳴らずに消えた音の割合（%、対数の目盛り）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"遠い音を鳴らさないのは、上限を{m['equiv_extra']}個増やしたのと同じ")
    save(fig, f"a{NO}_equiv_limit.png", SRC + "。1秒に40・新しい音を鳴らさない決まり・10,000場面。縦軸は対数の目盛り")

    # ---- 図3：遠い音の割合ごと ----
    vs = rob[1:4]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xx = np.arange(len(vs))
    ax.bar(xx, [r["near_loss_pct"] for r in vs], color=ORANGE, width=0.55, label="近い音のうち消えた割合（シミュレーション）")
    ax.plot(xx, [r["formula_near_pct"] for r in vs], "o", color=INK, ms=5, label="式：席がないと帰る待ちの式")
    for i, r in enumerate(vs):
        v = r["near_loss_pct"]
        lab = f"{v:.4f}%" if v < 0.01 else f"{v:.3f}%"
        ax.text(i, max(v, r["formula_near_pct"]) + 0.5, f"{lab}\n（式で上限+{r['formula_equiv_extra']}）", ha="center", fontsize=9)
    ax.axhline(base_pct, color=BLUE, ls=":", lw=1.2)
    ax.text(2.3, base_pct + 0.3, f"遠い音も鳴らす：{base_pct:.3f}%", color=BLUE, fontsize=9, ha="right")
    ax.set_xticks(xx); ax.set_xticklabels([f"遠い音{r['far_share_pct']:.1f}%" for r in vs], fontsize=9)
    ax.set_ylabel("割合（%）"); ax.set_ylim(0, base_pct * 1.25)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("遠い音の割合を変えた確かめ（上限32）")
    save(fig, f"a{NO}_by_far_share.png", SRC + f"。遠い音の割合は seed {NO} の乱数で置き直した。「式で上限+」は式で同じ割合以下になる上限の増え")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
