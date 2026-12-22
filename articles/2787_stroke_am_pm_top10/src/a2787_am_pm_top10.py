"""2787 60人を朝と昼の2組に分けて回り、昼の組だけ入る割合が1割下がる穴の位置になると、上位10人のうち朝の組は平均何人なのか？（打数の数え方）

企画166の共通の場（場の種2781）で、昼の組（P31〜P60）の近くから入る割合 p だけを0.9倍にして、同じ乱数で回し直す。
組の分け方は作成者が置いたものなので、組を入れかえた場も並べる。場を作り直す確かめの種は 2787×100＋k（k＝1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT

T0 = time.time()
R = lambda x, n=4: c.round_half_up(x, n)


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def check():
    got = c.field_check()
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def dump(no, out):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - T0, 1))


SRC = "出典：作成者が置いた架空のデータ（記事2787）"
AM = c.AM_GROUP
K = 10
BOX = {"facecolor": "white", "edgecolor": "none", "pad": 0.8}


def topk(tot, k=K, late=False):
    """合計の少ない順に k 人（同じなら記号の若い順。late=True なら記号の遅い順）"""
    P = tot.shape[1]
    tb = np.arange(P)[::-1] if late else np.arange(P)
    return np.argsort(tot.astype(np.int64) * 1000 + tb[None, :], axis=1)[:, :k]


def n_in(tot, grp, **kw):
    return grp[topk(tot, **kw)].sum(axis=1)


def n_in_share(tot, grp, k=K):
    """10番目に並んだ選手が残りの席を等しく分け合う数え方"""
    rk = c.rank_min(tot)
    same = (tot[:, None, :] == tot[:, :, None]).sum(axis=2)
    seat = np.clip((k - rk + 1) / same, 0, 1)
    return (seat * grp).sum(axis=1)


def mult(full, low=0.9):
    """full：入る割合を下げない人（True）"""
    return np.where(full, 1.0, low)[None, :].repeat(c.N_DAY, 0)


def run(pm, seed=c.FIELD_SEED):
    _, pl, S = c.simulate_field(seed=seed, p_mul=pm)
    return pl, S.sum(axis=(1, 3)), S.sum(axis=3).mean(axis=(0, 1))    # 選手, 4日の合計, 選手ごとの1日の平均


def main():
    out = {"field_check": check()}
    pl, t0, d0 = run(None)
    a = pl["a"]; order = np.argsort(-a, kind="stable")
    _, t1, d1 = run(mult(AM))
    x0, x1 = n_in(t0, AM), n_in(t1, AM)
    q = lambda x: [int(c.q_inv(x, 0.1)), int(c.q_inv(x, 0.9))]
    out["main"] = {"am_in_top10": R(x1.mean()), "am_in_top10_q10_q90": q(x1), "am_in_top10_se": R(x1.std() / np.sqrt(len(x1))),
                   "am_in_top10_no_effect": R(x0.mean()), "am_in_top10_no_effect_q10_q90": q(x0), "no_effect_se": R(x0.std() / np.sqrt(len(x0))),
                   "increase": R(x1.mean() - x0.mean()), "increase_from_5": R(x1.mean() - 5),
                   "tours_increase_pct": R((x1 > x0).mean() * 100), "tours_all10_am_pct": R((x1 == 10).mean() * 100),
                   "tours_am_6_or_more_pct": [R((x0 >= 6).mean() * 100), R((x1 >= 6).mean() * 100)],
                   "day_mean_am": R(d1[AM].mean()), "day_mean_pm": R(d1[~AM].mean()),
                   "day_mean_am_no_effect": R(d0[AM].mean()), "day_mean_pm_no_effect": R(d0[~AM].mean()),
                   "pm_day_increase": R(d1[~AM].mean() - d0[~AM].mean())}
    # 下げないときに5人にならない理由：組の腕前
    top_share = np.zeros((2, 60))
    for r, t in enumerate((t0, t1)):
        top_share[r] = np.bincount(topk(t).ravel(), minlength=60) / len(t)
    sk = {"skill_mean_am": R(a[AM].mean()), "skill_mean_pm": R(a[~AM].mean()),
          "skill_sd_am": R(a[AM].std()), "skill_sd_pm": R(a[~AM].std())}
    for k in (3, 10, 20, 30):
        sk[f"am_in_skill_top{k}"] = int(AM[order[:k]].sum())
    sk["skill_top3"] = [f"P{i + 1:02d}" for i in order[:3]]
    sk["skill_top3_top10_pct"] = [R(top_share[0, i] * 100) for i in order[:3]]
    sk["seats_skill_top3"] = R(top_share[0, order[:3]].sum())
    sk["seats_skill_4to60_am_pm"] = [R(top_share[0][order[3:]][AM[order[3:]]].sum()), R(top_share[0][order[3:]][~AM[order[3:]]].sum())]
    out["skill_gap"] = sk

    # 組の入れかえ
    _, t2, _ = run(mult(~AM))                                     # P31〜P60 が朝（下げない）、P01〜P30 が昼（0.9倍）
    y0, y1 = n_in(t0, ~AM), n_in(t2, ~AM)
    alt = np.zeros(60, bool)
    alt[order[np.arange(60) % 4 == 0]] = True; alt[order[np.arange(60) % 4 == 3]] = True   # 腕前の順に 朝・昼・昼・朝…
    _, t3, _ = run(mult(alt))
    z0, z1 = n_in(t0, alt), n_in(t3, alt)
    day = np.vstack([np.where(AM, 1.0, 0.9), np.where(AM, 0.9, 1.0)] * 2)
    _, t4, _ = run(day)
    _, t5, _ = run(mult(AM, 0.95))
    row = lambda name, b, e: {"variant": name, "no_effect": R(b.mean()), "effect": R(e.mean()), "increase": R(e.mean() - b.mean())}
    V = [row("P01〜P30 が朝（主な置き方）", x0, x1), row("組を入れかえる（P31〜P60 が朝）", y0, y1),
         row("腕前の順に朝・昼・昼・朝と分ける", z0, z1), row("組を毎日入れかえる（P01〜P30 を数える）", x0, n_in(t4, AM)),
         row("昼の組を0.95倍にする", x0, n_in(t5, AM))]
    out["variants"] = V
    out["swap_mean"] = {"no_effect": R((x0.mean() + y0.mean()) / 2), "effect": R((x1.mean() + y1.mean()) / 2)}
    out["alt_group"] = {"skill_mean_am": R(a[alt].mean()), "skill_mean_pm": R(a[~alt].mean()), "am_in_skill_top10": int(alt[order[:10]].sum())}
    # 10番目が同じ合計のときの扱い
    out["tie_rule"] = [{"rule": nm, "no_effect": R(f(t0).mean()), "effect": R(f(t1).mean())} for nm, f in [
        ("記号の若い順（主な置き方）", lambda t: n_in(t, AM)), ("記号の遅い順", lambda t: n_in(t, AM, late=True)),
        ("並んだ人で席を等しく分け合う", lambda t: n_in_share(t, AM))]]
    s0 = np.sort(t0, axis=1); s1 = np.sort(t1, axis=1)
    out["tie_at_10_pct"] = [R((s0[:, 9] == s0[:, 10]).mean() * 100), R((s1[:, 9] == s1[:, 10]).mean() * 100)]

    reb = []
    for k in range(1, 6):
        sd = 2787 * 100 + k
        p2, u0, _ = run(None, sd); _, u1, _ = run(mult(AM), sd)
        b = n_in(u0, AM).mean(); e = n_in(u1, AM).mean()
        reb.append({"seed": sd, "skill_mean_am": R(p2["a"][AM].mean()), "skill_mean_pm": R(p2["a"][~AM].mean()),
                    "am_in_skill_top10": int(AM[np.argsort(-p2["a"], kind="stable")[:10]].sum()),
                    "no_effect": R(b), "effect": R(e), "increase": R(e - b)})
    out["rebuild"] = reb
    out["rebuild_mean"] = {k: R(np.mean([r[k] for r in reb])) for k in ("no_effect", "effect", "increase")}
    wcsv(RES / "variants.csv", V); wcsv(RES / "tie_rule.csv", out["tie_rule"]); wcsv(RES / "rebuild.csv", reb)
    dist = [{"am_people": k, "no_effect_tours": int((x0 == k).sum()), "effect_tours": int((x1 == k).sum())} for k in range(11)]
    wcsv(DATA / "am_count_dist.csv", dist)
    wcsv(DATA / "players_top10_share.csv", [{"player": f"P{i + 1:02d}", "group": "朝" if AM[i] else "昼", "skill_rank": n + 1, "skill_a": R(a[i]),
         "top10_pct_no_effect": R(top_share[0, i] * 100), "top10_pct_effect": R(top_share[1, i] * 100)} for n, i in enumerate(order)])

    # 図1：人数の分かれ方
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(11)
    ax.bar(x - 0.2, [r["no_effect_tours"] for r in dist], 0.38, color=LIGHT, label=f"下げない（平均{x0.mean():.3f}人）")
    ax.bar(x + 0.2, [r["effect_tours"] for r in dist], 0.38, color=ORANGE, label=f"昼の組だけ0.9倍（平均{x1.mean():.3f}人）")
    ax.set_xticks(x); ax.set_xlabel("上位10人のうち朝の組の人数"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("昼の組の入る割合を1割下げると、上位10人は朝の組に寄る")
    save(fig, "a2787_dist.png", SRC)

    # 図2：組の分け方・場を変えた確かめ
    fig, ax = plt.subplots(figsize=(9, 5))
    al = V + [{"variant": f"場を作り直す{i + 1}", **r} for i, r in enumerate(reb)]
    y = np.arange(len(al))
    ax.axvline(5, color=GRAY, lw=1, ls="--")
    for i, r in enumerate(al):
        ax.plot([r["no_effect"], r["effect"]], [i, i], color=GRAY, lw=2, zorder=1)
        ro = r["effect"] >= r["no_effect"]
        ax.text(r["no_effect"] + (-0.13 if ro else 0.13), i, f"{r['no_effect']:.3f}", ha="right" if ro else "left", va="center", fontsize=8.5, bbox=BOX)
        ax.text(r["effect"] + (0.13 if ro else -0.13), i, f"{r['effect']:.3f}", ha="left" if ro else "right", va="center", fontsize=8.5, bbox=BOX)
    ax.scatter([r["no_effect"] for r in al], y, color=BLUE, s=45, label="下げないとき", zorder=2)
    ax.scatter([r["effect"] for r in al], y, color=ORANGE, s=45, label="入る割合を下げたとき", zorder=2)
    ax.set_yticks(y); ax.set_yticklabels([r["variant"] for r in al], fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 10); ax.set_xticks(range(11))
    ax.set_xlabel("上位10人のうち朝の組の人数（1,000大会の平均。破線は5人）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("分け方と場を変えた確かめ")
    save(fig, "a2787_variants.png", SRC + "。毎日入れかえる行は P01〜P30 を数えた")

    # 図3：選手ごとの上位10人に入る割合（下げないとき）
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for g, cc, lab in [(AM, BLUE, "朝の組（P01〜P30）"), (~AM, ORANGE, "昼の組（P31〜P60）")]:
        ax.scatter(a[g], top_share[0][g] * 100, color=cc, s=36, label=lab, alpha=0.9, edgecolor="white", linewidth=0.6, clip_on=False, zorder=3)
    for i in order[:3]:
        ax.annotate(f"P{i + 1:02d}", (a[i], top_share[0, i] * 100), xytext=(-8, 4), textcoords="offset points", fontsize=9, ha="right")
    ax.set_ylim(0, 105); ax.set_xlabel("腕前 a（大きいほど上手）"); ax.set_ylabel("上位10人に入る大会の割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("下げないとき：腕前の上から3人はどれも昼の組")
    save(fig, "a2787_players.png", SRC)
    dump(2787, out)


if __name__ == "__main__":
    main()
