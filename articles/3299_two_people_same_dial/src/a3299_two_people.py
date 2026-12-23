"""3299 遅れ3刻みの装置を2人が互いに知らずに15%ずつ直すと、行き過ぎは1人のときの何倍になるのか？（遅れて効くつまみ）

共通の場（場の種3297）。ぶれのない場の答えは1刻みずつの計算で1通りに決まる。
2人が別々の測りのぶれ1で見る場では、行き過ぎと落ち着いた後の揺れを数え、1人で30%回すときと比べる。場面の種は使わない。
"""
import json
import numpy as np
from common import (make_noise, steer, overshoot, settle, sway, sway_band, sway_ratio, sway_by_rule, mean_band, ratio_band, edge_share, field_check, rounded,
                    round_half_up, FIELD_EXPECTED, FIELD_SEED, AIM, RES, DATA, save, plt, BLUE, ORANGE, PURPLE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3299。{}）"
NO, YES = "乱数は使わない", "乱数の種 3297"
SEEDS = range(329701, 329706)


def one(**k):
    return steer(**{"ticks": 1000, **k})["value"]


def look(**k):
    v = one(**k); s = settle(v)[0]
    return float(overshoot(v)[0]), int(s) if np.isfinite(s) else None


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x[k] is None else f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def pair(share, **k):
    """1人が share ずつ回すときと、2人が share ずつ回すとき（同じ値を見るので、1人で2倍の割合を回すのと同じ）"""
    (a, s), (b, t) = look(share=share, **k), look(share=2 * share, **k)
    return {"share": share, "one_over": a, "two_over": b, "times": b / a if a > 1e-4 else None, "one_settle": s, "two_settle": t}


def noisy(seed, start=20.0, who=("one", "two", "big")):
    z = make_noise(seed); w = make_noise(seed, who=1); r = {}
    for nm, k in (("one", {}), ("two", {"noise2": w}), ("big", {"share": .3})):
        if nm in who:
            v = steer(z, start=start, **k)["value"]; r[nm] = (overshoot(v[:101]), sway(v))
    return r


def lab(v):
    return f"{round_half_up(v, 4):g}"


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["main"] = pair(.15); z0 = np.zeros((300, 1))
    out["two_equals_one_at_30"] = float(np.abs(steer(z0, noise2=z0)["value"] - steer(z0, share=.3)["value"]).max())
    rows = [{"delay": d, **pair(g, delay=d)} for d in (0, 1, 2, 3, 4, 6) for g in (.05, .075, .1, .15)]
    out["by_delay_and_share"] = rows; wcsv(RES / "by_delay_and_share.csv", rows)
    out["by_speed"] = [{"speed": s, **pair(.15, speed=s)} for s in (.1, .2, .5, .8, 1)]
    o, s = look(share=.45, ticks=300); out["three_people"] = {"share_total": .45, "settle": s, "edge_share_pct": 100 * edge_share()}
    # ---- 測りのぶれ1を別々に見る ----
    r = noisy(FIELD_SEED); n = {}
    for nm, (a, b) in r.items(): n[nm] = {"over_first100": list(mean_band(a)), "sway": list(sway_band(b))}
    n["over_times"] = list(ratio_band(r["two"][0], r["one"][0])); n["sway_times"] = list(sway_ratio(r["two"][1], r["one"][1])); n["sway_two_vs_big"] = list(sway_ratio(r["two"][1], r["big"][1]))
    out["noise1"] = n
    r = noisy(FIELD_SEED, start=AIM); out["noise1_start_at_aim"] = {**{k: list(sway_band(r[k][1])) for k in r}, "sway_times": list(sway_ratio(r["two"][1], r["one"][1]))}
    out["sway_rule"] = {"one": sway_by_rule(.15), "big": sway_by_rule(.3), "two": sway_by_rule(.3) / 2 ** .5, "sway_times": sway_by_rule(.3) / 2 ** .5 / sway_by_rule(.15)}
    out["remake"] = []
    for s in SEEDS:
        r = noisy(s, who=("one", "two")); out["remake"].append({"seed": s, "over_times": ratio_band(r["two"][0], r["one"][0])[0], "sway_times": sway_ratio(r["two"][1], r["one"][1])[0]})
    with open(RES / "a3299_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    p1, p2 = one()[:, 0], one(share=.3)[:, 0]
    wcsv(DATA / "first_100_ticks.csv", [{"tick": t, "one": float(p1[t]), "two": float(p2[t])} for t in range(101)])

    # ---- 図1：値の道 ----
    fig, ax = plt.subplots(figsize=(9, 4.7)); ax.axhspan(39, 41, color=LIGHT, alpha=.45, lw=0, label="狙いの±1の範囲"); ax.axhline(AIM, color=INK, lw=1)
    for y, c, ls, nm in ((p1, BLUE, "-", "1人が差の15%ずつ回す"), (p2, PURPLE, "-", "2人が差の15%ずつ回す")):
        ax.plot(range(101), y[:101], color=c, ls=ls, lw=2.2, label=nm); t = int(y.argmax()); ax.plot([t], [y[t]], "o", color=c, ms=6); ax.annotate(f"{nm[:2]}の行き過ぎ {lab(y[t] - AIM)}", (t, y[t]), (29, 50.6) if c == BLUE else (t + 3, y[t] + .4), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.7, shrinkB=4))
    ax.set_xlim(0, 100); ax.set_ylim(18, 57); ax.set_xlabel("刻み"); ax.set_ylabel("装置の値"); ax.legend(frameon=False, fontsize=10, loc="lower right")
    ax.set_title("2人がそれぞれ15%ずつ回すと、行き過ぎは2倍では済まない（遅れ3刻み）", fontsize=12.5)
    save(fig, "a3299_paths.png", SRC.format(NO) + "。始めの値20、測りのぶれなし")

    # ---- 図2：遅れと割合 ----
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.4), sharey=True)
    for ax, g in zip(axes, (.05, .1, .15)):
        q = [x for x in rows if x["share"] == g]; x = np.arange(len(q)); low = [o["two_settle"] is not None for o in q]
        ax.bar(x - .2, [o["one_over"] for o in q], .4, color=BLUE, label="1人"); ax.bar(x + .2, [o["two_over"] if k else 0 for o, k in zip(q, low)], .4, color=PURPLE, label="2人")
        for i, (o, k) in enumerate(zip(q, low)):
            if k and o["two_over"] >= .05: ax.text(i + .2, o["two_over"] + .3, f"{round_half_up(o['two_over'], 1):.1f}", ha="center", fontsize=8.5)
            if not k: ax.text(i + .2, .5, "2人は落ち着かない", rotation=90, ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x, [str(o["delay"]) for o in q]); ax.set_title(f"1人あたり差の{round(100 * g)}%ずつ", fontsize=11.5); ax.set_xlabel("効くまでの遅れ（刻み）")
    axes[0].set_ylabel("行き過ぎ（狙いを超えた最大）"); axes[0].set_ylim(0, 22); axes[0].legend(frameon=False, fontsize=10, loc="upper left")
    fig.suptitle("2人にしたときの行き過ぎは、遅れと1人あたりの割合で大きく変わる", fontsize=12.5); fig.tight_layout()
    save(fig, "a3299_by_delay.png", SRC.format(NO) + "。棒の上の数字は2人のとき")

    # ---- 図3：ぶれを別々に見る ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3)); nm = ("one", "two", "big"); cs = (BLUE, PURPLE, ORANGE); lb = ("1人が\n15%ずつ", "2人が\n15%ずつ", "1人が\n30%ずつ")
    for ax, key, t in ((axes[0], "over_first100", "行き過ぎ（始めの100刻み）"), (axes[1], "sway", "落ち着いた後の揺れ")):
        for i, (k, c) in enumerate(zip(nm, cs)):
            v = n[k][key]; ax.bar([i], [v[0]], .6, color=c); ax.plot([i, i], v[1:], color=INK, lw=1.4); ax.text(i, v[2] * 1.02, lab(v[0]), ha="center", va="bottom", fontsize=10)
        ax.set_xticks(range(3), lb); ax.set_title(t, fontsize=11.5); ax.set_ylim(0, n["big"][key][0] * 1.17)
    axes[0].set_ylabel("狙いを超えた最大"); axes[1].set_ylabel("狙いからの離れ")
    h = axes[1].plot([-.3, .3], [out["sway_rule"]["one"]] * 2, color=GRAY, lw=2.2, ls="--", label="式の値")
    for i, k in ((1, "two"), (2, "big")): axes[1].plot([i - .3, i + .3], [out["sway_rule"][k]] * 2, color=GRAY, lw=2.2, ls="--")
    axes[1].legend(handles=h, frameon=False, fontsize=10, loc="upper left")
    fig.suptitle("行き過ぎは1人で30%とほぼ同じ、揺れは別々に見る分だけ小さい", fontsize=12.5); fig.tight_layout()
    save(fig, "a3299_with_noise.png", SRC.format(YES) + "。測りのぶれ1（2人は別々のぶれ）、遅れ3刻み、10,000回")


if __name__ == "__main__":
    main()
