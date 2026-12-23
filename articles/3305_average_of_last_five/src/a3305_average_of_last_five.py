"""3305 測りのぶれ2をならすために直前の5回の平均を見て回すと、落ち着いた後の揺れは減るのか、行き過ぎの分で増えるのか？（遅れて効くつまみ）

共通の場（場の種3297）の遅れ3刻みの装置を、差の15%ずつ毎刻み回す。見た値をそのまま使う決まりと、いまの刻みを入れた
直前5回の見た値の平均を使う決まりを、同じ回で比べる。揺れの比は式でも出す。場面の種は使っていない。
"""
import json
import numpy as np
from common import (make_noise, steer, overshoot, settle, sway, inside, sway_band, sway_ratio, mean_band, ratio_band, sway_by_rule,
                    edge_share, field_check, rounded, round_half_up, FIELD_EXPECTED, AIM, RES, DATA, save, plt, BLUE, PURPLE, INK, LIGHT)

SRC = "出典：作成者が置いた架空の装置（記事3305。乱数の種 3297）"
SRC0 = "出典：作成者が置いた架空の装置（記事3305。ぶれのない場なので、乱数は使っていない）"
SEEDS = range(329701, 329706)
NOISE = 2.0                              # 測りのぶれの標準偏差


def band(v, k=1.0):
    """回ごとの値なら平均と幅、3つ組ならそのまま。k を掛けて［値・下・上］で返す"""
    a, lo, hi = v if isinstance(v, tuple) else mean_band(v)
    return [k * a, min(k * lo, k * hi), max(k * lo, k * hi)]


def wcsv(path, rows):
    """値・幅の下・幅の上の並びは、csv の3列に開く。値のない所は空にする"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, list):
                d[k], d[k + "_low"], d[k + "_high"] = v
            else:
                d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        ks = list(flat[0]); f.write(",".join(ks) + "\n")
        for d in flat:
            f.write(",".join("" if d[k] is None else f"{d[k]:.6f}" if isinstance(d[k], float) else str(d[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}".replace("-", "−")


def bars(ax, x, trio):
    """幅［値・下・上］を細い線で描く"""
    v, lo, hi = trio
    ax.errorbar(x, v, [[v - lo], [hi - v]], color=INK, lw=1, capsize=3, zorder=5)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def plain(**k):
    """ぶれのない場の、行き過ぎと落ち着くまでの刻み（落ち着かなければ None）"""
    v = steer(ticks=3000, **k)["value"]; s = settle(v)[0]
    return {"over": float(overshoot(v)[0]), "settle": int(s) if np.isfinite(s) else None}


def rule_ratio(share, delay, mean, speed=.5):
    """式の揺れの比（平均を見る ÷ 見た値をそのまま使う）。どちらかの揺れが育つなら None"""
    if share >= edge_share(delay, speed):
        return None
    a, b = sway_by_rule(share, delay, mean, speed), sway_by_rule(share, delay, 1, speed)
    return a / b if a < 50 else None


def turn_size(R):
    """101刻み目から終わりまでの、1刻みに回した量の大きさの平均［回］"""
    return np.abs(np.diff(R["knob"][99:], axis=0)).mean(0)


def pair(x):
    """そのまま使う決まりと5回の平均の、揺れと比"""
    a, b = sway(steer(x, mean=5)["value"]), sway(steer(x)["value"])
    return {"one": band(sway_band(b)), "five": band(sway_band(a)), "times": band(sway_ratio(a, b))}


def main():
    out = {"field_check": checked()}
    z = NOISE * make_noise(); A, C = steer(z), steer(z, mean=5)
    out["main"] = {**pair(z), "rule_one": NOISE * sway_by_rule(), "rule_five": NOISE * sway_by_rule(mean=5), "rule_times": rule_ratio(.15, 3, 5),
                   "plain_one": plain(), "plain_five": plain(mean=5),
                   "inside_one": band(inside(A["value"]), 100), "inside_five": band(inside(C["value"]), 100),
                   "inside_change": band(inside(C["value"]) - inside(A["value"]), 100),
                   "turn_one": band(turn_size(A)), "turn_five": band(turn_size(C)), "turn_times": band(ratio_band(turn_size(C), turn_size(A)))}
    trace = {"value_one": A["value"][:, 0], "value_five": C["value"][:, 0]}; del A, C
    # 平均を見ることと、遅れを足すことを並べる（直前5回の平均は、平均すると2刻み前の値）
    out["like_more_delay"] = {"over_mean5_delay3": plain(mean=5)["over"], "settle_mean5_delay3": plain(mean=5)["settle"],
                              "over_one_delay5": plain(delay=5)["over"], "settle_one_delay5": plain(delay=5)["settle"],
                              "rule_sway_mean5_delay3": NOISE * sway_by_rule(mean=5), "rule_sway_one_delay5": NOISE * sway_by_rule(delay=5)}
    # 平均する回数
    B = sway(steer(z)["value"]); B40 = sway(steer(z, start=AIM)["value"]); rows = []
    for m in (2, 3, 5, 10):
        a, c = sway(steer(z, mean=m)["value"]), sway(steer(z, mean=m, start=AIM)["value"])
        rows.append({"mean": m, "rule_times": rule_ratio(.15, 3, m), "times": band(sway_ratio(a, B)), "times_start40": band(sway_ratio(c, B40)), **plain(mean=m)})
    out["by_count"] = rows; wcsv(RES / "by_count.csv", rows)
    # 遅れと割合（5回の平均。式の比）
    rows = [{"delay": d, "share_pct": int(round(100 * g)), "rule_times": rule_ratio(g, d, 5), "over_one": plain(share=g, delay=d)["over"],
             "over_five": plain(share=g, delay=d, mean=5)["over"]} for d in (0, 3, 6) for g in (.05, .1, .15, .2)]
    out["by_delay_share"] = rows; wcsv(RES / "by_delay_share.csv", rows)
    # 逆の例：回す回数も減らす。始めの近づく分が残らないよう、始めの値とつまみを40にして数える
    rows = []
    for nm, k in (("毎刻み・見た値のまま・15%", {}), ("毎刻み・5回の平均・15%", dict(mean=5)), ("5刻みに1回・見た値のまま・15%", dict(every=5, first=4)),
                  ("5刻みに1回・5回の平均・15%", dict(every=5, first=4, mean=5)), ("毎刻み・見た値のまま・3%", dict(share=.03)),
                  ("5刻みに1回・5回の平均・60%", dict(every=5, first=4, mean=5, share=.6))):
        a = sway(steer(z, start=AIM, **k)["value"]); rows.append({"rule": nm, "sway": band(sway_band(a)), "times": band(sway_ratio(a, B40)), **plain(**k)})
    out["turn_less_often"] = rows; wcsv(RES / "turn_less_often.csv", rows)
    # 毎刻み回す決まりの中で、平均を見る方が揺れの小さい組をさがす（式）
    G = (.02, .05, .1, .15, .2, .3, .5, .8, 1, 1.5); tried = smaller = 0; low = 9.
    for sp in (.2, .5, .8, 1):
        n = 0; lo = 9.
        for d in range(7):
            for g in G:
                if g >= edge_share(d, sp):
                    continue
                b = sway_by_rule(g, d, 1, sp, ticks=1500)
                for m in (2, 3, 5):
                    a = sway_by_rule(g, d, m, sp, ticks=1500)
                    if a < 50:
                        n += 1; lo = min(lo, a / b); smaller += a / b < 1 - 1e-9
        out.setdefault("search", {})[str(sp)] = {"settling_sets": n, "smallest_times": lo}
        tried += n
    out["search"]["sets"] = tried; out["search"]["sets_with_less_sway"] = int(smaller)
    # ぶれの形と大きさ
    wild = z.copy(); w = np.random.default_rng([3297, 7]).random(z.shape) < .05; wild = np.where(w, 5 * wild, wild)
    out["shapes"] = {"alike": pair(NOISE * make_noise(shape="alike")), "flat": pair(NOISE * make_noise(shape="flat")), "wild": pair(wild), "noise1": pair(z / 2)}
    del wild, w
    out["remake"] = []
    for s in SEEDS:
        x = NOISE * make_noise(s); r = pair(x); b = sway(steer(x, start=AIM)["value"])
        out["remake"].append({"seed": s, **r, "five_ticks_times": band(sway_ratio(sway(steer(x, start=AIM, every=5, first=4, mean=5)["value"]), b))})
    dump("a3305_main.json", out)
    P1, P5 = steer()["value"][:, 0], steer(mean=5)["value"][:, 0]
    wcsv(DATA / "paths.csv", [{"tick": t, "plain_one": float(P1[t]), "plain_five": float(P5[t]), "noise2_run1_one": float(trace["value_one"][t]),
                               "noise2_run1_five": float(trace["value_five"][t])} for t in range(301)])

    q = out["main"]; names = ("見た値のまま", "直前5回の平均")
    # ---- 図1 ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for a, ks, tt, yl, top in ((ax[0], ("one", "five"), "値の揺れは増える", "落ち着いた後の揺れ", 1.12), (ax[1], ("turn_one", "turn_five"), "回す量は小さくなる", "1刻みに回す量の大きさの平均", .335)):
        for i, (k, c) in enumerate(zip(ks, (BLUE, PURPLE))):
            a.bar(i, q[k][0], .55, color=c, label=names[i]); bars(a, i, q[k]); a.text(i, q[k][0] + top * .025, lab(q[k][0], 4), ha="center", fontsize=11)
        a.set_xticks((0, 1)); a.set_xticklabels(names); a.set_ylim(0, top); a.set_ylabel(yl); a.set_title(tt, fontsize=12)
    ax[0].legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    fig.suptitle("平均を見て回すと、つまみの動きは小さいのに値は揺れる（遅れ3刻み・15%ずつ・ぶれ2）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3305_sway_and_turns.png", SRC)
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(9.4, 4.5)); x = np.arange(91)
    ax.axhspan(39, 41, color=LIGHT, alpha=.45, label="狙いの±1", lw=0); ax.axhline(AIM, color=INK, lw=.8, ls=":")
    ax.plot(x, P1[:91], color=BLUE, lw=2, label=names[0]); ax.plot(x, P5[:91], color=PURPLE, lw=2, label=names[1])
    for v, c, y in ((P1, BLUE, 44.6), (P5, PURPLE, 49.6)):
        t = int(v.argmax()); ax.plot(t, v[t], "o", color=c, ms=6)
        ax.annotate(f"行き過ぎ {lab(v[t] - AIM, 4)}", (t, v[t]), (30, y), color=INK, fontsize=10, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=.6, shrinkB=4))
    ax.set_xlim(0, 90); ax.set_ylim(18, 52); ax.set_xlabel("刻み"); ax.set_ylabel("値"); ax.legend(frameon=False, fontsize=10, loc="lower right")
    ax.set_title("ぶれのない場でも、平均を見ると行き過ぎが大きく、落ち着くのが遅い（遅れ3刻み・15%ずつ）", fontsize=12)
    save(fig, "a3305_paths.png", SRC0)
    # ---- 図3 ----
    rows = out["turn_less_often"][:5]; fig, ax = plt.subplots(figsize=(9.4, 4.3))
    look = [dict(color=BLUE), dict(color=PURPLE), dict(color="white", edgecolor=PURPLE, lw=1.6), dict(color="white", edgecolor=PURPLE, lw=1.6, hatch="///"), dict(color="white", edgecolor=INK, lw=1.2)]
    tags = ["毎刻み・見た値のまま", "毎刻み・5回の平均", "5刻みに1回・見た値のまま", "5刻みに1回・5回の平均", "3%ずつ・見た値のまま"]
    for i, (r, k) in enumerate(zip(rows, look)):
        y = 4 - i; v = r["sway"]; ax.barh(y, v[0], .6, label=tags[i], **k); ax.errorbar(v[0], y, xerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, lw=1, capsize=3)
        ax.text(v[0] + .015, y, f"{lab(v[0], 4)}（落ち着くまで{r['settle']}刻み）", va="center", fontsize=9.8)
    ax.set_yticks(range(5)); ax.set_yticklabels([r["rule"] for r in rows][::-1]); ax.set_xlim(0, 1.42); ax.set_xlabel("落ち着いた後の揺れ")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("回す回数も減らすと揺れは小さくなるが、落ち着くまでは延びる（遅れ3刻み・ぶれ2）", fontsize=12)
    save(fig, "a3305_turn_less_often.png", SRC + "。揺れは、狙いの値から始めて数えた")


if __name__ == "__main__":
    main()
