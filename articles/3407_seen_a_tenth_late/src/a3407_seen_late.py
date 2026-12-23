"""3407 そろった後にどの灯りも相手の光を0.1秒遅れて見ていると、強さ2では1回りの時間は何%延びるのか？（点滅のそろい）

30〜60秒に進んだ角度から1回りの時間を出し、遅れなしの場と同じ回で比べる。式の値は、数えた値と分けて出す。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3405）"
REMAKE = tuple(340501 + i for i in range(5))
SHAPES = (("均しい", "flat"), ("散らばりの大きい灯りがまざる", "tails"), ("速い組と遅い組が半分ずつ", "camps"))


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def two(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def err(rows, mid, low, high):
    return [[r[mid] - r[low] for r in rows], [r[high] - r[mid] for r in rows]]


DELAYS = (0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1., 1.1)
STRENGTHS = (.6, .8, 1., 1.5, 2., 3., 4.)
SPREADS = (0., .05, .3, .5, .7)


def turn(field, strength, delay, spread=SPREAD):
    """回ごとの、1回りの時間（秒。30〜60秒の全部の灯りの平均の速さで割る）と、そろい具合"""
    o = shine(spread * field[0], field[1], strength, delay=delay, mark=30)
    return 2 * np.pi / (MEAN_SPEED + ((o["end"] - o["mark"]) / 30).mean(0)), settled(o["level"])


def rule_pct(strength, delay, level=1.):
    """式の延び（%）：全部の灯りの速さが同じで、そろった場。level を入れると、強さに level の2乗を掛けた目安"""
    return 100 * (MEAN_SPEED / slowed_speed(strength, delay, level ** 2) - 1)


def row(field, strength, delay, spread=SPREAD, base=None):
    t, r = turn(field, strength, delay, spread); b, r0 = base if base is not None else turn(field, strength, 0., spread)
    p, q, m, n = 100 * np.array(ratio_band(t - b, b)), mean_band(t), mean_band(r), mean_band(r0)
    return {"strength": strength, "delay": delay, "spread": spread, "turn_sec": q[0], "turn_low": q[1], "turn_high": q[2], "longer_pct": float(p[0]), "longer_low": float(p[1]), "longer_high": float(p[2]),
            "level": m[0], "level_low": m[1], "level_high": m[2], "level_no_delay": n[0], "rule_pct": rule_pct(strength, delay), "rule_with_level_pct": rule_pct(strength, delay, m[0])}, t, r


def main():
    out = {"field_check": checked()}; field = make_field(); base = turn(field, 2., 0.)
    out["no_pull_level"] = float(turn(field, 0., 0.)[1].mean()); out["base"] = {"turn_sec": mean_band(base[0]), "level": mean_band(base[1])}
    out["rule"] = {"turn_no_delay": 2 * np.pi / MEAN_SPEED, "speed": slowed_speed(2., .1), "turn": 2 * np.pi / slowed_speed(2., .1), "longer_pct": rule_pct(2., .1), "delay_share_of_turn_pct": 100 * .1 / (2 * np.pi / MEAN_SPEED)}
    # 自分の光は相手に入れず、割る数は100のままなので、100個では強さが99÷100倍に効く
    own = (LIGHTS - 1) / LIGHTS; out["rule"]["longer_pct_100_lights"] = rule_pct(2. * own, .1)
    by_delay, keep = [], {}
    for d in DELAYS:
        x, t, r = row(field, 2., d, base=base); by_delay.append(x); keep[d] = t, r
    m = by_delay[1]; out["main"] = m; out["one_show"] = {"turn_sd": float(keep[.1][0].std(ddof=1)), "turn_p5": float(q_inv(keep[.1][0], .05)), "turn_p95": float(q_inv(keep[.1][0], .95)), "runs_longer_pct": float(100 * (keep[.1][0] > base[0]).mean())}
    out["rule"]["longer_pct_100_lights_with_level"] = rule_pct(2. * own, .1, m["level"])
    out["level_change"] = mean_band(keep[.1][1] - base[1]); out["by_delay"] = by_delay
    by_strength = [row(field, k, .1, base=base if k == 2 else None)[0] for k in STRENGTHS]; out["by_strength"] = by_strength
    by_spread = [row(field, 2., .1, s, base if s == SPREAD else None)[0] for s in SPREADS]; out["by_spread"] = by_spread
    shapes = [{"shape": nm} | row(make_field(shape=s), 2., .1)[0] for nm, s in SHAPES]; out["shapes"] = shapes
    remake = [{"seed": s} | row(make_field(s), 2., .1)[0] for s in REMAKE]; out["remake"] = remake
    out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in ("turn_sec", "longer_pct", "level")}
    json.dump(out, open(RES / "a3407_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_delay.csv", by_delay); write_csv(RES / "by_strength.csv", by_strength); write_csv(RES / "by_spread.csv", by_spread); write_csv(RES / "shapes.csv", shapes); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "turn_no_delay": float(base[0][i]), "turn_delay_0.1": float(keep[.1][0][i]), "level_no_delay": float(base[1][i]), "level_delay_0.1": float(keep[.1][1][i])} for i in range(RUNS)])

    # ---- 図1：1回りの時間（数えた値と式） ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); r = out["rule"]; b = out["base"]["turn_sec"]
    ax.bar([0, 1], [b[0], m["turn_sec"]], .55, color=BLUE, label="数えた値（速さのばらつき0.5）"); ax.errorbar([0, 1], [b[0], m["turn_sec"]], yerr=[[b[0] - b[1], m["turn_sec"] - m["turn_low"]], [b[2] - b[0], m["turn_high"] - m["turn_sec"]]], fmt="none", ecolor=INK, lw=1, capsize=3)
    for i, v in enumerate((r["turn_no_delay"], r["turn"])):
        ax.plot([i - .36, i + .36], [v, v], color=GRAY, ls="--", lw=2, label="式（灯りの速さが全部同じ）" if i == 0 else None); ax.text(i + .38, v, f"式 {two(v, 4)}秒", va="center", fontsize=9.5)
    for i, (v, t) in enumerate(((b[0], ""), (m["turn_sec"], f"\n+{two(m['longer_pct'])}%"))):
        ax.text(i, v / 2, f"{two(v, 4)}秒{t}", ha="center", va="center", fontsize=11, color="white")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["遅れなし", "0.1秒遅れて見る"]); ax.set_xlim(-.6, 1.8); ax.set_ylim(0, 1.6); ax.set_ylabel("1回りの時間（秒）"); ax.legend(fontsize=9.5, frameon=False, loc="upper left")
    ax.set_title("0.1秒遅れて見ると、そろった後の1回りが長くなる（強さ2）", fontsize=12)
    save(fig, "a3407_turn.png", SRC + "。100個、全部が見える。30〜60秒、1,000回の平均。縦の細い線は95%の幅（ごく狭い）")

    # ---- 図2：遅れごとの延びとそろい具合 ----
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.6), sharex=True); d = [x["delay"] for x in by_delay]; free = [.3 <= x <= .6 for x in d]
    for ax, k, lo, hi in ((axes[0], "longer_pct", "longer_low", "longer_high"), (axes[1], "level", "level_low", "level_high")):
        y = [x[k] for x in by_delay]; ax.plot(d, y, color=BLUE, lw=1.4, zorder=1); ax.errorbar(d, y, yerr=err(by_delay, k, lo, hi), fmt="none", ecolor=INK, lw=1, capsize=2, zorder=2)
        ax.plot([a for a, f in zip(d, free) if not f], [a for a, f in zip(y, free) if not f], "o", color=BLUE, ms=8, zorder=3, label="そろい具合が0.6より高い遅れ"); ax.plot([a for a, f in zip(d, free) if f], [a for a, f in zip(y, free) if f], "o", mfc="white", mec=BLUE, ms=8, zorder=3, label="そろわない遅れ（0.3〜0.6秒）")
    y = [x["longer_pct"] for x in by_delay]
    for a, v in zip(d, y):
        if a not in (0., .4, .5, .6): axes[0].text(a + (.02 if a in (.3,) else 0), v + (2.2 if v > 0 else -2.2), ("+" if v > 0 else "−") + two(abs(v)), ha="center" if a != .3 else "left", va="bottom" if v > 0 else "top", fontsize=9.5)
    axes[0].axhline(0, color=INK, ls=":", lw=1.2); axes[0].set_ylim(-20, 30); axes[0].set_ylabel("1回りの延び（%）"); axes[0].legend(fontsize=9.5, frameon=False, loc="upper right")
    axes[1].axhline(out["no_pull_level"], color=INK, ls=":", lw=1.2); axes[1].text(1.12, out["no_pull_level"] + .015, "合わせないとき", ha="right", va="bottom", fontsize=9.5); axes[1].set_ylim(0, 1.05); axes[1].set_ylabel("そろい具合"); axes[1].set_xlabel("相手の光を見る遅れ（秒）。1回りは約1.05秒"); axes[1].set_xticks(d)
    axes[0].set_title("遅れが0.7〜1.0秒だと、1回りは逆に縮む（強さ2）", fontsize=12); fig.tight_layout()
    save(fig, "a3407_by_delay.png", SRC + "。100個、全部が見える。1,000回の平均。縦の細い線は95%の幅")

    # ---- 図3：強さごと（数えた値と式） ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); g = np.linspace(0, 4.1, 83); ax.plot(g, [rule_pct(k, .1) for k in g], color=GRAY, ls="--", lw=2, label="式（灯りの速さが全部同じ）")
    ax.plot(STRENGTHS, [x["longer_pct"] for x in by_strength], color=BLUE, marker="o", ms=7, lw=1.6, label="数えた値（速さのばらつき0.5）"); ax.errorbar(STRENGTHS, [x["longer_pct"] for x in by_strength], yerr=err(by_strength, "longer_pct", "longer_low", "longer_high"), fmt="none", ecolor=INK, lw=1, capsize=3)
    for x in by_strength:
        ax.text(x["strength"] + (-.04 if x["strength"] < .7 else .06), x["longer_pct"] - (.3 if x["strength"] < .7 else 1), two(x["longer_pct"]) + "%", ha="right" if x["strength"] < .7 else "left", va="top", fontsize=9.5)
    ax.set_xlim(0, 4.4); ax.set_ylim(-3, 43); ax.set_xlabel("合わせる強さ"); ax.set_ylabel("1回りの延び（%）"); ax.legend(fontsize=9.5, frameon=False); ax.set_title("強く合わせるほど延びは大きいが、強さ1までは式から大きく離れる（遅れ0.1秒）", fontsize=12)
    save(fig, "a3407_by_strength.png", SRC + "。100個、全部が見える。1,000回の平均。縦の細い線は95%の幅")


if __name__ == "__main__":
    main()
