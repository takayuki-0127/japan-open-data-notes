"""3234 「1周でどのねじも目標の1割より多く回らなくなったら終わり」と決めると、終わるまでに平均何周かかり、遅い1割の組は何周なのか？（ねじ締めの順番）

共通の場（場の種3225）の8本・20,000組を1番から順に締め、どのねじの増えた力も目標の10%以下だった周で終わる（その周も数える）。
ぶれは周ごとに種を分けて引くので、1周ずつ作って使い、終わった組は先へ進めない。場面の種は使わない。
"""
import json
import numpy as np
from common import (make_noise, drop_table, mixed_drop, around, across, tighten, turn_one, weakest, spread, has_weak,
                    mean_band, q_inv, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED, SETS, BOLTS, BOLTS_MAX, NOISE,
                    RES, DATA, save, plt, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の部品とねじ（記事3234。乱数の種 3225）"
LAPS = 30


def band(x, k=1.0):
    return [k * v for v in mean_band(x)]


def lap_noise(seed, r, flat=False):
    """r 周目（0から）のぶれのもと。共通の場の make_noise の r 周目と同じ列"""
    if flat:
        return (np.random.default_rng([seed, 1000 + r]).random((SETS, BOLTS_MAX)) * 2 - 1) * np.sqrt(3)
    return np.random.default_rng([seed, r]).standard_normal((SETS, BOLTS_MAX))


def run(seed=FIELD_SEED, line=.1, order=None, noise=NOISE, c=None, loosen=False, flat=False, laps=LAPS):
    """終わった周（終わらない組は0）と、終わったときの力［組×ねじ］。数えるのは増えた力だけで、ゆるめた分は数えない"""
    order = around() if order is None else order; c = drop_table() if c is None else c
    n = SETS if noise else 1
    live = np.arange(n); F = np.zeros((n, BOLTS)); stop = np.zeros(n, int); end = np.full((n, BOLTS), np.nan)
    for r in range(laps):
        z = lap_noise(seed, r, flat)[live] if noise else np.zeros((n, BOLTS))[live]
        cc = c[live] if c.ndim == 3 else c; top = np.zeros(len(live))
        for i in order:
            top = np.maximum(top, turn_one(F, i, 1 + noise * z[:, i], cc, None, loosen))
        done = top <= line; stop[live[done]] = r + 1; end[live[done]] = F[done]
        live, F = live[~done], F[~done]
        if not len(live):
            break
    return stop, end


def summary(w, G):
    ok = w > 0; v = w[ok]; H = G[ok]
    return {"not_ended": int((~ok).sum()), "laps": band(v), "q50": int(q_inv(v, .5)), "q90": int(q_inv(v, .9)), "max": int(v.max()),
            "mean_force": band(100 * H.mean(1)), "weakest": band(weakest(H)), "strongest": band(100 * H.max(1)),
            "spread": band(spread(H)), "below80_pct": band(has_weak(H), 100)}


def flat_row(name, d):
    o = {"case": name}
    for k, v in d.items():
        if isinstance(v, list):
            o[k], o[k + "_low"], o[k + "_high"] = v
        else:
            o[k] = v
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    w, G = run(); out["main"] = summary(w, G)
    out["main"]["nine_or_more_pct"] = band(w >= 9, 100); out["main"]["ten_or_more_pct"] = band(w >= 10, 100)
    share = [{"laps": k, "sets": int((w == k).sum()), "share_pct": float(100 * np.mean(w == k))} for k in range(1, w.max() + 1)]
    out["share"] = share; wcsv(DATA / "laps_share.csv", share)
    # 共通の場の tighten で6周まで流した「増やした力の最大」から数えた終わりと、6周までに終わった組で比べる
    z6 = make_noise(laps=6); F6, t6, _ = tighten(z6, aims=(1,) * 6); t6 = np.array(t6) <= .1
    first = np.where(t6.any(0), t6.argmax(0) + 1, 0); early = (w > 0) & (w <= 6)
    out["same_as_common"] = {"sets_compared": int(early.sum()), "laps_equal": bool((first == np.where(early, w, 0)).all()),
                             "force_equal": bool(np.array_equal(np.array(F6)[w[early] - 1, np.where(early)[0]], G[early]))}
    del z6, F6, t6
    # ---- 終わりを決めずに回し続けたときの、周ごとの力 ----
    F = np.zeros((SETS, BOLTS)); H = np.zeros((1, BOLTS)); c = drop_table(); by_lap = []
    for r in range(12):
        z = lap_noise(FIELD_SEED, r); top = np.zeros(SETS); ct = 0.0
        for i in around():
            top = np.maximum(top, turn_one(F, i, 1 + NOISE * z[:, i], c)); ct = max(ct, float(turn_one(H, i, np.ones(1), c)[0]))
        by_lap.append({"lap": r + 1, "mean_force": float(100 * F.mean()), "weakest": float(weakest(F).mean()),
                       "strongest": float(100 * F.max(1).mean()), "largest_turn": float(100 * top.mean()),
                       "calm_mean_force": float(100 * H.mean()), "calm_weakest": float(weakest(H)[0]), "calm_largest_turn": 100 * ct})
    out["by_lap"] = by_lap; wcsv(DATA / "by_lap.csv", by_lap)

    # ---- 置き方を変える ----
    rows = [flat_row("主な場", summary(w, G))]
    for l in (.05, .15, .2, .3):
        rows.append(flat_row(f"線{round(l * 100)}%", summary(*run(line=l))))
    for nz in (.02, .05, .15, .2):
        rows.append(flat_row(f"ぶれ{round(nz * 100)}%", summary(*run(noise=nz))))
    for nm, k in (("均しくばらつくぶれ", dict(flat=True)), ("抜け10%", dict(c=drop_table(drop=.1))), ("抜け20%", dict(c=drop_table(drop=.2))),
                  ("離れるごとに0.7倍", dict(c=drop_table(far=.7))), ("離れるごとに0.3倍", dict(c=drop_table(far=.3))),
                  ("ねじごとに違う抜け", dict(c=mixed_drop())), ("向かい合わせに締める", dict(order=across())),
                  ("強すぎるねじはゆるめて合わせる（40周まで）", dict(loosen=True, laps=40))):
        rows.append(flat_row(nm, summary(*run(**k))))
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    cw, cG = run(noise=0); out["calm"] = {"laps": int(cw[0]), "mean_force": float(100 * cG.mean()), "weakest": float(weakest(cG)[0]),
                                          "strongest": float(100 * cG.max())}
    out["remake"] = [flat_row(str(s), summary(*run(seed=s))) for s in range(322501, 322506)]
    with open(RES / "a3234_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1 ----
    m = out["main"]; fig, ax = plt.subplots(figsize=(8.5, 4.4)); xs = [s["laps"] for s in share]; ys = [s["share_pct"] for s in share]
    ax.bar(xs, ys, .7, color=ORANGE, label="終わった周ごとの組の割合（ぶれ10%）")
    for x, y in zip(xs, ys):
        if y > 0:
            ax.text(x, y + .4, lab(y, 2 if y >= .05 else 3), ha="center", fontsize=8.5)
    ax.plot([m["laps"][0]], [25.4], "v", color=INK, ms=8, label=f"平均 {lab(m['laps'][0])}周")
    ax.plot([m["q90"]], [12.8], "v", color="white", mec=INK, ms=8, label=f"90%点 {m['q90']}周")
    ax.plot([out["calm"]["laps"]], [0.9], "D", color=GRAY, mec=INK, mew=.5, ms=8, clip_on=False, label=f"ぶれがない場 {out['calm']['laps']}周")
    ax.set_xticks(range(1, xs[-1] + 1)); ax.set_xlabel("終わるまでの周の数（終わりを決めた周も数える）"); ax.set_ylabel("組の割合（%）"); ax.set_ylim(0, 27)
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("どのねじも1割より多く回らなくなるまでの周の数", fontsize=12)
    save(fig, "a3234_laps_share.png", SRC + "。8本・順に締める・20,000組")

    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5)); x = [b["lap"] for b in by_lap]
    for k, mk, ls, lb in (("strongest", "^", "--", "いちばん強いねじ"), ("mean_force", "o", "-", "8本の平均"), ("weakest", "v", "--", "いちばん弱いねじ")):
        ax.plot(x, [b[k] for b in by_lap], ls, marker=mk, color=ORANGE, label=f"{lb}（ぶれ10%）")
    ax.plot(x, [b["calm_mean_force"] for b in by_lap], "-", marker="s", ms=4, color=GRAY, label="8本の平均（ぶれがない場）")
    ax.axhline(100, color=INK, ls=":", lw=1); ax.text(12.65, 100, "目標", fontsize=8.5, va="center"); ax.set_xlim(.45, 12.6)
    ax.set_ylim(0, 130); ax.set_xticks(x); ax.set_xlabel("周の数（終わりを決めずに回し続ける）"); ax.set_ylabel("力（目標を100とした%）")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("ぶれがあると、平均の力は目標を超えて増えていく", fontsize=12)
    save(fig, "a3234_force_by_lap.png", SRC + "。20,000組の平均")

    # ---- 図3 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), sharey=True); by = {q["case"]: q for q in rows}
    for ax, names, xl, tt in ((axes[0], [("5%", "線5%"), ("10%", "主な場"), ("15%", "線15%"), ("20%", "線20%"), ("30%", "線30%")], "終わりの線（目標に対する%、ぶれは10%）", "線を変える"),
                              (axes[1], [("0", None), ("2%", "ぶれ2%"), ("5%", "ぶれ5%"), ("10%", "主な場"), ("15%", "ぶれ15%"), ("20%", "ぶれ20%")], "締めのぶれ（線は10%）", "ぶれを変える")):
        for j, (lb, nm) in enumerate(names):
            v = out["calm"]["laps"] if nm is None else by[nm]["laps"]
            ax.bar(j, v, .6, color=GRAY if nm is None else ORANGE, label=None if (nm is not None and j != 1) else ("ぶれがない場" if nm is None else "平均"))
            ax.text(j, v - .25, lab(v) if nm else f"{v}", ha="center", va="top", fontsize=9.5)
            if nm:
                ax.plot([j], [by[nm]["q90"]], "_", color=INK, ms=26, mew=2, label="90%点" if j == 1 else None)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([n[0] for n in names]); ax.set_xlabel(xl, fontsize=10); ax.set_title(tt, fontsize=12)
        ax.legend(frameon=False, fontsize=9, loc="upper right" if ax is axes[0] else "upper left")
    axes[0].set_ylabel("終わるまでの周の数"); axes[0].set_ylim(0, 15); fig.tight_layout()
    save(fig, "a3234_line_and_noise.png", SRC + "。8本・順に締める・20,000組")


if __name__ == "__main__":
    main()
