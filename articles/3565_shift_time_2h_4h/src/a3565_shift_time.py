"""3565 毎晩40回の記録の時刻を前後2時間・4時間ずらすと、正しい周期を選べる割合は何ポイントずつ上がるのか？（周期探し）

毎晩ほぼ同じ時刻の記録と、時刻を前後に散らばらせた記録で、いちばん合う周期が本当の3.7日になる割合を4,000通りで数える。
毎晩4分ずつ早める記録、2つの時刻だけを使う記録、試す周期の範囲を絞ったときも並べる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

REMAKES = tuple(range(356101, 356106))
SRC = "出典：作成者が置いた架空の記録（乱数の種 3561）"


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def lab(x, nd=3):
    """図に書く数（四捨五入し、終わりの0を落とす）"""
    s = f"{round_half_up(x, nd):.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def span(v):
    """作り直しのいちばん小さい値といちばん大きい値"""
    return [float(min(v)), float(max(v))]


def moved(d, minutes=NIGHT_MIN, n=RECORDS, freq=None, **kw):
    """決まった時刻の前後 minutes 分に散らばる毎晩の記録で、選んだ周期"""
    t = times_nightly(d, n, minutes)
    return search(t, values(t, d, **kw), freq)[0]


def earlier(d, per_night=4.0):
    """毎晩 per_night 分ずつ早める（前後10分のずれは残す）。試す刻みは、記録の間隔に合わせる"""
    k = 1 - per_night / 1440; j = (2 * d["shift"][:, :RECORDS] - 1) * NIGHT_MIN / 1440
    t = d["night"][:, :RECORDS] * k + j
    return search(t, values(t, d), trial_freq() / k)[0]


def two_times(d, hours):
    """決まった時刻の hours 時間前か hours 時間後の、どちらか（前後10分のずれは残す）"""
    j = (2 * d["shift"][:, :RECORDS] - 1) * NIGHT_MIN / 1440
    t = d["night"][:, :RECORDS] + np.where(d["u"][:, 280:320] < .5, -hours, hours) / 24 + j
    return search(t, values(t, d))[0]


def tie(d):
    """ちょうど同じ時刻の記録で、同点の周期からでたらめに選ぶときの正しい割合（%）。いちばん合う周期と同点になる周期（1日あたりのくり返しの回数を
    1つ分足し引きしたもの）を全部並べ、その中の正しい周期の割合を平均する。同点のどれが計算の端数で先に選ばれても変わらない"""
    f = trial_freq(); g = 1 / moved(d, 0); away = lambda x: np.abs(x - np.round(x)); same = np.abs(away(f)[None] - away(g)[:, None]) < 1e-7
    return 100 * float(((same * near(1 / f)).sum(1) / same.sum(1)).mean())


def main():
    out = {"field_check": checked()}; rows = []; d = draws()

    def add(kind, name, ok, base):
        r = {"right": pct_band(ok), "gain": diff_band(ok, base)}
        rows.append({"kind": kind, "name": name, **dict(zip(("right_pct", "right_low", "right_high"), r["right"])), **dict(zip(("gain_pt", "gain_low", "gain_high"), r["gain"]))})
        return r

    F = {m: moved(d, m) for m in (1, 10, 30, 60, 120, 180, 240, 360, 480, 720)}; base = near(F[10])
    out["by_width"] = {str(m): add("前後の幅", f"{m}分", near(f), base) for m, f in F.items()}
    out["main"] = {"same": out["by_width"]["10"]["right"], "h2": out["by_width"]["120"], "h4": out["by_width"]["240"]}
    third = tie(d); out["exact_same_time"] = {"right_if_random_pick": third, "gain_h2": 100 * float(near(F[120]).mean()) - third, "gain_h4": 100 * float(near(F[240]).mean()) - third}
    t = times_random(d); out["random_time"] = add("くらべ", "ばらばらの時刻", near(search(t, values(t, d))[0]), base)
    e = earlier(d); out["earlier_4min"] = add("毎晩ずつ早める", "4分", near(e), base)
    k = 1 - 4 / 1440; c = look_alikes(PERIOD, k); out["earlier_4min"] |= {"moved_minutes_in_99_nights": 4 * 99, "look_alikes": c, "picked": [pct_band(near(e, p)) for p in c]}
    G = {h: two_times(d, h) for h in (2, 4)}; out["two_times"] = {str(h): add("2つの時刻だけ", f"{h}時間前か後", near(f), base) for h, f in G.items()}
    out["two_minus_spread"] = {str(h): diff_band(near(G[h]), near(F[60 * h])) for h in G}

    alt = {}
    def three_widths(key, name, how):
        v = [how(m) for m in (10, 120, 240)]; alt[key] = [add(name, w, x, v[0]) for w, x in zip(("10分", "2時間", "4時間"), v)]
    for key, name, kw in (("period_2.3", "周期2.3日", dict(period=2.3)), ("period_7.3", "周期7.3日", dict(period=7.3)), ("amp_0.7", "振れ0.7", dict(amp=.7)), ("amp_1.5", "振れ1.5", dict(amp=1.5)), ("fine_step", "試す刻みを半分", dict(freq=trial_freq(1599, .001))), ("from_1.5_days", "試す周期を1.5日から", dict(freq=trial_freq(329))), ("records_20", "20回", dict(n=20)), ("records_100", "100回", dict(n=100))):
        three_widths(key, name, lambda m: near(moved(d, m, **kw), kw.get("period", PERIOD)))
    for tol in (.01, .05): three_widths(f"tol_{tol}", f"正しいとみなす幅{int(100 * tol)}%", lambda m: near(F[m], tol=tol))
    out["alt"] = alt

    re = []
    for s in REMAKES:
        q = draws(s); a, b, c4, e4 = (100 * float(near(f).mean()) for f in (moved(q), moved(q, 120), moved(q, 240), earlier(q)))
        re.append({"seed": s, "same": a, "h2": b, "h4": c4, "gain_h2": b - a, "gain_h4": c4 - a, "earlier_4min": e4, "gain_earlier": e4 - a, "right_if_random_pick": tie(q)})
    out["remake"] = re; out["remake_span"] = {k: span([r[k] for r in re]) for k in re[0] if k != "seed"}
    dump(out, "a3565_main.json"); write(RES / "a3565_conditions.csv", rows)
    write(DATA / "a3565_found_periods.csv", [{"run": i + 1, "within_10min": float(F[10][i]), "within_2h": float(F[120][i]), "within_4h": float(F[240][i]), "earlier_4min": float(e[i])} for i in range(RUNS)])

    # 図1：前後の幅と正しい割合
    fig, ax = plt.subplots(figsize=(9.6, 4.9)); ms = list(F); x = np.arange(len(ms)); v = [out["by_width"][str(m)]["right"] for m in ms]
    ax.axhline(out["random_time"]["right"][0], color=BLUE, lw=1.6, ls="--", label=f"ばらばらの時刻の40回（{lab(out['random_time']['right'][0])}%）")
    ax.axhline(third, color=INK, lw=1.3, ls=":", label=f"ちょうど同じ時刻で、同点をでたらめに選ぶとき（{lab(third)}%）")
    ax.plot(x, [q[0] for q in v], color=GREEN, lw=1.6, zorder=2)
    for i, (m, q) in enumerate(zip(ms, v)):
        ax.plot(i, q[0], "o", ms=9, color=ORANGE if m <= 10 else GREEN, zorder=4); ax.vlines(i, q[1], q[2], color=INK, lw=1.3, zorder=5)
        ax.annotate(lab(q[0]), (i, q[0]), (-6 if m <= 60 else 8 if m <= 240 else 0, 11 if m <= 60 else -20), textcoords="offset points", ha="center", fontsize=10)
    ax.plot([], [], "o", ms=9, color=ORANGE, label="毎晩ほぼ同じ時刻（前後1分・10分）"); ax.plot([], [], "o", ms=9, color=GREEN, label="時刻を前後にずらした記録")
    ax.set_xticks(x, [f"{m}分" if m < 120 else f"{m // 60}時間" for m in ms]); ax.set(ylim=(0, 92), xlabel="決まった時刻から前後にずらす幅（横の目盛りは等間隔ではない）", ylabel="正しい周期を選べた割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right", bbox_to_anchor=(1, .02)); ax.set_title("前後30分・1時間のずらしでは、同点をでたらめに選ぶときより低い")
    save(fig, "a3565_by_width.png", SRC + "。毎晩40回、4,000通り。細い縦の線は95%の幅")

    # 図2：ずらし方の種類
    fig, ax = plt.subplots(figsize=(10, 4.9)); sp = out["remake_span"]
    items = [("前後10分", v[ms.index(10)], ORANGE, "same"), ("毎晩4分ずつ\n早める", out["earlier_4min"]["right"], BROWN, "earlier_4min"), ("前後2時間に\n散らばらせる", v[ms.index(120)], GREEN, "h2"), ("2時間前か\n2時間後だけ", out["two_times"]["2"]["right"], GREEN, None), ("前後4時間に\n散らばらせる", v[ms.index(240)], GREEN, "h4"), ("4時間前か\n4時間後だけ", out["two_times"]["4"]["right"], GREEN, None)]
    for i, (l, q, c, key) in enumerate(items):
        ax.bar(i, q[0], .6, color=c if key else "white", edgecolor=c, lw=2); ax.vlines(i, q[1], q[2], color=INK, lw=1.3, zorder=5)
        if key: ax.plot(i + .39 + np.zeros(5), [r[key] for r in re], "o", ms=4, color=GRAY, zorder=4, label="作り直し5通り" if i == 0 else None)
        ax.text(i, q[2] + 1.5, lab(q[0]) + "%", ha="center", fontsize=10.5)
    ax.set_xticks(range(len(items)), [i[0] for i in items]); ax.set(ylim=(0, 88), ylabel="正しい周期を選べた割合（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("毎晩4分ずつ早めても上がらない。間隔が一定のままだと、別の周期が相手になる"); save(fig, "a3565_kinds_of_shift.png", SRC + "。毎晩40回、4,000通り。細い縦の線は95%の幅。白抜きは2つの時刻だけの記録")

    # 図3：試す周期の範囲で向きが変わる
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, (l, g) in zip(axs, (("試す周期を約0.62日から", [out["main"]["same"], out["main"]["h2"]["right"], out["main"]["h4"]["right"]]), ("試す周期を1.5日から", [r["right"] for r in alt["from_1.5_days"]]))):
        for i, (q, c) in enumerate(zip(g, (ORANGE, GREEN, GREEN))): ax.bar(i, q[0], .6, color=c); ax.vlines(i, q[1], q[2], color=INK, lw=1.3); ax.text(i, q[2] + 1.5, lab(q[0]) + "%", ha="center")
        ax.set_xticks(range(3), ["前後10分", "前後2時間", "前後4時間"]); ax.set_title(l, fontsize=12)
    axs[0].set(ylim=(0, 100), ylabel="正しい周期を選べた割合（%）"); h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, GREEN)]
    fig.legend(h, ["毎晩同じ時刻（前後10分）", "時刻を前後にずらした記録"], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.07)); fig.suptitle("相手の周期を試す範囲から外せば、ずらすほうが少し低い", fontsize=13); fig.tight_layout()
    save(fig, "a3565_trial_range.png", SRC + "。毎晩40回、4,000通り。細い縦の線は95%の幅", y=-.09)


if __name__ == "__main__":
    main()
