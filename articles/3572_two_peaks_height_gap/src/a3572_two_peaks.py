"""3572 1周期に高さの少し違う山が2つある値を、なめらかな波で40回の記録から探すと、半分の長さの周期を選ぶ割合は山の高さの差でどう変わるか（周期探し）

共通の場（場の種3561）のばらばらの時刻とばらつきに、山が2つある値の形を乗せる。
山2つまで表せる形で探した値と、記録の回数を増やした値も出す。
"""
import csv, json, time
from common import *

REMAKE = [356101, 356102, 356103, 356104, 356105]    # 場を作り直す5通りの種
LONG, FINE = trial_freq(329), trial_freq(1599, .001)  # 周期1.5日からだけ試す・刻みを半分にする
CASES = [("主な置き方", {}), ("本当の周期2.3日", dict(period=2.3)), ("本当の周期7.3日", dict(period=7.3)), ("値の形の全体を0.7倍", dict(amp=.7)), ("値の形の全体を1.5倍", dict(amp=1.5)),
         ("正しいとみなす幅1%", dict(tol=.01)), ("正しいとみなす幅5%", dict(tol=.05)), ("試す周期を1.5日から", dict(freq=LONG)), ("試す刻みを半分", dict(freq=FINE))]
SRC = "出典：作成者が置いた架空の記録（乱数の種 3561）"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def flat(d):
    """3つ並んだ値（値・幅の下・幅の上）を csv の列に開く"""
    out = {}
    for k, v in d.items():
        out |= {f"{k}{s}": x for s, x in zip(("", "_low", "_high"), v)} if isinstance(v, list) else {k: v}
    return out


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def naive(t, y, waves=1):
    """別の作り：1つの周期ずつ、最小二乗の関数で当てはめる。waves=2 なら1周期に2回の波も一緒に"""
    best = (-1, 0.)
    for f in trial_freq():
        X = np.stack([np.ones(len(t))] + [g(2 * np.pi * k * f * t) for k in range(1, waves + 1) for g in (np.cos, np.sin)], 1)
        r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; v = 1 - (r @ r) / ((y - y.mean()) ** 2).sum()
        if v > best[0]:
            best = (v, 1 / f)
    return best[1]


def shape(t, d, diff, period=PERIOD, amp=AMP):
    """1周期に山が2つある値：1周期に2回の波（振れ1）＋1周期に1回の波（振れ＝高さの差÷2）。山の高さは 1＋差÷2 と 1−差÷2"""
    a = 2 * np.pi * (t / period + d["phase"][:, None])
    return amp * (np.cos(2 * a) + diff / 2 * np.cos(a))


def search_two(t, y, freq=None):
    """山2つまで表せる形で探す：1周期に1回の波と2回の波を一緒に当てはめ、いちばん合う周期を選ぶ"""
    f = trial_freq() if freq is None else freq; y = y - y.mean(1, keepdims=True); yy = (y * y).sum(1)
    z = np.exp(2j * np.pi * f[0] * t); step = np.exp(2j * np.pi * (f[1] - f[0]) * t); best, arg = np.full(len(t), -1.), np.zeros(len(t), int); eye = 1e-9 * np.eye(4)
    for j in range(len(f)):
        if j:
            z *= step
        w = z * z; X = np.stack([z.real, z.imag, w.real, w.imag], 2); X -= X.mean(1, keepdims=True); XT = X.transpose(0, 2, 1); g = XT @ y[:, :, None]
        v = (g * np.linalg.solve(XT @ X + eye, g)).sum((1, 2)) / yy; up = v > best; best[up] = v[up]; arg[up] = j
    return 1 / f[arg]


p, q = lambda a: list(pct_band(a)), lambda a, b: list(diff_band(a, b))


def pick(d, diff, n=RECORDS, two=False, night=False, period=PERIOD, amp=AMP, freq=None):
    t = times_nightly(d, n) if night else times_random(d, n); y = shape(t, d, diff, period, amp) + NOISE * d["e"][:, :n]
    return search_two(t, y, freq) if two else search(t, y, freq)[0]


def share(f, period=PERIOD, tol=TOL):
    """半分の長さの周期・正しい周期・2倍の周期・ほか、を選んだ割合"""
    h, r, w = near(f, period / 2, tol), near(f, period, tol), near(f, 2 * period, tol)
    return dict(half=p(h), right=p(r), other=p(~h & ~r), double=p(w), right_minus_half=q(r, h))


def main():
    out = {"field_check": check()}; d = draws(); DIFFS = (0., .25, .5, 1., 1.5, 2., 2.5, 3., 4.); F = {x: pick(d, x) for x in DIFFS}
    table = [dict(diff=x, high=1 + x / 2, low=1 - x / 2, **share(F[x])) for x in DIFFS]; T = {r["diff"]: r for r in table}
    two = [dict(diff=x, **share(pick(d, x, two=True))) for x in (0., .5, 1., 1.5, 2., 3.)]; W = {r["diff"]: r for r in two}
    counts = [dict(records=n, diff=x, **share(pick(d, x, n) if n != 40 else F[x])) for n in (20, 40, 100) for x in (.5, 1., 2., 3.)]
    cases = []
    for name, kw in CASES:
        kw = dict(kw); tol = kw.pop("tol", TOL)
        for x in (.5, 1., 2., 3.):
            cases.append(dict(name=name, diff=x, **share(pick(d, x, **kw), kw.get("period", PERIOD), tol)))
    for x in (.5, 1., 2., 3.):
        f = pick(d, x, night=True); s = share(f); al = [near(f, u) for u in look_alikes(PERIOD / 2)]; cases.append(dict(name="毎晩同じ時刻", diff=x, **s))
        if x == 1.:
            out["night_diff1"] = {"half_look_alikes": look_alikes(PERIOD / 2), "half_look_alikes_pct": [p(v) for v in al], "half": s["half"], "right": s["right"]}
    out.update(main={f"{x:g}": T[x] for x in (.5, 1., 2., 3.)}, table=table, two_peak_form=two, counts=counts, cases=cases)
    out["half_change"] = {"0.5から1": q(near(F[.5], 1.85), near(F[1.], 1.85)), "1から2": q(near(F[1.], 1.85), near(F[2.], 1.85)), "2から3": q(near(F[2.], 1.85), near(F[3.], 1.85))}
    rows = []
    for s in REMAKE:
        x = draws(s); r = dict(seed=s)
        for v in (.5, 1., 2., 3.):
            c = share(pick(x, v)); r |= {f"half_{v:g}": c["half"][0], f"right_{v:g}": c["right"][0], f"other_{v:g}": c["other"][0], f"right_minus_half_{v:g}": c["right_minus_half"][0]}
        for v in (.5, 1.):
            c = share(pick(x, v, two=True)); r |= {f"two_half_{v:g}": c["half"][0], f"two_right_{v:g}": c["right"][0], f"two_other_{v:g}": c["other"][0], f"two_right_minus_half_{v:g}": c["right_minus_half"][0]}
        rows.append(r)
    out["remake"] = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0] if k != "seed"}
    # 別の作りとの照らし合わせ（始めの20のまとまり、差1。1つの周期ずつ最小二乗の関数で当てはめる）
    t = times_random(d); y = shape(t, d, 1.) + d["e"][:, :RECORDS]; fw = pick(d, 1., two=True)
    out["naive_first20_equal"] = {"smooth": [naive(t[i], y[i]) for i in range(20)] == F[1.][:20].tolist(), "two_peak_form": [naive(t[i], y[i], 2) for i in range(20)] == fw[:20].tolist()}
    a = np.linspace(0, 1, 100001); h = np.cos(4 * np.pi * a) + .5 * np.cos(2 * np.pi * a); out["peak_gap_check_diff1"] = float(h[:1000].max() - h[49000:51000].max())
    with open(RES / "a3572_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "cases.csv", [flat(r) for r in cases]); write_csv(RES / "remake.csv", rows)
    write_csv(DATA / "by_height_gap.csv", [flat(r) for r in table]); write_csv(DATA / "two_peak_form.csv", [flat(r) for r in two]); write_csv(DATA / "by_records.csv", [flat(r) for r in counts])

    # 図1：値の形と、選ばれた周期
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 6.2), gridspec_kw={"height_ratios": [1, 1.5]}, sharey="row"); a = np.linspace(0, 1, 400)
    for i, x in enumerate((.5, 1., 2., 3.)):
        ax = axes[0, i]; h = np.cos(4 * np.pi * (a - .25)) + x / 2 * np.cos(2 * np.pi * (a - .25)); ax.plot(a * 3.7, h, color=BLUE, lw=2, label="値の形（ばらつきなし）"); ax.plot([.925, 2.775], [1 + x / 2, 1 - x / 2], ls="none", marker="v", color=INK, ms=5, label="2つの山")
        ax.set_title(f"山の高さの差 {x:g}", fontsize=11.5); ax.set_xticks([0, 1.85, 3.7]); ax.set_xticklabels(["0", "1.85", "3.7"]); ax.set_xlabel("日", fontsize=9.5); ax.set_ylim(-3, 4.2)
        ax = axes[1, i]
        for j, k in enumerate(("half", "right", "other")):
            v = T[x][k]; ax.bar(j, v[0], .62, color=BLUE, label="なめらかな波で探す" if j == 0 else None); ax.errorbar([j], [v[0]], [[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3); ax.text(j, v[0] + 2.5, f"{round_half_up(v[0], 3):g}", ha="center", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(["半分\n1.85日", "正しい\n3.7日", "ほか"], fontsize=9.5); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
    axes[0, 0].set_ylabel("値"); axes[1, 0].set_ylabel("選ばれた割合（%）"); axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper left"); axes[1, 0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("2つの山の高さが近いほど、半分の長さの周期が選ばれる", fontsize=13); fig.tight_layout()
    save(fig, "a3572_shape_and_choice.png", SRC + "。4,000通り、ばらばらの時刻に40回、ばらつき1。細い線は幅")

    # 図2：差を細かく変える
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); xs = [r["diff"] for r in table]
    for k, mk, ls, lb in (("half", "o", "-", "半分の1.85日"), ("right", "s", "--", "正しい3.7日"), ("other", "^", ":", "ほか")):
        ax.plot(xs, [r[k][0] for r in table], color=BLUE, marker=mk, ls=ls, lw=2, label=lb); ax.fill_between(xs, [r[k][1] for r in table], [r[k][2] for r in table], color=BLUE, alpha=.13, lw=0)
    ax.axvline(2, ymax=.8, color=INK, ls=":", lw=1.3, label="2つの波の大きさが同じになる差（式）"); ax.set_ylim(-2, 128); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("2つの山の高さの差（ばらつきを1として）"); ax.set_ylabel("選ばれた割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("半分の周期と正しい周期は、差が2のあたりで入れかわる", fontsize=12.5)
    save(fig, "a3572_by_height_gap.png", SRC + "。4,000通り、なめらかな波で探す。うすい帯は幅")

    # 図3：山2つの形で探す・回数を増やす
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    for ax, x in zip(axes[:2], (.5, 1.)):
        for j, k in enumerate(("half", "right", "other")):
            for dx, R, st, lb in ((-.2, T, dict(color=BLUE), "なめらかな波で探す"), (.2, W, dict(color="white", edgecolor=BLUE, lw=2), "山2つまで表せる形で探す")):
                v = R[x][k][0]; ax.bar(j + dx, v, .36, label=lb if j == 0 else None, **st); ax.text(j + dx, v + 2, f"{round_half_up(v, 1):g}", ha="center", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(["半分\n1.85日", "正しい\n3.7日", "ほか"]); ax.set_title(f"差{x:g}：探す形を変える（40回）", fontsize=11); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axes[2]
    for x, ls, mk in ((.5, "-", "o"), (1., "--", "s"), (2., "-.", "^"), (3., ":", "D")):
        r = [c for c in counts if c["diff"] == x]; ax.plot([c["records"] for c in r], [c["half"][0] for c in r], color=BLUE, ls=ls, marker=mk, lw=1.8, label=f"差{x:g}")
    ax.set_xticks([20, 40, 100]); ax.set_xlabel("記録の回数"); ax.set_title("半分の周期を選ぶ割合（なめらかな波）", fontsize=11); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left"); axes[0].set_ylabel("選ばれた割合（%）"); axes[0].set_ylim(0, 128); axes[0].set_yticks(range(0, 101, 20)); fig.tight_layout()
    save(fig, "a3572_two_peak_form.png", SRC + "。4,000通り、ばらばらの時刻")


if __name__ == "__main__":
    t0 = time.process_time(); main(); print("CPU", round(time.process_time() - t0, 1), "秒")
