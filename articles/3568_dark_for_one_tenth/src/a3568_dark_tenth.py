"""3568 周期の1割の間だけ暗くなる値を、なめらかな波の形で探すと、40回の記録で正しい周期を選べる割合は、なめらかに変わる値より何ポイント低いのか？（周期探し）

1周期の1割の間だけ低くなる値を作り、なめらかな波で探したときと、1割だけ低い形で探したときの正しい割合を4,000通りで数える。
暗い間の長さと深さも変え、長くすると向きが逆になることを並べる。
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


DEPTH, WIDTH = 2.0, 0.1        # 暗い間の深さ（なめらかな波の山から谷までと同じ）と、周期に占める割合
BINS, LOW = 20, 2              # 形を合わせる探し方：1周期を20に分け、続く2つ（1割）だけ低い形


def dark(t, d, width=WIDTH, depth=DEPTH, period=PERIOD):
    """周期のうち width の間だけ depth 低くなる値（ほかの間は0）"""
    return np.where((t / period + d["phase"][:, None]) % 1 < width, -depth, 0.)


def box(t, y):
    """暗い間の形で探す：1周期を20に分け、続く2つだけ低い形を当てはめる。その2つに2回以上の記録がある所だけ。合い具合の数え方は、なめらかな波と同じ"""
    f = trial_freq(); y = y - y.mean(1, keepdims=True); n = t.shape[1]; yy = (y * y).sum(1)
    best, arg = np.full(RUNS, -1.), np.zeros(RUNS, int); row = np.arange(RUNS)[:, None] * BINS
    for j, g in enumerate(f):
        i = (row + ((t * g) % 1 * BINS).astype(int)).ravel()
        s = np.bincount(i, y.ravel(), RUNS * BINS).reshape(RUNS, BINS); c = np.bincount(i, minlength=RUNS * BINS).reshape(RUNS, BINS)
        s = sum(np.roll(s, -k, 1) for k in range(LOW)); c = sum(np.roll(c, -k, 1) for k in range(LOW))
        v = np.where((c >= 2) & (c < n) & (s < 0), s * s * n / np.maximum(c * (n - c), 1), 0).max(1) / yy
        up = v > best; best[up] = v[up]; arg[up] = j
    return 1 / f[arg]


def even_depth(width):
    """値の散らばりを、振れ1のなめらかな波とそろえる深さ（1÷√2 を、割合の散らばりで割る）"""
    return float(1 / np.sqrt(2 * width * (1 - width)))


def main():
    out = {"field_check": checked()}; rows = []; d = draws(); t = times_random(d); e = d["e"][:, :RECORDS]
    S = search(t, values(t, d))[0]; base = near(S)

    def add(kind, name, ok, against=None):
        q = pct_band(ok); g = diff_band(ok, base if against is None else against)
        rows.append({"kind": kind, "name": name, "right_pct": q[0], "low": q[1], "high": q[2], "gap_pt": g[0], "gap_low": g[1], "gap_high": g[2]}); return {"right": q, "gap": g}

    y = dark(t, d) + e; W = search(t, y)[0]; X = box(t, y); Z = box(t, values(t, d)); H = search(t, dark(t, d, .5) + e)[0]
    a, b, c = add("なめらかな波で探す", "なめらかに変わる値", base), add("なめらかな波で探す", "1割暗い値", near(W)), add("形を合わせて探す", "1割暗い値", near(X))
    out["main"] = {"smooth": a["right"], "dark": b["right"], "lower_by": diff_band(base, near(W)), "dark_box": c["right"], "box_gain": diff_band(near(X), near(W)), "smooth_box": pct_band(near(Z)), "half_dark": add("暗い間の長さ", "5割", near(H))}
    parts = {"1": PERIOD, "1/2": PERIOD / 2, "1/3": PERIOD / 3, "1/4": PERIOD / 4}
    out["picked"] = {k: {**{q: pct_band(near(f, p)) for q, p in parts.items()}, "other": pct_band(~np.any([near(f, p) for p in parts.values()], 0))} for k, f in (("smooth", S), ("dark", W), ("dark_box", X))}
    k = (dark(t, d) < 0).sum(1); out["records_in_dark"] = {"mean": float(k.mean()), "first_run": int(k[0]), "groups": {l: {"runs": int(g.sum()), "right": pct_band(near(W)[g]), "right_box": pct_band(near(X)[g])} for l, g in (("0〜2回", k <= 2), ("3〜5回", (k >= 3) & (k <= 5)), ("6回以上", k >= 6))}}
    out["by_width"] = {}; out["by_width_even"] = {}
    for w in (.05, .1, .2, .3, .5, .7):
        l = f"{lab(10 * w, 1)}割"; out["by_width"][str(w)] = add("暗い間の長さ", l, near(W)) if w == .1 else out["main"]["half_dark"] if w == .5 else add("暗い間の長さ", l, near(search(t, dark(t, d, w) + e)[0]))
        out["by_width_even"][str(w)] = add("暗い間の長さ（散らばりをそろえた深さ）", l, near(search(t, dark(t, d, w, even_depth(w)) + e)[0])) | {"depth": even_depth(w)}
    out["by_depth"] = {str(q): {"wave": add("深さ・なめらかな波で探す", str(q), near(search(t, dark(t, d, depth=q) + e)[0])), "box": add("深さ・形を合わせて探す", str(q), near(box(t, dark(t, d, depth=q) + e)))} for q in (4, 6, 10)}
    t1 = times_random(d, 100); e1 = d["e"][:, :100]; y1 = dark(t1, d) + e1; s1 = near(search(t1, values(t1, d))[0]); out["records_100"] = {"smooth": pct_band(s1), "dark": add("100回", "なめらかな波で探す", near(search(t1, y1)[0]), s1), "box": add("100回", "形を合わせて探す", near(box(t1, y1)), s1)}

    alt = {}
    for key, name, p, amp, freq in (("period_2.3", "周期2.3日", 2.3, 1, None), ("period_7.3", "周期7.3日", 7.3, 1, None), ("size_0.7", "振れ0.7・深さ1.4", PERIOD, .7, None), ("size_1.5", "振れ1.5・深さ3", PERIOD, 1.5, None), ("from_1.5_days", "試す周期を1.5日から", PERIOD, 1, trial_freq(329)), ("fine_step", "試す刻みを半分", PERIOD, 1, trial_freq(1599, .001))):
        q = near(search(t, values(t, d, p, amp), freq)[0], p); v = {w: near(search(t, dark(t, d, w, 2 * amp, p) + e, freq)[0], p) for w in (.1, .5)}
        alt[key] = {"name": name, "smooth": pct_band(q), "dark": pct_band(v[.1]), "lower_by": diff_band(q, v[.1]), "half_dark": pct_band(v[.5]), "half_minus_smooth": diff_band(v[.5], q)}
    for tol in (.01, .05): q, v, h = (near(f, tol=tol) for f in (S, W, H)); alt[f"tol_{tol}"] = {"name": f"正しいとみなす幅{int(100 * tol)}%", "smooth": pct_band(q), "dark": pct_band(v), "lower_by": diff_band(q, v), "half_dark": pct_band(h), "half_minus_smooth": diff_band(h, q)}
    out["alt"] = alt

    re = []
    for s in REMAKES:
        q = draws(s); u = times_random(q); n = q["e"][:, :RECORDS]; pc = lambda f: 100 * float(near(f).mean()); yy = dark(u, q) + n
        g = {"seed": s, "smooth": pc(search(u, values(u, q))[0]), "dark": pc(search(u, yy)[0]), "dark_box": pc(box(u, yy)), "half_dark": pc(search(u, dark(u, q, .5) + n)[0]), "half_dark_even": pc(search(u, dark(u, q, .5, even_depth(.5)) + n)[0])}
        re.append(g | {"lower_by": g["smooth"] - g["dark"], "box_gain": g["dark_box"] - g["dark"], "half_minus_smooth": g["half_dark"] - g["smooth"], "half_even_minus_smooth": g["half_dark_even"] - g["smooth"]})
    out["remake"] = re; out["remake_span"] = {k: span([r[k] for r in re]) for k in re[0] if k != "seed"}
    dump(out, "a3568_main.json"); write(RES / "a3568_conditions.csv", rows)
    write(DATA / "a3568_found_periods.csv", [{"run": i + 1, "smooth": float(S[i]), "dark_tenth": float(W[i]), "dark_tenth_by_shape": float(X[i]), "dark_half": float(H[i])} for i in range(RUNS)])

    # 図1：値の形
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True); g = np.linspace(0, 1, 2001); ph = (t[0] / PERIOD + d["phase"][0]) % 1
    for ax, l, line, v in zip(axs, ("なめらかに変わる値", "1割の間だけ暗い値", "5割の間暗い値"), (np.sin(2 * np.pi * g), np.where(g < .1, -2., 0.), np.where(g < .5, -2., 0.)), (values(t, d), y, dark(t, d, .5) + e)):
        ax.plot(ph * PERIOD, v[0], "o", ms=5, color=LIGHT, label="記録（1つ目のまとまりの40回）"); ax.plot(g * PERIOD, line, color=BLUE, lw=2.2, label="ばらつきを足す前の値"); ax.set(xlabel="1周期の中の位置（日）", xlim=(0, PERIOD)); ax.set_title(l, fontsize=12)
    axs[0].set_ylabel("値"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.07)); fig.suptitle(f"周期の1割だけ暗い値では、暗い間に入る記録は40回のうち平均{lab(k.mean(), 1)}回", fontsize=13); fig.tight_layout()
    save(fig, "a3568_shapes.png", SRC + "。1つ目のまとまりだけの例。3.7日の周期で重ねて描いた", y=-.08)

    # 図2：選ばれた周期の内わけ
    fig, ax = plt.subplots(figsize=(9.8, 4.8)); xs = ["3.7日\n（正しい）", "半分\n（1.85日）", "3分の1\n（約1.23日）", "4分の1\n（0.925日）", "ほか"]
    for j, (key, l, kw) in enumerate((("dark", "なめらかな波で探す", dict(color=BLUE, edgecolor=BLUE)), ("dark_box", "1割だけ暗い形で探す", dict(color="white", edgecolor=BLUE)))):
        for i, q in enumerate(out["picked"][key].values()): X0 = i + (j - .5) * .38; ax.bar(X0, q[0], .34, lw=1.8, label=l if i == 0 else None, **kw); ax.vlines(X0, q[1], q[2], color=INK, lw=1.2, zorder=5); ax.text(X0, q[2] + 1.2, lab(q[0]), ha="center", fontsize=9.5)
    ax.axhline(a["right"][0], xmin=.02, xmax=.18, color=INK, ls=":", lw=1.6); ax.text(-.4, a["right"][0] + 1.8, f"なめらかに変わる値なら{lab(a['right'][0])}%", fontsize=10)
    ax.set_xticks(range(5), xs); ax.set(ylim=(0, 100), xlabel="選んだ周期（それぞれ2%以内）", ylabel="まとまりの割合（%）"); ax.legend(frameon=False, loc="upper center"); ax.set_title("1割だけ暗い値では、正しい周期も半分の周期も同じくらいしか選ばれない")
    save(fig, "a3568_picked_periods.png", SRC + "。ばらばらの40回、4,000通り。細い縦の線は95%の幅", y=-.05)

    # 図3：暗い間の長さ
    fig, ax = plt.subplots(figsize=(9.8, 4.9)); ws = list(out["by_width"]); x = [10 * float(w) for w in ws]
    for key, l, kw, dy in (("by_width", "深さ2（山から谷までをそろえる）", dict(ls="-", mfc=BLUE), 9), ("by_width_even", "値の散らばりをそろえた深さ", dict(ls="--", mfc="white"), -17)):
        v = [out[key][w]["right"] for w in ws]; ax.plot(x, [q[0] for q in v], marker="o", ms=7, color=BLUE, mew=1.6, label=l, zorder=3, **kw)
        for w, i, q in zip(ws, x, v):
            ax.vlines(i, q[1], q[2], color=INK, lw=1.2, zorder=5)
            if key == "by_width" or float(w) >= .2: ax.annotate(lab(q[0]), (i, q[0]), (12 if key == "by_width_even" and w == "0.2" else 0, dy), textcoords="offset points", ha="center", fontsize=9.5)
    ax.axhline(a["right"][0], color=INK, ls=":", lw=1.4, label=f"なめらかに変わる値（{lab(a['right'][0])}%）"); ax.set_xticks([.5, 1, 2, 3, 5, 7], ["0.5割", "1割", "2割", "3割", "5割", "7割"]); ax.set(ylim=(0, 104), xlim=(0, 7.6), xlabel="周期のうち、暗い間の長さ", ylabel="正しい周期を選べた割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("5割の間暗い値は、深さ2ならなめらかな値より高く、散らばりをそろえると低い"); save(fig, "a3568_by_dark_length.png", SRC + "。ばらばらの40回、4,000通り、なめらかな波で探す。細い縦の線は95%の幅")


if __name__ == "__main__":
    main()
