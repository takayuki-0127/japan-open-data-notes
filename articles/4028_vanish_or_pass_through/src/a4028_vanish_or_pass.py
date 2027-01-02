"""4028 ふれた所で消える輪と、ふれても通り抜ける輪で、線の長さの合計は何割違うか"""
import csv, json
from common import *

NO, YEARS3 = 4028, (30, 60, 90)
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、場の乱数の種 {FIELD_SEED}）"
r4 = lambda v: round_half_up(v, 4)
q_of = lambda v, q: [r4(x) for x in np.quantile(v, q, method="inverted_cdf")]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, newline="", encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def ratio(a, b):
    """合わせた割合（和÷和、%）・幅の下・幅の上"""
    a, b = np.asarray(a, float), np.asarray(b, float); q = a.sum() / b.sum(); h = 1.96 * (a - q * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return [r4(100 * v) for v in (q, q - h, q + h)]


def two(year, seed=FIELD_SEED, fields=FIELDS):
    """原ごとの、消える輪の線・通り抜ける輪の線（m）・生まれた輪の数"""
    out = []
    for k in range(fields):
        born, place = make_field(seed, k); n = int(np.searchsorted(born, year)); out.append((look(born, place, year)[4], TURN * SPEED * (year - born[:n]).sum(), n))
    return np.array(out)


def march(born, place, back=None, cell=0.5, dt=0.5, n_dir=360, wide=WIDE):
    """別の作り：原をマスに分け、輪の先を少しずつ進め、先に通られたマスで止める。back 年たったマスは元に戻る（None は戻らない）。30・60・90年目の、輪×向きの残る表"""
    m = int(wide / cell); when = np.full(m * m, -1e9); own = np.full(m * m, -1); th = (np.arange(n_dir) + 0.5) * TURN / n_dir; c, s = np.cos(th), np.sin(th)
    ok = np.zeros((len(born), n_dir), bool); I = np.zeros(0, int); A = np.zeros(0, int); nxt = 0; snap = {}
    for step in range(int(round(LAST / dt)) + 1):
        t = step * dt; new = int(np.searchsorted(born, t, side="right"))
        if new > nxt: I = np.r_[I, np.repeat(np.arange(nxt, new), n_dir)]; A = np.r_[A, np.tile(np.arange(n_dir), new - nxt)]; nxt = new
        r = SPEED * (t - born[I]); x = np.floor((place[I, 0] + r * c[A]) / cell).astype(int) % m; y = np.floor((place[I, 1] + r * s[A]) / cell).astype(int) % m; z = x * m + y
        dead = (own[z] >= 0) & (own[z] != I)
        if back is not None: dead &= t - when[z] <= back
        I, A, z = I[~dead], A[~dead], z[~dead]; when[z] = t; own[z] = I
        if t in YEARS3: now = ok.copy(); now[I, A] = True; snap[int(t)] = now
    return snap


def line_of(ok, born, year): return ok.mean(1) * TURN * SPEED * np.maximum(year - born, 0)


def born_inside(born, place):
    """生まれた時に、ほかの輪の円の内側だった輪"""
    d = (place[:, None] - place[None] + WIDE / 2) % WIDE - WIDE / 2; return (np.hypot(d[..., 0], d[..., 1]) < SPEED * (born[:, None] - born[None])).any(1)


def first_entry(born, place, n_dir):
    """輪×向き：線がはじめてほかの輪の円に入る時（式。速さはどの輪も同じ、輪は端の回りこみより小さい）。入らなければ無限大、始めから内側なら生まれた時"""
    th = (np.arange(n_dir) + 0.5) * TURN / n_dir; late = born[:, None] - born[None]
    gap = (place[None] - place[:, None] + WIDE / 2) % WIDE - WIDE / 2; d2 = (gap ** 2).sum(2); np.fill_diagonal(d2, np.inf)
    D = np.empty((len(born), n_dir)); inside = (np.sqrt(d2) < SPEED * late).any(1)
    for a, t in enumerate(th):
        low = 2 * (gap[..., 0] * np.cos(t) + gap[..., 1] * np.sin(t) + SPEED * late)
        with np.errstate(divide="ignore", invalid="ignore"): D[:, a] = born + np.where(low > 0, (d2 - (SPEED * late) ** 2) / low, np.inf).min(1) / SPEED
    D[inside] = born[inside, None]
    return D, inside


def comes_back(born, place, back, dt=1.0, n_dir=180):
    """通られた所が back 年で元に戻る場。輪×向きの、線が消える時と、円の内側に生まれた輪。
    円の外に生まれた輪は、ほかの円に入るときに必ず相手の広がる線と出会うので、消える時は戻らない場と同じ（式）。
    内側に生まれた輪だけを年の刻みで進め、back 年以内にほかの輪の残っている線が通った所に来たら消す"""
    D, inside = first_entry(born, place, n_dir); D[inside] = np.inf; th = (np.arange(n_dir) + 0.5) * TURN / n_dir; c, s = np.cos(th), np.sin(th)
    who = np.flatnonzero(inside); I = np.zeros(0, int); A = np.zeros(0, int); nxt = 0
    for step in range(int(round(LAST / dt)) + 1):
        t = step * dt; n = int(np.searchsorted(born, t, side="right")); new = int(np.searchsorted(born[who], t, side="right"))
        if new > nxt: I = np.r_[I, np.repeat(who[nxt:new], n_dir)]; A = np.r_[A, np.tile(np.arange(n_dir), new - nxt)]; nxt = new
        if not len(I): continue
        r = SPEED * (t - born[I]); x, y = place[I, 0] + r * c[A], place[I, 1] + r * s[A]
        gx = x[:, None] - place[None, :n, 0]; gx -= WIDE * np.rint(gx / WIDE); gy = y[:, None] - place[None, :n, 1]; gy -= WIDE * np.rint(gy / WIDE); d2 = gx * gx + gy * gy
        hit = (d2 < (SPEED * (t - born[:n])) ** 2) & (d2 >= (SPEED * np.maximum(t - born[:n] - back, 0)) ** 2); hit[np.arange(len(I)), I] = False
        a, j = np.nonzero(hit); at = born[j] + np.sqrt(d2[a, j]) / SPEED; way = (np.arctan2(gy[a, j], gx[a, j]) % TURN / TURN * n_dir).astype(int) % n_dir
        dead = np.zeros(len(I), bool); dead[a[D[j, way] >= at - 1.01 * dt]] = True
        D[I[dead], A[dead]] = t; I, A = I[~dead], A[~dead]
    return D, inside


def main():
    got = rounded(field_check()); years = list(range(15, 91, 15)); X = {T: two(T) for T in years}; out = {}
    for T in years:
        a, b, n = X[T].T; q = 100 * a[b > 0] / b[b > 0]; f = 100 * keep_by_formula(T); o = np.argsort(n, kind="stable"); cut = np.array_split(o, 3)
        out[T] = {"通り抜ける（m）": r4(b.mean()), "消える（m）": r4(a.mean()), "残る割合（和÷和、%。幅の下・上）": ratio(a, b), "式（%）": r4(f), "違い（%）": r4(100 - 100 * a.sum() / b.sum()), "原ごとの割合の平均": r4(q.mean()),
                  "原ごとの0・10・50・90・100%点": q_of(q, [0, .1, .5, .9, 1]), "式から5ポイントより外れる原（%）": r4(100 * (abs(q - f) > 5).mean()), "生まれた輪が少ない・中・多い3分の1の原の割合（和÷和）と輪の数": [[r4(100 * a[c].sum() / b[c].sum()), r4(n[c].mean())] for c in cut]}
    again = {T: [ratio(*two(T, NO * 100 + i, 1000)[:, :2].T)[0] for i in range(1, 6)] for T in YEARS3}
    other = {lab: [r4(100 * keep_by_formula(T, a, v)) for T in YEARS3] for lab, a, v in (("主な場", 1, .2), ("生まれる数を1年に0.5つに", .5, .2), ("生まれる数を1年に2つに", 2, .2), ("速さを1年に10cmに", 1, .1), ("速さを1年に40cmに", 1, .4))}

    n_back = 200; backs = (30, 20, 10, 5, 2); name = lambda b: "戻らない" if b is None else f"{b}年"
    fields = [make_field(FIELD_SEED, k) for k in range(n_back)]; base = {T: X[T][:n_back] for T in YEARS3}; share90 = {None: 100 * base[90][:, 0] / base[90][:, 1]}
    inner = lambda f, b, *a: (lambda D, ins: [(((D > T) & (f[0] < T)[:, None]).mean(1) * TURN * SPEED * np.maximum(T - f[0], 0))[ins].sum() for T in YEARS3])(*comes_back(*f, b, *a))
    back_out = {name(None): {T: {"残る割合（%。幅の下・上）": ratio(base[T][:, 0], base[T][:, 1]), "線の長さ（m）": r4(base[T][:, 0].mean())} for T in YEARS3}}
    for b in backs:
        G = np.array([inner(f, b) for f in fields]); back_out[name(b)] = {}
        for j, T in enumerate(YEARS3):
            a, p = base[T][:, 0] + G[:, j], base[T][:, 1]
            back_out[name(b)][T] = {"残る割合（%。幅の下・上）": ratio(a, p), "増えた分＝円の内側に生まれた輪の線（ポイント。幅の下・上）": ratio(G[:, j], p), "線の長さ（m）": r4(a.mean()), "増えた分（m）": r4(G[:, j].mean()), "何倍か": r4(a.sum() / base[T][:, 0].sum())}
        share90[b] = 100 * a / p
    inside_n = {T: r4(np.mean([born_inside(*(v[f[0] < T] for v in f)).sum() for f in fields])) for T in YEARS3}
    n_fine = 10; P = np.array([[base[T][k, 1] for T in YEARS3] for k in range(n_fine)]).sum(0); O = np.array([[base[T][k, 0] for T in YEARS3] for k in range(n_fine)]).sum(0); finer = {"刻みなし（戻らない場）": [r4(v) for v in 100 * O / P]}
    for b in (10, 2):
        for lab, a in (("1年・180点", (1.0, 180)), ("0.5年・360点", (0.5, 360)), ("0.25年・720点", (0.25, 720))):
            if a[0] > 0.3 or b == 10: finer[f"{name(b)}で戻る、{lab}"] = [r4(v) for v in 100 * (O + np.array([inner(f, b, *a) for f in fields[:n_fine]]).sum(0)) / P]
    grid = {}                                                                 # 別の作り（マス）
    for lab, cell, dt, nd, m in (("0.5m・0.5年", .5, .5, 360, n_fine), ("0.25m・0.25年", .25, .25, 720, n_fine)):
        for b in (None, 10):
            v = np.zeros((2, 3))
            for f in fields[:m]:
                S = march(*f, b, cell, dt, nd); v += [[line_of(S[T], f[0], T).sum() for T in YEARS3], [TURN * SPEED * np.maximum(T - f[0], 0).sum() for T in YEARS3]]
            grid[f"{name(b)}、{lab}"] = [r4(x) for x in 100 * v[0] / v[1]]
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "fields": FIELDS, "by_year": out, "again_1000_fields": again, "again_range": {T: [min(v), max(v)] for T, v in again.items()}, "formula_other": other,
               "comes_back_200_fields": back_out, "born_inside_200_fields": inside_n, "finer_10_fields（30・60・90年目）": finer, "squares_10_fields（30・60・90年目）": grid}, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_year.csv", ["年", "通り抜ける（m）", "消える（m）", "残る割合（%）", "式（%）", "原ごとの割合の10%点", "原ごとの割合の90%点"], [[T, o["通り抜ける（m）"], o["消える（m）"], o["残る割合（和÷和、%。幅の下・上）"][0], o["式（%）"], o["原ごとの0・10・50・90・100%点"][1], o["原ごとの0・10・50・90・100%点"][3]] for T, o in out.items()])
    write_csv(RES / "comes_back.csv", ["元に戻る年", "年", "残る割合（%）", "幅の下", "幅の上", "線の長さ（m）", "増えた分（m）"], [[b, T, *o["残る割合（%。幅の下・上）"], o["線の長さ（m）"], o.get("増えた分（m）", 0)] for b, v in back_out.items() for T, o in v.items()])
    write_csv(DATA / "per_field.csv", ["原", *(f"{T}年目の{w}" for T in YEARS3 for w in ("消える（m）", "通り抜ける（m）"))], [[k + 1, *(r4(X[T][k, j]) for T in YEARS3 for j in (0, 1))] for k in range(FIELDS)])

    fig, ax = plt.subplots(figsize=(8, 4.7)); p = np.arange(3); A = [out[T]["通り抜ける（m）"] for T in YEARS3]; B = [out[T]["消える（m）"] for T in YEARS3]
    ax.bar(p - 0.2, A, 0.38, color=LIGHT, label="ふれても通り抜ける"); ax.bar(p + 0.2, B, 0.38, color=BLUE, label="ふれた所で消える")
    for j, T in enumerate(YEARS3): ax.text(j - 0.2, A[j] + 60, f"{round_half_up(A[j], 0):,.0f}m", ha="center"); ax.text(j + 0.2, B[j] + 60, f"{round_half_up(B[j], 0):,.0f}m\n{round_half_up(out[T]['違い（%）'] / 10, 1)}割少ない", ha="center", color=BLUE)
    ax.set_xticks(p); ax.set_xticklabels([f"{T}年目" for T in YEARS3]); ax.set_ylim(0, 5600); ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}")); ax.set_ylabel("線の長さの合計（m）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("通り抜ける見込みとの差は、年とともに開く"); save(fig, f"a{NO}_lines.png", SRC + "。2,000の原の平均。平均どうしの割合は式どおり")

    fig, axs = plt.subplots(3, 1, figsize=(8, 6), sharex=True); edge = np.arange(0, 101, 2)
    for ax, T in zip(axs, YEARS3):
        q = 100 * X[T][:, 0] / X[T][:, 1]; ax.hist(q, edge, color=LIGHT, edgecolor="white", lw=0.5); ax.axvline(100 * keep_by_formula(T), color=INK, ls=":", lw=2); v = out[T]["原ごとの0・10・50・90・100%点"]; top = ax.get_ylim()[1]
        ax.plot([v[1], v[3]], [top * 1.06] * 2, color=INK, lw=2); ax.set_ylim(0, top * 1.25); ax.set_ylabel("原の数")
        ax.text(0.5 if T < 90 else 0.6, 0.6, f"{T}年目：式 {round_half_up(100 * keep_by_formula(T), 1)}%\n真ん中の8割の原 {round_half_up(v[1], 1)}〜{round_half_up(v[3], 1)}%", transform=ax.transAxes, ha="center" if T == 90 else "left") if T != 30 else ax.text(0.03, 0.6, f"{T}年目：式 {round_half_up(100 * keep_by_formula(T), 1)}%\n真ん中の8割の原 {round_half_up(v[1], 1)}〜{round_half_up(v[3], 1)}%", transform=ax.transAxes)
    axs[0].set_xlim(0, 100); axs[-1].set_xlabel("原1つごとの、通り抜ける場合に比べて残る線の割合（%）"); axs[0].set_title("平均は式どおりでも、原1つずつは散らばる"); save(fig, f"a{NO}_spread.png", SRC + "。2,000の原。点線は式、横線は真ん中の8割")

    fig, ax = plt.subplots(figsize=(8, 4.8)); lab = [name(b) for b in (None, *backs)]; x = np.arange(len(lab))
    for T, ls, dy in zip(YEARS3, (":", "--", "-"), (3, 3, 3)):
        y = [back_out[b][T]["残る割合（%。幅の下・上）"][0] for b in lab]; ax.plot(x, y, color=GRAY if T < 90 else BLUE, ls=ls, marker="o", lw=2.2)
        for j in (0, len(lab) - 1): ax.text(j, y[j] + dy, f"{round_half_up(y[j], 1)}%", ha="center", color=INK)
        ax.text(2.5, y[2] + 3, f"{T}年目", ha="center", color=GRAY if T < 90 else BLUE)
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, 100); ax.set_xlabel("通られた所が元に戻るまでの年"); ax.set_ylabel("通り抜ける場合に比べて残る線（%）")
    ax.set_title("通られた所が元に戻る場では、90年目の線がいちばん大きく変わる"); save(fig, f"a{NO}_comes_back.png", SRC + "。200の原。元に戻る場は1年の刻みで進めた")

    u, v = share90[None], share90[10]; pick = int(np.argmin(abs(u / u.mean() - 1) + abs(v / v.mean() - 1))); born, place = fields[pick]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.7)); th = (np.arange(721) + 0.5) * TURN / 720; D, ins = comes_back(born, place, 10, 0.25, 720)
    for ax, b, tt in zip(axs, (None, 10), ("戻らない", "10年で元に戻る")):
        ok = (D > 90) & ((~ins)[:, None] | (b is not None))
        for i in range(len(born)):
            x0, y0 = SPEED * (90 - born[i]) * np.cos(th), SPEED * (90 - born[i]) * np.sin(th); on = np.r_[ok[i], ok[i][:1]]
            for sx in (-100, 0, 100):
                for sy in (-100, 0, 100):
                    ax.plot(place[i, 0] + sx + x0, place[i, 1] + sy + y0, color=LIGHT, lw=0.5, zorder=1)
                    if on.any(): ax.plot(np.where(on, place[i, 0] + sx + x0, np.nan), np.where(on, place[i, 1] + sy + y0, np.nan), color=BLUE, lw=1.8, zorder=2)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal"); ax.spines[["top", "right"]].set_visible(True); ax.set_xlabel("横の位置（m）"); ax.set_title(f"90年目・{tt}場：残る線{round_half_up((u if b is None else v)[pick], 1)}%")
    axs[0].set_ylabel("縦の位置（m）")
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=LIGHT, lw=1)], labels=["残る線", "通り抜ける場合の線"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
    save(fig, f"a{NO}_map_90.png", SRC + f"。200の原のうち、2つの場の割合が平均にいちばん近い原（{pick + 1}番目）", y=-0.05)
    print(got == FIELD_EXPECTED, "図4の原", pick + 1)


if __name__ == "__main__":
    main()
