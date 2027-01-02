"""4026 2mより短い切れはしを見落とすと、切れはしの数と線の長さの合計は何%減るか"""
import csv, json
from common import *

NO, CUT = 4026, 2.0
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、場の乱数の種 {FIELD_SEED}）"
r4 = lambda v: round_half_up(v, 4)
span = lambda v: [min(v), max(v)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, newline="", encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def ratio(a, b):
    """合わせた割合（和÷和、%）・幅の下・幅の上・原ごとの割合の平均"""
    a, b = np.asarray(a, float), np.asarray(b, float); q = a.sum() / b.sum()
    h = 1.96 * (a - q * b).std(ddof=1) / np.sqrt(len(a)) / b.mean()
    return [r4(100 * v) for v in (q, q - h, q + h, (a[b > 0] / b[b > 0]).mean())]


def pieces(year, seed=FIELD_SEED, fields=1000, rate=RATE, speed=SPEED):
    """原の番号・輪の番号・長さ（m）・丸ごとか を切れはしごとに並べた表"""
    out = []
    for k in range(fields):
        r, who, _, width = arcs(*make_field(seed, k, rate), year, speed)
        out.append(np.c_[np.full(len(who), k), who, width * r[who], width >= TURN])
    return np.concatenate(out), fields


def tally(P, by=None, keep=None):
    """原ごとの合計。by は重み、keep は数える行"""
    t, n = P; w = np.ones(len(t)) if by is None else t[:, by]
    return np.bincount(t[:, 0].astype(int), w if keep is None else w * keep, n)


def loss(P, cut=CUT):
    """数の減りと長さの減り"""
    s = P[0][:, 2] < cut
    return ratio(tally(P, None, s), tally(P)), ratio(tally(P, 2, s), tally(P, 2))


def on_directions(n_dir, year=60, fields=150):
    """別の数え方：向きを n_dir に刻み、続いた向きの本数で長さを出す"""
    n = np.zeros(2); L = np.zeros(2)
    for k in range(fields):
        ok, r = on_grid(*make_field(FIELD_SEED, k), year, n_dir)
        for i in np.flatnonzero(ok.any(1)):
            if ok[i].all(): m = np.array([n_dir])
            else:
                z = np.roll(ok[i], -int(np.flatnonzero(~ok[i])[0])).astype(int); e = np.flatnonzero(np.diff(np.r_[0, z, 0])); m = e[1::2] - e[::2]
            m = m * TURN * r[i] / n_dir; n += (m < CUT).sum(), len(m); L += m[m < CUT].sum(), m.sum()
    return [r4(100 * n[0] / n[1]), r4(100 * L[0] / L[1])]


def main():
    got = rounded(field_check()); years = list(range(15, 91, 15)); out = {}
    P = {T: pieces(T, fields=2000) for T in years}
    for T in years:
        t = P[T][0]; s = t[:, 2] < CUT; whole = t[:, 3] > 0; n = P[T][1]; a, b = loss(P[T]); ring = t[:, 0] * 1000 + t[:, 1]
        seen = len(np.unique(ring)); left = len(np.unique(ring[~s]))
        out[T] = {"数の減り（%。幅の下・上・原ごとの平均）": a, "長さの減り（%。幅の下・上・原ごとの平均）": b, "切れはし": r4(len(t) / n), "見落とす切れはし": r4(s.sum() / n),
                  "見落とす・丸ごとの輪": r4((s & whole).sum() / n), "見落とす・切れた線": r4((s & ~whole).sum() / n), "見落としのうち丸ごとの輪（%）": r4(100 * (s & whole).sum() / s.sum()),
                  "切れた線のうち見落とす（%）": r4(100 * (s & ~whole).sum() / max((~whole).sum(), 1)), "線の長さ（m）": r4(t[:, 2].sum() / n), "見落とす長さ（m）": r4(t[s, 2].sum() / n),
                  "1本も見えなくなる輪（残る輪のうち%）": r4(100 * (1 - left / seen)), "切れはし1本の長さの平均（全部・見える分、m）": [r4(t[:, 2].mean()), r4(t[~s, 2].mean())]}
    main_years = (30, 45, 60)
    again = {T: [[x[0] for x in loss(pieces(T, NO * 100 + i))] for i in range(1, 6)] for T in main_years}
    more = {T: loss(pieces(T, NO * 100 + 11, 6000)) for T in (45, 60)}
    grid = [i / 4 for i in range(1, 21)]
    line = {T: [[x[0] for x in loss(P[T], c)] for c in grid] for T in main_years}
    var = {f"見落とす線を{c:g}mに": {T: loss(P[T], c) for T in main_years} for c in (0.5, 1, 5)}
    for a, kw in (("生まれる数を1年に0.5つに", dict(rate=0.5)), ("生まれる数を1年に2つに", dict(rate=2.0)), ("速さを1年に40cmに", dict(speed=0.4))):
        var[a] = {T: loss(pieces(T, **kw)) for T in main_years}
    half = {T: loss(pieces(T, NO * 100 + 31, 3000, 0.5))[0] for T in main_years}
    near = {f"{d}点": on_directions(d) for d in (180, 360, 720)}; keep = P[60][0][:, 0] < 150; near["刻みなし"] = [x[0] for x in loss((P[60][0][keep], 150))]
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "fields": 2000, "by_year": out,
               "again_1000_fields（数の減り・長さの減り）": again, "again_range": {T: [span([x[j] for x in v]) for j in (0, 1)] for T, v in again.items()}, "other_6000_fields（数・長さ）": more,
               "variants（数・長さ）": var, "half_births_other_3000_fields（数）": half, "directions_60_years_150_fields（数・長さ）": near, "whole_ring_reaches_2m_years": r4(CUT / TURN / SPEED)},
              open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_year.csv", ["年", "数の減り（%）", "長さの減り（%）", "切れはし", "見落とす・丸ごとの輪", "見落とす・切れた線", "1本も見えなくなる輪（%）"],
              [[T, o["数の減り（%。幅の下・上・原ごとの平均）"][0], o["長さの減り（%。幅の下・上・原ごとの平均）"][0], o["切れはし"], o["見落とす・丸ごとの輪"], o["見落とす・切れた線"], o["1本も見えなくなる輪（残る輪のうち%）"]] for T, o in out.items()])
    write_csv(RES / "by_setting.csv", ["置き方", "年", "数の減り（%）", "数の幅の下", "数の幅の上", "長さの減り（%）", "長さの幅の下", "長さの幅の上"], [[a, T, *x[0][:3], *x[1][:3]] for a, v in {"主な場": {T: loss(P[T]) for T in main_years}, **var}.items() for T, x in v.items()])
    write_csv(DATA / "by_line.csv", ["見落とす線（m）", *(f"{T}年目の{w}の減り（%）" for T in main_years for w in ("数", "長さ"))], [[c, *(v for T in main_years for v in line[T][j])] for j, c in enumerate(grid)])

    # 図1：数と長さ
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for j, T in enumerate(main_years):
        for d, key, h in ((-0.2, "数の減り（%。幅の下・上・原ごとの平均）", None), (0.2, "長さの減り（%。幅の下・上・原ごとの平均）", "///")):
            v = out[T][key][:3]; ax.bar(j + d, v[0], 0.38, color="white" if h else BROWN, edgecolor=BROWN, hatch=h, linewidth=1.4); ax.errorbar(j + d, v[0], [[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=3, lw=1); ax.text(j + d, v[2] + 0.3, f"{round_half_up(v[0], 1)}%", ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{T}年目" for T in main_years]); ax.set_ylim(0, 16.5); ax.set_ylabel("減る割合（%）")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=BROWN), plt.Rectangle((0, 0), 1, 1, fc="white", ec=BROWN, hatch="///")], labels=["切れはしの数", "線の長さの合計"], frameon=False, loc="upper left")
    ax.set_title("2mより短い切れはしを見落とすと、数は減り、長さはほとんど減らない"); save(fig, f"a{NO}_count_and_length.png", SRC + "。2,000の原を合わせた割合")

    # 図2：見落とす物の中身
    fig, ax = plt.subplots(figsize=(8, 4.6)); a = [out[T]["見落とす・丸ごとの輪"] for T in years]; b = [out[T]["見落とす・切れた線"] for T in years]
    ax.bar(years, a, 9, color=GREEN, label="生まれたばかりの丸ごとの輪"); ax.bar(years, b, 9, bottom=a, color=BROWN, label="一部が消えて切れた線")
    ax.set_xticks(range(15, 91, 15)); ax.set_xlabel("年目"); ax.set_ylabel("見落とす切れはし（1つの原で、本）"); ax.set_ylim(0, 17); ax.legend(frameon=False, loc="upper left")
    ax.set_title("見落とす物は、若い丸ごとの輪から、切れた線へ入れかわる"); save(fig, f"a{NO}_what_is_missed.png", SRC + "。2mより短い切れはし。2,000の原の平均")

    # 図3：見落とす線を動かす（年は線の形で分ける）
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for ax, j, name in zip(axs, (0, 1), ("切れはしの数の減り（%）", "線の長さの合計の減り（%）")):
        for T, ls in zip(main_years, (":", "--", "-")): y = [v[j] for v in line[T]]; ax.plot(grid, y, color=BROWN, ls=ls, lw=2.2, label=f"{T}年目"); ax.plot(2, y[7], "o", color=BROWN)
        ax.set_xlim(0, 5.05); ax.set_ylim(0, 35); ax.set_xlabel("これより短い切れはしを見落とす（m）"); ax.set_ylabel(name)
    axs[0].legend(frameon=False, loc="upper left"); fig.suptitle("見落とす線を上げると、どの年でも数の減りのほうが大きくなる", fontsize=13); fig.tight_layout(); save(fig, f"a{NO}_by_line.png", SRC + "。2,000の原を合わせた割合。丸は2m")

    # 図4：地図。60年目の見落とす本数・切れはしの数が平均に近い原
    t = P[60][0]; s = tally(P[60], None, t[:, 2] < CUT); n = tally(P[60]); pick = int(np.argmin(abs(s / s.mean() - 1) + abs(n / n.mean() - 1))); born, place = make_field(FIELD_SEED, pick)
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.7))
    for ax, T in zip(axs, (30, 60)):
        r, who, start, width = arcs(born, place, T); short = width * r[who] < CUT
        for i, u, w, m in zip(who, start, width, short):
            q = np.linspace(u, u + w, max(int(w / TURN * 180), 2) + 1)
            for a in (-100, 0, 100):
                for b in (-100, 0, 100): ax.plot(place[i, 0] + a + r[i] * np.cos(q), place[i, 1] + b + r[i] * np.sin(q), color=BROWN if m else BLUE, lw=3 if m else 1.3)
            if m: x = (place[i] + r[i] * np.array([np.cos(u + w / 2), np.sin(u + w / 2)])) % 100; ax.plot(*x, "o", ms=13, mfc="none", mec=BROWN, mew=1)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal"); ax.spines[["top", "right"]].set_visible(True); ax.set_xlabel("横の位置（m）"); ax.set_title(f"{T}年目：切れはし{len(who)}本のうち{int(short.sum())}本を見落とす")
    axs[0].set_ylabel("縦の位置（m）")
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=BROWN, lw=3, marker="o", ms=11, mfc="none")], labels=["見える切れはし", "見落とす切れはし（2mより短い。丸で囲む）"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
    save(fig, f"a{NO}_map.png", SRC + f"。60年目の見落とす本数と切れはしの数が、2,000の原の平均にいちばん近い原（{pick + 1}番目）", y=-0.05)
    print(got == FIELD_EXPECTED, "図4の原", pick + 1)


if __name__ == "__main__":
    main()
