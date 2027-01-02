"""記事4064：離れた2か所の線を高さの近さで合わせ、本当に同じ波の線だった割合を数える"""
import csv, json
import common
from common import *


def gen(tag, sub=1):
    return np.random.default_rng([tag, sub])


def split(runs, size=1000):
    return [size] * (runs // size) + ([runs % size] if runs % size else [])


def tidy(v, nd=4):
    """表・json に書く前に、小数4桁へ四捨五入する"""
    if isinstance(v, dict): return {k: tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, nd)
    return v


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([tidy(list(r)) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def checked_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def show(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


FAR = (1.0, 5.0, 20.0)


def places(r, far, waves=900, smooth=SWAY_M, sway=SWAY, fall=25.0, **k):
    """1つの浜の、0m と far の場所の波の先の高さ（場所×波）と、残る線、のぼる高さ"""
    e = base_waves(r, 1, waves)[0]; kk, p = sway_draw(r, waves, smooth); h = heights(e, **k)
    g = np.maximum(1 + sway * sway_at(kk, p, (0.0,) + tuple(far)), 0)
    z = (h[:, None] * g - fall * hours(waves)[:, None]).T
    return z, remains(z), h


def join(za, a, zb, b, near):
    """1か所目の線ごとに、2か所目で高さのいちばん近い線を選ぶ。(選んだ線, near 以内か, 互いにいちばん近いか)"""
    d = np.abs(za[a][:, None] - zb[b][None]); j = d.argmin(1)
    return b[j], d.min(1) <= near, d.argmin(0)[j] == np.arange(len(a))


def count(tag, runs, sub=1, far=FAR, near=3.0, **k):
    """浜×離れ×数：[1か所目の線, 合った組, 本当に同じ波の組, 両方に残る波, 順で合わせた組, 順で合わせて同じ波, 互いに近い組, そのうち同じ波]"""
    r = gen(tag, sub); c = np.zeros((runs, len(far), 8)); H = [[[], [], [], []] for _ in far]
    for m in range(runs):
        z, K, h = places(r, far, **k); a = np.flatnonzero(K[0])
        for q in range(len(far)):
            b = np.flatnonzero(K[q + 1]); to, ok, mu = join(z[0], a, z[q + 1], b, near); n = min(len(a), len(b)); same = np.isin(a, b)
            c[m, q] = len(a), ok.sum(), (ok & (to == a)).sum(), same.sum(), n, (a[:n] == b[:n]).sum(), (ok & mu).sum(), (ok & mu & (to == a)).sum()
            H[q][0].extend(h[a[same]]); H[q][1].extend(h[a[~same]])
            H[q][2].extend((len(h) - 1 - a[same]) * 8 / 60); H[q][3].extend((len(h) - 1 - a[~same]) * 8 / 60)
    return c, H


PAIR = {"right": (2, 1), "partner": (1, 0), "shared": (3, 0), "right_by_rank": (5, 4), "right_mutual": (7, 6), "mutual_partner": (6, 0)}


def pooled(c, key):
    """全部の浜を合わせて割った割合（%）と、その±"""
    up, low = PAIR[key]; t = c.sum(0); p = t[:, up] / t[:, low]
    return 100 * p, 100 * 1.96 * np.std(c[:, :, up] - p * c[:, :, low], axis=0, ddof=1) / math.sqrt(len(c)) / c[:, :, low].mean(0)


def one_by_one_check(runs=60):
    """波を1つずつ来させて線の一覧から消し、合わせも1本ずつ行う別の作り。合った組・同じ波の組の数を比べる"""
    c, _ = count(4064, runs); r = gen(4064); bad = 0; total = 0
    for m in range(runs):
        z, _, _ = places(r, FAR); lines = []
        for s in range(4):
            now = []
            for i in range(900):
                now = [(w, y) for w, y in now if y > z[s, i]]; now.append((i, z[s, i]))
            lines.append(now)
        for q in range(3):
            pairs = hit = 0
            for w, y in lines[0]:
                v, u = min(lines[q + 1], key=lambda t: abs(t[1] - y))
                if abs(u - y) <= 3.0: pairs += 1; hit += v == w
            bad += (len(lines[0]), pairs, hit) != tuple(int(t) for t in c[m, q, :3]); total += 1
    return {"beaches": runs, "compared": total, "mismatch": bad}


def main():
    res = {"field_check": checked_field(), "distances_m": FAR}
    c, H = count(4064, 1000); R = [count(406400 + q, 1000)[0] for q in range(1, 6)]; big, _ = count(4064, 5000, sub=2)
    for key in PAIR:
        v, w = pooled(c, key); s = np.array([pooled(q, key)[0] for q in R]); b, bw = pooled(big, key)
        res[key] = dict(pooled=v, half_width=w, remake_low=s.min(0), remake_high=s.max(0), remakes=s, pooled_5000_other_seed=b, half_width_5000=bw)
    with np.errstate(all="ignore"): each = 100 * c[:, :, 2] / c[:, :, 1]
    res["right_mean_of_beaches"] = np.nanmean(each, 0); res["beaches_with_a_pair"] = (~np.isnan(each)).sum(0)
    res["lines_first_place"] = float(c[:, 0, 0].mean()); res["pairs_per_beach"] = c[:, :, 1].mean(0); res["right_pairs_per_beach"] = c[:, :, 2].mean(0)
    res["rise_cm_shared"] = [float(np.mean(q[0])) for q in H]; res["rise_cm_not_shared"] = [float(np.mean(q[1])) for q in H]
    res["minutes_before_last_shared"] = [float(np.mean(q[2])) for q in H]; res["minutes_before_last_not_shared"] = [float(np.mean(q[3])) for q in H]
    res["shared_without_last_wave"] = [float(100 * (c[:, q, 3] - 1).sum() / (c[:, q, 0] - 1).sum()) for q in range(3)]
    def row(**k):
        d = count(4064, 500, **k)[0]; return [x for key in ("right", "partner", "shared") for x in pooled(d, key)[0]]
    head = [f"{n}_{int(f)}m_%" for n in ("合わせた組が同じ波", "合う相手があった", "同じ波の線が両方に残る") for f in FAR]
    near = [[n, *row(near=v)] for n, v in (("1cm以内", 1.), ("2cm以内", 2.), ("3cm以内（主）", 3.), ("5cm以内", 5.), ("10cm以内", 10.), ("線なし（いちばん近い線なら合わせる）", 1e9))]
    write_csv(RES / "near.csv", ["同じ波とみなす高さの差"] + head, near); res["near_500"] = {q[0]: q[1:] for q in near}
    V = [("右に長い形（主）", {}), ("左右対称の形", dict(shape="sym")), ("とくに右に長い形", dict(shape="longer")), ("止まった潮", dict(fall=0.)), ("1時間に50cm下がる潮", dict(fall=50.)),
         ("高さのゆれ0.15", dict(sway=.15)), ("なめらかさ2m", dict(smooth=2.)), ("なめらかさ8m", dict(smooth=8.))]
    vs = [[n, *row(**k)] for n, k in V]
    write_csv(RES / "variants.csv", ["置き方"] + head, vs); res["variants_500"] = {q[0]: q[1:] for q in vs}
    D = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0); d = count(4064, 500, far=D)[0]
    cur = [[x, *[pooled(d, key)[0][i] for key in ("right", "partner", "shared")]] for i, x in enumerate(D)]
    write_csv(DATA / "by_distance.csv", ["離れ_m", "合わせた組が同じ波_%", "合う相手があった_%", "同じ波の線が両方に残る_%"], cur)
    res["one_by_one_check"] = one_by_one_check()
    (RES / "a4064_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    src = "出典：作成者が置いた架空のデータ（記事4064）"

    # 図1：5m離れた2か所の線（1つの浜）
    pick = int(np.flatnonzero((c[:, 1, 1] == 4) & (c[:, 1, 2] == 1) & (c[:, 1, 0] >= 9) & (c[:, 1, 0] <= 12))[0]); r = gen(4064)
    for _ in range(pick + 1): z, K, _ = places(r, FAR)
    a, b = np.flatnonzero(K[0]), np.flatnonzero(K[2]); to, ok, _ = join(z[0], a, z[2], b, 3.0)
    write_csv(DATA / "one_beach_lines.csv", ["場所", "何番目の波か", "線の高さ_cm"], [["1か所目", int(i) + 1, z[0, i]] for i in a] + [["2か所目（5m先）", int(i) + 1, z[2, i]] for i in b])
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    for s, (idx, y) in enumerate(((a, z[0]), (b, z[2]))):
        for i in idx: ax.plot([s - 0.16, s + 0.16], [y[i], y[i]], color=ORANGE if i in b and i in a else GRAY, lw=2.5)
        # 番号は重ならないように少しずらす
        ys = np.array([y[i] for i in idx]); lab = ys.copy()
        for j in range(1, len(lab)): lab[j] = min(lab[j], lab[j - 1] - 5.8)
        lab += (ys - lab).mean()
        for i, yy, ll in zip(idx, ys, lab):
            xx = -0.2 if s == 0 else 1.2; ax.plot([xx - (-0.04 if s == 0 else 0.04), xx], [yy, ll], color=GRAY, lw=0.5)
            ax.text(xx, ll, f"{i + 1}番目", ha="right" if s == 0 else "left", va="center", fontsize=9)
    for i, j, k_ in zip(a, to, ok):
        if k_: ax.plot([0.17, 0.83], [z[0, i], z[2, j]], color=ORANGE if i == j else BROWN, lw=2, ls="-" if i == j else "--")
    for col, ls, lab in ((ORANGE, "-", "両方に残っている同じ波の線・正しく合わせた組"), (GRAY, "-", "片方だけに残っている線"), (BROWN, "--", "合わせ間違えた組（違う波）")): ax.plot([], [], color=col, ls=ls, lw=2, label=lab)
    lo = min(z[0, a].min(), z[2, b].min()); hi = max(z[0, a].max(), z[2, b].max())
    ax.set_xlim(-0.55, 1.55); ax.set_ylim(lo - 12, hi + 34); ax.set_xticks([0, 1], ["1か所目", "5m離れた2か所目"]); ax.set_ylabel("見始めの水面からの高さ（cm）")
    ax.set_title("高さの近い線どうしでも、付けた波は違うことが多い"); ax.legend(frameon=False, loc="upper center", fontsize=9)
    save(fig, "a4064_one_beach.png", src + "。5m離れで4組が合い、正しいのは1組だった始めの浜（1か所目の線が9〜12本の浜から）", y=0.02)

    # 図2：離れごとの割合
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); g = np.arange(3)
    for key, off, al, lab in (("right", -0.2, 1, "3cm以内で合わせた組が、本当に同じ波"), ("shared", 0.2, 0.4, "1か所目の線と同じ波の線が、2か所目にも残っている")):
        ax.bar(g + off, res[key]["pooled"], 0.36, color=ORANGE, alpha=al, label=lab)
        ax.plot(np.tile(g + off, 5), res[key]["remakes"].ravel(), "o", ms=4, color=GRAY, label="種を変えた5通り" if off > 0 else None)
        for q, v, up in zip(g + off, res[key]["pooled"], res[key]["remake_high"]): ax.text(q, max(v, up) + 2.2, show(v) + "%", ha="center")
    ax.set_xticks(g, ["1m", "5m", "20m"]); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("2か所の離れ"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("同じ波の線が残っていても、高さの近さでは見つけにくい（25cm下がる潮）"); save(fig, "a4064_by_distance.png", src, y=-0.01)

    # 図3：形と、高さの差の線
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.6), sharey=True)
    for a_, rows, labs, t in ((ax[0], [vs[1], vs[0], vs[2]], ["左右対称の形", "右に長い形", "とくに右に長い形"], "波の高さの形を変える（3cm以内）"),
                              (ax[1], [near[0], near[2], near[3], near[4]], ["1cm", "3cm（主）", "5cm", "10cm"], "同じ波とみなす高さの差を変える（右に長い形）")):
        for j, f in enumerate(FAR):
            v = [q[1 + j] for q in rows]; xx = np.arange(len(rows)) + (j - 1) * 0.27
            a_.bar(xx, v, 0.25, color=ORANGE, alpha=(1, 0.65, 0.35)[j], label=f"{int(f)}m")
            for q, y in zip(xx, v): a_.text(q, y + 1.2, show(y, 0), ha="center", fontsize=9.5)
        a_.set_xticks(range(len(rows)), labs); a_.set_title(t, fontsize=12)
    ax[0].set_ylim(0, 92); ax[0].set_ylabel("合わせた組が、本当に同じ波（%）"); ax[1].legend(frameon=False, title="2か所の離れ", ncol=3, loc="upper center")
    fig.tight_layout(); save(fig, "a4064_shape_and_near.png", src + "。500の浜")


if __name__ == "__main__":
    main()
