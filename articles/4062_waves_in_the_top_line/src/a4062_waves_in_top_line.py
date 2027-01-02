"""記事4062：いちばん上の線が、いくつの波でできているかを数える"""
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


LENS = (5, 20, 50)


def top_line(e, k, p, x, sway=SWAY, fall=0.0, **kw):
    """場所ごとの、いちばん上の線を付けた波の番号（0から）と高さ。いちばん大きいゆれでも届かない波は飛ばす"""
    h = heights(e, **kw); low = fall * hours(len(e)); order = np.argsort(-(h - low))
    best, who = np.full(len(x), -np.inf), np.zeros(len(x), int)
    reach = h * (1 + sway * math.sqrt(2.0 * SWAY_COS)) - low
    for part in (order[:60], order[60:]):
        part = part[reach[part] > best.min()]
        if len(part):
            z = h[part][:, None] * np.maximum(1 + sway * sway_at(k[part], p[part], x), 0) - low[part][:, None]
            a = z.argmax(0); v = z[a, np.arange(len(x))]; up = v > best; best[up] = v[up]; who[up] = part[a[up]]
    return who, best


def beaches(tag, runs, sub=1, dx=0.25, smooth=SWAY_M, waves=450, lens=LENS, **k):
    """浜ごとの、長さ別の波の数・切れはしの数・離れてまた出るか・いちばん長い切れはし（m）"""
    r = gen(tag, sub); x = np.arange(0, max(lens) + dx / 2, dx); out = np.zeros((runs, 4, len(lens)))
    for m in range(runs):
        e = base_waves(r, 1, waves)[0]; kk, p = sway_draw(r, waves, smooth); w, _ = top_line(e, kk, p, x, **k)
        for c, L in enumerate(lens):
            v = w[x <= L]; cut = np.flatnonzero(np.diff(v)) + 1; n = len(np.unique(v)); s = len(cut) + 1
            out[m, :, c] = n, s, 100.0 * (s > n), np.diff(np.concatenate([[0], cut, [len(v)]])).max() * dx
    return out


def no_skip_check(runs=50):
    """波を飛ばさず450波すべてを全部の場所で比べた作りと、波の番号が食い違う場所の数"""
    r = gen(4062); x = np.arange(0, 50.1, 0.25); bad = 0
    for _ in range(runs):
        e = base_waves(r, 1, 450)[0]; k, p = sway_draw(r, 450); w, _ = top_line(e, k, p, x)
        best, who = np.full(len(x), -np.inf), np.zeros(len(x), int); h = heights(e); s = np.maximum(1 + SWAY * sway_at(k, p, x), 0)
        for i in range(450):
            z = h[i] * s[i]; hit = z >= best; best[hit] = z[hit]; who[hit] = i
        bad += int((w != who).sum())
    return {"beaches": runs, "places": runs * len(x), "mismatch": bad}


def main():
    res = {"field_check": checked_field(), "lengths_m": LENS}
    a = beaches(4062, 1000); R = np.array([beaches(406200 + q, 1000).mean(0) for q in range(1, 6)]); big = beaches(4062, 5000, sub=2)
    for i, name in enumerate(("waves", "pieces", "comes_back_percent", "longest_piece_m")):
        res[name] = dict(mean=a[:, i].mean(0), half_width=[half_width(a[:, i, c]) for c in range(3)], remake_low=R[:, i].min(0), remake_high=R[:, i].max(0),
                         remakes=R[:, i], mean_5000_other_seed=big[:, i].mean(0), half_width_5000=[half_width(big[:, i, c]) for c in range(3)])
    res["waves"]["p10_p50_p90"] = [[float(np.quantile(a[:, 0, c], q, method="inverted_cdf")) for q in (.1, .5, .9)] for c in range(3)]
    res["one_wave_percent"] = [float((a[:, 0, c] == 1).mean() * 100) for c in range(3)]
    res["waves_50m_over_5m"] = float(a[:, 0, 2].mean() / a[:, 0, 0].mean())
    st = [[dx, *beaches(4062, 500, dx=dx)[:, :2].mean(0).ravel()] for dx in (0.5, 0.25, 0.125, 0.0625)]
    head = ["波の数_5m", "波の数_20m", "波の数_50m", "切れはし_5m", "切れはし_20m", "切れはし_50m"]
    write_csv(RES / "step.csv", ["浜を見る刻み_m"] + head, st); res["step_500"] = {str(s[0]): s[1:] for s in st}
    V = [("右に長い形（主）", "形", {}), ("左右対称の形", "形", dict(shape="sym")), ("とくに右に長い形", "形", dict(shape="longer")),
         ("高さのゆれ0.15", "ゆれ", dict(sway=.15)), ("高さのゆれ0.2", "ゆれ", dict(sway=.2)), ("なめらかさ2m", "なめらかさ", dict(smooth=2.)), ("なめらかさ8m", "なめらかさ", dict(smooth=8.)),
         ("1時間に25cm下がる潮", "潮", dict(fall=25.)), ("15分見る", "時間", dict(waves=112)), ("3時間見る", "時間", dict(waves=1350))]
    vs = [[n, g, *beaches(4062, 500, **k)[:, :2].mean(0).ravel()] for n, g, k in V]
    write_csv(RES / "variants.csv", ["置き方", "変えた物"] + head, vs); res["variants_500"] = {v[0]: v[2:] for v in vs}
    res["no_skip_check"] = no_skip_check()
    (RES / "a4062_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    src = "出典：作成者が置いた架空のデータ（記事4062）"

    # 図1：平均に近い1つの浜
    pick = int(np.flatnonzero((a[:, 0] == np.array([2, 5, 9])).all(1))[0]); r = gen(4062)
    for _ in range(pick + 1): e = base_waves(r, 1, 450)[0]; k, p = sway_draw(r, 450)
    x = np.arange(0, 50.1, 0.25); w, best = top_line(e, k, p, x)
    write_csv(DATA / "one_beach.csv", ["場所_m", "いちばん上の線を付けた波（番目）", "線の高さ_cm"], [[u, int(i) + 1, z] for u, i, z in zip(x, w, best)])
    fig, ax = plt.subplots(figsize=(10.5, 4.9)); pal = (BLUE, ORANGE, GREEN, PURPLE, BROWN)
    names = list(dict.fromkeys(w.tolist())); h = heights(e)
    for i in names: ax.plot(x, h[i] * np.maximum(1 + SWAY * sway_at(k[i:i + 1], p[i:i + 1], x)[0], 0), color=LIGHT, lw=0.8, zorder=1)
    cut = [0, *(np.flatnonzero(np.diff(w)) + 1), len(w)]
    for s, t in zip(cut[:-1], cut[1:]):
        j = names.index(w[s]); ax.plot(x[s:t], best[s:t], color=pal[j % 5], lw=4, solid_capstyle="butt", zorder=2)
        if (t - s) * 0.25 >= 1.5: ax.text(x[s:t].mean(), best[s:t].max() + 4, f"{w[s] + 1}", ha="center", fontsize=9, color=pal[j % 5])
    for L in (5, 20): ax.axvline(L, ymax=0.8, color=INK, lw=0.8, ls=":"); ax.text(L + 0.3, 1.5, f"{L}mまで：{len(set(w[x <= L].tolist()))}つの波", fontsize=9.5)
    ax.text(49.8, 1.5, f"50mまで：{len(names)}つの波", fontsize=9.5, ha="right")
    ax.plot([], [], color=INK, lw=4, label="いちばん上の線（色は波の区別。数字は何番目の波か。1.5mより短い所は省く）"); ax.plot([], [], color=LIGHT, lw=1, label="その波が、ほかの場所でのぼった先")
    ax.set_xlim(0, 50); ax.set_ylim(0, best.max() + 32); ax.set_xlabel("浜にそった場所（m）"); ax.set_ylabel("水面からの高さ（cm）")
    ax.set_title("ひと続きに見えるいちばん上の線は、いくつもの波の継ぎ合わせ"); ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, "a4062_one_beach.png", src + "。5m・20m・50mの波の数が2・5・9つだった始めの浜", y=-0.01)

    # 図2：波の数と切れはしの数
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); g = np.arange(3)
    for key, off, c, alpha, lab in (("waves", -0.2, BLUE, 1, "違う波の数"), ("pieces", 0.2, BLUE, 0.45, "切れはしの数（同じ波がまた出たら数え直す）")):
        ax.bar(g + off, res[key]["mean"], 0.36, color=c, alpha=alpha, label=lab)
        ax.plot((g + off)[None].repeat(5, 0).ravel(), R[:, 0 if key == "waves" else 1].ravel(), "o", ms=4, color=GRAY, label="種を変えた5通り" if off > 0 else None)
        for q, v in zip(g + off, res[key]["mean"]): ax.text(q, v + 0.45, show(v), ha="center")
    ax.set_xticks(g, [f"{L}m" for L in LENS]); ax.set_ylim(0, 15); ax.set_xlabel("浜を見る長さ"); ax.set_ylabel("1つの浜の平均（つ）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("見る長さが10倍でも、波の数は10倍にならない（止まった潮・1時間）"); save(fig, "a4062_waves_and_pieces.png", src, y=-0.01)

    # 図3：形となめらかさ
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); D = res["variants_500"]
    for a_, keys, labs, t in ((ax[0], ("左右対称の形", "右に長い形（主）", "とくに右に長い形"), ("左右対称の形", "右に長い形", "とくに右に長い形"), "波の高さの形を変える"),
                              (ax[1], ("なめらかさ2m", "右に長い形（主）", "なめらかさ8m"), ("2m", "4m（主）", "8m"), "浜にそったゆれのなめらかさを変える")):
        for j, L in enumerate(LENS):
            v = [D[q][j] for q in keys]; xx = np.arange(3) + (j - 1) * 0.27
            a_.bar(xx, v, 0.25, color=BLUE, alpha=(0.35, 0.65, 1)[j], label=f"{L}m")
            for q, y in zip(xx, v): a_.text(q, y + 0.25, show(y), ha="center", fontsize=9.5)
        a_.set_xticks(range(3), labs); a_.set_title(t)
    ax[0].set_ylim(0, 15.5); ax[0].set_ylabel("いちばん上の線を作る波の数（平均）"); ax[1].legend(frameon=False, title="浜を見る長さ")
    fig.tight_layout(); save(fig, "a4062_shape_and_smooth.png", src + "。500の浜")


if __name__ == "__main__":
    main()
