"""3126 入らない名前を短い線で引き出して離れた所に置いてよいとすると、抜けていた名前のうち何%が入り、線がほかの名前の中を通らない決まりを足すと何%に減るのか（地図の文字）

ふつうに置いて抜けた名前だけを、同じ順で、短い線から順に8つの向きへ引き出す。
線の決まりは2つ：線は何の上を通ってもよい／そのとき置いてある名前の中を線が通る位置は使わない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from common import *


SRC = "出典：作成者が置いた架空の図（乱数の種 3117）。"
REMAKE = (311701, 311702, 311703)      # 場を作り直すときの種


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def cnt(m):
    """図ごとの本数"""
    return m.sum(1).astype(float)


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def rate(a, c):
    """a の平均が c の平均の何%か。［値, 幅の下, 幅の上］（幅は図を束にした引き直し）"""
    return list(boot_band(lambda p, q: 100 * p / q, a, c))


def swing(v):
    """1枚ごとの10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def field(kind, n, seed=FIELD_SEED):
    """点の場所と入れる順の値。初めの n 個を使う"""
    x, y = (make_even if kind == "even" else make_cluster)(seed)
    return x[:, :n], y[:, :n], make_rank(seed)[:, :n]


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]])


def names(ax, bx, by, who, color, fill=True, hatch=None):
    """名前の四角を描く"""
    for a, c in zip(bx[who], by[who]):
        if fill:
            ax.add_patch(Rectangle((a, c), W, H, fc=color, ec="none", alpha=.3))
        ax.add_patch(Rectangle((a, c), W, H, fc="none", ec=color, lw=.8, hatch=hatch))


def frame(ax, size=SIZE):
    """図の枠"""
    ax.set_xlim(0, size); ax.set_ylim(0, size); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)


def save_json(out, name):
    with open(RES / name, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


KIND = {"even": "でたらめ", "cluster": "かたまる"}


def leader(x, y, rank, pos, top, clean, dirs=4):
    """抜けた名前を、短い線（1・2・…・top）から順に8つの向きへ引き出して置く。
    返り値：線の長さ（入らなければ値なし）、名前の左下の角。clean は、線がそのとき置いてある名前の中を通る位置を使わない"""
    R, N = x.shape; r = np.arange(R); bx, by = boxes(x, y, pos, dirs=dirs); u = DIRS / np.hypot(DIRS[:, 0], DIRS[:, 1])[:, None]; L = np.arange(1, top + 1)
    ox = np.concatenate([u[:, 0] * l + (DIRS[:, 0] - 1) * W / 2 for l in L]); oy = np.concatenate([u[:, 1] * l + (DIRS[:, 1] - 1) * H / 2 for l in L]); ol = np.repeat(L, 8).astype(float)
    miss = pos < 0; order = np.argsort(np.where(miss, rank, 9 + rank), 1); out = np.full((R, N), np.nan)
    for s in range(miss.sum(1).max()):
        r = np.nonzero(miss[np.arange(R), order[:, s]])[0]; i = order[r, s]; cx, cy = x[r, i][:, None] + ox, y[r, i][:, None] + oy
        ok = (cx >= 0) & (cy >= 0) & (cx + W <= SIZE) & (cy + H <= SIZE)
        near = (np.abs(bx[r] + W / 2 - x[r, i][:, None]) < top + 2 * W) & (np.abs(by[r] + H / 2 - y[r, i][:, None]) < top + 2 * H)      # 届く所にある名前だけを調べる
        z = np.argsort(~near, 1, kind="stable")[:, :max(near.sum(1).max(), 1)]; g = np.take_along_axis(near, z, 1); nx, ny = np.where(g, bx[r[:, None], z], np.nan), np.where(g, by[r[:, None], z], np.nan)
        ok &= ~((np.abs(cx[:, :, None] - nx[:, None]) < W) & (np.abs(cy[:, :, None] - ny[:, None]) < H)).any(2)
        if clean:
            q, e = np.nonzero(ok); m, j = r[q], i[q]; hit = crosses(x[m, j], y[m, j], cx[q, e], cy[q, e], nx[q], ny[q], 20).any(1); ok[q[hit], e[hit]] = False
        h = ok.any(1); d = ok.argmax(1)[h]; q, j = r[h], i[h]
        bx[q, j], by[q, j], out[q, j] = cx[h, d], cy[h, d], ol[d]
    return out, bx, by


def crosses(px, py, cx, cy, bx, by, parts):
    """点（px, py）から名前の四角（左下の角 cx, cy）のいちばん近い所までの線が、置いてある名前（bx, by）の中を通るか。線を parts 等分した点で判定"""
    ex, ey = np.clip(px, cx, cx + W), np.clip(py, cy, cy + H); hit = np.zeros(bx.shape, bool)
    for t in np.linspace(0, 1, parts + 1):
        u, v = (px + t * (ex - px))[:, None], (py + t * (ey - py))[:, None]; hit |= (bx < u) & (u < bx + W) & (by < v) & (v < by + H)
    return hit


def line_hits(x, y, bx, by, o):
    """全部置き終わったあとで、引き出した線がほかの名前の中を通っているか［図×点］"""
    m, p = np.nonzero(~np.isnan(o)); z = crosses(x[m, p], y[m, p], bx[m, p], by[m, p], bx[m], by[m], 50); z[np.arange(len(m)), p] = False
    out = np.zeros(x.shape, bool); out[m, p] = z.any(1)
    return out


def under(x, y, bx, by):
    """点そのものが、置いてある名前の四角の下にあるか［図×点］"""
    return ((bx[:, None] < x[:, :, None]) & (x[:, :, None] < bx[:, None] + W) & (by[:, None] < y[:, :, None]) & (y[:, :, None] < by[:, None] + H)).any(2)


def one(kind, n, top, clean, dirs=4, seed=FIELD_SEED, keep=False):
    """抜けていた名前のうち、線の長さ top までで入った割合"""
    x, y, k = field(kind, n, seed); p = place(x, y, k, dirs=dirs); o, bx, by = leader(x, y, k, p, top, clean, dirs); m, g = cnt(p < 0), cnt(~np.isnan(o))
    row = {"kind": kind, "points": n, "places": dirs, "top": top, "clean": int(clean), **flat("missing", band(m)), **flat("saved", band(g)), **flat("saved_pct", rate(g, m)), **flat("in_before_pct", band(100 * (n - m) / n)), **flat("in_after_pct", band(100 * (n - m + g) / n)),
           "line_mean": float(np.nanmean(o)), **flat("line_on_names_pct", rate(cnt(line_hits(x, y, bx, by, o)), g))}
    return (row, x, y, p, o, bx, by) if keep else row


def main():
    out = {"field_check": check_field()}; rows, split, ex, runs = [], [], {}, {}
    for kind in ("even", "cluster"):
        for clean in (False, True):
            for top in (2, 3, 5, 10):
                row, x, y, p, o, bx, by = one(kind, 200, top, clean, keep=True); rows.append(row)
                if top == 10:
                    runs[kind, clean] = cnt(~np.isnan(o)); runs[kind] = cnt(p < 0)
                    if kind == "even":
                        ex[clean] = (x[0], y[0], p[0], o[0], bx[0], by[0])
                    if clean:           # 抜けた名前の分かれ方
                        a = under(x, y, *boxes(x, y, p)) & (p < 0); g = ~np.isnan(o); m = cnt(p < 0)
                        split.append({"kind": kind, **flat("saved_pct", rate(cnt(g), m)), **flat("under_name_pct", rate(cnt(a), m)), **flat("other_pct", rate(cnt((p < 0) & ~a & ~g), m)), "saved_from_under_name": int((a & g).sum()), **flat("saved_pct_of_not_under", rate(cnt(g), cnt((p < 0) & ~a)))})
    rows.append(one("even", 200, 20, False))
    checks = [one("even", 100, 10, False), one("even", 100, 10, True), one("even", 300, 10, False), one("even", 300, 10, True), one("even", 200, 10, False, dirs=8), one("even", 200, 10, True, dirs=8)]
    remake = [{"seed": s, "kind": t, "clean": int(c), "top": u, **{a: b for a, b in one(t, 200, u, c, seed=s).items() if a.startswith("saved_pct")}} for s in REMAKE for t, c, u in (("even", False, 10), ("even", True, 10), ("even", False, 5), ("cluster", False, 10), ("cluster", True, 10))]
    out.update(by_length=rows, split_of_missing=split, checks=checks, remake=remake); save_json(out, "a3126_main.json")
    write_csv(RES / "by_length.csv", rows); write_csv(RES / "split_of_missing.csv", split); write_csv(RES / "checks.csv", checks); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "maps_top10.csv", [{"map": i + 1, **{f"{t}_{s}": int(runs[key][i]) for t in ("even", "cluster") for s, key in (("missing", t), ("saved_any_line", (t, False)), ("saved_clear_line", (t, True)))}} for i in range(RUNS)])

    # ---- 図1：1枚目の図 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.4))
    for ax, clean, t in ((axes[0], False, "①線は何の上を通ってもよい"), (axes[1], True, "②線が名前の中を通らない")):
        x, y, p, o, bx, by = ex[clean]; g = ~np.isnan(o); lost = (p < 0) & ~g
        names(ax, bx, by, p >= 0, BLUE); names(ax, bx, by, g, GREEN, fill=not clean, hatch="////" if clean else None)
        for i in np.nonzero(g)[0]:
            ax.plot([x[i], np.clip(x[i], bx[i], bx[i] + W)], [y[i], np.clip(y[i], by[i], by[i] + H)], color=GREEN, lw=1.5)
        ax.scatter(x[~lost], y[~lost], s=5, color=INK, zorder=3); ax.scatter(x[lost], y[lost], s=16, color=GRAY, zorder=3); frame(ax)
        ax.set_title(f"{t}\n抜けた{int((p < 0).sum())}本のうち{int(g.sum())}本が入る", fontsize=12)
    fig.legend(handles=[Patch(fc=BLUE, alpha=.5, label="ふつうに入った名前"), Patch(fc=GREEN, alpha=.5, label="引き出した名前（①）"), Patch(fc="white", ec=GREEN, hatch="////", label="引き出した名前（②）"), Line2D([], [], color=GREEN, lw=1.5, label="引き出した線"), Line2D([], [], color=GRAY, marker="o", ls="", ms=5, label="抜けたままの点")], loc="lower center", ncol=5, frameon=False, fontsize=9.3, bbox_to_anchor=(.5, .0))
    fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, "a3126_example_map.png", SRC + "でたらめに散らばる200個の1枚目。線の長さは10まで")

    # ---- 図2：線の長さの上限 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), sharey=True); T = (2, 3, 5, 10)
    for ax, kind in zip(axes, ("even", "cluster")):
        for clean, ls, lab in ((0, "-", "①線は何の上を通ってもよい"), (1, "--", "②線が名前の中を通らない")):
            t = [r for r in rows if r["kind"] == kind and r["clean"] == clean and r["top"] in T]; v = [r["saved_pct"] for r in t]
            ax.errorbar(T, v, yerr=err(t, "saved_pct"), color=GREEN, ls=ls, marker="o", ms=6.5, mfc="white" if clean else GREEN, lw=1.9, ecolor=INK, elinewidth=1, label=lab)
            for a, c in zip(T, v):
                ax.text(a, c + 3, show(c), ha="center", va="bottom", fontsize=9.3)
        ax.set_xticks(T); ax.set_xlim(1.2, 10.9); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("線の長さの上限（図の1辺が100）"); ax.set_title(f"{KIND[kind]}200個（抜けた名前 平均{show(np.mean(runs[kind]))}本）", fontsize=12)
    axes[0].set_ylabel("抜けていた名前のうち入った割合（%）"); axes[1].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.tight_layout()
    save(fig, "a3126_by_length.png", SRC + "500枚の平均どうしの割合")

    # ---- 図3：線が名前の中を通らない決まりでの、抜けた名前の分かれ方 ----
    fig, ax = plt.subplots(figsize=(9.2, 3.5)); base = np.zeros(2); Y = np.array([1, 0])
    for key, kw, lab in (("saved_pct", dict(fc="white", ec=GREEN, hatch="////"), "入った"), ("under_name_pct", dict(fc=GRAY, ec=GRAY), "入らない：点がほかの名前の四角の下にある"), ("other_pct", dict(fc="white", ec=GRAY), "入らない：それ以外")):
        v = np.array([r[key] for r in split]); ax.barh(Y, v, left=base, height=.5, label=lab, lw=1.2, **kw)
        for a, c, l in zip(Y, v, base):
            ax.text(l + c / 2, a, show(c) + "%", ha="center", va="center", fontsize=10.5, bbox=dict(fc="white", ec="none", pad=1.5))
        base += v
    ax.set_yticks(Y); ax.set_yticklabels(["でたらめ200個", "かたまる200個"]); ax.set_xlim(0, 100.3); ax.set_ylim(-.45, 1.45); ax.set_xlabel("抜けていた名前の内わけ（%）"); ax.set_title("②線が名前の中を通らない決まり（長さ10まで）で、入る名前と入らない名前", fontsize=12, pad=30)
    ax.legend(frameon=False, fontsize=9.3, ncol=3, loc="lower center", bbox_to_anchor=(.5, .98))
    save(fig, "a3126_split_of_missing.png", SRC + "500枚の平均どうしの割合", y=-0.06)


if __name__ == "__main__":
    main()
