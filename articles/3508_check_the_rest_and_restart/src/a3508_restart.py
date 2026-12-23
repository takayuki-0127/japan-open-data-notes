"""3508 枝分かれで出た種の残り6項目を照らし、2つ以上違えば初めから引き直すと、当たりは何ポイント上がり、引き直しは何%で起きるのか？（図鑑の引き方）

共通の場（場の種3501）の表とはじめの12の答えを使い、引き直しの6問の間違いだけをこの場面の乱数（種3508）で決める。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3508。乱数の種 3501・3508）"
REMAKE = [350101, 350102, 350103, 350104, 350105]
REST = list(range(STEPS, ITEMS))   # 枝分かれで聞かない残り6項目


def b3(v, scale=100.0):
    return [float(x) for x in band(v, scale)]


def d3(a, b):
    return b3(np.asarray(a, float) - np.asarray(b, float))


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(**kw):
    """値・幅の下・幅の上の3つ組を、表の3列にする"""
    out = {}
    for k, v in kw.items():
        if isinstance(v, list):
            out[k], out[k + "_lo"], out[k + "_hi"] = v
        else:
            out[k] = v
    return out


def span(rows, key):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    v = [r[key][0] for r in rows]
    return [min(v), max(v)]


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def bars(ax, x, vals, nd=3, off=1.0, fs=9, **kw):
    """棒と幅の線と値の文字"""
    m = [v[0] for v in vals]
    ax.bar(x, m, yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], error_kw={"elinewidth": 1, "ecolor": INK, "capsize": 2}, **kw)
    for xi, v in zip(x, vals):
        ax.text(xi, v[2] + off, f"{round_half_up(v[0], nd):.{nd}f}", ha="center", va="bottom", fontsize=fs)
def again_draws(f, e):
    g = np.random.default_rng([e, 8]); u2 = g.random((2,) + f["miss"].shape)
    return u2, g.random(f["miss"].shape)


def restart(f, draws, rate, line=2, tries=1, keep=0.0, closer=False):
    """はじめの当たり、引き直したあとの当たり、引き直したか、引き直した回数。
    keep＝はじめの間違い方をそのままくり返す項目の割合。closer＝残り6項目の違いが減ったときだけ取りかえる"""
    t, w = f["table"], f["who"]; u2, same = draws; a = answers(f, rate); G = gaps(t, a, REST)
    far = lambda k: np.take_along_axis(G, k[..., None], 2)[..., 0]
    now = branch(t, f["depth"], a); first = now == w; gap = far(now); todo = gap >= line; redo0 = todo; n = np.zeros(w.shape, int)
    for i in range(tries):
        n += todo; b2 = branch(t, f["depth"], answers(f, rate, u=np.where(same < keep, f["miss"], u2[i]))); g2 = far(b2)
        take = todo & (g2 < gap) if closer else todo
        now = np.where(take, b2, now); gap = np.where(take, g2, gap); todo = gap >= line
    return first, now == w, redo0, n


def main():
    out = {"field_check": check()}
    f = make_field(); D = again_draws(f, 3508); s3 = lambda a, b: [float(x) for x in share_band(a, b)]
    out["main"], per = {}, {}
    for p in (5, 10):
        x, y, r, n = restart(f, D, p / 100); m = nearest(gaps(f["table"], answers(f, p / 100)), f["pick"]) == f["who"]
        out["main"][p] = {"before": b3(x), "after": b3(y), "gain": d3(y, x), "redo": b3(r), "asked": b3(12 + STEPS * n, 1.), "match_12": b3(m), "match_minus_after": d3(m, y),
                          "redo_when_right": s3(r, x), "redo_when_wrong": s3(r, ~x), "wrong_to_right": b3(~x & y), "right_to_wrong": b3(x & ~y),
                          "hit_when_not_redone": s3(x, ~r), "first_right_when_redone": s3(x, r), "hit_when_redone": s3(y, r)}
        per.update({f"before_{p}": 100 * x.mean(1), f"after_{p}": 100 * y.mean(1), f"redo_{p}": 100 * r.mean(1), f"match_12_{p}": 100 * m.mean(1)})
    wcsv(DATA / "per_table.csv", [{"table": i + 1, **{k: float(v[i]) for k, v in per.items()}} for i in range(TABLES)])

    rows, out["same_mistake"], out["other_ways"] = [], {}, {}
    for p in (5, 10):
        out["same_mistake"][p], out["other_ways"][p] = {}, {}
        m = nearest(gaps(f["table"], answers(f, p / 100)), f["pick"]) == f["who"]
        def one(**kw):
            x, y, r, n = restart(f, D, p / 100, **kw)
            return {"after": b3(y), "gain": d3(y, x), "redo": b3(r), "asked": b3(12 + STEPS * n, 1.), "match_minus_after": d3(m, y)}
        for k in (0, 25, 50, 80, 100):
            out["same_mistake"][p][k] = one(keep=k / 100); rows.append(flat(miss_pct=p, way=f"same_mistake_{k}", **out["same_mistake"][p][k]))
        for name, kw in (("line_1", {"line": 1}), ("line_2", {}), ("line_3", {"line": 3}), ("line_4", {"line": 4}), ("up_to_2_restarts", {"tries": 2}), ("keep_the_closer", {"closer": True})):
            out["other_ways"][p][name] = one(**kw); rows.append(flat(miss_pct=p, way=name, **out["other_ways"][p][name]))
    wcsv(RES / "other_ways.csv", rows)

    # はじめから照らす項目の数を増やしたとき（聞く数をそろえて比べるため）
    rows, out["match_items"] = [], {}
    for p in (5, 10):
        a = answers(f, p / 100); y1, y2 = (restart(f, D, p / 100, tries=k)[1] for k in (1, 2)); out["match_items"][p] = {}
        for k in (12, 13, 14, 15, 16, 17):
            m = nearest(gaps(f["table"], a, k), f["pick"]) == f["who"]
            r = {"hit": b3(m), "minus_1_restart": d3(m, y1), "minus_2_restarts": d3(m, y2)}
            out["match_items"][p][k] = r; rows.append(flat(miss_pct=p, items=k, **r))
    wcsv(RES / "match_items.csv", rows)

    rem = {5: [], 10: []}
    for s0 in REMAKE:
        fr = make_field(s0); Dr = again_draws(fr, s0)
        for p in (5, 10):
            x, y, r, _ = restart(fr, Dr, p / 100); m = nearest(gaps(fr["table"], answers(fr, p / 100)), fr["pick"]) == fr["who"]
            rem[p].append({"seed": s0, "before": b3(x), "after": b3(y), "gain": d3(y, x), "redo": b3(r), "match_minus_after": d3(m, y), "match_12": b3(m)})
            z = restart(fr, Dr, p / 100, tries=2)[1]; rem[p][-1].update({"gain_2": d3(z, x), "match_minus_2": d3(m, z)})
    out["remake"] = rem; out["remake_span"] = {p: {k: span(rem[p], k) for k in rem[p][0] if k != "seed"} for p in rem}
    (RES / "a3508_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：引き直す前とあと、12項目を照らす引き方 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for k, p in enumerate((5, 10)):
        r = out["main"][p]
        for j, (key, c, lab) in enumerate((("before", ORANGE, "枝分かれだけ（6問）"), ("after", GREEN, "残り6項目を照らして引き直す"), ("match_12", BLUE, "はじめから12項目を照らす（12問）"))):
            bars(ax, [k * 4 + j], [r[key]], color=c, width=.8, hatch="//" if p == 10 else None, edgecolor="white", label=lab if k == 0 else None)
    ax.set_xticks([1, 5]); ax.set_xticklabels([f"答え間違い{p}%{'（斜線）' if p == 10 else ''}\n引き直しは平均{round_half_up(out['main'][p]['asked'][0], 4):.4f}問" for p in (5, 10)])
    ax.set_ylim(0, 126); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("名前の当たり（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("1回引き直すと上がるが、はじめから12項目を照らす引き方には届かない")
    save(fig, "a3508_before_after.png", SRC)

    # ---- 図2：同じ間違いのくり返し ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, p in zip(axes, (5, 10)):
        r = out["same_mistake"][p]; bars(ax, range(5), [v["gain"] for v in r.values()], off=.3, color=GREEN, width=.65, hatch="//" if p == 10 else None, edgecolor="white")
        ax.set_xticks(range(5)); ax.set_xticklabels([f"{k}%" for k in r]); ax.set_title(f"答え間違い{p}%"); ax.set_xlabel("はじめの間違い方をくり返す割合"); ax.set_ylim(0, 23)
    axes[0].set_ylabel("引き直しで上がる分（ポイント）"); fig.suptitle("同じ間違いをくり返すほど、引き直しの効きは縮む", y=1.0); fig.tight_layout()
    save(fig, "a3508_same_mistake.png", SRC)

    # ---- 図3：線を動かす ----
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), sharey=True)
    for ax, p in zip(axes, (5, 10)):
        r = [out["other_ways"][p][f"line_{l}"] for l in (1, 2, 3, 4)]
        bars(ax, np.arange(4) - .2, [v["gain"] for v in r], off=1, fs=8, nd=2, color=GREEN, width=.38, hatch="//" if p == 10 else None, edgecolor="white", label="当たりの上がり（ポイント）")
        bars(ax, np.arange(4) + .2, [v["redo"] for v in r], off=1, fs=8, nd=2, color="white", width=.38, hatch="//" if p == 10 else None, edgecolor=GREEN, label="引き直した回の割合（%）")
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{l}つ以上" for l in (1, 2, 3, 4)]); ax.set_xlabel("残り6項目の違いがいくつなら引き直すか"); ax.set_title(f"答え間違い{p}%"); ax.set_ylim(0, 85)
    axes[0].set_ylabel("ポイント・%"); axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("違い1つで引き直すと、引き直しは増えるが、当たりは2つの線より上がらない", y=1.0); fig.tight_layout()
    save(fig, "a3508_move_the_line.png", SRC)


if __name__ == "__main__":
    main()
