"""3507 違いが2つ以上なら「表にない」と答える決まりで、表にない種を「ない」と言える割合は、どれとも関わりのない種と、表のどれかと1項目だけ違うよく似た種とで何ポイント違い、表にある種の何%をまちがって「ない」と言うのか？（図鑑の引き方）

共通の場（場の種3501）の表と答え間違いを使い、表にない種の特徴だけをこの場面の乱数（種3507）で決める。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3507。乱数の種 3501・3507）"
REMAKE = [350101, 350102, 350103, 350104, 350105]
KIND = {"unrelated": None, "one_apart": 1, "two_apart": 2}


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
def strangers(f, e, near):
    """表にない種の本当の特徴［表×回×24］。near＝表の1種と違える項目の数（None なら半々ででたらめ）。
    12項目が表のどれかと同じになったら作り直す。項目13〜24は、よく似た種では元の種と同じ"""
    g = np.random.default_rng([e, 70 + (near or 0)]); t = f["table"]; out = np.zeros((TABLES, ASKS, ITEMS_MAX), np.uint8); todo = np.ones((TABLES, ASKS), bool)
    while todo.any():
        if near is None:
            x = (g.random(out.shape) < .5).astype(np.uint8)
        else:
            r = np.argsort(np.argsort(g.random((TABLES, ASKS, ITEMS)), -1), -1) < near
            x = truth(f).copy(); x[..., :ITEMS] ^= r.astype(np.uint8)
        out[todo] = x[todo]; todo = gaps(t, out).min(-1) == 0
    return out


def near_gap(f, true, rate, items=ITEMS):
    """いちばん近い種との違いの数［表×回］"""
    return gaps(f["table"], answers(f, rate, true), items).min(-1)


def measure(f, S, rate, line, items=ITEMS):
    no = {k: near_gap(f, S[k], rate, items) >= line for k in S}; L = near_gap(f, None, rate, items) >= line
    return {**{k: b3(v) for k, v in no.items()}, "gap_one": d3(no["unrelated"], no["one_apart"]), "gap_two": d3(no["unrelated"], no["two_apart"]), "listed": b3(L)}


def main():
    out = {"field_check": check()}
    f = make_field(); S = {k: strangers(f, 3507, n) for k, n in KIND.items()}
    rows, out["by_line"] = [], {}
    for p in (0, 5, 10):
        out["by_line"][p] = {}
        for line in (1, 2, 3, 4):
            r = measure(f, S, p / 100, line); out["by_line"][p][line] = r; rows.append(flat(miss_pct=p, items=12, line=line, **r))
    out["items24"] = {}
    for p in (0, 5, 10):
        out["items24"][p] = {}
        for line in (2, 3, 4, 5):
            r = measure(f, S, p / 100, line, 24); out["items24"][p][line] = r; rows.append(flat(miss_pct=p, items=24, line=line, **r))
    wcsv(RES / "by_line.csv", rows)

    # いちばん近い種との違いの数の分かれ方と、よく似た種で名前が出た回の中身
    rows, out["gap_share"] = [], {}
    for p in (0, 5, 10):
        G = {**{k: near_gap(f, S[k], p / 100) for k in S}, "listed": near_gap(f, None, p / 100)}
        out["gap_share"][p] = {k: [float(100 * (g == i).mean()) for i in range(7)] for k, g in G.items()}
        rows += [{"miss_pct": p, "gap": i, **{k: v[i] for k, v in out["gap_share"][p].items()}} for i in range(7)]
    wcsv(DATA / "gap_share.csv", rows)
    out["named_look_alike"] = {}
    for p in (5, 10):
        g = gaps(f["table"], answers(f, p / 100, S["one_apart"])); m = nearest(g, f["pick"])
        out["named_look_alike"][p] = [float(x) for x in share_band(m == f["who"], g.min(-1) < 2)]

    rem = {5: [], 10: []}
    for s0 in REMAKE:
        fr = make_field(s0); Sr = {k: strangers(fr, s0, n) for k, n in KIND.items()}
        for p in (5, 10):
            rem[p].append({"seed": s0, **measure(fr, Sr, p / 100, 2)})
    out["remake"] = rem; out["remake_span"] = {p: {k: span(rem[p], k) for k in rem[p][0] if k != "seed"} for p in rem}
    (RES / "a3507_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    look = {"unrelated": dict(color=GRAY, edgecolor=GRAY), "two_apart": dict(color="white", edgecolor=BROWN), "one_apart": dict(color=BROWN, edgecolor=BROWN), "listed": dict(color=BLUE, edgecolor=BLUE)}
    name = {"unrelated": "ない種：どれとも関わりなし", "two_apart": "ない種：表の1種と2項目違う", "one_apart": "ない種：表の1種と1項目だけ違う", "listed": "表にある種（まちがい）"}

    # ---- 図1：線2で「ない」と言う割合 ----
    fig, ax = plt.subplots(figsize=(9, 4.7))
    for k, p in enumerate((5, 10)):
        for j, key in enumerate(look):
            st = dict(look[key]); st["edgecolor"] = BROWN if key == "two_apart" else "white"
            bars(ax, [k * 5 + j], [out["by_line"][p][2][key]], width=.82, lw=1.4, hatch="//" if p == 10 else None, label=name[key] if k == 0 else None, **st)
    ax.set_xticks([1.5, 6.5]); ax.set_xticklabels(["答え間違い5%", "答え間違い10%（斜線）"]); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("「表にない」と言う割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center"); ax.set_title("1項目だけ違うよく似た種は、「表にない」と言いにくい（線は違い2つ）")
    save(fig, "a3507_said_not_in_table.png", SRC)

    # ---- 図2：違いの数の分かれ方 ----
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 6.8), sharex=True, sharey=True)
    for ax, key in zip(axes, ("listed", "one_apart", "unrelated")):
        v = out["gap_share"][5][key]; ax.bar(range(7), v, width=.75, **look[key])
        for i, y in enumerate(v):
            if y >= .05: ax.text(i, y + 1.5, f"{round_half_up(y, 1):.1f}", ha="center", fontsize=8.5)
        ax.axvline(1.5, color=INK, lw=1.2, ls=":"); ax.set_ylim(0, 85); ax.set_title(name[key].replace("（まちがい）", ""), fontsize=11, loc="left"); ax.set_ylabel("回の割合（%）", fontsize=9.5)
    axes[0].text(1.56, 70, "ここから右は「表にない」と言う", fontsize=9); axes[-1].set_xlabel("いちばん近い種との違いの数（12項目のうち）")
    fig.suptitle("よく似た種の多くは、線の内側に入る（答え間違い5%）", y=1.0); fig.tight_layout()
    save(fig, "a3507_gap_hills.png", SRC + "。0.05%に届かない棒の値は書いていない")

    # ---- 図3：線を動かす ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, src, lines, tt in ((axes[0], out["by_line"][5], (1, 2, 3, 4), "12項目を照らす"), (axes[1], out["items24"][5], (2, 3, 4, 5), "24項目を照らす")):
        for key, mk in (("unrelated", "s"), ("one_apart", "o"), ("listed", "^")):
            ax.plot(lines, [src[l][key][0] for l in lines], marker=mk, color=look[key]["color"], lw=2, label=name[key])
        ax.set_xticks(lines); ax.set_xlabel("線（違いがいくつ以上なら「ない」と言うか）"); ax.set_ylim(0, 104); ax.set_title(tt)
    axes[0].set_ylabel("「表にない」と言う割合（%）"); fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(.5, .95))
    fig.suptitle("線を遠くすると、まちがいは減るが、よく似た種も言えなくなる（答え間違い5%）", y=1.0); fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "a3507_move_the_line.png", SRC)


if __name__ == "__main__":
    main()
