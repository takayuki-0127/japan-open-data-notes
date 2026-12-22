"""3079 同じ書き手の200語の文が5本あるとき、1本ずつ当てて多数決にするのと、1つにつないで当てるのとで、当たる割合は何ポイント違うか（書き手の見分け）

5本は同じ人が書いたと分かっている。票が並んだら、並んだ人から同じ割合で選んだものとして数える（1÷並んだ人数）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, write_text, distance, pick, hit, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, BLOCK,
                    DATA, RES, BLUE, GREEN, INK)

NO = 3079
N, M = 200, 5                               # 1本の長さ（語）と本数
ME = np.arange(10)
REMAKE = (306901, 306902, 306903, 306904, 306905)      # 場を作り直すときの種
SRC = "出典：作成者が置いた架空のデータ（記事3079）。"


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def share(m):
    """組ごとの、あてはまる文の割合（%）"""
    return 100.0 * m.mean(1)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値（場の種3069）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def pieces(rate, n, m, seed):
    """n 語の文を m 本。つなぐと、場の n×m 語の文と同じになる"""
    return [write_text(rate, n, seed, start=k * n // BLOCK) for k in range(m)]


def compare(X, n, q):
    """1本だけ・多数決・つなぐの当たる割合と、票の並び方"""
    D = [distance(x / n, q) for x in X]; P = [pick(d) for d in D]; v = sum((p[:, :, None] == ME).astype(int) for p in P)      # 票の数［組×書き手×候補］
    top = v.max(2); tie = (v == top[:, :, None]).sum(2); mine = v[:, ME, ME]; joined = pick(distance(sum(X) / (n * len(X)), q)); s = sum(D)
    one, vote, join = hit(D[0]), 100 * ((mine == top) / tie).mean(1), share(joined == ME); by_near = share((-v + 1e-3 * s / s.max()).argmin(2) == ME)
    r = {"one": band(one), "vote": band(vote), "join": band(join), "diff": band(join - vote), "tied": band(share(tie > 1)), "tie_by_distance": band(by_near), "join_minus_tie_by_distance": band(join - by_near),
         "sum_of_distances_same_as_join": bool((s.argmin(2) == joined).all())}
    return r, mine, joined == ME


def main():
    out = {"field_check": check_field()}
    F = make_field(); r, q, seed = F["rate"], F["sample"], F["seed"]
    X = pieces(r, N, 9, seed); out["main"], mine, ok = compare(X[:M], N, q)
    votes = [{"own_votes": k, "texts": int((mine == k).sum()), "joined_right": int((ok & (mine == k)).sum())} for k in range(M + 1)]
    out["pieces"] = [{"pieces": m, **(out["main"] if m == M else compare(X[:m], N, q)[0])} for m in (3, 5, 9)]
    out["length"] = [{"length": n, **(out["main"] if n == N else compare(pieces(r, n, M, seed), n, q)[0])} for n in (100, 200, 300, 500)]
    out["rate_moves"] = [{"move": 0, **out["main"]}]
    for sd in (.2, .3):                     # 同じ人でも、文ごとに語の割合が動く
        g = np.random.default_rng([NO, 1]); Y = [write_text(r * np.exp(sd * g.standard_normal(r.shape)), N, seed, start=k * N // BLOCK) for k in range(M)]
        out["rate_moves"].append({"move": sd, **compare(Y, N, q)[0]})
    out["mixed"] = [{"others": 0, **out["main"]}] + [{"others": b, **compare(X[:M - b] + [np.roll(x, -1, 1) for x in X[M - b:M]], N, q)[0]} for b in (1, 2)]      # 終わりの b 本が次の人の文
    out["remake"] = []
    for s in REMAKE:
        G = make_field(s); Y = pieces(G["rate"], N, M, s); g = G["sample"]
        out["remake"].append({"seed": s, **compare(Y, N, g)[0], "mixed2": compare(Y[:3] + [np.roll(x, -1, 1) for x in Y[3:]], N, g)[0]})
    lh = lambda v: [min(v), max(v)]
    out["remake_range"] = {**{k: lh([e[k][0] for e in out["remake"]]) for k in ("one", "vote", "join", "diff", "tied", "join_minus_tie_by_distance")}, "mixed2_diff": lh([e["mixed2"]["diff"][0] for e in out["remake"]])}
    out["own_votes"] = votes
    (RES / "a3079_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [(f"pieces_{e['pieces']}", e) for e in out["pieces"]] + [(f"length_{e['length']}", e) for e in out["length"]] + [(f"rate_moves_{e['move']}", e) for e in out["rate_moves"]] + [(f"others_{e['others']}", e) for e in out["mixed"]] \
        + [(f"remake_{e['seed']}", e) for e in out["remake"]] + [(f"remake_{e['seed']}_others_2", e["mixed2"]) for e in out["remake"]]
    write_csv(RES / "cases.csv", [{"case": a, **{c: v for k in ("one", "vote", "join", "diff", "tied", "tie_by_distance", "join_minus_tie_by_distance") for c, v in flat(k, e[k]).items()}} for a, e in cases])
    write_csv(DATA / "own_votes.csv", votes)

    def bars(ax, rows, names, fs=9.5):
        for i, e in enumerate(rows):
            for d, k, fc, ec, nm in ((-.27, "one", "white", BLUE, "1本だけで当てる"), (0, "vote", BLUE, BLUE, "1本ずつ当てて多数決"), (.27, "join", GREEN, GREEN, "1つにつないで当てる")):
                b = e[k]; ax.bar(i + d, b[0], width=.24, color=fc, edgecolor=ec, lw=1.4, label=nm if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.2); ax.text(i + d, b[2] + 1.2, show(b[0]), ha="center", fontsize=8.5)
            ax.text(i + .13, 109, f"差 {show(e['diff'][0], 1)}", ha="center", fontsize=10.5)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels(names, fontsize=fs); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))

    # ---- 図1：本数と長さ ----
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.9), sharey=True, gridspec_kw={"width_ratios": [3, 4]})
    bars(axs[0], out["pieces"], [f"200語×{m}本" for m in (3, 5, 9)]); bars(axs[1], out["length"], [f"{n}語×5本" for n in (100, 200, 300, 500)])
    axs[0].set_ylabel("当たる割合（%）"); axs[0].set_title("本数を変える", fontsize=11.5); axs[1].set_title("1本の長さを変える", fontsize=11.5); h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .985), fontsize=10); fig.suptitle("この場では、同じ書き手の文なら多数決よりつないで当てる方が高い", fontsize=13, y=1.03); fig.subplots_adjust(top=.83, wspace=.05)
    save(fig, "a3079_by_pieces_and_length.png", SRC + "「差」は、つなぐ−多数決（ポイント）。細い縦線は95%の幅", y=-.03)

    # ---- 図2：別の人の文がまざる ----
    fig, ax = plt.subplots(figsize=(8.8, 4.9)); bars(ax, out["mixed"], ["5本とも本人", "4本が本人\n1本は別の人", "3本が本人\n2本は同じ別の人"], 10)
    ax.set_ylabel("本人が選ばれる割合（%）"); ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.15)); ax.set_title("別の人の文が2本まざると、つなぐ良さはほとんどなくなる")
    save(fig, "a3079_mixed_writers.png", SRC + "200語×5本。「差」は、つなぐ−多数決（ポイント）。細い縦線は95%の幅", y=-.13)

    # ---- 図3：本人に入った票の数ごと ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); a = np.array([e["texts"] for e in votes]) / 200; c = np.array([e["joined_right"] for e in votes]) / 200
    ax.bar(np.arange(M + 1) - .2, a, width=.38, color="white", edgecolor=BLUE, lw=1.4, label="5本の束の割合"); ax.bar(np.arange(M + 1) + .2, c, width=.38, color=GREEN, label="そのうち、つなぐと当たる分")
    for k in range(M + 1):
        ax.text(k - .2, a[k] + .6, show(a[k]), ha="center", fontsize=9.5); ax.text(k + .2, c[k] + .6, show(c[k]), ha="center", fontsize=9.5)
    ax.set_xticks(range(M + 1)); ax.set_xticklabels([f"{k}票" for k in range(M + 1)]); ax.set_xlabel("1本ずつ当てたとき、本人に入った票の数"); ax.set_ylabel("全部の束に対する割合（%）"); ax.set_ylim(0, max(a) * 1.18); ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_title("本人の票が2票以下の束でも、つなぐと当たるものが多い")
    save(fig, "a3079_own_votes.png", SRC + "200語×5本の束が2万個", y=-.05)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
