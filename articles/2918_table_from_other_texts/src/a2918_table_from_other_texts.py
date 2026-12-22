"""2918 出る割合の表を、問題と同じ文章の集まりから作るのと、別の集まりから作るのとで、戻せる割合は何ポイント違うのか？（文字の置き換えパズル）

共通の場（場の種2913）と同じ作りの問題5,000問（種2918）を、同じ集まりの表と、別の集まり40通りの表で解く（出る回数の順に当てはめる解き方）。
別の集まりは、1文字ずつの割合と続き方を動かしたもの。答えの幅は、別の集まり1つを単位にして出す。
"""
import json
from common import *

NO, N = 2918, 5000
LENS = (300, 1000, 2000)
SHIFTS = (("0.15", dict(shift=.15, mix=.95), 20), ("0.3", {}, 40), ("0.6", dict(shift=.6, mix=.5), 20))
SRC = "出典：作成者が置いた架空のデータ（記事2918）"


def pct(t):
    return [100 * float(v) for v in t]


def main():
    f = make_field(); Q, r, L = f["Q"], f["rate"], f["L"]; got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    X = FOLD[make_texts(Q, N, max(LENS), NO)]; key = make_key(N, 46, NO)
    out["example_first10"] = "".join(KANA46[i] for i in X[0, :10])
    # 文字ごとの回数と印ごとの回数を先に数えておき、表だけを取りかえて解く
    cnt = {n: count1(X[:, :n], 46) for n in LENS}; code = {}
    for n in LENS:
        code[n] = np.empty_like(cnt[n]); np.put_along_axis(code[n], key, cnt[n], 1)
    me = np.arange(46)

    def token(rate, n):
        ok = np.take_along_axis(solve_rank(code[n], rate), key, 1) == me
        return (cnt[n] * ok).sum(1) / n

    own = {n: token(r, n) for n in LENS}
    out["fast_equals_run_rank"] = all(bool(np.array_equal(own[n], run_rank(X[:, :n], r, NO)["token"])) for n in LENS)
    out["own"] = {str(n): pct(mean_band(own[n])) for n in LENS}
    out["others"] = {}; rows = []
    for nm, kw, m in SHIFTS:
        D = {n: [] for n in LENS}; O = {n: [] for n in LENS}; gap = []
        for q in range(m):
            rr = make_table(FOLD[make_texts(other_pair_rates(q, **kw), 200, 1000, 291800 + q)], 46)[0]; gap.append(float(np.abs(rr - r).mean() * 100))
            row = {"shift": nm, "collection": q + 1, "mean_abs_rate_gap_point": gap[-1]}
            for n in LENS:
                t = token(rr, n); O[n].append(t.mean()); D[n].append((own[n] - t).mean()); row[f"token_pct_{n}"] = float(100 * t.mean()); row[f"lower_by_point_{n}"] = float(100 * D[n][-1])
            rows.append(row)
        out["others"][nm] = {"collections": m, "mean_abs_rate_gap_point": float(np.mean(gap)),
                             **{str(n): {"token_pct": pct(mean_band(O[n])), "lower_by": pct(mean_band(D[n])), "min": float(100 * min(D[n])), "median": float(100 * np.median(D[n])),
                                         "max": float(100 * max(D[n])), "collections_lower": int(sum(d > 0 for d in D[n]))} for n in LENS}}
        print(nm, flush=True)
    # 同じ集まりのまま、表を作る文だけを変える
    out["same_collection"] = {}
    for nm, tx in (("作り直し1,000本", FOLD[make_texts(Q, 1000, 1000, 291850)]), ("はじめの200本", FOLD[f["col"][:200]]), ("はじめの100本", FOLD[f["col"][:100]]), ("はじめの10本", FOLD[f["col"][:10]])):
        rr = make_table(tx, 46)[0]
        out["same_collection"][nm] = {str(n): pct(mean_band(own[n] - token(rr, n))) for n in LENS}
        out["same_collection"][nm]["same_order"] = bool((np.argsort(-rr, kind="stable") == np.argsort(-r, kind="stable")).all())
    # 2文字の組も使う解き方（揺さぶり30回）、300問・1,000文字、別の集まり5通り
    a = run_pair(X[:300, :1000], r, L, NO)["token"]; D = []
    for q in range(5):
        rr, LL = make_table(FOLD[make_texts(other_pair_rates(q), 1000, 1000, 291860 + q)], 46); D.append(float(100 * (a - run_pair(X[:300, :1000], rr, LL, NO)["token"]).mean())); print("pair", q, D[-1], flush=True)
    out["pair_solver_300problems_1000"] = {"kicks": KICKS, "own": pct(mean_band(a)), "lower_by_each": D, "lower_by_mean": float(np.mean(D))}
    out["n_problems"] = N
    with open(RES / "a2918_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    with open(DATA / "by_collection.csv", "w", encoding="utf-8") as h:
        ks = list(rows[0]); h.write(",".join(ks) + "\n")
        for w in rows:
            h.write(",".join(f"{w[k]:.6f}" if isinstance(w[k], float) else str(w[k]) for k in ks) + "\n")

    B = out["others"]["0.3"]
    # 図1：40通りの別の集まり
    fig, ax = plt.subplots(figsize=(9, 4.6)); v = np.sort([w["token_pct_300"] for w in rows if w["shift"] == "0.3"])[::-1]
    ax.bar(np.arange(1, 41), v, .7, color=GRAY, label="別の集まりの表（40通り）")
    ax.axhline(out["own"]["300"][0], color=ORANGE, lw=2.2, label=f"同じ集まりの表（{round_half_up(out['own']['300'][0], 2):.2f}%）")
    ax.axhline(B["300"]["token_pct"][0], color=INK, ls=":", lw=1.8, label=f"別の集まり40通りの平均（{round_half_up(B['300']['token_pct'][0], 2):.2f}%）")
    ax.set_ylim(0, 18); ax.set_xlim(0, 41); ax.set_xlabel("別の集まり（戻せた割合の高い順）"); ax.set_ylabel("戻せた文字の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title(f"どの別の集まりかで、下がり方は{round_half_up(B['300']['min'], 2):.2f}〜{round_half_up(B['300']['max'], 2):.2f}ポイントと動く")
    save(fig, "a2918_40_collections.png", SRC + "。300文字の文5,000問、出る回数の順に当てはめる解き方", y=-.03)
    # 図2：文の長さ
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(3)
    for k, (t, c, l) in enumerate((([out["own"][str(n)] for n in LENS], ORANGE, "同じ集まりの表"), ([B[str(n)]["token_pct"] for n in LENS], GRAY, "別の集まりの表（40通りの平均）"))):
        m = np.array([z[0] for z in t]); ax.bar(x + (k - .5) * .36, m, .34, color=c, label=l, yerr=[m - [z[1] for z in t], [z[2] for z in t] - m], capsize=3, ecolor=INK)
        for i in range(3):
            ax.text(x[i] + (k - .5) * .36, t[i][2] + .3, f"{round_half_up(m[i], 2):.2f}%", ha="center", fontsize=9)
    for i, n in enumerate(LENS):
        ax.text(i, 21.6, f"差 {round_half_up(B[str(n)]['lower_by'][0], 2):.2f}ポイント", ha="center", fontsize=10.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{n:,}文字" for n in LENS]); ax.set_ylim(0, 27); ax.set_ylabel("戻せた文字の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("長い文ほど、別の集まりの表との差が開く")
    save(fig, "a2918_by_length.png", SRC + "。5,000問、出る回数の順に当てはめる解き方。縦の線は幅", y=-.03)
    # 図3：表のずれの大きさと下がり方
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (nm, _, m), fc, ec, mk in zip(SHIFTS, (LIGHT, GRAY, "white"), (LIGHT, GRAY, GRAY), "^os"):
        w = [z for z in rows if z["shift"] == nm]
        ax.scatter([z["mean_abs_rate_gap_point"] for z in w], [z["lower_by_point_300"] for z in w], facecolor=fc, edgecolor=ec, linewidth=1.4, marker=mk, s=38, label=f"別の集まり、動かす幅{nm}（{m}通り）" + ("＝主な置き方" if nm == "0.3" else ""))
    ax.axhline(0, color=ORANGE, lw=2.2, label="同じ集まりの表"); ax.set_xlim(0, None); ax.set_ylim(-.3, 9.8); ax.set_xlabel("表の割合の違い（1文字あたりの平均、ポイント）"); ax.set_ylabel("同じ集まりの表より低い分（ポイント）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("集まりの違いが大きいほど下がるが、同じ幅でもばらつく")
    save(fig, "a2918_gap_and_drop.png", SRC + "。点1つが別の集まり1つ。300文字の文5,000問", y=-.03)


if __name__ == "__main__":
    main()
