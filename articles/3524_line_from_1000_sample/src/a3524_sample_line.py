"""3524 見本1,000枚で別の写真を1組もまとめないいちばん広い線を選び、20,000枚に使うと、別の写真を何組まとめるのか？（同じ写真探し）

共通の場（場の種3513）の写真を20,000枚に増やし、1,000枚の見本を1回200通りずつ取って、見本で決めた線を全部に使う。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3524。乱数の種 3513・3524）"
REMAKE = [351301, 351302, 351303, 351304, 351305]
CAP = 20                            # 数える線の上限（見本に線20個以内の組がなければ、線は20個とする）


def close_pairs(A, top, step=250):
    """違いが top 以内の組（i＜j）：i・j・違いの数"""
    a = A[:, 0]; I, J, D = [], [], []
    for i in range(0, len(a), step):
        d = np.bitwise_count(a[i:i + step, None] ^ a[None, i:]); d[np.tril_indices(len(d))] = 99; p, q = np.nonzero(d <= top)
        I.append(p + i); J.append(q + i); D.append(d[p, q].astype(np.int64))
    return np.concatenate(I), np.concatenate(J), np.concatenate(D)


def fields(seed=FIELD_SEED, runs=5, big=20000, **kw):
    """写真の集まり［回］：組の番号 g、近い組 i・j・d、線ごとの別の写真の組の数 c"""
    out = []
    for r in range(runs):
        X, g = make_photos(r, seed, photos=big, **kw); i, j, d = close_pairs(pack(X), CAP); out.append((g, i, j, d, np.bincount(d, minlength=CAP + 1).cumsum()))
    return out


def sample_line(F, seed=FIELD_SEED, few=1000, tries=200, whole=False, less=0):
    """見本を tries 回取り、別の写真を1組もまとめないいちばん広い線と、その線で全部の写真を見たときにまとめる組を出す。
    whole：1枚ずつでなく、似た構図の組をまるごと取る（組に入らない写真も同じ割合）。less：選んだ線からさらに狭める数。
    返り値：線・まとめる組・見本の中の違い12個以内の組・見本の枚数［回×通り］"""
    LN, W, S, N = [], [], [], []
    for r, (g, i, j, d, c) in enumerate(F):
        R = np.random.default_rng([3524, seed, r]); big = len(g); many = g.max() + 1; line, s, n = [], [], []
        for _ in range(tries):
            if whole: q = R.random(many) < few / big; m = np.where(g >= 0, q[g], R.random(big) < few / big)
            else: m = np.zeros(big, bool); m[R.permutation(big)[:few]] = True
            k = m[i] & m[j]; e = d[k]; line.append(max((e.min() if len(e) else CAP + 1) - 1 - less, 0)); s.append((e <= 12).sum()); n.append(m.sum())
        LN.append(line); W.append(c[line]); S.append(s); N.append(n)
    return np.array(LN), np.array(W, float), np.array(S, float), np.array(N, float)


def b(v):
    """値・幅の下・幅の上（組の数も線も0より小さくならないので、0で止める）"""
    return [max(float(x), 0.) for x in v]


def look(L, W, S, N):
    return {"line": b(mean_band(L.mean(1))), "line_q10": float(q_inv(L, .1)), "line_q90": float(q_inv(L, .9)), "pairs": b(mean_band(W.mean(1))), "middle": float(q_inv(W, .5)), "q10": float(q_inv(W, .1)), "q90": float(q_inv(W, .9)), "max": float(W.max()),
            "zero_pct": float(100 * (W == 0).mean()), "over100_pct": float(100 * (W > 100).mean()), "over1000_pct": float(100 * (W > 1000).mean()), "sample_pairs_12": float(S.mean()), "sample_none_12_pct": float(100 * (S == 0).mean()), "sample_photos": float(N.mean())}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, r):
    out = {"setting": name}
    for k, v in r.items():
        if isinstance(v, list): out[k], out[k + "_lo"], out[k + "_hi"] = v
        else: out[k] = v
    return out


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = fields(); L, W, S, N = sample_line(F); m = out["main"] = look(L, W, S, N); v = np.sort(W.ravel())[::-1]
    m |= {"zero_count": int((W == 0).sum()), "top_tenth_share_pct": float(100 * v[:len(v) // 10].sum() / v.sum()), "above_mean_pct": float(100 * (W > W.mean()).mean()), "by_run_mean": b(W.mean(1)), "by_run_middle": [float(q_inv(w, .5)) for w in W]}
    cnt = np.bincount(L.ravel(), minlength=CAP + 1); C = np.array([f[4] for f in F]); many = 20000 * 19999 / (1000 * 999); out["times_more_pairs"] = many
    rows = [{"line": k, "samples": int(cnt[k]), "pairs_20000": b(mean_band(C[:, k]))[0], "pairs_20000_lo": b(mean_band(C[:, k]))[1], "pairs_20000_hi": b(mean_band(C[:, k]))[2], "min": int(C[:, k].min()), "max": int(C[:, k].max()), "expected_in_1000": float(C[:, k].mean() / many)} for k in range(2, 17)]
    out["by_line"] = rows; wcsv(RES / "by_line.csv", rows); print(m, "\n", *rows, sep="\n", flush=True)

    T = out["rules"] = {"main": m}; F3 = F[:3]
    for name, kw in (("main_3runs", {}), ("less_1", dict(less=1)), ("less_3", dict(less=3)), ("few_2000", dict(few=2000)), ("few_5000", dict(few=5000, tries=50)), ("whole_groups", dict(whole=True))): T[name] = look(*sample_line(F3, **kw)); print(name, T[name], flush=True)
    T["no_alike"] = look(*sample_line(fields(runs=3, share=0))); T["use_4000"] = look(*sample_line(fields(runs=3, big=4000)))
    T["near_02_05"] = look(*sample_line(fields(runs=3, near=(.2, .5)))); T["near_02_07"] = look(*sample_line(fields(runs=3, near=(.2, .7)))); print(*(T[k] for k in ("no_alike", "use_4000", "near_02_05", "near_02_07")), sep="\n", flush=True)
    keys = [k for k in T["main_3runs"]]; wcsv(RES / "rules.csv", [flat(k, {q: r[q] for q in keys}) for k, r in T.items()])

    rem = []
    for s in REMAKE:
        r = look(*sample_line(fields(s, runs=3), s)); rem.append({"seed": s, "line": r["line"][0], "pairs": r["pairs"][0], **{k: r[k] for k in ("middle", "q10", "q90", "zero_pct")}})
    out["remake"] = rem; out["remake_span"] = {k: [min(r[k] for r in rem), max(r[k] for r in rem)] for k in rem[0] if k != "seed"}; print(out["remake_span"])
    (RES / "a3524_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(DATA / "samples.csv", [{"run": r + 1, "sample": t + 1, "line": int(L[r, t]), "pairs_20000": int(W[r, t]), "sample_pairs_12": int(S[r, t])} for r in range(len(L)) for t in range(L.shape[1])])

    # ---- 図1：選ばれた線の散らばり ----
    fig, ax = plt.subplots(figsize=(9, 4.5)); k = np.arange(3, 16); ax.bar(k, cnt[3:16], color=BROWN, width=.75, label="その線が選ばれた見本の数")
    for x in k:
        if cnt[x]: ax.text(x, cnt[x] + 4, str(cnt[x]), ha="center", fontsize=9.5)
    ax.set_xticks(k); ax.set_ylim(0, cnt.max() * 1.2); ax.set_xlabel("見本1,000枚で選ばれた線（違いが何個以内か）"); ax.set_ylabel("見本の数（1,000通りのうち）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("同じ決め方でも、見本を取り直すと線は動く"); save(fig, "a3524_chosen_lines.png", SRC + "。20,000枚を5回、見本は1回200通り")

    # ---- 図2：線ごとの組の数 ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); q = [r for r in rows if 7 <= r["line"] <= 14]; x = [r["line"] for r in q]
    ax.plot(x, [r["pairs_20000"] for r in q], color=ORANGE, marker="o", lw=2, label="20,000枚の全部で数えた組"); ax.plot(x, [r["expected_in_1000"] for r in q], color=GRAY, marker="s", ls="--", lw=1.8, label="1,000枚の見本に入る見込み（式：全部の組÷400.4）")
    for r in q: ax.text(r["line"], r["pairs_20000"] * 1.5, f"{round_half_up(r['pairs_20000'], 1):,.1f}", ha="center", fontsize=9); ax.text(r["line"], r["expected_in_1000"] * .42, f"{round_half_up(r['expected_in_1000'], 2):.2f}", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6))
    ax.axhline(1, color=INK, lw=.8, ls=":"); ax.text(6.7, 1.15, "1組", fontsize=9); ax.set_yscale("log"); ax.set_ylim(.005, 40000); ax.set_xlim(6.6, 14.4); ax.set_xticks(x); ax.set_xlabel("同じとみなす線（違いが何個以内か）"); ax.set_ylabel("別の写真の組（目盛りは10倍ごと）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("見本に1組入るかどうかの線で、全部の写真には何百組もある"); save(fig, "a3524_pairs_by_line.png", SRC + "。5回の平均")

    # ---- 図3：決め方ごとの、まとめる組 ----
    Q = [("main", "見本1,000枚（主。5回）"), ("less_1", "選んだ線を1つ狭める"), ("less_3", "選んだ線を3つ狭める"), ("few_2000", "見本2,000枚"), ("few_5000", "見本5,000枚"), ("whole_groups", "約1,000枚を構図の組ごと取る"), ("no_alike", "似た構図なし"), ("near_02_05", "似た構図の近さ0.2〜0.5"), ("near_02_07", "似た構図の近さ0.2〜0.7"), ("use_4000", "使う先が4,000枚")]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for y, (n, _) in enumerate(Q):
        r = T[n]; ax.plot([r["q10"], r["q90"]], [y, y], color=INK, lw=1.4, label="1割の値〜9割の値" if y == 0 else None); ax.plot(r["middle"], y, "o", color=ORANGE, ms=9, label="真ん中の値" if y == 0 else None); ax.plot(r["pairs"][0], y, "D", mfc="white", mec=ORANGE, mew=1.8, ms=8, label="平均" if y == 0 else None)
        ax.text(r["q90"] + 14, y, f"真ん中{r['middle']:.0f}・平均{round_half_up(r['pairs'][0], 1):.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(Q))); ax.set_yticklabels([t for _, t in Q]); ax.invert_yaxis(); ax.set_xlim(-10, 1.3 * max(T[n]["q90"] for n, _ in Q)); ax.set_xlabel("見本で決めた線でまとめる、別の写真の組"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .5)); ax.set_title("見本の取り方で、まとめる組は桁で変わる"); save(fig, "a3524_rules.png", SRC + "。主のほかは3回")


if __name__ == "__main__":
    main()
