"""3440 手本と同じ8音の続きが1つでもあれば捨てて作り直すと、32音の旋律を1本残すのに、直前の2音を見る決まりと3音を見る決まりとで平均何本ずつ作るのか？（自動の旋律）

共通の場（場の種3429）の手本を使う。作り直しの乱数は [3440, 場の種, 見る音の数]、組ごとの残りやすさの確かめは [3440, 場の種, 見る音の数, 1] から引く。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の手本の曲（乱数の種 3429・3440）"
REMAKES = (342901, 342902, 342903, 342904, 342905)
NAMES = {"weak": WEAK, "main": MAIN, "strong": STRONG}
JA = {"weak": "弱い偏り", "main": "主の偏り", "strong": "強い偏り"}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def t(v, nd=1): return f"{round_half_up(v, nd):,.{nd}f}"
def pct(b): return [100 * v for v in b]
def share(v): return pct(mean_band(np.asarray(v, float).reshape(len(v), -1).mean(1)))
def stopped(mel): return lengths(mel) < LEN
def same(hand, mel): return pct(share_of_same(hand, mel))


REPS, CAP = 10, 3000


def remake(h, k, seed, back=(), reps=REPS, cap=CAP):
    """手本と同じ8音の続きがなく32音に届く旋律が1本残るまで作る。作った本数［組×くり返し］、残らず打ち切った数、捨てた理由の数（同じ続き・続きはないが止まった）"""
    T = [next_table(h, z) for z in (k,) + tuple(back)]; S = len(h); n = S * reps; sid = np.repeat(np.arange(S), reps); N = np.zeros(n, int); live = np.arange(n); why = np.zeros(2, int); g = np.random.default_rng([3440, seed, k])
    H = np.sort((codes(h, RUN) + np.arange(S)[:, None, None] * NOTES ** RUN).ravel())
    for _ in range(cap):
        s = sid[live]; m = np.full((len(live), LEN), -1, np.int8); m[:, :k] = h[s, (g.random(len(live)) * h.shape[1]).astype(int), :k]; al = np.arange(len(live))
        for j in range(k, LEN):
            v = g.random(len(live))[al]; y = np.full(len(al), -1, np.int64)
            for t0 in T:
                z = np.flatnonzero(y < 0)
                if len(z): y[z] = look(t0, m[al[z], j - t0["k"]:j], s[al[z]], v[z])
            m[al, j] = y; al = al[y >= 0]
        q = codes(m, RUN) + s[:, None] * NOTES ** RUN; i = np.minimum(np.searchsorted(H, q), len(H) - 1); hit = ((H[i] == q) & (m[:, RUN - 1:] >= 0)).any(1); full = m[:, -1] >= 0
        N[live] += 1; why += [hit.sum(), (~hit & ~full).sum()]; live = live[hit | ~full]
        if not len(live): break
    return N.reshape(S, reps), len(live), why.tolist()


def plain(h, k, seed, reps=REPS):
    """同じ乱数で、表を辞書に、旋律と8音の続きを並びのまま扱って素朴に作り直した本数（照らし合わせ用）"""
    S = len(h); g = np.random.default_rng([3440, seed, k]); N = [0] * (S * reps); live = list(range(S * reps)); tabs, runs = [], []
    for s in range(S):
        d = {}; songs = h[s].tolist()
        for x in songs:
            for j in range(k, LEN): d.setdefault(tuple(x[j - k:j]), []).append(x[j])
        tabs.append(d); runs.append({tuple(x[j:j + RUN]) for x in songs for j in range(LEN - RUN + 1)})
    while live:
        v = g.random(len(live)); mel = [h[i // reps, int(a * h.shape[1]), :k].tolist() for i, a in zip(live, v)]; go = [True] * len(live)
        for j in range(k, LEN):
            w = g.random(len(live))
            for a, i in enumerate(live):
                if go[a]:
                    c = tabs[i // reps].get(tuple(mel[a][-k:]))
                    if c is None: go[a] = False
                    else: mel[a].append(c[int(w[a] * len(c))])
        nxt = []
        for a, i in enumerate(live):
            N[i] += 1; m = mel[a]
            if len(m) < LEN or any(tuple(m[j:j + RUN]) in runs[i // reps] for j in range(len(m) - RUN + 1)): nxt.append(i)
        live = nxt
    return np.array(N).reshape(S, reps)


def kept(h, m): return ~same_run(h, m)[0].any(-1) & ~stopped(m)


def view(h, u, k, seed, **a):
    """作った本数の平均・分かれ方と、比べる式 1÷残る割合（共通の旋律20,000本を全部合わせて出した割合）"""
    N, left, why = remake(h, k, seed, **a); r = {"made": mean_band(N.mean(1)), "middle": int(q_inv(N, .5)), "q90": int(q_inv(N, .9)), "most": int(N.max()), "first_try": share(N == 1), "left": left, "why_same": why[0], "why_stop": why[1], "set_mean_middle": float(q_inv(N.mean(1), .5)), "set_mean_most": float(N.mean(1).max())}
    if not a: p = kept(h, grow(h, u, k)).mean(1); r["keep_pct"] = pct(mean_band(p)); r["formula"] = boot_band(lambda x: 1 / x, p)
    return r, N


def by_set(h, k, seed, n=200):
    """組ごとに200本ずつ作って数えた残る割合［組］。逆数の平均は（200＋1）÷（残った本数＋1）で出す（残った本数が0の組でも割れるようにするため）"""
    x = kept(h, grow(h, np.random.default_rng([3440, seed, k, 1]).random((len(h), n, LEN)), k)).sum(1); p = x / n; inv = (n + 1) / (x + 1)
    return p, {"melodies": int(n * len(h)), "keep_pct": pct(mean_band(p)), "one_over_all": boot_band(lambda a: 1 / a, p), "mean_of_one_over": mean_band(inv), "gap": boot_band(lambda a, b: b - 1 / a, p, inv), "keep_q10": 100 * float(q_inv(p, .1)), "keep_middle": 100 * float(q_inv(p, .5)), "keep_q90": 100 * float(q_inv(p, .9)), "keep_least": 100 * float(p.min()), "keep_most": 100 * float(p.max()), "none_kept_sets": int((x == 0).sum())}


def main():
    out = checked(); hand, other, u = make_field(); h, o = hand[:, :SONGS], other[:, :SONGS]; out["by_bias"] = {}; made = {}; ps = {}
    for nm, bi in NAMES.items():
        if nm == "main": g, v, z = h, u, o
        else: g, z, v = make_field(bias=bi); g, z = g[:, :SONGS], z
        out["by_bias"][nm] = {}
        for k in (2, 3):
            r, N = view(g, v, k, FIELD_SEED); m = grow(g, v, k); r["same8"] = same(g, m); r["same8_unseen"] = same(z[:, :SONGS], m); r["stop"] = share(stopped(m)); r["any_same8"] = share(same_run(g, m)[0].any(-1)); r["any_same8_unseen"] = share(same_run(z[:, :SONGS], m)[0].any(-1)); out["by_bias"][nm][str(k)] = r
            if nm == "main": made[k] = N
        out["by_bias"][nm]["new_song"] = boot_band(lambda x: 1 / x, (~same_run(g, z if nm != "main" else other)[0].any(-1)).mean(1))
    out["main"] = {k: out["by_bias"]["main"][k] for k in ("2", "3")}; out["plain_check"] = {str(k): {"kept_melodies": 400, "different": int((plain(h[:40], k, FIELD_SEED) != remake(h[:40], k, FIELD_SEED)[0]).sum())} for k in (2, 3)}
    out["by_set"] = {}
    for k in (2, 3): ps[k], out["by_set"][str(k)] = by_set(h, k, FIELD_SEED)
    out["songs_100"] = view(hand, u, 3, FIELD_SEED)[0]; out["back"] = view(h, u, 3, FIELD_SEED, back=(2, 1))[0]
    N, left, why = remake(h, 4, FIELD_SEED, reps=1, cap=400); out["look_4"] = {"cap": 400, "sets": SETS, "left_pct": share(np.r_[np.ones(left), np.zeros(SETS - left)][:, None]), "why": why}
    del hand, other; out["remake"] = {}
    for sd in REMAKES:
        H, _, U = make_field(sd); out["remake"][str(sd)] = {str(k): view(H[:, :SONGS], U, k, sd)[0] for k in (2, 3)}
    dump(out, "a3440_main.json")
    write(RES / "by_bias.csv", [{"bias": nm, "look": k, "made": r["made"][0], "low": r["made"][1], "high": r["made"][2], "formula": r["formula"][0], "middle": r["middle"], "q90": r["q90"], "most": r["most"], "same8_pct": r["same8"][0], "same8_unseen_pct": r["same8_unseen"][0], "stop_pct": r["stop"][0]} for nm in NAMES for k, r in out["by_bias"][nm].items() if k != "new_song"])
    write(DATA / "still_none.csv", [{"made": n, "look2_pct": float(100 * (made[2] > n).mean()), "look3_pct": float(100 * (made[3] > n).mean())} for n in range(41)])
    write(DATA / "keep_by_set.csv", [{"set": i + 1, "look2_pct": float(100 * ps[2][i]), "look3_pct": float(100 * ps[3][i])} for i in range(SETS)])

    B = out["by_bias"]
    # 図1：何本作ってもまだ1本も残らない割合
    fig, ax = plt.subplots(figsize=(9.5, 4.8)); n = np.arange(41)
    for k, c in ((2, BLUE), (3, ORANGE)):
        r = B["main"][str(k)]; ax.step(n, [100 * (made[k] > i).mean() for i in n], where="post", color=c, lw=2.2, label=f"直前の{k}音（平均{t(r['made'][0], 2)}本、真ん中{r['middle']}本）"); ax.plot(n, 100 * (1 - 1 / r["formula"][0]) ** n, "o", ms=3, color=INK, label="どの組も同じ割合で残るとした式" if k == 3 else None)
    ax.set(xlim=(0, 40), ylim=(0, 103), xlabel="作った旋律の数（本）", ylabel="まだ1本も残っていない割合（%）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("2音ならほぼ1〜2本で残り、3音なら20本作っても残らないことがある"); save(fig, "a3440_still_none.png", SRC + "。手本20曲、主の偏り。1,000組で10回ずつ")

    # 図2：偏り
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.7))
    for ax, k, c in ((axs[0], "2", BLUE), (axs[1], "3", ORANGE)):
        top = max(B[nm][k]["made"][2] for nm in NAMES)
        for i, nm in enumerate(NAMES):
            r = B[nm][k]; ax.bar(i, r["made"][0], width=.56, color=c, label="数えた平均" if i == 0 else None); ax.vlines(i, r["made"][1], r["made"][2], color=INK, lw=1.4); ax.hlines(r["formula"][0], i - .36, i + .36, color=INK, ls=":", lw=2, label="式：1÷残る割合" if i == 0 else None); ax.text(i, r["made"][2] + top * .02, t(r["made"][0], 2) + "本", ha="center", fontsize=11)
        ax.set_xticks(range(3), [JA[nm] for nm in NAMES]); ax.set(ylim=(0, top * 1.28), ylabel="1本残すのに作る本数（平均）", title=f"直前の{k}音を見る決まり"); ax.legend(frameon=False, fontsize=9.5, loc="upper left" if k == "2" else "upper right")
    fig.suptitle("3音では、偏りが弱くても強くても主の偏りより多い（左右で縦軸の目盛りが違う）"); fig.tight_layout(); save(fig, "a3440_by_bias.png", SRC + "。手本20曲。1,000組で10回ずつ。縦の細い線は95%の幅")

    # 図3：組ごとの残る割合
    fig, ax = plt.subplots(figsize=(9.5, 4.6)); ed = np.arange(-1.25, 101.3, 2.5)
    for k, c in ((3, ORANGE), (2, BLUE)): ax.hist(100 * ps[k], bins=ed, color=c, edgecolor="white", lw=.5, label=f"直前の{k}音（全部の組では{t(100 * ps[k].mean())}%）")
    ax.set(xlim=(-2, 101), xlabel="その組で作った200本のうち、残る旋律の割合（%）", ylabel="手本の組の数（1,000組のうち）"); ax.legend(frameon=False, loc="upper center"); ax.set_title("同じ決まりでも、手本の組によって残りやすさが違う"); save(fig, "a3440_keep_by_set.png", SRC + "。手本20曲、主の偏り。1組で200本ずつ作って数えた割合")


if __name__ == "__main__":
    main()
