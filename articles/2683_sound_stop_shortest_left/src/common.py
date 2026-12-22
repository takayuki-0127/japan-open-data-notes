"""共通：フォント・保存先・企画157の共通の場（場の種2673）"""
from pathlib import Path
import logging, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 企画157 共通の場（場の種2673） ----------------
# 架空のゲームの効果音。1つの「場面」は10秒。音はでたらめに（前の音と関係なく）来て、1つずつ決まった長さだけ鳴る。
# 同時に鳴らせる数には上限があり、上限に届いているときに来た音の扱いを決まり（policy）で変える。
# 場面の始めの状態をならすため、0秒より3秒前（−3秒）から音を来させ、数えるのは 0〜10秒に来た音だけにする。
FIELD_SEED = 2673
N_SCENES = 10_000              # 10,000場面
T_SCENE = 10.0                 # 1場面＝10秒（数える範囲 0≦時刻＜10）
WARM = 3.0                     # ならしの3秒（−3〜0秒に来た音は鳴らすが数えない）
M_MAX = 1200                   # 1場面に引く音の数（1秒に80でも13秒分に足りる数）
RATE = 40.0                    # 1秒に来る音の数（既定）。静かな場面5・戦いの場面80
LIMIT = 32                     # 同時に鳴らせる数の上限（既定）
DUR_MEAN = 0.8                 # 音の長さの平均（切る前の右に長い山の平均、秒）
DUR_SIG = 0.5                  # 音の長さの対数のばらつき
DUR_MU = float(np.log(DUR_MEAN) - DUR_SIG ** 2 / 2)
DUR_RANGE = (0.1, 3.0)         # 音の長さは0.1〜3秒に収める
P_IMP = 0.10                   # 大事な音（遊ぶ人の操作の音）の割合
P_FAR = 0.40                   # 遠い音の割合
POLICIES = {"drop": "新しい音を鳴らさない", "oldest": "いちばん古い音を止める",
            "shortest": "残りの鳴る時間がいちばん短い音を止める", "prio": "大事な音のときだけ小さい音を止める"}

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_157.md の「共通の場の確かめの値」）
    "scene1_first3_t": [-2.997767, -2.978832, -2.859673], "scene1_first3_dur": [1.094828, 0.44232, 0.352496],
    "scene1_n": 375, "mean_n": 400.3666, "dur_mean": 0.799191, "imp_share": 0.100011, "far_share": 0.400023,
    "vol_mean": 0.500053, "scene1_lost": 34, "loss_pct": 12.8658, "loss_scene_mean_pct": 12.7366,
    "loss_scene_max_pct": 24.9433, "formula_pct": 12.8098,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def loss_formula(k, a):
    """席がないと帰る待ちの式：上限 k 個、同時に鳴る数の平均の見込み a（＝1秒に来る数×長さの平均）で、
    来た音が鳴らずに消える割合。長さの分布の形によらず、平均だけで決まる。"""
    b = 1.0
    for j in range(1, int(k) + 1):
        b = a * b / (j + a * b)
    return b


def make_field(seed=FIELD_SEED, N=N_SCENES, rate=RATE, T=T_SCENE, warm=WARM, mmax=M_MAX):
    """場面を N 個作る。乱数を引く順番（この順、全部 N×mmax 個ずつ引く）：
    ① 間隔のもと：平均1の指数分布（standard_exponential）。時刻＝累積和÷rate−warm（同じ種なら rate を変えても同じ乱数を縮めるだけ。
       rate に長さ N の配列を渡すと場面ごとに速さを変えられる）
    ② 長さのもと z：標準正規。長さ＝exp(DUR_MU＋0.5×z) を0.1〜3秒に収める
    ③ 大事な音：一様0〜1 が P_IMP 未満
    ④ 遠い音：一様0〜1 が P_FAR 未満
    ⑤ 音の大きさの値：一様0〜1（デシベルではない、くらべるための値）
    返り値 dict：t（N×m、来た時刻。T 以上は inf）、dur、imp、far、vol、rate、T。m は T までに来る音のいちばん多い場面の数"""
    rng = np.random.default_rng(seed)
    g = rng.standard_exponential((N, mmax))
    r = np.asarray(rate, dtype=float).reshape(-1, 1) if np.ndim(rate) else float(rate)
    t = np.cumsum(g, axis=1) / r - warm
    del g
    if not (t[:, -1] >= T).all():
        raise ValueError("mmax が足りない")
    m = int((t < T).sum(1).max())
    t = t[:, :m].copy()
    t[t >= T] = np.inf
    z = rng.standard_normal((N, mmax))[:, :m].copy()
    dur = np.clip(np.exp(DUR_MU + DUR_SIG * z), *DUR_RANGE)
    del z
    imp = rng.random((N, mmax))[:, :m] < P_IMP
    far = rng.random((N, mmax))[:, :m] < P_FAR
    vol = rng.random((N, mmax))[:, :m].copy()
    return {"t": t, "dur": dur, "imp": imp.copy(), "far": far.copy(), "vol": vol, "rate": rate, "T": T}


def compact(t, *arrs):
    """来る音を間引いたあと（t を inf にした所を除いて）左へ詰める。返り値は (t, *arrs) を詰めたもの"""
    order = np.argsort(t, axis=1, kind="stable")
    out = [np.take_along_axis(t, order, 1)]
    out += [np.take_along_axis(a, order, 1) for a in arrs]
    m = int(np.isfinite(out[0]).sum(1).max())
    return [o[:, :m] for o in out]


def simulate(t, dur, limit=LIMIT, policy="drop", wait=0.0, imp=None, vol=None, w=None, T=T_SCENE):
    """同時に鳴らせる数の上限 limit の中で鳴らす。t は場面ごとに来た順（同じ時刻は列の順）、inf は来ない。
    policy：
      "drop"     上限に届いていたら新しい音を鳴らさない（wait>0 なら、空くまで wait 秒まで待たせ、待てたら遅れて全部の長さを鳴らす。
                 待つ音は来た順に、いちばん早く空く所に入る）
      "oldest"   上限に届いていたら、鳴り始めがいちばん古い音を止めて新しい音を鳴らす
      "shortest" 上限に届いていたら、残りの鳴る時間がいちばん短い音を止めて新しい音を鳴らす
      "prio"     上限に届いていたら、新しい音が大事な音のときだけ、鳴っている大事でない音のうち大きさの値がいちばん小さい音を止める。
                 大事でない音は鳴らさない（鳴っている音が全部大事な音なら大事な音も鳴らさない）
    同じ時刻に鳴り終わる音と来る音は、鳴り終わりを先にする（終わり≦来た時刻なら空き）。
    数えるのは 0≦来た時刻＜T の音。止めた音は、止めた時刻（＝新しい音の来た時刻）が 0〜T のものを数える。
    返り値 dict（場面ごとの配列）：n・n_imp（数えた音）、lost・lost_imp（鳴らずに消えた）、cut・cut_imp（途中で止められた）、
      cut_time（止められた音の残りの鳴る時間の合計、秒）、delayed・delay_sum（待って遅れて鳴った数と遅れの合計）、
      n_w・lost_w（w を渡したときの重み付きの数。まとめた音を何個分と数える場面7 用。w なしなら1個ずつ）"""
    N, M = t.shape
    ar = np.arange(N)
    end = np.full((N, limit), -np.inf)
    start = np.full((N, limit), -np.inf)
    s_imp = np.zeros((N, limit), dtype=bool)
    s_vol = np.zeros((N, limit))
    if imp is None:
        imp = np.zeros((N, M), dtype=bool)
    if vol is None:
        vol = np.zeros((N, M))
    if w is None:
        w = np.ones((N, M))
    z = np.zeros(N)
    out = {k: z.copy() for k in ("n", "n_imp", "lost", "lost_imp", "cut", "cut_imp", "cut_time", "delayed", "delay_sum", "n_w", "lost_w")}
    for i in range(M):
        ti = t[:, i]
        live = np.isfinite(ti)
        if not live.any():
            break
        cnt = live & (ti >= 0)
        di, ii, vi = dur[:, i], imp[:, i], vol[:, i]
        j = end.argmin(1)
        mn = end[ar, j]
        free = mn <= ti
        if policy == "drop":
            st = np.maximum(ti, mn)
            ok = live & ((st - ti) <= wait + 1e-12) if wait > 0 else live & free
            slot = j
            victim = np.zeros(N, dtype=bool)
            dl = ok & ~free
            out["delayed"] += dl & cnt
            out["delay_sum"] += np.where(dl & cnt, st - ti, 0.0)
        else:
            st = ti.copy()
            if policy == "oldest":
                vj = start.argmin(1)
                ok = live.copy()
            elif policy == "shortest":
                vj = j
                ok = live.copy()
            elif policy == "prio":
                score = np.where(s_imp, np.inf, s_vol)
                vj = score.argmin(1)
                has = np.isfinite(score[ar, vj])
                ok = live & (free | (ii & has))
            else:
                raise ValueError(policy)
            slot = np.where(free, j, vj)
            victim = ok & ~free
            out["cut"] += victim & cnt
            out["cut_imp"] += victim & cnt & s_imp[ar, slot]
            out["cut_time"] += np.where(victim & cnt, end[ar, slot] - ti, 0.0)
        lost = live & ~ok
        out["n"] += cnt
        out["n_imp"] += cnt & ii
        out["lost"] += lost & cnt
        out["lost_imp"] += lost & cnt & ii
        out["n_w"] += np.where(cnt, w[:, i], 0.0)
        out["lost_w"] += np.where(lost & cnt, w[:, i], 0.0)
        r = np.nonzero(ok)[0]
        c = slot[r]
        end[r, c] = st[r] + di[r]
        start[r, c] = st[r]
        s_imp[r, c] = ii[r]
        s_vol[r, c] = vi[r]
    return out


def loss_pct(o, key="lost", den="n"):
    """全場面を合わせた割合（%）：合計÷合計×100"""
    return o[key].sum() / o[den].sum() * 100


def scene_pct(o, key="lost", den="n"):
    """場面ごとの割合（%）。数えた音が0の場面は nan"""
    with np.errstate(invalid="ignore", divide="ignore"):
        return o[key] / o[den] * 100


def cluster_field(seed, N=N_SCENES, rate=RATE, size=5, spread=0.2, T=T_SCENE, warm=WARM):
    """かたまって来る音（場面10）：かたまりの中心が 1秒に rate/size でたらめに来て、1つのかたまりに size 個の音が、
    中心から 0〜spread 秒（一様）の間に来る。1秒あたりの音の数の平均は rate のまま。
    乱数の順番：① 中心の間隔（平均1の指数分布、N×mc）② かたまりの中のずれ（一様、N×mc×size）③ 長さのもと z（N×mc×size）"""
    rng = np.random.default_rng(seed)
    cr = rate / size
    mc = int(np.ceil(cr * (T + warm) + 8 * np.sqrt(cr * (T + warm)) + 10))
    c = np.cumsum(rng.standard_exponential((N, mc)), axis=1) / cr - warm
    off = rng.random((N, mc, size)) * spread
    z = rng.standard_normal((N, mc, size))
    t = (c[:, :, None] + off).reshape(N, -1)
    dur = np.clip(np.exp(DUR_MU + DUR_SIG * z), *DUR_RANGE).reshape(N, -1)
    t[t >= T] = np.inf
    t, dur = compact(t, dur)
    return {"t": t, "dur": dur, "rate": rate, "T": T}


def burst_field(seed, N=N_SCENES, single_rate=30.0, burst_rate=1.0, size=10, T=T_SCENE, warm=WARM):
    """同じ音が同じ瞬間に size 個来る（場面7）：ひとつずつの音が 1秒に single_rate、size 個まとめて来る出来事が 1秒に burst_rate。
    まとめて来る size 個は同じ時刻・同じ長さ（同じ音）。1秒あたりの音の数の平均は single_rate＋burst_rate×size。
    乱数の順番：① ひとつずつの音の間隔（平均1の指数分布、N×m1）② その長さのもと z（N×m1）
    ③ まとめて来る出来事の間隔（N×m2）④ その長さのもと z（N×m2）
    返り値：t・dur（まとめない、size 個に分けて並べた音）、gid（同じ出来事の番号。ひとつずつの音は −1）、
    tm・durm（同じ音を1つにまとめた音）、wm（まとめた音が何個分か）"""
    rng = np.random.default_rng(seed)
    L = T + warm

    def draw(r):
        m = int(np.ceil(r * L + 8 * np.sqrt(r * L) + 10))
        tt = np.cumsum(rng.standard_exponential((N, m)), axis=1) / r - warm
        zz = rng.standard_normal((N, m))
        dd = np.clip(np.exp(DUR_MU + DUR_SIG * zz), *DUR_RANGE)
        tt[tt >= T] = np.inf
        return tt, dd
    t1, d1 = draw(single_rate)
    t2, d2 = draw(burst_rate)
    g2 = np.broadcast_to(np.arange(t2.shape[1]), t2.shape)
    w1 = np.ones_like(t1)
    tm, durm, wm = compact(np.concatenate([t1, t2], 1), np.concatenate([d1, d2], 1),
                           np.concatenate([w1, np.full_like(t2, size)], 1))
    tb = np.repeat(t2, size, axis=1)
    db = np.repeat(d2, size, axis=1)
    gb = np.repeat(g2, size, axis=1)
    t, dur, gid = compact(np.concatenate([t1, tb], 1), np.concatenate([d1, db], 1),
                          np.concatenate([np.full(t1.shape, -1), gb], 1))
    return {"t": t, "dur": dur, "gid": gid, "tm": tm, "durm": durm, "wm": wm, "T": T}


def field_check(field=None):
    """共通の場の確かめの値（1秒に40・上限32・新しい音を鳴らさない・10,000場面）"""
    F = make_field() if field is None else field
    cnt = np.isfinite(F["t"]) & (F["t"] >= 0)
    o = simulate(F["t"], F["dur"], LIMIT, "drop")
    sp = scene_pct(o)
    got = {
        "scene1_first3_t": [round_half_up(x, 6) for x in F["t"][0, :3]],
        "scene1_first3_dur": [round_half_up(x, 6) for x in F["dur"][0, :3]],
        "scene1_n": int(o["n"][0]),
        "mean_n": round_half_up(o["n"].mean(), 4),
        "dur_mean": round_half_up(F["dur"][cnt].mean(), 6),
        "imp_share": round_half_up(F["imp"][cnt].mean(), 6),
        "far_share": round_half_up(F["far"][cnt].mean(), 6),
        "vol_mean": round_half_up(F["vol"][cnt].mean(), 6),
        "scene1_lost": int(o["lost"][0]),
        "loss_pct": round_half_up(loss_pct(o), 4),
        "loss_scene_mean_pct": round_half_up(np.nanmean(sp), 4),
        "loss_scene_max_pct": round_half_up(np.nanmax(sp), 4),
        "formula_pct": round_half_up(loss_formula(LIMIT, RATE * F["dur"][cnt].mean()) * 100, 4),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
