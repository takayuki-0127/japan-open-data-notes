"""共通：フォント・保存先・企画125の共通の場（場の種2289）"""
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


# ---------------- 企画125 共通の場 ----------------
FIELD_SEED = 2289
SEASONS = 1000                 # 1,000シーズン
CHUNK = 100                    # 100シーズンずつまとめて作る（乱数はシーズンごとに引くので、まとめ方で値は変わらない）
N_TEAMS = 10
N_SCENES = 120                 # 1試合の判定の場面
ERR_K = 0.16                   # 審判の誤り：u_err < 0.16×c³（c は際どさ、平均4%）
BELIEF_B0, BELIEF_SD = -2.5, 1.2   # 誤りと思う確からしさ q：logit q = −2.5 + a_チーム×W + 1.2z
REV_K = 0.3                    # 見直す人の読み違い：0.3×c×(1−v)
LATE_T = 0.75                  # 終盤：試合の時間の75%以後
HOME_ADV = 0.05
# 得点の重さ w：u_w で決める（終盤で重い）
W_EARLY = (0.10, 0.03, 0.01)   # t<0.75：w=1,2,3 の割合（残りは0）
W_LATE = (0.15, 0.07, 0.03)    # t≥0.75
STRENGTH = np.round(-0.36 + 0.08 * np.arange(N_TEAMS), 2)          # チーム0〜9の強さ
SKILL = np.round(3.0 + 2.0 * ((3 * np.arange(N_TEAMS)) % 10) / 9, 6)  # チーム0〜9の見る目 a
HOME = np.array([h for h in range(N_TEAMS) for a in range(N_TEAMS) if h != a])   # 90試合：(0,1),(0,2),…,(9,8)
AWAY = np.array([a for h in range(N_TEAMS) for a in range(N_TEAMS) if h != a])
N_GAMES = len(HOME)            # 90

FIELD_EXPECTED = {             # KBRIEF_125.md の「共通の場の確かめの値」（field_check の返り値と同じ形）
    "s1g1_first3_t": [0.00903, 0.025446, 0.026899], "s1g1_first3_c": [0.468984, 0.790232, 0.695561],
    "s1g1_first3_q": [0.097585, 0.051897, 0.650184], "s1_err": 452, "s1_chal": 327, "s1_over": 186, "s1_w": 2656,
    "mean_err": 4.7987, "mean_chal": 3.5527, "mean_over": 2.1355, "mean_fixed": 2.0467, "mean_bad": 0.0888,
    "mean_chal_wrong": 2.3267, "over_rate": 0.601091, "mean_w": 28.4996, "home_win": 0.5096, "draw": 0.045667,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def weight_from_u(u, late):
    """得点の重さ w（0〜3）：u が小さい順に w=1, 2, 3 の割合を当てる"""
    w = np.zeros(u.shape, dtype=np.int64)
    for early_ps, mask in ((W_EARLY, ~late), (W_LATE, late)):
        c1, c2, c3 = np.cumsum(early_ps)
        w = np.where(mask & (u < c1), 1, w)
        w = np.where(mask & (u >= c1) & (u < c2), 2, w)
        w = np.where(mask & (u >= c2) & (u < c3), 3, w)
    return w


def make_season(rng):
    """1シーズン（90試合×120場面）の乱数を、この順で引く：
    t（時刻0〜1、場面ごとに一様を引いて試合ごとに小さい順に並べる）、c（際どさ）、u_err、u_side、u_w、z、v（映像の見え方）、u_rev（3人分）"""
    sh = (N_GAMES, N_SCENES)
    t = np.sort(rng.random(sh), axis=1)
    c = rng.random(sh)
    u_err = rng.random(sh)
    u_side = rng.random(sh)
    u_w = rng.random(sh)
    z = rng.standard_normal(sh)
    v = rng.random(sh)
    u_rev = rng.random(sh + (3,))
    return dict(t=t, c=c, u_err=u_err, u_side=u_side, u_w=u_w, z=z, v=v, u_rev=u_rev)


def build(raw, n_seasons):
    """引いた乱数から場の量を作る（形は (シーズン数×90, 120)。行はシーズン1の試合1〜90、シーズン2の…の順）"""
    g = np.tile(np.arange(N_GAMES), n_seasons)
    home, away = HOME[g], AWAY[g]
    t, c = raw["t"], raw["c"]
    wrong = raw["u_err"] < ERR_K * c ** 3                       # 審判の誤り
    p_home = 1.0 / (1.0 + np.exp(-(STRENGTH[home] - STRENGTH[away] + HOME_ADV)))
    true_home = raw["u_side"] < p_home[:, None]                 # 本当の判定がホーム側に有利か
    call_home = true_home ^ wrong                               # 審判の判定（誤りなら逆）
    late = t >= LATE_T
    w = weight_from_u(raw["u_w"], late)
    against = np.where(call_home, away[:, None], home[:, None]) # 判定で不利になったチーム（見直しを求められる側）
    q = 1.0 / (1.0 + np.exp(-(BELIEF_B0 + SKILL[against] * wrong + BELIEF_SD * raw["z"])))
    rev_err = raw["u_rev"] < (REV_K * c * (1.0 - raw["v"]))[..., None]   # 見直す人ごとの読み違い
    season = np.repeat(np.arange(n_seasons), N_GAMES)
    return dict(season=season, game=g, home=home, away=away, t=t, c=c, v=raw["v"], wrong=wrong,
                true_home=true_home, call_home=call_home, late=late, w=w, against=against,
                against_is_home=~call_home, q=q, rev_err=rev_err)


def iter_field(seed=FIELD_SEED, seasons=SEASONS, chunk=CHUNK):
    """場：100シーズンずつ build の結果を返す（場の種2289。シーズン1から順に make_season で引く）"""
    rng = np.random.default_rng(seed)
    for s0 in range(0, seasons, chunk):
        n = min(chunk, seasons - s0)
        raws = [make_season(rng) for _ in range(n)]
        raw = {k: np.concatenate([r[k] for r in raws], axis=0) for k in raws[0]}
        F = build(raw, n)
        F["season"] = F["season"] + s0
        yield F


def review(F, limit=2, threshold=0.5, keep_on_success=False, reserve_late=0, late_t=LATE_T,
           clear_rule=False, clear_v=0.5, n_rev=1, use=None):
    """見直しの決まり（既定：1試合1チーム2回まで、q≥0.5 なら求める、当たっても回数は減る、見直す人1人）。
    場面を時刻の順に1つずつ進める。判定で不利になったチームが、残りの回数があり q≥threshold なら求める。
    reserve_late＞0：t＜late_t の間は、残りが reserve_late より多いときだけ求める（終盤に残す）。
    見直す人：n_rev 人がそれぞれ本当の判定を読み（rev_err なら逆に読む）、「誤り」と読んだ人が多ければ覆す。
    clear_rule：さらに v≥clear_v（映像がはっきり）のときだけ覆す。
    keep_on_success：覆ったら回数を減らさない。use：求めるかどうかを場面ごとに外から与える（bool 配列、q の決まりの代わり）
    返り値：chal（求めた）、over（覆った）、left_home・left_away（試合の終わりの残りの回数）"""
    G, S = F["q"].shape
    if np.ndim(limit) == 0:
        lim_h = np.full(G, limit); lim_a = np.full(G, limit)
    else:
        lim_h, lim_a = limit
    left_h = lim_h.astype(np.int64).copy(); left_a = lim_a.astype(np.int64).copy()
    chal = np.zeros((G, S), bool); over = np.zeros((G, S), bool)
    # 見直す人が「誤り」と読むか：本当に誤り XOR 読み違い
    says_wrong = F["wrong"][..., None] ^ F["rev_err"][..., :n_rev]
    verdict = says_wrong.sum(axis=2) * 2 > n_rev
    if clear_rule:
        verdict = verdict & (F["v"] >= clear_v)
    want_all = (F["q"] >= threshold) if use is None else use
    for j in range(S):
        ah = F["against_is_home"][:, j]
        left = np.where(ah, left_h, left_a)
        need = np.where(F["t"][:, j] < late_t, reserve_late, 0)
        ch = want_all[:, j] & (left > need)
        ov = ch & verdict[:, j]
        chal[:, j] = ch; over[:, j] = ov
        spend = ch & ~(ov & keep_on_success)
        left_h = left_h - (spend & ah); left_a = left_a - (spend & ~ah)
    return dict(chal=chal, over=over, left_home=left_h, left_away=left_a)


def scores(F, over=None):
    """得点：最後の判定が有利になった側に w を足す。over を与えると覆った判定を逆にする。
    返り値：(ホームの得点, アウェーの得点)（試合ごと）"""
    fav_home = F["call_home"] if over is None else (F["call_home"] ^ over)
    return (F["w"] * fav_home).sum(axis=1), (F["w"] * ~fav_home).sum(axis=1)


def season_points(F, sh, sa):
    """勝ち点（勝ち3・引き分け1・負け0）をシーズン×チームの表にする。返り値：勝ち点・得失点差（形 (シーズン数, 10)）"""
    ns = int(F["season"].max() - F["season"].min() + 1); s = F["season"] - F["season"].min()
    pts = np.zeros((ns, N_TEAMS)); gd = np.zeros((ns, N_TEAMS))
    ph = np.where(sh > sa, 3, np.where(sh == sa, 1, 0)); pa = np.where(sa > sh, 3, np.where(sh == sa, 1, 0))
    np.add.at(pts, (s, F["home"]), ph); np.add.at(pts, (s, F["away"]), pa)
    np.add.at(gd, (s, F["home"]), sh - sa); np.add.at(gd, (s, F["away"]), sa - sh)
    return pts, gd


def ranks(pts, gd):
    """順位（1〜10）：勝ち点の多い順、並べば得失点差の多い順、それも並べばチーム番号の小さい順"""
    r = np.zeros(pts.shape, dtype=np.int64)
    for i in range(pts.shape[0]):
        order = np.lexsort((np.arange(N_TEAMS), -gd[i], -pts[i]))
        r[i, order] = np.arange(1, N_TEAMS + 1)
    return r


def field_check(return_raw=False):
    """共通の場の確かめの値を出す（既定の決まり：2回まで・q≥0.5・当たっても減る・1人で見る）"""
    got = {}
    acc = dict(err=0, chal=0, over=0, fixed=0, bad=0, games=0, w=0, home_win=0, draw=0, err_late=0, chal_wrong=0)
    for F in iter_field():
        R = review(F)
        if F["season"][0] == 0:
            got.update(s1g1_first3_t=[round_half_up(x, 6) for x in F["t"][0, :3]],
                       s1g1_first3_c=[round_half_up(x, 6) for x in F["c"][0, :3]],
                       s1g1_first3_q=[round_half_up(x, 6) for x in F["q"][0, :3]],
                       s1_err=int(F["wrong"][:N_GAMES].sum()), s1_chal=int(R["chal"][:N_GAMES].sum()),
                       s1_over=int(R["over"][:N_GAMES].sum()), s1_w=int(F["w"][:N_GAMES].sum()))
        sh, sa = scores(F, R["over"])
        acc["games"] += F["q"].shape[0]
        acc["err"] += int(F["wrong"].sum()); acc["chal"] += int(R["chal"].sum()); acc["over"] += int(R["over"].sum())
        acc["fixed"] += int((R["over"] & F["wrong"]).sum()); acc["bad"] += int((R["over"] & ~F["wrong"]).sum())
        acc["chal_wrong"] += int((R["chal"] & F["wrong"]).sum())
        acc["w"] += int(F["w"].sum()); acc["home_win"] += int((sh > sa).sum()); acc["draw"] += int((sh == sa).sum())
        acc["err_late"] += int((F["wrong"] & F["late"]).sum())
    n = acc["games"]
    raw = dict(mean_err=acc["err"] / n, mean_chal=acc["chal"] / n, mean_over=acc["over"] / n,
               mean_fixed=acc["fixed"] / n, mean_bad=acc["bad"] / n, mean_chal_wrong=acc["chal_wrong"] / n,
               over_rate=acc["over"] / acc["chal"], mean_w=acc["w"] / n,
               home_win=acc["home_win"] / n, draw=acc["draw"] / n)
    for k, v in raw.items():   # 1試合あたりは小数4桁、割合は小数6桁に四捨五入（round half up）
        got[k] = round_half_up(v, 6 if k in ("over_rate", "home_win", "draw") else 4)
    if return_raw:
        return got, raw
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got, raw = field_check(return_raw=True)
    print(json.dumps(got, ensure_ascii=False))
    print(json.dumps({k: repr(v) for k, v in raw.items()}, ensure_ascii=False))
    if FIELD_EXPECTED:
        print("一致" if got == FIELD_EXPECTED else "不一致")
    print(f"{time.time() - t0:.1f}秒")
