"""1421 作成者が置いた架空の動画と、簡単な圧縮の模型"""
import zlib
import numpy as np

B = 8          # かたまりの大きさ（画素）
ALPHA = 0.5    # 細かい波ほど刻みを粗くする度合い
R = 4          # 前のコマの中で似た所を探す広さ（±画素）
_CM = {}
_GRID = {}


def cos_matrix(b=B):
    if b not in _CM:
        k = np.arange(b)
        C = np.sqrt(2 / b) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * b))
        C[0] /= np.sqrt(2)
        _CM[b] = C
    return _CM[b]


def qmatrix(step):
    u = np.arange(B)
    return step * (1 + ALPHA * (u[:, None] + u[None, :]))


# ---------- 架空の場面 ----------
def make_scene(rng, kind, over=None):
    """場面の置き方（背景の細かさ・動くものの数と速さ・画面全体の動き・明るさ）を決める"""
    if kind == "still":      # 止まった説明の画面
        p = dict(detail=4, waves=3, objs=1, speed=0.6, pan=0.0, size=(6, 10), base=225, contrast=1.0, text=True)
    elif kind == "normal":   # ふつうの場面
        p = dict(detail=18, waves=6, objs=2, speed=1.5, pan=0.4, size=(14, 26), base=130, contrast=1.0, text=False)
    elif kind == "busy":     # 動きと細かさの多い場面
        p = dict(detail=32, waves=10, objs=4, speed=3.0, pan=1.6, size=(12, 30), base=128, contrast=1.0, text=False)
    elif kind == "dark":     # 暗い所の場面（1421）
        p = dict(detail=6, waves=6, objs=2, speed=1.5, pan=0.4, size=(14, 26), base=40, contrast=0.3, text=False)
    else:
        raise ValueError(kind)
    p["kind"] = kind
    p.update(over or {})
    p["wv"] = [(rng.uniform(0, 2 * np.pi), rng.uniform(0.02, 0.45), rng.uniform(0, 2 * np.pi), rng.uniform(0.4, 1.0))
               for _ in range(p["waves"])]
    p["grad"] = (rng.uniform(0, 2 * np.pi), rng.uniform(15, 40))
    p["obj"] = [dict(x=rng.uniform(0, 1), y=rng.uniform(0, 1), vx=rng.normal(0, 1), vy=rng.normal(0, 1),
                     w=rng.uniform(*p["size"]), h=rng.uniform(*p["size"]), v=rng.uniform(-90, 90),
                     tex=rng.uniform(0, 2 * np.pi), round=rng.random() < 0.5) for _ in range(p["objs"])]
    for o in p["obj"]:
        n = np.hypot(o["vx"], o["vy"]) + 1e-9
        o["vx"] = np.round(o["vx"] / n * p["speed"] * 2) / 2   # 半画素の倍数にそろえる
        o["vy"] = np.round(o["vy"] / n * p["speed"] * 2) / 2
    if p["text"]:
        p["lines"] = [(rng.uniform(0.1, 0.9), rng.uniform(0.3, 0.8), rng.uniform(0.05, 0.15)) for _ in range(7)]
    p["pan_dir"] = rng.uniform(0, 2 * np.pi)
    return p


def render(p, t, n=64):
    """t コマ目の場面を n×n 画素で描く（座標は64画素の単位。n=128 なら同じ場面を2倍の細かさで描く）"""
    c = (np.arange(n) + 0.5) / n * 64.0
    y, x = np.meshgrid(c, c, indexing="ij")
    ox = np.round(p["pan"] * np.cos(p["pan_dir"]) * 2) / 2 * t   # 画面全体の動きも半画素の倍数
    oy = np.round(p["pan"] * np.sin(p["pan_dir"]) * 2) / 2 * t
    X, Y = x + ox, y + oy
    th, g = p["grad"]
    img = p["base"] + g * p["contrast"] * ((np.cos(th) * X + np.sin(th) * Y) / 64 - 0.5)
    tex = np.zeros_like(X)
    for (a, f, ph, amp) in p["wv"]:
        tex += amp * np.sin(f * (np.cos(a) * X + np.sin(a) * Y) + ph)
    img = img + p["detail"] * tex / np.sqrt(len(p["wv"]))
    if p["text"]:
        for (lx, ly, ll) in p["lines"]:
            for k in range(3):
                yy = ly * 64 + k * 4
                m = (np.abs(y - yy) < 1.0) & (x > lx * 64 - ll * 64) & (x < lx * 64 + ll * 64)
                stripe = (np.floor(x / 2.0) % 2 == 0)
                img = np.where(m & stripe, 60, img)
    for o in p["obj"]:
        cx = (o["x"] * 64 + o["vx"] * t) % 80 - 8
        cy = (o["y"] * 64 + o["vy"] * t) % 80 - 8
        if o["round"]:
            m = ((x - cx) / (o["w"] / 2)) ** 2 + ((y - cy) / (o["h"] / 2)) ** 2 < 1
        else:
            m = (np.abs(x - cx) < o["w"] / 2) & (np.abs(y - cy) < o["h"] / 2)
        otex = 12 * np.sin(0.7 * (x - cx) + o["tex"]) * np.cos(0.5 * (y - cy))
        img = np.where(m, p["base"] + o["v"] * p["contrast"] + otex * p["contrast"], img)
    return img


def make_video(rng, kind, T, n=64, grain=1.0, cuts=None, scene=None, over=None):
    """T コマの動画（0〜255の整数）。grain はコマごとに変わる粒の標準偏差。cuts は場面が切りかわるコマの間隔（整数）か位置の並び"""
    scenes = [scene or make_scene(rng, kind, over)]
    frames = np.empty((T, n, n), dtype=np.uint8)
    t0, si = 0, 0
    for t in range(T):
        if cuts and t > 0 and ((t % cuts == 0) if isinstance(cuts, int) else (t in cuts)):
            scenes.append(make_scene(rng, kind, over)); si += 1; t0 = t
        img = render(scenes[si], t - t0, n)
        if grain > 0:
            img = img + rng.normal(0, grain, img.shape)
        frames[t] = np.clip(np.round(img), 0, 255)
    return frames, scenes


# ---------- 圧縮の模型 ----------
def _pad(f, H):
    """縦横を B の倍数にそろえる（端の値をのばす）"""
    h, w = f.shape[-2:]
    ph, pw = (-h) % B, (-w) % B
    if ph or pw:
        f = np.pad(f, [(0, 0)] * (f.ndim - 2) + [(0, ph), (0, pw)], mode="edge")
    return f


def _dct_blocks(a):
    C = cos_matrix()
    H, W = a.shape
    blk = a.reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3)
    return C @ blk @ C.T


def _idct_blocks(c, H, W):
    C = cos_matrix()
    blk = C.T @ c @ C
    return blk.transpose(0, 2, 1, 3).reshape(H, W)


CAND = [(0, 0)] + [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1) if (dy, dx) != (0, 0)]
HALF = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _block_sad(a, b):
    H, W = a.shape
    return np.abs(a - b).reshape(H // B, B, W // B, B).sum(axis=(1, 3))


def motion_vectors(frames):
    """元のコマどうしで、かたまりごとに前のコマの似た所を探す：±R 画素を1画素きざみで探し、
    いちばん似た所のまわりを半画素きざみで探し直す（向きは半画素単位で持つ）"""
    f = _pad(frames.astype(float), 0)
    T, H, W = f.shape
    mvs = np.zeros((T, H // B, W // B, 2), dtype=np.int8)
    cv = np.array(CAND, dtype=int) * 2
    for t in range(1, T):
        prev, cur = f[t - 1], f[t]
        ref = np.pad(prev, R + 1, mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(ref[1:-1, 1:-1], (H, W))  # (2R+1, 2R+1, H, W)
        allsad = np.abs(win - cur).reshape(2 * R + 1, 2 * R + 1, H // B, B, W // B, B).sum(axis=(3, 5))
        sads = np.stack([allsad[dy + R, dx + R] for (dy, dx) in CAND])
        bi = np.argmin(sads, axis=0)
        best = cv[bi]                      # (nb, nb, 2) 半画素単位
        bsad = np.take_along_axis(sads, bi[None], 0)[0]
        for (ey, ex) in HALF:
            m = best + np.array([ey, ex])
            m = np.clip(m, -2 * R, 2 * R)
            sd = _block_sad(cur, predict(prev, m))
            better = sd < bsad
            best = np.where(better[..., None], m, best)
            bsad = np.where(better, sd, bsad)
        mvs[t] = best
    return mvs


def predict(rec_prev, mv):
    """かたまりごとに、探した向き（半画素単位）だけずらした前のコマを並べる（半画素は隣との平均）"""
    H, W = rec_prev.shape
    P = R + 1
    ref = np.pad(rec_prev, P, mode="edge")
    hy = np.repeat(np.repeat(mv[..., 0].astype(int), B, 0), B, 1)
    hx = np.repeat(np.repeat(mv[..., 1].astype(int), B, 0), B, 1)
    key = (H, W)
    if key not in _GRID:
        _GRID[key] = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    yy, xx = _GRID[key]
    y0, x0 = yy + P + np.floor_divide(hy, 2), xx + P + np.floor_divide(hx, 2)
    fy, fx = np.mod(hy, 2), np.mod(hx, 2)
    return (ref[y0, x0] + ref[y0 + fy, x0] + ref[y0, x0 + fx] + ref[y0 + fy, x0 + fx]) / 4


def encode(frames, step, gop, mvs=None, keyframes=None):
    """全体を持つコマ（gop コマごと、または keyframes の位置）と、前のコマとの差だけを持つコマで縮める。
    返り値：コマごとの大きさ（バイト）・コマの種類（1＝全体を持つ）・元に戻した動画"""
    f = _pad(frames.astype(float), 0)
    T, H, W = f.shape
    if mvs is None:
        mvs = motion_vectors(frames)
    Qm = qmatrix(step)
    sizes, kinds = np.zeros(T, dtype=np.int64), np.zeros(T, dtype=np.int8)
    rec = np.empty_like(f)
    for t in range(T):
        key = (t % gop == 0) if keyframes is None else (t in keyframes)
        if t == 0:
            key = True
        if key:
            c = _dct_blocks(f[t] - 128)
            q = quant(c, Qm, DZ["key"])
            r = _idct_blocks(q * Qm, H, W) + 128
            payload = q.reshape(-1, B * B).T.copy().tobytes()
        else:
            pred = predict(rec[t - 1], mvs[t])
            c = _dct_blocks(f[t] - pred)
            q = quant(c, Qm, DZ["diff"])
            r = pred + _idct_blocks(q * Qm, H, W)
            payload = mvs[t].tobytes() + q.reshape(-1, B * B).T.copy().tobytes()
        rec[t] = np.clip(np.round(r), 0, 255)
        sizes[t] = len(zlib.compress(payload, 9))
        kinds[t] = 1 if key else 0
    h, w = frames.shape[1:]
    return sizes, kinds, rec[:, :h, :w].astype(np.uint8)


DZ = {"key": 1 / 3, "diff": 1 / 6}  # 丸めの寄せ：|値|÷刻み に足してから切り捨てる量（0.5 ならふつうの四捨五入）


def quant(c, Qm, off):
    return (np.sign(c) * np.floor(np.abs(c) / Qm + off)).astype(np.int16)


def rms(a, b):
    return float(np.sqrt(np.mean((a.astype(float) - b.astype(float)) ** 2)))
