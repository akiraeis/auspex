"""
bake_atlas.py = turn each bird's three identity traits into a unique voronoi pattern, packed into one texture atlas

export_web.py calls bake_atlas(identity) and embeds the returned atlas as base64, so this module knows nothing, it just hands back (atlas_uint8, cols, tile)
"""

import os

import numpy as np
from scipy.spatial import cKDTree
from sim.config import INDIVIDUAL_TRAITS

PARAM_MAP = {
    'coherence':   ('energy_drain_rate',    True),
    'contraction': ('arousal_excitability', True),
    'clustering':  ('valence_disposition',  False),
}

# knobs for the mapping from traits -> visuals
KNOB_RANGES = {
    'coherence':   (0.00, 1.00),
    'contraction': (0.00, 0.10),
    'clustering':  (0.00, 0.90),
}

N_POINTS = 620
EXTRA_CLUMP = 0.7
BASE_SEED = 1234
RELAX_LEVEL = 0.25

# convert one bird's abstract behavioral traits (0-1) into the parameters used to generate its feather markings
def _traits_to_knobs(identity, i):
    knobs = {}
    for knob, (trait_key, invert) in PARAM_MAP.items():
        # NOTE: identity is already normalized 0 to 1, so it should not be normalized again by the raw trait bounds
        t = float(np.clip(identity[trait_key][i], 0.0, 1.0))
        if invert:
            t = 1.0 - t
        lo, hi = KNOB_RANGES[knob]
        knobs[knob] = lo + t * (hi - lo)
    return knobs

# generates a seamless noise field used as a density map for Voronoi points
# periodic = left/right and top/bottom edges wrap, which prevents visible seams when textures tile
def _periodic_density(size, rng, res=5):
    ang = rng.uniform(0, 2 * np.pi, (res, res))
    gx = np.cos(ang); gy = np.sin(ang)

    lin = (np.arange(size) + 0.5) * res / size
    cell = np.floor(lin).astype(int)
    frac = lin - cell
    i0 = cell % res; i1 = (cell + 1) % res

    IX0 = i0[None, :]; IX1 = i1[None, :]; XF = frac[None, :]
    IY0 = i0[:, None]; IY1 = i1[:, None]; YF = frac[:, None]

    n00 = gx[IY0, IX0] * XF       + gy[IY0, IX0] * YF
    n10 = gx[IY0, IX1] * (XF - 1) + gy[IY0, IX1] * YF
    n01 = gx[IY1, IX0] * XF       + gy[IY1, IX0] * (YF - 1)
    n11 = gx[IY1, IX1] * (XF - 1) + gy[IY1, IX1] * (YF - 1)

    u = XF * XF * XF * (XF * (XF * 6 - 15) + 10)
    v = YF * YF * YF * (YF * (YF * 6 - 15) + 10)
    nx0 = n00 + u * (n10 - n00)
    nx1 = n01 + u * (n11 - n01)
    d = nx0 + v * (nx1 - nx0)

    d -= d.min(); d /= (d.max() + 1e-9)
    return d

# generate Voronoi seed points
#
# steps:
# 1. create points randomly, optionally biased toward dense regions
# 2. relax them using Lloyd iterations to make cells cleaner
# 3. add extra points in clusters to exaggerate clustering
# 4. remove near-duplicates caused by clustering
def _make_points(relax, clustering, size, rng):
    n = N_POINTS

    if clustering > 0.0:
        dens = _periodic_density(size, rng)
        floor = 0.12 * (1.0 - clustering) + 0.02 * clustering
        w = (1.0 - clustering) + clustering * (floor + (1.0 - floor) * dens ** (1.0 + 5.0 * clustering))
    else:
        w = np.ones((size, size))
    wflat = w.ravel() / w.sum() # convert the density image into probabilities i.e. high-density pixels are more likely to receive Voronoi seeds

    idx = rng.choice(size * size, size=n, replace=False, p=wflat)
    yy, xx = np.unravel_index(idx, (size, size))
    pts = np.stack([xx, yy], axis=1).astype(np.float64) + 0.5

    # Lloyd relaxation moves each seed toward the weighted centroid of its Voronoi region, producing more evenly shaped cells
    iters = int(round(relax * 4))
    if iters > 0:
        G = int(np.clip(np.sqrt(n) * 3.6, 56, 128)) # resolution of the sampling grid used for Lloyd relaxation, scales with sqrt(number of cells) so each Voronoi region gets roughly the same number of samples (~13) regardless of n
        ax = (np.arange(G) + 0.5) * size / G
        ggx, ggy = np.meshgrid(ax, ax)
        gp = np.stack([ggx.ravel(), ggy.ravel()], axis=1)
        gwi = np.clip(gp[:, 1].astype(int), 0, size - 1)
        gwj = np.clip(gp[:, 0].astype(int), 0, size - 1)
        gw = w[gwi, gwj]
        tp = 2.0 * np.pi
        sx0, cx0 = np.sin(gp[:, 0] / size * tp), np.cos(gp[:, 0] / size * tp)
        sy0, cy0 = np.sin(gp[:, 1] / size * tp), np.cos(gp[:, 1] / size * tp)
        for _ in range(iters):
            tree = cKDTree(pts, boxsize=size)
            _, nn = tree.query(gp, workers=-1)
            m = len(pts)
            sx = np.bincount(nn, gw * sx0, m); cx = np.bincount(nn, gw * cx0, m)
            sy = np.bincount(nn, gw * sy0, m); cy = np.bincount(nn, gw * cy0, m)
            cnt = np.bincount(nn, minlength=m)
            nx = np.mod(np.arctan2(sx, cx) / tp * size, size)
            ny = np.mod(np.arctan2(sy, cy) / tp * size, size)
            has = cnt > 0
            pts[has, 0] = np.minimum(nx[has], size - 1e-4)
            pts[has, 1] = np.minimum(ny[has], size - 1e-4)

    if clustering > 0.0:
        n_extra = int(round(N_POINTS * EXTRA_CLUMP * clustering))
        if n_extra > 0:
            sharp = (dens ** 3).ravel()
            sharp = sharp / (sharp.sum() + 1e-12)
            eidx = rng.choice(size * size, size=n_extra, replace=False, p=sharp)
            eyy, exx = np.unravel_index(eidx, (size, size))
            epts = np.stack([exx, eyy], axis=1).astype(np.float64) + 0.5
            pts = np.concatenate([pts, epts], axis=0)

    tree = cKDTree(pts, boxsize=size)
    keep = np.ones(len(pts), bool)
    dedup_r = 0.15 * size / np.sqrt(max(len(pts), 1))   # ~15% of mean spacing, density-relative
    for a, b in tree.query_pairs(dedup_r):
        if keep[a]:
            keep[b] = False
    pts = pts[keep]
    return np.clip(np.mod(pts, size), 0.0, size - 1e-4), len(pts)

# generate one bird's grayscale marking texture
#
# output:
#   white pixels = outside feather markings
#   darker pixels = inside Voronoi cells
#
# three inputs control:
#   coherence -> smoothness/randomness of tones
#   contraction -> how much cells shrink away from edges
#   clustering -> spatial grouping of cells
def bake_tile(coherence, contraction, clustering, size=256, seed=0, query_workers=-1):
    """
    Generate one bird's grayscale Voronoi marking texture from three visual parameters

    Args:
        coherence: float, controls spatial smoothness of cell tones
        contraction: float, controls inward contraction of Voronoi cells
        clustering: float, controls spatial grouping of Voronoi cells
        size: int, output texture width and height in pixels
        seed: int, random seed for reproducible generation
        query_workers: int, number of workers used by nearest-neighbor queries

    Returns:
        np.ndarray: uint8 grayscale texture of shape (size, size)
    """

    rng = np.random.default_rng(seed)
    pts, n = _make_points(RELAX_LEVEL, clustering, size, rng)

    tree = cKDTree(pts, boxsize=size)
    ys, xs = np.mgrid[0:size, 0:size]
    grid = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64) + 0.5
    
    # calculate the true distance from each pixel to its nearest Voronoi boundary
    # NOTE: this is used to inset cells and avoid the "punched out" holes caused by previous bisector approximations
    #
    # for the nearest seed at offset ri and each neighbor at offset rj, the true perpendicular distance to their (straight) bisector is (|rj|^2-|ri|^2)/(2|rj-ri|)
    # min over neighbors = distance to the cell's nearest edge
    # thresholding THAT offsets every edge inward by a constant width -> a genuine polygon inset with straight sides and clean Y-junctions at vertices
    # k=9 covers all bisectors that matter locally
    K = min(9, len(pts))
    dd, ii = tree.query(grid, k=K, workers=query_workers)
    cell_id = ii[:, 0]
    # float32 for the big (P,K,2) intermediates: should be same result but faster
    p32 = pts.astype(np.float32)
    g32 = grid.astype(np.float32)
    off = p32[ii] - g32[:, None, :] # pixel -> seed offsets, (P, K, 2)
    off -= np.float32(size) * np.round(off / size) # minimum-image wrap (toroidal)
    ri = off[:, 0, :] # nearest seed
    rj = off[:, 1:, :] # the K-1 next seeds
    diff = rj - ri[:, None, :]
    d2i = np.einsum('ij,ij->i', ri, ri)
    d2j = np.einsum('ijk,ijk->ij', rj, rj)
    sep = np.sqrt(np.einsum('ijk,ijk->ij', diff, diff))
    edge_dist = ((d2j - d2i[:, None]) / (2.0 * sep + np.float32(1e-12))).min(axis=1)

    cell_area = np.bincount(cell_id, minlength=n).astype(np.float64)
    cell_radius = np.sqrt(cell_area / np.pi)
    inset = contraction * cell_radius[cell_id]
    inside = edge_dist >= inset

    lo_t, hi_t = 0.05, 0.55
    # lo_t, hi_t = 0.05, 0.90 # wide range: light cells near-bare, dark cells strong -> real contrast per bird
    LO_MIN_COH = 0.20
    LO_MAX_COH = 0.05
    rand_tone = rng.uniform(LO_MIN_COH, hi_t, n)
    cfield = _periodic_density(size, rng, res=5)
    sxi = np.clip(pts[:, 0].astype(int), 0, size - 1)
    syi = np.clip(pts[:, 1].astype(int), 0, size - 1)
    lo_smooth = LO_MIN_COH + coherence * (LO_MAX_COH - LO_MIN_COH)
    smooth_tone = lo_smooth + cfield[syi, sxi] * (hi_t - lo_smooth)
    tone_lut = (1.0 - coherence) * rand_tone + coherence * smooth_tone # blend between independent random cell tones and a smoothly varying field, higher coherence produces more gradual color changes
    tone = tone_lut[cell_id % n]

    img = np.where(inside, tone, 1.0).reshape(size, size)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)

# worker wrapper for parallel atlas baking
#
# kept at module scope so ProcessPoolExecutor can pickle it
# each job independently generates one bird's texture tile
def _bake_job(args):
    i, coh, con, clu, size, seed = args
    return i, bake_tile(coh, con, clu, size=size, seed=seed, query_workers=1)


def _cache_key(identity, size):
    # so we know when the textures have been regenerated vs when we can reuse
    # anything that changes the pixels must be in the key i.e. the trait values themselves, the trait->knob wiring, every tuning constant, and a version tag for code changes
    import hashlib
    h = hashlib.sha1()
    h.update(b'bake_atlas_v8') # bump when bake_tile logic changes
    h.update(repr(sorted(PARAM_MAP.items())).encode())
    h.update(repr(sorted(KNOB_RANGES.items())).encode())
    h.update(repr((N_POINTS, EXTRA_CLUMP, BASE_SEED, RELAX_LEVEL, size)).encode())
    for key in sorted(identity):
        h.update(key.encode())
        h.update(np.asarray(identity[key], np.float64).round(6).tobytes())
    return h.hexdigest()

# generate all bird textures and pack them into one texture atlas
def bake_atlas(identity, size=256, cache_path=None, workers=None, pad=2):
    """
    Generate and pack one Voronoi marking texture per bird into a texture atlas

    Args:
        identity: dict of per-bird normalized identity trait arrays
        size: int, width and height of each texture tile in pixels
        cache_path: str or None, optional path for caching and reusing an identical atlas
        workers: int or None, number of parallel processes used for texture baking
        pad: int, seamless border width added around each tile for texture filtering

    Returns:
        tuple: (atlas_uint8, cols, tile_size, pad), where atlas_uint8 is a uint8 grayscale atlas and the remaining values are integer layout parameters
    """

    # bake every bird into one atlas, identity is the dict export_web already builds
    # returns (atlas_uint8, cols, tile_size, pad)
    #
    # cache_path: optional .npz path
    #   if the file exists and was baked from the exact same identity values + tuning constants, it is returned instantly 
    #   (the common case = re-exporting a run without re-rolling bird identities)
    #   otherwise the atlas is baked and saved there for next time
    # workers: process count for baking (None = all cores)
    # pad: each tile is stored with a pad-pixel border copied from its own opposite edge 
    #   (tiles are toroidal, so the border is seamless)
    #   the viewer samples the inner size x size region with fract() wrapping
    #   the border is what bilinear filtering reads at tile edges, so neighboring birds' tiles never bleed in
    n_birds = len(next(iter(identity.values())))
    key = _cache_key(identity, size) + f'-pad{pad}'

    if cache_path is not None and os.path.exists(cache_path):
        try:
            cached = np.load(cache_path, allow_pickle=False)
            if str(cached['key']) == key:
                return (cached['atlas'], int(cached['cols']),
                        int(cached['size']), int(cached['pad']))
        except Exception:
            pass # unreadable/stale cache -> just rebake

    cols = int(np.ceil(np.sqrt(n_birds)))
    rows = int(np.ceil(n_birds / cols))
    stored = size + 2 * pad
    atlas = np.full((rows * stored, cols * stored), 255, np.uint8) # allocate atlas, tiles include padding so GPU bilinear filtering never samples neighboring bird textures at tile boundaries

    jobs = []
    for i in range(n_birds):
        k = _traits_to_knobs(identity, i)
        jobs.append((i, k['coherence'], k['contraction'], k['clustering'], size, BASE_SEED + i))

    if workers is None:
        workers = os.cpu_count() or 1
    workers = max(1, min(workers, n_birds))

    if workers > 1: # each bird texture is independent, so baking can be parallelized
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = ex.map(_bake_job, jobs, chunksize=max(1, n_birds // (workers * 4)))
            for i, tile in results:
                r, c = divmod(i, cols)
                atlas[r * stored:(r + 1) * stored, c * stored:(c + 1) * stored] = \
                    np.pad(tile, pad, mode='wrap')
    else:
        for job in jobs:
            i, tile = _bake_job(job)
            r, c = divmod(i, cols)
            atlas[r * stored:(r + 1) * stored, c * stored:(c + 1) * stored] = \
                np.pad(tile, pad, mode='wrap')

    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
        np.savez_compressed(cache_path, atlas=atlas, cols=cols, size=size, pad=pad, key=key)

    return atlas, cols, size, pad
