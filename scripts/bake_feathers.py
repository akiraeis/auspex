"""
bake_feathers.py = turn each bird's three identity traits into overlapping (shingled) contour feathers, packed into one RGBA atlas
- instead of generating one tile per bird, a fixed lattice of FEATHER_LEVELS^3 variants is baked
- each bird is assigned to the nearest combination of its three identity traits
- this reduces the atlas size while preserving individual variation through per-bird pattern offsets
- trait-to-visual-knob mapping (values normalized 0 to 1):
    - coherence = 1 - energy_drain_rate
    - clustering = 0.9 * valence_disposition
    - pointiness = arousal_excitability
"""

import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')) # repo root, so bake_atlas can import sim.config when this file is run directly
from bake_atlas import _periodic_density, BASE_SEED, EXTRA_CLUMP

# feather shape (in units of the seed's Voronoi radius R)
N_FEATHERS = 320 # seeds before clump seeds + dedup
LENGTH = 3.4 # base-to-tip length / R
WIDTH = 0.8 # half-width / R
BACK = 0.85 # how far the base extends behind the seed / R
ANISO = 1.9 # horizontal distance is weighted 1.9x more during seed relaxation, packing seeds closer together across the feathers' width
RELAX_ITERS = 3 # Lloyd iterations (bake_tile uses 1); here use 3 so more regular, like real feather tracts
WOBBLE = 0.2 # radians of smooth random deviation of feather direction
TONE_RES = 3 # tone patch field resolution (bake_tile uses 5)... bigger patches -> coherence reads on a small bird
GAP_WIDEN = (1.6, 2.4) # under-vane widening for pixels no feather reaches
SHADOW_BAND = 0.25 # width of the shadow ring past an overlying feather's edge (in outline units)
FEATHER_LEVELS = 5 # variants per trait -> FEATHER_LEVELS^3 tiles in the atlas

TRAIT_ORDER = ('energy_drain_rate', 'valence_disposition', 'arousal_excitability')

def _knobs_from_traits(energy_drain, valence_disp, arousal_exc):
    # trait values 0 to 1 = visual knobs
    return dict(coherence=1.0 - energy_drain, clustering=0.9 * valence_disp, pointiness=arousal_exc)

def _variant_of(identity, i):
    # given a bird's identity, determine which atlas tile it should use
    # NOTE: e.g. FEATHER_LEVELS = 5 means three traits discretized into five possible values, so nearest lattice level per trait -> one tile index
    # identity is already normalized to 0-1 (integrator._norm), so no re-normalization here
    L = FEATHER_LEVELS
    lv = [int(round(float(np.clip(identity[k][i], 0.0, 1.0)) * (L - 1))) for k in TRAIT_ORDER]
    return (lv[0] * L + lv[1]) * L + lv[2]

def _variant_traits(v):
    # given an atlas tile, determine the traits the bird has
    L = FEATHER_LEVELS
    lv = (v // (L * L), (v // L) % L, v % L)
    return [l / (L - 1) for l in lv]

def _seeds(clustering, size, rng):
    """
    steps here are reused from bake atlas (see bake_atlas._make_points), except for the following:
    - relaxation and dedup measure distance with x stretched by ANISO (an anisotropy factor)
        - this means the feathers point along +y, the texture's vertical axis
    - N_FEATHERS (number of initial seed points generated)
        - fewer seeds here than in bake_atlas because feathers are larger than those voronoi cells were
    - RELAX_ITERS (how many Lloyd relxation iterations performed)
        - more iterations than bake_atlas (3 here, 1 there) for more regular sizing
    """
    n = N_FEATHERS
    if clustering > 0.0:
        dens = _periodic_density(size, rng)
        floor = 0.12 * (1.0 - clustering) + 0.02 * clustering
        w = (1.0 - clustering) + clustering * (floor + (1.0 - floor) * dens ** (1.0 + 5.0 * clustering))
    else:
        w = np.ones((size, size))
    idx = rng.choice(size * size, size=n, replace=False, p=w.ravel() / w.sum())
    yy, xx = np.unravel_index(idx, (size, size))
    pts = np.stack([xx, yy], axis=1).astype(np.float64) + 0.5

    # feathers extend along +y (vertical in the 2D texture) so stretch x in the distance metric
    # this makes horizontal separation count more than vertical separation, so we need feathers longer than wide
    box = np.array([size * ANISO, size]); st = np.array([ANISO, 1.0])
    G = int(np.clip(np.sqrt(n) * 3.6, 56, 160))
    ax = (np.arange(G) + 0.5) * size / G
    ggx, ggy = np.meshgrid(ax, ax)
    gp = np.stack([ggx.ravel(), ggy.ravel()], axis=1)
    gw = w[np.clip(gp[:, 1].astype(int), 0, size - 1), np.clip(gp[:, 0].astype(int), 0, size - 1)]
    tp = 2.0 * np.pi
    sx0, cx0 = np.sin(gp[:, 0] / size * tp), np.cos(gp[:, 0] / size * tp)
    sy0, cy0 = np.sin(gp[:, 1] / size * tp), np.cos(gp[:, 1] / size * tp)

    # Lloyd relxation: assign grid samples to their nearest seed, then move each seed to the weighted centroid of assigned samples
    for _ in range(RELAX_ITERS):
        _, nn = cKDTree(np.mod(pts * st, box), boxsize=box).query(np.mod(gp * st, box), workers=1)
        m = len(pts)
        sx = np.bincount(nn, gw * sx0, m); cx = np.bincount(nn, gw * cx0, m)
        sy = np.bincount(nn, gw * sy0, m); cy = np.bincount(nn, gw * cy0, m)
        has = np.bincount(nn, minlength=m) > 0
        pts[has, 0] = np.mod(np.arctan2(sx, cx) / tp * size, size)[has]
        pts[has, 1] = np.mod(np.arctan2(sy, cy) / tp * size, size)[has]

    if clustering > 0.0:
        n_extra = int(round(n * EXTRA_CLUMP * clustering))
        if n_extra > 0:
            sharp = (dens ** 3).ravel(); sharp = sharp / (sharp.sum() + 1e-12)
            eidx = rng.choice(size * size, size=n_extra, replace=False, p=sharp)
            eyy, exx = np.unravel_index(eidx, (size, size))
            pts = np.concatenate([pts, np.stack([exx, eyy], axis=1).astype(np.float64) + 0.5])

    pts = np.mod(pts, size)

    # remove seeds that are too close together (deduplicate), measuring closeness using the same stretched-x distance metric used during relaxation
    tree = cKDTree(np.mod(pts * st, box), boxsize=box)
    keep = np.ones(len(pts), bool)
    for a, b in tree.query_pairs(0.15 * size * np.sqrt(ANISO) / np.sqrt(len(pts))):
        if keep[a]:
            keep[b] = False
    return np.clip(pts[keep], 0.0, size - 1e-4)


def bake_feather_tile(coherence, clustering, pointiness, size=256, seed=0):
    """
    Generate a bird's feather marking texture

    Args:
        coherence: float 0 to 1, spatial smoothness of feather tones
        clustering: float 0 to 0.9, spatial grouping of (small) feathers
        pointiness: float 0 to 1, round (0) to lanceolate (1) feather tips
        size: int, tile width and height in pixels
        seed: int, random seed for generation reproducibility

    Returns:
        np.ndarray: uint8 RGBA tile of shape (size, size, 4), channels (tone, t, |s|, shadow), toroidal
    """
    rng = np.random.default_rng(seed)
    pts = _seeds(clustering, size, rng)
    m = len(pts)

    # estimate each feather's characteristic radius R from the area of its seed's Voronoi cell
    # this uses the same area-based approach as bake_atlas's bake_tile
    # this gives each feather a local size based on the spacing of nearby seeds
    # i.e. densely packed regions produce smaller feathers, sparse regions larger ones
    ys, xs = np.mgrid[0:size, 0:size]
    grid = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64) + 0.5
    _, own = cKDTree(pts, boxsize=size).query(grid, workers=1)
    R = np.sqrt(np.maximum(np.bincount(own, minlength=m), 1.0) / np.pi)

    # feather direction: generally along +y (the texture's vertical axis)
    # with a smooth, spatially varying angular deviation
    # a periodic density field supplies the deviation, so directions vary gradually across the texture without introducing seams at tile boundaries
    # WOBBLE controls the maximum angular deviation from the default direction
    flow = _periodic_density(size, rng, res=3)
    ang = np.pi / 2 + WOBBLE * (flow[np.clip(pts[:, 1].astype(int), 0, size - 1), np.clip(pts[:, 0].astype(int), 0, size - 1)] - 0.5) * 2.0

    # feather tones -> same random-to-smooth blending as bake_atlas's bake_tile, but one tone is assigned per feather rather than per Voronoi cell
    # a lower-resolution periodic field (TONE_RES) creates larger coherent patches of similar tones across the plumage
    # higher coherence makes neighboring feathers' tones more correlated, lower coherence gives each feather a more independent random tone.
    hi_t, LO_MIN_COH, LO_MAX_COH = 0.55, 0.20, 0.05
    rand_tone = rng.uniform(LO_MIN_COH, hi_t, m)
    cfield = _periodic_density(size, rng, res=TONE_RES)
    lo_smooth = LO_MIN_COH + coherence * (LO_MAX_COH - LO_MIN_COH)
    smooth_tone = lo_smooth + cfield[np.clip(pts[:, 1].astype(int), 0, size - 1), np.clip(pts[:, 0].astype(int), 0, size - 1)] * (hi_t - lo_smooth)
    tone = (1.0 - coherence) * rand_tone + coherence * smooth_tone

    N = size * size
    best_t = np.full(N, -1e9); owner = np.full(N, -1); fs = np.zeros(N); under = np.zeros(N, bool)

    def raster(j, widen):
        # rasterize one feather into the pixels of its bounding box
        # coordinates wrap around the tile (toroidal), so feathers crossing an edge continue seamlessly on the opposite side

        # each pixel is transformed into the feather's local coordinate frame:
        #   u = distance along the feather (base -> tip)
        #   v = distance across the feather (shaft -> vane margin)

        # from these coordinates, calculate:
        #   t = normalized longitudinal position (0 at base, 1 at tip)
        #   sv = signed normalized transverse position (-1 to 1 across the vane)
        #   q = normalized outline distance; q < 1 means inside the feather
        
        # the returned pixel indices allow the caller to update the shared texture buffers
        # t, sv and q describe the feather's geometry at those pixels
        ext = int(np.ceil(max(LENGTH, WIDTH * widen * 1.25) * R[j] * 1.3)) + 2
        x0, y0 = int(pts[j, 0]), int(pts[j, 1])
        bx, by = np.meshgrid(np.arange(x0 - ext, x0 + ext + 1), np.arange(y0 - ext, y0 + ext + 1))
        X, Y = bx.ravel() % size, by.ravel() % size
        ox = X + 0.5 - pts[j, 0]; ox -= size * np.round(ox / size)
        oy = Y + 0.5 - pts[j, 1]; oy -= size * np.round(oy / size)
        c, s_ = np.cos(ang[j]), np.sin(ang[j])
        u, v = ox * c + oy * s_, -ox * s_ + oy * c
        t = (u + BACK * R[j]) / (LENGTH * R[j]) # 0 base to 1 tip
        taper = 1.0 - 0.75 * pointiness * np.clip((t - 0.45) / 0.55, 0, 1) ** 1.3 # pointed tips narrow toward the tip
        sv = v / (WIDTH * widen * R[j] * np.maximum(taper, 0.05)) # -1 to 1 across the vane
        q = ((t - 0.5) / 0.5) ** 2 + sv ** 2 # < 1 inside the outline
        return Y * size + X, t, sv, q

    # 1. shingling = resolve overlapping feathers
    # where multiple feathers cover the same pixel, the feather with the largest longitudinal coordinate t wins
    # i.e. choose the feather that is furthest along its length (closest to its tip) at that pixel
    # this makes the feather whose tip extends furthest towards that pixel the visible upper feather
    # store its index, longitudinal coordinate and transverse coordinate
    for j in range(m):
        idx, t, sv, q = raster(j, 1.0)
        win = (q < 1.0) & (t > best_t[idx])
        best_t[idx[win]] = t[win]; owner[idx[win]] = j; fs[idx[win]] = sv[win]

    # 2. gap filling = slightly widen the feathers to fill gaps that would otherwise leave empty pixels between them
    # i.e. fill any tiny gaps btw feathers not covered in first pass
    # re-rasterize the feathers with progressively wider vanes (GAP_WIDEN) i.e. gradually widen feathers until they cover
    # these widened shapes act as an underlying vane layer, filling the gaps between the narrower visible feathers
    # mark these pixels as under-vane so they can receive different shading when the output channels are assembled
    for widen in GAP_WIDEN:
        gap = owner < 0
        if not gap.any():
            break
        for j in range(m):
            idx, t, sv, q = raster(j, widen)
            win = gap[idx] & (q < 1.0) & (t > best_t[idx])
            best_t[idx[win]] = t[win]; owner[idx[win]] = j; fs[idx[win]] = sv[win]; under[idx[win]] = True

    # 3. generate a narrow shadow band around overlapping feather edges
    # for each feather, inspect pixels just outside its outline (q >= 1), but only where that feather extends further along its length than the currently visible feather (t > best_t)
    # these pixels therefore lie just beyond the edge of an overlying feather
    # SHADOW_BAND controls the width of this band, with occlusion fading linearly towards its outer edge
    # np.maximum.at combines contributions where multiple shadow bands overlap
    shadow = np.zeros(N)
    for j in range(m):
        idx, t, sv, q = raster(j, 1.0)
        ring = (q >= 1.0) & (q < 1.0 + SHADOW_BAND) & (t > best_t[idx])
        np.maximum.at(shadow, idx[ring], 1.0 - (q[ring] - 1.0) / SHADOW_BAND)

    # assemble the four texture channels:
    #   R = tone assigned to the visible feather
    #   G = longitudinal position along the feather (0 base -> 1 tip)
    #   B = absolute transverse position (0 shaft -> 1 vane margin)
    #   A = shadow/occlusion, including the darker under-vane fill
    # pixels that remain uncovered after gap filling receive fallback values
    # the viewer interprets these channels in the shader i.e. color and final plumage appearance are not baked into this textures
    covered = owner >= 0
    T = np.where(covered, np.clip(best_t, 0, 1), 0.0)
    S = np.where(covered, np.clip(np.abs(fs), 0, 1), 1.0)
    TONE = np.where(covered, tone[np.maximum(owner, 0)], 0.18)
    SH = np.where(covered, np.where(under, np.maximum(shadow, 0.45), shadow), 0.7)
    out = np.stack([TONE, T, S, SH], axis=-1).reshape(size, size, 4)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


# worker wrapper for parallel atlas baking (module scope so ProcessPoolExecutor can pickle it)
def _bake_job(args):
    i, coh, clu, pnt, size, seed = args
    return i, bake_feather_tile(coh, clu, pnt, size=size, seed=seed)


def _cache_key(identity, size):
    # hash all parameters that affect the generated variant atlas
    import hashlib
    h = hashlib.sha1()
    # unlike bake_atlas._cache_key, the feather variant bank is independent of individual bird identities
    # i.e. only the generation constants determine its pixels
    # the bird -> tile mapping is cheap and recalculated on every call
    h.update(b'bake_feathers_v1') # bump when bake_feather_tile logic changes
    h.update(repr((N_FEATHERS, LENGTH, WIDTH, BACK, ANISO, RELAX_ITERS, WOBBLE, TONE_RES, GAP_WIDEN, SHADOW_BAND,
                   FEATHER_LEVELS, EXTRA_CLUMP, BASE_SEED, size)).encode())
    return h.hexdigest()


def bake_feather_atlas(identity, size=256, cache_path=None, workers=None, pad=2):
    """
    Bake the FEATHER_LEVELS^3 variant bank into an RGBA texture atlas and pick each bird's variant
    - function has same layout, padding and caching as bake_atlas.bake_atlas EXCEPT
        - has 4 channels instead of 1
        - whereas bake_atlas generates one tile per bird, this generates a fixed set of tiles for a discretized set of trait values and then assigns to birds

    Args:
        identity: dict of per-bird normalized identity trait arrays
        size: int, width and height of each texture tile in pixels
        cache_path: str or None, optional path for caching and reusing an identical atlas
        workers: int or None, number of parallel processes used for texture baking
        pad: int, seamless border width added around each tile for texture filtering

    Returns:
        tuple: (atlas_uint8 of shape (H, W, 4), cols, tile_size, pad, tile_of)
            tile_of = int array (n_birds,), the atlas tile each bird uses
    """
    n_birds = len(next(iter(identity.values())))
    tile_of = np.array([_variant_of(identity, i) for i in range(n_birds)], dtype=np.int32) # assign each bird to the nearest discrete trait combination in the variant bank
    n_tiles = FEATHER_LEVELS ** 3
    key = _cache_key(identity, size) + f'-pad{pad}'

    if cache_path is not None and os.path.exists(cache_path):
        try:
            cached = np.load(cache_path, allow_pickle=False)
            if str(cached['key']) == key:
                return (cached['atlas'], int(cached['cols']), int(cached['size']), int(cached['pad']), tile_of)
        except Exception:
            pass # unreadable/stale cache -> just rebake

    cols = int(np.ceil(np.sqrt(n_tiles)))
    rows = int(np.ceil(n_tiles / cols))
    stored = size + 2 * pad
    atlas = np.zeros((rows * stored, cols * stored, 4), np.uint8)

    jobs = []
    for v in range(n_tiles): # bake every possible trait combination once, the resulting tiles are shared between birds
        k = _knobs_from_traits(*_variant_traits(v))
        jobs.append((v, k['coherence'], k['clustering'], k['pointiness'], size, BASE_SEED + v))

    def place(i, tile):
        r, c = divmod(i, cols)
        atlas[r * stored:(r + 1) * stored, c * stored:(c + 1) * stored] = np.pad(tile, ((pad, pad), (pad, pad), (0, 0)), mode='wrap')

    if workers is None:
        workers = os.cpu_count() or 1
    workers = max(1, min(workers, n_tiles))
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, tile in ex.map(_bake_job, jobs, chunksize=max(1, n_tiles // (workers * 4))):
                place(i, tile)
    else:
        for job in jobs:
            place(*_bake_job(job))

    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
        np.savez_compressed(cache_path, atlas=atlas, cols=cols, size=size, pad=pad, key=key)

    return atlas, cols, size, pad, tile_of


if __name__ == '__main__':
    # for a quick look: python3 scripts/bake_feathers.py gives feather_preview.png (low / mid / high of each trait)
    from PIL import Image
    tiles = [bake_feather_tile(c, 0.45, 0.0, seed=7)[..., 0] for c in (0.0, 0.5, 1.0)]
    Image.fromarray(np.concatenate(tiles, 1)).save('feather_preview.png')
    print('wrote feather_preview.png (tone channel, coherence 0 / 0.5 / 1)')
