"""
metrics_lib.py = flock metrics matching STARFLAG methodology where possible

PAPER REFERENCES:
    [E94] Edelsbrunner and Mücke (1994) "Three-dimensional Alpha Shapes"
    [C08] Cavagna et al. (2008) "The STARFLAG handbook on collective animal behaviour: 2. Three-dimensional analysis"
    [C10] Cavagna et al. (2010) "Scale-free correlations in starling flocks"
    [S94] Stoyan and Stoyan (1994) "Fractals, Random Shapes and Point Fields" ch. 15.6
    [B08] Ballerini et al. (2008) "Empirical investigation of starling flocks: a benchmark study in collective animal behaviour"
    [T13] Tunstrøm et al. (2013) "Collective States, Multistability and Transitional Behavior in Schooling Fish"
    [H10] Hildenbrandt et al. (2010) "Self-organized aerial displays of thousands of starlings: a model"
    [H15] Hemelrijk and Hildenbrandt (2015) "Diffusion and Topological Neighbours in Flocks of Starlings: Relating a Model to Empirical Data"
"""

import numpy as np
from scipy.spatial import cKDTree, Delaunay, ConvexHull
from scipy.optimize import curve_fit
from collections import Counter
import warnings


# ----
# BORDER DETECTION

def compute_border(positions, alpha=None):
    """
    Identify border vs interior birds using alpha-shapes
    - convex hull, which is like wrapping a rubber band around points i.e. only gives outermost convex boundaries, fails for concave
    - alpha-shapes = a way to recover shape of a point cloud, including concavities
        - Delaunay triangulation, which paritions convex hull into tetrahedra and connects points into a mesh
        - alpha shapes filters Delaunay tetrahedra, only those with circumradius < alpha are kept (E94)
    - STARFLAG uses alpha-shapes for border-dependent metrics (p239 C08)
    - border birds = birds on faces shared by only one kept tetrahedron 
    - if alpha is None, it is estimated as 2x mean NND (heuristic that works for flocks with roughly uniform density) TODO:u

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        alpha: float or None, alpha radius. None = auto from 2x mean NND TODO:u

    Returns:
        border_mask: (N,) bool, True for border birds
        interior_mask: (N,) bool, True for interior birds
        alpha_tetra_indices: indices of kept tetrahedra (for volume computation)
        delaunay: the Delaunay object (for reuse in distance_to_border)
    """

    N = positions.shape[0]
    if N < 10:
        return np.zeros(N, dtype=bool), np.ones(N, dtype=bool), np.array([]), None

    # compute Delaunay triangulation
    tri = Delaunay(positions)
    simplices = tri.simplices # (n_tetra, 4) indices of vertices per tetrahedron

    # compute circumradius (radius of sphere bounding tetrahedron) for each tetrahedron
    circumradii = np.zeros(len(simplices))
    for ti in range(len(simplices)):
        pts = positions[simplices[ti]] # (4, 3)
        # find circumradius by solving for the circumcenter (point equidistant from all 4 vertices a,b,c,d)
        # working in coordinates relative to d, the circumcenter x satisfies |x - ad|^2 = |x|^2  ->  2(ad dot x) = |ad|^2 (and same for bd, cd)
        # this gives 3x3 linear system A*x = rhs, where circumradius is |x|
        a, b, c, d = pts[0], pts[1], pts[2], pts[3]
        ad, bd, cd = a - d, b - d, c - d
        vol6 = abs(np.dot(ad, np.cross(bd, cd))) # scalar triple product = 6 * tetrahedron volume
        if vol6 < 1e-15: # if ~0 the four points are coplanar and the circumradius is undefined
            circumradii[ti] = np.inf
            continue
    
        # each row of A is 2*(vertex - d), each entry of rhs is |vertex - d|^2.
        # solving gives circumcenter position relative to d (i.e. pts[3]) and its norm is the circumradius
        A = 2 * np.array([ad, bd, cd])
        rhs = np.array([np.dot(ad, ad), np.dot(bd, bd), np.dot(cd, cd)])
        try:
            center_local = np.linalg.solve(A, rhs)
            circumradii[ti] = np.linalg.norm(center_local)
        except np.linalg.LinAlgError:
            circumradii[ti] = np.inf

    # auto alpha = 2x mean NND TODO:u
    if alpha is None:
        tree = cKDTree(positions)
        dists, _ = tree.query(positions, k=2)
        mean_nnd = np.mean(dists[:, 1])
        alpha = 2.0 * mean_nnd

    # keep tetrahedra with circumradius < alpha
    kept_mask = circumradii < alpha
    kept_indices = np.where(kept_mask)[0]
    kept_simplices = simplices[kept_mask]

    if len(kept_simplices) == 0:
        # alpha too small, fall back to all tetrahedra
        kept_mask = np.ones(len(simplices), dtype=bool)
        kept_indices = np.arange(len(simplices))
        kept_simplices = simplices

    # each tet has 4 triangular faces, if two tetrahedra are neighbors, they share a face
    # if a face is shared by two, it must be on the interior of the flock
    # if a face only belongs to one tet, it's on the exterior = boundary face
    # so any bird that sits on one of the exposed faces of alpha shape is on outer boundary of flock
    face_counts = Counter()
    for si in range(len(kept_simplices)):
        tet = tuple(sorted(kept_simplices[si]))
        # each tetrahedron has 4 triangular faces
        for face in [
            (tet[0], tet[1], tet[2]),
            (tet[0], tet[1], tet[3]),
            (tet[0], tet[2], tet[3]),
            (tet[1], tet[2], tet[3]),
        ]:
            face_counts[face] += 1

    # boundary faces = faces appearing exactly once
    boundary_vertices = set()
    for face, count in face_counts.items():
        if count == 1:
            boundary_vertices.update(face)

    border_mask = np.zeros(N, dtype=bool)
    for v in boundary_vertices:
        border_mask[v] = True
    interior_mask = ~border_mask

    return border_mask, interior_mask, kept_indices, tri

def _min_distance_to_faces(query_points, fv_a, fv_b, fv_c):
    """
    Minimum distance from each query point to the nearest triangular face.
    - given a triangular face with vertices a,b,c and a query point p:
        1. compute face normal n = (b-a) × (c-a) perpendicular to the triangle
        2. drop a perpendicular from p onto the triangle's plane. the perpendicular distance is n · (p-a)
        3. check whether that perpendicular hits inside the triangle using barycentric coordinates, if inside, distance = |perpendicular distance|
        4. if outside, compute distance from p to each of the 3 edges and take the minimum
    - vectorized, so done for all M query points against all F faces simultaneously

    Args:
        query_points: (M, 3) array, points to measure from
        fv_a: (F, 3) array, first vertex of each face
        fv_b: (F, 3) array, second vertex
        fv_c: (F, 3) array, third vertex

    Returns:
        min_dists: (M,) array, distance to nearest face for each query point
    """
    M = len(query_points) # number of query points
    F = len(fv_a) # number of boundary faces

    # face plane normals n = (b-a) cross (c-a), then normalize
    edge1 = fv_b - fv_a # (F, 3)
    edge2 = fv_c - fv_a # (F, 3)
    normals = np.cross(edge1, edge2)  # (F, 3)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-15) # (F, 3)
    # plane equation n dot x + offset = 0
    offsets = -np.sum(normals * fv_a, axis=-1) # (F,)

    # signed distance from each query point to each face plane
    plane_dists = query_points @ normals.T + offsets[np.newaxis, :] # (M, F)

    # project each point onto each face plane
    projections = query_points[:, np.newaxis, :] - plane_dists[:, :, np.newaxis] * normals[np.newaxis, :, :] # (M, F, 3)

    # barycentric coordinates = express projected point as a + u*(b-a) + v*(c-a)
    # projection lands inside triangle if u >= 0, v >= 0, u + v <= 1
    v0 = fv_b - fv_a # (F, 3)
    v1 = fv_c - fv_a # (F, 3)
    v2 = projections - fv_a[np.newaxis, :, :] # (M, F, 3)

    # dot products
    dot00 = np.sum(v0 * v0, axis=-1) # (F,)
    dot01 = np.sum(v0 * v1, axis=-1) # (F,)
    dot11 = np.sum(v1 * v1, axis=-1) # (F,)
    dot02 = np.sum(v2 * v0[np.newaxis, :, :], axis=-1) # (M, F)
    dot12 = np.sum(v2 * v1[np.newaxis, :, :], axis=-1) # (M, F)

    inv_denom = 1.0 / np.maximum(dot00 * dot11 - dot01 * dot01, 1e-15) # (F,)
    u_bary = (dot11 * dot02 - dot01 * dot12) * inv_denom # (M, F)
    v_bary = (dot00 * dot12 - dot01 * dot02) * inv_denom # (M, F)

    inside = (u_bary >= -1e-8) & (v_bary >= -1e-8) & (u_bary + v_bary <= 1.0 + 1e-8) # (M, F)

    # case 1: projection lands inside triangle, so distance = |plane distance|
    face_dist = np.full((M, F), np.inf)
    face_dist[inside] = np.abs(plane_dists[inside])

    # case 2: projection lands outside triangle, so distance to nearest edge
    # 3 edges per face: (a,b), (b,c), (a,c), parameterize each edge as e_a + t*(e_b - e_a) with t ∈ [0,1]
    # vertex distances are covered implicitly because t is clamped to [0,1], so each edge's closest point includes its endpoints
    edges_start = np.stack([fv_a, fv_b, fv_a], axis=0) # (3, F, 3)
    edges_end = np.stack([fv_b, fv_c, fv_c], axis=0) # (3, F, 3)

    for ei in range(3):
        e_a = edges_start[ei] # (F, 3)
        e_b = edges_end[ei] # (F, 3)
        ab = e_b - e_a # (F, 3)
        ab_sq = np.sum(ab * ab, axis=-1) # (F,)

        # project each interior point onto each edge, (M, F)
        ap = query_points[:, np.newaxis, :] - e_a[np.newaxis, :, :] # (M, F, 3)
        t = np.sum(ap * ab[np.newaxis, :, :], axis=-1) / np.maximum(ab_sq[np.newaxis, :], 1e-15)  # (M, F)
        t = np.clip(t, 0.0, 1.0)

        closest = e_a[np.newaxis, :, :] + t[:, :, np.newaxis] * ab[np.newaxis, :, :] # (M, F, 3)
        edge_dist = np.linalg.norm(query_points[:, np.newaxis, :] - closest, axis=-1) # (M, F)

        # only update for faces where projection was outside
        update_mask = ~inside
        face_dist = np.where(update_mask & (edge_dist < face_dist), edge_dist, face_dist)

    # minimum distance across all faces for each bird
    return face_dist.min(axis=1)

def distance_to_border(positions, border_mask, interior_mask, kept_indices, delaunay):
    """
    Distance from each interior bird to the nearest alpha-shape boundary face.
    - Dᵢ = distance from interior bird i to the closest boundary face (p240 C08)
    - boundary faces = triangular faces belonging to exactly one kept tetrahedron (interior faces are shared by two tets)
    - vectorized so all interior birds processed against all faces simultaneously

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        border_mask: (N,) bool, True for border birds
        interior_mask: (N,) bool, True for interior birds
        kept_indices: indices of kept tetrahedra (from compute_border)
        delaunay: Delaunay object (from compute_border)

    Returns:
        D: (N,) array, distance to nearest boundary face. 0 for border birds
        boundary_face_verts: tuple of three (F, 3) arrays containing the coordinates of the vertices of each boundary face, or None if no boundary faces are available
    """
    N = positions.shape[0]
    D = np.zeros(N)
    interior_indices = np.where(interior_mask)[0]

    if len(interior_indices) == 0 or delaunay is None or len(kept_indices) == 0:
        return D, None

    # rebuild boundary faces = enumerate all faces of kept tets, keep those appearing exactly once (shared faces appear twice and are interior)
    from collections import Counter
    kept_simplices = delaunay.simplices[kept_indices]
    face_counts = Counter()
    for si in range(len(kept_simplices)):
        tet = tuple(sorted(kept_simplices[si]))
        for face in [
            (tet[0], tet[1], tet[2]),
            (tet[0], tet[1], tet[3]),
            (tet[0], tet[2], tet[3]),
            (tet[1], tet[2], tet[3]),
        ]:
            face_counts[face] += 1
    boundary_faces = np.array([f for f, c in face_counts.items() if c == 1]) # (F, 3) indices

    if len(boundary_faces) == 0:
        return D, None

    F = len(boundary_faces)
    M = len(interior_indices)

    # face vertices, (F, 3, 3)
    fv = positions[boundary_faces]
    fv_a = fv[:, 0] # (F, 3)
    fv_b = fv[:, 1] # (F, 3)
    fv_c = fv[:, 2] # (F, 3)

    # compute distance from each interior bird to nearest boundary face
    pts = positions[interior_indices]
    D[interior_indices] = _min_distance_to_faces(pts, fv_a, fv_b, fv_c)

    return D, (fv_a, fv_b, fv_c)


def alpha_shape_volume(positions, kept_indices, delaunay):
    """
    Volume of the alpha-shape = sum of volumes of kept Delaunay tetrahedra

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        kept_indices: array of indices of kept tetrahedra (from compute_border)
        delaunay: Delaunay object (from compute_border)

    Returns:
        volume: float, m³
    """
    if delaunay is None or len(kept_indices) == 0:
        return 0.0

    simplices = delaunay.simplices[kept_indices]
    total_vol = 0.0
    for si in range(len(simplices)):
        pts = positions[simplices[si]]
        a, b, c, d = pts[0], pts[1], pts[2], pts[3]
        vol = abs(np.dot(a - d, np.cross(b - d, c - d))) / 6.0
        total_vol += vol

    return float(total_vol)

# ----
# POLARIZATION

def polarization(velocities):
    """
    Global alignment order parameter = measures collective alignment
    - Φ = || (1/N) Σᵢ vᵢ/||vᵢ|| || (eqn1 C10)
    - Φ = 1: all bird velocities same direction, Φ = 0: different directions
    - average value Φ = 0.96 ± 0.03 SD, range 0.886–0.995 (table S1 C10)

    Args:
        velocities: (N, 3) array, bird velocities

    Returns:
        phi: float in [0, 1]
    """
    speeds = np.linalg.norm(velocities, axis=-1, keepdims=True) # normalize velocities to get speeds (velocity magnitudes)
    headings = velocities / np.maximum(speeds, 1e-6) # divide velocity/speed to get unit heading
    mean_heading = np.mean(headings, axis=0) # mean heading
    return float(np.linalg.norm(mean_heading))

# ----

# ANGULAR MOMENTUM
def angular_momentum(positions, velocities):
    """
    Rotation order parameter
    - Tunstrøm et al. uses this rotation order parameter as one of two order parameters alongside polarization
    - Oᵣ = ||(1/N) Σᵢ (v̂ᵢ × r̂ᵢ)|| where r̂ᵢ = unit vector from COM to bird i, v̂ᵢ = unit velocity i.e. heading of bird i (p3 T13)
        - M = 0: straight flight (no rotation)
        - M = 1: perfect milling/circling
    - no starling empirical value exists for this metric, but included as a diagnostic to distinguish transit (low Oᵣ, high Φ) from murmuration (high Oᵣ, lower Φ)

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        velocities: (N, 3) array, bird velocities

    Returns:
        O_r: float in [0, 1], angular momentum
    """
    com = np.mean(positions, axis=0)
    r = positions - com

    r_hat = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6) # r^_i = unit displacement from center of mass
    v_hat = velocities / np.maximum(np.linalg.norm(velocities, axis=-1, keepdims=True), 1e-6) # v^_i = unit velocity

    # if all birds circle the COM in the same plane, the cross products align so M ~ 1
    # if birds fly straight, cross products point in random directions → M ~ 0
    crosses = np.cross(r_hat, v_hat)
    mean_L = np.mean(crosses, axis=0)
    return float(np.linalg.norm(mean_L))

# ----

# VELOCITY FLUCTUATIONS
def velocity_fluctuations(velocities):
    """
    Velocity fluctation around flock's mean velocity
    - uᵢ = vᵢ - (1/N) Σₖ vₖ (eqn2 C10)
    - equivalent to bird's velocity in the flock COM reference frame (assuming equal masses for all birds)
    - spatial mean of velocity fluctuations is zero by construction (eqn3 C10)

    Args:
        velocities: (N, 3) array, bird velocities

    Returns:
        u: (N, 3) array, fluctations
    """
    return velocities - np.mean(velocities, axis=0)


# VELOCITY CORRELATION FUNCTION
def velocity_correlation(positions, velocities, n_bins=30):
    """
    Spatial correlation function of velocity fluctuations = how correlated the velocity deviations (relative to COM) of two birds are, as a function of the distance between them
    - qualitatively, correlation functions compare quantity with itself at different locations
    - C(r) = (1/c₀) × [Σᵢⱼ uᵢ·uⱼ δ(r-rᵢⱼ)] / [Σᵢⱼ δ(r-rᵢⱼ)] (eqn4 C10)
    - computed by binning all pairs by distance and averaging their dot products (materials C10)
    - c₀ normalizes so C(0) = 1
    - C(r) > 0: birds at distance r tend to deviate in the same direction
    - C(r) < 0: birds at distance r tend to deviate in opposite directions
    - correlation length ξ = zero of the correlation function i.e. C(r=ξ) = 0 (eqn5 C10)
    - correlation length = distance where, on average, velocity fluctuations stop being positively correlated
    - correlation length tells us how far information about velocity fluctuations extend throughout flock

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        velocities: (N, 3) array, bird velocities
        n_bins: int, number of distance bins

    Returns:
        r_centers: (n_bins,) array, bin centers in meters
        C_r: (n_bins,) array, correlation values. NaN for bins with too few pairs
    """
    u = velocity_fluctuations(velocities) # velocity fluctuations (eqn2 C10)
    N = positions.shape[0]

    # all pairwise distances and dot products via upper triangle (avoids double counting) 
    i_idx, j_idx = np.triu_indices(N, k=1)
    diff = positions[i_idx] - positions[j_idx]
    all_dists = np.linalg.norm(diff, axis=1) # pairwise distances r_ij
    all_dots = np.sum(u[i_idx] * u[j_idx], axis=1) # pairwise dot products u_i dot u_j

    if len(all_dists) == 0:
        return np.array([]), np.array([])

    # bin pairs by distance
    bin_edges = np.linspace(all_dists.min(), all_dists.max(), n_bins + 1)
    r_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:]) # bin centers
    bin_indices = np.digitize(all_dists, bin_edges) - 1 # which bin each pair falls in
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    # mean dot product per distance bin = C(r) unnormalized
    C_r = np.full(n_bins, np.nan)
    min_pairs = max(5, int(N * 0.01)) # minimum pairs for a reliable bin average
    for b in range(n_bins):
        mask = bin_indices == b
        if mask.sum() >= min_pairs:
            C_r[b] = all_dots[mask].mean()

    # normalize so C(0) = 1
    # at zero separation, comparing a bird with itself, so ui dot ui = ||ui||^2
    # c0 = mean of ||u_i||^2
    c0 = np.mean(np.sum(u ** 2, axis=1))
    if c0 > 1e-12:
        C_r = C_r / c0

    return r_centers, C_r


# SPEED CORRELATION FUNCTION
def speed_correlation(positions, velocities, n_bins=30):
    """
    Spatial correlation function of speed (velocity magnitude) fluctuations = how correlated the speed deviations of two birds are as a function of their distance
    - like the velocity correlations, but velocity magnitudes instead
    - scalar speed fluctuations φᵢ = ||vᵢ|| - (1/N) Σₖ ||vₖ|| (eqn15 C10)
    - scalar speed correlation function C_sp(r) = (1/c₀) × [Σᵢⱼ φᵢφⱼ δ(r-rᵢⱼ)] / [Σᵢⱼ δ(r-rᵢⱼ)] (eqn16 C10)
    - same binning approach as velocity_correlation

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        velocities: (N, 3) array, bird velocities
        n_bins: int, number of distance bins

    Returns:
        r_centers: (n_bins,) array, bin centers in meters
        C_sp: (n_bins,) array, correlation values
    """
    speeds = np.linalg.norm(velocities, axis=-1) # speed of each bird
    phi = speeds - speeds.mean() # scalar speed fluctuation (eqn15 C10)

    N = positions.shape[0]

    # all pairwise distances and products via upper triangle
    i_idx, j_idx = np.triu_indices(N, k=1)
    diff = positions[i_idx] - positions[j_idx]
    all_dists = np.linalg.norm(diff, axis=1) # pairwise distances
    all_products = phi[i_idx] * phi[j_idx] # pairwise speed fluctuation products φᵢφⱼ

    if len(all_dists) == 0:
        return np.array([]), np.array([])

    # bin pairs by distance
    bin_edges = np.linspace(all_dists.min(), all_dists.max(), n_bins + 1)
    r_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_indices = np.digitize(all_dists, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    # mean product per distance bin
    C_sp = np.full(n_bins, np.nan)
    min_pairs = max(5, int(N * 0.01))
    for b in range(n_bins):
        mask = bin_indices == b
        if mask.sum() >= min_pairs:
            C_sp[b] = all_products[mask].mean()

    # normalize so C_sp(0) = 1
    c0 = np.mean(phi ** 2) # variance of speed fluctuations
    if c0 > 1e-12:
        C_sp = C_sp / c0

    return r_centers, C_sp


# CORRELATION LENGTH
def correlation_length(r_centers, C_r):
    """
    Correlation length = distance at which the correlation function crosses zero
    - C(ξ) = 0, found by linear interpolation between the last positive and first negative bin
    - ξ represents the average size of correlated domains in the flock (p11867 C10)
    - ξ/L ≈ 0.35 empirically where L is flock size, indicating scale-free correlations (fig2C C10) TODO: this is maybe just true for that one paper
    - scale-free means correlated domains scale with flock size i.e. all individuals have effective perceptual range as large as whole group

    Args:
        r_centers: (n_bins,) array, distance bin centers from velocity_correlation or speed_correlation
        C_r: (n_bins,) array, correlation values

    Returns:
        xi: float in meters, correlation length, NaN if no zero crossing found
    """
    valid = ~np.isnan(C_r)
    r_v = r_centers[valid] # distances with valid correlation values
    C_v = C_r[valid] # corresponding correlation values

    if len(C_v) < 2:
        return float('nan')

    # find first sign change from positive to negative = zero crossing
    for i in range(len(C_v) - 1):
        if C_v[i] > 0 and C_v[i + 1] <= 0:
            r0, r1 = r_v[i], r_v[i + 1] # bracketing distances
            c0, c1 = C_v[i], C_v[i + 1] # bracketing correlation values
            if abs(c0 - c1) < 1e-12:
                return float(r0)
            return float(r0 + (r1 - r0) * c0 / (c0 - c1)) # linear interpolation

    return float('nan')


# FLOCK DENSITY AND SIZE
def flock_linear_size(positions):
    """
    Linear size L of the flock
    - linear size L defined as maximum distance between two birds belonging to the flock (table S1 C10 supplementary)
    - computed via convex hull vertices since the maximum pairwise distance is always between two hull vertices (avoids O(N²) full pairwise check)
    - used for ξ/L scaling analysis that demonstrates scale-free correlations
    - ξ/L ≈ 0.35 empirically (fig2c C10)

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)

    Returns:
        L: float, size in meters
    """
    # L = maximum distance between any two birds in the flock (p11866 C10)
    try:
        # max pairwise distance is always between two convex hull vertices, so we only need pairwise distances among hull points (not all N^2)
        hull = ConvexHull(positions)
        hull_pts = positions[hull.vertices]
        # max pairwise distance only among hull vertices (the maximum must be between two hull vertices)
        diffs = hull_pts[:, np.newaxis, :] - hull_pts[np.newaxis, :, :]
        pairwise = np.linalg.norm(diffs, axis=-1)
        return float(pairwise.max())
    except Exception: # fall back to brute-force all pairs
        # ConvexHull fails for degenerate cases (e.g. coplanar points)
        diffs = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
        pairwise = np.linalg.norm(diffs, axis=-1)
        return float(pairwise.max())

# ----

# NEAREST-NEIGHBOR DISTANCE (WEIGHTED HANISCH)
def nnd_hanisch(positions, interior_mask=None, D=None, delaunay=None, kept_indices=None):
    """
    Nearest-neighbor distance with weighted Hanisch border correction.
    - simple Hanisch = exclude NN pairs where d_ik > D_i (p240 C08)
    - weighted Hanisch = additionally weight each included pair by 1/V_eroded(δᵢ), where V_eroded is the volume of the flock region far enough from the flock boundary to reliably observe a NN distance of δᵢ
        - this corrects the slight overweighting of close neighbors that simple Hanisch produces
        - estimator Ĝ(r) = Σᵢ ( 1_{W ⊖ b(o,δ(xᵢ))}(xᵢ) / A(W ⊖ b(o, δ(xᵢ))) 1_{[0,r]}(δᵢ) ), where r ≥ 0, of G(r) (eqn15.29 S94)
            - 1 = indicator function where 1_{condition}(x) equals 1 if condition true, and 0 if false, like an if-statement
            - δ(xᵢ) is the distance from xᵢ to its NN aka "focal_delta" in the Python function
            - W ⊖ b(o, δ) means shrink the flock boundary inward by δ(xᵢ) i.e. the region where a bird could reliably report a NN distance δ(xᵢ)
                - kind of like deflating a balloon by δ(xᵢ), what's left is W ⊖ b(o, δ)
                - W is the entire enclosed volume of the flock
                - b(o, δ(xᵢ)) is a sphere of radius δ(xᵢ) centered at the origin, o (defines how much we shrink by)
                - ⊖ the Minkowski erosion operator where A ⊖ B = {x | x + b ∈ A for all b ∈ B} i.e. the set of points where the entire ball B fits inside A, or in this case, the set of all points inside W that are at least δ distance from the flock boundary
            - so 1_{W ⊖ b(o,δ(xᵢ))}(xᵢ) equals 1 if bird is at least δ(xᵢ) from boundary, otherwise 0
            - A(W ⊖ b(o, δ(xᵢ))) is volume (or area, in 2D) of eroded region aka V_eroded in the Python function
        - overall, the equation reads: for each bird, if it is far enough from the boundary that it has a trustworthy NN distance (indicator = 1) contribute a weight of 1/V_eroded
            - on the other hand, if its too close to the boundary (indicator = 0), skip it
            - this V_eroded corrects for the fact that birds deep in the interior have more opportunity to be counted (Hanisch exclusion rule says bird i is only included if border distance is ≥ NN distance, so e.g. a bird sitting 0.5m from boundary only passes if its NN is within 0.5m, whereas interior birds survive the filter for a much wider range of NN distances)
    - empirical NND mean 0.68–1.51m for starlings (table1 B08)
    
    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        interior_mask: (N,) bool or None
        D: (N,) array, distance to border, or None
        delaunay: Delaunay object (from compute_border), or None
        kept_indices: indices of kept tetrahedra (from compute_border), or None 

    Returns:
        nn_dists: (M,) array, included NND values
        weights: (M,) array, Hanisch weights
        mean_nnd: float, weighted mean
        std_nnd: float, weighted std
        min_nnd: float, minimum NND
    """
    N = positions.shape[0]
    tree = cKDTree(positions)

    if interior_mask is not None:
        focal_indices = np.where(interior_mask)[0]
    else:
        focal_indices = np.arange(N)

    # β_i = distance from each bird to boundary of W (inf if unknown)
    all_D = D if D is not None else np.full(N, np.inf)

    # precompute all NN distances for focal birds
    # δ_i = nearest-neighbor distance for each focal bird
    focal_dists, focal_nn = tree.query(positions[focal_indices], k=2) # k=2 because k=1 returns the point itself at distance 0
    focal_delta = focal_dists[:, 1] # (n_focal,) NN distance for each focal bird δ_i
    focal_D = all_D[focal_indices] # (n_focal,) border distance for each focal bird β_i

    # include bird i only if β_i > δ_i (from pseudocode line 5 p296 S94)
    # ensures the NN is inside W, not truncated by the boundary i.e. Hanisch condition = only include if NN closer than border distance
    if D is not None:
        hanisch_mask = (focal_D > 0) & (focal_delta <= focal_D)
    else:
        hanisch_mask = np.ones(len(focal_indices), dtype=bool)

    included_delta = focal_delta[hanisch_mask]

    if len(included_delta) == 0:
        return np.array([]), np.array([]), float('nan'), float('nan'), float('nan')

    # compute V_eroded(δᵢ) = A(W ⊖ b(o, δᵢ)) for each included bird
    # for a observation window W = rectangle with sides a and b, we shrink to a smaller rectangle (a - 2δ)(b - 2δ) (from pseudocode line 5 p296 S94)
    # but for our 3D alpha shape, sum of tet volumes where all vertices are ≥ δ from boundary
    if delaunay is not None and kept_indices is not None and len(kept_indices) > 0:
        kept_simps = delaunay.simplices[kept_indices]

        # for each tet, the minimum border distance across its 4 vertices
        # if min_D(tet) ≥ δ, all vertices are at least δ from boundary, so we count this tet as inside the eroded region W ⊖ b(o, δ)
        vert_D = all_D[kept_simps] # (n_kept, 4)
        
        # NOTE: min D across vertices per tet: if min_D >= δ, all vertices are at least from boundary, so we count this tet as inside the eroded region
        # this is conservative bc tets partially inside the eroded region are excluded entirely. error is negligible when tets are small relative to δ TODO: validate
        tet_min_D = vert_D.min(axis=1) # (n_kept,)

        # tetrahedron volumes via scalar triple product V = |det[a-d, b-d, c-d]| / 6
        tet_vols = np.zeros(len(kept_simps))
        for ti in range(len(kept_simps)):
            pts = positions[kept_simps[ti]]
            a, b, c, d = pts[0], pts[1], pts[2], pts[3]
            tet_vols[ti] = abs(np.dot(a - d, np.cross(b - d, c - d))) / 6.0

        # V_eroded(δ) = Σ vol(tet) for tets with min_D ≥ δ
        # we compute this by sorting tets by min_D descending, taking cumulative sum, then binary search for each δ_i
        sort_order = np.argsort(included_delta)
        sorted_delta = included_delta[sort_order]

        tet_sort = np.argsort(-tet_min_D)
        sorted_tet_min_D = tet_min_D[tet_sort]
        sorted_tet_vols = tet_vols[tet_sort]
        cumvol = np.cumsum(sorted_tet_vols)

        # for each δ_i, find how many tets have min_D ≥ δ_i via searchsorted on negated arrays (since sorted_tet_min_D is descending)
        insert_idx = np.searchsorted(-sorted_tet_min_D, -sorted_delta, side='right')
        v_eroded = np.where(insert_idx > 0, cumvol[np.minimum(insert_idx - 1, len(cumvol) - 1)], 0.0)

        # drop birds where V_eroded roughly 0 (δ_i so large that no tets survive erosion, so the weight 1/V_eroded would be undefined)
        valid = v_eroded > 1e-10
        nn_dists = sorted_delta[valid]
        weights = 1.0 / v_eroded[valid]

        # NOTE: nn_dists and weights are in sorted order with zero-V_eroded birds removed. this is fine for mean/std but means the returned array don't map back to specific bird indices
    else:
        # fallback without alpha-shape geometry is approximate V_eroded(δ) ∝ #{birds with β_i >= δ}, then weight = N / count ∝ 1/V_eroded(δ) TODO: verify
        nn_dists = included_delta
        weights = np.array([N / max(np.sum(all_D >= d), 1) for d in included_delta])

    if len(nn_dists) == 0:
        return nn_dists, weights, float('nan'), float('nan'), float('nan')

    # weighted mean and std using Hanisch weights
    w_norm = weights / weights.sum()
    mean_nnd = float(np.sum(w_norm * nn_dists))
    var_nnd = float(np.sum(w_norm * (nn_dists - mean_nnd) ** 2))
    std_nnd = float(np.sqrt(var_nnd))
    min_nnd = float(nn_dists.min())

    return nn_dists, weights, mean_nnd, std_nnd, min_nnd

# ----

# HARD-SPHERE EXCLUSION ZONE FIT
def hard_sphere_fit(nn_dists, density):
    """
    Fit NND cumulative distribution to hard-sphere model to extract exclusion zone
    - hard-sphere model treats each bird as having an exclusion zone of radius r₀ that no other bird can enter
    - cumulative distribution P>(r) = exp[-A((r/2r₀)³-1) + B((r/2r₀)²-1) - C(r/2r₀-1)] where A = 8φ(1+4φ), B = 18φ², C = 24φ³, φ = (4/3)πr₀³ρ (eqn12 C08)
        - P>(r) is the probability that two nearest neighbors have a mutual distance larger than r
    - fitting this to the empirical NND distribution recovers r₀
    - empirical exclusion zone 2r₀ ≈ 0.38m for starlings (p209,213 B08)

    Args:
        nn_dists: (M,) array
        density: float, birds/m³

    Returns:
        r0: float, exclusion zone radius (meters)
        packing_fraction: float, φ = fraction of volume occupied by exclusion spheres
    """
    if len(nn_dists) < 10 or density <= 0:
        return float('nan'), float('nan')

    # build the empirical survival function P>(r) = 1 - CDF(r) from the data
    # P>(r) = "what fraction of birds have NN farther than r?"
    # sort NN distances smallest to largest, then assign decreasing probabilities: the bird with the smallest NN distance has almost everyone above it (P> ~ 1), the bird with the largest has almost no one above it (P> ~ 0)
    nn_sorted = np.sort(nn_dists)
    M = len(nn_sorted)
    P_greater = 1.0 - np.arange(1, M + 1) / M

    def log_P_model(r, r0):
        # the hard-sphere model from eqn12 in C08 predicts P>(r) for a given r_0
        # we work in log space because P>(r) decays exponentially, so log(P>(r)) is a polynomial in x = r/(2r_0), which is easier to fit

        # φ = packing fraction = volume of one exclusion sphere * density
        # this is what fraction of total volume is occupied by exclusion spheres
        # since each sphere has volume (4/3)πr_0³, and there are ρ birds per m³^3, φ = (4/3)πr_0³ρ
        phi = (4.0 / 3.0) * np.pi * r0 ** 3 * density

        # A, B, C are coefficients from eqn12 in C08 for the hard-sphere nearest-neighbor survival function
        A = 8.0 * phi * (1.0 + 4.0 * phi)
        B = 18.0 * phi ** 2
        C = 24.0 * phi ** 3

        # x = r/(2r_0) = distance measured in units of the exclusion diameter
        # x = 1 means the neighbor is exactly touching the exclusion zone
        # x < 1 is physically impossible (inside the exclusion zone), so we clamp to just above 1
        # x > 1 means the neighbor is outside
        x = r / (2.0 * r0)
        x = np.maximum(x, 1.0 + 1e-10)

        # log(P>(r)) at x = 1 (touching), all three terms vanish so log(P>) = 0, meaning P> = 1 
        # therefore every bird has at least one neighbor beyond the exclusion zone
        # as x grows, the -Ax^3 term dominates and P> drops toward 0.
        return -A * (x ** 3 - 1) + B * (x ** 2 - 1) - C * (x - 1)

    # only fit where P>(r) > 0.01 since the tail (last few percent of birds with very large NN distances) is noisy and would distort the fit
    valid = P_greater > 0.01
    if valid.sum() < 5:
        return float('nan'), float('nan')

    # curve_fit finds the r_0 that makes the theoretical log(P>(r)) best match the empirical log(P>(r))
    # p0=[0.3] = initial guess of 0.3m (close to empirical 0.38m for starlings)
    # bounds=(0.01, 5.0) = r_0 must be between 1cm and 5m
    try:
        popt, _ = curve_fit(log_P_model, nn_sorted[valid], np.log(P_greater[valid]),
                            p0=[0.3], bounds=(0.01, 5.0))
        r0 = popt[0]
        phi = (4.0 / 3.0) * np.pi * r0 ** 3 * density
        return float(r0), float(phi)
    except Exception:
        return float('nan'), float('nan')

# ----

# NND DISTRIBUTION STATISTICS
def nnd_distribution_stats(nn_dists):
    """
    Shape statistics of the NND distribution = characterize the structure of inter-bird spacing
    - skewness = how asymmetric the distribution is
        - Fisher-Pearson skewness = E[((x - μ) / σ)³]
            - NOTE: method mentioned was 2nd derivative of the curve to calculate skewness (p1356 H10), but this seems dubious
        - positive (right-skewed) is expected because birds can't be closer than the hard-sphere exclusion zone but can be arbitrarily far apart, creating a long right tail
        - skewness measured to be +0.36 and +0.39 in two flocks (p1356 H10)
    - peak (mode) = the most common spacing distance
        - frequency distribution of nearest neighbors shows peak near hard sphere of 0.4m (p1356 H10)
    - median = robust central tendency, less sensitive to the right tail than the mean
        - not validated by STARFLAG

    Args:
        nn_dists: (M,) array from nnd_hanisch

    Returns:
        skewness: float, positive = right-skewed
        peak: float, mode of distribution (meters)
        median: float, median NND (meters)
    """
    if len(nn_dists) < 5:
        return float('nan'), float('nan'), float('nan')

    mean = np.mean(nn_dists)
    std = np.std(nn_dists)
    if std < 1e-10:
        return 0.0, float(mean), float(mean)

    # Fisher-Pearson skewness = E[((x - μ) / σ)^3]
    # positive = right tail longer (expected, since birds can't be closer than hard sphere but can be arbitrarily far, so distribution is right-skewed)
    skewness = float(np.mean(((nn_dists - mean) / std) ** 3))

    # mode via histogram (peak of distribution, expected near hard sphere radius)
    counts, edges = np.histogram(nn_dists, bins=max(10, len(nn_dists) // 20))
    peak_bin = np.argmax(counts)
    peak = float(0.5 * (edges[peak_bin] + edges[peak_bin + 1]))

    median = float(np.median(nn_dists))

    return skewness, peak, median

# ----

# ANISOTROPY FACTOR
def anisotropy_factor(positions, velocities, interior_mask=None, D=None):
    """
    Anisotropy factor γ = measures whether nearest neighbors are distributed isotropically (evenly) around each bird or concentrated along specific directions
    - for each nearest neighbor vector, we can build projection matrix Mᵢ_ab = uᵢ_a uᵢ_b (eqn7 C08) (tensor notation, where a,b = x,y,z)
    - average NN direction matrix M_ab = (1/N) Σᵢ uᵢ_a × uᵢ_b (eqn9 C08) is average of Mᵢ_ab over all neighbors in system
    - this M_ab projects along average direction of the nearest neighbor
    - eigenvector w corresponding to smallest eigenvalue of M_ab is direction along which one is least likely to find animal's nearest neighbor
    - V is global velocity i.e. mean velocity of all birds
    - anisotropy factor γ = (V_a w_a)² aka (V · w)² (eqn10 C08) lives on interval [0,1]
    - close to 1 indicates direction of minimal crowding is almost parallel to velocity
    - close to 0 indicates direction of minimal crowding is orthogonal to the velocity
    - γ = 1/3 for system with no anisotropy(eqn11 C08)
    - γ >> 1/3 means there is correlation between global velocity and direction of minimal crowding i.e. birds avoid having nearest-neighbor along the velocity direction i.e. direction of motion
    - starlings were found to have values significantly higher than 1/3 (p243 C08)
    - uses simple Hanisch border correction = a neighbor is only included if closer than the focal bird's distance to nearest point on border of flock (p240-241 C08)

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        velocities: (N, 3) array, bird velocities
        interior_mask: (N,) bool or None, True for interior birds
        D: (N,) array or None, distance to border per bird

    Returns:
        gamma: float in [0, 1], anisotropy factor
    """
    N = positions.shape[0]
    if N < 3:
        return float('nan')

    tree = cKDTree(positions)

    # focal points = interior only (border excluded)
    if interior_mask is not None:
        focal_indices = np.where(interior_mask)[0]
    else:
        focal_indices = np.arange(N)

    if len(focal_indices) == 0:
        return float('nan')

    # mean flock velocity direction V
    mean_vel = np.mean(velocities, axis=0)
    V = mean_vel / np.maximum(np.linalg.norm(mean_vel), 1e-6) # unit vector

    # collect unit vectors from each focal bird to its nearest neighbor
    nn_unit_vectors = []
    for i in focal_indices:
        dists, indices = tree.query(positions[i], k=2) # k=2 because k=1 is self
        nn_idx = indices[1] # nearest neighbor index
        nn_dist = dists[1] # distance to nearest neighbor

        # Hanisch correction = skip if nearest-neighbor is further than distance to border
        if D is not None and D[i] > 0 and nn_dist > D[i]:
            continue

        diff = positions[nn_idx] - positions[i] # vector from bird to its nearest-neighbor
        norm = np.linalg.norm(diff)
        if norm < 1e-10:
            continue
        nn_unit_vectors.append(diff / norm) # unit direction to nearest-neighbor

    if len(nn_unit_vectors) < 3:
        return float('nan')

    nn_unit_vectors = np.array(nn_unit_vectors) # (M, 3)

    # average nearest-neighbor direction matrix M (eqn9 C08)
    M = np.einsum('ia,ib->ab', nn_unit_vectors, nn_unit_vectors) / len(nn_unit_vectors) # (3, 3)

    # eigenvector of smallest eigenvalue = direction of minimal NN crowding
    eigenvalues, eigenvectors = np.linalg.eigh(M) # ascending order
    w = eigenvectors[:, 0] # smallest eigenvalue eigenvector

    # γ = (V_a w_a)² aka (V · w)² (eqn10 C08)
    return float(np.dot(V, w) ** 2)


# ----

# FLOCK SHAPE
def flock_shape(positions, interior_mask=None, D=None, border_mask=None, delaunay=None, kept_indices=None, boundary_face_verts=None):
    """
    Flock dimensions and aspect ratios
    - axis directions (p246 C08)
        1. fit plane P to 3D points (this is PCA, use direction of minimum variance)
            - axis of I₁ = direction orthogonal to the plane
        2. project all points onto P and fit the new 2D set of projected points to a line l
            - axis of I₂ = line on surface P that is orthogonal to the line l
            - axis of I₃ = the line l itself
    - dimensions of flock along each axis (p246–247 C08)
        - dimensions go I₁ < I₂ < I₃
        - I₁ = diameter of largest sphere entirely contained in the set 
            - radius of largest sphere centered on a given point and contained entirely within the boundary of the flock = smallest distance between that inner point to the outer boundary
            - I₁ ≈ 2 * the maximum of all these "smallest distances"
        - I₂ = diameter of largest disc on P entirely contained within boundary of flock
            - same principle as I₁ but in 2D i.e. I₂ ≈ 2 * max of smallest distances between interior points and nearest boundary edges
        - I₃ = maximal extension along l = take all birds, project their positions onto axis of I₃, look for furthest bird in either direction and take the difference
    - empirical I₂/I₁ = 2.8 ± 0.4, I₃/I₁ = 5.6 ± 1.0 for starlings (p205 B08)

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        interior_mask: (N,) bool or None
        D: (N,) array, distance to border, or None
        border_mask: (N,) bool or None, True for border birds
        delaunay: Delaunay object (from compute_border), or None
        kept_indices: indices of kept tetrahedra (from compute_border), or None
        boundary_face_verts: tuple (fv_a, fv_b, fv_c) from distance_to_border, or None

    Returns:
        dimensions: (3,) array, [I₁, I₂, I₃] sorted ascending
        aspect_ratios: (3,) array, [1, I₂/I₁, I₃/I₁]
        axes: (3, 3) array, principal axes as rows (shortest, intermediate, longest)
    """
    N = positions.shape[0]
    if N < 4:
        return np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0]), np.eye(3)

    com = np.mean(positions, axis=0)
    centered = positions - com

    # PCA to find principal axes
    # eigenvectors of covariance matrix give principal axes
    # eigh returns eigenvalues in ascending order, so eigenvectors[:,0] has the smallest variance i.e. the normal to the fitted plane P i.e. axis of I_1
    cov = (centered.T @ centered) / N
    eigenvalues, eigenvectors = np.linalg.eigh(cov) # ascending order

    axis_1 = eigenvectors[:, 0] # shortest spread = normal to fitted plane P = axis of I_1
    axis_2 = eigenvectors[:, 1] # intermediate = axis of I_2
    axis_3 = eigenvectors[:, 2] # longest spread = axis of I_3

    # I_1: for each interior point, D_i is the distance to the nearest boundary face i.e. the radius of the largest sphere centered on that point that fits inside the flock
    # we also check tet centroids as candidate centers since the true inscribed sphere center could lie between data points
    if D is not None and interior_mask is not None and np.any(interior_mask) and delaunay is not None and kept_indices is not None:
        # candidate 1 = interior data points, D already computed by distance_to_border
        interior_D = D[interior_mask]
        best_r = np.max(interior_D) if len(interior_D) > 0 else 0.0

        # add tetrahedron centroids as candidates
        kept_simps = delaunay.simplices[kept_indices]
        tet_centroids = np.mean(positions[kept_simps], axis=1)  # (n_kept, 3)

        # candidate 2 = tet centroids, distance to nearest boundary face (not to nearest border vertex, which would overestimate)
        if len(tet_centroids) > 0 and boundary_face_verts is not None:
            fv_a, fv_b, fv_c = boundary_face_verts
            centroid_D = _min_distance_to_faces(tet_centroids, fv_a, fv_b, fv_c)
            best_r = max(best_r, np.max(centroid_D))

        I1 = 2.0 * best_r
    else: # fallback
        I1 = 2.0 * np.sqrt(max(eigenvalues[0], 1e-10))

    # I_2: project all points onto plane P, build 2D α-shape, find boundary edges
    # then find the candidate center (interior point or triangle centroid) with the greatest distance to the nearest boundary edge
    proj_2d = centered @ np.column_stack([axis_2, axis_3]) # (N, 2)

    try:
        # 2D alpha-shape: Delaunay triangulation, filter by circumradius
        tri_2d = Delaunay(proj_2d)
        simplices_2d = tri_2d.simplices # (n_tri, 3)

        # circumradius for each triangle = (product of side lengths) / (4 * area)
        all_pts2 = proj_2d[simplices_2d] # (n_tri, 3, 2)
        a2, b2, c2 = all_pts2[:, 0], all_pts2[:, 1], all_pts2[:, 2] # each (n_tri, 2)
        sa = np.linalg.norm(b2 - c2, axis=1) # (n_tri,)
        sb = np.linalg.norm(a2 - c2, axis=1)
        sc = np.linalg.norm(a2 - b2, axis=1)
        area2 = np.abs(np.cross(b2 - a2, c2 - a2)) / 2.0 # 2D cross returns scalar per row
        cr_2d = np.where(area2 > 1e-15, (sa * sb * sc) / (4.0 * area2), np.inf)

        # auto alpha = 2 * mean NND of 2D points
        tree_2d = cKDTree(proj_2d)
        dists_2d, _ = tree_2d.query(proj_2d, k=2)
        alpha_2d = 2.0 * np.mean(dists_2d[:, 1])

        # remove triangles spanning gaps/voids (circumradius > alpha)
        kept_2d = cr_2d < alpha_2d
        if kept_2d.sum() == 0:
            kept_2d = np.ones(len(simplices_2d), dtype=bool)
        kept_simplices_2d = simplices_2d[kept_2d]

        # boundary edges = edges belonging to exactly one kept triangle (same logic as 3D boundary faces in distance_to_border)
        sorted_2d = np.sort(kept_simplices_2d, axis=1) # (n_kept_2d, 3)
        edge_idx = np.array([[0,1], [0,2], [1,2]])
        all_edges = sorted_2d[:, edge_idx].reshape(-1, 2) # (n_kept_2d*3, 2)
        edge_keys = all_edges[:, 0] * (N + 1) + all_edges[:, 1]
        unique_keys, counts = np.unique(edge_keys, return_counts=True)
        boundary_key_set = unique_keys[counts == 1]
        boundary_edge_mask = np.isin(edge_keys, boundary_key_set)
        boundary_edges_arr = all_edges[boundary_edge_mask] # (n_boundary, 2)
        border_mask_2d = np.zeros(N, dtype=bool)
        border_mask_2d[np.unique(boundary_edges_arr.ravel())] = True

        # interior in 2D = interior in 3D AND not on 2D boundary
        if interior_mask is not None:
            interior_2d_idx = np.where(interior_mask & ~border_mask_2d)[0]
        else:
            interior_2d_idx = np.where(~border_mask_2d)[0]

        if len(interior_2d_idx) > 0 and len(boundary_edges_arr) > 0:
            # point-to-edge distance = project point onto edge, clamp t to [0,1]
            edge_a = proj_2d[boundary_edges_arr[:, 0]] # (n_boundary, 2)
            edge_b = proj_2d[boundary_edges_arr[:, 1]] # (n_boundary, 2)
            ab = edge_b - edge_a # (n_edges, 2)
            ab_sq = np.sum(ab * ab, axis=-1) # (n_edges,)

            # vectorized min distance from multiple points to all boundary edges at once
            def min_dist_to_edges_batch(points):
                # points: (M, 2), edge_a/edge_b/ab/ab_sq already defined
                # returns: (M,) min distance from each point to nearest edge
                ap = points[:, np.newaxis, :] - edge_a[np.newaxis, :, :] # (M, n_edges, 2)
                t = np.sum(ap * ab[np.newaxis, :, :], axis=-1) / np.maximum(ab_sq[np.newaxis, :], 1e-15) # (M, n_edges)
                t = np.clip(t, 0.0, 1.0)
                closest = edge_a[np.newaxis, :, :] + t[:, :, np.newaxis] * ab[np.newaxis, :, :] # (M, n_edges, 2)
                dists = np.linalg.norm(points[:, np.newaxis, :] - closest, axis=-1) # (M, n_edges)
                return dists.min(axis=1) # (M,)

            # candidate 1: interior data points
            interior_pts = proj_2d[interior_2d_idx] # (n_int, 2)
            int_dists = min_dist_to_edges_batch(interior_pts)
            max_d = int_dists.max() if len(int_dists) > 0 else 0.0

            # candidate 2: centroids of kept 2D triangles
            kept_tri_centroids = np.mean(proj_2d[kept_simplices_2d], axis=1) # (n_kept_2d, 2)
            if len(kept_tri_centroids) > 0:
                cent_dists = min_dist_to_edges_batch(kept_tri_centroids)
                max_d = max(max_d, cent_dists.max())

            I2 = 2.0 * max_d
        else:
            I2 = 2.0 * np.sqrt(max(eigenvalues[1], 1e-10))

    except Exception:
        I2 = 2.0 * np.sqrt(max(eigenvalues[1], 1e-10))

    # I_3 = total extent along longest axis = difference between farthest birds in both directions
    proj_3 = centered @ axis_3
    I3 = proj_3.max() - proj_3.min()

    # sort ascending and compute ratios I_2/I_1 and I_3/I_1
    dims = np.sort([I1, I2, I3])
    if dims[0] > 1e-6:
        aspect_ratios = dims / dims[0]
    else:
        aspect_ratios = np.array([1.0, 1.0, 1.0])

    axes = np.array([axis_1, axis_2, axis_3])
    return dims, aspect_ratios, axes

# ----

# BALANCE SHIFT
def balance_shift(positions, velocities):
    """
    Front-back of flock density asymmetry 
    - relative difference of position of COM and geometric center of flock along the direction of motion (divided by the length of the axis)
    - BS = (COM - GC) · V̂ / L_V where COM = center of mass, GC = geometric center of bounding box, V̂ = unit flock velocity, L_V = flock extent along V̂.
    - positive = higher frontal density
    - empirical values ranged from -0.10 to 0.50 (table1 B08, table2 H10)

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        velocities: (N, 3) array, bird velocities

    Returns:
        bs: float, balance shift
    """
    # V^ = unit mean velocity (flock flight direction)
    mean_vel = np.mean(velocities, axis=0)
    V_hat = mean_vel / np.maximum(np.linalg.norm(mean_vel), 1e-6)

    # COM = center of mass (mean position)
    com = np.mean(positions, axis=0)

    # GC along V^ = midpoint of bounding box projected onto flight direction i.e. (max projection + min projection) / 2
    projections = positions @ V_hat
    gc_along_V = 0.5 * (projections.min() + projections.max())

    # L_V = flock extent along V^
    L_V = projections.max() - projections.min()
    if L_V < 1e-6:
        return 0.0

    # BS = how far COM is shifted forward relative to geometric center normalized by flock extent
    com_proj = com @ V_hat
    bs = (com_proj - gc_along_V) / L_V
    return float(bs)

# ----

# ORIENTATION PARAMETERS
def orientation_parameters(positions, velocities):
    """
    Three dot products characterizing flock orientation relative to gravity and velocity 
    - formulae use I₁ = axis of smallest variance of flock, G = gravity direction, V unit mean velocity of birds (table1 B08, table2 H10)
    - |I₁·G| = how parallel the flock's shortest dimension is to gravity, i.e. how parallel flock's plane is to the ground
        - empirical was 0.93 ± 0.04 with a range of 0.89–0.99
    - |V·G| = how parallel the flight path is to the ground
        - empirical was 0.13 ± 0.05 with a range of 0.06–0.27
    - |V·I₁| = how parallel flock's shortest dimension is to flight path
        - empirical was 0.19 ± 0.08 with a range of 0.06–0.41

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        velocities: (N, 3) array, bird velocities

    Returns:
        I1_dot_G: float in [0, 1]
        V_dot_G: float in [0, 1]
        V_dot_I1: float in [0, 1]
    """
    N = positions.shape[0]
    if N < 4:
        return float('nan'), float('nan'), float('nan')

    # I_1 = shortest PCA axis = eigenvector of smallest eigenvalue = normal to flock plane
    centered = positions - np.mean(positions, axis=0)
    cov = (centered.T @ centered) / N
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    I1 = eigenvectors[:, 0] # smallest eigenvalue

    # gravity direction (upward in z-up coordinate system)
    G = np.array([0.0, 0.0, 1.0])

    # mean velocity direction
    mean_vel = np.mean(velocities, axis=0)
    V = mean_vel / np.maximum(np.linalg.norm(mean_vel), 1e-6)

    return float(np.abs(I1 @ G)), float(np.abs(V @ G)), float(np.abs(V @ I1))


# ----

# BEARING ANGLE DISTRIBUTION
def bearing_angle_distribution(positions, velocities, interior_mask=None, n_bins=9):
    """
    Distribution of the angles between each bird's heading and the direction to its nearest neighbor
    - cos(θ) where θ = angle between forward direction eₓ and vector to NN
        - cos(θ) = +1: NN straight ahead
        - cos(θ) = 0: NN at side
        - cos(θ) = -1: NN behind
    - starlings have nearest-neighbors predominantly at the sides (cos ≈ 0), not ahead or behind (p1356 H10)
        - an isotropic (neighbors equally likely in all directions) baseline would have P(cos(θ)) = 0.5 i.e. every value of cos(θ) equally likely

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        velocities: (N, 3) array, bird velocities
        interior_mask: (N,) bool or None, True for interior birds. if None, computed via compute_border
        n_bins: int, number of bins for cos(θ) histogram

    Returns:
        bin_centers: (n_bins,) array, cos(θ) bin centers from -1 to +1
        probabilities: (n_bins,) array, normalized probability per bin
        cos_values: (M,) array, raw cos(θ) values for all interior birds
    """
    N = positions.shape[0]
    if N < 3:
        return np.array([]), np.array([]), np.array([])

    # restrict to interior birds to avoid border artifacts where edge birds artificially lack neighbors in certain directions
    if interior_mask is None:
        _, interior_mask, _, _ = compute_border(positions)
    interior_idx = np.where(interior_mask)[0]

    if len(interior_idx) < 3:
        return np.array([]), np.array([]), np.array([])

    # e^_x = unit heading (flight direction) for each interior bird
    int_vel = velocities[interior_idx]
    int_pos = positions[interior_idx]
    speeds = np.linalg.norm(int_vel, axis=-1, keepdims=True)
    headings = int_vel / np.maximum(speeds, 1e-6)

    # find NN among ALL birds (not just interior) for each interior bird
    tree = cKDTree(positions)
    dists, indices = tree.query(int_pos, k=2) # k=2 because k=1 returns the point itself
    nn_indices = indices[:, 1]

    # unit vector from bird i toward its NN
    toward_nn = positions[nn_indices] - int_pos
    toward_nn_dist = np.linalg.norm(toward_nn, axis=-1, keepdims=True)
    toward_nn_unit = toward_nn / np.maximum(toward_nn_dist, 1e-6)

    # cos(θ) = (heading êₓ) dot (directionto NN)
    # +1 = NN directly ahead, 0 = NN at side, -1 = NN directly behind
    cos_values = np.sum(headings * toward_nn_unit, axis=-1)

    # histogram over [-1, +1] to get bearing angle distribution
    bin_edges = np.linspace(-1.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    counts, _ = np.histogram(cos_values, bins=bin_edges)
    total = counts.sum()
    probabilities = counts / total if total > 0 else counts.astype(float)

    return bin_centers, probabilities, cos_values


# ----

# VOLUME VIA VOXELIZATION
def voxel_volume(positions, cell_size=None):
    """
    Flock volume via voxelization
    - voxelization = mapping position of individuals on a cubic lattice and counting occupied lattice cells (p1354 H10)
        - cell size = average of nearest neighbor distances
        - count occupied cells, volume = n_occupied * cell_size³
    - this avoids the convex hull overestimation and thus works for non-convex shapes

    Args:
        positions: (N, 3) array, bird positions in 3D space (meters)
        cell_size: float or None. if None, uses mean distance to nearest neighbor.

    Returns:
        volume: float, m³
        n_occupied: int, number of occupied voxels
        cell_size_used: float, cell size in meters
    """
    N = positions.shape[0]
    if N < 2:
        return 0.0, 0, 0.0

    # default cell size = mean NND (so each bird roughly occupies one cell)
    if cell_size is None:
        tree = cKDTree(positions)
        dists, _ = tree.query(positions, k=2)
        cell_size = float(np.mean(dists[:, 1]))

    if cell_size < 1e-6:
        return 0.0, 0, 0.0

    # quantize bird positions to grid cell indices
    grid_indices = np.floor(positions / cell_size).astype(np.int64)

    # count unique occupied cells
    # pack 3 ints (ix, iy, iz) into a single value for fast uniqueness check
    mins = grid_indices.min(axis=0)
    shifted = grid_indices - mins
    span = shifted.max(axis=0) + 1
    keys = shifted[:, 0] * (span[1] * span[2]) + shifted[:, 1] * span[2] + shifted[:, 2]
    n_occupied = len(np.unique(keys))

    volume = n_occupied * cell_size ** 3 # volume = number of occupied voxels * volume per voxel
    return float(volume), int(n_occupied), float(cell_size)


# ---- 
# TEMPORAL METRICS (require frame sequences)

def neighbor_stability(positions_seq, times, M_values=(4, 6, 10)):
    """
    Neighbor stability over time
    - Q_M(t) = (1/N) Σᵢ Mᵢ(t) / M where Mᵢ(t) = number of bird i's M nearest neighbors at t₀ that are still its neighbor at time t (eqn1 H15)
    - Q₆, the average fraction of each bird's 6 nearest neighbors from t_0 still there at time t, decreases monotonically from 1.0 (fig2b H15)
    - NOTE: bird identity = array index, which is consistent across all frames in this simulation (no reordering, addition, or removal of birds occurs between timesteps)

    Args:
        positions_seq: list of (N, 3) arrays, one per frame
        times: (n_frames,) array, time in seconds per frame
        M_values: tuple of ints, neighborhood sizes to measure

    Returns:
        time_offsets: (n_frames-1,) array, time elapsed since first frame
        Q: dict mapping M -> (n_frames-1,) array of Q_M values
    """
    n_frames = len(positions_seq)
    N = positions_seq[0].shape[0]

    if n_frames < 2 or N < max(M_values) + 1:
        return np.array([]), {}

    # find M-nearest neighbors at t_0 for each bird
    tree_0 = cKDTree(positions_seq[0])
    max_M = max(M_values)
    _, nn_0 = tree_0.query(positions_seq[0], k=max_M + 1) # k = max_M + 1 because k=1 is the point itself
    nn_0 = nn_0[:, 1:] # (N, max_M), strip self

    # store NN sets at t_0 for each neighborhood size M
    nn_sets_0 = {}
    for M in M_values:
        nn_sets_0[M] = [set(nn_0[i, :M]) for i in range(N)]

    time_offsets = times[1:] - times[0]
    Q = {M: np.zeros(n_frames - 1) for M in M_values}

    for fi in range(1, n_frames):
        # find M-nearest neighbors at time t_0 + t
        tree_t = cKDTree(positions_seq[fi])
        _, nn_t = tree_t.query(positions_seq[fi], k=max_M + 1)
        nn_t = nn_t[:, 1:]

        for M in M_values:
            # Q_M = average fraction of original neighbors still present
            # M_i(t)/M = |neighbors_at_t0 ∩ neighbors_at_t| / M for bird i
            overlap_sum = 0.0
            for i in range(N):
                current_set = set(nn_t[i, :M])
                overlap_sum += len(nn_sets_0[M][i] & current_set) / M
            Q[M][fi - 1] = overlap_sum / N

    return time_offsets, Q


def group_level_diffusion(positions_seq, times):
    """
    Group level diffusion = degree to which individuals move through the flock relative to each other while simultaneously the group as a whole is traveling forward
    - measured as mean-square displacement in the center-of-mass frame (subtracting COM removes bulk flock translation, isolating internal rearrangement)
    - δr²(t) = (1/N) Σᵢ [rᵢ(t₀+t) - rᵢ(t₀)]² where rᵢ(t) = pᵢ(t) - R_CM(t) is position in the COM frame (eqn2 H15)
    - fit power law δr²(t) = D * t^α (p6 H15) to extract diffusion coefficient D and exponent α
    - empirically α ≈ 1.70 (super-diffusive i.e. birds actively rearrange) (p7 H15)
    - empirically D in range 3.5–3.9 (fig3 H15)
    - NOTE: bird identity = array index, which is consistent across all frames in this simulation (no reordering, addition, or removal of birds occurs between timesteps)

    Args:
        positions_seq: list of (N, 3) arrays, one per frame
        times: (n_frames,) array, time in seconds per frame

    Returns:
        time_offsets: (n_frames-1,) array
        msd: (n_frames-1,) array, mean-square displacement in m²
        alpha: float, diffusion exponent from power-law fit
        D: float, diffusion coefficient from power-law fit
    """
    n_frames = len(positions_seq)
    N = positions_seq[0].shape[0]

    if n_frames < 3 or N < 2:
        return np.array([]), np.array([]), float('nan'), float('nan')

    # r_i(t_0) = position of bird i in the COM frame at the reference time
    com_0 = np.mean(positions_seq[0], axis=0)
    r_0 = positions_seq[0] - com_0 # (N, 3)

    time_offsets = times[1:] - times[0]
    msd = np.zeros(n_frames - 1)

    for fi in range(1, n_frames):
        # r_i(t) = position of bird i in the COM frame at time t
        # subtracting COM removes bulk flock translation, isolating internal rearrangement (diffusion within the flock)
        com_t = np.mean(positions_seq[fi], axis=0)
        r_t = positions_seq[fi] - com_t
        displacements = r_t - r_0 # (N, 3)
        msd[fi - 1] = np.mean(np.sum(displacements ** 2, axis=-1)) # δr^2(t) = mean squared displacement across all birds

    # power-law fit is log(δr²) = log(D) + α log(t)
    # α = 1: normal diffusion
    # α > 1: super-diffusive (birds actively rearrange)
    # α < 1: sub-diffusive (birds are caged by neighbors)
    valid = (time_offsets > 0) & (msd > 0)
    if valid.sum() < 3:
        return time_offsets, msd, float('nan'), float('nan')

    log_t = np.log(time_offsets[valid])
    log_msd = np.log(msd[valid])

    try:
        coeffs = np.polyfit(log_t, log_msd, 1)
        alpha = float(coeffs[0]) # slope = exponent
        D = float(np.exp(coeffs[1])) # intercept = log(D)
    except Exception:
        alpha, D = float('nan'), float('nan')

    return time_offsets, msd, alpha, D