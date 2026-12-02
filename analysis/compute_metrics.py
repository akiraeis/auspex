"""
compute_metrics.py = compute flock metrics from saved simulation run
"""

import sys
import os
import argparse
import numpy as np
from metrics_lib import (
    compute_border, distance_to_border, alpha_shape_volume,
    polarization, velocity_correlation, speed_correlation,
    correlation_length, anisotropy_factor,
    nnd_hanisch, hard_sphere_fit,
    flock_shape, angular_momentum,
    flock_linear_size,
    balance_shift, orientation_parameters, voxel_volume,
    bearing_angle_distribution, nnd_distribution_stats,
    neighbor_stability, group_level_diffusion,
)
from empirical_refs import reference_values as STARFLAG_REFS

# what metrics to be plotted
PLOT_METRICS = [
    ('polarization',    'Polarization',      'polarization'),
    ('nnd_mean',        'NND mean (m)',       'nnd_mean'),
    ('aspect_I2_I1',    'I2/I1',             'aspect_I2_I1'),
    ('aspect_I3_I1',    'I3/I1',             'aspect_I3_I1'),
    ('balance_shift',   'Balance shift',      'balance_shift'),
    ('angular_momentum','Angular momentum',   None),
]
# each tuple: (results_key, ylabel, STARFLAG_key_or_None)

# every key compute_frame_metrics returns is defined here, so other locations can't drift out of sync with the real return dict
METRIC_KEYS = [
    'n_birds', 'n_interior', 'n_border',
    'polarization', 'angular_momentum',
    'nnd_mean', 'nnd_std', 'nnd_min',
    'I1', 'I2', 'I3', 'aspect_I2_I1', 'aspect_I3_I1',
    'anisotropy', 'linear_size', 'alpha_volume',
    'xi_velocity', 'xi_speed', 'xi_over_L',
    'balance_shift', 'I1_dot_G', 'V_dot_G', 'V_dot_I1',
    'voxel_volume', 'voxel_n_cells', 'voxel_cell_size', 'density',
    'exclusion_zone_r0', 'bearing_side_fraction',
    'nnd_skewness', 'nnd_peak', 'nnd_median',
]

def compute_frame_metrics(positions, velocities):
    """
    Compute all metrics for one frame
    
    Args:
        positions: (N, 3) bird positions in meters
        velocities: (N, 3) bird velocities in m/s

    Returns:
        dict: metric values
    """

    # guard to skip degenerate flocks (e.g. birds landed/roosted on a flat surface) return NaNs so the caller can skip this frame instead of crashing
    # this is bc when the flock collapses to a plane or line, its extent in some axis = 0, so Delaunay can't triangulate coplanar points, and structural metrics are undefined
    extent = positions.max(axis=0) - positions.min(axis=0)
    n_alive = len(positions)
    if np.min(extent) < 0.5 or n_alive < 10:
        return {k: float('nan') for k in METRIC_KEYS}

    N = positions.shape[0]
    results = {'n_birds': N}

    # border detection and distance
    border_mask, interior_mask, kept_tetra, delaunay = compute_border(positions)
    D, boundary_face_verts = distance_to_border(positions, border_mask, interior_mask, kept_tetra, delaunay)
    results['n_interior'] = int(interior_mask.sum())
    results['n_border'] = int(border_mask.sum())

    # polarization
    results['polarization'] = polarization(velocities)

    # angular momentum [T13]
    results['angular_momentum'] = angular_momentum(positions, velocities)

    # NND with weighted Hanisch
    nn_dists, nn_weights, nnd_mean, nnd_std, nnd_min = nnd_hanisch(positions, interior_mask, D, delaunay, kept_tetra)
    results['nnd_mean'] = nnd_mean
    results['nnd_std'] = nnd_std
    results['nnd_min'] = nnd_min

    # flock shape / aspect ratios
    dims, aspect_ratios, axes = flock_shape(positions, interior_mask, D, border_mask, delaunay, kept_tetra, boundary_face_verts)
    results['I1'] = float(dims[0])
    results['I2'] = float(dims[1])
    results['I3'] = float(dims[2])
    results['aspect_I2_I1'] = float(aspect_ratios[1])
    results['aspect_I3_I1'] = float(aspect_ratios[2])

    # anisotropy
    results['anisotropy'] = anisotropy_factor(positions, velocities, interior_mask, D)

    # flock size
    L = flock_linear_size(positions)
    results['linear_size'] = L

    # volume via alpha-shape (for cross-validation)
    alpha_vol = alpha_shape_volume(positions, kept_tetra, delaunay)
    results['alpha_volume'] = alpha_vol

    # correlation functions
    r_vel, C_vel = velocity_correlation(positions, velocities)
    r_spd, C_spd = speed_correlation(positions, velocities)
    xi_vel = correlation_length(r_vel, C_vel)
    xi_spd = correlation_length(r_spd, C_spd)
    results['xi_velocity'] = xi_vel
    results['xi_speed'] = xi_spd
    results['xi_over_L'] = xi_vel / L if L > 0 and not np.isnan(xi_vel) else float('nan')

    # balance shift
    results['balance_shift'] = balance_shift(positions, velocities)

    # orientation parameters 
    I1G, VG, VI1 = orientation_parameters(positions, velocities)
    results['I1_dot_G'] = I1G
    results['V_dot_G'] = VG
    results['V_dot_I1'] = VI1

    # volume via voxelization 
    vox_vol, vox_n, vox_cell = voxel_volume(positions)
    results['voxel_volume'] = vox_vol
    results['voxel_n_cells'] = vox_n
    results['voxel_cell_size'] = vox_cell

    # density from voxel volume
    density = N / vox_vol if vox_vol > 1e-6 else float('nan')
    results['density'] = density

    # hard-sphere exclusion zone fit
    if len(nn_dists) > 10 and not np.isnan(density):
        r0, packing = hard_sphere_fit(nn_dists, density)
        results['exclusion_zone_r0'] = r0
    else:
        results['exclusion_zone_r0'] = float('nan')

    # bearing angle distribution
    bear_centers, bear_probs, bear_cos = bearing_angle_distribution(positions, velocities, interior_mask)
    results['bearing_side_fraction'] = float(bear_probs[len(bear_probs)//3 : 2*len(bear_probs)//3].sum()) if len(bear_probs) > 0 else float('nan')

    # NND distribution shape
    if len(nn_dists) > 5:
        nnd_skew, nnd_peak, nnd_median = nnd_distribution_stats(nn_dists)
        results['nnd_skewness'] = nnd_skew
        results['nnd_peak'] = nnd_peak
        results['nnd_median'] = nnd_median
    else:
        results['nnd_skewness'] = float('nan')
        results['nnd_peak'] = float('nan')
        results['nnd_median'] = float('nan')

    # check that the real dict matches the key list
    assert set(results.keys()) == set(METRIC_KEYS), \
        f"METRIC_KEYS out of sync: missing {set(results.keys()) - set(METRIC_KEYS)}, " \
        f"extra {set(METRIC_KEYS) - set(results.keys())}"
    
    return results

# compare simulation values to the empirical targets/ranges defined in the table
def compare(val, ref, name):
    if isinstance(val, float) and np.isnan(val):
        return f"  {name:30s} = NaN"
    if ref is None:
        return f"  {name:30s} = {val:.4f}"
    if isinstance(ref, dict):
        target = ref['target']
        rng = ref['range']
        if rng is not None:
            lo, hi = rng
            status = "OK" if lo <= val <= hi else "OUTSIDE"
            target_str = f", ref: {target:.3f}" if target is not None else ""
            return f"  {name:30s} = {val:.4f}  {status} ({lo}–{hi}{target_str})"
        elif target is not None:
            return f"  {name:30s} = {val:.4f}  (ref: {target:.3f})"
        else:
            return f"  {name:30s} = {val:.4f}"
    return f"  {name:30s} = {val:.4f}"

# print results
def print_results(results, frame_idx=None):
    header = f"Frame {frame_idx}" if frame_idx is not None else "Metrics"
    print(f"\n{'=' * 60}")
    print(f"  {header}  (N={results['n_birds']}, interior={results['n_interior']}, border={results['n_border']})")
    print(f"{'=' * 60}")

    def metric(key, name, ref_key=None):
        val = results.get(key, float('nan'))
        ref = STARFLAG_REFS.get(ref_key or key, None)
        return compare(val, ref, name)
    
    print("  -- global dynamics --")
    print(metric('polarization', 'Polarization phi', 'polarization'))
    print(f"  {'Angular momentum':30s} = {results.get('angular_momentum', float('nan')):.4f}")

    print("  -- spacing --")
    print(metric('nnd_mean', 'NND mean (m)', 'nnd_mean'))
    print(f"  {'NND std (m)':30s} = {results.get('nnd_std', float('nan')):.4f}")
    print(f"  {'NND min (m)':30s} = {results.get('nnd_min', float('nan')):.4f}")
    print(f"  {'NND peak (m)':30s} = {results.get('nnd_peak', float('nan')):.4f}")
    print(metric('nnd_skewness', 'NND skewness', 'nnd_skewness'))
    print(metric('exclusion_zone_r0', 'Exclusion zone r0 (m)', 'exclusion_zone_r0'))

    print("  -- shape & orientation --")
    print(metric('aspect_I2_I1', 'Aspect I2/I1', 'aspect_I2_I1'))
    print(metric('aspect_I3_I1', 'Aspect I3/I1', 'aspect_I3_I1'))
    print(metric('anisotropy', 'Anisotropy gamma', 'anisotropy'))
    print(metric('balance_shift', 'Balance shift', 'balance_shift'))
    print(metric('I1_dot_G', '|I1.G|', 'I1_dot_G'))
    print(metric('V_dot_G', '|V.G|', 'V_dot_G'))
    print(metric('V_dot_I1', '|V.I1|', 'V_dot_I1'))
    print(metric('bearing_side_fraction', 'Bearing side fraction', 'bearing_side_fraction'))

    print("  -- correlations --")
    print(f"  {'Linear size L (m)':30s} = {results.get('linear_size', float('nan')):.1f}")
    print(f"  {'velocity corr. length (m)':30s} = {results.get('xi_velocity', float('nan')):.4f}")
    print(f"  {'speed corr. length (m)':30s} = {results.get('xi_speed', float('nan')):.4f}")
    print(metric('xi_over_L', 'xi/L', 'xi_over_L'))

    print("  -- volume/density --")
    print(f"  {'Voxel volume (m3)':30s} = {results.get('voxel_volume', float('nan')):.1f}")
    print(f"  {'Alpha volume (m3)':30s} = {results.get('alpha_volume', float('nan')):.1f}")
    print(f"  {'Density (birds/m3)':30s} = {results.get('density', float('nan')):.4f}")

# plot metrics based on what is included in the PLOT_METRICS
def plot_time_series(all_results, frame_times, save_path=None):
    import matplotlib.pyplot as plt

    n = len(PLOT_METRICS)
    cols = 2
    rows = (n + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.5 * rows), sharex=True)
    axes = axes.flatten()
    fig.suptitle('Simulation vs STARFLAG Data', fontsize=13)

    for i, (key, ylabel, ref_key) in enumerate(PLOT_METRICS):
        ax = axes[i]
        values = [r.get(key, float('nan')) for r in all_results]
        ax.plot(frame_times, values, linewidth=1)

        ref = STARFLAG_REFS.get(ref_key) if ref_key else None
        if ref is not None:
            rng = ref.get('range')
            target = ref.get('target')
            if rng is not None:
                lo, hi = rng
                ax.axhspan(lo, hi, alpha=0.15, color='green', label='STARFLAG')
                if target is not None:
                    ax.axhline(y=target, color='green', linestyle='--', alpha=0.5)
            elif target is not None:
                ax.axhline(y=target, color='gray', linestyle='--', label=f'ref: {target:.3f}')
            ax.legend(fontsize=8)

        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if i >= len(axes) - cols:
            ax.set_xlabel('Time (s)')

    for i in range(len(PLOT_METRICS), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    else:
        plt.show()

def main():
    parser = argparse.ArgumentParser(description="Compute flock metrics")
    parser.add_argument('npz_path', type=str)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--save-plot', type=str, default=None)
    parser.add_argument('--stride', type=int, default=10, help='analyze every Nth frame')
    parser.add_argument('--print-frames', type=int, nargs='*', default=None, help='frame indices to print detailed metrics (default=midpoint)')
    args = parser.parse_args()

    print(f"Loading {args.npz_path}...")
    data = np.load(args.npz_path, allow_pickle=True)

    positions = data['pos']
    velocities = data['vel']
    frame_times = data['frame_times'] if 'frame_times' in data else np.arange(len(positions), dtype=float)

    n_frames, N, _ = positions.shape
    print(f"  {n_frames} frames, {N} birds")

    frame_indices = list(range(0, n_frames, args.stride))
    print(f"  Analyzing {len(frame_indices)} frames (stride {args.stride})...")

    all_results = []
    analyzed_times = []
    analyzed_indices = [] # original frame index for each entry in all_results (needed because we skip degenerate frames, so positions no longer align with frame_indices)
    n_skipped = 0

    for fi in frame_indices:
        pos = positions[fi]
        vel = velocities[fi]
        t = float(frame_times[fi]) if fi < len(frame_times) else float(fi)

        results = compute_frame_metrics(pos, vel)

        # skip degenerate frames (landed/roosted flock)
        if np.isnan(results['polarization']):
            n_skipped += 1
            continue

        # terminal prints
        print(f"  Frame {fi:4d}/{n_frames}  ", end='', flush=True)
        print(f"phi={results['polarization']:.3f}  NND={results['nnd_mean']:.2f}m  "
              f"I3/I1={results['aspect_I3_I1']:.1f}  gamma={results['anisotropy']:.3f}")

        all_results.append(results)
        analyzed_times.append(t)
        analyzed_indices.append(fi)

    print(f"\n  Analyzed {len(all_results)} murmuration frames, "
        f"skipped {n_skipped} degenerate/landed frames")
    
    if not all_results:
        print("  No valid murmuration frames found. Nothing to analyze.")
        return

    # time-averaged anisotropy (STARFLAG reports averaged values)
    aniso_values = [r['anisotropy'] for r in all_results if not np.isnan(r['anisotropy'])]
    if aniso_values:
        print(f"\n  Time-averaged anisotropy: {np.mean(aniso_values):.3f} ± {np.std(aniso_values):.3f} (ref: >0.333)")

    # print detailed results for specified frames
    if args.print_frames is not None:
        print_indices = []
        for f in args.print_frames:
            # find the analyzed result closest to the requested original frame
            closest = min(range(len(analyzed_indices)),
                          key=lambda i: abs(analyzed_indices[i] - f))
            if analyzed_indices[closest] != f:
                print(f"  Frame {f} not analyzed (or skipped), using closest: {analyzed_indices[closest]}")
            print_indices.append(closest)
    else: # fallback, if not specified just print metrics for halfway point
        print_indices = [len(all_results) // 2]

    for ki in print_indices:
        print_results(all_results[ki], frame_idx=analyzed_indices[ki])

    # TEMPORAL METRICS (neighbor stability, diffusion)
    # uses a 2-second window starting from the acclimatization point 60 seconds in 
    # (p4 Hemelrijk and Hildenbrandt (2015) "Diffusion and Topological Neighbours in Flocks of Starlings: Relating a Model to Empirical Data")
    acclim_sec = 60.0
    window_sec = 2.0
    start_idx = np.searchsorted(frame_times, acclim_sec)
    end_idx = np.searchsorted(frame_times, acclim_sec + window_sec)
    end_idx = min(end_idx, n_frames)

    if end_idx - start_idx >= 3:
        temporal_positions = [positions[i] for i in range(start_idx, end_idx)]
        temporal_times = frame_times[start_idx:end_idx]

        t_offsets, Q = neighbor_stability(temporal_positions, temporal_times, M_values=(4, 6, 10))
        t_offsets_d, msd, alpha, D_coeff = group_level_diffusion(temporal_positions, temporal_times)

        # print temporal metrics
        print(f"\n{'=' * 60}")
        print(f"  Temporal Metrics  (frames {start_idx}–{end_idx-1}, "
              f"{temporal_times[-1] - temporal_times[0]:.2f}s window, "
              f"{end_idx - start_idx} frames)")
        print(f"{'=' * 60}")

        print("  -- neighbor stability --")
        if len(t_offsets) > 0:
            for M in Q:
                val = Q[M][-1]
                print(f"  {'Q_' + str(M) + f'(t={t_offsets[-1]:.2f}s)':30s} = {val:.4f}")
        print("  -- diffusion --")
        print(compare(alpha, STARFLAG_REFS.get('diffusion_alpha'), 'Diffusion exponent alpha'))
        print(f"  {'Diffusion coefficient D':30s} = {D_coeff:.4f}")
    else:
        print("\n  Temporal metrics: not enough frames for temporal analysis")
        Q = {}
        alpha, D_coeff = float('nan'), float('nan')

    # save metrics
    out_path = args.npz_path.replace('.npz', '_metrics.npz')
    save_dict = {'frame_times': np.array(analyzed_times)}
    for key in all_results[0]:
        vals = [r[key] for r in all_results]
        if isinstance(vals[0], (int, float)):
            save_dict[key] = np.array(vals)
    np.savez_compressed(out_path, **save_dict)
    print(f"\nSaved metrics to {out_path}")

    if args.plot or args.save_plot:
        plot_time_series(all_results, np.array(analyzed_times), save_path=args.save_plot)


if __name__ == '__main__':
    main()
