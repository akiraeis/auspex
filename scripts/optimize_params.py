"""
optimize_params.py = tune simulation parameters against STARFLAG empirical targets
- uses gradient-free global optimizer (CMA-ES by default, or scipy differential_evolution)
- runs short simulations, computes metrics on settled portion, scores against empirical ranges
- the optimizer explores parameter space to minimize the total weighted cost

usage:
    python3 -u scripts/optimize_params.py --n-birds 300 --sim-seconds 70 --max-iter 150 --pop-size 10 --n-seeds 3 2>&1 | tee data/optimize_results_cmaes.txt
    python3 -u scripts/optimize_params.py --method de --workers -1 --n-birds 300 --sim-seconds 70 --max-iter 150 --pop-size 10 --n-seeds 3 2>&1 | tee data/optimize_results_diffev.txt
"""

import sys
import os
import argparse
import numpy as np
from scipy.optimize import differential_evolution
import time as timer
try:
    import cma
    HAS_CMA = True
except ImportError:
    HAS_CMA = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sim.config import SimConfig
from sim.integrator import init_state, step
from analysis.metrics_lib import (
    compute_border, distance_to_border,
    polarization, nnd_hanisch, flock_shape,
    anisotropy_factor, orientation_parameters,
    balance_shift, nnd_distribution_stats,
    bearing_angle_distribution, hard_sphere_fit, voxel_volume, angular_momentum
)
from analysis.empirical_refs import reference_values as STARFLAG_REFS

# params that map to STATE_PARAMS columns rather than direct SimConfig fields
# single source of truth which maps optimizer param name to STATE_PARAMS column index
_STATE_PARAM_COL = {
    'w_sep_murm': 0,
    'w_ali_murm': 1,
    'w_coh_murm': 2,
    'w_roo_murm': 3,
    'v_target_murm': 4,
}
_STATE_PARAM_NAMES = set(_STATE_PARAM_COL.keys())

OPTIMIZER_WEIGHTS = {
    'polarization':         5.0,
    'nnd_mean':             5.0,
    'anisotropy':           5.0,
    'aspect_I3_I1':         4.0,
    'aspect_I2_I1':         3.0,
    'exclusion_zone_r0':    3.0,
    # 'nnd_skewness':         2.0,
    'I1_dot_G':             2.0,
    'V_dot_G':              2.0,
    'V_dot_I1':             2.0,
    'balance_shift':        1.0,
    'angular_momentum':     3.0, # not verified but we want to avoid milling
}

# EMPIRICAL TARGETS
# each metric has target = ideal value, range = acceptable values, weight = relative importance in the cost function
TARGETS = {}
for key, weight in OPTIMIZER_WEIGHTS.items():
    ref = STARFLAG_REFS[key]
    target = ref['target']
    rng = ref['range']
    if target is None and rng is not None:
        target = np.mean(rng)
    if rng is None and target is not None:
        rng = (target * 0.8, target * 1.2)
    TARGETS[key] = {'target': target, 'range': rng, 'weight': weight}


# PARAMETER SPACE
# each entry: (name, low_bound, high_bound)
PARAM_SPACE = [

    # murmuration state weights (primary state for STARFLAG validation)
    ('w_sep_murm',      0.05,  1.5), # separation weight in murmuration
    ('w_ali_murm',      0.2,   1.0), # alignment weight in murmuration
    ('w_coh_murm',      0.1,   2.0), # cohesion weight in murmuration
    ('w_roo_murm',      0.1,   0.5), # roost pull during murmuration
    ('w_roost_vertical', 0.05,  0.5), # vertical roost force, controls flatness

    # separation
    ('r_separation',    1.0,   5.0), # separation radius should directly control NND
    ('separation_gaussian_floor', 0.001, 0.2), # steepness of separation decay

    # banking dynamics
    ('w_bank_in',       6.0,   15.0), # roll-in weight, higher = sharper turns
    ('w_bank_out',      0.3,   1.5), # lower = slower recovery from turn

    # flight parameters
    ('v_target_murm',   8.0,   14.0), # target airspeed during murmuration
    ('cruise_speed',    8.0,   14.0), # v0 in H2010
    ('speed_relaxation', 0.5,  1.5), # tau in seconds, how fast birds match target speed

    # noise
    ('w_noise',         0.001, 0.02), # Newtons, random force magnitude, should directly affect polarization

    # blind angle
    ('blind_angle',     0.5,   1.8), # radians, rear cone excluded from cohesion/alignment, should affect anisotropy

    # roost vertical
    ('roost_vertical_damping', 0.0, 0.1), # vertical velocity damping, low = flock free to tilt (should affect V_dot_G, I1_dot_G)
    ('roost_altitude_band', 2.0, 8.0), # vertical freedom band, wider = thicker flock (should affect I1_dot_G, V_dot_G, aspect)
]

PARAM_NAMES = [p[0] for p in PARAM_SPACE]
PARAM_BOUNDS = [(p[1], p[2]) for p in PARAM_SPACE]


def params_to_config(x, n_birds, sim_seconds, dt=0.05, seed=42):
    """
    Convert optimizer parameter vector to a SimConfig + update STATE_PARAMS. Called once per objective evaluation.
    """
    p = dict(zip(PARAM_NAMES, x))

    config = SimConfig(
        n_birds=n_birds,
        dt=dt,
        n_steps=int(sim_seconds / dt),
        seed=seed,
        w_roost_vertical=p['w_roost_vertical'],
        r_separation=p['r_separation'],
        separation_gaussian_floor=p['separation_gaussian_floor'],
        cruise_speed=p['cruise_speed'],
        w_bank_in=p['w_bank_in'],
        w_bank_out=p['w_bank_out'],
        w_noise=p['w_noise'],
        speed_relaxation=p['speed_relaxation'],
        blind_angle=p['blind_angle'],
        roost_vertical_damping=p['roost_vertical_damping'],
        roost_altitude_band=p['roost_altitude_band'],
        enable_predator=False, # disable for cleaner validation
        enable_environment=False, # disable for cleaner validation
        physics_sub_steps=10, # 10 is what production run uses
        roost_descent_time_frac=10.0, # time-based roosting never triggers
        roost_light_threshold=-1.0, # light-based roosting never triggers
        # scaled_wind_path="",
        wind_mode="none",
        world={
            'roosts': [{'center': [0.0, 0.0, 30.0], 'size': [20.0, 5.0],
                         'forward': [1.0, 0.0, 0.0], 'normal': [0.0, 0.0, 1.0], 'quality': 1.0}],
            'roads': [],
            'point_sources': [],
        },
        separation_mode='multi',
        lock_state=2, # MURMURATION, freeze so foraging/transit/roosting can never contaminate metrics
        enable_individuality=False, # tune mean behavior, individuality is production-only
    )

    # override STATE_PARAMS in-place (module-level array in config.py)
    from sim.config import STATE_PARAMS
    STATE_PARAMS[2] = [p['w_sep_murm'], p['w_ali_murm'], p['w_coh_murm'], p['w_roo_murm'], p['v_target_murm']]

    # SAFETY CHECK: verify every optimized parameter actually reached its destination
    # catches the silent bug where a param is in PARAM_SPACE + x0 but not wired into SimConfig() or STATE_PARAMS, so the optimizer's value is generated then ignored
    for name in PARAM_NAMES:
        if name in _STATE_PARAM_NAMES:
            continue # these go into STATE_PARAMS, checked separately below
        if not hasattr(config, name):
            raise ValueError(f"'{name}' is in PARAM_SPACE but not a SimConfig field")
        actual = getattr(config, name)
        expected = p[name]
        if not np.isclose(actual, expected):
            raise ValueError(
                f"'{name}' not wired into SimConfig: optimizer set {expected:.5f} "
                f"but config has {actual:.5f}. Add '{name}=p['{name}']' to the SimConfig() call."
            )

    # verify state params landed in STATE_PARAMS row 2 (murmuration)
    for name, col in _STATE_PARAM_COL.items():
        actual = STATE_PARAMS[2, col]
        expected = p[name]
        if not np.isclose(actual, expected):
            raise ValueError(
                f"'{name}' not wired into STATE_PARAMS[2,{col}]: "
                f"optimizer set {expected:.5f} but array has {actual:.5f}."
            )

    return config

def run_simulation(config, settle_seconds=50.0):
    """
    Run simulation and collect frames from the settled portion
    - discards the first `settle_seconds` (settling time before the flock locks into stable polarized flight)
    - after that, sample ~1 frame per simulated second
    total sim time should be >= settle_seconds + 20s for reliable metrics
    """
    state = init_state(config)

    # NOTE: not ideal to run shorter than settle_seconds + 20 bc you'd only get 20 second collection window
    sim_seconds = config.n_steps * config.dt
    collection_seconds = sim_seconds - settle_seconds
    if collection_seconds < 20.0:
        import warnings
        warnings.warn(
            f"Only {collection_seconds:.0f}s of collection time "
            f"(sim={sim_seconds:.0f}s - settle={settle_seconds:.0f}s). "
            f"Metrics will be noisy. Use --sim-seconds {settle_seconds + 20:.0f}+ for reliable results."
        )

    n_steps = config.n_steps
    # absolute settle time = not a fraction of total sim time, tied to the physical settling_seconds
    # e.g. as long as sim is longer than settling_time, keep collecting data, instead of making it a fraction and wasting good data from a long sim
    acclim_step = int(settle_seconds / config.dt)
    acclim_step = min(acclim_step, n_steps - 5) # guard = always leave a few frames
    sample_every = max(1, int(1.0 / config.dt)) # ~1 frame per simulated second

    collected_pos = []
    collected_vel = []

    for i in range(n_steps):
        state = step(state, config, predator=None)

        # only collect after acclimatization, at regular intervals
        if i >= acclim_step and (i - acclim_step) % sample_every == 0:
            collected_pos.append(state['pos'].copy())
            collected_vel.append(state['vel'].copy())

    return collected_pos, collected_vel


def compute_cost(positions_list, velocities_list):
    """
    Compute fitness cost from time-averaged metrics over collected frames
    - each metric is averaged over all collected frames for stability
    - cost is zero when all metrics are inside their empirical ranges
    - cost increases quadratically as metrics move outside their ranges
    - small additional cost pushes toward the exact target value even when inside range
    """
    # accumulate per-frame metric values
    metric_values = {key: [] for key in TARGETS}

    for pos, vel in zip(positions_list, velocities_list):
        # border detection (alpha-shapes, returns 4 values)
        border_mask, interior_mask, kept_tetra, delaunay = compute_border(pos)
        D, boundary_face_verts = distance_to_border(pos, border_mask, interior_mask, kept_tetra, delaunay)

        # polarization
        metric_values['polarization'].append(polarization(vel))

        # NND with Hanisch correction
        nn_dists, nn_weights, nnd_mean, _, _ = nnd_hanisch(pos, interior_mask, D, delaunay, kept_tetra)
        metric_values['nnd_mean'].append(nnd_mean)

        if len(nn_dists) > 10:
            vox_vol, _, _ = voxel_volume(pos)
            density = len(pos) / vox_vol if vox_vol > 1e-6 else float('nan')
            r0, _ = hard_sphere_fit(nn_dists, density)
            metric_values['exclusion_zone_r0'].append(r0)

        # # NND distribution skewness
        # if len(nn_dists) > 5:
        #     skew, _, _ = nnd_distribution_stats(nn_dists)
        #     metric_values['nnd_skewness'].append(skew)

        # flock shape aspect ratios
        dims, aspect_ratios, _ = flock_shape(pos, interior_mask, D, border_mask, delaunay, kept_tetra, boundary_face_verts)
        metric_values['aspect_I2_I1'].append(float(aspect_ratios[1]))
        metric_values['aspect_I3_I1'].append(float(aspect_ratios[2]))

        # anisotropy
        metric_values['anisotropy'].append(anisotropy_factor(pos, vel, interior_mask, D))

        # orientation
        I1G, VG, VI1 = orientation_parameters(pos, vel)
        metric_values['I1_dot_G'].append(I1G)
        metric_values['V_dot_G'].append(VG)
        metric_values['V_dot_I1'].append(VI1)

        # balance shift
        metric_values['balance_shift'].append(balance_shift(pos, vel))
        
        metric_values['angular_momentum'].append(angular_momentum(pos, vel))

    # average each metric across frames (ignoring NaN frames)
    avg_metrics = {}
    for key in TARGETS:
        vals = [v for v in metric_values[key] if not np.isnan(v)]
        avg_metrics[key] = np.mean(vals) if vals else float('nan')

    # compute weighted cost
    total_cost = 0.0
    for key, target_info in TARGETS.items():
        # angular_momentum is a milling guard, not a target, so only punish high values
        if key == 'angular_momentum':
            val = avg_metrics[key]
            if not np.isnan(val) and val > target_info['range'][1]:
                hi = target_info['range'][1]
                half = target_info['range'][1] / 2.0
                total_cost += target_info['weight'] * ((val - hi) / half) ** 2
            continue

        val = avg_metrics[key]

        # NaN = simulation produced garbage, heavy penalty
        if np.isnan(val):
            total_cost += 100.0
            continue

        lo, hi = target_info['range']
        weight = target_info['weight']
        target = target_info['target']
        half_range = (hi - lo) / 2.0

        if lo <= val <= hi:
            # inside acceptable range, then small nudge toward exact target
            total_cost += weight * 0.1 * ((val - target) / half_range) ** 2
        else:
            # outside acceptable range, quadratic penalty proportional to overshoot
            if val < lo:
                total_cost += weight * ((lo - val) / half_range) ** 2
            else:
                total_cost += weight * ((val - hi) / half_range) ** 2
        
        # extra penalty for I1_dot_G overshooting above 0.99 (flock too perfectly flat)
        if key == 'I1_dot_G' and val > 0.99:
            total_cost += 10.0 * weight * ((val - 0.99) / 0.01) ** 2

    # INSTABILITY PENALTIES: a bistable/milling flock flips between polarized and ring (high angmom states)
    # the per-metric mean hides this, so we penalize two things the mean cannot see: 
    # (a) the fraction of frames that are overtly milling
    # (b) the variance of polarization and angular momentum across frames, which is large for a flip-flopping flock and small for a stably settled one
    angmom_frames = [v for v in metric_values['angular_momentum'] if not np.isnan(v)]
    phi_frames    = [v for v in metric_values['polarization'] if not np.isnan(v)]

    if angmom_frames:
        # (a) fraction of frames in a ring
        milling_fraction = np.mean([1.0 if a > 0.4 else 0.0 for a in angmom_frames])
        total_cost += 5.0 * milling_fraction

        # (b) angular-momentum variance = high when the flock keeps entering/leaving mills
        total_cost += 3.0 * np.var(angmom_frames)

    if phi_frames:
        # (b) polarization variance = high when the flock flips between aligned and disordered
        total_cost += 3.0 * np.var(phi_frames)

    return total_cost, avg_metrics


# ---
# OPTIMIZER INTERFACE

# global tracking for logging
_eval_count = 0
_best_cost = float('inf')
_best_metrics = None
_best_params = None
_start_time = None


def objective(x, n_birds, sim_seconds, n_seeds):
    """
    Objective function for differential_evolution. Runs one simulation, computes metrics, returns scalar cost.
    """
    global _eval_count, _best_cost, _best_metrics, _best_params

    _eval_count += 1
    seeds = list(range(n_seeds))
    costs = []
    all_metrics = {key: [] for key in TARGETS}

    for seed in seeds:
        config = params_to_config(x, n_birds, sim_seconds, seed=seed)
        try:
            positions_list, velocities_list = run_simulation(config)
            if len(positions_list) < 2:
                costs.append(1000.0)
                continue
            cost, metrics = compute_cost(positions_list, velocities_list)
            costs.append(cost)
            for key in TARGETS:
                all_metrics[key].append(metrics.get(key, float('nan')))
        except Exception as e:
            costs.append(1000.0)

    # robustness objective = mean cost + variance penalty across seeds
    # a param set that scores well on average but varies wildly across seeds is fragile
    # the std term punishes that spread directly, forcing params that work across all seeds, not just on average
    valid_costs = [c for c in costs if c < 999.0] # exclude hard-failure sentinels (i.e. runs where code crashes and we add 1000 as high penatly cost) from std
    if len(valid_costs) < len(costs):
        # some seeds hard-failed (milling/NaN), penalize heavily
        cost = np.mean(costs) + 50.0 * (len(costs) - len(valid_costs))
    else:
        cost = np.mean(costs) + 2.0 * np.std(costs) # lambda=2.0 multipler controls how much care about consistency vs mean performance, low = tolerates inconsistency and chases best, high = demands consistency even if overall is worse

    # average metrics across seeds for reporting
    metrics = {}
    for key in TARGETS:
        vals = [v for v in all_metrics[key] if not np.isnan(v)]
        metrics[key] = np.mean(vals) if vals else float('nan')

    if cost < _best_cost:
        _best_cost = cost
        _best_metrics = metrics.copy()
        _best_params = x.copy()
        elapsed = timer.time() - _start_time

        # save immediately on every new best, so stopping early (Ctrl-C) never loses progress
        try:
            os.makedirs('data', exist_ok=True)
            np.savez('data/optimized_params.npz',
                     params=_best_params,
                     param_names=PARAM_NAMES,
                     cost=_best_cost,
                     target_names=list(TARGETS.keys()),
                     target_values=[_best_metrics.get(k, float('nan')) for k in TARGETS])
        except Exception as e:
            print(f"  (warning: could not save checkpoint: {e})")

        cost_spread = np.std(costs) if len(costs) > 1 else 0.0
        print(f"\n  *** NEW BEST [{_eval_count}] cost={cost:.4f} (seed spread={cost_spread:.3f}) ({elapsed:.0f}s) ***")
        for key in TARGETS:
            val = metrics[key]
            lo, hi = TARGETS[key]['range']
            status = "OK" if lo <= val <= hi else "MISS"
            print(f"      {key:20s} = {val:.4f}  {status} ({lo}–{hi})")
    else:
        phi = metrics.get('polarization', float('nan'))
        nnd = metrics.get('nnd_mean', float('nan'))
        aniso = metrics.get('anisotropy', float('nan'))
        print(f"  [{_eval_count:4d}] cost={cost:.3f}  Phi={phi:.3f}  NND={nnd:.2f}  aniso={aniso:.3f}")

    return cost


def main():
    global _start_time

    parser = argparse.ArgumentParser(description="Optimize flock parameters against STARFLAG")
    parser.add_argument('--n-birds', type=int, default=200, help='number of birds (fewer = faster)')
    parser.add_argument('--sim-seconds', type=float, default=30.0, help='simulation duration in seconds')
    parser.add_argument('--max-iter', type=int, default=100, help='max optimizer generations')
    parser.add_argument('--pop-size', type=int, default=15, help='population size per generation')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=1, help='parallel workers (-1 = all CPU cores)')
    parser.add_argument('--n-seeds', type=int, default=1, help='seeds to average per eval (increase to 3+ for robustness check)')
    parser.add_argument('--method', choices=['de', 'cma'], default='cma', help='optimizer: de=differential evolution, cma=CMA-ES')
    args = parser.parse_args()

    # time estimates
    # each eval runs ~sim_seconds of simulation, we'll say metrics add ~20% overhead
    est_per_eval = args.sim_seconds * args.n_birds / 100 / 60 # rough minutes per eval
    est_total = est_per_eval * args.pop_size * args.max_iter # upper bound total minutes

    print(f"Optimizing: {len(PARAM_SPACE)} parameters against {len(TARGETS)} metrics")
    print(f"  birds={args.n_birds}, sim={args.sim_seconds}s, max_iter={args.max_iter}, pop={args.pop_size}")
    print(f"  estimated per eval: ~{est_per_eval:.1f} min")
    print(f"  estimated total: ~{est_total / 60:.1f} hours (upper bound, usually converges faster)")
    print(f"\nParam space:")
    for name, lo, hi in PARAM_SPACE:
        print(f"  {name:20s}  [{lo:.3f}, {hi:.3f}]")
    print(f"\nTargets:")
    for key, info in TARGETS.items():
        lo, hi = info['range']
        print(f"  {key:20s}  target={info['target']:.3f}  range=({lo:.3f}, {hi:.3f})  weight={info['weight']}")
    print()

    _start_time = timer.time()

    x0 = [
        0.3961,  # w_sep_murm
        0.9933,  # w_ali_murm
        0.5000,  # w_coh_murm
        0.3817,  # w_roo_murm            
        0.3367,  # w_roost_vertical
        3.1022,  # r_separation
        0.0082,  # separation_gaussian_floor
        13.1329, # w_bank_in             
        1.2677,  # w_bank_out
        13.9991, # v_target_murm
        9.5283,  # cruise_speed
        0.9976,  # speed_relaxation
        0.0111,  # w_noise
        1.7914,  # blind_angle
        0.0033,  # roost_vertical_damping
        6.0000,  # roost_altitude_band
    ]

    assert len(x0) == len(PARAM_SPACE), \
        f"x0 has {len(x0)} entries but PARAM_SPACE has {len(PARAM_SPACE)}"

    if args.method == 'cma':
        if not HAS_CMA:
            print("CMA-ES requires 'cma' package. Install with: pip install cma")
            sys.exit(1)

        lower = [b[0] for b in PARAM_BOUNDS]
        upper = [b[1] for b in PARAM_BOUNDS]
        # per-parameter step scale: each coordinate's initial std = sigma0 * (its range)
        # because parameters span very different scales (e.g. w_noise ~0.05 vs w_bank_in ~13)
        # without this, one scalar step size is absurd for small-range params and pins them to bounds
        stds = [(u - l) for l, u in PARAM_BOUNDS]
        sigma0 = 0.25 # 0.25 of each parameter's range, applied per-coordinate via CMA_stds

        opts = {
            'maxiter': args.max_iter,
            'popsize': args.pop_size,
            'seed': args.seed,
            'bounds': [lower, upper],
            'CMA_stds': stds, # heterogeneous scaling fix
            'tolfun': 1e-4,
            'tolx': 1e-4,
            'verbose': 1,
        }

        es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
        try:
            while not es.stop():
                solutions = es.ask()
                costs = [objective(x, args.n_birds, args.sim_seconds, args.n_seeds) for x in solutions]
                es.tell(solutions, costs)
                es.disp()
        except KeyboardInterrupt:
            print("\n\nInterrupted — best params already checkpointed to data/optimized_params.npz")

        best_x = es.result.xbest
        best_cost = es.result.fbest
        converged = es.result.stop != {}
        message = str(es.result.stop) if es.result.stop else "running"

    else:
        result = differential_evolution(
            objective,
            bounds=PARAM_BOUNDS,
            args=(args.n_birds, args.sim_seconds, args.n_seeds),
            x0=x0,
            maxiter=args.max_iter,
            popsize=args.pop_size,
            seed=args.seed,
            tol=0.01,
            mutation=(0.5, 1.0),
            recombination=0.7,
            disp=True,
            polish=False,
            workers=args.workers,
        )
        best_x = result.x
        best_cost = result.fun
        converged = result.success
        message = result.message

    elapsed = timer.time() - _start_time
    print(f"\n{'=' * 60}")
    print(f"OPTIMIZATION COMPLETE ({elapsed / 60:.1f} min)")
    print(f"{'=' * 60}")
    print(f"  best cost: {best_cost:.4f}")
    print(f"  converged: {converged}")
    print(f"  message: {message}")

    # print best parameters in a copy-pasteable format for config.py
    print(f"\n  OPTIMAL PARAMETERS (copy into config):")
    best_params = dict(zip(PARAM_NAMES, best_x))
    for name, val in best_params.items():
        print(f"    {name:20s} = {val:.4f}")

    # final validation with best params (uses stored metrics, no re-run)
    print(f"\n  FINAL METRICS:")
    if _best_metrics is not None:
        for key in TARGETS:
            val = _best_metrics[key]
            lo, hi = TARGETS[key]['range']
            status = "OK" if lo <= val <= hi else "MISS"
            print(f"    {key:20s} = {val:.4f}  {status} ({lo}–{hi})")

    # save results for reproducibility
    out_path = 'data/optimized_params.npz'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path,
             params=best_x,
             param_names=PARAM_NAMES,
             cost=best_cost,
             target_names=list(TARGETS.keys()),
             target_values=[_best_metrics.get(k, float('nan')) for k in TARGETS] if _best_metrics else [],
    )
    print(f"\n  Saved to {out_path}")


if __name__ == '__main__':
    main()