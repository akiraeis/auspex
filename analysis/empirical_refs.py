"""
empirical_refs.py = empirical reference values from STARFLAG papers
see metrics_lib.py docstrings for sources and derivations
"""

reference_values = {
    'polarization':         {'target': 0.96,   'range': (0.886, 0.995)},
    'xi_over_L':            {'target': 0.35,   'range': None},
    'anisotropy':           {'target': None,   'range': (1.0/3.0, 1.0)}, # TODO:
    'nnd_mean':             {'target': None,   'range': (0.68, 1.51)},
    'exclusion_zone_r0':    {'target': 0.19,   'range': (0.17, 0.21)},
    'aspect_I2_I1':         {'target': 2.8,    'range': (2.4, 3.2)},
    'aspect_I3_I1':         {'target': 5.6,    'range': (4.6, 6.6)},
    'balance_shift':        {'target': None,   'range': (-0.10, 0.50)},
    'I1_dot_G':             {'target': 0.93,   'range': (0.89, 0.99)},
    'V_dot_G':              {'target': 0.13,   'range': (0.06, 0.27)},
    'V_dot_I1':             {'target': 0.19,   'range': (0.06, 0.41)},
    'bearing_side_fraction':{'target': None,   'range': (1.0/3.0, 1.0)}, # above 1/3 means sides are favored
    'nnd_skewness':         {'target': 0.375,  'range': None}, # from 0.36 and 0.39
    'diffusion_alpha':      {'target': 1.70,   'range': None},
    'angular_momentum': {'target': 0.1, 'range': (0.0, 0.3)}, # NOTE: this isn't actually empirical, this is just for weighting against milling
}