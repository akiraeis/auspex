"""
export_web.py = export simulation to HTML viewer

usage = python3 scripts/export_web.py data/runs/latest.npz
"""

import sys
import os
import json
import time
import struct
import zlib
import subprocess
import platform
import numpy as np
import base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sim.sites import compute_site_heightmap
from sim.config import SimConfig
from sim.environment import FIELD_SAMPLERS

def gray_png(img):
    # minimal 8-bit grayscale PNG encoder, img = 2d uint8
    h, w = img.shape
    rows = np.empty((h, w + 1), np.uint8)
    rows[:, 0] = 0 # add instruction byte (in this case 0) at start of every row
    rows[:, 1:] = img
    def chunk(tag, payload):
        return (struct.pack('>I', len(payload)) + tag + payload +
                struct.pack('>I', zlib.crc32(tag + payload) & 0xffffffff))
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0) # 8-bit, grayscale
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) +
            chunk(b'IDAT', zlib.compress(rows.tobytes(), 6)) + chunk(b'IEND', b''))

def rgba_png(img):
    # minimal 8-bit RGBA PNG encoder, img = (h, w, 4) uint8
    # i.e. 4 channels [r,g,b,a] from 0 to 255
    h, w, _ = img.shape
    x = img.reshape(h, w * 4)

    # NOTE: uses the PNG "Up" row filter (each byte after the first row is replaced by the difference between it and the byte directly above it)
    # this makes smooth gradients in the feather atlas more repetitive, which improves compression
    up = x.copy() # first row remains unchanged
    up[1:] = x[1:] - x[:-1] # apply the subtraction to each row after first row (i.e. [1:]) 
    # NOTE: uint8 arithmetic wraps mod 256, e.g. 5 - 10 = -5 -> -5 mod 256 = 251
    
    # PNG needs to know which filtering method used on each row, so store single extra byte at start of each row
    # 0 = None, 1 = Sub, 2 = Up, 3 = Average, 4 = Paeth
    rows = np.empty((h, w * 4 + 1), np.uint8)
    rows[:, 0] = 2 # filter type 2 = Up filter, store that at the beginning of each row
    rows[:, 1:] = up # after that, store the actual filtered image data i.e. [filter_type] [byte 1] [byte 2] ... etc
    
    # PNG chunk encoder
    def chunk(tag, payload):
        return (struct.pack('>I', len(payload)) + tag + payload +
                struct.pack('>I', zlib.crc32(tag + payload) & 0xffffffff))
    
    # create image header
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0) # 8-bit, RGBA (color type 6)
    
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) +
            chunk(b'IDAT', zlib.compress(rows.tobytes(), 6)) + chunk(b'IEND', b''))

# which marking texture the viewer gets
#   'feather' = shingled feathers + species color + mood sheen (bake_feathers.py)
#   'voronoi' = original voronoi cell look from v1 (bake_atlas.py)
MARK_MODE = 'feather'

def export(npz_path, bake_marks=True):
    data = np.load(npz_path, allow_pickle=True)

    pos = data['pos']
    vel = data['vel']
    bstate = data['bstate']
    n_frames, n_birds, _ = pos.shape

    has_energy = 'energy' in data
    has_predator = 'predator_pos' in data
    has_bank = 'bank' in data
    has_identity = 'identity_valence_disposition' in data
    has_affect = 'valence' in data and 'arousal' in data

    print(f"Exporting {n_frames} frames, {n_birds} birds...")

    max_frames = 10000 # TODO: remove cap? or make it specifiable?
    if n_frames > max_frames:
        stride = n_frames // max_frames
        frame_indices = list(range(0, n_frames, stride))
        print(f"  Subsampling: {n_frames} -> {len(frame_indices)} frames (stride {stride})")
    else:
        frame_indices = list(range(n_frames))

    # pre-round and convert everything to lists once (vectorized), then slice per frame
    idx = np.array(frame_indices)
    pos_l  = np.round(pos[idx].reshape(len(idx), -1), 2).tolist()
    vel_l  = np.round(vel[idx].reshape(len(idx), -1), 2).tolist()
    bstate_l = bstate[idx].tolist()
    energy_l = np.round(data['energy'][idx], 3).tolist() if has_energy else None
    bank_l   = np.round(data['bank'][idx], 3).tolist() if has_bank else None
    valence_l = np.round(data['valence'][idx], 3).tolist() if has_affect else None
    arousal_l = np.round(data['arousal'][idx], 3).tolist() if has_affect else None
    pred_arr = data['predator_pos'] if has_predator else None
    light_arr = data['sky_light'] if 'sky_light' in data else None

    frames = []
    for k, i in enumerate(frame_indices):
        frame = {'p': pos_l[k], 'v': vel_l[k], 's': bstate_l[k]}
        if has_energy: frame['e'] = energy_l[k]
        if has_bank:   frame['b'] = bank_l[k]
        if has_affect:
            frame['va'] = valence_l[k]
            frame['ar'] = arousal_l[k]
        if has_predator and i < len(pred_arr):
            frame['pred'] = [round(float(x), 1) for x in pred_arr[i]]
        if light_arr is not None and i < len(light_arr):
            frame['l'] = round(float(light_arr[i]), 3)
        frames.append(frame)

    if 'world_layout' in data:
        world = json.loads(str(data['world_layout']))
        roost_pos = world['roosts'][0]['center'] if world.get('roosts') else [0, 0, 15]
    else: 
        world = None
        roost_pos = [0, 0, 15] # fallback

    # reconstruct the config that was used for the sim (saved by run_sim/run_experiments);
    # falls back to SimConfig defaults for old npz files that lack cfg_* fields
    cfg = SimConfig()
    if 'cfg_scaled_wind_path' in data:
        swp = str(data['cfg_scaled_wind_path'])
        if swp: cfg.scaled_wind_path = swp
    if 'cfg_geometry_path' in data:
        gp = str(data['cfg_geometry_path'])
        cfg.geometry_path = gp if gp else None
    if 'cfg_scaled_grid_origin' in data:
        cfg.scaled_grid_origin = tuple(float(v) for v in data['cfg_scaled_grid_origin'])
    if 'cfg_scaled_wind_speed' in data:
        cfg.scaled_wind_speed = float(data['cfg_scaled_wind_speed'])
    if 'cfg_embed_detailed_model' in data:
        cfg.embed_detailed_model = bool(data['cfg_embed_detailed_model'])
    if 'cfg_detailed_model_path' in data:
        dmp = str(data['cfg_detailed_model_path'])
        if dmp: cfg.detailed_model_path = dmp

    # feed the saved world layout back into cfg so scalar field sampling (pollution, noise) uses the experiment's layout, not defaults
    if world is not None:
        cfg.world = world

    geo_data = cfg.load_geometry()
    grid_origin = np.array(geo_data['grid_origin']) if geo_data else np.array(cfg.scaled_grid_origin)

    # attach heightmap to each roost for the viewer to render draped surface
    if world and world.get('roosts'):
        for roost_def in world['roosts']:
            hmap = compute_site_heightmap(roost_def, geo_data, grid_origin)
            roost_def['heightmap'] = hmap['heights'].tolist()
        for fsite in world.get('forage_sites', []):
            hmap = compute_site_heightmap(fsite, geo_data, grid_origin)
            fsite['heightmap'] = hmap['heights'].tolist()

    # attach food field animation to each forage site for viewer heatmap
    has_food = 'food_grids' in data and data['food_grids'].size > 0
    if has_food and world and world.get('forage_sites'):
        food_all = data['food_grids'] # (n_sim_frames, n_sites, res, res)
        food_sub = food_all[idx] # subsample to match exported frame stride
        food_stride = max(1, len(frame_indices) // 200) # aim for ~200 keyframes
        food_key = food_sub[::food_stride] # (n_food_frames, n_sites, res, res)
        n_sites = food_key.shape[1]
        for si in range(min(n_sites, len(world['forage_sites']))):
            site_food = food_key[:, si] # (n_food_frames, res, res)
            quantized = np.clip(site_food * 255, 0, 255).astype(np.uint8)
            world['forage_sites'][si]['food_anim'] = quantized.reshape(len(quantized), -1).tolist()
            world['forage_sites'][si]['food_res'] = int(food_key.shape[2])
            world['forage_sites'][si]['food_stride'] = int(food_stride)
        print(f"  Food fields: {len(food_key)} keyframes, stride {food_stride}, {n_sites} sites")

    # load building voxels from the same geometry the sim uses
    building_data = None
    if geo_data is not None:
        geo = geo_data['geometry'] # (z, y, x) bool
        sp = geo_data['grid_spacing']
        sp_z = geo_data['grid_spacing_z']
        zs, ys, xs = np.nonzero(geo)
        building_data = {
            'voxels': [xs.tolist(), ys.tolist(), zs.tolist()],
            'cs': sp, 'cs_z': sp_z, 'count': len(xs),
            'origin': list(geo_data['grid_origin']), # viewer uses this
        }
        print(f"  Buildings: {len(xs)} voxels")

    # load wind snapshot (from scaled_wind_path)
    windfield_data = None
    scalarfields_data = None
    wd = cfg.load_wind_data()
    if wd is not None and 'wind' in wd:
        sp = float(wd['grid_spacing'])
        sp_z = float(wd['grid_spacing_z']) if 'grid_spacing_z' in wd else sp
        DSXY, DSZ = 4, 2 # downsample factors (visualization only)
        w = wd['wind'][0][:, ::DSZ, ::DSXY, ::DSXY]  # (3, z', y', x')
        Dz, Hy, Wx = w.shape[1], w.shape[2], w.shape[3]
        # origin for the wind grid comes from config (wind file may not store it)
        wind_origin = list(cfg.scaled_grid_origin)
        windfield_data = {
            'dims': [Wx, Hy, Dz],
            'origin': wind_origin,
            'spacing': sp * DSXY, 'spacing_z': sp_z * DSZ,
            'wind_speed': float(cfg.scaled_wind_speed),
            'dt_sim': float(cfg.dt) * (stride if n_frames > max_frames else 1),
            'u': np.round(w[0].flatten(), 3).tolist(),
            'v': np.round(w[1].flatten(), 3).tolist(),
            'w': np.round(w[2].flatten(), 3).tolist(),
        }
        print(f"  Wind snapshot: {Wx}x{Hy}x{Dz}")
        # SCALAR FIELDS = sample environment.py's samplers on the same grid
        wo = wind_origin
        xs = wo[0] + np.arange(Wx) * (sp * DSXY)
        ys = wo[1] + np.arange(Hy) * (sp * DSXY)
        zs = wo[2] + np.arange(Dz) * (sp_z * DSZ)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
        pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
        scalarfields_data = {
            'dims': [Wx, Hy, Dz], 'origin': wo,
            'spacing': sp * DSXY, 'spacing_z': sp_z * DSZ, 'fields': {},
        }
        for name, fn in FIELD_SAMPLERS.items():
            v = fn(pts, 0.0, cfg).reshape(Wx, Hy, Dz)
            scalarfields_data['fields'][name] = np.round(
                v.transpose(2, 1, 0).flatten(), 4).tolist()
        print(f"  Scalar fields: {list(scalarfields_data['fields'].keys())}")

    sim_json = json.dumps({
        'n_birds': int(n_birds),
        'n_frames': len(frame_indices),
        'frames': frames,
        'roost': roost_pos,
        'world': world,
        'buildings': building_data,
        'windfield': windfield_data,
        'dt': float(data['dt']),
        'n_days': float(data['n_days']) if 'n_days' in data else 1.0,
        'day_phase_start': float(data['day_phase_start']) if 'day_phase_start' in data else 0.5,
        'scalarfields': scalarfields_data if windfield_data is not None else None,
        'identity': ({
            'valence_disposition':  np.round(data['identity_valence_disposition'], 3).tolist(),
            'arousal_excitability': np.round(data['identity_arousal_excitability'], 3).tolist(),
            'energy_drain_rate':    np.round(data['identity_energy_drain_rate'], 3).tolist(),
        } if has_identity else None),
    }, separators=(',', ':'))

    # read viewer template
    script_dir = os.path.dirname(os.path.abspath(__file__))
    template_path = os.path.join(script_dir, '..', 'vis', 'viewer.html')

    with open(template_path, 'r') as f:
        html = f.read()

    # embed bird GLB model as base64
    bird_glb_path = os.path.join(script_dir, '..', 'vis', 'bird.glb')
    if os.path.exists(bird_glb_path):
        with open(bird_glb_path, 'rb') as bf:
            bird_b64 = base64.b64encode(bf.read()).decode('ascii')
        bird_js = f'const BIRD_MODEL_B64 = "{bird_b64}";'
        print(f"  Bird model: {os.path.getsize(bird_glb_path) / 1024:.0f} KB")
    else:
        bird_js = 'const BIRD_MODEL_B64 = null;'
        print(f"  Warning: no bird.glb found at {bird_glb_path}")

    # embed the detailed GLB (visualization) base64 into the HTML like bird.glb
    detail_glb_path = cfg.detailed_model_path
    if not os.path.isabs(detail_glb_path):
        detail_glb_path = os.path.join(script_dir, '..', detail_glb_path)
    if getattr(cfg, 'embed_detailed_model', False) and os.path.exists(detail_glb_path):
        with open(detail_glb_path, 'rb') as dfh:
            detail_b64 = base64.b64encode(dfh.read()).decode('ascii')
        detail_js = f'const DETAIL_MODEL_B64 = "{detail_b64}";'
        print(f"  Detailed model: {os.path.getsize(detail_glb_path) / 1e6:.0f} MB "
              f"(embedded; HTML will be large)")
    else:
        detail_js = 'const DETAIL_MODEL_B64 = null;'
        print(f"  (no detailed model at {detail_glb_path}, skipping)")

    # embed the two bird SAMPLES as base64 data-URIs
    def wav_b64(path):
        if os.path.exists(path):
            with open(path, 'rb') as fh:
                return 'data:audio/wav;base64,' + base64.b64encode(fh.read()).decode('ascii')
        return None
    audio_sol = wav_b64(os.path.join(script_dir, '..', 'vis', 'soloist.wav'))
    audio_lo  = wav_b64(os.path.join(script_dir, '..', 'vis', 'background_lo.wav'))
    audio_hi  = wav_b64(os.path.join(script_dir, '..', 'vis', 'background_hi.wav'))
    birdsound_js = ('const SOLOIST_B64 = ' + (f'"{audio_sol}"' if audio_sol else 'null') + ';\n' +
                    'const BG_LO_B64 = '   + (f'"{audio_lo}"'  if audio_lo  else 'null') + ';\n' +
                    'const BG_HI_B64 = '   + (f'"{audio_hi}"'  if audio_hi  else 'null') + ';')
    print(f"  Bird samples: soloist={'yes' if audio_sol else 'no'}, background={'yes' if audio_lo and audio_hi else 'no'}")

    # PER-BIRD MARK ATLAS: one voronoi texture per bird from its identity traits
    # cached on disk (keyed by the identity values + bake constants), so re-exporting a run whose identities haven't changed skips the bake entirely
    atlas_js = 'const MARK_ATLAS_B64 = null;\nconst MARK_ATLAS_META = null;'
    if has_identity and bake_marks:
        from bake_atlas import bake_atlas
        identity_arrays = {
            'valence_disposition':  data['identity_valence_disposition'],
            'arousal_excitability': data['identity_arousal_excitability'],
            'energy_drain_rate':    data['identity_energy_drain_rate'],
        }
        t0 = time.time()
        tile_of = None # feather mode: which variant tile each bird uses (if voronoi mode, tile i = bird i)
        if MARK_MODE == 'feather':
            from bake_feathers import bake_feather_atlas
            atlas, acols, atile, apad, tile_of = bake_feather_atlas(
                identity_arrays, size=256,
                cache_path='data/feather_atlas_cache.npz') # workers=None -> all cores
            png_bytes = rgba_png(atlas)
        else:
            atlas, acols, atile, apad = bake_atlas(
                identity_arrays, size=256,
                cache_path='data/marks_atlas_cache.npz') # workers=None -> all cores
            png_bytes = gray_png(atlas)
        atlas_b64 = base64.b64encode(png_bytes).decode('ascii')
        meta = {
            'cols': acols, 'tile': atile, 'pad': apad,
            'w': atlas.shape[1], 'h': atlas.shape[0], 'n': int(n_birds),
            'mode': MARK_MODE,
        }
        if tile_of is not None:
            meta['tile_of'] = tile_of.tolist()
        atlas_js = (f'const MARK_ATLAS_B64 = "data:image/png;base64,{atlas_b64}";\n'
                    f'const MARK_ATLAS_META = {json.dumps(meta)};')
        print(f"  Mark atlas ({MARK_MODE}): {n_birds} birds, {atlas.shape[1]}x{atlas.shape[0]} px, "
              f"{len(png_bytes) / 1e6:.1f} MB png, {time.time() - t0:.1f}s")
    elif not bake_marks:
        print("  Marks skipped (--no-marks)")

    # inject data into the placeholder
    html = html.replace(
        '/*__SIM_DATA_PLACEHOLDER__*/',
        f'const SIM_DATA = {sim_json};\n{bird_js}\n{detail_js}\n{atlas_js}\n{birdsound_js}'
    )

    # out_path = npz_path.replace('.npz', '_viewer.html')
    out_path = os.path.join(script_dir, '..', 'vis', 'viewer_output.html')
    with open(out_path, 'w') as f:
        f.write(html)

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"  Saved: {out_path} ({size_mb:.1f} MB)")
    print(f"  Opening in browser...")

    abs_path = os.path.abspath(out_path)
    if platform.system() == 'Darwin':
        subprocess.run(['open', abs_path])
    elif platform.system() == 'Linux':
        subprocess.run(['xdg-open', abs_path])
    else:
        subprocess.run(['start', abs_path], shell=True)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/export_web.py <path_to_npz>")
        sys.exit(1)
    export(sys.argv[1], bake_marks='--no-marks' not in sys.argv)
