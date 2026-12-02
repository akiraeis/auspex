# Auspex

An agent-based simulation of urban starlings! Each bird senses environmental fields, carries an internal state, and moves through a daily cycle of foraging, transit, murmuration, and roosting. A web viewer displays each bird's affective state through its color, feathers, and generative birdsong.

## Links
[Auspex info page](https://akiraeisenbeiss.com/p_birds/)

[Plumage info page](https://akiraeisenbeiss.com/p_feathers/)

## Quick start

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

    python3 scripts/run_sim.py --wind_mode scaled --n_birds 500 # run sim
    python3 scripts/export_web.py data/runs/latest.npz # make and open viewer

A sample South Kensington geometry and SCALED wind field are included in `data/sample_wind.npz`.

## Documentation

Open `docs.html` in a browser for the full documentation.
