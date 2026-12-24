"""Flying sites other than the default (Black Mountain Ranch Park, which
sim/terrain.py builds into sim/assets/terrain/).

Each site is built by `uv run --no-project --with numpy --with pillow
python -m sim.site_build <name>` into sim/assets/sites/<name>/ and flown
with `wingsim --site <name>`.

Coordinates below are metres east / north of the site's lat/lon (the pilot
spot), traced from aerial imagery; edit them and rebuild to move things.
"""

SITES = {
    # Cherry Chase Elementary / Cherry Chase Park, Sunnyvale CA.  A fenced
    # grass field; the school buildings, the fence and the tree belts round
    # it hide the neighbourhood, so only the school grounds are modelled.
    "cherry_chase": {
        "title": "Cherry Chase field, Sunnyvale",
        "lat": 37.365800028948215,
        "lon": -122.05695606463749,
        # the pilot, metres east/north of lat/lon (the origin of the traced
        # points below): in front of the backstops, facing the field
        "pilot": (14.06, -6.72),
        "launch_heading": 215.0,
        "eye_height": 1.7,
        "half": 150.0,          # m, half-size of the ground mesh and photo
        "step": 5.0,            # m, ground mesh cell
        "ground_res": 0.25,     # m per pixel of the ground photo
        # OpenStreetMap buildings are kept only inside this (the school's
        # grounds), not the houses round it
        "osm_school_way": 25207425,
        "building_height": 4.5,  # m, single-storey classrooms (no OSM heights)
        # chain-link fences round the field
        "fences": [
            {"height": 1.8, "pts": [(-70, 86), (-71, 57), (-80, 13), (-84, -26),
                                    (-87.3, -54.2)]},                    # west
            {"height": 1.8, "pts": [(-87.3, -54.2), (-77, -57.1), (-55, -63.1),
                                    (80.3, -99.9)]},                     # south
            {"height": 1.8, "pts": [(80.3, -99.9), (80.5, -28)]},       # kindergarten
        ],
        # tee-ball backstops at the dirt by the courts' SW corner: a centre
        # panel and two angled wings each, opening W and S
        "backstops": [
            {"height": 3.0, "pts": [(8.5, 0.9), (10.1, -1.2), (10.2, -3.3), (8.8, -5.0)]},
            {"height": 3.0, "pts": [(9.5, -5.4), (11.2, -3.8), (13.6, -3.7), (15.2, -5.5)]},
        ],
        # tree belts: trees are scattered (seeded) inside each outline,
        # `spacing` m apart, `height` m tall (min, max)
        "tree_belts": [
            {"spacing": 6.0, "height": (10, 16), "pts": [      # west, behind the fence
                (-90, 50), (-75, 50), (-77, 13), (-81, -26), (-84, -45),
                (-95, -50), (-95, 0)]},
            {"spacing": 7.0, "height": (9, 14), "pts": [       # NW corner
                (-72, 84), (-58, 84), (-56, 62), (-64, 46), (-73, 46)]},
            {"spacing": 6.0, "height": (10, 17), "pts": [      # south, dense
                (-95, -52), (-84, -55), (-55, -60), (-40, -62), (10, -66),
                (30, -80), (30, -92), (-40, -88), (-95, -72)]},
            {"spacing": 9.0, "height": (7, 12), "pts": [       # SE, thinner
                (30, -82), (75, -92), (78, -100), (30, -95)]},
            {"spacing": 10.0, "height": (6, 10), "pts": [      # by the kindergarten
                (66, -45), (79, -45), (79, -92), (70, -92)]},
        ],
        "seed": 7,
    },
}
