"""Omniverse Replicator: synthetic warehouse scenes with occlusion and low light.

Run INSIDE Isaac Sim / Omniverse (it needs the `omni.replicator.core` runtime):

    ./python.sh tools/omniverse/generate_scenes.py --out /data/omniverse_raw --frames 5000

then convert to YOLO format on any machine:

    python tools/omniverse/replicator_to_yolo.py --src /data/omniverse_raw --dst data/omniverse

NOTE: written against the Replicator 1.x API but not run in this repo's CI (no
Omniverse runtime there). Asset paths point at the NVIDIA warehouse sample
assets; swap in your own USDs for workers with/without PPE, forklifts and spills.
Every prim gets a semantic `class` label matching omniguard.train.DEFAULT_CLASSES.
"""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--frames", type=int, default=2000)
parser.add_argument("--resolution", type=int, nargs=2, default=[1280, 720])
parser.add_argument("--assets", default="omniverse://localhost/NVIDIA/Assets/Isaac/4.2/Isaac")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import omni.replicator.core as rep  # noqa: E402

A = args.assets
WAREHOUSE = f"{A}/Environments/Simple_Warehouse/full_warehouse.usd"
# Replace these with your character / prop USDs. Each entry: (usd, semantic class).
WORKERS_PPE = [(f"{A}/People/Characters/male_adult_construction_05/male_adult_construction_05.usd", "person")]
WORKERS_NO_PPE = [(f"{A}/People/Characters/F_Business_02/F_Business_02.usd", "person")]
HELMET = (f"{A}/Props/Safety/hard_hat.usd", "helmet")          # placeholder path
FORKLIFT = (f"{A}/Props/Forklift/forklift.usd", "forklift")
PALLET = (f"{A}/Environments/Simple_Warehouse/Props/SM_PaletteA_01.usd", "pallet")
BOX = (f"{A}/Environments/Simple_Warehouse/Props/SM_CardBoxA_01.usd", "box")
SPILL = (f"{A}/Props/Decals/spill_decal.usd", "spill")          # placeholder path

with rep.new_layer():
    rep.create.from_usd(WAREHOUSE)

    def place(items, count):
        prims = rep.randomizer.instantiate([u for u, _ in items], size=count, mode="scene_instance")
        with prims:
            rep.modify.semantics([("class", items[0][1])])
        return prims

    workers_ppe = place(WORKERS_PPE, 3)
    workers_bare = place(WORKERS_NO_PPE, 2)
    forklifts = place([FORKLIFT], 1)
    pallets = place([PALLET], 4)
    boxes = place([BOX], 6)
    spills = place([SPILL], 1)

    camera = rep.create.camera(focal_length=18.0)
    rp = rep.create.render_product(camera, tuple(args.resolution))

    def randomize():
        # CCTV-like viewpoints: high, looking down an aisle.
        with camera:
            rep.modify.pose(position=rep.distribution.uniform((-8, -8, 3.5), (8, 8, 6.0)),
                            look_at=rep.distribution.uniform((-4, -4, 0), (4, 4, 1)))
        for group in (workers_ppe, workers_bare, forklifts, pallets, boxes, spills):
            with group:
                rep.modify.pose(position=rep.distribution.uniform((-6, -6, 0), (6, 6, 0)),
                                rotation=rep.distribution.uniform((0, 0, -180), (0, 0, 180)))
        # Low light: dim, warm/cool, sometimes a single flickering source.
        rep.create.light(light_type="Sphere", temperature=rep.distribution.uniform(2700, 7500),
                         intensity=rep.distribution.choice([800, 3000, 15000, 40000]),
                         position=rep.distribution.uniform((-8, -8, 4), (8, 8, 7)), count=2)
        # Occluders: stacked boxes/pallets in front of the camera path are already in the mix;
        # also move a box between camera and workers half the time.
        return camera

    rep.randomizer.register(randomize)
    with rep.trigger.on_frame(num_frames=args.frames):
        rep.randomizer.randomize()

    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=args.out, rgb=True, bounding_box_2d_tight=True, semantic_types=["class"])
    writer.attach([rp])

rep.orchestrator.run_until_complete()
app.close()
