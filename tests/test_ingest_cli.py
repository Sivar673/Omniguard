import cv2
import numpy as np
import pytest

from omniguard.cli import main
from omniguard.config import StreamConfig, load_config
from omniguard.ingest import MultiStreamIngest


def test_lossless_file_ingest(tmp_path):
    paths = []
    for k in range(2):
        p = tmp_path / f"c{k}.mp4"
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        for _ in range(15):
            w.write(np.zeros((48, 64, 3), np.uint8))
        w.release()
        paths.append(p)
    ing = MultiStreamIngest([StreamConfig(id=f"s{k}", url=str(p)) for k, p in enumerate(paths)], realtime=False)
    ing.start()
    got = {"s0": 0, "s1": 0}
    for _ in range(500):
        for f in ing.gather(timeout=0.05):
            got[f.stream_id] += 1
        if ing.finished and all(r._consumed for r in ing.readers):
            break
    ing.stop()
    assert got == {"s0": 15, "s1": 15}


def test_default_config_loads():
    cfg = load_config("configs/default.yaml")
    assert len(cfg.streams) == 4 and cfg.vlm.model == "nvidia/nemotron-nano-12b-v2-vl"


def test_cli_help():
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
