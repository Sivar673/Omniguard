"""Offline end-to-end: synthetic clip -> scripted detector -> rules -> (fake VILA) -> incidents -> eval."""

import json

import cv2
import numpy as np
import pytest

from omniguard.config import Config, StreamConfig
from omniguard.detectors import StaticDetector
from omniguard.evaluation import evaluate
from omniguard.pipeline import Engine
from omniguard.types import Detection, Frame
from omniguard.vlm import VLMVerifier

FPS = 10


def _clip(path, seconds=12, worker=(2.0, 6.0), pallet=(8.0, 11.0)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (320, 240))
    for i in range(seconds * FPS):
        t = i / FPS
        img = np.zeros((240, 320, 3), np.uint8)
        if worker[0] <= t < worker[1]:
            img[20:60, 20:60] = 255   # "worker without helmet" marker
        if pallet[0] <= t < pallet[1]:
            img[20:60, 260:300] = 255  # "pallet in aisle" marker
        w.write(img)
    w.release()


def _detector():
    def fn(img):
        dets = []
        if img[40, 40].mean() > 128:
            dets += [Detection("person", 0.9, (130, 60, 170, 200)), Detection("no_helmet", 0.8, (140, 60, 160, 90))]
        if img[40, 280].mean() > 128:
            dets.append(Detection("pallet", 0.85, (140, 180, 180, 230)))
        return dets
    return StaticDetector(fn, labels={"person", "no_helmet", "no_vest", "helmet", "vest", "pallet"})


ZONE = [[[0.35, 1.0], [0.4, 0.5], [0.6, 0.5], [0.65, 1.0]]]


@pytest.fixture
def labeled(tmp_path):
    _clip(tmp_path / "cam.mp4")
    labels = {"clips": [{"path": "cam.mp4", "aisle_zones": ZONE, "tags": ["synthetic"], "events": [
        {"kind": "no_helmet", "start_s": 2.0, "end_s": 6.0},
        {"kind": "aisle_obstruction", "start_s": 8.0, "end_s": 11.0, "rare": True},
        {"kind": "spill", "start_s": 4.0, "end_s": 5.0, "rare": True},
    ]}]}
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    return tmp_path / "labels.json"


def test_eval_without_vlm(labeled):
    cfg = Config()
    cfg.reasoning.enabled = False
    rep = evaluate(cfg, _detector(), labeled)
    assert rep["per_kind_recall"] == {"aisle_obstruction": 1.0, "no_helmet": 1.0, "spill": 0.0}
    assert rep["recall"] == round(2 / 3, 4)
    assert rep["rare_recall"] == 0.5
    assert rep["false_positives"] == 0


def test_vlm_rejection_removes_incident(labeled, fake_chat):
    cfg = Config()
    cfg.reasoning.enabled = False

    def answer(messages):
        text = messages[0]["content"][0]["text"]
        return {"content": '{"answer": "no", "reason": "wearing helmet"}' if "hard hat" in text
                else '{"answer": "yes", "reason": "pallet in aisle"}'}

    client = fake_chat([answer] * 50)
    rep = evaluate(cfg, _detector(), labeled, vlm=VLMVerifier(cfg.vlm, client=client))
    assert rep["per_kind_recall"]["no_helmet"] == 0.0
    assert rep["per_kind_recall"]["aisle_obstruction"] == 1.0


def test_engine_writes_incident_log(tmp_path, fake_chat):
    from omniguard.sinks import IncidentSinks

    cfg = Config(streams=[StreamConfig(id="cam", url="unused")])
    cfg.reasoning.close_after_s = 1.0
    nemotron = fake_chat([{"content": '{"title":"No hard hat","severity":"medium","summary":"ok",'
                                      '"recommended_action":"tell supervisor"}'}] * 5)
    sinks = IncidentSinks(str(tmp_path / "inc.jsonl"))
    eng = Engine(cfg, _detector(), reasoner_client=nemotron, sinks=sinks, sync=True)
    img_on = np.zeros((240, 320, 3), np.uint8)
    img_on[20:60, 20:60] = 255
    img_off = np.zeros_like(img_on)
    for i in range(40):
        eng.process([Frame("cam", i, i / FPS, img_on if i < 20 else img_off)])
    eng.close()
    rows = [json.loads(line) for line in (tmp_path / "inc.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    r = rows[0]
    assert r["kind"] == "no_helmet" and r["title"] == "No hard hat" and r["reasoning_source"] == "nemotron"
    assert r["start_iso"].startswith("+") and r["n_observations"] >= 3
