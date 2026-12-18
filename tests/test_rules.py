from omniguard.config import RulesConfig, StreamConfig
from omniguard.rules import RuleEngine, TemporalFilter
from omniguard.types import Detection, Violation


def engine(labels=None, zones=None):
    return RuleEngine(RulesConfig(), StreamConfig(id="s0", url="x", aisle_zones=zones or []), model_labels=labels)


def test_negative_class_attached_to_person(frame):
    e = engine(labels={"person", "no_helmet", "no_vest", "helmet", "vest"})
    p = Detection("person", 0.9, (100, 100, 160, 300), track_id=7)
    nh = Detection("no_helmet", 0.8, (115, 100, 145, 140))
    vest = Detection("vest", 0.9, (105, 150, 155, 230))
    out = e.evaluate(frame(), [p, nh, vest])
    kinds = {(v.kind, v.track_id) for v in out}
    assert ("no_helmet", 7) in kinds
    assert not any(v.kind == "no_vest" for v in out)


def test_positive_only_model_infers_missing_ppe(frame):
    e = engine(labels={"person", "helmet", "vest"})
    p = Detection("person", 0.9, (100, 100, 160, 300), track_id=1)
    helmet = Detection("helmet", 0.9, (115, 98, 145, 130))
    out = e.evaluate(frame(), [p, helmet])
    assert [v.kind for v in out] == ["no_vest"]


def test_small_person_ignored(frame):
    e = engine(labels={"person", "helmet", "vest"})
    out = e.evaluate(frame(), [Detection("person", 0.9, (10, 10, 20, 30))])
    assert out == []


def test_aisle_obstruction(frame):
    zone = [[0.4, 1.0], [0.4, 0.5], [0.6, 0.5], [0.6, 1.0]]
    e = engine(zones=[zone])
    inside = Detection("pallet", 0.8, (280, 300, 340, 400))  # foot (310, 400) is inside
    outside = Detection("pallet", 0.8, (10, 300, 60, 400))
    out = e.evaluate(frame(), [inside, outside])
    assert len(out) == 1 and out[0].kind == "aisle_obstruction"


def test_forklift_proximity(frame):
    e = engine(labels={"person", "forklift"})
    p = Detection("person", 0.9, (100, 100, 140, 300))
    near = Detection("forklift", 0.9, (180, 120, 400, 320))  # gap 40px < 0.6 * 200
    out = e.evaluate(frame(), [p, near])
    assert [v.kind for v in out] == ["person_near_forklift"]
    far = Detection("forklift", 0.9, (400, 120, 600, 320))
    assert e.evaluate(frame(), [p, far]) == []


def test_temporal_filter_k_of_n():
    tf = TemporalFilter(window=4, hits=3)

    def v():
        return Violation("no_helmet", "s0", 0, 0, (0, 0, 1, 1), 0.9, track_id=1)

    assert tf.update("s0", [v()]) == []
    assert tf.update("s0", []) == []
    assert tf.update("s0", [v()]) == []
    assert len(tf.update("s0", [v()])) == 1
