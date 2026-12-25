import copy
import math
import tomllib
from pathlib import Path

import pytest

from cad_motion import units as U
from cad_motion.config import ConfigError, parse

EXAMPLE = Path(__file__).parents[1] / "skills/cad-motion/examples/crank_press/mechanism.toml"
DATA = tomllib.loads(EXAMPLE.read_text(encoding="utf-8"))


def broken(edit):
    d = copy.deepcopy(DATA)
    edit(d)
    with pytest.raises(ConfigError) as e:
        parse(d)
    return str(e.value)


@pytest.mark.parametrize("edit, expected", [
    (lambda d: d["joints"]["rod"].pop("axis"), ["joints.rod", "axis"]),
    (lambda d: d["joints"]["rod"].pop("parent"), ["joints.rod.parent", "缺少"]),
    (lambda d: d["parts"]["rod"].update(mas=1), ["parts.rod.mas", "不認得"]),
    (lambda d: d["parts"]["rod"].update(mass={"kg": -1}), ["parts.rod.mass.kg"]),
    (lambda d: d["joints"]["crank"].update(child="cranc"), ["joints.crank.child", "cranc"]),
    (lambda d: d["joints"]["crank"].pop("range"), ["joints.crank.range"]),
    (lambda d: d["joints"]["slide"].update(child="rod"), ["joints.slide.child", "loops"]),
    (lambda d: d["setups"]["正常"].update(omit=["crank"]), ["setups.正常.omit", "crank"]),
    (lambda d: d["loops"][0].update(at=[1, 2]), ["loops.0.at"]),
])
def test_error_names_part_and_field(edit, expected):
    msg = broken(edit)
    for word in expected:
        assert word in msg


def test_assumptions_are_listed_and_measured_is_not():
    d = copy.deepcopy(DATA)
    d["parts"]["crank"].update(mass={"kg": 0.03, "basis": "measured"}, collision=[{"box": [1, 1, 1], "at": [0, 0, 0]}])
    d["parts"]["rod"].update(mass={"kg": 0.01})
    text = "\n".join(parse(d).assumptions())
    assert "parts.rod" in text and "contact.friction" in text and "materials *" in text and "parts.crank" not in text


def test_units():
    assert U.joint_to_si("revolute", 180) == pytest.approx(math.pi)
    assert U.joint_to_si("slider", 250) == pytest.approx(0.25)
    assert U.joint_from_si("revolute", U.joint_to_si("revolute", 12.3)) == pytest.approx(12.3)
    assert U.friction_to_si("revolute", 1500) == pytest.approx(1.5)
    assert U.friction_to_si("slider", 3) == 3
    # 1 N·mm·s/度：每秒 1 rad（57.3 度）時 57.3 N·mm
    assert U.damping_to_si("revolute", 1) == pytest.approx(0.0572957795)
    assert U.damping_to_si("slider", 1) == pytest.approx(1000)
    assert 1.0 * U.KG_M2 == pytest.approx(1e-6)
