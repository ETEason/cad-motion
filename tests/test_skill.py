"""skill 說明和程式不能對不上。"""
import json
import re
import tomllib
from pathlib import Path

from cad_motion import config
from cad_motion.config import _Strict, parse

ROOT = Path(__file__).parents[1]
SKILL = ROOT / "skills/cad-motion"
read = lambda p: (SKILL / p).read_text(encoding="utf-8")
block = lambda text, lang: re.search(rf"```{lang}\n(.*?)```", text, re.S)[1]


def test_config_reference_is_valid_toml_and_lists_every_field():
    text = block(read("references/config.md"), "toml")
    data = tomllib.loads(text)
    data["joints"].update(arm_l={"type": "fixed", "parent": "base", "child": "arm_l"}, arm_r={"type": "fixed", "parent": "base", "child": "arm_r"})
    data["joints"].update({n: {"type": "fixed", "parent": "base", "child": n} for n in ("rod", "rocker", "screen")}, tube={"type": "slider", "parent": "base", "child": "tube", "at": [0, 0, 0], "axis": [1, 0, 0], "range": [0, 50]},
                          leg={"type": "revolute", "parent": "base", "child": "leg", "at": [0, 0, 0], "axis": [1, 0, 0], "range": [0, 180]})
    data["parts"].update({n: {} for n in ("arm_l", "arm_r", "rod", "rocker", "screen", "tube", "leg")})
    parse(data)
    models = [m for m in vars(config).values() if isinstance(m, type) and issubclass(m, _Strict) and m is not _Strict]
    missing = [f"{m.__name__}.{f.alias or n}" for m in models for n, f in m.model_fields.items() if not re.search(rf"\b{f.alias or n}\b", text)]
    assert not missing


def test_calc_reference_runs(tmp_path):
    from cad_motion.calc import load_calc

    p = tmp_path / "calc.py"
    p.write_text(block(read("references/calc.md"), "python"), encoding="utf-8")
    c = load_calc(p)
    assert c.run(c.defaults)["moment"] == 1000


def test_versions_and_links_agree():
    v = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert json.loads((ROOT / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))["version"] == v
    for text in (read("SKILL.md"), (ROOT / "README.md").read_text(encoding="utf-8")):
        assert re.findall(r"tags/v([\d.]+)\.zip", text) == [v]
    for f in ("SKILL.md", "references/config.md", "references/calc.md"):
        for link in re.findall(r"\]\((?!http)([^)#]+)\)", read(f)):
            assert (SKILL / f).parent.joinpath(link).exists(), link
