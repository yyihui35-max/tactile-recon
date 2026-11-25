"""模型目录状态、异常配置与安全展示；不加载权重或改写模型配置。"""
from copy import deepcopy
import xml.etree.ElementTree as ET

import pytest
import yaml

from app import main as ui


def config_file(tmp_path, models):
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(models, allow_unicode=True), encoding="utf-8")
    return path


def cards(path):
    return {item.attrib["data-model"]: item for item in ET.fromstring(ui.render_model_cards(path))}


def status(card):
    return card.find("span").text


def test_metadata_has_complete_input_output_descriptions():
    assert len(ui.MODEL_METADATA) == 4
    required = {"display_name", "status", "description", "input_text", "input_detail", "output_text", "output_detail"}
    for meta in ui.MODEL_METADATA.values():
        assert required <= meta.keys()
        assert all(isinstance(meta[field], str) and meta[field] for field in required)
        assert meta["status"] in {"ready", "pending"}


def test_real_config_matches_ready_model_and_three_pending_models():
    rendered = cards(ui.REPO_ROOT / "configs/models.yaml")
    assert status(rendered["neu_det_yolo26n"]) == "已就绪"
    assert rendered["neu_det_yolo26n"].find("span").attrib["class"] == "chip ok"
    assert [status(rendered[name]) for name in ui.MODEL_METADATA if name != "neu_det_yolo26n"] == ["待接入"] * 3
    for item in rendered.values():
        assert item.tag == "article" and item.find("h3").text
        io = item.find("div")
        assert len(io.findall("div")) == 2
        assert io.find("svg").attrib["aria-hidden"] == "true"


def test_configuration_and_metadata_both_required_for_ready(tmp_path):
    path = config_file(tmp_path, {"biosys_hardness": {"class": "future.Model"}})
    rendered = cards(path)
    assert status(rendered["neu_det_yolo26n"]) == "待接入"
    assert status(rendered["biosys_hardness"]) == "待接入"


@pytest.mark.parametrize("content", ["", "[]", "scalar", "broken: [", "neu_det_yolo26n: null"])
def test_empty_or_invalid_config_does_not_claim_ready(tmp_path, content):
    path = tmp_path / "models.yaml"
    path.write_text(content)
    rendered = cards(path)
    assert len(rendered) == 4 and all(status(item) == "待接入" for item in rendered.values())


def test_missing_config_has_pending_catalog(tmp_path):
    assert all(status(item) == "待接入" for item in cards(tmp_path / "absent.yaml").values())


def test_unknown_configured_model_remains_visible_and_escaped(tmp_path):
    name = '<script>alert("model")</script>'
    rendered = ui.render_model_cards(config_file(tmp_path, {name: {"class": "future.Model"}}))
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered
    unknown = ET.fromstring(rendered).findall("article")[-1]
    assert unknown.attrib["data-model"] == name
    assert unknown.find("h3").text == name and status(unknown) == "待接入"


def test_metadata_is_escaped_in_every_display_field(tmp_path, monkeypatch):
    meta = deepcopy(ui.MODEL_METADATA)
    for field in ("display_name", "description", "input_text", "input_detail", "output_text", "output_detail"):
        meta["neu_det_yolo26n"][field] = '<img src="x" onerror="bad()"> & text'
    monkeypatch.setattr(ui, "MODEL_METADATA", meta)
    rendered = ui.render_model_cards(config_file(tmp_path, {}))
    assert "<img" not in rendered and rendered.count("&lt;img") == 6
    ET.fromstring(rendered)


def test_render_reads_config_without_loading_weights_or_writing_files(tmp_path, monkeypatch):
    path = config_file(tmp_path, {"neu_det_yolo26n": {"class": "future.Model", "weights": "absent.pt"}})
    before = path.read_bytes(), path.stat().st_mtime_ns
    monkeypatch.setattr(ui, "create_model", lambda *a, **kw: pytest.fail("目录不得实例化模型"))
    assert status(cards(path)["neu_det_yolo26n"]) == "已就绪"
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert list(tmp_path.iterdir()) == [path]


def test_default_path_uses_repository_config_instead_of_working_directory(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    config_file(tmp_path / "configs", {})
    monkeypatch.setattr(ui, "REPO_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path.parent)
    assert "已就绪" not in ui.render_model_cards()
