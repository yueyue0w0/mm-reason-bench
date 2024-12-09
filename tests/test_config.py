from mmreason.config import Config, load, merge


def test_attribute_access():
    c = Config({"a": {"b": 1}})
    assert c.a.b == 1


def test_merge_replaces_lists():
    base = Config({"x": [1, 2, 3], "y": 5})
    out = merge(base, {"x": [9]})
    assert out.x == [9]
    assert out.y == 5


def test_merge_nested():
    base = Config({"model": {"name": "a", "kwargs": {"lr": 1e-4}}})
    out = merge(base, {"model": {"kwargs": {"lr": 2e-4}}})
    assert out.model.name == "a"
    assert out.model.kwargs.lr == 2e-4


def test_load_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("foo:\n  bar: 7\n")
    c = load(p)
    assert c.foo.bar == 7
