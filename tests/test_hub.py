"""The Hub sync rules that decide what a resumed Kaggle session keeps (no network here)."""

from firewall.hub import PeriodicPush, merge_tree


def test_merge_never_replaces_a_local_file_with_a_smaller_one(tmp_path):
    hub, local = tmp_path / "hub", tmp_path / "local"
    (hub / "sub").mkdir(parents=True)
    local.mkdir()
    (hub / "old.jsonl").write_text("a\n")  # Hub copy is older (smaller) than the local one
    (local / "old.jsonl").write_text("a\nb\n")
    (hub / "new.jsonl").write_text("a\nb\nc\n")  # Hub copy has more finished runs
    (local / "new.jsonl").write_text("a\n")
    (hub / "sub" / "run.json").write_text("{}")  # only on the Hub
    copied = merge_tree(hub, local)
    assert sorted(p.relative_to(local).as_posix() for p in copied) == ["new.jsonl", "sub/run.json"]
    assert (local / "old.jsonl").read_text() == "a\nb\n"
    assert (local / "new.jsonl").read_text() == "a\nb\nc\n"
    assert merge_tree(hub, local) == []  # second pull: nothing new


def test_periodic_push_only_sends_changes_and_survives_failures(tmp_path):
    path = tmp_path / "ckpt.jsonl"
    sent, fail = [], {"next": False}

    def push(p):
        if fail["next"]:
            fail["next"] = False
            raise OSError("network down")
        sent.append(p.read_text())

    pusher = PeriodicPush(path, push, every_s=3600)  # thread never fires; drive it by hand
    assert pusher.push_if_changed() is False  # no file yet
    path.write_text("run1\n")
    assert pusher.push_if_changed() is True
    assert pusher.push_if_changed() is False  # unchanged: no new commit
    path.write_text("run1\nrun2\n")
    fail["next"] = True
    assert pusher.push_if_changed() is False and pusher.failures == 1
    assert pusher.start().stop() is True  # stop() makes the last push
    assert sent == ["run1\n", "run1\nrun2\n"]


def test_periodic_push_stop_reports_unsaved_file(tmp_path):
    path = tmp_path / "ckpt.jsonl"
    path.write_text("run1\n")

    def push(p):
        raise OSError("network down")

    assert PeriodicPush(path, push, every_s=3600).start().stop() is False


def test_bigger_on_hub_finds_files_a_push_would_shrink(tmp_path):
    from firewall.hub import bigger_on_hub

    (tmp_path / "pilot").mkdir()
    (tmp_path / "old.jsonl").write_text("a\n")  # Hub has more runs: keep the Hub's
    (tmp_path / "new.jsonl").write_text("a\nb\n")  # local has more runs: push it
    (tmp_path / "pilot" / "run.json").write_text("{}")  # not on the Hub yet: push it
    sizes = {"data/partial/old.jsonl": 6, "data/partial/new.jsonl": 2, "other/x": 99}
    assert bigger_on_hub(tmp_path, "data/partial/", sizes) == ["old.jsonl"]
    assert bigger_on_hub(tmp_path / "old.jsonl", "data/partial/old.jsonl", sizes) == ["old.jsonl"]
    assert bigger_on_hub(tmp_path / "new.jsonl", "data/partial/new.jsonl", sizes) == []


def test_push_never_shrinks_a_hub_checkpoint(tmp_path, monkeypatch):
    import pytest

    from firewall import hub

    calls = []

    class FakeApi:
        def list_repo_tree(self, repo_id, recursive):
            from types import SimpleNamespace as NS

            return [NS(path="data/partial/old.jsonl", size=100), NS(path="data/partial")]

        def upload_folder(self, **kw):
            calls.append(("folder", kw["ignore_patterns"]))

        def upload_file(self, **kw):
            calls.append(("file", kw["path_in_repo"]))

    monkeypatch.setattr(hub, "api", FakeApi)
    folder = tmp_path / "partial"
    folder.mkdir()
    (folder / "old.jsonl").write_text("a\n")
    (folder / "new.jsonl").write_text("a\n")
    assert hub.push(folder, "data/partial", "me/runs") is True
    assert calls[-1] == ("folder", ["smoke/*", "**/__pycache__/*", "old.jsonl"])
    with pytest.raises(ValueError, match="bigger"):
        hub.push(folder / "old.jsonl", "data/partial/old.jsonl", "me/runs")
    assert hub.push(folder / "new.jsonl", "data/partial/new.jsonl", "me/runs") is True
    assert calls[-1] == ("file", "data/partial/new.jsonl")
    assert hub.push(tmp_path / "missing", "logs", "me/runs") is False
