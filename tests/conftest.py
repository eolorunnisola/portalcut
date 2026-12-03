import pytest


@pytest.fixture(autouse=True)
def _no_modal(monkeypatch):
    """Tests never call Modal, even on a machine where `modal setup` was run."""
    from portalcut import cloud
    monkeypatch.setattr(cloud, "available", lambda: False)
