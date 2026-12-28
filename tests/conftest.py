"""Shared test setup.

Every test gets its own temporary owner file, so tests never read or change
the real data/owner.json. Older tests that pass owner_id in their config are
given that owner automatically. Every test also gets pretend free disk space,
so results don't depend on how full the real disk is.
"""

import pytest

from localchat import owner as owner_module
from localchat import pulling
from localchat.context import GB
from localchat.engine import ChatEngine
from localchat.owner import Owner, OwnerInfo


@pytest.fixture(autouse=True)
def isolated_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(owner_module, "DEFAULT_PATH", tmp_path / "owner.json")

    real_init = ChatEngine.__init__

    def init_with_config_owner(self, channel, llm, config, store, owner=None, public_key=None):
        config_owner_id = getattr(config, "owner_id", None)
        if owner is None and config_owner_id:
            owner = Owner(tmp_path / "owner.json")
            owner.save(OwnerInfo(user_id=config_owner_id, label="Test owner"))
        real_init(self, channel, llm, config, store, owner=owner, public_key=public_key)

    monkeypatch.setattr(ChatEngine, "__init__", init_with_config_owner)


@pytest.fixture(autouse=True)
def plenty_of_disk(monkeypatch):
    monkeypatch.setattr(pulling, "free_disk_bytes", lambda: 500 * GB)