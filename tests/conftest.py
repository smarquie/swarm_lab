"""Shared test setup.

The prompt protocol version is a module-level setting (swarm_lab.learning.protocol.PROMPT_VERSION). The joint tests
switch it to ls-4; without this fixture the hidden-profile tests that run after them would see ls-4 instead of their
default and fail. Each test now starts from, and leaves, the version that was set before it.
"""
import pytest

from swarm_lab.learning import protocol as pr


@pytest.fixture(autouse=True)
def _restore_prompt_version():
    before = pr.PROMPT_VERSION
    yield
    pr.set_version(before)
