"""Rcon against the live server (pytest -m server): long answers come back whole."""

import pytest

pytestmark = pytest.mark.server


def test_a_long_answer_does_not_leak_into_the_next_command(rcon):
    long = rcon.command("help")
    assert len(long) > 4096                      # more than one RCON packet
    assert "/give" in long and "/tp" in long   # early and late commands of the list are both there
    assert rcon.command("list").startswith("There are")
