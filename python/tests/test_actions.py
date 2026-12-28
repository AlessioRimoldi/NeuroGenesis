"""mc/actions.py: AgentAction helpers; bad names are rejected with the valid ones listed."""

import pytest

from neurogenesis.mc.actions import action


@pytest.mark.parametrize("kw", [{"keys": ["fly"]}, {"inventory": "shake"}, {"clicks": [(0, 0, "double")]}])
def test_bad_names_raise_value_error_listing_the_valid_ones(kw):
    with pytest.raises(ValueError, match="valid"):
        action(0, **kw)


def test_good_names():
    a = action(0, ["forward"], inventory="open", clicks=[(5, 0, "quick_move")])
    assert a.forward and a.inventory == 1 and a.clicks[0].mode == 1
