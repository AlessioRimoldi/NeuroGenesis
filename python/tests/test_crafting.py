"""mc/crafting.py without a server: RecipeBook lookups and what craft() asks for.

craft() needs a RecipeInfo (it knows the station): with a bare display id it cannot tell whether slot 0 is the
result (crafting) or the input (furnaces), so ints are refused.
"""

import pytest

from neurogenesis.mc.crafting import RecipeBook, Station, craft
from neurogenesis.mc.v1 import action_pb2, control_pb2

SPEC = control_pb2.Spec(
    item_vocab=["minecraft:air", "minecraft:oak_planks", "minecraft:iron_ingot"],
    recipe_vocab=[
        control_pb2.RecipeInfo(display_id=0, recipe_id="minecraft:oak_planks", result_item=1, station=Station.INVENTORY_2X2),
        control_pb2.RecipeInfo(display_id=1, recipe_id="minecraft:iron_ingot_from_smelting_raw_iron", result_item=2,
                               station=Station.FURNACE),
    ],
)


def test_find_by_recipe_id_or_result_item():
    book = RecipeBook(SPEC)
    assert book.find("oak_planks").display_id == 0
    assert book.find("minecraft:iron_ingot").display_id == 1
    assert book.find("iron_ingot", station=Station.FURNACE).display_id == 1
    with pytest.raises(KeyError):
        book.find("diamond")


def test_crafting_takes_the_result_from_slot_0():
    a = craft(0, RecipeBook(SPEC).find("oak_planks"), max_sets=True)
    assert a.inventory == action_pb2.INVENTORY_OPEN
    assert a.recipes[0].recipe == 0 and a.recipes[0].max
    assert [(c.slot, c.mode) for c in a.clicks] == [(0, action_pb2.CLICK_QUICK_MOVE)]


def test_smelting_takes_nothing():
    """Slot 0 of a furnace is its input: taking it would undo the placement."""
    a = craft(0, RecipeBook(SPEC).find("iron_ingot"), open_inventory=False)
    assert a.recipes[0].recipe == 1 and not a.clicks and a.inventory == action_pb2.INVENTORY_NONE


def test_a_bare_display_id_is_refused():
    with pytest.raises(TypeError):
        craft(0, 1)
