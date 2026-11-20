"""Houses rebuilt from their seed equal the saved pool (used by the Gazebo export and runner)."""

import pytest

from trustmap.generator import generate_house
from trustmap.house import House
from trustmap.pool import check_rebuilt_house, pool_path

pytestmark = pytest.mark.skipif(not pool_path("test").exists(), reason="build the pools first: python -m trustmap.pool")


@pytest.mark.parametrize("seed", [200_000, 200_001, 200_002, 200_003])
def test_exported_test_houses_match_the_pool(seed):
    check_rebuilt_house(generate_house(seed).house)


def test_a_changed_house_is_caught():
    house = generate_house(200_000).house
    changed = House(room_types=house.room_types, distances=house.distances * 1.01, seed=house.seed)
    with pytest.raises(RuntimeError):
        check_rebuilt_house(changed)
