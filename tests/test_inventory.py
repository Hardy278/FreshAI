"""批次库存模型的单元测试。"""

from __future__ import annotations

import unittest

from src.pricing.inventory import InventoryState


class InventoryStateTest(unittest.TestCase):
    def test_sell_uses_earliest_expiring_batch_first(self) -> None:
        inventory = InventoryState()
        inventory.receive(10, shelf_life_days=5, received_day=0)
        inventory.receive(10, shelf_life_days=2, received_day=1)

        sold = inventory.sell(5)

        self.assertEqual(sold, 5)
        self.assertAlmostEqual(inventory.on_hand, 15)
        by_life = {batch.remaining_days: batch.quantity for batch in inventory.batches}
        self.assertAlmostEqual(by_life[2], 5)  # 先卖掉快过期的
        self.assertAlmostEqual(by_life[5], 10)

    def test_tie_breaks_by_arrival_order(self) -> None:
        inventory = InventoryState()
        inventory.receive(3, shelf_life_days=3, received_day=0)
        inventory.receive(4, shelf_life_days=3, received_day=1)

        inventory.sell(2)

        first = next(batch for batch in inventory.batches if batch.received_day == 0)
        second = next(batch for batch in inventory.batches if batch.received_day == 1)
        self.assertAlmostEqual(first.quantity, 1)
        self.assertAlmostEqual(second.quantity, 4)

    def test_end_of_day_expires_after_last_sellable_day(self) -> None:
        inventory = InventoryState()
        inventory.receive(10, shelf_life_days=2, received_day=0)

        self.assertAlmostEqual(inventory.end_of_day(), 0)
        self.assertAlmostEqual(inventory.on_hand, 10)
        self.assertEqual(inventory.batches[0].remaining_days, 1)

        self.assertAlmostEqual(inventory.end_of_day(), 10)
        self.assertAlmostEqual(inventory.on_hand, 0)
        self.assertEqual(inventory.batches, [])

    def test_sell_more_than_available_returns_on_hand(self) -> None:
        inventory = InventoryState()
        inventory.receive(2.5, shelf_life_days=1, received_day=0)

        self.assertAlmostEqual(inventory.sell(10), 2.5)
        self.assertAlmostEqual(inventory.on_hand, 0)

    def test_zero_receipt_is_ignored_and_copy_is_independent(self) -> None:
        inventory = InventoryState()
        inventory.receive(0, shelf_life_days=2, received_day=0)
        inventory.receive(5, shelf_life_days=3, received_day=0)
        clone = inventory.copy()

        clone.sell(4)
        clone.end_of_day()

        self.assertAlmostEqual(inventory.on_hand, 5)
        self.assertAlmostEqual(clone.on_hand, 1)
        self.assertEqual(inventory.batches[0].remaining_days, 3)

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            InventoryState().receive(-1, shelf_life_days=2, received_day=0)
        with self.assertRaises(ValueError):
            InventoryState().receive(1, shelf_life_days=0, received_day=0)
        with self.assertRaises(ValueError):
            InventoryState().sell(-1)
        with self.assertRaises(ValueError):
            InventoryState().receive(1, shelf_life_days=2, received_day=-1)


if __name__ == "__main__":
    unittest.main()
