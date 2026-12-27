"""批次库存模型：先到期先出（FEFO）与每日过期。

每个批次用“剩余可售天数”表示保质状态：
- remaining_days = L 表示从今天起还能卖 L 天（今天算第一天）；
- 每天结束后调用 end_of_day()，各批次剩余天数减 1，减到 0 的未售部分报废。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def _validate_quantity(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} 必须是数值，收到：{value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} 必须是有限数值，收到：{value!r}")
    if value < 0:
        raise ValueError(f"{name} 不能为负数")


@dataclass
class InventoryBatch:
    """同一批到货的库存。"""

    quantity: float
    remaining_days: int
    received_day: int
    sequence: int = 0

    def __post_init__(self) -> None:
        _validate_quantity(self.quantity, "quantity")
        if not isinstance(self.remaining_days, int) or isinstance(self.remaining_days, bool):
            raise TypeError("remaining_days 必须是整数")
        if self.remaining_days < 1:
            raise ValueError("remaining_days 必须大于等于 1")
        if not isinstance(self.received_day, int) or isinstance(self.received_day, bool):
            raise TypeError("received_day 必须是整数")
        if self.received_day < 0:
            raise ValueError("received_day 不能为负数")


@dataclass
class InventoryState:
    """由多个批次组成的库存状态。"""

    batches: list[InventoryBatch] = field(default_factory=list)

    @property
    def on_hand(self) -> float:
        return float(sum(batch.quantity for batch in self.batches))

    def receive(self, quantity: float, shelf_life_days: int, received_day: int) -> None:
        """新到一批货（数量为 0 时忽略）。"""

        _validate_quantity(quantity, "quantity")
        if not isinstance(shelf_life_days, int) or isinstance(shelf_life_days, bool):
            raise TypeError("shelf_life_days 必须是整数")
        if shelf_life_days < 1:
            raise ValueError("shelf_life_days 必须大于等于 1")
        if not isinstance(received_day, int) or isinstance(received_day, bool):
            raise TypeError("received_day 必须是整数")
        if received_day < 0:
            raise ValueError("received_day 不能为负数")
        if quantity == 0:
            return

        sequence = self._next_sequence()
        self.batches.append(
            InventoryBatch(
                quantity=float(quantity),
                remaining_days=shelf_life_days,
                received_day=received_day,
                sequence=sequence,
            )
        )

    def _next_sequence(self) -> int:
        if not self.batches:
            return 0
        return max(batch.sequence for batch in self.batches) + 1

    def _ordered_batches(self) -> list[InventoryBatch]:
        """先到期先卖；剩余天数相同时先到的先卖。"""

        return sorted(
            (batch for batch in self.batches if batch.quantity > 0),
            key=lambda batch: (batch.remaining_days, batch.received_day, batch.sequence),
        )

    def sell(self, quantity: float) -> float:
        """按先到期先出规则卖出，返回实际卖出数量。"""

        _validate_quantity(quantity, "quantity")
        remaining_to_sell = float(quantity)
        sold = 0.0

        for batch in self._ordered_batches():
            if remaining_to_sell <= 0:
                break
            take = min(batch.quantity, remaining_to_sell)
            batch.quantity -= take
            remaining_to_sell -= take
            sold += take

        self.batches = [batch for batch in self.batches if batch.quantity > 1e-12]
        return sold

    def end_of_day(self) -> float:
        """一天结束：剩余可售天数减 1，到期未售部分报废并返回数量。"""

        expired = 0.0
        kept: list[InventoryBatch] = []

        for batch in self.batches:
            batch.remaining_days -= 1
            if batch.remaining_days <= 0:
                expired += batch.quantity
            elif batch.quantity > 0:
                kept.append(batch)

        self.batches = kept
        return float(expired)

    def copy(self) -> "InventoryState":
        """返回互不影响的新副本，供定价比较不同价格方案时使用。"""

        return InventoryState(
            batches=[
                InventoryBatch(
                    quantity=batch.quantity,
                    remaining_days=batch.remaining_days,
                    received_day=batch.received_day,
                    sequence=batch.sequence,
                )
                for batch in self.batches
            ]
        )
