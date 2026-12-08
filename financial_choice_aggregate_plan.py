"""Reserve the incumbent's ordinary, premium and total balances before a bundle probe."""

from dataclasses import dataclass

from financial_choice_budget import reserve_bound


@dataclass(frozen=True)
class PurchaseReserve:
    ordinary: int
    premium: int
    cash: int


@dataclass(frozen=True)
class AggregateAdvance:
    product: object
    reserve: PurchaseReserve
    covered_orders: tuple[str, ...]


def aggregate_advance(products, incumbent, fresh, rates, ordinary, premium, cash, reference_cash, *,
                      same_only=False, preferred=None, dynamic_limit=None):
    """Choose a funded observation bundle before the reference acquires evidence.

    A fixed rank has a known maximum prefix; a dynamic rank supplies its first
    order and a signed residual cap. Covered orders use the same observations
    at no additional physical fee.
    """
    planned = sum(p.fee for p in incumbent)
    candidates = []
    for product in products:
        bought = fresh[product.name]
        if not bought:
            continue
        considered = incumbent if dynamic_limit is None else [p for p in products if p.fee <= dynamic_limit]
        replaced = tuple(p for p in considered if fresh[p.name] <= bought and (not same_only or p.name == product.name))
        # Only the first order is unavoidable. Later reuse cannot fund a prepayment
        # if the reference might stop before reaching that order.
        first = incumbent[0] if incumbent else None
        immediate = first.fee if first in replaced else 0
        if dynamic_limit is not None and first is not None:
            prices = [p.fee for p in considered if p != first and p not in replaced]
            market_reserve = first.fee - immediate + reserve_bound(prices, dynamic_limit - first.fee, packed=True)
        else:
            market_reserve = planned - sum(p.fee for p in replaced)
        reserve = PurchaseReserve(market_reserve, market_reserve, reference_cash - immediate)
        if (product.fee + reserve.ordinary > ordinary or product.fee + reserve.premium > premium
                or product.fee + reserve.cash > cash):
            continue
        uncovered = len(bought - rates.keys())
        path = AggregateAdvance(product, reserve, tuple(p.name for p in replaced))
        candidates.append((product.name != preferred, -uncovered, -len(bought), product.fee, product.name, path))
    return min(candidates)[-1] if candidates else None
