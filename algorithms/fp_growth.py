from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

FrequentItemsets = dict[frozenset[int], int]


class FPNode:
    __slots__ = ("item", "count", "parent", "children", "node_link")

    def __init__(self, item: int | None, count: int, parent: FPNode | None) -> None:
        self.item = item
        self.count = count
        self.parent = parent
        self.children: dict[int, FPNode] = {}
        self.node_link: FPNode | None = None


def _link_header(header: dict[int, FPNode | None], node: FPNode) -> None:
    item = node.item
    assert item is not None
    head = header.get(item)
    if head is None:
        header[item] = node
    else:
        cur = head
        while cur.node_link is not None:
            cur = cur.node_link
        cur.node_link = node


def _insert_transaction(
    ordered_items: list[int],
    root: FPNode,
    header: dict[int, FPNode | None],
) -> None:
    if not ordered_items:
        return
    first = ordered_items[0]
    if first in root.children:
        root.children[first].count += 1
        child = root.children[first]
    else:
        child = FPNode(first, 1, root)
        root.children[first] = child
        _link_header(header, child)
    _insert_transaction(ordered_items[1:], child, header)


def _ascend_prefix(node: FPNode) -> list[int]:
    path: list[int] = []
    parent = node.parent
    while parent is not None and parent.item is not None:
        path.append(parent.item)
        parent = parent.parent
    path.reverse()
    return path


def _conditional_paths(header_head: FPNode | None) -> list[tuple[list[int], int]]:
    paths: list[tuple[list[int], int]] = []
    cur = header_head
    while cur is not None:
        prefix = _ascend_prefix(cur)
        if prefix:
            paths.append((prefix, cur.count))
        cur = cur.node_link
    return paths


def _sum_chain_support(head: FPNode | None) -> int:
    s = 0
    cur = head
    while cur is not None:
        s += cur.count
        cur = cur.node_link
    return s


def _mine(
    header: dict[int, FPNode | None],
    min_support: int,
    prefix: list[int],
    out: FrequentItemsets,
    max_itemset_size: int,
) -> None:
    # Process least frequent items first (ascending total support in nodelink chain)
    items_with_support: list[tuple[int, int]] = []
    for item, head in header.items():
        if head is None:
            continue
        sup = _sum_chain_support(head)
        if sup >= min_support:
            items_with_support.append((sup, item))
    items_with_support.sort(key=lambda x: (x[0], x[1]))

    for _sup_item, item in items_with_support:
        beta = prefix + [item]
        if len(beta) > max_itemset_size:
            continue
        chain_support = _sum_chain_support(header[item])
        if chain_support >= min_support:
            out[frozenset(beta)] = chain_support

        if len(beta) >= max_itemset_size:
            continue

        cond_paths = _conditional_paths(header[item])
        if not cond_paths:
            continue

        # Local counts for items in conditional paths
        local_counts: dict[int, int] = defaultdict(int)
        for path, cnt in cond_paths:
            for x in path:
                local_counts[x] += cnt
        frequent_local = {i for i, c in local_counts.items() if c >= min_support}
        if not frequent_local:
            continue

        sub_root = FPNode(None, 0, None)
        sub_header: dict[int, FPNode | None] = {}
        for path, cnt in cond_paths:
            filtered = [x for x in path if x in frequent_local]
            if not filtered:
                continue
            filtered.sort(key=lambda x: (-local_counts[x], x))
            _insert_transaction_with_count(filtered, sub_root, sub_header, cnt)

        if sub_header:
            _mine(sub_header, min_support, beta, out, max_itemset_size)


def _insert_transaction_with_count(
    ordered_items: list[int],
    root: FPNode,
    header: dict[int, FPNode | None],
    transaction_count: int,
) -> None:
    if not ordered_items:
        return
    first = ordered_items[0]
    if first in root.children:
        root.children[first].count += transaction_count
        child = root.children[first]
    else:
        child = FPNode(first, transaction_count, root)
        root.children[first] = child
        _link_header(header, child)
    _insert_transaction_with_count(ordered_items[1:], child, header, transaction_count)


def mine_fp_growth(
    transactions: Sequence[frozenset[int]],
    min_support: int,
    max_itemset_size: int = 3,
) -> FrequentItemsets:
    """
    FP-Growth: all frequent itemsets (sizes 1..max_itemset_size) with given min_support.
    """
    if min_support < 1:
        raise ValueError("min_support must be at least 1")
    if max_itemset_size < 1:
        raise ValueError("max_itemset_size must be at least 1")
    if not transactions:
        return {}

    global_counts: dict[int, int] = defaultdict(int)
    for basket in transactions:
        for item in basket:
            global_counts[item] += 1

    frequent_1 = {i: c for i, c in global_counts.items() if c >= min_support}
    if not frequent_1:
        return {}

    root = FPNode(None, 0, None)
    header: dict[int, FPNode | None] = {}

    for basket in transactions:
        items_in = [i for i in basket if i in frequent_1]
        if not items_in:
            continue
        # Most frequent first, so baskets share prefixes and the tree stays small.
        items_in.sort(key=lambda x: (-frequent_1[x], x))
        _insert_transaction(items_in, root, header)

    out: FrequentItemsets = {frozenset([i]): frequent_1[i] for i in frequent_1}
    if header:
        _mine(header, min_support, [], out, max_itemset_size)
    return out
