"""HierarchyNode class for representing feature hierarchy trees."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sae_lens.synthetic.hierarchy.validation import validate_hierarchy

_NODE_DICT_KEYS = frozenset(
    {
        "feature_index",
        "children",
        "mutually_exclusive_children",
        "scale_children_by_parent",
        "id",
        "feature_id",
    }
)


class HierarchyNode:
    """
    Represents a node in a feature hierarchy tree.

    Used to define hierarchical dependencies between features. Children are
    deactivated when their parent is inactive, and children can optionally
    be mutually exclusive.

    Use `hierarchy_modifier()` to create an ActivationsModifier from one or
    more HierarchyNode trees.


    Attributes:
        feature_index: Index of this feature in the activation tensor
        children: Child HierarchyNode nodes
        mutually_exclusive_children: If True, at most one child is active per sample
        scale_children_by_parent: If True, rescale child activations by
            parent_activation / parent_mean instead of binary gating
        feature_id: Optional identifier for debugging
    """

    children: Sequence[HierarchyNode]
    feature_index: int | None
    scale_children_by_parent: bool

    @classmethod
    def from_dict(cls, tree_dict: dict[str, Any]) -> HierarchyNode:
        """
        Create a HierarchyNode from a dictionary specification.

        Args:
            tree_dict: Dictionary with keys:

                - feature_index (optional): Index in the activation tensor
                - children (optional): List of child tree dictionaries
                - mutually_exclusive_children (optional): Whether children are exclusive
                - scale_children_by_parent (optional): Whether to rescale children
                - id (optional): Identifier for this node. `feature_id`, the key
                  that `Hierarchy.to_dict()` writes, is read as well.

        Returns:
            HierarchyNode instance

        Raises:
            ValueError: If the dictionary has a key that is not listed above
        """
        unknown_keys = set(tree_dict) - _NODE_DICT_KEYS
        if unknown_keys:
            # e.g. a nested {parent: {child: {}}} dict, which would otherwise be
            # read as a node with no feature and no children
            raise ValueError(
                f"Unknown keys in hierarchy node dict: {sorted(map(str, unknown_keys))}. "
                f"Allowed keys are {sorted(_NODE_DICT_KEYS)}."
            )
        children = [
            HierarchyNode.from_dict(child_dict)
            for child_dict in tree_dict.get("children", [])
        ]
        return cls(
            feature_index=tree_dict.get("feature_index"),
            children=children,
            mutually_exclusive_children=tree_dict.get(
                "mutually_exclusive_children", False
            ),
            scale_children_by_parent=tree_dict.get("scale_children_by_parent", False),
            feature_id=tree_dict.get("id", tree_dict.get("feature_id")),
        )

    def __init__(
        self,
        feature_index: int | None = None,
        children: Sequence[HierarchyNode] | None = None,
        mutually_exclusive_children: bool = False,
        scale_children_by_parent: bool = False,
        feature_id: str | None = None,
    ):
        """
        Create a new HierarchyNode.

        Args:
            feature_index: Index of this feature in the activation tensor.
                Use None for organizational nodes that don't correspond to a feature.
            children: Child nodes that depend on this feature
            mutually_exclusive_children: If True, only one child can be active per sample
            scale_children_by_parent: If True, rescale child activations by
                parent_activation / parent_mean instead of binary gating
            feature_id: Optional identifier for debugging
        """
        self.feature_index = feature_index
        self.children = children or []
        self.mutually_exclusive_children = mutually_exclusive_children
        self.scale_children_by_parent = scale_children_by_parent
        self.feature_id = feature_id

        if self.mutually_exclusive_children and len(self.children) < 2:
            raise ValueError("Need at least 2 children for mutual exclusion")

    def get_all_feature_indices(self) -> list[int]:
        """Get all feature indices in this subtree."""
        indices = []
        if self.feature_index is not None:
            indices.append(self.feature_index)
        for child in self.children:
            indices.extend(child.get_all_feature_indices())
        return indices

    def validate(self) -> None:
        """
        Validate the hierarchy structure.

        Checks that:
        1. There are no loops (no node is its own ancestor)
        2. Each node has at most one parent (no node appears in multiple children lists)

        Raises:
            ValueError: If the hierarchy is invalid
        """
        validate_hierarchy([self])

    def __repr__(self, indent: int = 0) -> str:
        s = " " * (indent * 2)
        s += str(self.feature_index) if self.feature_index is not None else "-"
        s += "x" if self.mutually_exclusive_children else " "
        s += "R" if self.scale_children_by_parent else " "
        if self.feature_id:
            s += f" ({self.feature_id})"

        for child in self.children:
            s += "\n" + child.__repr__(indent + 2)
        return s

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HierarchyNode):
            return NotImplemented
        if self.feature_index != other.feature_index:
            return False
        if self.mutually_exclusive_children != other.mutually_exclusive_children:
            return False
        if self.scale_children_by_parent != other.scale_children_by_parent:
            return False
        if self.feature_id != other.feature_id:
            return False
        if len(self.children) != len(other.children):
            return False
        return all(a == b for a, b in zip(self.children, other.children, strict=True))
