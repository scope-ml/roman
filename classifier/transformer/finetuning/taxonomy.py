"""Ordered taxonomy mappings shared by training, calibration, and inference."""

import copy
import json
from pathlib import Path

import torch


class Taxonomy:
    def __init__(self, definition):
        self.definition = copy.deepcopy(definition)
        leaves = definition.get("leaves", {})
        parents = definition.get("parent_only", {})
        holdout = definition.get("holdout", [])
        if not isinstance(leaves, dict) or not leaves:
            raise ValueError("Taxonomy must contain a nonempty leaves mapping")
        if not isinstance(parents, dict):
            raise ValueError("parent_only must be a mapping")
        if len(set(holdout)) != len(holdout):
            raise ValueError("Duplicate holdout labels")
        groups = (set(leaves), set(parents), set(holdout))
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("Leaf, parent-only, and holdout labels must be disjoint")

        self.LEAVES = tuple(leaves)
        self.LEVEL1 = tuple(dict.fromkeys(path[0] for path in leaves.values()))
        self.LEVEL2 = tuple(dict.fromkeys(path[1] for path in leaves.values()))
        self.leaf_index = {name: i for i, name in enumerate(self.LEAVES)}
        self.level1_index = {name: i for i, name in enumerate(self.LEVEL1)}
        self.level2_index = {name: i for i, name in enumerate(self.LEVEL2)}
        level2_parent = {}
        for label, path in list(leaves.items()) + list(parents.items()):
            if (
                not isinstance(path, (list, tuple))
                or len(path) != 2
                or not all(isinstance(name, str) and name for name in path)
            ):
                raise ValueError(f"Invalid taxonomy path for {label}")
            level1, level2 = path
            previous = level2_parent.setdefault(level2, level1)
            if previous != level1:
                raise ValueError(f"Level2 {level2} has multiple level1 parents")
            if label in parents and (
                level1 not in self.level1_index
                or level2 not in self.level2_index
            ):
                raise ValueError(f"Parent-only label {label} has no descendant leaf")

        self.leaf_to_level1 = torch.tensor(
            [self.level1_index[leaves[name][0]] for name in self.LEAVES],
            dtype=torch.long,
        )
        self.leaf_to_level2 = torch.tensor(
            [self.level2_index[leaves[name][1]] for name in self.LEAVES],
            dtype=torch.long,
        )
        self.level2_to_level1 = torch.tensor(
            [self.level1_index[level2_parent[name]] for name in self.LEVEL2],
            dtype=torch.long,
        )
        self.parent_targets = {
            name: (self.level1_index[path[0]], self.level2_index[path[1]])
            for name, path in parents.items()
        }
        self.holdout = tuple(holdout)
        self.periodic_level1 = definition.get("periodic_level1", "periodic")
        if self.periodic_level1 not in self.level1_index:
            raise ValueError("periodic_level1 must exist in LEVEL1")
        self.periodic_index = self.level1_index[self.periodic_level1]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return copy.deepcopy(self.definition)

    def target(self, label):
        """Return (leaf, level2, level1); unknown/holdout labels return -1s."""
        if label in self.leaf_index:
            leaf = self.leaf_index[label]
            return (
                leaf,
                int(self.leaf_to_level2[leaf]),
                int(self.leaf_to_level1[leaf]),
            )
        if label in self.parent_targets:
            level1, level2 = self.parent_targets[label]
            return -1, level2, level1
        return -1, -1, -1


def load_taxonomy(path):
    return Taxonomy.load(path)
