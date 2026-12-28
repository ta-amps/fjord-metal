"""Check partition counts and full surface coverage from ./fjord --study."""
import json
from pathlib import Path

tree = json.loads(Path('renders/quadtree.json').read_text())['raq_2to1_balanced']
counts = tree['depth_histogram']
depth = tree['max_depth_reached']
assert sum(counts) == tree['leaf_nodes'] == 736
assert 1 + 3 * (tree['initial_splits'] + tree['balance_2to1_repair_splits']) == sum(counts)
assert sum(n * 4**(depth-i) for i, n in enumerate(counts)) == 4**depth
assert tree['equivalent_uniform_grid_cells'] == 4**depth == 16384
print("Leaf count, split accounting and surface coverage agree")
