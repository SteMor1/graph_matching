"""Deterministic matching scenarios shared by the regression tests.

A scenario = a prior built from the ids_graphs CSVs in test/data, an "online" graph
made of a block of prior rooms moved by a fixed rigid transform, and a params file
(also pinned in test/data, so tuning the package config does not break the tests).
"""

import contextlib
import csv
import io
import json
import os
import sys

import numpy as np

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(TEST_DIR)
WS_ROOT = os.path.dirname(PKG_ROOT)
DATA_DIR = os.path.join(TEST_DIR, "data")
GOLDEN_DIR = os.path.join(TEST_DIR, "golden")

for p in (PKG_ROOT, os.path.join(WS_ROOT, "utils", "reasoning", "situational_graphs_wrapper")):
    if p not in sys.path:
        sys.path.insert(0, p)

from graph_matching.GraphMatcher import GraphMatcher  # noqa: E402
from graph_matching.utils import plane_4_params_to_6_params  # noqa: E402

ONLINE_ID_OFFSET = 1_000_000


class QuietLogger:
    def info(self, msg):
        pass


def load_params(name, clipper_seed=0):
    """Pinned params; clipper_seed makes the CLIPPER initial guess deterministic."""
    with open(os.path.join(DATA_DIR, f"params_{name}.json")) as f:
        params = json.load(f)
    params["clipper_seed"] = clipper_seed
    return params


def load_prior(env):
    walls = {}
    with open(os.path.join(DATA_DIR, f"{env}_walls.csv")) as f:
        for r in csv.DictReader(f):
            walls[int(r["TAG"])] = {"n": np.array([float(r["normal x"]), float(r["normal y"]), 0.0]),
                                    "p": np.array([float(r["X"]), float(r["Y"]), 0.0])}
    rooms = {}
    with open(os.path.join(DATA_DIR, f"{env}_rooms.csv")) as f:
        for r in csv.DictReader(f):
            wids = [int(r[k]) for k in ("w1", "w2", "w3", "w4")]
            xs = [walls[w]["p"][0] for w in wids if abs(walls[w]["n"][0]) > abs(walls[w]["n"][1])]
            ys = [walls[w]["p"][1] for w in wids if abs(walls[w]["n"][1]) > abs(walls[w]["n"][0])]
            rooms[int(r["TAG"])] = {"walls": wids, "center": np.array([np.mean(xs), np.mean(ys), 0.0])}
    return rooms, walls


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def build_graph_def(name, rooms, walls, room_ids, id_offset=0, T=(0.0, 0.0, 0.0)):
    """Graph dict in the format the node builds from a Graph msg. T = (yaw, tx, ty).
    Planes go through the same 4->6 params conversion the node applies to the msg."""
    R, t = rot_z(T[0]), np.array([T[1], T[2], 0.0])
    nodes, edges, seen = [], [], set()
    for rid in room_ids:
        c = R @ rooms[rid]["center"] + t
        nodes.append((str(rid + id_offset), {"type": "Finite Room", "Geometric_info": c, "draw_pos": c[:2]}))
        for wid in rooms[rid]["walls"]:
            if wid not in seen:
                seen.add(wid)
                n, p = R @ walls[wid]["n"], R @ walls[wid]["p"] + t
                gi = plane_4_params_to_6_params(np.concatenate((n, [-float(n @ p)])))
                nodes.append((str(wid + id_offset), {"type": "Plane", "Geometric_info": gi, "draw_pos": gi[:2]}))
            edges.append((str(rid + id_offset), str(wid + id_offset)))
    return {"name": name, "nodes": nodes, "edges": edges}


def run_match(params, prior_def, online_def):
    gm = GraphMatcher(QuietLogger())
    gm.set_parameters(params)
    gm.set_graph_from_dict(prior_def, "Prior")
    gm.set_graph_from_dict(online_def, "Online")
    for g in ("Prior", "Online"):  # same filtering as graph_matching_node
        gm.graphs[g] = gm.graphs[g].filter_graph_by_node_types(["Finite Room", "Plane"])
    with contextlib.redirect_stdout(io.StringIO()):
        return gm.match("Prior", "Online", add_deviations=True)


def canonical(success, matches, decimals=6):
    """Order-independent, JSON-friendly view of the matcher output."""
    out = []
    for m in matches:
        pairs = sorted((p["origin_node_attrs"]["type"], int(p["origin_node"]), int(p["target_node"]),
                        round(float(p["score"]), decimals)) for p in m)
        out.append([list(x) for x in pairs])
    out.sort()
    return {"success": bool(success), "n_matches": len(matches), "matches": out}


# (name, env, params, block of prior rooms, rigid transform of the online block)
SCENARIOS = [
    ("sym18_single_room_identity", "generic_env_18_rooms", "installed", [6000], (0.0, 0.0, 0.0)),
    ("sym18_single_room_moved", "generic_env_18_rooms", "installed", [6000], (0.7, 3.0, 4.0)),
    ("sym18_two_rooms_moved", "generic_env_18_rooms", "installed", [5000, 6000], (-1.2, -8.0, 5.0)),
    ("sym18_two_rooms_moved_source", "generic_env_18_rooms", "source", [5000, 6000], (-1.2, -8.0, 5.0)),
    ("env3_two_rooms_moved", "test_env_3_translated_rotated_anchored", "installed", [8000, 10000], (2.0, 6.0, -3.0)),
    ("env3_three_rooms_moved_source", "test_env_3_translated_rotated_anchored", "source",
     [5000, 6000, 8000], (0.4, -2.0, 7.0)),
]


def run_scenario(env, params_name, block, T):
    rooms, walls = load_prior(env)
    prior_def = build_graph_def("Prior", rooms, walls, sorted(rooms))
    online_def = build_graph_def("Online", rooms, walls, block, ONLINE_ID_OFFSET, T)
    success, matches, _, _ = run_match(load_params(params_name), prior_def, online_def)
    return canonical(success, matches)


def run_all_scenarios_pinned_hash(timeout=600):
    """Run SCENARIOS in a child process with PYTHONHASHSEED=0.

    GraphMatcher iterates over sets of string node ids, so CLIPPER scores (not the
    matched pairs) depend on the string hash seed of the interpreter. Pinning it in a
    subprocess makes the scores reproducible run to run."""
    import subprocess
    import tempfile
    env = dict(os.environ, PYTHONHASHSEED="0", MPLBACKEND="Agg")
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out.json")
        subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(__file__), out],
                       env=env, check=True, timeout=timeout, capture_output=True)
        with open(out) as f:
            return json.load(f)


if __name__ == "__main__":
    results = {name: run_scenario(env, p, block, T) for name, env, p, block, T in SCENARIOS}
    with open(sys.argv[1], "w") as f:
        json.dump(results, f)
