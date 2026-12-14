"""Outcome-free, pairwise field structure and its four descriptive views."""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.metrics.cluster import expected_mutual_information

from .data import _classification_candidates, authoritative_categories, is_observed_state
from .structure import _boundaries, _encode, _token

TSS = "field_signal_03_tss_code"
DEFAULTS = {"continuous_bins": 5, "near_one_threshold": 0.95,
            "graph_min_support": 20, "graph_min_state_count": 5}


def _entropy(counts):
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities)))


def _scores(left, right, cache):
    """Both directions on exactly the same patients; exact permutation mean."""
    n = len(left)
    if n < 2:
        return [dict(status="insufficient_support", F=None, permutation_F=None,
                     s=None, H_target=None, min_state_count=None) for _ in range(2)]
    _, a = np.unique(left, return_inverse=True)
    _, b = np.unique(right, return_inverse=True)
    rows, cols = int(a.max()) + 1, int(b.max()) + 1
    table = np.bincount(a * cols + b, minlength=rows * cols).reshape(rows, cols)
    margins = (table.sum(axis=1), table.sum(axis=0))
    h_a, h_b = map(_entropy, margins)
    ix, iy = np.nonzero(table)
    cells = table[ix, iy]
    mi = float(np.sum(cells / n * np.log(cells * n / (margins[0][ix] * margins[1][iy]))))
    key = tuple(sorted(tuple(sorted(map(int, margin))) for margin in margins))
    if key not in cache:
        cache[key] = float(expected_mutual_information(table, n))
    expected = cache[key]
    return [dict(status="ok", F=mi / h, permutation_F=expected / h,
                 s=(mi - expected) / h, H_target=h,
                 min_state_count=int(min(margins[0].min(), margins[1].min())))
            if h > 0 else dict(status="constant_target", F=None, permutation_F=None,
                               s=None, H_target=0.0, min_state_count=None)
            for h in (h_b, h_a)]


def _validate(snapshot):
    """Validate fields and R/V only: labels, folds and features are never read."""
    patients = snapshot.get("patients")
    fields, nodes = snapshot.get("fields"), snapshot.get("nodes")
    if not isinstance(patients, list) or not patients or len(set(patients)) != len(patients):
        raise ValueError("structure patients must be a non-empty unique list")
    if not isinstance(fields, dict) or not fields or not isinstance(nodes, dict):
        raise ValueError("structure requires field metadata and R/V nodes")
    if list(fields) != list(nodes):
        raise ValueError("structure field/node identity and order disagree")
    provenance = snapshot.get("provenance", {})
    if provenance.get("field_pool_source") == "accepted_inventory":
        if provenance.get("inventory_pool") != "research":
            raise ValueError("pure structure requires the accepted research pool including M")
        if provenance.get("inventory_fields") != list(fields):
            raise ValueError("structure fields disagree with accepted inventory order")
    authority = authoritative_categories()
    support = set(patients)
    for field, info in fields.items():
        category = info.get("category")
        if str(info.get("field_kind", "")).strip() == "group" or info.get("derived_coordinate"):
            # Logical groups / routing coordinates have no single GDC table
            # path; their declared category is used, and type comes from the
            # source field or declared value_type below.
            known = category if category in {"D", "P", "M"} else None
        else:
            known = next((authority[k] for k in _classification_candidates(field, info) if k in authority), None)
            if field == TSS:
                known = "M"
        if category not in {"D", "P", "M"} or (known is not None and category != known):
            raise ValueError(f"unclassified, O or mismatched structure field: {field}")
        if info.get("role", "field") != "field":
            raise ValueError(f"non-field role cannot enter structure: {field}")
        node = nodes[field]
        if set(node.get("R", {})) != support:
            raise ValueError(f"R patient support mismatch: {field}")
        from field_graph.shared_rv_view import shared_r_state, v_view
        observed = {p for p, r in node["R"].items()
                    if shared_r_state(field, r, node.get("V", {}).get(p)) == "observed"}
        derived_v = set(v_view({"nodes": nodes})[field])
        unavailable_map = node.get("V_unavailable") or {}
        if unavailable_map and not (
                str(info.get("field_kind", "")) == "group_column"
                and str(info.get("value_type", "")) == "numeric"):
            raise ValueError(f"V_unavailable scope is not a numeric group column: {field}")
        unavailable_values = node.get("V_unavailable_values") or {}
        if unavailable_map and set(str(pid) for pid in unavailable_values) != set(str(pid) for pid in unavailable_map):
            raise ValueError(f"V_unavailable evidence keys mismatch: {field}")
        for pid, reason in unavailable_map.items():
            values = unavailable_values.get(pid)
            if str(reason) != "numeric_conflict" or not isinstance(values, (list, tuple)) or len(set(float(v) for v in values)) < 2:
                raise ValueError(f"V_unavailable evidence invalid: {field}:{pid}")
        unavailable = set(str(pid) for pid in unavailable_map)
        if derived_v != observed - unavailable:
            raise ValueError(f"R/V observation gate mismatch: {field}")
    return patients, fields, nodes


def build_pairwise_structure(snapshot: Mapping[str, Any], config=None):
    config = dict(config or {})
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown pairwise configuration: {sorted(unknown)}")
    cfg = {**DEFAULTS, **config}
    if not 0 < float(cfg["near_one_threshold"]) <= 1 or int(cfg["continuous_bins"]) < 2:
        raise ValueError("invalid pairwise threshold or continuous bin count")
    if int(cfg["graph_min_support"]) < 2 or int(cfg["graph_min_state_count"]) < 1:
        raise ValueError("invalid graph support thresholds")
    patients, fields, raw = _validate(snapshot)
    from discovery.field_bank_spec import _is_numeric_type, load_official_field_meta

    official = load_official_field_meta()
    supports = {}
    def support_id(indices):
        ids = [patients[i] for i in indices]
        key = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        supports.setdefault(key, ids)
        return key
    from field_graph.shared_rv_view import project_r, v_view
    projected_r = project_r({"nodes": raw})
    derived_v = v_view({"nodes": raw})
    nodes, values, defined = [], {}, {}
    for field, info in fields.items():
        source_field = str(info.get("source_field") or "")
        dtype = official.get(field, {}).get("type", "")
        if not dtype and source_field:
            dtype = next(
                (official[key].get("type", "")
                 for key in _classification_candidates(source_field, info)
                 if key in official and official[key].get("type")),
                "",
            )
        if not dtype and str(info.get("value_type", "")) == "numeric":
            dtype = "number"
        numeric = field != TSS and _is_numeric_type(dtype)
        for kind in ("R", "V"):
            name = f"{field}:{kind}"
            source = projected_r[field] if kind == "R" else derived_v[field]
            mask = np.array([pid in source for pid in patients])
            indices = np.flatnonzero(mask)
            observed = [source[patients[i]] for i in indices]
            cuts = _boundaries(observed, int(cfg["continuous_bins"])) if kind == "V" and numeric else []
            # Keep low-cardinality numeric quantities in their original discrete representation.
            if len({_token(v) for v in observed}) <= int(cfg["continuous_bins"]):
                cuts = []
            encoded = np.full(len(patients), -1, dtype=np.int32)
            tokens = [_encode(v, cuts) for v in observed]
            if tokens:
                _, codes = np.unique(tokens, return_inverse=True)
                encoded[indices] = codes
            values[name], defined[name] = encoded, mask
            counts = Counter(tokens)
            nodes.append(dict(node=name, field=field, channel=kind, category=info["category"],
                              support_n=len(indices), support_id=support_id(indices),
                              n_states=len(counts), min_state_count=min(counts.values()) if counts else 0,
                              representation="quantile_bins" if cuts else "original_discrete",
                              boundaries=cuts, schema_type=dtype,
                              support_flag=info.get("support_flag", "")))
    by_node = {node["node"]: node for node in nodes}
    cache, edges = {}, []
    for left, right in itertools.combinations(by_node, 2):
        if by_node[left]["field"] == by_node[right]["field"]:
            continue
        mask = defined[left] & defined[right]
        idx = np.flatnonzero(mask)
        sid = support_id(idx)
        metrics = _scores(values[left][idx], values[right][idx], cache)
        for source, target, metric in ((left, right, metrics[0]), (right, left, metrics[1])):
            sufficient = (len(idx) >= int(cfg["graph_min_support"])
                          and (metric["min_state_count"] or 0) >= int(cfg["graph_min_state_count"]))
            edges.append(dict(source=source, target=target, support_n=len(idx), support_id=sid,
                              coverage=len(idx) / len(patients), support_sufficient=sufficient,
                              same_defined_support=by_node[source]["support_id"] == by_node[target]["support_id"],
                              **metric))
    lookup = {(edge["source"], edge["target"]): edge for edge in edges}
    parent = {name: name for name in by_node}
    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name
    def strong(edge):
        return (edge["status"] == "ok" and edge["support_sufficient"]
                and edge["s"] >= float(cfg["near_one_threshold"]))
    for edge in edges:
        reverse = lookup[edge["target"], edge["source"]]
        # Exact partition equivalence on identical support is transitive; near-one edges alone are not.
        if (strong(edge) and strong(reverse) and edge["same_defined_support"]
                and abs(edge["F"] - 1) < 1e-12 and abs(reverse["F"] - 1) < 1e-12):
            a, b = sorted((find(edge["source"]), find(edge["target"])))
            parent[b] = a
    groups = defaultdict(list)
    for name in by_node:
        groups[find(name)].append(name)
    classes = [dict(class_id=f"E{i:03d}", nodes=sorted(group), support_id=by_node[group[0]]["support_id"])
               for i, group in enumerate(sorted(groups.values()), 1)]
    membership = {name: row["class_id"] for row in classes for name in row["nodes"]}
    derivations = []
    for edge in edges:
        reverse = lookup[edge["target"], edge["source"]]
        if (strong(edge) and edge["same_defined_support"] and abs(edge["F"] - 1) < 1e-12
                and reverse["F"] is not None and reverse["F"] < 1 - 1e-12):
            derivations.append({**edge, "source_class": membership[edge["source"]],
                                "target_class": membership[edge["target"]], "reverse_s": reverse["s"]})
    missing, blocks = [], defaultdict(list)
    all_idx = np.arange(len(patients))
    for field in fields:
        mask = np.array([not is_observed_state(raw[field]["R"][pid]) for pid in patients], dtype=np.int32)
        if len(set(mask)) > 1:
            blocks[mask.tobytes()].append(field)
    for left, right in itertools.combinations(fields, 2):
        a = np.array([not is_observed_state(raw[left]["R"][p]) for p in patients], dtype=np.int32)
        b = np.array([not is_observed_state(raw[right]["R"][p]) for p in patients], dtype=np.int32)
        score = _scores(a, b, cache)
        union = int(np.count_nonzero(a | b))
        missing.append(dict(left=left, right=right, support_id=support_id(all_idx),
                            both_missing=int(np.count_nonzero(a & b)),
                            jaccard=int(np.count_nonzero(a & b)) / union if union else None,
                            s_left_to_right=score[0]["s"], s_right_to_left=score[1]["s"],
                            identical=bool(np.array_equal(a, b)),
                            variable_left=len(set(a)) > 1, variable_right=len(set(b)) > 1))
    missing_blocks = [dict(block_id=f"B{i:03d}", fields=sorted(group))
                      for i, group in enumerate(sorted(g for g in blocks.values() if len(g) > 1), 1)]
    center = []
    for edge in edges:
        if edge["target"] == TSS + ":V":
            reverse = lookup[edge["target"], edge["source"]]
            center.append({**edge, "s_tss_to_field": reverse["s"], "F_tss_to_field": reverse["F"]})
    return dict(schema="field_graph.pairwise.v1", status="complete", dataset=snapshot.get("dataset"),
                config=cfg, patients=patients, nodes=nodes, edges=edges, supports=supports,
                equivalence_classes=classes, derivation_edges=derivations,
                missing_pairs=missing, missing_blocks=missing_blocks, center_fingerprints=center,
                scope=dict(outcomes_used=False, models_trained=False, encoded_features_used=False,
                           surrogates_used=False, higher_order_search=False,
                           chance_correction="F minus exact fixed-margin permutation expectation",
                           value_support="pairwise intersection of defined V; explicit IDs; no imputed values",
                           equivalence="sample partition equivalence on identical support and recorded representation"))


def _write(path, payload):
    path = Path(path)
    data = payload if isinstance(payload, bytes) else payload.encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"refusing to overwrite different output: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _json(path, value):
    _write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _csv(path, rows, columns):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row.get(k), (list, dict))
                         else row.get(k) for k in columns})
    _write(path, stream.getvalue())


def _plots(result, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import textwrap

    ds = result["dataset"]
    def finish(fig, name):
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        _write(out / (name + ".png"), buffer.getvalue())
    def label(node):
        field, channel = node.rsplit(":", 1)
        return field + " : " + channel
    groups = [row for row in result["equivalence_classes"] if len(row["nodes"]) > 1]
    line_count = sum(len(row["nodes"]) + 2 for row in groups)
    fig, ax = plt.subplots(figsize=(15, max(3, line_count * .2)))
    ax.axis("off")
    ax.set_title(f"{ds} | equivalence on identical support / recorded representation", loc="left")
    if groups:
        used = 0
        for row in groups:
            height = len(row["nodes"]) + 2
            ax.text(0.01, 1 - (used + height / 2) / line_count, row["class_id"] + "  " + "\n".join(label(n) for n in row["nodes"]),
                    transform=ax.transAxes, va="center", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#edf3f8", edgecolor="#b4c8da"))
            used += height
    else:
        ax.text(.05, .5, "No supported equivalence classes at the declared thresholds.")
    finish(fig, "equivalence_classes")
    classes = {r["class_id"]: r["nodes"] for r in result["equivalence_classes"]}
    links = {(r["source_class"], r["target_class"]) for r in result["derivation_edges"]}
    adjacency = defaultdict(set)
    for a, b in links:
        adjacency[a].add(b)
    def reachable(start, target, excluded):
        stack, seen = [start], set()
        while stack:
            current = stack.pop()
            for nxt in adjacency[current]:
                if (current, nxt) == excluded or nxt in seen:
                    continue
                if nxt == target:
                    return True
                seen.add(nxt)
                stack.append(nxt)
        return False
    reduced = {(a, b) for a, b in links if not reachable(a, b, (a, b))}
    active = sorted({n for link in links for n in link})
    indegree = Counter(b for a, b in links)
    levels = {n: 0 for n in active if not indegree[n]}
    todo = list(levels)
    for a in todo:
        for b in sorted(adjacency[a]):
            levels[b] = max(levels.get(b, 0), levels[a] + 1)
            indegree[b] -= 1
            if not indegree[b]:
                todo.append(b)
    if len(todo) != len(active):
        raise ValueError("exact derivation graph contains a cycle")
    layers = defaultdict(list)
    for n, level in levels.items():
        layers[level].append(n)
    positions = {n: (level, -i) for level, group in layers.items() for i, n in enumerate(sorted(group))}
    fig, ax = plt.subplots(figsize=(max(12, len(layers) * 5), max(4, max(map(len, layers.values()), default=1) * 1.5)))
    ax.axis("off")
    ax.set_title(f"{ds} | sample derivations (arrows show information determination)", loc="left")
    boxes = {}
    for n, (x, y) in positions.items():
        names = classes[n]
        text = n + "\n" + textwrap.fill(label(names[0]), 43)
        if len(names) > 1:
            text += f"\n({len(names)} equivalent nodes; see equivalence view)"
        artist = ax.text(x, y, text, ha="center", va="center", fontsize=7,
                         bbox=dict(boxstyle="round,pad=0.35", facecolor="#edf3f8", edgecolor="#94b1c9"))
        boxes[n] = artist.get_bbox_patch()
    if active:
        ax.set_xlim(-.6, max(levels.values()) + .6)
        ax.set_ylim(-max(map(len, layers.values())), 1)
    else:
        ax.text(.05, .5, "No supported exact derivations on identical patient support.")
    fig.canvas.draw()
    for a, b in reduced:
        ax.annotate("", positions[b], positions[a],
                    arrowprops=dict(arrowstyle="->", color="#546c85", alpha=.8,
                                    patchA=boxes[a], patchB=boxes[b], shrinkA=4, shrinkB=4))
    finish(fig, "derivation_chains")
    # Variable binary missingness, rather than high agreement between constant states.
    variable = {r["left"] for r in result["missing_pairs"] if r["variable_left"]}
    variable |= {r["right"] for r in result["missing_pairs"] if r["variable_right"]}
    order = sorted(variable, key=lambda f: (next((b["block_id"] for b in result["missing_blocks"] if f in b["fields"]), "Z"), f))
    matrix = np.full((len(order), len(order)), np.nan)
    index = {f: i for i, f in enumerate(order)}
    for r in result["missing_pairs"]:
        if r["left"] in index and r["right"] in index:
            i, j = index[r["left"]], index[r["right"]]
            matrix[i, j] = matrix[j, i] = r["jaccard"]
    np.fill_diagonal(matrix, 1)
    fig, ax = plt.subplots(figsize=(max(8, len(order) * .25 + 4), max(5, len(order) * .24 + 3)))
    if order:
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        short = [f"{i+1:02d} " + f for i, f in enumerate(order)]
        ax.set_xticks(range(len(order)), [f"{i+1:02d}" for i in range(len(order))], rotation=90, fontsize=6)
        ax.set_yticks(range(len(order)), short, fontsize=6)
        fig.colorbar(im, ax=ax, label="co-missing Jaccard; opposite missingness is zero")
    else:
        ax.text(.05, .5, "No variable missingness masks.")
    ax.set_title(f"{ds} | co-missingness (placeholder or absent = no real value)")
    finish(fig, "missing_blocks")
    rows = sorted(result["center_fingerprints"], key=lambda r: (-(r["s"] if r["s"] is not None else -2), r["source"]))
    shown = [r for r in rows if r["s"] is not None and r["s_tss_to_field"] is not None]
    fig, ax = plt.subplots(figsize=(13, max(4, len(shown) * .22 + 2)))
    if shown:
        yy = np.arange(len(shown))
        ax.barh(yy - .16, [r["s"] for r in shown], height=.3, label="field -> TSS", color="#326a9f")
        ax.barh(yy + .16, [r["s_tss_to_field"] for r in shown], height=.3, label="TSS -> field", color="#d29a4a")
        ax.set_yticks(yy, [label(r["source"]) + f"  (n={r['support_n']})" for r in shown], fontsize=6)
        ax.invert_yaxis()
        ax.legend()
    else:
        ax.text(.05, .5, "TSS is absent or constant; fingerprint scores are not estimable.")
    ax.axvline(0, color="#9aa4ae", linewidth=.6)
    ax.set_xlabel("chance-corrected directed information s")
    ax.set_title(f"{ds} | center fingerprints (descriptive association)")
    finish(fig, "center_fingerprints")


def run_pairwise(snapshots, out, config=None):
    out = Path(out)
    summaries = []
    for snapshot, source_path in snapshots:
        result = build_pairwise_structure(snapshot, config)
        target = out / str(result["dataset"])
        for key in ("nodes", "edges", "equivalence_classes", "derivation_edges", "missing_pairs", "missing_blocks", "center_fingerprints"):
            rows = result[key]
            defaults = {"nodes": ["node"], "edges": ["source", "target"],
                        "equivalence_classes": ["class_id", "nodes", "support_id"],
                        "derivation_edges": ["source", "target", "source_class", "target_class"],
                        "missing_pairs": ["left", "right"], "missing_blocks": ["block_id", "fields"],
                        "center_fingerprints": ["source", "target", "s", "s_tss_to_field"]}
            _csv(target / (key + ".csv"), rows, list(rows[0]) if rows else defaults[key])
        _json(target / "supports.json", result["supports"])
        _plots(result, target)
        summary = dict(dataset=result["dataset"], status="complete", patients=len(result["patients"]),
                       fields=len(result["nodes"]) // 2, directed_edges=len(result["edges"]),
                       equivalence_classes=sum(len(c["nodes"]) > 1 for c in result["equivalence_classes"]),
                       derivation_edges=len(result["derivation_edges"]), missing_blocks=len(result["missing_blocks"]),
                       config=result["config"], scope=result["scope"],
                       input_snapshot=str(source_path), input_sha256=hashlib.sha256(Path(source_path).read_bytes()).hexdigest(),
                       classification_sha256=snapshot.get("provenance", {}).get("classification_sha256"))
        _json(target / "structure.json", summary)
        summaries.append(summary)
        print(json.dumps({k: summary[k] for k in ("dataset", "status", "fields", "directed_edges")}), flush=True)
    if not summaries:
        raise ValueError("no snapshots supplied for pairwise structure")
    return dict(status="complete", schema="field_graph.pairwise.batch.v1", datasets=summaries,
                fields=sum(s["fields"] for s in summaries),
                patients=sum(s["patients"] for s in summaries),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def write_artifact_hashes(out):
    out = Path(out)
    hashes = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(out.rglob("*")) if p.is_file() and p.name != "artifact_hashes.json"}
    _json(out / "artifact_hashes.json", hashes)
