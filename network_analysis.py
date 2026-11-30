"""Dynamic accessibility and road-network vulnerability analysis."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import networkx as nx
import pandas as pd

from project_paths import DEFAULT_EDGE_VULNERABILITY, DEFAULT_ROADS_TABLE


@dataclass(frozen=True)
class RoadNetworkInputs:
    nodes_path: Path | None = None
    edges_path: Path | None = None


def calculate_dynamic_crai(
    static_crai: float,
    hazard_probability: float,
    rainfall_mm: float,
    rainfall_sensitivity: float = 0.01,
) -> float:
    """Recalculate CRAI with rainfall-triggered hazard degradation.

    Hazard susceptibility only activates proportionally to rainfall — landslides
    require a triggering mechanism. At 0mm rain, returns static_crai unchanged.
    """
    if rainfall_mm <= 0:
        return static_crai

    rain_trigger = min(rainfall_mm / 100.0, 1.0)

    if hazard_probability > 0.75 and rainfall_mm > 150.0:
        hazard_stress = (hazard_probability - 0.75) / 0.25
        rainfall_stress = (rainfall_mm - 150.0) / 150.0
        stress = max(0.0, hazard_stress) + max(0.0, rainfall_stress)
        decay_factor = math.exp(-2.5 * stress)
        return max(static_crai * decay_factor, 1e-6)

    rainfall_penalty = 1.0 + (rainfall_mm * rainfall_sensitivity)
    hazard_penalty = 1.0 + (hazard_probability * rain_trigger)
    return max(static_crai / (rainfall_penalty * hazard_penalty), 1e-6)


def build_road_graph(edges: pd.DataFrame, source_col: str = "source", target_col: str = "target", weight_col: str = "weight") -> nx.Graph:
    graph = nx.Graph()
    for _, row in edges.iterrows():
        base_weight = float(row.get(weight_col, 1.0))
        hazard_probability = float(row.get("hazard_score", 0.0))
        rainfall_72h = float(row.get("Rainfall_72h", row.get("rainfall_72h", 0.0)))

        # Lower CRAI under stress is transformed into a larger travel impedance.
        dynamic_crai = calculate_dynamic_crai(1.0, hazard_probability, rainfall_72h)
        stressed_weight = base_weight / dynamic_crai

        graph.add_edge(
            row[source_col],
            row[target_col],
            weight=base_weight,
            dynamic_weight=stressed_weight,
            hazard=hazard_probability,
            rainfall_72h=rainfall_72h,
        )
    return graph


def edge_vulnerability(graph: nx.Graph) -> pd.DataFrame:
    stressed_graph = graph.copy()
    for source, target, data in stressed_graph.edges(data=True):
        data["weight"] = float(data.get("dynamic_weight", data.get("weight", 1.0)))

    edge_betweenness = nx.edge_betweenness_centrality(stressed_graph, weight="weight", normalized=True)
    cut_edges = set(nx.bridges(stressed_graph))

    rows = []
    for source, target, data in stressed_graph.edges(data=True):
        centrality = edge_betweenness.get((source, target), edge_betweenness.get((target, source), 0.0))
        is_cut = (source, target) in cut_edges or (target, source) in cut_edges
        cut_multiplier = 2.0 if is_cut else 1.0
        rows.append(
            {
                "source": source,
                "target": target,
                "betweenness": centrality,
                "hazard_score": float(data.get("hazard", 0.0)),
                "dynamic_weight": float(data.get("dynamic_weight", data.get("weight", 1.0))),
                "is_cut_edge": bool(is_cut),
                "vulnerability": float(data.get("hazard", 0.0)) * centrality * cut_multiplier,
            }
        )
    return pd.DataFrame(rows).sort_values("vulnerability", ascending=False).reset_index(drop=True)


def identify_cut_edges(graph: nx.Graph) -> list[tuple[str, str]]:
    stressed_graph = graph.copy()
    for source, target, data in stressed_graph.edges(data=True):
        data["weight"] = float(data.get("dynamic_weight", data.get("weight", 1.0)))
    return list(nx.bridges(stressed_graph))


def simulate_edge_removal(graph: nx.Graph, top_k: int = 5) -> dict[str, object]:
    vulnerability_table = edge_vulnerability(graph)
    selected = vulnerability_table.head(top_k)

    working_graph = graph.copy()
    removed_edges: list[tuple[str, str]] = []
    for _, row in selected.iterrows():
        edge = (row["source"], row["target"])
        if working_graph.has_edge(*edge):
            working_graph.remove_edge(*edge)
            removed_edges.append(edge)

    affected_components = list(nx.connected_components(working_graph))
    return {
        "removed_edges": removed_edges,
        "remaining_components": affected_components,
        "cut_edges": identify_cut_edges(graph),
        "vulnerability_table": vulnerability_table,
    }


def load_graph_from_csv(edges_csv: str | Path) -> nx.Graph:
    edges = pd.read_csv(edges_csv)
    return build_road_graph(edges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build road network graph and calculate edge vulnerability metrics."
    )
    parser.add_argument(
        "--roads-csv",
        type=Path,
        default=None,
        help="Path to roads CSV file (source, target, weight columns). If not provided, uses DEFAULT_ROADS_TABLE from project_paths.",
    )
    parser.add_argument(
        "--output-vulnerability",
        type=Path,
        default=DEFAULT_EDGE_VULNERABILITY,
        help="Path to save edge vulnerability results (default: DEFAULT_EDGE_VULNERABILITY).",
    )
    args = parser.parse_args()
    
    # Determine roads input path
    roads_path = args.roads_csv if args.roads_csv else DEFAULT_ROADS_TABLE
    
    # Validate input file exists
    if not roads_path.exists():
        raise FileNotFoundError(
            f"Roads CSV file not found at {roads_path}\n"
            f"Provide a valid path via --roads-csv or ensure DEFAULT_ROADS_TABLE is configured in project_paths.py"
        )
    
    # Load graph and calculate vulnerability
    print(f"Loading road network from {roads_path}...")
    graph = load_graph_from_csv(roads_path)
    
    print("Calculating edge vulnerability metrics...")
    vulnerability = edge_vulnerability(graph)
    
    # Save vulnerability results
    args.output_vulnerability.parent.mkdir(parents=True, exist_ok=True)
    vulnerability.to_csv(args.output_vulnerability, index=False)
    print(f"\n✓ Edge vulnerability saved to {args.output_vulnerability}")
    print(f"Vulnerability metrics (head):\n{vulnerability.head()}\n")
    
    # Identify cut edges
    cut_edges_result = identify_cut_edges(graph)
    print(f"Cut edges: {cut_edges_result}")