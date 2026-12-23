"""Graph catalog: per-algorithm graph lists and per-graph metadata.

Metadata (sizes, degree stats, source links) comes from
metafiles/dataset.json; the per-algorithm lists (GRAPHS) define what each
algorithm is benchmarked on.
"""

import json
from pathlib import Path

from . import config
from .types import GraphMeta

DATASET_JSON: list[GraphMeta] = json.loads((config.METAFILES / "dataset.json").read_text())[
    "graphs"
]


class Graph:
    """A benchmarked graph: its catalog metadata plus parsed size/degree stats.

    Built from one entry of ``metafiles/dataset.json`` (see ``GraphMeta``); the
    constructor parses the space-separated ``size`` string and the
    ``deg-distribution`` rows into typed fields.
    """

    def __init__(self, identifier: str) -> None:
        self.json: GraphMeta = next(
            filter(lambda d: d["source-file"] == f"{identifier}.mtx", DATASET_JSON)
        )
        self.identifier: str = identifier
        self.meta_info: str = self.json["meta-info"]
        self.link: str = self.json["link"]
        self.file_name: str = self.json["source-file"]
        self.type: str = self.json["type"]
        rows_cols_nnz = self.json["size"].split()
        self.dim: tuple[int, int] = (int(rows_cols_nnz[0]), int(rows_cols_nnz[1]))
        self.size: int = int(rows_cols_nnz[2])
        self.deg_min: int = self.json["deg-min"]
        self.deg_max: int = self.json["deg-max"]
        self.deg_avg: float = self.json["deg-avg"]
        self.deg_sd: float = self.json["deg-sd"]
        self.distribution: list[tuple[float, float, float]] = [
            (float(lo), float(hi), float(frac))
            for lo, hi, frac in (row.split() for row in self.json["deg-distribution"])
        ]

    def path_original(self) -> Path:
        return config.DATASET / self.file()

    def path(self) -> Path:
        return config.DATASET / f"{self.file()}{config.DATASET_SUFFIX}"

    def about(self) -> str:
        return self.id

    def file(self) -> str:
        return f"{self.id}.mtx"

    def __str__(self) -> str:
        return self.about()

    def __repr__(self) -> str:
        return self.about()

    @property
    def id(self) -> str:
        return self.identifier


ALGORITHM_NAME_bfs = "bfs"
ALGORITHM_NAME_sssp = "sssp"
ALGORITHM_NAME_pr = "pr"
ALGORITHM_NAME_tc = "tc"

GRAPH_NAME_coAuthorsCiteseer = "coAuthorsCiteseer"
GRAPH_NAME_mycielskian19 = "mycielskian19"
GRAPH_NAME_coPapersDBLP = "coPapersDBLP"
GRAPH_NAME_amazon2008 = "amazon-2008"
GRAPH_NAME_hollywood2009 = "hollywood-2009"
GRAPH_NAME_belgium_osm = "belgium_osm"
GRAPH_NAME_roadNetCA = "roadNet-CA"
GRAPH_NAME_comOrkut = "com-Orkut"
GRAPH_NAME_citPatents = "cit-Patents"
GRAPH_NAME_rgg_n_2_22_s0 = "rgg_n_2_22_s0"
GRAPH_NAME_socLiveJournal = "soc-LiveJournal"
GRAPH_NAME_indochina2004 = "indochina-2004"
GRAPH_NAME_rgg_n_2_23_s0 = "rgg_n_2_23_s0"
GRAPH_NAME_road_central = "road_central"
GRAPH_NAME_twitter7 = "twitter7"
GRAPH_NAME_1138_bus = "1138_bus"
GRAPH_NAME_bcsstk08 = "bcsstk08"
GRAPH_NAME_bcsstk33 = "bcsstk33"

# Synthetic mock graphs for the smoke bench (see graphbench synth).
# Intentionally NOT part of the GRAPHS_* per-algo default lists: select them
# explicitly via `benchmark.py --graph=synth1k,synth10k,synth100k`.
GRAPH_NAME_synth1k = "synth1k"
GRAPH_NAME_synth10k = "synth10k"
GRAPH_NAME_synth100k = "synth100k"

GRAPHS_NAMES_ALL = [
    GRAPH_NAME_coAuthorsCiteseer,
    GRAPH_NAME_mycielskian19,
    GRAPH_NAME_coPapersDBLP,
    GRAPH_NAME_amazon2008,
    GRAPH_NAME_hollywood2009,
    GRAPH_NAME_belgium_osm,
    GRAPH_NAME_roadNetCA,
    GRAPH_NAME_comOrkut,
    GRAPH_NAME_citPatents,
    GRAPH_NAME_rgg_n_2_22_s0,
    GRAPH_NAME_socLiveJournal,
    GRAPH_NAME_indochina2004,
    GRAPH_NAME_rgg_n_2_23_s0,
    GRAPH_NAME_road_central,
    GRAPH_NAME_twitter7,
    GRAPH_NAME_1138_bus,
    GRAPH_NAME_bcsstk08,
    GRAPH_NAME_bcsstk33,
]

GRAPHS_NAMES_SHORT = {
    GRAPH_NAME_coAuthorsCiteseer: "coAutCit",
    GRAPH_NAME_mycielskian19: "myc19",
    GRAPH_NAME_coPapersDBLP: "coPapDBLP",
    GRAPH_NAME_amazon2008: "amaz2008",
    GRAPH_NAME_hollywood2009: "holl2009",
    GRAPH_NAME_belgium_osm: "belgosm",
    GRAPH_NAME_roadNetCA: "roadNetCA",
    GRAPH_NAME_comOrkut: "comOrkut",
    GRAPH_NAME_citPatents: "citPatents",
    GRAPH_NAME_rgg_n_2_22_s0: "rggn222s0",
    GRAPH_NAME_socLiveJournal: "socLiveJour",
    GRAPH_NAME_indochina2004: "i2004",
    GRAPH_NAME_rgg_n_2_23_s0: "rggn223s0",
    GRAPH_NAME_road_central: "roadcent",
    GRAPH_NAME_twitter7: "twit7",
    GRAPH_NAME_1138_bus: "bus1138",
    GRAPH_NAME_bcsstk08: "bcsstk08",
    GRAPH_NAME_bcsstk33: "bcsstk33",
    GRAPH_NAME_synth1k: "synth1k",
    GRAPH_NAME_synth10k: "synth10k",
    GRAPH_NAME_synth100k: "synth100k",
}

GRAPHS_NAMES_DEFAULT = [
    GRAPH_NAME_coAuthorsCiteseer,
    GRAPH_NAME_coPapersDBLP,
    GRAPH_NAME_amazon2008,
    GRAPH_NAME_hollywood2009,
    GRAPH_NAME_belgium_osm,
    GRAPH_NAME_roadNetCA,
    GRAPH_NAME_comOrkut,
    GRAPH_NAME_citPatents,
    GRAPH_NAME_rgg_n_2_22_s0,
    GRAPH_NAME_socLiveJournal,
    GRAPH_NAME_indochina2004,
    GRAPH_NAME_rgg_n_2_23_s0,
    GRAPH_NAME_road_central,
]

GRAPH_coAuthorsCiteseer = Graph(GRAPH_NAME_coAuthorsCiteseer)
GRAPH_mycielskian19 = Graph(GRAPH_NAME_mycielskian19)
GRAPH_coPapersDBLP = Graph(GRAPH_NAME_coPapersDBLP)
GRAPH_amazon2008 = Graph(GRAPH_NAME_amazon2008)
GRAPH_hollywood2009 = Graph(GRAPH_NAME_hollywood2009)
GRAPH_belgium_osm = Graph(GRAPH_NAME_belgium_osm)
GRAPH_roadNetCA = Graph(GRAPH_NAME_roadNetCA)
GRAPH_comOrkut = Graph(GRAPH_NAME_comOrkut)
GRAPH_citPatents = Graph(GRAPH_NAME_citPatents)
GRAPH_rgg_n_2_22_s0 = Graph(GRAPH_NAME_rgg_n_2_22_s0)
GRAPH_socLiveJournal = Graph(GRAPH_NAME_socLiveJournal)
GRAPH_indochina2004 = Graph(GRAPH_NAME_indochina2004)
GRAPH_rgg_n_2_23_s0 = Graph(GRAPH_NAME_rgg_n_2_23_s0)
GRAPH_road_central = Graph(GRAPH_NAME_road_central)
GRAPH_twitter7 = Graph(GRAPH_NAME_twitter7)
GRAPH_1138_bus = Graph(GRAPH_NAME_1138_bus)
GRAPH_bcsstk08 = Graph(GRAPH_NAME_bcsstk08)
GRAPH_bcsstk33 = Graph(GRAPH_NAME_bcsstk33)
GRAPH_synth1k = Graph(GRAPH_NAME_synth1k)
GRAPH_synth10k = Graph(GRAPH_NAME_synth10k)
GRAPH_synth100k = Graph(GRAPH_NAME_synth100k)

GRAPHS_DATA: dict[str, Graph] = {
    GRAPH_NAME_coAuthorsCiteseer: GRAPH_coAuthorsCiteseer,
    GRAPH_NAME_mycielskian19: GRAPH_mycielskian19,
    GRAPH_NAME_coPapersDBLP: GRAPH_coPapersDBLP,
    GRAPH_NAME_amazon2008: GRAPH_amazon2008,
    GRAPH_NAME_hollywood2009: GRAPH_hollywood2009,
    GRAPH_NAME_belgium_osm: GRAPH_belgium_osm,
    GRAPH_NAME_roadNetCA: GRAPH_roadNetCA,
    GRAPH_NAME_comOrkut: GRAPH_comOrkut,
    GRAPH_NAME_citPatents: GRAPH_citPatents,
    GRAPH_NAME_rgg_n_2_22_s0: GRAPH_rgg_n_2_22_s0,
    GRAPH_NAME_socLiveJournal: GRAPH_socLiveJournal,
    GRAPH_NAME_indochina2004: GRAPH_indochina2004,
    GRAPH_NAME_rgg_n_2_23_s0: GRAPH_rgg_n_2_23_s0,
    GRAPH_NAME_road_central: GRAPH_road_central,
    GRAPH_NAME_twitter7: GRAPH_twitter7,
    GRAPH_NAME_1138_bus: GRAPH_1138_bus,
    GRAPH_NAME_bcsstk08: GRAPH_bcsstk08,
    GRAPH_NAME_bcsstk33: GRAPH_bcsstk33,
    GRAPH_NAME_synth1k: GRAPH_synth1k,
    GRAPH_NAME_synth10k: GRAPH_synth10k,
    GRAPH_NAME_synth100k: GRAPH_synth100k,
}

GRAPHS_BFS = [
    GRAPH_coAuthorsCiteseer,
    GRAPH_coPapersDBLP,
    GRAPH_amazon2008,
    GRAPH_hollywood2009,
    GRAPH_belgium_osm,
    GRAPH_roadNetCA,
    GRAPH_comOrkut,
    GRAPH_citPatents,
    GRAPH_rgg_n_2_22_s0,
    GRAPH_socLiveJournal,
    GRAPH_indochina2004,
    GRAPH_rgg_n_2_23_s0,
    GRAPH_road_central,
    GRAPH_1138_bus,
    GRAPH_bcsstk08,
    GRAPH_bcsstk33,
    GRAPH_mycielskian19,
    GRAPH_twitter7,
]

GRAPHS_SSSP = [
    GRAPH_coAuthorsCiteseer,
    GRAPH_coPapersDBLP,
    GRAPH_amazon2008,
    GRAPH_hollywood2009,
    GRAPH_belgium_osm,
    GRAPH_roadNetCA,
    GRAPH_comOrkut,
    GRAPH_citPatents,
    GRAPH_rgg_n_2_22_s0,
    GRAPH_socLiveJournal,
    GRAPH_indochina2004,
    GRAPH_rgg_n_2_23_s0,
    GRAPH_road_central,
    GRAPH_1138_bus,
    GRAPH_bcsstk08,
    GRAPH_bcsstk33,
    GRAPH_mycielskian19,
    GRAPH_twitter7,
]

GRAPHS_PR = [
    GRAPH_coAuthorsCiteseer,
    GRAPH_coPapersDBLP,
    GRAPH_amazon2008,
    GRAPH_hollywood2009,
    GRAPH_belgium_osm,
    GRAPH_roadNetCA,
    GRAPH_comOrkut,
    GRAPH_citPatents,
    GRAPH_rgg_n_2_22_s0,
    GRAPH_socLiveJournal,
    GRAPH_rgg_n_2_23_s0,
    GRAPH_road_central,
    GRAPH_1138_bus,
    GRAPH_bcsstk08,
    GRAPH_bcsstk33,
    GRAPH_mycielskian19,
    GRAPH_twitter7,
]

GRAPHS_TC = [
    GRAPH_coAuthorsCiteseer,
    GRAPH_coPapersDBLP,
    GRAPH_amazon2008,
    GRAPH_roadNetCA,
    GRAPH_comOrkut,
    GRAPH_citPatents,
    GRAPH_socLiveJournal,
    GRAPH_rgg_n_2_22_s0,
    GRAPH_rgg_n_2_23_s0,
    GRAPH_road_central,
    GRAPH_1138_bus,
    GRAPH_bcsstk08,
    GRAPH_bcsstk33,
]

ALGORITHMS: list[str] = [
    ALGORITHM_NAME_bfs,
    ALGORITHM_NAME_sssp,
    ALGORITHM_NAME_pr,
    ALGORITHM_NAME_tc,
]

GRAPHS: dict[str, list[Graph]] = {
    ALGORITHM_NAME_bfs: GRAPHS_BFS,
    ALGORITHM_NAME_sssp: GRAPHS_SSSP,
    ALGORITHM_NAME_pr: GRAPHS_PR,
    ALGORITHM_NAME_tc: GRAPHS_TC,
}
