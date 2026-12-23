"""Component-aware molecular D-MPNN with frozen Target/E3 ESM-2 features."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from torch.utils.data import Dataset
from torch_geometric.utils.smiles import e_map, from_smiles, x_map

COMPONENT_FIELDS = ("canonical_smiles", "warhead", "linker", "e3_ligand")
COMPONENT_NAMES = ("full", "warhead", "linker", "e3_ligand")
ABLATION_MODES = (
    "full",
    "no_gate",
    "no_target_side",
    "no_esm2",
    "no_warhead",
    "no_linker",
    "no_e3_ligand",
    "no_full_protac",
    "full_graph_only",
    "no_target_side_warhead",
)
DESCRIPTOR_NAMES = (
    "molecular_weight",
    "clogp",
    "tpsa",
    "hbond_donors",
    "hbond_acceptors",
    "rotatable_bonds",
    "rings",
    "fraction_csp3",
    "heavy_atoms",
    "formal_charge",
)
ATOM_CARDINALITIES = tuple(len(values) for values in x_map.values())
BOND_CARDINALITIES = tuple(len(values) for values in e_map.values())
ATOM_FEATURE_DIM = sum(ATOM_CARDINALITIES)
BOND_FEATURE_DIM = sum(BOND_CARDINALITIES)


@dataclass(frozen=True)
class MoleculeGraph:
    atom_features: torch.Tensor
    edge_index: torch.Tensor
    bond_features: torch.Tensor
    reverse_edge_index: torch.Tensor
    valid: bool


@dataclass
class GraphBatch:
    atom_features: torch.Tensor
    edge_index: torch.Tensor
    bond_features: torch.Tensor
    reverse_edge_index: torch.Tensor
    atom_batch: torch.Tensor
    molecule_count: int

    def to(self, device: torch.device) -> "GraphBatch":
        return GraphBatch(
            atom_features=self.atom_features.to(device),
            edge_index=self.edge_index.to(device),
            bond_features=self.bond_features.to(device),
            reverse_edge_index=self.reverse_edge_index.to(device),
            atom_batch=self.atom_batch.to(device),
            molecule_count=self.molecule_count,
        )


def one_hot(values: torch.Tensor, cardinalities: tuple[int, ...]) -> torch.Tensor:
    if values.ndim != 2 or values.shape[1] != len(cardinalities):
        raise ValueError(
            f"Categorical feature shape {tuple(values.shape)} does not match "
            f"{len(cardinalities)} fields"
        )
    encoded = [
        F.one_hot(values[:, column].long(), num_classes=size)
        for column, size in enumerate(cardinalities)
    ]
    return torch.cat(encoded, dim=1).float()


def molecule_descriptors(molecule: Chem.Mol) -> torch.Tensor:
    """Return the ten RDKit descriptors in feature order."""
    formal_charge = sum(atom.GetFormalCharge() for atom in molecule.GetAtoms())
    values = [
        Descriptors.MolWt(molecule),
        Crippen.MolLogP(molecule),
        rdMolDescriptors.CalcTPSA(molecule),
        Lipinski.NumHDonors(molecule),
        Lipinski.NumHAcceptors(molecule),
        Lipinski.NumRotatableBonds(molecule),
        rdMolDescriptors.CalcNumRings(molecule),
        rdMolDescriptors.CalcFractionCSP3(molecule),
        molecule.GetNumHeavyAtoms(),
        formal_charge,
    ]
    return torch.tensor(values, dtype=torch.float32)


def _reverse_edges(edge_index: torch.Tensor) -> torch.Tensor:
    edge_count = edge_index.shape[1]
    if edge_count == 0:
        return torch.empty(0, dtype=torch.long)
    lookup = {
        (int(edge_index[0, edge]), int(edge_index[1, edge])): edge for edge in range(edge_count)
    }
    reverse = []
    for edge in range(edge_count):
        source = int(edge_index[0, edge])
        target = int(edge_index[1, edge])
        if (target, source) not in lookup:
            raise ValueError(f"Directed bond {source}->{target} has no reverse edge")
        reverse.append(lookup[(target, source)])
    return torch.tensor(reverse, dtype=torch.long)


def featurize_molecule(smiles: str, required: bool = False) -> tuple[MoleculeGraph, torch.Tensor]:
    """Build a molecular graph and descriptors, using zeros for invalid optional components."""
    text = (smiles or "").strip()
    molecule = None if text in {"", "None", "nan", "no link"} else Chem.MolFromSmiles(text)
    valid = molecule is not None
    if required and not valid:
        raise ValueError(f"Required molecule could not be parsed: {smiles!r}")
    if molecule is None:
        molecule = Chem.MolFromSmiles("*")
        assert molecule is not None

    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    graph = from_smiles(canonical)
    atom_features = one_hot(graph.x, ATOM_CARDINALITIES)
    bond_features = one_hot(graph.edge_attr, BOND_CARDINALITIES)
    reverse_edge_index = _reverse_edges(graph.edge_index)
    descriptor_values = (
        molecule_descriptors(molecule)
        if valid
        else torch.zeros(len(DESCRIPTOR_NAMES), dtype=torch.float32)
    )
    return (
        MoleculeGraph(
            atom_features=atom_features,
            edge_index=graph.edge_index.long(),
            bond_features=bond_features,
            reverse_edge_index=reverse_edge_index,
            valid=valid,
        ),
        descriptor_values,
    )


class MoleculeFeatureStore:
    """Cache molecular graphs and descriptors across models."""

    """Parse each unique full/component SMILES once and retain row-level mappings."""

    def __init__(self, rows: list[dict[str, str]]):
        self.graph_cache: dict[tuple[str, bool], tuple[MoleculeGraph, torch.Tensor]] = {}
        self.row_graphs: dict[int, tuple[MoleculeGraph, ...]] = {}
        self.row_descriptors: dict[int, torch.Tensor] = {}
        self.row_validity: dict[int, torch.Tensor] = {}
        self.invalid_counts = {name: 0 for name in COMPONENT_NAMES}

        RDLogger.DisableLog("rdApp.error")
        try:
            for row in rows:
                index = int(row["recovered_index"])
                graphs = []
                descriptors = []
                validity = []
                for position, (field, name) in enumerate(zip(COMPONENT_FIELDS, COMPONENT_NAMES)):
                    text = row[field]
                    required = position == 0
                    key = (text, required)
                    if key not in self.graph_cache:
                        self.graph_cache[key] = featurize_molecule(text, required=required)
                    graph, descriptor_values = self.graph_cache[key]
                    graphs.append(graph)
                    descriptors.append(descriptor_values)
                    validity.append(float(graph.valid))
                    if not graph.valid:
                        self.invalid_counts[name] += 1
                self.row_graphs[index] = tuple(graphs)
                self.row_descriptors[index] = torch.cat(descriptors)
                self.row_validity[index] = torch.tensor(validity, dtype=torch.float32)
        finally:
            RDLogger.EnableLog("rdApp.error")

    @property
    def descriptor_dimension(self) -> int:
        return len(COMPONENT_NAMES) * len(DESCRIPTOR_NAMES)

    def fit_scaler(
        self, rows: list[dict[str, str]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        matrix = torch.stack([self.row_descriptors[int(row["recovered_index"])] for row in rows])
        mean = matrix.mean(dim=0)
        std = matrix.std(dim=0, unbiased=False)
        std = torch.where(std < 1e-8, torch.ones_like(std), std)
        return mean, std

    def scale_descriptors(
        self, index: int, mean: torch.Tensor, std: torch.Tensor
    ) -> torch.Tensor:
        values = (self.row_descriptors[index] - mean) / std
        valid = self.row_validity[index]
        block = len(DESCRIPTOR_NAMES)
        values = values.clone()
        for component in range(len(COMPONENT_NAMES)):
            if not bool(valid[component]):
                values[component * block : (component + 1) * block] = 0.0
        return values


class ComponentDataset(Dataset):
    """Combine four molecular graphs, descriptors, a mask and two protein vectors."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        embeddings: dict[str, torch.Tensor],
        feature_store: MoleculeFeatureStore,
        descriptor_mean: torch.Tensor,
        descriptor_std: torch.Tensor,
    ):
        self.rows = rows
        self.embeddings = embeddings
        self.feature_store = feature_store
        self.descriptor_mean = descriptor_mean
        self.descriptor_std = descriptor_std

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, position: int) -> dict[str, object]:
        row = self.rows[position]
        index = int(row["recovered_index"])
        return {
            "recovered_index": index,
            "graphs": self.feature_store.row_graphs[index],
            "component_validity": self.feature_store.row_validity[index],
            "descriptors": self.feature_store.scale_descriptors(
                index, self.descriptor_mean, self.descriptor_std
            ),
            "target_esm": self.embeddings[row["target_sequence_key"]].float(),
            "e3_esm": self.embeddings[row["e3_sequence_key"]].float(),
            "label": int(row["label"]),
        }


def batch_graphs(graphs: list[MoleculeGraph]) -> GraphBatch:
    """Batch molecular graphs of different sizes."""
    atom_features = []
    edge_indexes = []
    bond_features = []
    reverse_indexes = []
    atom_batches = []
    atom_offset = 0
    edge_offset = 0
    for molecule_index, graph in enumerate(graphs):
        atom_count = graph.atom_features.shape[0]
        edge_count = graph.edge_index.shape[1]
        atom_features.append(graph.atom_features)
        edge_indexes.append(graph.edge_index + atom_offset)
        bond_features.append(graph.bond_features)
        reverse_indexes.append(graph.reverse_edge_index + edge_offset)
        atom_batches.append(torch.full((atom_count,), molecule_index, dtype=torch.long))
        atom_offset += atom_count
        edge_offset += edge_count
    return GraphBatch(
        atom_features=torch.cat(atom_features, dim=0),
        edge_index=torch.cat(edge_indexes, dim=1),
        bond_features=torch.cat(bond_features, dim=0),
        reverse_edge_index=torch.cat(reverse_indexes, dim=0),
        atom_batch=torch.cat(atom_batches, dim=0),
        molecule_count=len(graphs),
    )


def collate_batch(samples: list[dict[str, object]]) -> dict[str, object]:
    """Collate graphs, descriptors, protein vectors and labels for the data loader."""
    graph_batches = {
        name: batch_graphs(
            [sample["graphs"][position] for sample in samples]  # type: ignore[index]
        )
        for position, name in enumerate(COMPONENT_NAMES)
    }
    return {
        "recovered_index": torch.tensor(
            [sample["recovered_index"] for sample in samples], dtype=torch.long
        ),
        "graphs": graph_batches,
        "component_validity": torch.stack(
            [sample["component_validity"] for sample in samples]  # type: ignore[list-item]
        ),
        "descriptors": torch.stack(
            [sample["descriptors"] for sample in samples]  # type: ignore[list-item]
        ),
        "target_esm": torch.stack(
            [sample["target_esm"] for sample in samples]  # type: ignore[list-item]
        ),
        "e3_esm": torch.stack(
            [sample["e3_esm"] for sample in samples]  # type: ignore[list-item]
        ),
        "label": torch.tensor([sample["label"] for sample in samples], dtype=torch.float32),
    }


class DMPNNEncoder(nn.Module):
    """Pass messages along directed bonds and pool atoms into a molecular vector."""

    def __init__(self, hidden_dimension: int = 128, depth: int = 3, dropout: float = 0.15):
        super().__init__()
        if depth < 2:
            raise ValueError("D-MPNN depth must be at least 2")
        self.hidden_dimension = hidden_dimension
        self.depth = depth
        self.dropout = dropout
        self.input_layer = nn.Linear(
            ATOM_FEATURE_DIM + BOND_FEATURE_DIM, hidden_dimension, bias=False
        )
        self.message_layer = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.atom_layer = nn.Linear(ATOM_FEATURE_DIM + hidden_dimension, hidden_dimension)
        self.output_norm = nn.LayerNorm(hidden_dimension)

    def forward(self, graph: GraphBatch) -> torch.Tensor:
        # Directed bond messages are pooled first by atom, then by molecule.
        atom_count = graph.atom_features.shape[0]
        edge_count = graph.edge_index.shape[1]
        if edge_count:
            source, target = graph.edge_index
            initial = F.relu(
                self.input_layer(
                    torch.cat([graph.atom_features[source], graph.bond_features], dim=1)
                )
            )
            messages = initial
            for _ in range(self.depth - 1):
                incoming = torch.zeros(
                    (atom_count, self.hidden_dimension),
                    device=messages.device,
                    dtype=messages.dtype,
                )
                incoming.index_add_(0, target, messages)
                non_reverse = incoming[source] - messages[graph.reverse_edge_index]
                messages = F.relu(initial + self.message_layer(non_reverse))
                messages = F.dropout(messages, p=self.dropout, training=self.training)
            atom_messages = torch.zeros(
                (atom_count, self.hidden_dimension),
                device=messages.device,
                dtype=messages.dtype,
            )
            atom_messages.index_add_(0, target, messages)
        else:
            atom_messages = torch.zeros(
                (atom_count, self.hidden_dimension),
                device=graph.atom_features.device,
                dtype=graph.atom_features.dtype,
            )
        atom_hidden = F.relu(
            self.atom_layer(torch.cat([graph.atom_features, atom_messages], dim=1))
        )
        atom_hidden = F.dropout(atom_hidden, p=self.dropout, training=self.training)
        molecule_hidden = torch.zeros(
            (graph.molecule_count, self.hidden_dimension),
            device=atom_hidden.device,
            dtype=atom_hidden.dtype,
        )
        molecule_hidden.index_add_(0, graph.atom_batch, atom_hidden)
        counts = torch.bincount(graph.atom_batch, minlength=graph.molecule_count).clamp_min(1)
        molecule_hidden = molecule_hidden / counts.unsqueeze(1)
        return self.output_norm(molecule_hidden)


class PairInteraction(nn.Module):
    """Combine each component and protein with their product and absolute difference."""

    def __init__(self, dimension: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimension * 4, dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(dimension),
        )

    def forward(self, molecule: torch.Tensor, protein: torch.Tensor) -> torch.Tensor:
        values = torch.cat(
            [molecule, protein, molecule * protein, torch.abs(molecule - protein)], dim=1
        )
        return self.network(values)


class DuoPROModel(nn.Module):
    """Predict one logit per record from component graphs, protein vectors and descriptors."""

    def __init__(
        self,
        descriptor_dimension: int,
        hidden_dimension: int = 128,
        message_depth: int = 3,
        dropout: float = 0.20,
        ablation: str = "full",
        no_e3_interaction: bool = False,
    ):
        super().__init__()
        if ablation not in ABLATION_MODES:
            raise ValueError(f"Unknown ablation mode: {ablation}")
        self.ablation = ablation
        self.no_e3_interaction = no_e3_interaction
        self.descriptor_dimension = descriptor_dimension
        if descriptor_dimension % len(COMPONENT_NAMES):
            raise ValueError("Descriptor dimension is not divisible by component count")
        self.descriptor_block = descriptor_dimension // len(COMPONENT_NAMES)
        self.graph_encoder = DMPNNEncoder(
            hidden_dimension=hidden_dimension,
            depth=message_depth,
            dropout=dropout,
        )
        self.component_projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(hidden_dimension, hidden_dimension),
                    nn.GELU(),
                    nn.LayerNorm(hidden_dimension),
                )
                for name in COMPONENT_NAMES
            }
        )
        self.target_projection = nn.Sequential(
            nn.LayerNorm(640),
            nn.Linear(640, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.e3_projection = nn.Sequential(
            nn.LayerNorm(640),
            nn.Linear(640, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.target_interaction = PairInteraction(hidden_dimension, dropout)
        self.e3_interaction = PairInteraction(hidden_dimension, dropout)
        self.descriptor_network = nn.Sequential(
            nn.LayerNorm(descriptor_dimension),
            nn.Linear(descriptor_dimension, 64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.linker_context = nn.Sequential(
            nn.Linear(hidden_dimension + 64 + len(COMPONENT_NAMES), hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dimension),
        )
        self.target_gate = nn.Linear(hidden_dimension, hidden_dimension)
        self.e3_gate = nn.Linear(hidden_dimension, hidden_dimension)
        classifier_input = hidden_dimension * 5 + 64 + len(COMPONENT_NAMES)
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, 256),
            nn.GELU(),
            nn.Dropout(dropout + 0.05),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, batch: dict[str, object]) -> torch.Tensor:
        # Mask the components specified by the ablation.
        graph_batches: dict[str, GraphBatch] = batch["graphs"]  # type: ignore[assignment]
        base_validity: torch.Tensor = batch["component_validity"]  # type: ignore[assignment]
        base_descriptors: torch.Tensor = batch["descriptors"]  # type: ignore[assignment]
        molecular_ablation = {
            "no_full_protac": "full",
            "no_warhead": "warhead",
            "no_linker": "linker",
            "no_e3_ligand": "e3_ligand",
            "no_target_side_warhead": "warhead",
        }.get(self.ablation)
        component_mask = torch.ones_like(base_validity)
        descriptor_mask = torch.ones_like(base_descriptors)
        if self.ablation == "full_graph_only":
            component_mask[:, 1:] = 0.0
            descriptor_mask.zero_()
        if molecular_ablation is not None:
            position = COMPONENT_NAMES.index(molecular_ablation)
            component_mask[:, position] = 0.0
            descriptor_mask[
                :, position * self.descriptor_block : (position + 1) * self.descriptor_block
            ] = 0.0
        validity = base_validity * component_mask
        descriptors = base_descriptors * descriptor_mask

        # Encode all four molecular graphs with shared weights.
        component_embeddings = {}
        for position, name in enumerate(COMPONENT_NAMES):
            encoded = self.graph_encoder(graph_batches[name])
            encoded = self.component_projections[name](encoded)
            component_embeddings[name] = encoded * validity[:, position : position + 1]

        # Project the 640-dimensional ESM-2 vectors to 128 dimensions.
        target = self.target_projection(batch["target_esm"])  # type: ignore[arg-type]
        e3 = self.e3_projection(batch["e3_esm"])  # type: ignore[arg-type]
        if self.ablation == "no_esm2":
            target = torch.zeros_like(target)
            e3 = torch.zeros_like(e3)
        # Pair the warhead and E3 ligand with their respective proteins.
        target_pair = self.target_interaction(component_embeddings["warhead"], target)
        e3_pair = self.e3_interaction(component_embeddings["e3_ligand"], e3)
        descriptor_embedding = self.descriptor_network(descriptors)
        # Combine the linker, 40 descriptors and four mask entries.
        linker_context = self.linker_context(
            torch.cat([component_embeddings["linker"], descriptor_embedding, validity], dim=1)
        )
        if self.ablation == "no_linker":
            linker_context = torch.zeros_like(linker_context)
            target_context = target_pair
            e3_context = e3_pair
        elif self.ablation == "no_gate":
            # Preserve linker context and all inputs; bypass only multiplicative gates.
            target_context = target_pair
            e3_context = e3_pair
        else:
            target_context = target_pair * torch.sigmoid(self.target_gate(linker_context))
            e3_context = e3_pair * torch.sigmoid(self.e3_gate(linker_context))
        if self.ablation == "full_graph_only":
            linker_context = torch.zeros_like(linker_context)
            target_context = torch.zeros_like(target_context)
            e3_context = torch.zeros_like(e3_context)
        if self.ablation in {
            "no_target_side",
            "no_target_side_warhead",
        }:
            target_context = torch.zeros_like(target_context)
        if self.no_e3_interaction:
            e3_context = torch.zeros_like(e3_context)
        # Compute the elementwise product of the two contexts.
        cooperative = target_context * e3_context
        fused = torch.cat(
            [
                component_embeddings["full"],
                target_context,
                e3_context,
                linker_context,
                cooperative,
                descriptor_embedding,
                validity,
            ],
            dim=1,
        )
        # Inference applies a sigmoid to the logit.
        return self.classifier(fused).squeeze(1)


def move_batch(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    """Move all batch tensors to the selected device."""
    return {
        "recovered_index": batch["recovered_index"].to(device),  # type: ignore[union-attr]
        "graphs": {
            name: graph.to(device)
            for name, graph in batch["graphs"].items()  # type: ignore[union-attr]
        },
        "component_validity": batch["component_validity"].to(device),  # type: ignore[union-attr]
        "descriptors": batch["descriptors"].to(device),  # type: ignore[union-attr]
        "target_esm": batch["target_esm"].to(device),  # type: ignore[union-attr]
        "e3_esm": batch["e3_esm"].to(device),  # type: ignore[union-attr]
        "label": batch["label"].to(device),  # type: ignore[union-attr]
    }


def descriptor_schema() -> list[str]:
    """List the four sets of ten descriptor names in model input order."""
    return [
        f"{component}.{descriptor}"
        for component in COMPONENT_NAMES
        for descriptor in DESCRIPTOR_NAMES
    ]
