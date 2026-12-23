"""
Data Processing Script for Compound and Protein Embedding Generation.

This script processes chemical compounds (SMILES) and protein sequences to generate
their respective representations for machine learning models. 
1. It converts SMILES strings into molecular graphs and their corresponding line-graphs, 
   then extracts embeddings using a pretrained GNN (e.g., LEMON).
2. It extracts protein embeddings from amino acid sequences using the pretrained ESM-2 model.
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
import rdkit
from rdkit import Chem
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import remove_self_loops
from torch_geometric.transforms import BaseTransform
from torch_geometric.typing import OptTensor
from torch_sparse import coalesce
from torch_scatter import scatter_add
from transformers import AutoTokenizer, AutoModel
from src import GNN

# Allowable node (atom) and edge (bond) features for RDKit molecular featurization
allowable_features = {
    'possible_atomic_num_list' : list(range(1, 119)),
    'possible_formal_charge_list' : [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
    'possible_chirality_list' : [
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
        Chem.rdchem.ChiralType.CHI_OTHER
    ],
    'possible_hybridization_list' : [
        Chem.rdchem.HybridizationType.S,
        Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2, Chem.rdchem.HybridizationType.UNSPECIFIED
    ],
    'possible_numH_list' : [0, 1, 2, 3, 4, 5, 6, 7, 8],
    'possible_implicit_valence_list' : [0, 1, 2, 3, 4, 5, 6],
    'possible_degree_list' : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'possible_bonds' : [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC
    ],
    'possible_bond_dirs' : [ # Only for double bond stereo information
        Chem.rdchem.BondDir.NONE,
        Chem.rdchem.BondDir.ENDUPRIGHT,
        Chem.rdchem.BondDir.ENDDOWNRIGHT
    ]
}

def smiles_to_graph(smiles):
    """
    Converts an RDKit Mol object (from a SMILES string) to a graph Data object 
    required by the PyTorch Geometric package. 
    
    Note: Uses simplified atom and bond features represented as indices.
    
    Args:
        smiles (str): SMILES string representation of the molecule.
        
    Returns:
        Data: PyTorch Geometric graph data object with attributes: x, edge_index, edge_attr.
    """
    mol = Chem.MolFromSmiles(smiles)

    # Atom Featurization (nodes)
    num_atom_features = 2 # Atom type and chirality tag
    atom_features_list = []
    for atom in mol.GetAtoms():
        atom_feature = [allowable_features['possible_atomic_num_list'].index(
            atom.GetAtomicNum())] + [allowable_features[
            'possible_chirality_list'].index(atom.GetChiralTag())]
        atom_features_list.append(atom_feature)
    x = torch.tensor(np.array(atom_features_list), dtype=torch.long)

    # Bond featurization (edges)
    num_bond_features = 2 # Bond type and bond direction
    if len(mol.GetBonds()) > 0: # Check if the molecule has bonds
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_feature = [allowable_features['possible_bonds'].index(
                bond.GetBondType())] + [allowable_features[
                                            'possible_bond_dirs'].index(
                bond.GetBondDir())]
            
            # Treat the graph as undirected by adding edges in both directions
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        # edge_index: Graph connectivity in COO format with shape [2, num_edges]
        edge_index = torch.tensor(np.array(edges_list).T, dtype=torch.long)

        # edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
        edge_attr = torch.tensor(np.array(edge_features_list),
                                 dtype=torch.long)
    else: # Handle isolated atoms (molecules without bonds)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, num_bond_features), dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    return data

class LGData(Data):
    """
    Custom PyTorch Geometric Data class tailored for Line Graphs.
    Ensures that batching behaves correctly by incrementing the `lg_edge_index`
    based on the number of nodes in the line graph (`lg_num_nodes`), not the original graph.
    """
    def __init__(self, x: OptTensor=None, edge_index: OptTensor=None,
                 edge_attr: OptTensor=None, y: OptTensor=None,
                 pos: OptTensor=None, **kwargs):
        super().__init__(x, edge_index, edge_attr, y, pos, **kwargs)

    def __inc__(self, key, value, *args, **kwargs):
        if key == 'lg_edge_index':
            return self.lg_num_nodes
        else:
            return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        return super().__cat_dim__(key, value, *args, **kwargs)
        
class LineGraph(BaseTransform):
    r"""Converts a graph to its corresponding line-graph:

    .. math::
        L(\mathcal{G}) &= (\mathcal{V}^{\prime}, \mathcal{E}^{\prime})

        \mathcal{V}^{\prime} &= \mathcal{E}

        \mathcal{E}^{\prime} &= \{ (e_1, e_2) : e_1 \cap e_2 \neq \emptyset \}

    Line-graph node indices are equal to indices in the original graph's
    coalesced :obj:`edge_index`.
    For undirected graphs, the maximum line-graph node index is
    :obj:`(data.edge_index.size(1) // 2) - 1`.

    New node features are given by old edge attributes.
    For undirected graphs, edge attributes for reciprocal edges
    :obj:`(row, col)` and :obj:`(col, row)` get summed together.

    Args:
        force_directed (bool, optional): If set to :obj:`True`, the graph will
            be always treated as a directed graph. (default: :obj:`False`)
    """
    def __init__(self, force_directed=False):
        self.force_directed = force_directed

    def __call__(self, data):
        lgd = LGData()

        # Copy original graph data to the Line Graph data object
        for key in data.keys():
            lgd[key] = data[key]
        
        # Edge case: Graph with no edges
        if lgd.edge_index.shape[1] == 0:
            lgd.lg_edge_index_map = torch.tensor([range(lgd.num_nodes), range(lgd.num_nodes)],
                                                 dtype=data.edge_index.dtype)  # lg_node = g_edge
            lgd.lg_edge_index_map2 = torch.tensor([], dtype=data.edge_index.dtype) # lg_edge == g_node
            lgd.lg_x = torch.zeros(lgd.num_nodes, 2, dtype=lgd.x.dtype)
            lgd.lg_edge_index = lgd.edge_index
            lgd.lg_num_nodes = lgd.num_nodes
            return lgd

        N = data.num_nodes
        edge_index, edge_attr = data.edge_index, data.edge_attr
        (row, col), edge_attr = coalesce(edge_index, edge_attr, N, N)

        # Compute node indices for the line graph
        mask = row < col
        row, col = row[mask], col[mask]
        i = torch.arange(row.size(0), dtype=torch.long, device=row.device)

        # Store the mapping from original edges to line graph nodes
        lgd.lg_edge_index_map = torch.stack([row, col], dim=0)

        (row, col), i = coalesce(
            torch.stack([
                torch.cat([row, col], dim=0),
                torch.cat([col, row], dim=0)
            ], dim=0), torch.cat([i, i], dim=0), N, N)

        # Compute new edge indices according to 'i'
        count = scatter_add(torch.ones_like(row), row, dim=0,
                            dim_size=data.num_nodes)
        joints = torch.split(i, count.tolist())

        def generate_grid(x):
            row = x.view(-1, 1).repeat(1, x.numel()).view(-1)
            col = x.repeat(x.numel())
            return torch.stack([row, col], dim=0)

        joints = [generate_grid(joint) for joint in joints]
        joints = torch.cat(joints, dim=1)
        joints, _ = remove_self_loops(joints)
        N = row.size(0) // 2
        joints, _ = coalesce(joints, None, N, N)

        # Assign new node features based on old edge attributes
        if edge_attr is not None:
            lgd.lg_x = scatter_add(edge_attr, i, dim=0, dim_size=N) / 2
            lgd.lg_x = lgd.lg_x.to(dtype=lgd.x.dtype)
        lgd.lg_edge_index = joints
        lgd.lg_num_nodes = edge_index.size(1) // 2

        # Map back line graph edges to original graph nodes
        edge1 = lgd.lg_edge_index_map[:,joints[0]]
        edge2 = lgd.lg_edge_index_map[:,joints[1]]
        map2 = torch.zeros(lgd.lg_edge_index.size(1), dtype=lgd.edge_index.dtype)
        for i in range(2):
            for j in range(2):
                map2 += edge1[i] * (edge1[i] == edge2[j])
        lgd.lg_edge_index_map2 = map2
        return lgd

    def __repr__(self):
        return '{}()'.format(self.__class__.__name__)

def smiles_to_embedding(encoder, smiles):
    """
    Converts a SMILES string to a graph embedding using the specified GNN encoder.
    
    Args:
        encoder (torch.nn.Module): Pretrained Graph Neural Network.
        smiles (str): SMILES string representation of the molecule.
        
    Returns:
        torch.Tensor: Graph embedding vector for the given molecule.
    """
    device = next(encoder.parameters()).device
    data = smiles_to_graph(smiles)
    lg_data = LineGraph()(data)
    embedding = encoder(lg_data.to(device))
    return embedding

if __name__=="__main__":
    # -------------------------------------------------------------------------
    # 1. Setup and Data Loading
    # -------------------------------------------------------------------------
    concat = pd.read_csv("./data/concat.csv", keep_default_na=False)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # -------------------------------------------------------------------------
    # 2. Compound Embedding Generation (using pretrained GNN - LEMON)
    # -------------------------------------------------------------------------
    lemon = GNN(num_layer=5, emb_dim=300).to(device)
    lemon.load_state_dict(torch.load("./weights/pretrained_modules/lemon_100_a1.0_b1.0.pt", map_location=device))
    lemon_compound_embedding = {}
    lemon.eval()

    # Extract unique SMILES from all compound-related columns
    unique_smiles = np.unique(np.concatenate((
        concat.protac.unique(),
        concat.poi_ligand.unique(),
        concat.linker.unique(),
        concat.e3_ligand.unique()
    )))
    with torch.no_grad():
        for smiles in tqdm(unique_smiles, desc="Processing compound embeddings"):
            lemon_compound_embedding[smiles] = smiles_to_embedding(lemon, smiles).detach().cpu()
    torch.save(lemon_compound_embedding, "./data/lemon_compound_embedding.pt")

    # -------------------------------------------------------------------------
    # 3. Protein Embedding Generation (using pretrained LLM - ESM-2)
    # -------------------------------------------------------------------------
    esm2_tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    esm2 = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D").to(device)
    esm2_protein_embedding = {}
    esm2.eval()

    # Standardize column names to extract unique POI and E3 sequences
    poi_list = concat[["poi", "poi_sequence"]].drop_duplicates().reset_index(drop=True).rename(columns={"poi": "name", "poi_sequence": "sequence"})
    e3_list = concat[["e3", "e3_sequence"]].drop_duplicates().reset_index(drop=True).rename(columns={"e3": "name", "e3_sequence": "sequence"})
    unique_proteins = pd.concat([poi_list, e3_list], ignore_index=True).drop_duplicates()
    with torch.no_grad():
        for name, sequence in tqdm(unique_proteins.itertuples(index=False, name=None), desc="Processing protein embeddings"):
            # Max length is constrained by standard ESM-2 parameters
            inputs = esm2_tokenizer(sequence, return_tensors="pt", truncation=True, max_length=1022)
            output = esm2(**inputs.to(device))

            # Extract the last hidden state to represent the entire protein sequence
            esm2_protein_embedding[name] = output.last_hidden_state.cpu().squeeze()
    torch.save(esm2_protein_embedding, "./data/esm2_protein_embedding.pt")