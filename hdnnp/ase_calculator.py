import torch
import numpy as np

from ase.calculators.calculator import Calculator, all_changes
from pathlib import Path
from typing import List, Union

# HDNNPモジュールをインポート
from . import config as hdnnp_config
from .symmetry_calculator import SymmetryCalculator
from .model import HDNNPModel


class HDNNP_ASE_Calculator(Calculator):
    """
    ASE (Atomic Simulation Environment) interface for a High-Dimensional
    Neural Network Potential (HDNNP) model.

    This calculator uses an ensemble of trained HDNNP models to predict
    energy and forces, and also provides the standard deviation of the forces
    as a measure of uncertainty.
    """
    implemented_properties = ['energy', 'forces']

    def __init__(self, model_paths: List[Union[str, Path]], device: str = 'cpu', **kwargs):
        """
        Args:
            model_paths (list[str | Path]): List of paths to the trained ensemble model files (.pt).
            device (str): Device to run the calculations on ('cpu' or 'cuda').
        """
        super().__init__(**kwargs)

        self.device = torch.device(device)
        
        if not model_paths:
            raise ValueError("At least one model path must be provided.")

        self.checkpoint_dir = Path(model_paths[0]).parent
        self._load_config()

        self.sym_calc = SymmetryCalculator()
        self.models = self._load_models(model_paths)
        
        self.g_min = None
        self.g_max = None
        sf_range_path = self.checkpoint_dir / hdnnp_config.SF_RANGE_FILENAME
        if sf_range_path.exists():
            sf_range_data = torch.load(sf_range_path, map_location=self.device)
            self.g_min = sf_range_data['G_min']
            self.g_max = sf_range_data['G_max']
            print("[INFO] HDNNP_ASE_Calculator: Loaded symmetry function range for extrapolation check.")
        else:
            print("[WARN] HDNNP_ASE_Calculator: sf_range.pt not found. Extrapolation check will be disabled.")


    def _load_config(self):
        """Load configuration from the checkpoint directory."""
        import json
        config_path = self.checkpoint_dir / "config_used.json"
        if not config_path.exists():
            raise FileNotFoundError(f"config_used.json not found in {self.checkpoint_dir}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            saved_config = json.load(f)

        for key, value in saved_config.items():
            if hasattr(hdnnp_config, key):
                if isinstance(getattr(hdnnp_config, key), Path):
                    setattr(hdnnp_config, key, Path(value))
                else:
                    setattr(hdnnp_config, key, value)

    def _load_models(self, model_paths: List[Union[str, Path]]) -> list[HDNNPModel]:
        """Load all ensemble models."""
        models = []
        input_dim = self.sym_calc.total_sf_dim
        for path in model_paths:
            model = HDNNPModel(input_dim).to(self.device)
            model.load_state_dict(torch.load(path, map_location=self.device))
            model.eval()
            models.append(model)
        print(f"[INFO] HDNNP_ASE_Calculator: Loaded {len(models)} ensemble models.")
        return models

    def calculate(self, atoms=None, properties=['energy'], system_changes=all_changes):
        """
        Perform the energy and force calculation.
        """
        super().calculate(atoms, properties, system_changes)

        R = torch.tensor(self.atoms.get_positions(), dtype=torch.float32, device=self.device)
        Z = torch.tensor(self.atoms.get_atomic_numbers(), dtype=torch.long, device=self.device)
        cell = torch.tensor(self.atoms.get_cell(complete=True), dtype=torch.float32, device=self.device)

        R.requires_grad_(True)

        energies = []
        forces = []
        is_extrapolated = False
        num_models = len(self.models)

        with torch.enable_grad():
            G = self.sym_calc.compute(R, Z, cell)
            
            if self.g_min is not None and self.g_max is not None:
                if torch.any((G < self.g_min) | (G > self.g_max)):
                    is_extrapolated = True

            for i, model in enumerate(self.models):
                E_atoms_pred = model(G, Z)
                total_energy = E_atoms_pred.sum()

                should_retain_graph = (i < num_models - 1)

                force_components = -torch.autograd.grad(
                    total_energy,
                    R,
                    grad_outputs=torch.ones_like(total_energy),
                    create_graph=False,
                    retain_graph=should_retain_graph
                )[0]

                energies.append(total_energy.detach().cpu().numpy())
                forces.append(force_components.detach().cpu().numpy())
        
        mean_energy = np.mean(energies)
        mean_forces = np.mean(forces, axis=0)
        
        self.results['energy'] = mean_energy
        self.results['forces'] = mean_forces
        
        if len(self.models) > 1:
            forces_std = np.std(forces, axis=0)
            self.results['forces_std'] = forces_std

        self.results['is_extrapolated'] = is_extrapolated