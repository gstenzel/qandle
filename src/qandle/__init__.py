"""Qandle: composable, differentiable quantum layers for PyTorch."""

from . import functional, remapping
from .blocks import (
    AmplitudeEmbedding,
    AngleEmbedding,
    BasicEntangler,
    Block,
    Circuit,
    DataReuploading,
    Sequential,
    StronglyEntangling,
    circuit,
)
from .models import QNN, StronglyEntanglingLayer
from .observables import Expectation, PauliX, PauliY, PauliZ, Probabilities, State
from .operations import (
    CCX,
    CNOT,
    CZ,
    RX,
    RY,
    RZ,
    SWAP,
    H,
    Operation,
    Rot,
    Toffoli,
    Unitary,
    X,
    Y,
    Z,
    adjoint,
    controlled,
    decomposition,
    operation,
)
from .program import Program
from .remapping import Weight

__version__ = "0.2.0"

__all__ = [
    "CCX",
    "CNOT",
    "CZ",
    "QNN",
    "RX",
    "RY",
    "RZ",
    "SWAP",
    "AmplitudeEmbedding",
    "AngleEmbedding",
    "BasicEntangler",
    "Block",
    "Circuit",
    "DataReuploading",
    "Expectation",
    "H",
    "Operation",
    "PauliX",
    "PauliY",
    "PauliZ",
    "Probabilities",
    "Program",
    "Rot",
    "Sequential",
    "State",
    "StronglyEntangling",
    "StronglyEntanglingLayer",
    "Toffoli",
    "Unitary",
    "Weight",
    "X",
    "Y",
    "Z",
    "adjoint",
    "circuit",
    "controlled",
    "decomposition",
    "functional",
    "operation",
    "remapping",
]
