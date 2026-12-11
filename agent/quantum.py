"""
Computação Quântica — classificador por kernel quântico (simulado).

As características da imagem viram ângulos de rotação em 4 qubits
(codificação por ângulo), os qubits são emaranhados com portas CNOT e o
estado final é comparado com estados‑protótipo de cada classe pela
fidelidade |<ψ_imagem|ψ_classe>|² — o "kernel quântico".

O simulador de vetor de estado é escrito em NumPy, então roda no Heroku
sem Qiskit. O mesmo circuito pode ser executado em hardware real (IBM,
AWS Braket) com Qiskit, se desejado.
"""
from __future__ import annotations

import numpy as np

N_QUBITS = 4
DIM = 2 ** N_QUBITS

# Protótipos (brilho, saturação, densidade de bordas, proporção de branco), escala 0–1
PROTOTIPOS = {
    "Documento / certificado": [0.85, 0.10, 0.60, 0.80],
    "Banner / peça gráfica": [0.55, 0.75, 0.40, 0.15],
    "Fotografia natural": [0.45, 0.40, 0.25, 0.05],
    "Imagem escura / noturna": [0.15, 0.25, 0.10, 0.00],
}


def _ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(theta: float) -> np.ndarray:
    return np.array([[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=complex)


def _aplicar_1q(estado: np.ndarray, porta: np.ndarray, q: int) -> np.ndarray:
    psi = estado.reshape([2] * N_QUBITS)
    psi = np.moveaxis(np.tensordot(porta, psi, axes=([1], [q])), 0, q)
    return psi.reshape(DIM)


def _cnot(estado: np.ndarray, ctrl: int, alvo: int) -> np.ndarray:
    psi = estado.reshape([2] * N_QUBITS).copy()
    idx = [slice(None)] * N_QUBITS
    idx[ctrl] = 1
    sub = psi[tuple(idx)]
    eixo = alvo if alvo < ctrl else alvo - 1
    psi[tuple(idx)] = np.flip(sub, axis=eixo)
    return psi.reshape(DIM)


def circuito(features: list[float]) -> np.ndarray:
    """Feature map: RY(πx) → CNOT em cadeia → RZ(πx) → RY(πx/2)."""
    x = np.clip(np.asarray(features, dtype=float), 0, 1)
    estado = np.zeros(DIM, dtype=complex)
    estado[0] = 1.0
    for q in range(N_QUBITS):
        estado = _aplicar_1q(estado, _ry(np.pi * x[q]), q)
    for q in range(N_QUBITS - 1):
        estado = _cnot(estado, q, q + 1)
    for q in range(N_QUBITS):
        estado = _aplicar_1q(estado, _rz(np.pi * x[q]), q)
        estado = _aplicar_1q(estado, _ry(np.pi * x[q] / 2), q)
    return estado


def fidelidade(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(np.vdot(a, b)) ** 2)


def medir(estado: np.ndarray, shots: int = 1024, seed: int = 7) -> dict:
    prob = np.abs(estado) ** 2
    prob = prob / prob.sum()
    amostras = np.random.default_rng(seed).choice(DIM, size=shots, p=prob)
    contagem = np.bincount(amostras, minlength=DIM)
    return {format(i, f"0{N_QUBITS}b"): int(c) for i, c in enumerate(contagem)}


def vetor_features(carac: dict) -> list[float]:
    return [
        carac["brilho"],
        carac["saturacao"],
        min(carac["densidade_bordas"] / 0.15, 1.0),  # normaliza
        carac["proporcao_branco"],
    ]


def analisar(carac: dict, pergunta: str) -> dict:
    x = vetor_features(carac)
    psi = circuito(x)
    kernel = {nome: fidelidade(psi, circuito(p)) for nome, p in PROTOTIPOS.items()}
    total = sum(kernel.values()) or 1.0
    ranking = sorted(((n, v / total) for n, v in kernel.items()), key=lambda t: -t[1])
    classe, confianca = ranking[0]

    contagens = medir(psi)
    top = sorted(contagens.items(), key=lambda t: -t[1])[:3]
    resposta = (
        f"Pergunta: \"{pergunta or 'Que tipo de imagem é esta?'}\". "
        f"O kernel quântico de {N_QUBITS} qubits classificou a imagem como "
        f"\"{classe}\" ({confianca:.0%} da similaridade total). "
        f"Estados mais medidos: " + ", ".join(f"|{b}⟩ ({c})" for b, c in top) + "."
    )
    return {
        "modo": "quantico",
        "features_qubits": [round(v, 3) for v in x],
        "circuito": [
            "q0..q3: RY(π·x)  — codificação por ângulo",
            "CNOT(q0→q1), CNOT(q1→q2), CNOT(q2→q3) — emaranhamento",
            "q0..q3: RZ(π·x) · RY(π·x/2) — camada de reuploading",
            "Medição na base computacional (1024 shots)",
        ],
        "kernel": [{"classe": n, "similaridade": round(v, 4)} for n, v in ranking],
        "classe": classe,
        "confianca": round(confianca, 4),
        "contagens": contagens,
        "resposta": resposta,
    }
