"""
Computação Clássica — percepção multimodal (imagem + texto).

O agente extrai características visuais da imagem com NumPy/Pillow
(sem GPU, roda no Heroku) e combina com a pergunta do usuário.
Se a variável ANTHROPIC_API_KEY existir, a imagem e a pergunta também
são enviadas a um modelo de visão (Claude) para uma resposta em linguagem natural.
"""
from __future__ import annotations

import base64
import io
import os

import numpy as np
from PIL import Image

MAX_LADO = 512  # reduz a imagem para acelerar a análise


def carregar_imagem(dados: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(dados)).convert("RGB")
    img.thumbnail((MAX_LADO, MAX_LADO))
    return img


def _sobel(cinza: np.ndarray) -> np.ndarray:
    """Magnitude do gradiente (detector de bordas de Sobel) em NumPy puro."""
    p = np.pad(cinza, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.hypot(gx, gy)


def _cores_dominantes(img: Image.Image, k: int = 5) -> list[dict]:
    q = img.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    paleta = q.getpalette()[: k * 3]
    contagem = sorted(q.getcolors(), reverse=True)
    total = sum(c for c, _ in contagem)
    cores = []
    for qtd, idx in contagem[:k]:
        r, g, b = paleta[idx * 3: idx * 3 + 3]
        cores.append({"hex": f"#{r:02x}{g:02x}{b:02x}", "percentual": round(100 * qtd / total, 1)})
    return cores


def extrair_caracteristicas(img: Image.Image) -> dict:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    cinza = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    bordas = _sobel(cinza)

    brilho = float(cinza.mean())
    contraste = float(cinza.std())
    densidade_bordas = float((bordas > 0.5).mean())
    nitidez = float(bordas.var())
    maxc, minc = arr.max(axis=2), arr.min(axis=2)
    saturacao = float(np.where(maxc > 0, (maxc - minc) / np.maximum(maxc, 1e-6), 0).mean())
    proporcao_branco = float((cinza > 0.85).mean())

    hist = [int(v) for v in np.histogram(cinza, bins=16, range=(0, 1))[0]]

    return {
        "largura": img.width,
        "altura": img.height,
        "brilho": round(brilho, 3),
        "contraste": round(contraste, 3),
        "saturacao": round(saturacao, 3),
        "densidade_bordas": round(densidade_bordas, 3),
        "nitidez": round(nitidez, 4),
        "proporcao_branco": round(proporcao_branco, 3),
        "cores_dominantes": _cores_dominantes(img),
        "histograma_brilho": hist,
    }


def interpretar(c: dict) -> list[str]:
    """Raciocínio por regras: transforma números em observações legíveis."""
    obs = []
    obs.append("Imagem clara." if c["brilho"] > 0.6 else "Imagem escura." if c["brilho"] < 0.35 else "Brilho equilibrado.")
    if c["proporcao_branco"] > 0.4 and c["saturacao"] < 0.25:
        obs.append("Muito fundo branco e pouca cor: provável documento, certificado ou texto.")
    if c["saturacao"] > 0.45:
        obs.append("Cores vivas: provável ilustração, banner ou peça gráfica.")
    if c["densidade_bordas"] > 0.08:
        obs.append("Muitos contornos e detalhes finos (texto, bordas ou textura).")
    elif c["densidade_bordas"] < 0.02:
        obs.append("Poucos contornos: áreas lisas ou imagem desfocada.")
    if c["contraste"] < 0.12:
        obs.append("Contraste baixo; pode valer a pena realçar antes de usar.")
    if c["largura"] > c["altura"] * 1.6:
        obs.append("Formato panorâmico, bom para capa ou cabeçalho.")
    return obs


def _resposta_llm(dados: bytes, mime: str, pergunta: str) -> str | None:
    chave = os.environ.get("ANTHROPIC_API_KEY")
    if not chave:
        return None
    try:
        import anthropic

        cliente = anthropic.Anthropic(api_key=chave)
        msg = cliente.messages.create(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            max_tokens=700,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": mime,
                                                 "data": base64.b64encode(dados).decode()}},
                    {"type": "text", "text": f"Responda em português do Brasil, de forma objetiva. {pergunta}"},
                ],
            }],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    except Exception as erro:  # a análise local continua funcionando
        return f"(Modelo de visão indisponível: {erro})"


def analisar(dados: bytes, mime: str, pergunta: str) -> dict:
    img = carregar_imagem(dados)
    carac = extrair_caracteristicas(img)
    obs = interpretar(carac)
    resposta = _resposta_llm(dados, mime, pergunta or "Descreva esta imagem.")
    if resposta is None:
        resposta = (
            f"Pergunta: \"{pergunta or 'Descreva esta imagem.'}\". "
            f"Análise local ({carac['largura']}x{carac['altura']} px): " + " ".join(obs)
            + " Defina ANTHROPIC_API_KEY para respostas em linguagem natural com visão computacional."
        )
    return {"modo": "classico", "caracteristicas": carac, "observacoes": obs, "resposta": resposta}
