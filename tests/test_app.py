import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.pop("ANTHROPIC_API_KEY", None)

import numpy as np
from PIL import Image

from agent import quantum
from app import app


def _png(cor=(255, 255, 255)):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), cor).save(buf, "PNG")
    buf.seek(0)
    return buf


def test_pagina_tem_contatos():
    html = app.test_client().get("/").get_data(as_text=True)
    assert "wa.me/5521999618643" in html and "inforpop@hotmail.com" in html


def test_classico_com_exemplo():
    d = app.test_client().post("/api/classico", data={"pergunta": "O que é?"}).get_json()
    assert d["modo"] == "classico" and d["caracteristicas"]["largura"] > 0


def test_quantico_upload():
    d = app.test_client().post("/api/quantico", data={"imagem": (_png(), "b.png")},
                               content_type="multipart/form-data").get_json()
    assert d["classe"] in quantum.PROTOTIPOS
    assert sum(d["contagens"].values()) == 1024


def test_estado_normalizado_e_fidelidade_identica():
    psi = quantum.circuito([0.3, 0.7, 0.1, 0.9])
    assert np.isclose(np.linalg.norm(psi), 1.0)
    assert np.isclose(quantum.fidelidade(psi, psi), 1.0)
