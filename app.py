"""
👁️ Agente Multimodal de IA — Dashboard Flask
Abas: Computação Clássica e Computação Quântica
Autor: Pedro Paulo Ribeiro — www.inforpop.com
"""
import os

from flask import Flask, jsonify, render_template, request

from agent import classical, quantum

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB

EXEMPLO = os.path.join(app.root_path, "static", "img", "banner.png")
TIPOS = {"image/png", "image/jpeg", "image/webp", "image/gif"}


def _ler_entrada():
    """Retorna (bytes, mime, pergunta) do upload ou da imagem de exemplo."""
    pergunta = (request.form.get("pergunta") or "").strip()
    arq = request.files.get("imagem")
    if arq and arq.filename:
        mime = arq.mimetype or "image/png"
        if mime not in TIPOS:
            raise ValueError("Envie uma imagem PNG, JPG, WEBP ou GIF.")
        return arq.read(), mime, pergunta
    with open(EXEMPLO, "rb") as f:
        return f.read(), "image/png", pergunta


@app.route("/")
def index():
    return render_template("index.html", llm=bool(os.environ.get("ANTHROPIC_API_KEY")))


@app.route("/api/classico", methods=["POST"])
def api_classico():
    try:
        dados, mime, pergunta = _ler_entrada()
        return jsonify(classical.analisar(dados, mime, pergunta))
    except Exception as e:
        return jsonify({"erro": str(e)}), 400


@app.route("/api/quantico", methods=["POST"])
def api_quantico():
    try:
        dados, _, pergunta = _ler_entrada()
        carac = classical.extrair_caracteristicas(classical.carregar_imagem(dados))
        return jsonify(quantum.analisar(carac, pergunta))
    except Exception as e:
        return jsonify({"erro": str(e)}), 400


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
