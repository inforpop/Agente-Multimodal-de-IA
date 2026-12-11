# 👁️ Agente Multimodal de IA — Computação Clássica e Quântica

📞 **Meus Contatos:** [www.inforpop.com](https://www.inforpop.com)
📱 **WhatsApp:** [55 21 99961-8643](https://wa.me/5521999618643)
✉️ **Email:** inforpop@hotmail.com
🔗 **LinkedIn:** [Pedro Paulo Ribeiro](https://www.linkedin.com/in/pedro-paulo-ribeiro-pcd-1451498/) (https://www.linkedin.com/in/pedro-paulo-ribeiro-pcd-1451498/)

![Qualidade, Agilidade e Simplicidade](static/img/banner.png)

Projeto prático: um agente de IA **multimodal** (imagem + texto) em Python, com um dashboard Flask de duas abas.

| Aba | O que o agente faz |
|---|---|
| 🖥️ **Computação Clássica** | Extrai brilho, contraste, saturação, bordas (Sobel), cores dominantes e histograma com NumPy/Pillow; raciocina por regras e, se houver `ANTHROPIC_API_KEY`, responde à pergunta com um modelo de visão (Claude). |
| ⚛️ **Computação Quântica** | Codifica 4 características da imagem em 4 qubits (RY), emaranha com CNOT, aplica camada RZ/RY e classifica por **kernel quântico** (fidelidade \|⟨ψ\|φ⟩\|²) contra protótipos. Mostra o circuito e 1024 medições. Simulador de vetor de estado em NumPy, sem Qiskit. |

Sem enviar arquivo, o agente analisa o próprio banner do projeto.

## Estrutura

```
agente-multimodal-ia/
├── app.py               # Flask: rotas /, /api/classico, /api/quantico, /health
├── agent/
│   ├── classical.py     # visão computacional + LLM de visão (opcional)
│   └── quantum.py       # simulador de 4 qubits + kernel quântico
├── templates/index.html # dashboard com as duas abas e o cabeçalho de contatos
├── static/img/banner.png
├── tests/test_app.py
├── requirements.txt  Procfile  .python-version
```

## Rodar localmente

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python app.py                  # http://localhost:5000
pytest -q                      # testes
```

Opcional (respostas em linguagem natural):
```bash
set ANTHROPIC_API_KEY=sua_chave        # Windows
export ANTHROPIC_API_KEY=sua_chave     # Linux/Mac
```

## Implantação no Heroku

```bash
heroku login
git init && git add . && git commit -m "Agente multimodal clássico e quântico"
heroku create agente-multimodal-inforpop
heroku config:set ANTHROPIC_API_KEY=sua_chave      # opcional
git push heroku main                                # ou: git push heroku master
heroku open
```

- `Procfile` → `web: gunicorn app:app --workers 2 --timeout 120`
- `.python-version` → Python 3.12
- Variável opcional `ANTHROPIC_MODEL` (padrão `claude-sonnet-5-5`).

## API

```bash
curl -F "imagem=@foto.jpg" -F "pergunta=O que há nesta imagem?" https://SEU-APP.herokuapp.com/api/classico
curl -F "imagem=@foto.jpg" https://SEU-APP.herokuapp.com/api/quantico
```

---
© Pedro Paulo Ribeiro · Qualidade · Agilidade · Simplicidade
