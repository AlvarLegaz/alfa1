# Alfa 1 (0.5B)

Código de entrenamiento de **Alfa 1**, un modelo de lenguaje de 0,5B parámetros en español e inglés, desarrollado por **Minaya Research** (antes Minaya AI).

**Informe técnico:** [arXiv:2612.14880](https://arxiv.org/abs/2612.14880) (también en [Zenodo](https://doi.org/10.5281/zenodo.24859023)).

Los pesos están publicados en Hugging Face (Apache 2.0, safetensors y GGUF):

- Base: [alvar-legaz/Alfa-1-0.5B](https://huggingface.co/alvar-legaz/Alfa-1-0.5B)
- Instruct: [alvar-legaz/Alfa-1-0.5B-Instruct](https://huggingface.co/alvar-legaz/Alfa-1-0.5B-Instruct)

**Sigue las novedades de Minaya Research:** [LinkedIn](https://www.linkedin.com/company/minaya-research/) · [X (@MinayaResearch)](https://x.com/MinayaResearch)

## Cómo se entrenó, paso a paso

Cada paso es un script de la raíz del repositorio; su configuración está en `alfa1/config_*.py`. El informe técnico explica el porqué de cada decisión.

| Paso | Script | Configuración | Qué hace |
|---|---|---|---|
| 1. Preentreno | `train_pretrain_v2.py` | `config_pretrain.py` | Fase estable del calendario WSD sobre el corpus ya tokenizado (`train.bin` / `val.bin`) |
| 2. Annealing | `train_annealing.py` | `config_annealing.py` | Fase final de decaimiento con datos de más calidad (conocimiento, razonamiento y código). Da el modelo **Base** |
| 3. Ajuste a instrucciones | `train_sft_bpe.py` | `config_sft.py` | SFT completo sobre conversaciones `<USER>…<ASSISTANT>…<FIN>`. Da el modelo **Instruct** |
| 4. Exportar | `exportar_release_hf.py`, `exportar_gguf.py` | — | Convierte los checkpoints a Hugging Face (arquitectura Llama) y a GGUF para llama.cpp |
| 5. Evaluar | `benchmark_bcc_es.py`, `benchmark_estandar_ingles.py` | — | Banco propio en español (BCC-ES) y batería estándar en inglés (HellaSwag, PIQA, ARC…) |
| | `generar_juez_es_en.py`, `generar_juez_codigo.py` | `datos/prompts_*.json` | Genera las respuestas que valora un juez LLM |
| | `adaptador_hf.py` | — | Permite pasar modelos de Hugging Face (p. ej. Qwen2.5-0.5B) por los mismos bancos, para comparar |
| 6. Conversar | `chat_sft_console.py`, `chat_web_app.py` + `chat_web_static/` | `config_chat.py` | Chat en consola o en una web local, directamente en PyTorch |

El paquete `alfa1/` contiene el modelo (`model.py`), el tokenizador BPE propio (`tokenizer_bpe.py`) y las configuraciones.

Para **usar** el modelo no hace falta nada de esto: descarga los pesos de Hugging Face y úsalos con `transformers` o `llama.cpp`.

## Notas

- Las rutas de datos y checkpoints de `alfa1/config_*.py` son las de la máquina de entrenamiento original. Ajústalas a tu entorno.
- No se incluye la preparación y tokenización del corpus (el paso previo al 1), ni los datos de entrenamiento, los checkpoints ni el banco BCC-ES (`datos/bcc_es_*.json`), que necesita `benchmark_bcc_es.py`.

## Cómo citar

Si usas Alfa 1, cita el informe técnico:

```bibtex
@techreport{legazaparicio2026alfa1,
  title       = {Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model. Design Principles, Training on a Consumer GPU, and Evaluation},
  author      = {Legaz-Aparicio, Álvar-Ginés},
  institution = {Minaya Research},
  year        = {2026},
  eprint      = {2612.14880},
  archivePrefix = {arXiv},
  doi         = {10.5281/zenodo.24859023},
  url         = {https://arxiv.org/abs/2612.14880}
}
```

## Licencia

Apache 2.0 (ver `LICENSE`).
