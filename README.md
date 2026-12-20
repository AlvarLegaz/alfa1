# Alfa 1 (0.5B)

Código de entrenamiento de **Alfa 1**, un modelo de lenguaje de 0,5B parámetros en español e inglés, desarrollado por **Minaya Research** (antes Minaya AI).

**Informe técnico:** [arXiv:2612.14880](https://arxiv.org/abs/2612.14880) (también en [Zenodo](https://doi.org/10.5281/zenodo.24859023)).

Los pesos están publicados en Hugging Face (Apache 2.0, safetensors y GGUF):

- Base: [alvar-legaz/Alfa-1-0.5B](https://huggingface.co/alvar-legaz/Alfa-1-0.5B)
- Instruct: [alvar-legaz/Alfa-1-0.5B-Instruct](https://huggingface.co/alvar-legaz/Alfa-1-0.5B-Instruct)

## Contenido

| Ruta | Qué es |
|---|---|
| `alfa1/` | Modelo, tokenizer BPE y configuraciones (pretrain, annealing, SFT, LoRA, DPO, GRPO) |
| `train_pretrain_v2.py`, `train_annealing.py`, `train_sft_bpe.py` | Entrenamiento: preentreno, annealing y SFT |
| `adaptador_hf.py`, `exportar_release_hf.py`, `exportar_gguf.py` | Conversión a Hugging Face (Llama) y a GGUF |
| `chat_*.py`, `chat_web_static/` | Chat por consola y web local |
| `benchmark_*.py`, `generar_juez_*.py` | Evaluación (BCC-ES, benchmarks estándar, juez LLM) |
| `datos/prompts_*.json` | Prompts de control |

## Notas

- Las rutas de datos y checkpoints de `alfa1/config_*.py` son las de la máquina de entrenamiento original. Ajústalas a tu entorno.
- No se incluyen los datos de entrenamiento, los checkpoints ni el banco BCC-ES (`datos/bcc_es_*.json`), que necesita `benchmark_bcc_es.py`.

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
