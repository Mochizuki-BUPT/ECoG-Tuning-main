# ECoG-Tuning

Code for the ACL 2026 paper:

**Temporal Precision Matters: Brain-Tuning Speech Language Models with Millisecond-Resolution Neural Signals**

## Abstract

Brain-tuning enhances brain alignment and downstream performance by fine-tuning speech language models with neural recordings. However, previous work relies primarily on fMRI, whose temporal resolution integrates neural activity over seconds, blending distinct processing stages into a single supervision signal and precluding temporally targeted training. We introduce ECoG-tuning, which leverages electrocorticography's millisecond precision to train speech language models. We design temporally targeted windows—a speech window capturing acoustic-phonetic encoding and a language window capturing higher-order linguistic processing—grounded in neuroscientific findings about temporal encoding hierarchies. Evaluating three models on the Podcast ECoG dataset, we find that ECoG-tuning significantly improves brain alignment over pretrained and distillation baselines. Notably, full spatiotemporal dynamics yield 7–17% higher alignment than time-averaged supervision across models, and language-window tuning produces larger gains in higher-order language regions, indicating that temporal precision provides additional training value. Moreover, ECoG-tuned models consistently improve or maintain downstream performance. Overall, our work provides initial evidence that electrophysiology is a viable brain-tuning modality, demonstrating how neuroscientific insights into processing hierarchies can inform principled model training strategies.

## Setup

```bash
pip install -r requirements.txt
```

## Data

We use the [Podcast ECoG dataset](https://openneuro.org/datasets/ds005574) (Zada et al., 2025). After downloading, preprocess into the `preprocessed/` directory. See `preprocessed/audio/README.txt` and `preprocessed/ecog/README.txt` for the expected data format.

## Usage

```bash
python src/ecog_trainer.py \
    --model_name openai/whisper-small \
    --subject 3 --window lang \
    --data_dir /path/to/preprocessed
```

`--window` accepts `lang` or `speech`. Supported models: `openai/whisper-small`, `facebook/hubert-base-ls960`, `facebook/wav2vec2-base` (or local paths). Additional training arguments are available in `src/ecog_trainer.py`.

## Citation

```bibtex
@inproceedings{zhang2026temporal,
  title = {Temporal Precision Matters: Brain-Tuning Speech Language Models with Millisecond-Resolution Neural Signals},
  author = {Zhang, Zhejun and Zhou, Wenqing and Xu, Haozhe and Zhang, Lin and Li, Lei},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year = {2026}
}
```

## References

Moussa, O., Klakow, D., & Toneva, M. (2025). Improving semantic understanding in speech language models via brain-tuning. In *The Thirteenth International Conference on Learning Representations*. https://openreview.net/forum?id=KL8Sm4xRn7

Goldstein, A., Wang, H., Niekerken, L., Schain, M., Zada, Z., Aubrey, B., Sheffer, T., Nastase, S. A., Gazula, H., Singh, A., Rao, A., Choe, G., Kim, C., Doyle, W., Friedman, D., Devore, S., Dugan, P., Hassidim, A., Brenner, M., ... Hasson, U. (2025). A unified acoustic-to-speech-to-language embedding space captures the neural basis of natural language processing in everyday conversations. *Nature Human Behaviour*, *9*(5), 1041–1055. https://doi.org/10.1038/s41562-025-02105-9

Zada, Z., Nastase, S. A., Aubrey, B., Jalon, I., Michelmann, S., Wang, H., Hasenfratz, L., Doyle, W., Friedman, D., Dugan, P., Melloni, L., Devore, S., Flinker, A., Devinsky, O., Goldstein, A., & Hasson, U. (2025). The "Podcast" ECoG dataset for modeling neural activity during natural language comprehension. *Scientific Data*, *12*(1), 1135. https://doi.org/10.1038/s41597-025-05462-2

## License

This project is licensed under the [MIT License](LICENSE).
