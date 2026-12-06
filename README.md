# Telepath: offline reinforcement learning from decision logs

A write-up of **Telepath**, a system for learning decision policies from logs of past decisions, built by Robin Ranjit Singh Chauhan in 2019 to 2021. It covers the research line (BatchDQN, offline ensembles, batch-constrained Q-learning, offline distributional agents, a batch-constrained QR-DQN design and a learned environment model) and the system built around it.

- **Paper (PDF):** [paper/telepath.pdf](paper/telepath.pdf)
- **Paper (Markdown, the source):** [paper/telepath.md](paper/telepath.md)
- **Bibliography:** [bibliography.md](bibliography.md), 25 related works grouped by theme, with a note on each
- **Code:** [telepath-core](https://github.com/pathway/telepath-core), [stable-baselines3-telepath](https://github.com/pathway/stable-baselines3-telepath), [fqf-iqn-qrdqn.pytorch](https://github.com/pathway/fqf-iqn-qrdqn.pytorch)

> **Authorship.** Robin Ranjit Singh Chauhan designed and wrote Telepath and all of its code himself, by hand, in 2019 to 2021. No AI wrote any of the system or its code.  
> Only the write-up and the bibliography in this repository were written by Claude (an AI assistant), in 2026, from the author's code, notebooks, design notes and development history, and checked against them.

## Acknowledgements

The author thanks Scott Fujimoto for advice. Any mistakes are the author's and not Fujimoto's.

## Build

`paper/telepath.md` is the only source of the text. `paper/build_pdf.sh` regenerates `bibliography.md` and builds the PDF (needs pandoc and xelatex).

## License

The write-up, the PDF and the bibliography are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (full text in [LICENSE](LICENSE)). Attribution: Robin Ranjit Singh Chauhan, "Telepath: offline reinforcement learning from decision logs", https://github.com/pathway/telepath-paper. The Telepath code keeps its own MIT license.
