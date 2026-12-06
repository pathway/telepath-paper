# Telepath: offline reinforcement learning from decision logs, 2019 to 2021

Robin Ranjit Singh Chauhan, Pathway Intelligence Inc.

> **Authorship.** Robin Ranjit Singh Chauhan designed and wrote Telepath and all of its code himself, by hand, in 2019 to 2021. No AI wrote any of the system or its code.  
> Only this write-up was written by Claude (an AI assistant), in 2026, from the author's code, notebooks, design notes and development history across all repositories and branches, and checked against them.

Public code: [github.com/pathway/telepath-core](https://github.com/pathway/telepath-core) (MIT), [stable-baselines3-telepath](https://github.com/pathway/stable-baselines3-telepath) and [fqf-iqn-qrdqn.pytorch](https://github.com/pathway/fqf-iqn-qrdqn.pytorch). Most of the development history, the distributional and batch-constrained agents and the experiments are in the author's private repositories, named in the text.

## Abstract

Telepath is an offline reinforcement learning system, built by one author over two years, that learns decision policies from logs of past decisions. Its research line moved from staged DQN experiments, which exposed the limits of online agents on fixed data, to a batch DQN trained only on logged transitions, with a penalty that controls Q-value divergence; to high-performance replay buffers for logged data larger than memory; to ensembles of offline agents, which on LunarLander outperformed every individual member; to a study of batch-constrained Q-learning (BCQ) [5, 12]; to offline distributional agents (QR-DQN [3]) with risk-sensitive decision rules; and to the design of a batch-constrained distributional agent that combines a quantile head with a BCQ-style imitation head. A learned dynamics model (world model) was built as a step toward training and evaluating agents without the real process. Around these agents the author built a complete system: versioned specification files that define every run, a domain-specific language (DSL) for data preparation, applied identically at training and prediction time, an engine interface over several agent families, prediction with Q-values, explanation of policies and of differences between agents by surrogate decision trees, parallel training with unique agent identities, run logs, a controller for AWS Batch, local Docker and shell, a system-check container, continuous integration, documentation, and versioned releases up to 0.8.1.15. Design notes extend the system toward directed exploration, fairness across user segments, planning, causal uplift and the automation of experiments.

## 1 Contributions

| Area | Contribution | Source |
|---|---|---|
| Offline agents | BatchDQN: DQN trained only from logged transitions, with a Q-magnitude penalty against divergence (2020) | `telepath-baselines`, `stable-baselines3-telepath(-dirty)` |
| Ensembles | Ensembles of offline agents, combined by mean, median, maximum or minimum of Q-values; measured gains on LunarLander | `ensemble_agent.py`, `notebooks/ensemble_analysis_01.ipynb` |
| Batch-constrained learning | Study of discrete and continuous BCQ (2020); design of a batch-constrained QR-DQN with an imitation head (2021) | `telepath-bcq`; `stable-baselines3-contrib-telepath`, branch `bc_qrdqn` |
| Distributional agents | Offline QR-DQN in PyTorch, with double Q-learning; Batch QR-DQN on Stable-Baselines3; risk-sensitive decision rules by quantile | `fqf-iqn-qrdqn.pytorch`; `stable-baselines3-contrib-telepath`; `telepath-core-dirty`, branch `qrdqn` |
| Learned models | A learned dynamics model (world model) ("deepgym") for training and evaluating agents offline | `telepath-core-dirty`, branches `deepgym_exp1` to `exp3` |
| Data | High-performance replay buffers for data larger than memory: raw in-memory sampling, chunked CSV, memory-mapped columnar storage with windowed sampling; benchmarks of formats, window and batch sizes | `ext_replay.py`, `chunk_sampler.py`, `workbench/` |
| System | Specs, data-preparation DSL, engines, prediction, explanation, parallel runs, run logs, controller, deployment, releases | `telepath-core` |

## 2 Problem

Many organisations hold logs of decisions they made, such as which message, offer or intervention a person received, and what happened next. Telepath answers the question *given what we did before and what resulted, which action should we take next?* (`README.md`). This is offline, or batch, reinforcement learning [4, 7]: a policy must be learned from a fixed data set collected by another policy, without trying new actions. When an action's effect is limited to the next step, the problem is a contextual bandit [8]; Telepath covers this case by setting the discount to zero. Offline learning has two central difficulties: a value function trained on fixed data overestimates actions the data does not support (extrapolation error [5]), and a deployed policy must be explainable to the people who operate the process [9]. Telepath's work addresses both.

## 3 The research line

### 3.1 Groundwork (2019)

The first Telepath code (`telepath-legacy-01`, April 2019) is a training coordinator for running many agents on many environments: one agent across environment families (classic control, Box2D, MuJoCo, PyBullet), one environment across agents (PPO, SAC, DDPG, TRPO, Dopamine's DQN, Rainbow and IQN [24]), with training "regimes" of increasing size, parallel vectorised environments and save, load and TensorBoard wrappers. Its stated aim was to learn which agent suits which environment. Environment registrations include the Industrial Benchmark and the "wet chicken" problem, both standard testbeds for batch RL. A wiki page from January 2020 surveys frameworks with offline-capable and distributional agents (TF-Agents, rlpyt, ReAgent, QR-DQN implementations). The author also evaluated Facebook's ReAgent / Horizon platform [10].

### 3.2 From staged DQN to BatchDQN (2020)

To learn from stored experience, the author first trained DQN [1] agents in stages on CartPole and Acrobot, evaluating after each stage (`telepath-baselines`, `teleq_plain_dqn_01` to `04`). On CartPole-v1 (maximum return 500), 20 agents trained for 80,040 steps in four stages reached a mean of the per-agent median return of 385.8 after the first stage and 270.5 after the fourth, with 6 of 20 agents at the maximum: more training on the same kind of data made the policies worse, not better. The saved buffer length showed that plain DQN did not keep its replay buffer across training calls. Both observations motivated a learner that trains on a fixed, persistent buffer. The author's plan in the code reads: fill the buffer, save it, reset the policy, load the buffer, and learn with no exploration.

**BatchDQN** implements that plan. The first version (April 2020) extended Stable Baselines [11] so the replay buffer persists across calls. The author then ported it to Stable-Baselines3 [2] (May 2020), with a `learn_batch` method that performs gradient steps from the buffer with no environment interaction and exploration fixed at zero, and rebased it onto newer Stable-Baselines3 releases as they appeared (August 2020, January 2021). In October 2020 he added a penalty on the magnitude of the largest predicted Q-value in each minibatch, `1e-3 |max Q| + 1e-9 (max Q)^2`, to the Huber TD loss, to control the Q-value divergence typical of offline training (`batch_dqn.py:167-168, 229-234`). BatchDQN logs about twenty minibatch statistics, including Q-values and target Q-values per action, which makes divergence visible during training. A test environment, `BatchGym`, produces Q-value explosion when an action never appears in the data (`telepath_gym/batch_gym.py`).

### 3.3 High-performance replay buffers for large logged data sets

Offline RL on business logs needs a replay buffer that holds millions of logged transitions, possibly more than fit in memory, and still serves minibatches fast enough that sampling does not dominate training. Stable-Baselines3's replay buffer is an in-memory array built for online agents. Between May and October 2020 the author designed, measured and replaced it with a family of buffers that share one sampling interface (`ext_replay.py`, `chunk_sampler.py`).

**Shared interface.** Every buffer derives from one base class with a field map (observation, next-observation, action, reward, done, trajectory and step columns) and exposes `sample(batch_size)`, returning the same structure as Stable-Baselines3's replay samples. BatchDQN therefore trains from any buffer unchanged: the buffer is swapped in after the agent is built. Read and write buffer types are configured separately.

**Designs.**

| Buffer | Design | Optimises | Dates |
|---|---|---|---|
| In-memory, raw path | `copy_from` and `_get_samples_raw` added to the library buffer; returns arrays without tensor conversion or normalisation | sampling speed in memory | May 2020 |
| `PdFrameBuffer` | pandas frame, one cell per field | first file-backed buffer; row-wise inserts proved slow | Jun 2020 |
| `PdPlainBuffer` | pandas, one column per observation dimension; lazy inserts collected in a list and built into a frame once; chunked CSV reading with wrap-around; random or sequential sampling within a chunk; in-memory or file source | data larger than memory; fast bulk inserts | Aug to Oct 2020 |
| `VxBuffer` with `ChunkSampler` | vaex memory-mapped columnar frame; a sampler walks fixed windows of the file and draws a set number of minibatches per window; tensors built directly on the GPU; shuffling, normalisation and trajectory ordering | very large files; sampling cost independent of file size | Aug to Oct 2020 |

The lazy-insert change turned the transfer of a full replay into the buffer from row-by-row appends into one bulk build. The chunk size was raised from 10,000 to 100,000 rows for large CSVs, and sampling within a chunk was made random, with a limit on draws per chunk before the next read (September 2020). In October 2020 the buffer code was split into reader, lazy-reader and spec mixins.

**Measurements.** In memory, on CartPole with BatchDQN (`notebooks/replay_timer_01`): 10,000 inserts took 69.5 ms (the code notes 1 million inserts in about 6 s); 100,000 raw samples of 1,000 transitions took 4.8 s, against 9.5 s for 100,000 standard samples of 1,000 (1.3 s against 5.8 s for batches of 100). For file formats, on a 3.4-million-row replay (`workbench/compare_buffers.py`, notes in `ext_replay.py`): opening the file took about 26 s for CSV, 7 ms for HDF5 and 4 ms for Arrow, and drawing 500 samples at random across the file took about 6 s for CSV and HDF5 and 580 ms for Arrow; Parquet failed. Sampling inside a window of the file was fast in every format, and its cost depended on the window, not the batch (`workbench/compare_buffers_02.py`, milliseconds per 100 minibatches):

| Window (rows) | Batch 16 | Batch 64 | Batch 256 | Batch 2,048 |
|---|---|---|---|---|
| 10,000 | 236 | 244 | 245 | 241 |
| 100,000 | 359 | 381 | 346 | 358 |
| 1,000,000 | 2,224 | 2,205 | 2,407 | 2,294 |

This result is the basis of the windowed `ChunkSampler`: drawing many minibatches from a bounded window keeps the cost per minibatch roughly constant as the file grows. For tests at scale the author built synthetic replay generators producing 10^5, 10^6 and 10^7 rows (9.4 MB, 100 MB and 1.1 GB) and concatenated files beyond that; Dask and PyTables were also evaluated (`workbench/compare_dask_01.py`, `compare_pytables_01.py`). BatchDQN logs sampling time and iteration time per step, so buffer cost is visible during training.

**Related performance work.** One million predictions took 16 to 23 minutes on one GPU workstation; ensemble inference cost 0.3 ms for one member and 1.9 ms for ten on a CPU. Design notes plan deep-batch prediction and parallel prediction processes (`design/pred_faster.md`) and inputs at larger scale: very large CSVs, Parquet and multiple input files (`design/scale.md`). The documentation advises 16-bit floats and 32-bit integers in preparation to reduce memory.

### 3.4 Ensembles of offline agents

The author trained ensembles of BatchDQN agents, each on the same replay, and combined their Q-values by mean, median, maximum, minimum or standard deviation, with the best or worst action selected (`ensemble_agent.py`). On LunarLander, five offline members trained for 3,000 steps each on 30,000 logged transitions were evaluated for 10 episodes per run (`notebooks/ensemble_analysis_01.ipynb`):

| Policy | Mean return |
|---|---|
| Ensemble, mean Q, best action ("Telepath Composite Agent") | 95.1 |
| Ensemble, maximum Q | 40.0 |
| Ensemble, median Q | 22.8 |
| Best single member | 19.2 |
| Worst single member | -75.9 |
| Ensemble, minimum of mean Q (control) | -708.4 |

The mean-Q ensemble outperformed every single member in mean return and had the best 5th and 25th percentiles (-49.8 and 37.4). On CartPole, a ten-member ensemble's median-Q policy (186.0) exceeded the median member, though not the best member (242.3). Inference cost grew from 0.3 ms for one member to 1.9 ms for ten on a CPU. The ensemble work also computed each member's distance from the ensemble mean, to drop outlying members, and planned parallel ensemble inference with shared tensors; a contractor's benchmark measured 3.6 ms parallel against 15.4 ms sequential for ten deep members (`design/ensemble_multiproc.md`). These results anticipate the finding of Agarwal et al. that ensembles of Q-networks are strong offline learners [18]; ensembles were also proposed for exploration [25].

### 3.5 Batch-constrained Q-learning

In September and October 2020 the author studied BCQ [5, 12] in a fork of Fujimoto's code (`telepath-bcq`). For continuous BCQ he separated the generative model, rewrote its variational autoencoder to model states, and built a test for it. For discrete BCQ he added TensorBoard diagnostics for the imitation network, the Q-values and the thresholded action mask, added optional L1 and L2 Q-value penalties, and retargeted the agent from Atari to CartPole. The author thanks Scott Fujimoto for advice during this period (see Acknowledgements).

### 3.6 Offline distributional agents

Distributional agents learn the distribution of return rather than its mean [3, 20, 13]. The author built them along two paths.

**Offline QR-DQN in PyTorch.** In a fork of an FQF / IQN / QR-DQN library he added an offline QR-DQN agent with double Q-learning [23] and an offline training loop over external buffers, run on a 10-million-row CartPole replay (`qrdqn_offline_agent.py`, `run_external.py`). He wrapped it as a Telepath engine and recorded a stability study in the engine code (`telepath_agent_qr.py`, branch `qrdqn`): with discount 0.95 and learning rate 1e-5, the log records a "massive overestimate in Qs"; with discount 0.9 and a target update every 2,000 steps the Q-values were "very stable"; with a target update every 500 steps and learning rate 1e-3, learning was stable with step increases every 10,000 steps. The study also found and fixed a bug that ignored the target-update interval.

**Batch QR-DQN on Stable-Baselines3.** In January 2021 he added `BatchQRDQN` to a fork of the Stable-Baselines3 contributions library, with `learn_batch`, exploration fixed at zero, Q-value and timing logs and a raw-prediction method that returns quantiles, and made it Telepath's engine ("batch_qrdqn working", 2021-01-22).

**Risk-sensitive decisions.** A design note (`design/qrdqn.md`) specifies decision rules over the learned quantiles: the standard rule (mean, best action); a "best worst case" rule that maximises the 5th percentile of return; "best best case" and exploration rules that use the 95th percentile; and exploration by the difference in Q or by the distance between return distributions (Kullback-Leibler or earth mover's).

### 3.7 Batch-constrained QR-DQN

In February 2021 the author began combining the two lines: a QR-DQN whose action choice is constrained to actions supported by the data, as in discrete BCQ [12]. The design (`stable-baselines3-contrib-telepath`, branch `bc_qrdqn`, `policies_bc.py`) gives the quantile network a shared torso with two heads: the quantile head, and an imitation head (`i_values`) that models the behaviour policy. In discrete BCQ, actions whose imitation probability is low relative to the most likely action are excluded from the maximisation; here the same filter would act on the quantile-based Q-values. The agent class, the two-head network design and a hook for a discount schedule are written; the imitation loss and the action filter were the next steps when the branch stopped. Combining distributional value estimates with a batch constraint unites the two remedies for offline learning that the literature had separated: distributional and ensemble estimates [18] and policy constraints [5, 16, 17].

### 3.8 A learned dynamics model (world model)

"Deepgym" learns a model of the logged process: a network that predicts the next observation, the reward and the end of an episode from an observation and an action (two layers of 1,024 units; mean-squared error for observation and reward, cross-entropy for episode end), wrapped as a gym environment whose episodes start from states sampled from the replay (branches `deepgym_exp1` to `exp3`). After a failed first attempt and a crash, the third iteration trained and ran ("deepgym lives", 2020-12-29); later work added start-state sampling and model storage. The design note sets two uses: training an agent on the model and comparing it with training on the real environment, and using the model to evaluate a policy before deployment, a form of model-based off-policy evaluation; and it proposes structured and stochastic models (predicting intermediate events, VAEs, sum-product networks) and multi-step losses.

## 4 The system

```
 raw log (CSV)                         spec files (YAML, versioned)
      |                                         |
      v                                         v
  prep: script of pandas operations  -->  replay (CSV / columnar, chunked)
      |                                         |
      v                                         v
  train: engine by family/species (BatchDQN, QR-DQN, ...), procx for parallel runs
      |                                         |
      v                                         v
  agent files (unique IDs), run logs  -->  predict: actions, Q-values, histograms
                                               |
                                               v
                          explain / compare: decision trees over observations
```

**Specifications.** Every run is defined by YAML files: settings (project, evaluation, log location), algorithm (agent family and species, learning rate, batch size, training steps, target-update interval, discount), replay format (observation, next-observation, action, reward, done, trajectory and step columns) and preparation. Each carries a format version. In the documentation's words, archiving the specs "allows you to track the evolution of your agent in a repeatable way".

**Data-preparation DSL.** A domain-specific language of one-line operations (sort, fill, type casts, log transforms, standardise, rename, select, shift, roll, query, eval) turns raw logs into replay data; operations tagged `all` run identically on training and prediction data. A later branch added rolling windows and cumulative sums, forward and backward, grouped by trajectory (`fast_prep`).

**Engines.** In December 2020 the agent code became an abstract agent class with one implementation per engine, selected by family and species (`sbl3 / dqn`, `distrib / qr`), each with offline and online modes (`telepath_agent_select.py`).

**Prediction and explanation.** `predict` writes actions and, on request, Q-values, Q-value differences and their summaries for one or several agents. `explain` fits surrogate decision trees of increasing depth to a policy's output, an interpretable approximation of the policy, and prints them as rules; `explain_diff` explains the difference between two agents in the same way. Design notes extend this to single-decision explanations, Shapley values, manually approved trees, and policy explanation by clustering and by ablating inputs.

**Parallel runs and records.** An `AGENTID` placeholder gives every agent a unique identifier, and `procx` runs many training commands in parallel, for ensembles, seed studies and hyperparameter search. Every command writes a JSON run log, locally or to S3.

**Deployment.** Telepath ships as a Docker image for NVIDIA GPUs; every file may be a local path or an S3 URL. A controller launches, lists, monitors, logs and stops jobs on AWS Batch, local Docker or the shell, behind one platform interface (`aws/telepath_ctl.py`, branch `controller`). A system-check container verifies GPU, registry and S3 access. Airflow ran continuous integration every hour and release builds every eight hours. One million predictions took 16 to 23 minutes on one GPU workstation.

**Releases and tests.** Versions 0.8.1.5 to 0.8.1.15 added, in turn, the command-line API, the preparation command with continuous integration and versioned S3 releases, an integration-script generator, the data-preparation DSL and replay statistics, Q-value summaries, explanation and comparison, and environment evaluation (`docs/telepath_docs/docs/change.md`). An end-to-end pipeline (generate replay, prepare, train, prepare for prediction, predict, explain, evaluate for 100 episodes) runs on CartPole, LunarLander and synthetic environments, and performance tests check agent scores on each.

## 5 Design work

The design notes (`design/` across branches) record a broader programme:

- **Directed exploration** for deployed policies, with uncertainty from Q-ensemble agreement or a BCQ-style imitation head; noise calibrated so that at most a set share of actions changes, or so that aggregate or per-trajectory Q-value changes by at most a set ratio; and logging of which policy arm made each decision.
- **Segments and fairness:** segments declared in a spec, policy evaluation and comparison per segment, training per segment, and outcome and adverse-outcome measures per segment.
- **Event and auxiliary heads** that predict events and rewards, for debugging and for epistemic uncertainty.
- **Planning** over a learned model with search (A*, breadth-first, random), returning multi-step plans.
- **Causal uplift** estimation; learning the best and the worst policy together (dual Q); several discounts at once.
- **"Second-order RL":** experiment runs treated as actions and their results as rewards, with the experimental setting as a first-class object, toward automated tuning, population-based training and environment design.
- **Scale and serving:** large and multi-file inputs, Parquet, real-time prediction, deep-batch prediction.

## 6 Development history

| Period | Work | Repository |
|---|---|---|
| Apr 2019 | Training coordinator across agents and environments | `telepath-legacy-01` (private) |
| Jan 2020 | Framework survey; ReAgent evaluation | wiki; `ReAgent-telepath` |
| Apr 2020 | Staged DQN experiments; BatchDQN on Stable Baselines | `telepath-baselines` |
| May to Aug 2020 | BatchDQN on Stable-Baselines3; external replay buffers; ensembles; first application with AWS Batch | `stable-baselines3-telepath-dirty` |
| Sep to Oct 2020 | BCQ study; Telepath product code begins; Q-magnitude penalty | `telepath-bcq`; `telepath-core-dirty` |
| Oct to Dec 2020 | Packaging, documentation, releases 0.8.1.5 to 0.8.1.15 | `telepath-core-dirty` |
| Dec 2020 | Engines, offline QR-DQN, ensembles, learned model, design branches | `telepath-core-dirty` |
| Jan 2021 | Controller; Batch QR-DQN as engine | `telepath-core-dirty`; `stable-baselines3-contrib-telepath` |
| Feb 2021 | Batch-constrained QR-DQN design | `stable-baselines3-contrib-telepath`, branch `bc_qrdqn` |

## 7 Related work

**Batch and offline RL.** Neural fitted Q iteration [14], tree-based fitted Q iteration [15] and batch RL in general [7]; in deep offline RL, extrapolation error and policy constraints (BCQ [5] and discrete BCQ [12], BEAR [16], behaviour regularisation [17], conservative Q-learning [6]); strong offline results from ensembles and distributional agents [18]; a survey [4] and benchmarks [19]. **Distributional RL:** QR-DQN [3], IQN [20], FQF [13]. **Off-policy evaluation:** importance sampling and doubly robust estimators [21] and fitted Q evaluation [22]. **Applied platforms:** Horizon / ReAgent [10] and the challenges of real-world RL [9].

## 8 Status and limits

- The public `telepath-core` is release 0.8.1.15 with the BatchDQN engine. The QR-DQN engines, the engine interface, the ensemble, controller and design branches are in the private development repositories.
- The batch-constrained QR-DQN is at the design stage: its network design is written; its training objective and action filter are not.
- Policy value on logged data is not yet estimated before deployment; the learned dynamics model was built toward this, and agents are evaluated by roll-outs in test environments.
- Ensemble results come from 10 episodes per run, without confidence intervals.
- The pinned dependencies date from 2020 and 2021.

## 9 Discussion

Telepath's research line parallels the development of offline RL in 2019 to 2021: from the failure of online agents on fixed data, to batch learners with divergence control, to ensembles and distributional value estimates, to batch constraints, and to their combination. Its measured ensemble result on LunarLander and its stability study of offline QR-DQN are evidence for the value of the first two steps on small control tasks. Equally, Telepath shows that most of the cost of offline RL on business logs lies outside the learning algorithm: in preparing data identically for training and prediction with one DSL, in defining every run by archivable files, in training many agents without collisions, in explaining policies to operators, and in deploying to GPU machines with remote storage.

## Acknowledgements

The author thanks Scott Fujimoto for advice. Any mistakes are the author's and not Fujimoto's. The author also thanks the contractors who contributed the fast rolling-window preparation and the parallel ensemble benchmark.

## References

[1] Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. Nature 518. https://doi.org/10.1038/nature14236

[2] Raffin, A. et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. JMLR 22. https://jmlr.org/papers/v22/20-1364.html

[3] Dabney, W., Rowland, M., Bellemare, M. G. and Munos, R. (2017). Distributional Reinforcement Learning with Quantile Regression. https://arxiv.org/abs/1710.10044

[4] Levine, S., Kumar, A., Tucker, G. and Fu, J. (2020). Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems. https://arxiv.org/abs/2005.01643

[5] Fujimoto, S., Meger, D. and Precup, D. (2018). Off-Policy Deep Reinforcement Learning without Exploration. https://arxiv.org/abs/1812.02900

[6] Kumar, A., Zhou, A., Tucker, G. and Levine, S. (2020). Conservative Q-Learning for Offline Reinforcement Learning. https://arxiv.org/abs/2006.04779

[7] Lange, S., Gabel, T. and Riedmiller, M. (2012). Batch Reinforcement Learning. In Reinforcement Learning: State-of-the-Art, Springer. https://doi.org/10.1007/978-3-642-27645-3_2

[8] Li, L., Chu, W., Langford, J. and Schapire, R. E. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. https://arxiv.org/abs/1003.0146

[9] Dulac-Arnold, G., Mankowitz, D. and Hester, T. (2019). Challenges of Real-World Reinforcement Learning. https://arxiv.org/abs/1904.12901

[10] Gauci, J. et al. (2018). Horizon: Facebook's Open Source Applied Reinforcement Learning Platform. https://arxiv.org/abs/1811.00260

[11] Hill, A. et al. (2018). Stable Baselines. https://github.com/hill-a/stable-baselines

[12] Fujimoto, S. et al. (2019). Benchmarking Batch Deep Reinforcement Learning Algorithms. https://arxiv.org/abs/1910.01708

[13] Yang, D. et al. (2019). Fully Parameterized Quantile Function for Distributional Reinforcement Learning. https://arxiv.org/abs/1911.02140

[14] Riedmiller, M. (2005). Neural Fitted Q Iteration: First Experiences with a Data Efficient Neural Reinforcement Learning Method. ECML 2005. https://doi.org/10.1007/11564096_32

[15] Ernst, D., Geurts, P. and Wehenkel, L. (2005). Tree-Based Batch Mode Reinforcement Learning. JMLR 6. https://www.jmlr.org/papers/v6/ernst05a.html

[16] Kumar, A., Fu, J., Tucker, G. and Levine, S. (2019). Stabilizing Off-Policy Q-Learning via Bootstrapping Error Reduction. https://arxiv.org/abs/1906.00949

[17] Wu, Y., Tucker, G. and Nachum, O. (2019). Behavior Regularized Offline Reinforcement Learning. https://arxiv.org/abs/1911.11361

[18] Agarwal, R., Schuurmans, D. and Norouzi, M. (2019). An Optimistic Perspective on Offline Reinforcement Learning. https://arxiv.org/abs/1907.04543

[19] Fu, J. et al. (2020). D4RL: Datasets for Deep Data-Driven Reinforcement Learning. https://arxiv.org/abs/2004.07219

[20] Dabney, W., Ostrovski, G., Silver, D. and Munos, R. (2018). Implicit Quantile Networks for Distributional Reinforcement Learning. https://arxiv.org/abs/1806.06923

[21] Thomas, P. S. and Brunskill, E. (2016). Data-Efficient Off-Policy Policy Evaluation for Reinforcement Learning. https://arxiv.org/abs/1604.00923

[22] Le, H. M., Voloshin, C. and Yue, Y. (2019). Batch Policy Learning under Constraints. https://arxiv.org/abs/1903.08738

[23] van Hasselt, H., Guez, A. and Silver, D. (2015). Deep Reinforcement Learning with Double Q-learning. https://arxiv.org/abs/1509.06461

[24] Castro, P. S. et al. (2018). Dopamine: A Research Framework for Deep Reinforcement Learning. https://arxiv.org/abs/1812.06110

[25] Osband, I., Blundell, C., Pritzel, A. and Van Roy, B. (2016). Deep Exploration via Bootstrapped DQN. https://arxiv.org/abs/1602.04621
