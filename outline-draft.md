# ENTC 689 · Revised outline (draft, with your decisions)

Content flow only: no weeks, exams or timing. Step 1 is applied on branch `restructure` (see Progress at the end).

How the overlaps were judged: from the unit titles of every written section, plus spot checks of the text where a move depends on it (for example, ridge picks λ by cross-validation, so cross-validation has to come first). Items marked *candidate* need a closer read before anything is cut.

How to read the tags:
- **same**: the section stays as it is (its number may change)
- **moved**: a whole section comes from somewhere else
- **merged**: two sections become one
- **trimmed**: units that repeat another section are cut, and the section links to the main version
- **receives**: units come in from another section
- *(unwritten)*: not written yet, so changing it costs nothing

16 chapters become 14.

## Your decisions (Dec 1, 2026)
1. **Long chapters:** Chapter 4 stays one chapter (13 sections). The training chapter is split: regularizing networks and double descent become Chapter 8, "Generalization in deep networks".
2. **APIs section (1.8):** revised the same day: each provider's own API comes first (OpenAI, Claude, Gemini, Grok), and OpenRouter is one option for reaching many providers with one key.
3. **Applications:** moves to the closing chapter (14.1).
4. **Project scoping:** moves to the end of Chapter 3 (3.6), next to the pipeline and data sections.
5. **Agent-building sites (1.9):** I shortlist the current leading sites, check each is live, and show you the list before writing.
6. **APIs into Chapter 1** (your earlier request), plus OpenRouter, agent-building sites, Codex inside Claude Code and the advisor tool.

---

## Introduction

### Chapter 1 · Foundations of AI, ML, generative AI and tools
| New | Section | Was | Change |
|---|---|---|---|
| 1.1 | AI, machine learning, deep learning and generative AI | 1.1 | **trimmed**: its "three kinds of machine learning" units go to 3.2. Keeps the nested picture, rules vs. learning, the estimator map (it spans supervised and unsupervised, so it works as an overview), and discriminative vs. generative. |
| 1.2 | A short history of AI | 1.2 | **trimmed**: drops "The perceptron in Python" and its exercise (6.1 owns them); keeps the history |
| 1.3 | Generative AI and large language models today | 1.3 | **trimmed**: hallucination moves to 1.4; still a preview of Chapter 10 (tokens, pretraining, temperature) |
| 1.4 | Responsible AI: bias, fairness, privacy and security | 1.4 | **receives** 1.3's "Strengths, limits and hallucination" and "Two famous errors" |
| 1.5 | Prompt engineering | 1.5 | same |
| 1.6 | Tools: Python, Hugging Face and where to run code | 1.6 | **trimmed**: its agents units ("How an agent works", "What agents add", "Kinds of agents", "Agent system designs", "Building agents and workflows") move to 1.9. Its "Coding assistants" unit becomes a one-slide pointer to 1.10. 1.6 keeps the libraries, notebooks, GPUs and Hugging Face. |
| 1.7 | Comparing models: leaderboards and benchmarks | 1.7 | same; it now leads straight into 1.8, since picking a model and calling it go together |
| 1.8 | Building with AI models: APIs, OpenRouter, costs and safety | 14.3 | **moved** *(unwritten)*: gives students the tools for their projects from the start. **OpenRouter first**: one API and one key for many providers' models, comparing models and prices side by side, switching a model by changing one string. Then one direct provider API for comparison. Then tokens and cost, rate limits, structured output, and safety (links to 1.4). The code is a read-only listing because the in-browser Python has no internet access. |
| 1.9 | Building AI agents: platforms and frameworks | new | **new**, **receives** 1.6's agents units. A tour of the best agent-building sites, grouped by how much code they need: no-code workflow builders, visual agent builders from the model providers and cloud companies, and code frameworks. Each has a logo, a link and one line on when to use it, plus a "which platform for which project" chooser. The site list is shortlisted, checked and shown to you before writing. |
| 1.10 | Vibe coding: building software with AI agents | 1.8 | The main home of coding assistants and coding agents. **Receives** two new topics: (a) **Codex inside Claude Code**: OpenAI's Codex plugin, used to hand a task to Codex or get an independent second review from inside Claude Code; (b) **the advisor tool in Claude Code**: a stronger model that reviews the session before major steps and before finishing. A worked example: one task, with the advisor's review and Codex's second opinion compared. Both descriptions are written from the official public docs. **Trimmed**: its "loop inside a coding agent" unit links to the general agent loop in 1.9 instead of repeating it. |
| — | Generative AI at work: applications across domains | 1.9 | **moved** to 14.1 |

Order within the chapter: concepts (1.1 to 1.4), then a toolkit students can use on their projects right away. The toolkit builds up in steps:
1. Talk to a model (prompting).
2. Find models and run code (tools).
3. Choose a model (leaderboards).
4. Call it from your own code (APIs and OpenRouter).
5. Assemble agents (platforms).
6. Let agents write your software (vibe coding).

### Chapter 2 · Linear algebra and probability refreshers (self-paced)
Same: 2.1 to 2.5. Section 2.5 becomes the main home of likelihood, cross-entropy and the idea that common losses are maximum likelihood; 4.3 and 6.4 link to it.

---

## Machine learning

### Chapter 3 · Machine learning fundamentals
| New | Section | Was | Change |
|---|---|---|---|
| 3.1 | What is machine learning? | 3.1 | same |
| 3.2 | Supervised, unsupervised and reinforcement learning | 3.2 | **receives** 1.1's "three kinds" units. *Candidate* trim: one slide each for clustering, dimensionality reduction and anomaly detection, since Chapter 5 teaches them. |
| 3.3 | The machine learning pipeline | 3.3 | same |
| 3.4 | Data: features, labels and splits | 3.4 | same; the main home of data leakage |
| 3.5 | Training, validation, testing and generalization | 3.5 | same; the main home of the polynomial-degree sweep |
| 3.6 | From idea to a project you can finish | 15.1 | **moved** *(unwritten)*: project scoping right after the pipeline and data sections. It applies them to the student's own project: the question, the data you can actually get, a baseline, a split and a metric. |

### Chapter 4 · Supervised machine learning
| New | Section | Was | Change |
|---|---|---|---|
| 4.1 | Linear regression and least squares | 4.1 | same |
| 4.2 | Gradient descent | 4.2 | same. Momentum is one of its goals, with Python; it stays here as a first look, and 7.6 links back instead of re-deriving it. |
| 4.3 | Logistic regression | 4.3 | same; the main home of softmax with temperature |
| 4.4 | Evaluating classifiers | 4.4 | same |
| 4.5 | Cross-validation and model selection | 9.4 | **moved**: comes before the models that need it. k-NN's "choose k by cross-validation" and ridge's "choose λ by cross-validation" now point backward instead of forward. Its one mention of neural networks is an aside. |
| 4.6 | Regularization: ridge and lasso | 9.5 (first half) | **moved**: L2, L1, the diamond-and-circle and coefficient-path simulations, and "Ridge in NumPy, and choosing λ". Placed with the linear models, right after cross-validation, which it uses. SVM (4.10) already compares itself to ridge. |
| 4.7 | k-nearest neighbors | 4.5 | same |
| 4.8 | Decision trees | 4.6 | same |
| 4.9 | Random forests and gradient boosting | 4.7 | same |
| 4.10 | Support vector machines | 4.8 | same |
| 4.11 | Naive Bayes | 4.9 | same |
| 4.12 | The bias–variance tradeoff | 9.1 | **moved**: its capacity table names k-NN, decision trees and networks, so it fits after the models are known. Only the network row becomes a forward link. **Receives** 9.2's "What to do about each" and "Learning curves against training-set size". *Candidate*: 9.2's other units (underfitting, overfitting, its leakage unit) repeat 3.4 and 3.5. Its simulation also has a ridge-penalty slider, so read it before cutting. |
| 4.13 | Comparing models | 4.10 | same; ends the chapter |

The chapter has four blocks:
- linear models (4.1 to 4.3)
- measuring and controlling a model (4.4 to 4.6)
- other model families (4.7 to 4.11)
- why models fail and how to choose one (4.12, 4.13)

### Chapter 5 · Unsupervised machine learning
| New | Section | Was | Change |
|---|---|---|---|
| 5.1 to 5.4 | k-means, hierarchical, DBSCAN, Gaussian mixtures | 5.1 to 5.4 | same *(unwritten)* |
| 5.5 | Association rule mining | 5.5 | same |
| 5.6 | Principal component analysis | 5.6 | same |
| 5.7 | t-SNE and UMAP | 5.7 | **trimmed**: the three autoencoder units and the autoencoder simulation move to 11.1. They train a tanh network before Chapter 6 introduces one. |
| 5.8 | Anomaly detection | 5.8 | same; "reconstruction methods" uses PCA reconstruction and mentions autoencoders as a forward link |

---

## Deep learning

### Chapter 6 · Neural network fundamentals
| New | Section | Was | Change |
|---|---|---|---|
| 6.1 | The perceptron | 6.1 | same; the only perceptron exercise in the course |
| 6.2 | Multi-layer perceptrons and the forward pass | 6.2 + 6.5 | **merged**: 6.5's "One layer, with shapes", "A forward pass by hand", step-through simulation and "Many examples at once" follow 6.2's notation unit. "Forward now, backward next" moves to the opening of 7.1. |
| 6.3 | Activation functions | 6.3 | same |
| 6.4 | Loss functions | 6.4 | **trimmed**: "Where losses come from" links to 2.5, and two-class cross-entropy links to 4.3. The section focuses on choosing a loss for each kind of output. |

### Chapter 7 · Training neural networks (Chapters 7 and 8 merged)
| New | Section | Was | Change |
|---|---|---|---|
| 7.1 | Backpropagation | 7.1 | **receives** 6.5's "Forward now, backward next" as its opening |
| 7.2 | Batch, stochastic and mini-batch gradient descent | 7.2 | **trimmed**: drops its "Learning-rate schedules" unit (7.7 is the main version) |
| 7.3 | Epochs, batches and learning curves | 7.3 | same; the main home of early stopping (how it works) |
| 7.4 | Vanishing and exploding gradients | 8.1 | moved with its chapter |
| 7.5 | Weight initialization and normalization | 8.2 | moved; the main home of batch and layer normalization |
| 7.6 | Momentum, RMSProp and Adam | 8.3 | moved; momentum links back to 4.2 |
| 7.7 | Learning-rate schedules | 8.4 | moved |

The story becomes: compute gradients, use them in batches, keep them healthy, step better.

### Chapter 8 · Generalization in deep networks
| New | Section | Was | Change |
|---|---|---|---|
| 8.1 | Regularizing neural networks: dropout, early stopping and augmentation | 9.5 (second half) | **moved**: weight decay links to 4.6 and 7.6. Early stopping links to 7.3 and adds why it regularizes. |
| 8.2 | Overparameterization and double descent | 9.3 | **moved**: closes the chapter with "big networks generalize anyway" |

A short chapter that answers "the network trains; now will it work on new data?", building on 4.12 (bias–variance).

### Chapter 9 · Deep learning architectures
| New | Section | Was | Change |
|---|---|---|---|
| 9.1 | Convolutional neural networks | 10.1 | same |
| 9.2 | Recurrent networks: RNNs, LSTMs and GRUs | 10.2 | same; its "Limits of recurrent networks" unit leads into attention |
| 9.3 | Graph neural networks | 10.3 | same |

---

## Modern (generative) AI

### Chapter 10 · Transformers and large language models (Chapters 11 and 12 merged, all unwritten)
| New | Section | Was | Change |
|---|---|---|---|
| 10.1 | Tokens and embeddings | 11.1 | refers back to 1.3 instead of starting from zero |
| 10.2 | Self-attention: queries, keys and values | 11.3 | moved ahead of positional encoding |
| 10.3 | Multi-head attention | 12.1 | moved next to single-head attention |
| 10.4 | Positional encoding | 11.2 | moved: easier to motivate once students see that attention ignores word order |
| 10.5 | The transformer block | 11.4 | links back to 7.5 for layer norm |
| 10.6 | Encoder, decoder and encoder–decoder models | 12.2 | includes causal masking |
| 10.7 | Pretraining: next-token prediction at scale | 12.3 | same |
| 10.8 | Fine-tuning, instruction tuning and alignment | 12.4 | same |
| 10.9 | Decoding: temperature, top-k and top-p | 12.5 | **trimmed**: RAG moves to 12.2; temperature links to 4.3 |

### Chapter 11 · Generative models: VAEs, GANs and diffusion (being written on branch `genai-chapter`, Dec 2026)
Proposed in the build (instructor to confirm): six sections instead of four, so the chapter is self-contained. Becomes Chapter 12 once the RL chapter is merged.
| New | Section | Was | Change |
|---|---|---|---|
| 11.1 | What generative models learn | — | **added**: learning p(x) and sampling, maximum likelihood, KL divergence, noise in / data out, the five families, the quality–diversity–speed trilemma, timeline |
| 11.2 | Autoencoders and variational autoencoders | 13.1 | **receives** 5.7's autoencoder units and simulation |
| 11.3 | Generative adversarial networks | 13.2 | same |
| 11.4 | Diffusion models | 13.3 | same |
| 11.5 | Guidance, latent diffusion and text-to-image | — | **added**: classifier-free guidance, Stable Diffusion pipeline, CLIP, img2img, ControlNet, flow matching, tools |
| 11.6 | Evaluating generative models | 13.4 | same; links back to 1.7 for language-model benchmarks |

### Chapter 12 · Multimodal and agentic AI (all unwritten)
| New | Section | Was | Change |
|---|---|---|---|
| 12.1 | Multimodal models: text, images and audio | 14.1 | same |
| 12.2 | Retrieval-augmented generation | 12.5 (second half) | **moved**, now its own section: embedding search plus a prompt; leads into tools |
| 12.3 | AI agents: tools, planning and memory | 14.2 | The inside view that 1.9 skips: how tool calling works in the model, planning, memory, failure modes and evaluating agents. Builds on 1.8 (APIs) and 1.9 (platforms). |

---

## Projects

### Chapter 13 · Project development
| New | Section | Was | Change |
|---|---|---|---|
| 13.1 | Data, baselines and honest evaluation | 15.2 | same *(unwritten)*; picks up the plan from 3.6 |
| 13.2 | Building a demo app | 15.3 | same *(unwritten)*; builds on 1.8 for model calls and 1.10 for coding agents |
| 13.3 | Reporting results and limitations | 15.4 | same *(unwritten)* |

### Chapter 14 · Final presentations and wrap-up
| New | Section | Was | Change |
|---|---|---|---|
| 14.1 | Generative AI at work: applications across domains | 1.9 | **moved**: a closing tour of where the ideas of the course are used |

---

## Which topic lives where (one main version, the rest link to it)

| Topic | Main version | Others link |
|---|---|---|
| Perceptron and the XOR limit | 6.1 | 1.2 |
| Choosing a model (leaderboards) | 1.7 | 1.8, 11.4 |
| Calling a model from code, OpenRouter | 1.8 | 1.9, 12.3, 13.2 |
| Agents in practice (loop, kinds, platforms) | 1.9 | 1.6, 1.10 |
| Agents inside (tool calling, planning, memory) | 12.3 | 1.9 |
| Coding assistants and agents, Codex in Claude Code, advisor | 1.10 | 1.6, 13.2 |
| Project scoping | 3.6 | 13.1 |
| Tokens, pretraining, fine-tuning | 10.1, 10.7, 10.8 | 1.3 (preview) |
| Softmax with temperature | 4.3 | 1.3, 10.9 |
| Likelihood and cross-entropy | 2.5 | 4.3, 6.4 |
| Hallucination | 1.4 | 1.3 |
| Types of ML | 3.2 | 1.1 |
| Overfitting and the degree sweep | 3.5 | 4.12 |
| Data leakage | 3.4 | 4.12 |
| Cross-validation | 4.5 | 4.6, 4.7 |
| Ridge, lasso, weight decay | 4.6 | 7.6, 8.1 |
| Bias–variance | 4.12 | 8.1, 8.2 |
| Momentum | 4.2 (first look), 7.6 (full) | |
| Learning-rate schedules | 7.7 | 7.2 |
| Early stopping | 7.3 (how), 8.1 (why) | |
| Layer normalization | 7.5 | 10.5 |
| Autoencoders | 11.1 | 5.7, 5.8 |

---

## What it costs

- **Free:** everything in Chapters 10 to 13, 3.6 and 5.1 to 5.4 is unwritten. 1.8 (APIs and OpenRouter) and 1.9 (agent platforms) are new writing, and 1.10 gains new units.
- **Rebuilt sections:** splitting 9.5 into 4.6 and 8.1, and merging 6.2 with 6.5, each need a new section head, goals, "at a glance" map, poll, take-aways and Python/exercise set. So does new 1.9, built partly from 1.6's units.
- **Re-numbering written sections:** Chapters 1, 4, 6, 7 and 8 gain or lose sections, and old Chapter 10 becomes Chapter 9.
  - Section files move folders (for example `ch08/03-optimizers.html` becomes `ch07/06-optimizers.html`).
  - Unit and cell ids (`c08-s03-…`) are renamed to match.
  - Simulations move with their sections. Each chapter loads its own `widgets-chNN.js` files, so widgets used by old 9.1, 9.4 and 9.5 move into the Chapter 4 and 8 files, and 5.7's autoencoder widget moves to Chapter 11.
  - All "at a glance" section maps are regenerated.
- **Typed cross-references:** the written sections contain about 600 typed references such as "Section 9.4" and "Chapter 6". A script would rewrite them from an old-to-new table. Then a hand check is needed wherever the sentence changes meaning (for example "covered later in 9.4" becomes "covered earlier in 4.5").
- **Content edits:** about a dozen trims and moved units, listed above.
- The plan's week numbers (`w`) and exam markers will need re-mapping afterward; set aside for now as you asked.

## Suggested order of work
1. Mechanical restructure on a branch: move files, rename ids, rewrite typed references, update `course-plan.js`, regenerate section maps, and run the checks. Content stays the same, only numbers change.
2. Split 9.5 and merge 6.2 with 6.5.
3. Apply the trims and the units that move between sections.
4. New writing: 1.8 (APIs and OpenRouter), 1.9 (agent platforms, after you review the site list), and the new 1.10 units.

---

## Progress

### Step 1 done (Dec 1, 2026, branch `restructure`, commit 28eb305)
Sections moved whole to their final numbers; ids, typed references, "Next section" lines, chapter script lists and section maps updated; all 53 sections pass `check_lecture.py` (0 errors, 0 warnings) and every moved section opens on a fresh load with no console errors. Not merged into `content-build` or `main`, not published.

### Step 2 done (Dec 1, 2026, commit d98e63a)
- 4.6 is now ridge and lasso only. It gained the polynomial-degree and ridge simulation from old 9.2, a new poll, and a new exercise (the L1 and L2 shrink rules).
- New 8.1 holds weight decay for networks, early stopping, dropout and augmentation, with a NumPy dropout cell and the inverted-dropout exercise.
- 4.12 absorbed old 9.2's diagnosis units, poll, Python and exercise. 4.14 is gone, and leakage references now point to 3.4.
- 6.2 absorbed old 6.5's forward-pass units, Python and exercise. 6.5 is gone, and 6.4 now closes Chapter 6.
- All 52 sections pass `check_lecture.py`. The four rebuilt sections load in the browser with no console or math errors.

### Step 3 done (Dec 1, 2026, commit 7d1e8f6)
- New 1.8 covers APIs and OpenRouter, with examples through OpenRouter first and the Anthropic library for comparison. New 1.9 holds the agent units from 1.6. 1.10 gains the Codex plugin, the advisor tool, and a comparison of the two.
- Trims done:
  - 1.1's overview tree and applications map moved to 3.2.
  - 1.2 lost its perceptron Python.
  - Hallucination moved from 1.3 to 1.4.
  - 1.6 was retitled.
  - 5.7's autoencoder units moved to `drafts/` for 11.1.
  - 7.2's schedules slide became a pointer to 7.7.
- 6.4 needed no trim: it already links to 2.5 and 4.3.
- Sources are in `research-notes.md` (untracked).

### Clear-up done (Dec 1, 2026, commits c28831c and the slide-fit fix)
- Simulation files renamed to match their chapters: `widgets-ch07b.js`, `widgets-ch04c.js` (also loaded by Chapter 8) and `widgets-ch09.js`. The `c10` prefix is free for the new Chapter 10.
- 1.9 has a runnable agent loop and an exercise. 1.3 shows LangGraph instead of AutoGen. 14.1's acronyms are spelled out.
- Every slide of all 55 sections was scanned at 1280×800. Only 4.2's workbench and 7.2's SGD simulation overflowed, and both now fit.
- Phone width in dark mode: no sideways scrolling in the 16 changed sections.
- Week numbers and exam markers already match the 14-chapter plan.
- The Medium link in 3.1 works in a browser; Medium only blocks automated checks.
- Another session added 1.11 (GitHub) to `content-build` on the same day.

### Still open
- Restructure published Dec 1, 2026 (site version 202612011127).
- Exercise slides measure taller than a 1280×800 slide (they hold code editors). Left unchanged; check how they look when presenting.
- 3.6 written Dec 1, 2026 (scoping only; 13.1 will own data, baselines and honest evaluation in depth). Published Dec 1, 2026 (site version 202612011229).
- Sections not yet written: 5.1 to 5.4, and Chapters 10 to 13.
- `layout32.py` to `layout35.py` brought up to date Dec 1, 2026 (re-running them leaves the sections unchanged); `fig32.py`, `fig34.py` and `fig34.json` committed.

---

## Proposal: a reinforcement learning chapter (Dec 1, 2026; slot and full scope chosen, rest open)

**Where:** a new Chapter 10, "Reinforcement learning", between Chapter 9 (Deep learning architectures) and Transformers and LLMs.
- **Why there:** deep Q-networks and policy gradients need Chapters 6–7, and Atari-style examples need 9.1. Alignment needs PPO, which this chapter teaches: RLHF (reinforcement learning from human feedback) in 11.8 and RL-trained reasoning models. The agents section (13.3) reuses the agent–environment loop.
- **Starting point:** 3.2 stays the introduction (the loop, its six parts, the 12-cell grid world, epsilon-greedy and the bandit). The chapter starts where 3.2 stops and reuses the same grid world, so students recognize it.
- **Main reference:** the four course books barely cover RL, so the main reference is Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018, which 3.2 already cites.

### Chapter 10 · Reinforcement learning (all unwritten)
| New | Section | What it covers | Simulation | Python (self-study) |
|---|---|---|---|---|
| 10.1 | Markov decision processes: states, actions, rewards and returns | Picks up 3.2's loop and makes it precise: the Markov property, episodes, the return and the discount factor γ, policies (deterministic and random). Worked example: the discounted return of one path through 3.2's grid world. | Grid world: draw a path, set γ, see each step's discounted reward and the total. | Compute returns for several γ; roll out a random policy many times and average. |
| 10.2 | Value functions and the Bellman equation | State values V and action values Q, the Bellman equations, policy evaluation, value iteration and policy iteration (dynamic programming: the model of the world is known). | Value iteration, one sweep per click: cell values fill in from the goal outward, with the greedy policy's arrows on top. | Value iteration in NumPy on the grid world. Exercise (auto-graded): write the Bellman backup for one cell. |
| 10.3 | Learning from experience: temporal difference and Q-learning | No model, only experience: Monte Carlo vs. temporal-difference (TD) updates, Q-learning vs. SARSA (State–Action–Reward–State–Action), the learning rate. Exploration links back to 3.2 (epsilon-greedy stays there). | Cliff walking: Q-learning takes the edge path while SARSA takes the safe one, with a live reward curve for each. | Tabular Q-learning on cliff walking. Exercise: the Q-learning update. |
| 10.4 | Deep Q-networks | When the table is too big: approximate Q with a neural network. Covers the replay buffer, the target network and why both are needed, plus the Atari result (Mnih et al., 2015). Links to 9.1 for the convolutional input. | Why a table fails: the number of states as a grid, a robot arm or a screen grows. Possibly a small network learning Q on a continuous corridor. | Browser: a small Q-function approximator in NumPy (to test for speed). Read-only listing: a full DQN (deep Q-network) with Gymnasium and PyTorch. |
| 10.5 | Policy gradients, actor–critic and PPO | Learn the policy directly: REINFORCE, the baseline and the advantage, actor–critic, PPO (proximal policy optimization) and its clipped objective (Schulman et al., 2017). Ends with a preview of how 11.8 applies PPO to a language model. | Policy probabilities shifting under REINFORCE on a small problem, with and without a baseline (the variance difference is visible). | REINFORCE in NumPy on a short corridor or a bandit. Read-only listing: PPO with Stable-Baselines3. |
| 10.6 | Reinforcement learning in practice | Case studies: AlphaGo and AlphaZero, robots trained in simulation and moved to real hardware, resource allocation (links to 3.2's examples). Pitfalls: reward hacking, sample cost, safety. Tools: Gymnasium, Stable-Baselines3, MuJoCo, and the Hugging Face Deep RL course, as a logo grid. | Reward hacking in the grid world: a badly designed reward makes the agent loop forever instead of reaching the goal. | None, or one Gymnasium listing. |

**Scope decided (Dec 1, 2026):** the full six sections. (The set-aside short version merged 10.1 with 10.2 and folded 10.6 into 10.5.)

**Simulation file:** `js/widgets-ch10.js`, with widgets prefixed `c10…`. The prefix is free: transformers become Chapter 11 and nothing of theirs is written.

**References to check before citing:**
- Sutton & Barto (2018)
- Mnih et al., "Human-level control through deep reinforcement learning", *Nature*, 2015 (and arXiv 1312.5602, 2013)
- Williams (1992), REINFORCE
- Schulman et al., PPO, arXiv 1707.06347
- Silver et al., AlphaGo, *Nature*, 2016, and AlphaZero, arXiv 1712.01815
- For 11.8: Christiano et al., arXiv 1706.03741, and Ouyang et al. (InstructGPT), arXiv 2203.02155

### Knock-on changes
- **Renumbering:** chapters 10–14 become 11–15. Only one written section moves: 14.1 becomes 15.1, including its folder (`ch14` → `ch15`) and its `c14-…` ids. Its widgets file `widgets-ch01c.js` keeps its name.
- **Cross-references:** about 40 typed cross-references in written sections ("Chapter 10", "Section 10.9", "Section 11.1", "Chapters 10 to 12", …) shift by one, as do the figure tools that mention "Chapter 10" (`secmap_specs.py`, `layout32.py`, `layout34.py`). Book citations in the `references` blocks also say "Chapter N" and must **not** be touched.
- **Changes in 3.2:**
  - The "Why reinforcement learning is hard" unit says the course "does not develop the methods further"; it would point to Chapter 10 instead.
  - The grid-world note's mention of Q-learning would get a forward link to 10.3.
- **Bridges in 9.2 and 9.3:** both point ahead to attention in "Chapter 10". They become "Chapter 11", and that link now skips a chapter.
- **Section 11.8 (was 10.8):** it would build on 10.5 for PPO. Its title could name RLHF and RL-trained reasoning models explicitly.
- **Which topic lives where:**
  - Types of RL and exploration: 3.2
  - Markov decision processes (MDPs) and Q-learning: 10.1–10.3
  - Deep RL: 10.4–10.5
  - RLHF: 11.8
  - Agent loop in practice: 1.9; the inside view: 13.3

### Your calls
1. **Time:** the 16 weeks are full and two chapters already share Week 14. Which week gives way?
2. **Exam:** before Exam 2 ("Deep learning") or after it (Exam 3, "Advanced techniques")?
3. **Part:** the last chapter of "Deep learning" or the first of "Modern (generative) AI"?
4. ~~**Scope:**~~ decided Dec 1, 2026: the full six sections.

### Decisions and renumber (Dec 1, 2026, evening)
- **Self-study:** the chapter is self-study, skipped in class like Chapter 2, so the week and exam questions fall away. It is listed last in the "Deep learning" part, and its card says "self-study" once sections exist.
- **Renumber done**, uncommitted, on branch `rl-chapter` in the separate worktree `~/worktrees/entc689-ai-rl`. A worktree was used because other sessions were editing `content-build` in the main folder.
  - **Course plan:** `course-plan.js` gains Chapter 10 with the six sections; chapters 10–14 become 11–15, and the parts are updated. `app.js` gets a `selfStudy` flag (chip, and the chapter is never "featured").
  - **14.1 → 15.1:** the file moved to `ch15/`, its ids became `c15-s01-…`, and its map was regenerated. `CREDITS.md` was updated.
  - **Cross-references:** 54 shifted, in 23 sections and `layout32.py`/`layout34.py`. Book citations were left untouched.
  - **Section 3.2:** points to Chapter 10 (and to 10.3 for Q-learning). In 1.1, "Deep RL" points to Chapter 10.
  - **Checks:** all 56 sections pass `check_lecture.py`, and 15.1 and Chapter 10 load in the browser with no errors.

### Visuals plan (instructor, Dec 1, 2026: "make sure you have a lot of visuals")
The chapter is in Chapter 1's style: a visual on almost every slide (big figures, icon cards, animations), and text in the notes. It reuses 3.2's grid world, robot and colors so students recognize them. Rules that apply:
- Animations are widgets (`c10…`), not CSS.
- Real images are cited three ways, as CLAUDE.md requires: caption, references and `CREDITS.md`.
- Every redrawn figure from a paper or deck is shown next to its original, so you can pick.

| Section | Figures (SVG) | Animations and simulations | Real images and logos |
|---|---|---|---|
| 10.1 MDPs | The loop from 3.2, now labeled with s, a, r and s′; one trajectory drawn as a strip of state → action → reward tiles; a discount "fading coins" bar chart (γ = 0.9 vs. 0.5); a Markov vs. not-Markov card pair (chess board vs. one frame of a ball in flight) | **Return builder**: draw a path in the grid world, slide γ, and watch each step's discounted reward and the running total; **policy explorer**: arrows per cell, deterministic vs. random | Icon cards for three examples: thermostat, game, robot arm |
| 10.2 Bellman | The backup diagram (one state, its actions, the next states) with the equation term by term in matching colors; a heat-map grid of V(s); policy arrows over the heat map | **Value iteration, sweep by sweep**: values spread out from the goal like ripples, with arrows turning greedy; **policy iteration**, side by side, converging in fewer sweeps | — |
| 10.3 Q-learning | A Q-table drawn as a grid with four triangles per cell (one per action), colored by value; a TD-update "nudge" diagram (old estimate, target, step α) | **Cliff walking race**: Q-learning and SARSA agents learning side by side, with paths and a live reward curve; **Q-table filling in**: triangles recolor as episodes run; an ε slider that links back to 3.2's bandit | — |
| 10.4 DQN | Table vs. network (state in, one Q per action out); the replay buffer as a shuffled deck of cards; the target network as a frozen copy; a "why it diverges" chain of three arrows | **Replay buffer animation**: experiences go in, a random mini-batch comes out; a Q-network on a continuous corridor, with its learned Q curve redrawn as it trains | The Atari games figure from Mnih et al. (arXiv 1312.5602), cited and shown with the original |
| 10.5 Policy gradients | "Push up good actions": probability bars that grow or shrink with the advantage; an actor–critic diagram (two networks, one feedback line); the PPO clip shown as a flat-topped ratio plot | **REINFORCE with and without a baseline**: the same policy learning twice, with a variance band that is visibly narrower with the baseline; **PPO clip explorer**: drag the probability ratio and see where the gradient stops | — |
| 10.6 In practice | A timeline from TD-Gammon to AlphaGo, AlphaZero, robots, RLHF and reasoning models; a sim-to-real pipeline; a reward-hacking card set | **Reward-hacking demo**: a badly designed reward makes the agent loop forever in the grid world | Openly licensed or paper figures where available: an AlphaGo board, a legged robot trained in simulation. Logo grid: Gymnasium, Stable-Baselines3, MuJoCo, PettingZoo, the Hugging Face Deep RL course |

Every section also gets its "at a glance" mind map, a poll and a take-aways slide, as usual.

### 10.1 written (Dec 1, 2026, worktree ~/worktrees/entc689-ai-rl, branch rl-chapter)
Self-contained (no reliance on 3.2), 22 teaching units, 10 SVG figures (tools/figures/fig101.py), simulations c10return and c10policy (site/js/widgets-ch10.js, W.c10lib shared with later sections), 4 Python cells, 1 exercise, Gymnasium FrozenLake listing.
Promises the later sections must keep:
- **10.2**: exact values from the MDP (policy evaluation), the Bellman equation as the expected-value version of G_t = R_{t+1} + γ G_{t+1}, and the best policy. Numbers to reuse (γ = 0.9): V(start) random −9.0912 (both worlds); past the pit 3.122 / 0.1440 (deterministic / slippery); along the top 3.122 / 1.0406; optimal 3.1220 / **1.1923** (slippery optimum differs from "along the top" at (1,2) R and (2,2) U). 10.1 asks "can you beat 1.04?" and says 10.2 finds the best.
- **10.3**: Q-learning, model-free vs model-based (named in 10.1), epsilon-greedy as a stochastic policy.
- **10.4**: frame stacking (last four frames) as the fix for partial observability.
- **10.5**: continuous actions; policy outputs the action.
- **10.6**: a reward-hacking example in the grid world (an agent that loops because the rewards made looping pay); truncation vs termination.
- **11.8**: RLHF builds on Chapter 10 (state = conversation, action = token, reward from a preference model).

### 10.2 written (Dec 2, 2026, same branch)
23 teaching units, 8 SVG figures (tools/figures/fig102.py + layout102.py), simulations c10sweep (policy evaluation, one synchronous sweep at a time) and c10vi (value iteration with sliders for the reward per move and γ), 4 Python cells (evaluation, linear solve, value iteration, policy iteration), exercise `evaluate(policy, gamma, tol)`. Conventions: all sweeps synchronous; tolerances named next to sweep counts; ties within 1e-9 drawn. Answers 10.1's "can you beat 1.04?" with 1.19 (differs from the top route only at (1,2) and (2,2)).
Also changed for both sections: the grid canvas is capped (27em, 21em on slides) and each chart sits under its grid, so the 10.1 and 10.2 simulation slides fit at 84–92% instead of the 64% floor; four long inline formulas split so phones do not scroll sideways.
Promises the later sections must keep:
- **10.3**: Q-learning learns exactly the q* shown in 10.2 (slippery q* at (2,1): up 5.09, right −7.13, down 0.57, left 3.73), model-free; generalized policy iteration from samples.
- **10.6**: reward-design examples are ready in c10vi: reward per move +2 at γ 0.9 never ends the episode (V = 20 = 2/(1−γ); at γ 0.99, +0.5/+1/+2 give 50/100/200); −5 or −6 per move in the slippery world makes the best move under the pit "into the pit" (the agent quits). 10.2 says "Section 10.6 returns to this".

### 10.3 written (Dec 2, 2026, same branch)
23 teaching units (plus 4 Python units), 9 SVG figures (tools/figures/fig103.py + layout103.py; about 35 s, many seeded runs, every quoted number is a seed average from there), simulations c10cliff (SARSA vs Q-learning on cliff walking, ε slider, greedy routes and reward curves) and c10qlearn (Q-table filling in on the slippery grid, random or ε-greedy behavior, α = 1/n or 0.1, "Show q*"), 3 Python cells (Monte Carlo vs TD(0), Q-learning vs q*, cliff walking), exercise `q_update(Q, s, a, r, s2, done, alpha, gamma)`.
- 10.2's promise kept honestly: Q-learning approaches q*, it does not hit it exactly. Random behavior, α = 1/n: average |Q − q*| 2.97 → 0.90 (1,000 episodes) → 0.25 (20,000); best action right in 9/9 cells from about 1,000 episodes. Constant α = 0.1 stalls near 0.5. Convergence conditions (visit every pair forever; Σα = ∞, Σα² < ∞) stated.
- Cliff walking (Sutton & Barto Ex. 6.6, γ = 1, ε = 0.1, α = 0.5, 100 runs): last 100 episodes SARSA −27.8, Q-learning −51.6; Q-learning's greedy route 13 steps in all runs; SARSA 17 steps along the top row in 79 runs, another route of 15–21 steps in 5, still circling in 16 (fixed Dec 2 so the runs add up to 100).
- The intro names Q-learning as the algorithm behind the agent of Section 3.2.
- Promises for **10.4**: off-policy learning is what lets it learn "from a memory of old experience" (replay), and "Section 10.4 does this for Q-learning: deep Q-networks" (the table becomes a network).

### 10.4 written (Dec 2, 2026, same branch)
22 teaching units (plus 4 Python units), 10 SVG figures (tools/figures/fig104.py + layout104.py; about 20 s with a process pool, 200 seeded corridor runs per setting), simulations c10replay (16-slot replay memory, random vs latest-4 mini-batches; two rows of 8) and c10dqn (a 32-unit Q-network on a continuous corridor, replay and target network as switches, seed 1199 = the run closest to the median in all four settings), 2 runnable Python cells (corridor DQN in NumPy; overestimation and the double estimator), a read-only PyTorch + Gymnasium CartPole listing, exercise `dqn_targets(r, q_next, done, gamma)`.
- Kept 10.3's promises: replay works because Q-learning is off-policy; the table becomes a network (worked example: one update at x = 0.96 also moves Q(0.5, right) from 0.400 to 0.640).
- Corridor (step 0.05, γ = 0.95, 30-step cap; ε annealed 1 → 0.1 over the first 3,000 steps, as in the Atari DQN). With a fixed ε = 0.2, 1–5% of runs never reached the goal in every setting, which hid the comparison; a first 20-run version also overstated the replay effect, so the quoted numbers are now 200 runs. Last 3,000 of 9,000 steps: error 0.038 neither / 0.022 replay / 0.036 target / 0.018 both; greedy right 97.9 / 99.7 / 98.6 / 100.0% (mean; 5 of 200 'both' runs still have a wrong position); runs whose error jumps above 0.2 after step 3,000: 14 / 2 / 6 / 4 of 200 (too few to credit the target network; a second 200-run sweep in Node gave 15 / 0 / 16 / 5). The target network slows the start (0.265 vs 0.136 at step 1,000) and is lowest from about step 5,000.
- Atari DQN: 84×84×4 → conv 32 → conv 64 → conv 64 → 512 → up to 18 outputs, 1,693,362 parameters (1,606,144 in the dense layer). Overestimation: max of 4 noisy zeros averages 1.03 (2 actions 0.56, 18 actions 1.82); the double estimator about 0.
- Promises for **10.5**: continuous actions (no max over infinitely many actions) and stochastic policies lead to policy gradients. For **10.6**: sample efficiency (millions of frames) leads to simulators and practice.
- Not done: the Atari 49-games figure (arXiv 1312.5602) would need a download, which needs the instructor's OK.

### 10.5 written (Dec 2, 2026, same branch)
26 teaching units (plus 5 Python units), 14 SVG figures (tools/figures/fig105.py + layout105.py; under a minute; bandit numbers are 500 seeded runs, vectorized), simulations c10reinforce (REINFORCE on a four-armed bandit, 100 runs drawn as faint lines plus the median; baseline on/off; steps 0.02 / 0.2 / 1.6; seed 62 = of base seeds 1–200 the one closest to 2,000 reference runs in all six settings; the JS bandit agrees with Python within noise) and c10ppo (one term of the clipped objective: drag the ratio, flip the sign of A, change ε), 3 runnable cells (REINFORCE with/without baseline; Gaussian policy; tabular actor–critic on the slippery grid world), a read-only Stable-Baselines3 PPO CartPole listing (settings = the library defaults, checked on its docs page), exercise `clipped_objective(ratio, adv, eps)`.
- Kept 10.4's promises: continuous actions (Gaussian head; ∂log π/∂μ = (a − μ)/σ²; one batch of 8 moves μ from 0 to 0.62) and stochastic optima (short corridor, Sutton & Barto Ex. 13.1: p* = 0.586, J* = −11.66; ε-greedy −44.2 / −82.1).
- Bandit (means 4.0 / 4.4 / 4.8 / 4.2; best % of last 100 pulls / % of runs stuck): no baseline α 0.02: 69.3 / 9.0, α 0.2: 47.0 / 53.2; baseline α 0.2: 98.6 / 0.4. With baseline, stuck share at α 0.4 / 0.8 / 1.6 / 3.2: 6.8 / 18.8 / 57.0 / 74.4%.
- PPO on the bandit (16-pull batches, 62 batches): 10 epochs without clip stuck in 22.4 / 41.6 / 49.0% of runs at step 1 / 2 / 4; with clip ≤ 0.8%; 1 epoch ≤ 1.0%.
- Grid world at cell (2,1), random policy: Q = −3.566 / −9.117 / −8.861 / −7.068, V = −7.153, so A = +3.6 / −2.0 / −1.7 / +0.1. Actor–critic over 200 seeds: median V(start) 1.166 vs optimum 1.192; 149 of 200 within 0.1; 3 below 0.
- Facts checked on the sources: PPO paper (ε = 0.2 best, 0.82 vs −0.39 unclipped; 10 epochs MuJoCo, 15 Roboschool, 3 Atari; value and entropy terms c1, c2); InstructGPT (3 steps, per-token KL penalty from the SFT model, K = 4–9 answers ranked); OpenAI Five (PPO, beat Team OG, 2019); Dactyl (PPO, domain randomization, physical Shadow hand). Not claimed: what current chatbots use.
- Promises for **10.6**: reward design (reward models can be exploited; KL penalty), sample efficiency, practice and tools.
- Not done: still the Atari figure from 10.4 (download needs the instructor's OK).

### 10.6 written (Dec 2, 2026, same branch): Chapter 10 complete
27 teaching units (plus 5 Python units), 12 SVG figures (tools/figures/fig106.py + layout106.py), simulations c10hack (reward design: goal only / bonus by the goal / shaped bonus, bonus and reward-per-move sliders, a greedy episode cut at 100 moves) and c10sim2real (cart controller from one simulator vs 12 randomized ones, real mass and motor delay as sliders); Node and Python agree on every number.
- Images (instructor approved the downloads): ANYmal photo (ANYbotics, CC BY-SA 4.0), AlphaGo–Lee Sedol Game 4 board (Wesalius, CC BY-SA 4.0); logos Gymnasium, PettingZoo, MuJoCo, Stable-Baselines3 (all in CREDITS.md).
- Reward hacking (deterministic world): parking beside the goal pays 10(b − 1) vs 10 for finishing, so b > 2 (tie at 2; slippery from 2.5). b = 3: V(start) 11.87 vs 3.12; 100 moves collect +191 vs +9. Shaped (Φ = b there) keeps the plain policy for every b 0–6 in both worlds.
- Time limits: pole +1/step, γ 0.9, cut at 20 steps: bootstrap → 9.976 (true 10); treat cut as end → 6.697 (fixed point 20/2.9 = 6.897).
- Seeds (bandit, 2,000 runs): step 0.2 median 0.994 mean 0.988, stuck 0.4%; step 0.8 median 0.998 mean 0.803, stuck 19.5%; step 0.8 looks better with 1/2/3/5/10/20 seeds each: 74/61/49/33/12/2%.
- Sim-to-real cart: gains (80, 17.5) one sim vs (23, 8.5) randomized; m 1, 0 ms: miss 0.123 vs 0.139; m 2, 120 ms: 0.371 vs 0.234 (peaks 1.51 / 1.20).
- References capped at 24 so the references slide fits at 1280×800 (it is at the 64% autofit floor; height is set by the number of entries). Mnih 2015 and Berner 2019 are left to 10.4/10.5 (the text points there); Krakovna's list dropped; one line credits the two images. "45,000 years" for OpenAI Five removed (blog-only figure).
- Merge item: the Take-aways point to Section 11.8 (RLHF) and Sections 13.5–13.6 (agents), the numbering on main; this branch's own plan still has a three-section Chapter 13, so keep main's plan when merging.
- Not done: the Atari 49-games chart is Nature-only; the arXiv source (1312.5602) has 5 game screenshots, reward curves and a Seaquest value plot instead.

---

## Chapter 12 · Multimodal and agentic AI: seven sections (Dec 1, 2026)
The instructor chose seven sections (instead of three) so both decks (Agentic AI; the RAG half of Fine-tuning and RAG) fit comprehensively. Fine-tuning, LoRA, RLHF and DPO from that deck stay with the transformers chapter (fine-tuning section).

| Section | Slug | Deck pages |
|---|---|---|
| 12.1 Images and text in one space: vision transformers and CLIP | vit-clip | none (ViT and CLIP papers) |
| 12.2 Vision–language, speech and audio models | vlm-audio | agentic p20 (voice agent) |
| 12.3 Embeddings and vector search | vector-search | RAG p34–41 |
| 12.4 Retrieval-augmented generation | rag | RAG p22–33, p42–52 |
| 12.5 Tools, function calling, MCP and skills | tools-mcp | agentic p3–4, p15–25 |
| 12.6 Agent workflows, reasoning and memory | agent-patterns | agentic p3–12 (+ hidden self-correction slide) |
| 12.7 Multi-agent systems, evaluation and safety | multi-agent | agentic p13–14, p25–29 |

- Built on branch `ch12-multimodal-agents` in worktree `~/worktrees/entc689-ai-ch12` (preview: launch config `ch12-worktree`, port 8783), numbered **12** (files `lectures/ch12/`, ids `c12-`, widgets `widgets-ch12a.js`…`g.js`, prefixes `c12a`…`c12g`).
- **Final number is 13** (agreed with the Transformers-chapter session, which builds Ch 11 as `ch11/`/`c11-`, Dec 1, 2026). Drafts use 12 only while the sections are written; before anything merges: move `lectures/ch12/` → `ch13/`, rewrite ids `c12-` → `c13-`, widget files and prefixes `ch12`/`c12a…g` → `ch13`/`c13a…g`, plain-text cross-references "Section 12.N" → "13.N", and the secmap keys. The sections refer to the transformers and generative-models chapters by name, not number.
- Rendered deck pages for the side-by-side review: `slides/compare/ch12img/` (private).
