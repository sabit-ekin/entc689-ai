/* Chapter 1 widgets (fourth file).
   c1atlas  the AI landscape on one map. Nested regions carry the hierarchy (AI > machine learning >
            deep learning > generative AI, with symbolic AI beside machine learning); columns inside
            them say how a model learns, which model family it is, and what it makes. Guided paths
            light up flows across the map (how a chatbot is made, a photo classifier, customer groups,
            text to image, a game player). Click any box for a short card with links to its sections.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   The finished map is drawn at once; the "Build the map" path plays when the widget is first seen
   (not with reduced motion). The section links are looked up in COURSE_PLAN by slug, so they follow
   the plan when sections move. Pure data and geometry live in W.c1alib so node can test them. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- the map ---------------- */
  const VB = [0, 0, 1000, 548];
  // Nested regions: [x, y, w, h, color]
  const REG = {
    ai: [6, 6, 988, 496, 'p-maroon'], ml: [170, 44, 816, 450, 'p-blue'],
    dl: [516, 76, 462, 410, 'p-teal'], gen: [686, 108, 284, 366, 'p-orange']
  };
  // Nodes. k: title (region name), cap (column title), hub (two lines + icon), leaf (one line + icon), chip (small, text only)
  const N = {};
  const add = (id, k, x, y, w, h, c, ic, label, sub) => { N[id] = { id, k, x, y, w, h, c, ic, label, sub: sub || '' }; };
  add('ai', 'title', 18, 12, 230, 26, 'p-maroon', 'ai', 'Artificial intelligence');
  add('sym', 'hub', 18, 168, 140, 44, 'p-slate', 'eng', 'Symbolic AI', 'rules by people');
  add('rules', 'leaf', 18, 226, 140, 30, 'p-slate', 'flow', 'Rules & logic');
  add('search', 'leaf', 18, 264, 140, 30, 'p-slate', 'fan', 'Search');
  add('expert', 'leaf', 18, 302, 140, 30, 'p-slate', 'book', 'Expert systems');
  add('ml', 'title', 182, 50, 210, 26, 'p-blue', 'ml', 'Machine learning');
  add('sup', 'hub', 182, 100, 170, 44, 'p-rose', 'sup', 'Supervised', 'labeled examples');
  add('cls', 'chip', 182, 150, 83, 20, 'p-rose', '', 'Classification');
  add('reg', 'chip', 269, 150, 83, 20, 'p-rose', '', 'Regression');
  add('unsup', 'hub', 182, 192, 170, 44, 'p-green', 'unsup', 'Unsupervised', 'no labels');
  add('clu', 'chip', 182, 242, 72, 20, 'p-green', '', 'Clustering');
  add('dimr', 'chip', 258, 242, 94, 20, 'p-green', '', 'Dim. reduction');
  add('anom', 'chip', 182, 266, 170, 20, 'p-green', '', 'Anomaly detection');
  add('self', 'hub', 182, 308, 170, 44, 'p-gold', 'self', 'Self-supervised', 'labels from the data');
  add('fill', 'chip', 182, 358, 170, 20, 'p-gold', '', 'Predict the hidden part');
  add('rl', 'hub', 182, 400, 170, 44, 'p-purple', 'rl', 'Reinforcement', 'rewards');
  add('ctrl', 'chip', 182, 450, 170, 20, 'p-purple', '', 'Decisions & control');
  add('classic', 'cap', 366, 80, 136, 16, 'p-blue', '', 'Classical models');
  ['lin:Linear models:reg', 'tree:Trees & forests:forest', 'svm:SVM:svm', 'knn:k-NN:knn', 'nb:Naive Bayes:prob', 'km:k-means:kmeans', 'pca:PCA:pca']
    .forEach((s, i) => { const [id, l, ic] = s.split(':'); add(id, 'leaf', 366, 100 + 42 * i, 136, 30, 'p-blue', ic, l); });
  add('dl', 'title', 528, 82, 160, 26, 'p-teal', 'dl', 'Deep learning');
  [['mlp', 'Neural network', 'layers of neurons', 'nn'], ['cnn', 'CNN', 'images', 'cnn'], ['rnn', 'RNN · LSTM', 'sequences', 'rnn'], ['gnn', 'GNN', 'graphs', 'graph'], ['tf', 'Transformer', 'attention', 'tf']]
    .forEach(([id, l, s, ic], i) => add(id, 'hub', 528, 120 + 58 * i, 146, 44, 'p-teal', ic, l, s));
  add('gen', 'title', 698, 114, 170, 26, 'p-orange', 'gen', 'Generative AI');
  [['vae', 'VAE', 'compress, rebuild', 'vae'], ['gan', 'GAN', 'forger vs. critic', 'gan'], ['diff', 'Diffusion', 'remove noise', 'diff'], ['llm', 'LLM', 'next-word model', 'llm']]
    .forEach(([id, l, s, ic], i) => add(id, 'hub', 698, 152 + 58 * i, 128, 44, 'p-orange', ic, l, s));
  [['chat', 'Chatbots', 'assistants', 'chat'], ['rag', 'RAG', 'look it up', 'rag'], ['agent', 'Agents', 'use tools', 'agent'], ['mm', 'Multimodal', 'see and hear', 'multi']]
    .forEach(([id, l, s, ic], i) => add(id, 'hub', 838, 152 + 58 * i, 122, 44, 'p-orange', ic, l, s));
  [['data', 'Data', 'data'], ['gpu', 'Compute (GPUs)', 'gpu'], ['eval', 'Evaluation', 'eval'], ['resp', 'Responsible AI', 'fair']]
    .forEach(([id, l, ic], i) => add(id, 'leaf', 200 + 198 * i, 512, 180, 30, 'p-slate', ic, l));

  // Card text for each node: full name, one or two sentences, and section slugs (looked up in COURSE_PLAN).
  const INFO = {
    ai: ['Artificial intelligence (AI)', 'The broad goal: machines that perceive, reason, decide or create. There are two ways to build it: write the rules by hand, or learn them from data.', ['what-is-ai', 'history']],
    sym: ['Symbolic AI', 'People write the knowledge down as symbols and rules, and the program reasons with them. It led AI research from the 1950s to the 1980s.', ['history']],
    rules: ['Rules and logic', 'If-then rules and formal logic, written by hand. Clear and checkable, but every case has to be foreseen by a person.', ['what-is-ai']],
    search: ['Search and planning', 'Look ahead through possible moves or actions and pick the best path. Chess programs, route planners and schedulers work this way.', ['history']],
    expert: ['Expert systems', 'Thousands of rules collected from human experts, for example to diagnose infections or configure computers. The boom of the 1980s.', ['history']],
    ml: ['Machine learning (ML)', 'Instead of writing the rules, fit a model to examples. The model\'s behavior comes from data.', ['what-is-ml', 'types-of-ml', 'pipeline']],
    sup: ['Supervised learning', 'Every training example comes with the right answer (a label). The model learns to map inputs to answers.', ['types-of-ml', 'linear-regression', 'logistic-regression']],
    cls: ['Classification', 'Predict a category: spam or not, which digit, which disease.', ['logistic-regression', 'classification-metrics']],
    reg: ['Regression', 'Predict a number: a price, a temperature, a time to failure.', ['linear-regression']],
    unsup: ['Unsupervised learning', 'No answers are given. The model looks for structure: groups, simpler descriptions, unusual points.', ['types-of-ml', 'kmeans', 'pca']],
    clu: ['Clustering', 'Put similar items into groups without being told what the groups are.', ['kmeans', 'hierarchical', 'dbscan']],
    dimr: ['Dimensionality reduction', 'Describe each item with fewer numbers while keeping what matters, for plotting or as input to another model.', ['pca', 'manifold']],
    anom: ['Anomaly detection', 'Flag the points that do not look like the rest: fraud, faults, intrusions.', ['anomaly-detection']],
    self: ['Self-supervised learning', 'The labels are made from the data itself: hide part of the input and predict it. No person labels anything, so the training set can be huge.', ['types-of-ml', 'pretraining']],
    fill: ['Predict the hidden part', 'Predict the next word, a masked word, or the noise added to an image. This is how language models and image generators are pretrained.', ['pretraining', 'diffusion']],
    rl: ['Reinforcement learning (RL)', 'An agent acts, the environment answers with a reward, and the agent learns which actions pay off over time.', ['types-of-ml', 'fine-tuning']],
    ctrl: ['Decisions and control', 'Choose actions over time: play a game, balance a robot, tune a chatbot\'s answers from human feedback.', ['types-of-ml']],
    classic: ['Classical machine learning', 'Models that are not deep networks. Small, fast, easy to inspect, and often the best choice for tables of numbers.', ['linear-regression', 'decision-trees', 'model-comparison']],
    lin: ['Linear models', 'Linear regression predicts a number from a weighted sum of the inputs; logistic regression turns that sum into a probability.', ['linear-regression', 'logistic-regression', 'regularization']],
    tree: ['Decision trees and forests', 'A tree asks yes/no questions about the inputs. A forest or gradient boosting combines many trees and is hard to beat on table data.', ['decision-trees', 'ensembles']],
    svm: ['Support vector machine (SVM)', 'Finds the boundary between classes with the widest margin; kernels let it bend.', ['svm']],
    knn: ['k-nearest neighbors (k-NN)', 'Predict from the k most similar training examples. No training at all, just memory.', ['knn']],
    nb: ['Naive Bayes', 'A probability model that treats the inputs as independent given the class. Fast and a classic for spam filters.', ['naive-bayes']],
    km: ['k-means', 'Split the data into k clusters, each around its mean.', ['kmeans']],
    pca: ['Principal component analysis (PCA)', 'Rotate the data onto the directions of largest spread and keep the first few.', ['pca']],
    dl: ['Deep learning (DL)', 'Neural networks with many layers, trained by backpropagation. Each architecture builds a structure of the data into the network.', ['perceptron', 'mlp', 'backpropagation']],
    mlp: ['Neural network: multi-layer perceptron (MLP)', 'Layers of artificial neurons, each a weighted sum followed by a nonlinear activation. The building block of every architecture here.', ['perceptron', 'mlp', 'activations']],
    cnn: ['Convolutional neural network (CNN)', 'Slides small learned filters across an image, finding edges, then textures, then parts and objects.', ['cnn']],
    rnn: ['Recurrent neural network (RNN) and long short-term memory (LSTM)', 'Reads a sequence one step at a time and carries a memory forward: text, speech, sensor signals.', ['rnn']],
    gnn: ['Graph neural network (GNN)', 'Passes messages along the links of a graph: molecules, road networks, social networks.', ['gnn']],
    tf: ['Transformer', 'Attention lets each token look directly at the other tokens (in a chatbot, the ones before it). The architecture behind today\'s language models, and now many image and audio models.', ['self-attention', 'transformer-block', 'encoder-decoder']],
    gen: ['Generative AI', 'Models that learn what data looks like well enough to produce new examples: text, images, audio, code.', ['what-is-ai', 'genai-today']],
    vae: ['Variational autoencoder (VAE)', 'Compresses each example into a few numbers and learns to rebuild it. New points in that small space decode into new examples.', ['autoencoders-vae']],
    gan: ['Generative adversarial network (GAN)', 'A generator makes fakes and a discriminator tries to catch them. Each improves by competing with the other.', ['gans']],
    diff: ['Diffusion model', 'Learns to remove noise from images. To generate, it starts from pure noise and cleans it up step by step.', ['diffusion']],
    llm: ['Large language model (LLM)', 'A transformer pretrained to predict the next token on a huge amount of text. Chat versions are then tuned to follow instructions.', ['genai-today', 'pretraining', 'fine-tuning']],
    chat: ['Chat assistants', 'An LLM tuned for conversation with instruction tuning and human feedback.', ['genai-today', 'prompting', 'building-apis']],
    rag: ['Retrieval-augmented generation (RAG)', 'Before answering, look up relevant documents and put them in the prompt, so the answer can cite real sources.', ['rag']],
    agent: ['AI agents', 'An LLM that plans, calls tools (search, code, files) and repeats until the task is done.', ['agent-platforms', 'agents', 'vibe-coding']],
    mm: ['Multimodal models', 'One model that takes or makes several kinds of data: text, images, audio, video.', ['multimodal']],
    data: ['Data', 'Every learned box depends on examples: how many, how clean, and how well they match the real use.', ['data', 'pipeline']],
    gpu: ['Compute: graphics processing units (GPUs)', 'Training is huge amounts of parallel arithmetic. GPUs do thousands of multiplications at once.', ['what-is-ai', 'tools']],
    eval: ['Evaluation', 'Measure on data the model never saw. Without an honest test, every model looks good.', ['generalization', 'cross-validation', 'leaderboards']],
    resp: ['Responsible AI', 'Bias, fairness, privacy, security and hallucination: what can go wrong, and for whom.', ['responsible-ai']]
  };

  // What a box belongs to: clicking a box also lights its group (the parent and the parent's other members are not lit; its own members are).
  const KIDS = {
    ai: ['sym', 'ml'], sym: ['rules', 'search', 'expert'], ml: ['sup', 'unsup', 'self', 'rl', 'classic', 'dl'],
    sup: ['cls', 'reg'], unsup: ['clu', 'dimr', 'anom'], self: ['fill'], rl: ['ctrl'],
    classic: ['lin', 'tree', 'svm', 'knn', 'nb', 'km', 'pca'], dl: ['mlp', 'cnn', 'rnn', 'gnn', 'tf', 'gen'],
    gen: ['vae', 'gan', 'diff', 'llm', 'chat', 'rag', 'agent', 'mm']
  };
  const PARENT = {}; Object.entries(KIDS).forEach(([p, ks]) => ks.forEach(k => { PARENT[k] = p; }));
  // General connections shown when a box is clicked: [from, to, arrow label ('' = none), one sentence for the card].
  // Only links that hold in general; links that belong to one story (AlphaGo, a photo classifier) stay in the paths.
  const REL = [
    ['unsup', 'self', 'makes its own labels', 'Self-supervised learning is a kind of unsupervised learning that turns the data into its own labels.'],
    ['self', 'llm', 'pretraining', 'Every LLM is pretrained by predicting the next token, which is self-supervised.'],
    ['tf', 'llm', 'architecture', 'Today\'s LLMs are transformers.'],
    ['sup', 'chat', 'instruction tuning', 'Fine-tuning on example conversations written by people is supervised learning.'],
    ['rl', 'chat', 'RLHF', 'Reinforcement learning from human feedback (RLHF) rewards the answers people prefer.'],
    ['rl', 'mlp', 'deep RL', 'Deep reinforcement learning uses a neural network to choose the actions.'],
    ['search', 'rl', 'plan ahead', 'Search plans moves ahead; reinforcement learning learns which moves pay off. Game players such as AlphaGo use both.'],
    ['self', 'diff', 'denoising', 'Diffusion models learn by predicting the noise added to images, a self-supervised task.'],
    ['vae', 'diff', 'latent diffusion', 'Latent diffusion runs the denoising in an autoencoder\'s compressed space, which makes it far cheaper.'],
    ['tf', 'mm', 'mixed inputs', 'Multimodal models use transformers to read text, image patches and audio together.'],
    ['rnn', 'tf', 'replaced for text', 'Transformers replaced RNNs for most language tasks because they train in parallel.'],
    ['cnn', 'cls', 'images', 'CNNs are the classic model for classifying images.'],
    ['llm', 'chat', '', 'A chat assistant is an LLM tuned for conversation.'],
    ['llm', 'rag', '', 'RAG puts retrieved documents into an LLM\'s prompt.'],
    ['llm', 'agent', '', 'An agent is an LLM that calls tools in a loop.'],
    ['lin', 'reg', '', 'Linear regression predicts numbers.'],
    ['lin', 'cls', '', 'Logistic regression classifies.'],
    ['tree', 'cls', '', 'Trees and forests classify.'],
    ['tree', 'reg', '', 'Trees and forests also predict numbers.'],
    ['svm', 'cls', '', 'Support vector machines classify.'],
    ['knn', 'cls', '', 'k-NN classifies (and can predict numbers).'],
    ['nb', 'cls', '', 'Naive Bayes classifies.'],
    ['km', 'clu', '', 'k-means is the classic clustering method.'],
    ['pca', 'dimr', '', 'PCA is the classic way to reduce dimensions.'],
    ['data', 'sup', 'labeled examples', 'Supervised learning needs examples with answers, often labeled by people.'],
    ['gpu', 'dl', 'made it practical', 'GPUs made training deep networks practical.'],
    ['resp', 'llm', 'bias, errors', 'LLMs can repeat biases from their data and state false things confidently.']
  ];

  // Guided paths. Step: on = nodes in focus, e = flow arrows [from, to, label], add = nodes revealed (build path only),
  // cam = 'all' or the nodes to frame (default: the nodes in focus and on the arrows), t = caption.
  const TOURS = [
    { key: 'build', name: 'Build the map', steps: [
      { add: ['ai'], on: ['ai'], cam: 'all', t: 'Artificial intelligence is the goal: machines that perceive, reason, decide or create. There are two broad ways to get there.' },
      { add: ['sym', 'rules', 'search', 'expert'], on: ['sym', 'rules', 'search', 'expert'], cam: ['ai', 'sym', 'expert'], t: 'The first way: people write the rules. Symbolic AI reasons with logic, search and expert knowledge typed in by hand.' },
      { add: ['ml'], on: ['ml'], cam: 'all', t: 'The second way: learn the rules from data. Machine learning fits a model to examples instead of following hand-written steps.' },
      { add: ['sup', 'cls', 'reg', 'unsup', 'clu', 'dimr', 'anom', 'self', 'fill', 'rl', 'ctrl'], on: ['sup', 'unsup', 'self', 'rl'], cam: ['ml', 'sup', 'ctrl'], t: 'How a model learns depends on the signal: answers (supervised), no answers (unsupervised), answers hidden in the data itself (self-supervised), or rewards (reinforcement).' },
      { add: ['classic', 'lin', 'tree', 'svm', 'knn', 'nb', 'km', 'pca'], on: ['classic', 'lin', 'tree', 'svm', 'knn', 'nb', 'km', 'pca'], cam: ['ml', 'classic', 'pca'], t: 'Classical models: small, fast, easy to inspect. For a table of numbers they are often all you need.' },
      { add: ['dl', 'mlp', 'cnn', 'rnn', 'gnn', 'tf'], on: ['mlp', 'cnn', 'rnn', 'gnn', 'tf'], cam: ['dl', 'mlp', 'tf'], t: 'Deep learning stacks layers of artificial neurons. Each architecture builds in a structure: grids for images, order for sequences, links for graphs, attention for everything.' },
      { add: ['gen', 'vae', 'gan', 'diff', 'llm'], on: ['vae', 'gan', 'diff', 'llm'], cam: ['gen', 'vae', 'llm'], t: 'Generative AI learns what data looks like well enough to make new examples: images, sound, text.' },
      { add: ['chat', 'rag', 'agent', 'mm'], on: ['llm', 'chat', 'rag', 'agent', 'mm'], e: [['llm', 'chat', '']], t: 'Large language models (LLMs) power chat assistants, retrieval-augmented generation (RAG), agents that use tools, and multimodal models.' },
      { add: ['data', 'gpu', 'eval', 'resp'], on: ['data', 'gpu', 'eval', 'resp'], cam: 'all', t: 'Underneath every box: data, compute, honest evaluation and responsible use.' },
      { on: [], cam: 'all', t: 'That is the whole map. Click any box to read about it and jump to its section, or pick a path to see how the pieces work together.' }
    ] },
    { key: 'chat', name: 'How a chatbot is made', steps: [
      { on: ['tf'], t: 'Start with an architecture: the transformer. Attention lets each word look directly at the words before it.' },
      { on: ['self', 'fill', 'tf', 'llm'], e: [['self', 'llm', 'pretraining'], ['tf', 'llm', '']], t: 'Pretraining is self-supervised: hide the next word and predict it, over trillions of words of text. The result is a large language model (LLM).' },
      { on: ['sup', 'llm', 'chat'], e: [['llm', 'chat', ''], ['sup', 'chat', 'instruction tuning']], t: 'Supervised fine-tuning: train on example conversations written by people, so the model follows instructions.' },
      { on: ['rl', 'ctrl', 'chat'], e: [['rl', 'chat', 'human feedback']], t: 'Reinforcement learning from human feedback (RLHF): people rank answers, and the model is rewarded for the ones they prefer.' },
      { on: ['chat', 'rag', 'agent'], e: [['chat', 'rag', ''], ['rag', 'agent', '']], t: 'Add retrieval and tools: retrieval-augmented generation (RAG) looks facts up before answering, and an agent calls tools in a loop until a task is done.' },
      { on: ['self', 'sup', 'rl', 'chat', 'data', 'gpu', 'resp'], cam: 'all', e: [['self', 'chat', ''], ['sup', 'chat', ''], ['rl', 'chat', '']], t: 'One chatbot, three kinds of learning, plus enormous amounts of data and compute. Responsible AI asks what can go wrong.' }
    ] },
    { key: 'img', name: 'Recognize a photo', steps: [
      { on: ['data', 'sup'], e: [['data', 'sup', 'labeled photos']], t: 'Collect photos with labels: cat, dog, car. Examples with answers mean supervised learning.' },
      { on: ['sup', 'cls'], t: 'The task is classification: pick one label from a fixed list.' },
      { on: ['cls', 'cnn'], e: [['cls', 'cnn', 'model']], t: 'The model: a convolutional neural network (CNN) slides small filters over the image and finds edges, then textures, then parts.' },
      { on: ['cnn', 'tf'], e: [['cnn', 'tf', 'alternative']], t: 'Vision transformers now compete with CNNs when there is plenty of data. Same task, different architecture.' },
      { on: ['cls', 'eval'], e: [['cls', 'eval', 'test accuracy']], t: 'Measure accuracy on photos the model never saw in training. That is the only honest score.' }
    ] },
    { key: 'cust', name: 'Find customer groups', steps: [
      { on: ['data', 'unsup'], e: [['data', 'unsup', 'purchase records']], t: 'Records of what customers bought, with no labels: nobody says which group anyone belongs to.' },
      { on: ['unsup', 'clu', 'km'], e: [['clu', 'km', '']], t: 'Clustering with k-means puts similar customers together, k groups at a time.' },
      { on: ['dimr', 'pca'], e: [['dimr', 'pca', '']], t: 'Principal component analysis (PCA) squeezes many columns into two, so you can plot the groups and check that they make sense.' },
      { on: ['anom', 'unsup'], t: 'The same data can flag customers unlike anyone else: anomaly detection, for example to catch fraud.' }
    ] },
    { key: 't2i', name: 'Text to image', steps: [
      { on: ['tf', 'mm'], e: [['tf', 'mm', 'reads the prompt']], t: 'A transformer turns the text prompt into vectors that the image model can use.' },
      { on: ['self', 'fill', 'diff'], e: [['self', 'diff', 'learn to denoise']], t: 'A diffusion model is trained on images with noise added, to predict that noise. The noisy images supply their own answers, and captions paired with the images teach it to follow a prompt.' },
      { on: ['tf', 'diff', 'mm'], e: [['tf', 'diff', 'guides'], ['diff', 'mm', 'image out']], t: 'To generate, start from pure noise and remove it step by step, steered by the prompt.' },
      { on: ['vae', 'gan', 'diff'], t: 'Earlier routes to new images: variational autoencoders (VAEs) and generative adversarial networks (GANs). Many of today\'s image generators use diffusion.' },
      { on: ['diff', 'resp'], e: [['diff', 'resp', '']], t: 'Generated images raise questions of consent, copyright and deepfakes: responsible AI again.' }
    ] },
    { key: 'game', name: 'Play a board game', steps: [
      { on: ['sym', 'search'], t: 'Game programs began as pure search: look ahead through possible moves. Deep Blue beat the world chess champion in 1997 with search and hand-tuned rules.' },
      { on: ['sup', 'cnn'], e: [['sup', 'cnn', 'expert games']], t: 'AlphaGo (2016) first trained convolutional networks to predict the moves of human experts: supervised learning.' },
      { on: ['rl', 'ctrl', 'cnn'], e: [['rl', 'cnn', 'self-play']], t: 'Then it improved by playing against itself, rewarded for wins: reinforcement learning.' },
      { on: ['cnn', 'search', 'sup', 'rl'], cam: 'all', e: [['cnn', 'search', 'guides the search']], t: 'During a game the networks guide a tree search. Hand-built search and learned networks together beat one of the world\'s best Go players.' }
    ] }
  ];

  // Short step names for the step bar, and the box each path is building toward (tagged "goal" on the map from the first step).
  const STEP_NAMES = {
    build: ['AI', 'Rules', 'Learning', 'How it learns', 'Classical', 'Deep learning', 'Generative', 'LLM apps', 'Underneath', 'Whole map'],
    chat: ['Transformer', 'Pretraining', 'Instruction tuning', 'RLHF', 'Tools', 'All together'],
    img: ['Labeled photos', 'Classification', 'CNN', 'Transformers', 'Test accuracy'],
    cust: ['Unlabeled data', 'k-means', 'PCA', 'Anomalies'],
    t2i: ['Read the prompt', 'Learn to denoise', 'Generate', 'Other routes', 'Responsible use'],
    game: ['Search', 'Expert games', 'Self-play', 'Search + networks']
  };
  const GOAL = { chat: 'chat', img: 'cnn', cust: 'clu', t2i: 'mm' };
  TOURS.forEach(T => { T.goal = GOAL[T.key] || null; T.steps.forEach((st, i) => { st.s = STEP_NAMES[T.key][i]; }); });

  /* ---------------- geometry (pure) ---------------- */
  const cx = n => n.x + n.w / 2, cy = n => n.y + n.h / 2;
  function overlaps(a, b, pad) { pad = pad || 0; return a.x < b.x + b.w + pad && b.x < a.x + a.w + pad && a.y < b.y + b.h + pad && b.y < a.y + a.h + pad; }
  // Flow arrow from node a to node b: leaves and enters through the sides facing each other.
  function edgePath(a, b) {
    const dx = cx(b) - cx(a), dy = cy(b) - cy(a);
    if (Math.abs(dx) > (a.w + b.w) / 2 + 6) {
      const s = Math.sign(dx), x0 = s > 0 ? a.x + a.w : a.x, x1 = s > 0 ? b.x - 4 : b.x + b.w + 4, y0 = cy(a), y1 = cy(b), k = Math.max(40, Math.abs(x1 - x0) * 0.45);
      return `M${x0},${y0} C${x0 + s * k},${y0} ${x1 - s * k},${y1} ${x1},${y1}`;
    }
    // same column: bow out to the right of both boxes, or to the left when there is no room on the right
    const y0 = cy(a), y1 = cy(b), bow = 26 + Math.min(40, Math.abs(dy) * 0.25), xr = Math.max(a.x + a.w, b.x + b.w) + bow;
    if (xr <= VB[2] - 4) return `M${a.x + a.w},${y0} C${xr},${y0} ${xr},${y1} ${b.x + b.w + 4},${y1}`;
    const xl = Math.min(a.x, b.x) - bow;
    return `M${a.x},${y0} C${xl},${y0} ${xl},${y1} ${b.x - 4},${y1}`;
  }
  // Camera: smallest box with the page's aspect that holds the nodes, at most 1.8 times zoomed in.
  function camFor(ids) {
    if (!ids || !ids.length) return VB.slice();
    const ns = ids.map(i => N[i]).filter(Boolean);
    if (!ns.length) return VB.slice();
    let x0 = Math.min(...ns.map(n => n.x)) - 40, x1 = Math.max(...ns.map(n => n.x + n.w)) + 40;
    let y0 = Math.min(...ns.map(n => n.y)) - 46, y1 = Math.max(...ns.map(n => n.y + n.h)) + 34;
    const ar = VB[2] / VB[3];
    let w = Math.max(x1 - x0, (y1 - y0) * ar, VB[2] / 1.8), h = w / ar;
    if (w >= VB[2] * 0.92) return VB.slice();
    let x = (x0 + x1) / 2 - w / 2, y = (y0 + y1) / 2 - h / 2;
    x = Math.max(0, Math.min(VB[2] - w, x)); y = Math.max(0, Math.min(VB[3] - h, y));
    return [x, y, w, h];
  }
  // Section number, title and link for a slug, from the course plan.
  function secInfo(plan, slug) {
    if (!plan) return null;
    for (const ch of plan.chapters) {
      if (!ch.sections) continue;
      const i = ch.sections.findIndex(s => s.slug === slug);
      if (i >= 0) { const num = ch.n + '.' + (i + 1); return { num, title: ch.sections[i].title, href: '#lecture-' + ch.n + '-' + (i + 1), ready: (plan.ready || []).includes(num) }; }
    }
    return null;
  }
  W.c1alib = { VB, REG, N, INFO, TOURS, STEP_NAMES, GOAL, KIDS, PARENT, REL, overlaps, edgePath, camFor, secInfo };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.3 });
    io.observe(el);
    return io;
  }
  let ICON = null;
  function icons() {
    if (ICON) return ICON;
    ICON = {};
    const I = root.COURSE_ICONS;
    if (I && I.groups) I.groups.forEach(g => g[2].forEach(e => { if (!(e[0] in ICON)) ICON[e[0]] = e[2]; }));
    return ICON;
  }

  if (!document.getElementById('c1d-style')) {
    const st = document.createElement('style'); st.id = 'c1d-style';
    st.textContent = `
.c1d-wrap { padding: .6em .7em .7em; display: grid; gap: .5em; grid-template-columns: minmax(0, 1fr); grid-template-areas: "tours" "map" "steps" "bar"; }
.c1d-tours { grid-area: tours; } .c1d-mapwrap { grid-area: map; } .c1d-bar { grid-area: bar; }
.c1d-steps { grid-area: steps; height: 2.1em; display: flex; align-items: center; gap: .5em; font: 600 .78em var(--ui); color: var(--ink-2); }
.c1d-steps .cnt { flex: none; color: var(--ink); white-space: nowrap; }
.c1d-steps .hint { font-weight: 500; }
.c1d-steps ol { list-style: none; margin: 0; padding: 0; display: flex; align-items: center; flex: 1; min-width: 0; overflow: hidden; }
.c1d .c1d-steps ol, .c1d .c1d-steps ol li { font: inherit; line-height: 1.2; }   /* beats the page's .unit li reading font */
.c1d-steps li { display: flex; align-items: center; flex: 0 0 auto; margin: 0; }
.c1d-steps li + li::before { content: ""; flex: 0 0 auto; width: 1.1em; min-width: .5em; height: 2px; margin: 0 .25em; background: var(--line); }
.c1d-steps li.done + li::before, .c1d-steps li.cur::before { background: var(--p-blue); }
.c1d-steps button { display: flex; align-items: center; gap: .3em; border: 0; background: none; padding: .15em .1em; cursor: pointer; color: var(--ink-2); font: inherit; border-radius: 6px; }
.c1d-steps button i { flex: none; width: 1.7em; height: 1.7em; border-radius: 50%; border: 1.5px solid var(--line); display: grid; place-items: center; font-style: normal; background: var(--surface); }
.c1d-steps button span { white-space: nowrap; }
.c1d-steps .done i { background: var(--p-blue-soft); border-color: var(--p-blue); color: var(--p-blue); }
.c1d-steps .cur i { background: var(--p-blue); border-color: var(--p-blue); color: var(--surface); }
.c1d-steps .cur span { color: var(--ink); }
.c1d-steps li.last i { border-color: var(--maroon-ink); border-width: 2px; }
.c1d-steps button:hover span, .c1d-steps button:focus-visible span { text-decoration: underline; }
.c1d-steps.tight li:not(.cur):not(.last) span, .c1d-steps.tighter li:not(.cur) span { display: none; }
.c1d-steps.tight li + li::before { width: .7em; }
.c1d-steps .mini { display: none; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.c1d-steps.tiny ol { display: none; } .c1d-steps.tiny .mini { display: block; }
.c1d-map .gl rect { fill: var(--maroon-ink); }
.c1d-map .gl text { font: 700 9.5px var(--ui); fill: var(--surface); letter-spacing: .04em; text-transform: uppercase; }
.c1d-mapwrap { overflow-x: auto; border-radius: 8px; }
.c1d-map { width: 100%; height: auto; display: block; user-select: none; -webkit-user-select: none; }
@media (max-width: 760px) { .c1d-map { min-width: 40em; } }
html.slides .c1d-map { max-height: 31em; }
.c1d .p-maroon { --pc: var(--maroon-ink); --ps: var(--maroon-soft); }
.c1d-map .rg { fill: color-mix(in srgb, var(--pc) 7%, var(--surface)); stroke: var(--pc); stroke-width: 1.6; transition: opacity .45s; }
.c1d-map .nd { cursor: pointer; transition: opacity .35s; outline: none; }
.c1d-map .nd .bx { fill: var(--ps); stroke: var(--pc); stroke-width: 1.5; transition: stroke-width .2s; }
.c1d-map .nd.chip .bx { fill: var(--surface); stroke-width: 1.1; }
.c1d-map .nd .hit { fill: transparent; }
.c1d-map .nd text { fill: var(--ink); font-family: var(--ui); pointer-events: none; }
.c1d-map .nd .l { font-weight: 700; font-size: 13px; }
.c1d-map .nd.leaf .l { font-size: 12px; }
.c1d-map .nd.chip .l { font-weight: 600; font-size: 10.5px; fill: var(--ink-2); }
.c1d-map .nd .s { font-size: 10.5px; fill: var(--ink-2); }
.c1d-map .nd.title .l { font: 600 15px var(--head); letter-spacing: .07em; text-transform: uppercase; fill: var(--pc); }
.c1d-map .nd.cap .l { font: 600 11px var(--head); letter-spacing: .08em; text-transform: uppercase; fill: var(--pc); }
.c1d-map .colcap { font: 600 11px var(--head); letter-spacing: .08em; text-transform: uppercase; fill: var(--ink-2); }
.c1d-map .ic { fill: none; stroke: var(--pc); stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; overflow: visible; pointer-events: none; }
.c1d-map .ic .i-f { fill: var(--pc); stroke: none; }
.c1d-map .ic .i-s { fill: color-mix(in srgb, var(--pc) 22%, transparent); }
.c1d-map .ic .i-d { stroke-dasharray: 2 2.2; }
.c1d-map .nd:hover .bx, .c1d-map .nd:focus-visible .bx { stroke-width: 2.6; }
.c1d-map .nd:focus-visible .hit { stroke: var(--ink); stroke-width: 1.5; stroke-dasharray: 3 2; }
.c1d-map.focus .nd { opacity: .2; }
.c1d-map.focus .nd.on { opacity: 1; }
.c1d-map .nd.on .bx { stroke-width: 3; }
.c1d-map .nd.sel .bx { stroke-width: 3.4; fill: color-mix(in srgb, var(--pc) 30%, var(--surface)); }
.c1d-map .nd.hid, .c1d-map .rg.hid, .c1d-map .colcap.hid { opacity: 0; pointer-events: none; }
.c1d-map .fl path { fill: none; stroke: var(--maroon-ink); stroke-width: 2.6; stroke-dasharray: 7 5; animation: c1d-march .9s linear infinite; }
.c1d-map .fl text { font: 700 11px var(--ui); fill: var(--maroon-ink); }
.c1d-map .fl rect { fill: var(--surface); stroke: var(--maroon-ink); stroke-width: 1; }
@keyframes c1d-march { to { stroke-dashoffset: -24; } }
@media (prefers-reduced-motion: reduce) { .c1d-map .fl path { animation: none; } .c1d-map .rg, .c1d-map .nd { transition: none; } }
.c1d-tours { display: flex; flex-wrap: wrap; gap: .35em; }
.c1d-tours button { font: 600 .8em var(--ui); padding: .35em .7em; border-radius: 999px; border: 1.5px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c1d-tours button.on { background: var(--p-blue); border-color: var(--p-blue); color: var(--surface); }
.c1d-bar { display: grid; grid-template-columns: 1fr; gap: .45em; }
.c1d-cap { font: 400 .88em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .5em .75em; height: 8.6em; overflow-y: auto; }
.c1d-cap .lks { list-style: none; margin: .25em 0 0; padding: 0; display: grid; gap: .2em; align-content: start; font: 400 .94em/1.4 var(--ui); }
.c1d-bar { container-type: inline-size; }
@container (min-width: 46em) { .c1d-cap .cd { display: grid; grid-template-columns: 1fr 1.1fr; gap: .4em 1.1em; } .c1d-cap .cd .lks { margin-top: 0; } }
.c1d-cap .lks li { padding-left: .7em; border-left: 3px solid var(--maroon-ink); font: inherit; margin: 0; }
.c1d-cap .lks b { color: var(--maroon-ink); margin-right: .3em; }
.c1d-cap b { color: var(--ink); }
.c1d-cap .k { font: 700 .78em var(--ui); color: var(--p-blue); letter-spacing: .04em; margin-right: .5em; }
.c1d-cap .secs { display: block; margin-top: .2em; font-size: .92em; }
.c1d-cap .soon { color: var(--ink-2); }
.c1d-bar .btns { margin: 0; flex-wrap: wrap; justify-content: flex-end; }
html.slides .c1d-wrap { grid-template-columns: minmax(0, 1fr) 13.5em; grid-template-rows: auto 1fr auto; grid-template-areas: "map tours" "map bar" "steps bar"; align-items: start; }
html.slides .c1d-tours { flex-direction: column; align-items: stretch; }
html.slides .c1d-tours button { text-align: left; font-size: .74em; }
html.slides .c1d-bar { grid-template-columns: 1fr; }
html.slides .c1d-cap { height: 12.5em; font-size: .74em; }
html.slides .c1d-bar .btns { display: grid; grid-template-columns: 1fr 1fr; gap: .3em; }
html.slides .c1d-bar .btns .btn { font-size: .78em; }
@media (max-width: 640px) { .c1d-cap { height: 11em; } }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c1atlas: the AI landscape on one map
     ==================================================================== */
  W.c1atlas = function (el) {
    const id = 'c1d' + (++uid), I = icons();
    const regSvg = Object.entries(REG).map(([k, [x, y, w, h, c]]) => `<rect class="rg ${c}" data-r="${k}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${k === 'ai' ? 18 : 16}"/>`).join('');
    const icon = (key, x, y, s) => I[key] ? `<svg class="ic" x="${x}" y="${y}" width="${s}" height="${s}" viewBox="0 0 24 24" aria-hidden="true">${I[key]}</svg>` : '';
    const nodeSvg = Object.values(N).map(n => {
      const lab = esc(n.label), aria = esc((INFO[n.id] || [n.label])[0]);
      let body = '';
      if (n.k === 'title') body = `${icon(n.ic, n.x, n.y + 2, 22)}<text class="l" x="${n.x + 28}" y="${n.y + 19}">${lab}</text>`;
      else if (n.k === 'cap') body = `<text class="l" x="${n.x + 2}" y="${n.y + 12}">${lab}</text>`;
      else if (n.k === 'chip') body = `<rect class="bx" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="${n.h / 2}"/><text class="l" x="${cx(n)}" y="${n.y + 14}" text-anchor="middle">${lab}</text>`;
      else if (n.k === 'leaf') body = `<rect class="bx" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="8"/>${icon(n.ic, n.x + 7, n.y + 6, 18)}<text class="l" x="${n.x + 31}" y="${n.y + 19.5}">${lab}</text>`;
      else body = `<rect class="bx" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="10"/>${icon(n.ic, n.x + 7, n.y + 11, 21)}<text class="l" x="${n.x + 34}" y="${n.y + 19}">${lab}</text><text class="s" x="${n.x + 34}" y="${n.y + 34}">${esc(n.sub)}</text>`;
      return `<g class="nd ${n.k} ${n.c}" data-n="${n.id}" tabindex="0" role="button" aria-label="${aria}"><rect class="hit" x="${n.x - 2}" y="${n.y - 2}" width="${n.w + 4}" height="${n.h + 4}" rx="8"/>${body}</g>`;
    }).join('');
    el.classList.add('c1d');
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'The AI landscape on one map')}</b><span class="mini">pick a path, or click any box</span></div>
      <div class="c1d-wrap">
        <div class="c1d-tours" role="group" aria-label="Guided paths">${TOURS.map((t, i) => `<button type="button" data-t="${i}">${esc(t.name)}</button>`).join('')}</div>
        <div class="c1d-mapwrap"><svg class="c1d-map" viewBox="${VB.join(' ')}" role="group" aria-label="Map of artificial intelligence. Symbolic AI and machine learning sit inside AI; inside machine learning are the kinds of learning, classical models and deep learning; inside deep learning are the architectures and generative AI; data, compute, evaluation and responsible AI lie underneath.">
          <defs><marker id="${id}ar" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--maroon-ink)"/></marker></defs>
          <g class="rgs">${regSvg}</g>
          <text class="colcap" data-c="sup" x="184" y="92">How it learns</text>
          <text class="colcap" data-c="data" x="22" y="532">Underneath it all</text>
          <g class="nds">${nodeSvg}</g>
          <g class="gls"></g>
          <g class="fls"></g>
        </svg></div>
        <div class="c1d-steps"></div>
        <div class="c1d-bar"><div class="c1d-cap" aria-live="polite"></div>
          <div class="btns"><button class="btn" data-a="prev" aria-label="Previous step">Back</button><button class="btn" data-a="next">Next</button><button class="btn primary" data-a="play">Play</button><button class="btn" data-a="all">Whole map</button></div></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('.c1d-map'), cap = $('.c1d-cap'), fls = $('.fls'), gls = $('.gls'), stepsEl = $('.c1d-steps');
    const nodes = {}; el.querySelectorAll('.nd').forEach(g => { nodes[g.dataset.n] = g; });
    const regs = {}; el.querySelectorAll('.rg').forEach(r => { regs[r.dataset.r] = r; });
    const caps = [...el.querySelectorAll('.colcap')];
    let tour = 0, step = -1, timer = 0, seen = null, vis = null, camRaf = 0, cam = VB.slice(), camTo = VB.slice(), sel = null, shownNow = null;

    function setCam(box, instant) {
      cancelAnimationFrame(camRaf);
      camTo = box.slice(); focusable();
      const from = cam.slice(), to = box.slice(), t0 = performance.now(), dur = instant || reduced() ? 0 : 750;
      const ease = u => u < .5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      const f = ts => {
        const u = dur ? Math.min(1, (ts - t0) / dur) : 1, e = ease(u);
        cam = from.map((v, i) => v + (to[i] - v) * e);
        svg.setAttribute('viewBox', cam.map(v => v.toFixed(1)).join(' '));
        if (u < 1) camRaf = requestAnimationFrame(f);
      };
      if (!dur) f(t0); else camRaf = requestAnimationFrame(f);
    }
    // On a narrow screen the map scrolls sideways: bring the boxes in focus into view.
    function reveal(ids, box) {
      const wrap = $('.c1d-mapwrap');
      if (!ids.length || wrap.scrollWidth <= wrap.clientWidth + 2) return;
      const ns = ids.map(k => N[k]).filter(Boolean), mid = (Math.min(...ns.map(n => n.x)) + Math.max(...ns.map(n => n.x + n.w))) / 2;
      const px = (mid - box[0]) / box[2] * svg.clientWidth;
      wrap.scrollTo({ left: Math.max(0, px - wrap.clientWidth / 2), behavior: reduced() ? 'auto' : 'smooth' });
    }
    // Only boxes that are revealed and inside the camera's frame take keyboard focus; unrevealed ones are hidden from screen readers.
    function focusable() {
      const [bx, by, bw, bh] = camTo;
      Object.entries(nodes).forEach(([k, g]) => {
        const n = N[k], hid = shownNow ? !shownNow.has(k) : false, out = n.x + n.w < bx || n.x > bx + bw || n.y + n.h < by || n.y > by + bh;
        g.setAttribute('tabindex', hid || out ? '-1' : '0');
        if (hid) g.setAttribute('aria-hidden', 'true'); else g.removeAttribute('aria-hidden');
      });
    }
    function drawFlows(list) {
      fls.innerHTML = (list || []).map(([a, b, l]) => {
        const d = edgePath(N[a], N[b]);
        return `<g class="fl"><path d="${d}" marker-end="url(#${id}ar)"/>${l ? `<g class="fll" data-l="${esc(l)}"><rect rx="6"/><text text-anchor="middle">${esc(l)}</text></g>` : ''}</g>`;
      }).join('');
      fls.querySelectorAll('.fl').forEach(g => {     // put each label at the middle of its arrow
        const p = g.querySelector('path'), lab = g.querySelector('.fll');
        if (!lab) return;
        const L = p.getTotalLength ? p.getTotalLength() : 0;
        if (L < 110) { lab.remove(); return; }    // too short for a label: it would cover the boxes (the card explains it)
        const q = L ? p.getPointAtLength(L / 2) : { x: 0, y: 0 }, t = lab.querySelector('text');
        const w = esc(lab.dataset.l).length * 6.3 + 14;
        t.setAttribute('x', q.x); t.setAttribute('y', q.y + 4);
        const r = lab.querySelector('rect'); r.setAttribute('x', q.x - w / 2); r.setAttribute('y', q.y - 9); r.setAttribute('width', w); r.setAttribute('height', 18);
      });
    }
    function shownSet(t, s) {          // nodes visible at step s of path t (the build path reveals; the others show all)
      if (TOURS[t].key !== 'build' || s < 0) return null;
      const set = new Set();
      TOURS[t].steps.slice(0, s + 1).forEach(st => (st.add || []).forEach(k => set.add(k)));
      return set;
    }
    function paint(on, flows, shown) {
      const onSet = new Set(on || []);
      svg.classList.toggle('focus', onSet.size > 0);
      Object.entries(nodes).forEach(([k, g]) => {
        g.classList.toggle('on', onSet.has(k));
        g.classList.toggle('sel', k === sel);
        g.classList.toggle('hid', shown ? !shown.has(k) : false);
      });
      shownNow = shown; focusable();
      Object.entries(regs).forEach(([k, r]) => r.classList.toggle('hid', shown ? !shown.has(k) : false));
      caps.forEach(c => c.classList.toggle('hid', shown ? !shown.has(c.dataset.c) : false));
      drawFlows(flows);
    }
    function secLinks(slugs) {
      const out = slugs.map(s => secInfo(root.COURSE_PLAN, s)).filter(Boolean);
      if (!out.length) return '';
      return '<span class="secs">In the course: ' + out.map(s => s.ready ? `<a href="${s.href}">${s.num} ${esc(s.title)}</a>` : `<span class="soon">${s.num} ${esc(s.title)} (coming soon)</span>`).join(' · ') + '</span>';
    }
    function showStep(s) {
      const T = TOURS[tour];
      step = Math.max(-1, Math.min(T.steps.length - 1, s)); sel = null;
      el.querySelectorAll('.c1d-tours button').forEach((b, i) => { b.classList.toggle('on', i === tour); b.setAttribute('aria-pressed', i === tour); });
      stepBar(); goalTag(T.goal);
      if (step < 0) { paint([], [], shownSet(tour, 0)); cap.innerHTML = `<span class="k">${esc(T.name)}</span>${T.steps.length} steps, ending at ${esc(T.steps[T.steps.length - 1].s)}. Press Next or Play.`; setCam(VB); syncBtns(); return; }
      const st = T.steps[step];
      paint(st.on, st.e, shownSet(tour, step));
      cap.innerHTML = `<span class="k">${esc(T.name)} · ${step + 1}/${T.steps.length}</span>${esc(st.t)}`;
      const focus = Array.isArray(st.cam) ? st.cam : [...(st.on || []), ...(st.e || []).flatMap(e => [e[0], e[1]])], box = st.cam === 'all' ? VB : camFor(focus);
      setCam(box); reveal(st.on && st.on.length ? st.on : focus, box);
      syncBtns();
    }
    // The step bar: every step of the path by name, done / current / to come; click a step to jump to it.
    function stepBar() {
      const T = TOURS[tour], n = T.steps.length;
      const mini = `<span class="mini">${step >= 0 ? esc(T.steps[step].s) + ' · ' : ''}last: ${esc(T.steps[n - 1].s)}</span>`;
      stepsEl.innerHTML = `<span class="cnt">${step >= 0 ? `Step ${step + 1} of ${n}` : `${n} steps`}</span>${mini}<ol>` + T.steps.map((st, i) =>
        `<li class="${i < step ? 'done' : i === step ? 'cur' : ''}${i === n - 1 ? ' last' : ''}"><button type="button" data-s="${i}" title="${i === n - 1 ? 'Last step: ' : ''}${esc(st.s)}"${i === step ? ' aria-current="step"' : ''}><i>${i + 1}</i><span>${esc(st.s)}</span></button></li>`).join('') + '</ol>';
      stepsEl.querySelectorAll('button').forEach(b => b.addEventListener('click', () => { stop(); showStep(+b.dataset.s); }));
      fitSteps();
    }
    // when the names do not all fit, show only the current and last step names (then only the current one)
    function fitSteps() {
      const ol = stepsEl.querySelector('ol');
      if (!ol || !el.offsetParent) return;
      const over = () => ol.scrollWidth > ol.clientWidth + 1;
      stepsEl.classList.remove('tight', 'tighter', 'tiny');
      if (over()) { stepsEl.classList.add('tight'); if (over()) { stepsEl.classList.add('tighter'); if (over()) stepsEl.classList.add('tiny'); } }
    }
    function stepHint() { stepsEl.classList.remove('tight', 'tighter', 'tiny'); stepsEl.innerHTML = '<span class="hint">Pick a path above to follow it step by step.</span>'; goalTag(null); }
    // "Goal" tag on the box a path is building toward
    function goalTag(k) {
      if (!k || !N[k]) { gls.innerHTML = ''; return; }
      const n = N[k], w = 40, x = n.x + n.w - w - 6, y = n.y - 8;
      gls.innerHTML = `<g class="gl"><rect x="${x}" y="${y}" width="${w}" height="15" rx="7.5"/><text x="${x + w / 2}" y="${y + 11}" text-anchor="middle">goal</text></g>`;
    }
    function syncBtns() {
      const T = TOURS[tour];
      $('[data-a=prev]').disabled = step <= 0;
      $('[data-a=next]').disabled = step >= T.steps.length - 1;
      $('[data-a=play]').textContent = timer ? 'Pause' : (step >= T.steps.length - 1 ? 'Replay' : 'Play');
    }
    function stop() { clearInterval(timer); timer = 0; syncBtns(); }
    function play() {
      if (timer) { stop(); return; }
      const T = TOURS[tour];
      if (reduced()) { showStep(T.steps.length - 1); return; }
      if (step >= T.steps.length - 1) step = -1;
      const resume = step >= 0;        // after Pause, wait a full beat before the next step
      timer = setInterval(() => {
        if (!el.offsetParent || document.hidden) { stop(); return; }
        if (step >= TOURS[tour].steps.length - 1) stop(); else showStep(step + 1);
      }, TOURS[tour].key === 'build' ? 3200 : 4200);
      if (resume) syncBtns(); else showStep(step + 1);
    }
    function wholeMap() {
      stop(); sel = null; step = TOURS[tour].steps.length;
      paint([], [], null); setCam(VB); $('.c1d-mapwrap').scrollLeft = 0; stepHint();
      el.querySelectorAll('.c1d-tours button').forEach(b => { b.classList.remove('on'); b.setAttribute('aria-pressed', 'false'); });
      cap.innerHTML = '<span class="k">The whole map</span>Click any box to see what it is, what it connects to, and where the course teaches it. Or pick a path above.';
      $('[data-a=prev]').disabled = true; $('[data-a=next]').disabled = true; $('[data-a=play]').textContent = 'Play';
    }
    function pick(k) {
      stop(); sel = k;
      const info = INFO[k] || [N[k].label, '', []];
      // light the box, its parent, its own members, and the boxes it is linked to; draw and explain those links
      const rels = REL.filter(r => r[0] === k || r[1] === k);
      const on = new Set([k, ...(KIDS[k] || []), ...rels.flatMap(r => [r[0], r[1]])]);
      if (PARENT[k]) on.add(PARENT[k]);
      paint([...on], rels.map(r => [r[0], r[1], r[2]]), null); stepHint();
      nodes[k].classList.add('sel'); setCam(VB); reveal([k], VB);
      const name = i => esc(N[i].label);
      const links = rels.length ? '<ul class="lks">' + rels.map(r => `<li><b>${r[0] === k ? '→ ' + name(r[1]) : '← ' + name(r[0])}</b>${esc(r[3])}</li>`).join('') + '</ul>' : '';
      cap.innerHTML = `<div class="cd"><div><b>${esc(info[0])}</b>. ${esc(info[1])}${secLinks(info[2])}</div>${links}</div>`;
      cap.scrollTop = 0;
      el.querySelectorAll('.c1d-tours button').forEach(b => { b.classList.remove('on'); b.setAttribute('aria-pressed', 'false'); });
      step = TOURS[tour].steps.length; $('[data-a=prev]').disabled = true; $('[data-a=next]').disabled = true; $('[data-a=play]').textContent = 'Play';
    }
    Object.entries(nodes).forEach(([k, g]) => {
      g.addEventListener('click', () => pick(k));
      g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); e.stopPropagation(); pick(k); } });   // stop: Space would also turn the slide
    });
    el.querySelectorAll('.c1d-tours button').forEach(b => b.addEventListener('click', () => {
      stop(); tour = +b.dataset.t;
      if (reduced()) showStep(0); else { showStep(-1); play(); }    // reduced motion: start at step 1 and let Next step through
    }));
    // In slides Space turns the page; on this widget's buttons let it press the button instead.
    el.addEventListener('keydown', e => { if (e.key === ' ' && e.target.closest && e.target.closest('button')) e.stopPropagation(); });
    $('[data-a=prev]').onclick = () => { stop(); showStep(step - 1); };
    $('[data-a=next]').onclick = () => { stop(); if (step >= TOURS[tour].steps.length) step = -1; showStep(step + 1); };
    $('[data-a=play]').onclick = () => { if (step >= TOURS[tour].steps.length) step = -1; play(); };
    $('[data-a=all]').onclick = wholeMap;
    wholeMap();
    let touched = false;                     // the reader already used the map: do not start the build path over it
    el.addEventListener('pointerdown', () => { touched = true; }, true); el.addEventListener('keydown', () => { touched = true; }, true);
    // First show the whole map for a few seconds, then play the build path (unless the reader has used the map by then).
    let inView = !('IntersectionObserver' in root), hold = 0;
    seen = whenSeen(el, () => {
      if (reduced() || touched) return;
      hold = setTimeout(() => { hold = 0; if (!touched && inView && el.offsetParent && !document.hidden) { tour = 0; showStep(-1); play(); } }, 5000);
    });
    if ('IntersectionObserver' in root) {     // pause a playing path when it scrolls out of view
      vis = new IntersectionObserver(es => { inView = es.some(e => e.isIntersecting); if (timer && !inView) stop(); }, { threshold: 0 });
      vis.observe(el);
    }
    return {
      redraw() { fitSteps(); }, onSlide() { fitSteps(); },
      beforePrint() { clearTimeout(hold); hold = 0; if (timer || shownNow) wholeMap(); },    // on paper: the whole map, not a half-built one
      destroy() { stop(); clearTimeout(hold); cancelAnimationFrame(camRaf); seen && seen.disconnect(); vis && vis.disconnect(); }
    };
  };
})();
