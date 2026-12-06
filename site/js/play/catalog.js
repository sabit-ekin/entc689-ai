/* Playgrounds catalog: every lab on the Playgrounds tab (#playgrounds), in gallery order.
   slug     the lab's address (#play-slug) and its files js/play/<slug>-algo.js (pure algorithms, tested in node by
            tools/check_playgrounds.py) and js/play/<slug>.js (the page)
   ready    false shows the card as "coming soon"
   topic    one of TOPICS (the gallery filter)
   methods  what the lab covers (chips on the card, and the search index)
   notes    sections of the course notes that teach these methods (pids like '4.5')
   thumb    a small inline SVG (viewBox 0 0 160 96) drawn with the palette tokens */
(function () {
  const v = n => `var(--p-${n})`, s = n => `var(--p-${n}-soft)`;
  const dots = (pts, c, r) => pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${r || 3.6}" fill="${v(c)}"/>`).join('');
  const sq = (pts, c) => pts.map(([x, y]) => `<rect x="${x - 3.2}" y="${y - 3.2}" width="6.4" height="6.4" fill="${v(c)}"/>`).join('');
  const svg = b => `<svg viewBox="0 0 160 96" aria-hidden="true">${b}</svg>`;

  window.PG_TOPICS = [
    ['supervised', 'Supervised learning'], ['optimization', 'Optimization'], ['unsupervised', 'Unsupervised learning'],
    ['deep', 'Deep learning'], ['rl', 'Reinforcement learning and search'], ['generative', 'Generative models'],
    ['language', 'Language models'], ['probability', 'Probability and Bayesian methods']
  ];

  window.PG_CATALOG = [
    { slug: 'classify', ready: true, topic: 'supervised', title: 'Classifier studio', uses: ['data', 'classify-views'],
      blurb: 'Draw two or three classes, or bring your own table, then compare ten classifiers on the same points. Click any point or any place on the plane and the Inspector shows exactly why the model decided as it did; five explain modes add a block diagram of each method, the evidence behind a prediction, a step-by-step replay, a map of the methods, a two-method showdown and a guessing game.',
      methods: ['logistic regression', 'k-nearest neighbors', 'naive Bayes', 'LDA', 'QDA', 'decision tree', 'random forest', 'AdaBoost', 'gradient boosting', 'linear SVM', 'kernel SVM'],
      notes: ['4.3', '4.7', '4.8', '4.9', '4.10', '4.11'],
      thumb: svg(`<rect width="160" height="96" fill="${s('blue')}"/><path d="M0 0H92C70 30 98 60 74 96H0Z" fill="${s('orange')}"/><path d="M92 0C70 30 98 60 74 96" fill="none" stroke="${v('slate')}" stroke-width="2"/>` + dots([[24, 20], [40, 44], [18, 62], [52, 74], [34, 84], [56, 26]], 'orange') + sq([[110, 18], [128, 40], [104, 58], [138, 72], [118, 84], [146, 26]], 'blue') + `<circle cx="56" cy="26" r="7" fill="none" stroke="${v('purple')}" stroke-width="1.6"/>`) },

    { slug: 'optimize', ready: true, topic: 'optimization', title: 'Optimizer arena',
      blurb: 'Race gradient descent, momentum, Nesterov, AdaGrad, RMSProp, Adam and Newton\'s method across famous loss surfaces in 2-D and 3-D. Click any step to see the update with its numbers. Three modes look inside one update as a block diagram, replay it box by box, or ask you to guess the winner before the race.',
      methods: ['gradient descent', 'stochastic gradient descent', 'momentum', 'Nesterov', 'AdaGrad', 'RMSProp', 'Adam', 'Newton\'s method'],
      notes: ['4.2', '7.2', '7.6', '7.7'],
      thumb: svg(`<rect width="160" height="96" fill="${s('teal')}"/>` + [42, 32, 23, 14, 6].map((r, i) => `<ellipse cx="104" cy="54" rx="${r * 1.6}" ry="${r}" fill="none" stroke="${v('teal')}" stroke-opacity="${0.35 + i * 0.12}" stroke-width="1.4"/>`).join('') + `<polyline points="18,14 40,46 52,22 66,52 76,38 88,56 98,50 104,54" fill="none" stroke="${v('orange')}" stroke-width="2.2"/><polyline points="18,14 50,30 76,44 96,52 104,54" fill="none" stroke="${v('purple')}" stroke-width="2.2"/><circle cx="104" cy="54" r="3.5" fill="${v('gold')}"/>`) },

    { slug: 'neural', ready: true, topic: 'deep', title: 'Neural network lab', uses: ['data'],
      blurb: 'Build a network layer by layer and train it in your browser, on the given data or your own table. Click a neuron to see what it has learned, click a connection to see its weight and gradient, and watch backpropagation one step at a time. Three modes add a block diagram of the forward pass, backpropagation replayed step by step, and a guessing game.',
      methods: ['multilayer perceptron', 'activations', 'initialization', 'backpropagation', 'L2 and dropout', 'SGD, momentum and Adam', 'vanishing gradients'],
      notes: ['6.2', '6.3', '7.1', '7.4', '7.5', '8.1'],
      thumb: svg(`<rect width="160" height="96" fill="${s('purple')}"/>` + (() => { let o = ''; const L = [[30, [24, 48, 72]], [80, [16, 38, 58, 80]], [130, [36, 60]]]; for (let i = 0; i < 2; i++) for (const a of L[i][1]) for (const b of L[i + 1][1]) o += `<line x1="${L[i][0]}" y1="${a}" x2="${L[i + 1][0]}" y2="${b}" stroke="${v(i ? 'orange' : 'blue')}" stroke-opacity=".55" stroke-width="1.4"/>`; L.forEach(([x, ys], i) => ys.forEach(y => (o += `<circle cx="${x}" cy="${y}" r="7" fill="${v(['blue', 'purple', 'orange'][i])}"/>`))); return o; })()) },

    { slug: 'cluster', ready: true, topic: 'unsupervised', title: 'Clustering lab', uses: ['data'],
      blurb: 'Run k-means, Gaussian mixtures, DBSCAN (density-based clustering), agglomerative clustering, mean shift and spectral clustering on the same points, step by step. Click a point to see its distances, responsibilities or neighborhood, or load your own table. Four modes show why a point is in its cluster, replay each method step by step, pit two methods against each other and ask you to guess first.',
      methods: ['k-means', 'k-means++', 'Gaussian mixture (EM)', 'DBSCAN', 'agglomerative', 'mean shift', 'spectral clustering', 'silhouette and adjusted Rand index'],
      notes: ['5.1', '5.2', '5.3', '5.4'],
      thumb: svg(`<rect width="160" height="96" fill="${s('gold')}"/><ellipse cx="44" cy="40" rx="26" ry="18" fill="${s('blue')}" stroke="${v('blue')}" stroke-width="1.4"/><ellipse cx="112" cy="58" rx="30" ry="20" fill="${s('rose')}" stroke="${v('rose')}" stroke-width="1.4"/>` + dots([[34, 36], [48, 44], [56, 34], [40, 48], [30, 42]], 'blue', 3) + dots([[100, 56], [118, 50], [124, 66], [108, 66], [130, 56]], 'rose', 3) + `<path d="M44 40l-4-4m4 4l4-4m-4 4l-4 4m4-4l4 4" stroke="${v('ink')}" stroke-width="2"/>`) },

    { slug: 'dimred', ready: true, topic: 'unsupervised', title: 'Dimensionality reduction lab', uses: ['data'],
      blurb: 'Unroll a Swiss roll and squeeze digits into two dimensions with principal component analysis (PCA), multidimensional scaling (MDS), Isomap and t-SNE (t-distributed stochastic neighbor embedding) side by side. Brush a neighborhood and see which neighbors each method keeps, loses or invents, or load your own table. Four modes open each method as a block diagram, replay it step by step, pit two methods against each other and ask you to guess which keeps the most neighbors.',
      methods: ['PCA', 'SVD reconstruction', 'MDS', 'Isomap', 't-SNE'],
      notes: ['5.6', '5.7'],
      thumb: svg(`<rect width="160" height="96" fill="${s('green')}"/><path d="M22 70C10 40 40 14 62 30S58 70 40 58" fill="none" stroke="${v('purple')}" stroke-width="7" stroke-opacity=".7"/><path d="M78 48h16" stroke="${v('ink')}" stroke-width="2"/><path d="M90 43l6 5-6 5" fill="none" stroke="${v('ink')}" stroke-width="2"/><rect x="104" y="40" width="44" height="16" rx="3" fill="url(#)" /><g>${[0, 1, 2, 3, 4, 5].map(i => `<rect x="${104 + i * 7.3}" y="40" width="7.3" height="16" fill="${['var(--p-blue)', 'var(--p-teal)', 'var(--p-green)', 'var(--p-gold)', 'var(--p-orange)', 'var(--p-rose)'][i]}"/>`).join('')}</g>`) },

    { slug: 'rl', ready: true, topic: 'rl', title: 'Grid world lab',
      blurb: 'Paint walls, traps, wind and rewards, then watch value iteration, policy iteration, Monte Carlo, SARSA (state, action, reward, state, action), Q-learning and Dyna-Q solve it. Click a cell to see its Bellman backup with the numbers. Four modes add the backup as a block diagram, a step-by-step replay, a two-method showdown and a game: guess the learned arrow.',
      methods: ['value iteration', 'policy iteration', 'Monte Carlo control', 'SARSA', 'Q-learning', 'expected SARSA', 'Dyna-Q', 'policy evaluation'],
      notes: ['10.1', '10.2', '10.3'],
      thumb: svg(`<rect width="160" height="96" fill="${s('slate')}"/>` + (() => { let o = ''; for (let i = 0; i < 8; i++) for (let j = 0; j < 4; j++) { const t = (i + (3 - j)) / 10; o += `<rect x="${8 + i * 18}" y="${6 + j * 21}" width="17" height="20" fill="${v('teal')}" fill-opacity="${0.15 + 0.7 * t}"/>`; } return o; })() + `<rect x="62" y="27" width="17" height="41" fill="${v('slate')}"/><rect x="134" y="6" width="17" height="20" fill="${v('gold')}"/><path d="M20 80h14m-4-4 4 4-4 4M44 80V66m-4 4 4-4 4 4" stroke="${v('ink')}" stroke-width="2" fill="none"/>`) },

    { slug: 'search', ready: true, topic: 'rl', title: 'Search and planning lab',
      blurb: 'Draw a maze, place weights and mud, and race breadth-first, depth-first, uniform-cost, greedy best-first and A* search. Edit the heuristic and watch the frontier change; click a cell to see its f = g + h. A game-tree mode shows minimax and alpha-beta pruning. Four modes explain why each cell is expanded, replay the search step by step, race two searches on one maze and ask you to guess the next cell.',
      methods: ['breadth-first search', 'depth-first search', 'uniform-cost search', 'greedy best-first', 'A*', 'weighted A*', 'bidirectional BFS', 'minimax', 'alpha-beta pruning'],
      notes: ['1.1'],
      thumb: svg(`<rect width="160" height="96" fill="${s('orange')}"/>` + (() => { let o = ''; for (let i = 0; i < 10; i++) for (let j = 0; j < 6; j++) { const d = Math.hypot(i - 1, j - 4); if (d < 5.5) o += `<rect x="${6 + i * 15}" y="${4 + j * 15}" width="14" height="14" fill="${v(d < 3.6 ? 'gold' : 'orange')}" fill-opacity="${d < 3.6 ? 0.45 : 0.3}"/>`; } return o; })() + `<polyline points="20,71 35,71 50,56 65,41 95,41 125,26 140,11" fill="none" stroke="${v('purple')}" stroke-width="3"/><circle cx="20" cy="71" r="5" fill="${v('green')}"/><circle cx="140" cy="11" r="5" fill="${v('rose')}"/>`) },

    { slug: 'generative', ready: true, topic: 'generative', title: 'Diffusion and generative lab', uses: ['data'],
      blurb: 'Pick a 2-D target shape, or bring your own 2-D table, and generate samples five ways: a Gaussian mixture, kernel density, a generative adversarial network (GAN), a variational autoencoder (VAE) and diffusion. Pin a particle and follow its reverse diffusion path, arrow by arrow. Four modes take one diffusion step apart, replay it, race two settings, or ask you to guess where a particle lands.',
      methods: ['Gaussian mixture sampling', 'kernel density', 'GAN', 'VAE', 'diffusion (DDPM, probability-flow ODE)', 'score function'],
      notes: ['12.1', '12.2', '12.3', '12.4'],
      thumb: svg(`<rect width="160" height="96" fill="${s('rose')}"/>` + Array.from({ length: 40 }, (_, i) => { const t = i / 40 * 2 * Math.PI, r = 30 + (i % 3) * 2; return `<circle cx="${80 + r * Math.cos(t) * 1.4}" cy="${48 + r * Math.sin(t)}" r="2.2" fill="${v('purple')}"/>`; }).join('') + `<path d="M24 20C40 30 56 22 70 30" fill="none" stroke="${v('orange')}" stroke-width="2" stroke-dasharray="3 3"/><circle cx="24" cy="20" r="3" fill="${v('orange')}"/>`) },

    { slug: 'cnn', ready: true, topic: 'deep', title: 'Convolution lab',
      blurb: 'Draw a digit or pick an image, choose or edit a kernel, and set stride, padding and pooling. Click an output pixel to light up its receptive field and see every product in its sum. Four modes open one pixel\'s block diagram, replay it step by step, pit two kernels against each other and let you guess what a kernel finds; or load your own picture.',
      methods: ['2-D convolution', 'stride and padding', 'edge and blur kernels', 'max and average pooling', 'receptive fields', 'feature maps', 'dilation', 'learning a kernel'],
      notes: ['9.1'],
      thumb: svg(`<rect width="160" height="96" fill="${s('blue')}"/>` + (() => { let o = ''; for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) o += `<rect x="${10 + i * 11}" y="${14 + j * 11}" width="10" height="10" fill="${v('slate')}" fill-opacity="${((i * 7 + j * 3) % 5) / 6 + 0.1}"/>`; for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) o += `<rect x="${104 + i * 11}" y="${25 + j * 11}" width="10" height="10" fill="${v('teal')}" fill-opacity="${((i + j * 2) % 4) / 4 + 0.2}"/>`; return o; })() + `<rect x="21" y="25" width="32" height="32" fill="none" stroke="${v('orange')}" stroke-width="2.2"/><path d="M53 41L104 30" stroke="${v('orange')}" stroke-width="1.6"/><rect x="104" y="25" width="10" height="10" fill="none" stroke="${v('orange')}" stroke-width="2.2"/>`) },

    { slug: 'language', ready: true, topic: 'language', title: 'Tokens and decoding lab',
      blurb: 'Watch byte-pair encoding build a vocabulary merge by merge, train a small n-gram model on a text, then generate with greedy, beam search, temperature, top-k and top-p. Click a token to see the distribution it came from. Three modes take one decoding step apart: a block diagram from logits to the sampled token, a step-by-step replay, and a game where you guess the next token.',
      methods: ['byte-pair encoding', 'n-gram language model', 'greedy decoding', 'beam search', 'temperature', 'top-k', 'top-p (nucleus)', 'min-p', 'repetition penalty'],
      notes: ['11.1', '11.9'],
      thumb: svg(`<rect width="160" height="96" fill="${s('purple')}"/>` + [['the', 10, 'blue'], ['cat', 42, 'teal'], ['sat', 74, 'orange']].map(([t, x, c]) => `<rect x="${x}" y="14" width="28" height="18" rx="4" fill="${v(c)}"/><text x="${x + 14}" y="27" text-anchor="middle" font-size="11" font-weight="700" fill="var(--surface)" font-family="sans-serif">${t}</text>`).join('') + [62, 40, 22, 12, 6].map((h, i) => `<rect x="${106 + i * 10}" y="${84 - h}" width="8" height="${h}" fill="${v(i ? 'slate' : 'purple')}" fill-opacity="${i ? 0.45 : 1}"/>`).join('') + `<rect x="106" y="14" width="40" height="18" rx="4" fill="none" stroke="${v('purple')}" stroke-width="1.6" stroke-dasharray="3 2"/>`) },

    { slug: 'attention', ready: true, topic: 'language', title: 'Attention lab',
      blurb: 'Train a small transformer (one or two blocks) in your browser on a small task, such as reversing or sorting a sequence, and watch its attention learn the pattern. Click any attention cell to trace query, key, softmax and the weighted sum of values. Four modes follow one query through a head: a block diagram with the real numbers, a step-by-step replay, a showdown of two settings and a guessing game.',
      methods: ['queries, keys and values', 'scaled dot-product attention', 'softmax', 'causal mask', 'multi-head attention', 'positional encoding', 'layer norm', 'residual stream'],
      notes: ['11.2', '11.3', '11.4', '11.5'],
      thumb: svg(`<rect width="160" height="96" fill="${s('teal')}"/>` + (() => { let o = ''; for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) { const a = i + j === 5 ? 0.95 : 0.08 + ((i * 3 + j) % 4) * 0.04; o += `<rect x="${44 + j * 12}" y="${10 + i * 12}" width="11" height="11" fill="${v('teal')}" fill-opacity="${a}"/>`; } return o; })() + `<rect x="44" y="10" width="72" height="72" fill="none" stroke="${v('slate')}" stroke-width="1"/>`) },

    { slug: 'gpt', ready: true, topic: 'language', title: 'Inside a GPT',
      blurb: 'Type a prompt and follow it through a real, pretrained generative pre-trained transformer (GPT) that runs in your browser: tokens, embeddings, every attention head, the multilayer perceptron, the residual stream and the next-token probabilities. Click anything to see its numbers. Four modes add a guided tour, a block diagram of one transformer block, why the model chose this token, and a game: guess the next token.',
      methods: ['byte-pair encoding', 'token and position embeddings', 'layer norm', 'queries, keys and values', 'causal multi-head attention', 'multilayer perceptron', 'residual stream', 'logits and softmax', 'temperature, top-k and top-p'],
      notes: ['11.1', '11.2', '11.3', '11.5', '11.9', '11.12'],
      thumb: svg(`<rect width="160" height="96" fill="${s('blue')}"/>` + ['blue', 'teal', 'gold', 'purple', 'orange'].map((c, i) => `<rect x="${12 + i * 28}" y="8" width="22" height="11" rx="3" fill="${v(c)}"/>`).join('') + ['teal', 'purple', 'gold'].map((c, i) => `<rect x="10" y="${26 + i * 13}" width="140" height="9" rx="3" fill="${v(c)}" fill-opacity=".6"/>`).join('') + [20, 13, 8, 5, 3].map((w, i) => `<rect x="${22 + i * 26}" y="${90 - w}" width="16" height="${w}" fill="${v('orange')}"/>`).join('')) },

    { slug: 'regression', ready: true, topic: 'supervised', title: 'Regression lab', uses: ['data'],
      blurb: 'Drag points and outliers, then compare least squares, ridge, lasso, Huber, polynomial, k-nearest-neighbor and tree regression. See the residuals, the leverage of each point and the bias and variance of each model, or load your own table. Four modes break a prediction into its parts, build it step by step, pit two models against each other and ask you to guess before they show.',
      methods: ['least squares', 'polynomial features', 'ridge', 'lasso', 'Huber (robust)', 'k-NN regression', 'regression tree', 'bias and variance', 'elastic net', 'radial basis features'],
      notes: ['4.1', '4.6', '4.12'],
      thumb: svg(`<rect width="160" height="96" fill="${s('gold')}"/>` + dots([[16, 76], [30, 66], [44, 62], [58, 50], [72, 48], [86, 40], [100, 34], [114, 30], [128, 22], [142, 18]], 'blue') + `<circle cx="100" cy="82" r="4.5" fill="${v('rose')}"/><line x1="10" y1="80" x2="150" y2="14" stroke="${v('green')}" stroke-width="2.4"/><line x1="10" y1="74" x2="150" y2="30" stroke="${v('rose')}" stroke-width="2" stroke-dasharray="4 3"/>`) },

    { slug: 'bayes', ready: true, topic: 'probability', title: 'Bayesian inference and sampling lab',
      blurb: 'Update a belief one observation at a time, fit a Gaussian process and watch its uncertainty shrink, and sample hard distributions with Metropolis-Hastings, Gibbs and Hamiltonian Monte Carlo. Scrub to any proposal to see why it was accepted. Three modes add Bayes\' rule as a block diagram with the numbers, a step-by-step replay and a guessing game, and you can update on your own observations.',
      methods: ['Bayes\' rule', 'conjugate priors', 'Gaussian process regression', 'Metropolis-Hastings', 'Gibbs sampling', 'Hamiltonian Monte Carlo', 'Langevin (MALA)'],
      notes: ['2.4', '2.5', '4.11'],
      thumb: svg(`<rect width="160" height="96" fill="${s('blue')}"/><path d="M10 70C40 70 50 20 80 20S120 70 150 70" fill="${s('purple')}" stroke="${v('purple')}" stroke-width="2"/><path d="M10 74C50 74 66 40 80 40S110 74 150 74" fill="none" stroke="${v('blue')}" stroke-width="1.6" stroke-dasharray="4 3"/><polyline points="40,60 52,48 50,36 66,30 78,24 90,30 96,42 110,52" fill="none" stroke="${v('orange')}" stroke-width="1.6"/>` + dots([[40, 60], [52, 48], [50, 36], [66, 30], [78, 24], [90, 30], [96, 42], [110, 52]], 'orange', 2.6)) }
  ];
})();
