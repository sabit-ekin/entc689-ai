/* The course plan: the ONE place that lists chapters and their sections.
   - A chapter is numbered in order (n). w = [first week, last week] from the syllabus.
   - A section is one file in lectures/chNN/ and is one web page and one slide deck.
     Sections are numbered automatically: chapter 4, second section = 4.2.
   - scripts: extra simulation files this chapter needs (loaded only when the chapter opens).
     A file can serve several chapters: sections keep the widgets of the chapter they were written in.
   short: a few words for the slide footer, next to the page number.
   To add a section: create the file (copy lectures/_template.html) and add a line here. */
window.COURSE_PLAN = {
  course: { code: 'ENTC 689', title: 'From Classical Machine Learning to Modern (Generative) AI', short: 'From Classical ML to Modern (Generative) AI', instructor: 'Sabit Ekin', school: 'Texas A&M University' },
  parts: [
    { title: 'Introduction', chapters: [1, 2] },
    { title: 'Machine learning', chapters: [3, 4, 5] },
    { title: 'Deep learning', chapters: [6, 7, 8, 9, 10] },
    { title: 'Modern (Generative) AI', chapters: [11, 12, 13] },
    { title: 'Projects', chapters: [14, 15] }
  ],
  chapters: [
    { n: 1, w: [1, 1], title: 'Foundations of AI, ML, generative AI and tools',
      topics: 'AI vs ML vs DL vs generative AI · responsible AI · prompt engineering · Hugging Face · leaderboards · AI model APIs (OpenAI, Claude, Gemini, Grok, OpenRouter) · agent-building platforms · coding agents · GitHub repositories, code and data · generative AI at work across domains · AI policy, copyright and model licenses',
      desc: 'What AI, machine learning, deep learning and generative AI are, how we got here, and the tools you will use all semester, from prompts and APIs to agents.',
      scripts: ['js/widgets-ch01.js', 'js/widgets-ch01b.js', 'js/widgets-ch01c.js', 'js/widgets-ch01d.js', 'js/widgets-ch01e.js'],
      sections: [
        { slug: 'what-is-ai', title: 'AI, machine learning, deep learning and generative AI', short: 'What is AI' },
        { slug: 'history', title: 'A short history of AI', short: 'History of AI' },
        { slug: 'genai-today', title: 'Generative AI and large language models today', short: 'Generative AI today' },
        { slug: 'responsible-ai', title: 'Responsible AI: bias, fairness, privacy and security', short: 'Responsible AI' },
        { slug: 'prompting', title: 'Prompt engineering', short: 'Prompt engineering' },
        { slug: 'tools', title: 'Tools: Python, Hugging Face and where to run code', short: 'Tools' },
        { slug: 'leaderboards', title: 'Comparing models: leaderboards and benchmarks', short: 'Leaderboards' },
        { slug: 'building-apis', title: 'Building with AI models: APIs, costs and safety', short: 'APIs' },
        { slug: 'agent-platforms', title: 'Building AI agents: platforms and frameworks', short: 'Agent platforms' },
        { slug: 'vibe-coding', title: 'Vibe coding: building software with AI agents', short: 'Vibe coding' },
        { slug: 'github', title: 'GitHub: reusing code and data with AI agents', short: 'GitHub' },
        { slug: 'applications', title: 'Generative AI at work: applications across domains', short: 'Applications' },
        { slug: 'ai-policy-law', title: 'AI policy and law: regulation, copyright and licenses', short: 'Policy and law' }
      ] },
    { n: 2, review: true, week: 'Review', title: 'Linear algebra and probability refreshers',
      topics: 'Vectors, matrices, eigenvalues · derivatives and gradients · probability, expectation, variance, common distributions',
      desc: 'The math the rest of the course leans on, with pictures you can drag and code you can run.',
      scripts: ['js/widgets-ch02.js', 'js/widgets-ch02b.js'],
      sections: [
        { slug: 'vectors-matrices', title: 'Vectors and matrices', short: 'Vectors and matrices' },
        { slug: 'eigen-svd', title: 'Eigenvalues, eigenvectors and the SVD', short: 'Eigen and SVD' },
        { slug: 'calculus', title: 'Derivatives, gradients and the chain rule', short: 'Calculus' },
        { slug: 'probability', title: 'Probability, expectation and common distributions', short: 'Probability' },
        { slug: 'likelihood-entropy', title: 'Likelihood, entropy and KL divergence', short: 'Likelihood and entropy' }
      ] },
    { n: 3, w: [2, 2], title: 'Machine learning fundamentals',
      topics: 'Types of ML · ML pipeline and data · training, validation, testing, generalization · scoping a project',
      desc: 'What it means for a machine to learn, the kinds of learning, the pipeline from raw data to a deployed model, and how to scope a project of your own.',
      scripts: ['js/widgets-ch03.js', 'js/widgets-ch03b.js', 'js/widgets-ch03c.js', 'js/widgets-ch03d.js', 'js/widgets-ch03e.js', 'js/widgets-ch01.js'],  // ch01: the c1match sorting game in 3.6
      sections: [
        { slug: 'what-is-ml', title: 'What is machine learning?', short: 'What is ML' },
        { slug: 'types-of-ml', title: 'Supervised, unsupervised and reinforcement learning', short: 'Types of ML' },
        { slug: 'pipeline', title: 'The machine learning pipeline', short: 'ML pipeline' },
        { slug: 'data', title: 'Data: features, labels and splits', short: 'Data' },
        { slug: 'generalization', title: 'Training, validation, testing and generalization', short: 'Generalization' },
        { slug: 'scoping', title: 'From idea to a project you can finish', short: 'Scoping a project' }
      ] },
    { n: 4, w: [3, 4], title: 'Supervised machine learning',
      topics: 'Linear and logistic regression · loss functions and gradient descent · evaluation and cross-validation · ridge and lasso · k-NN, decision trees, random forests · XGBoost, SVM, naive Bayes · bias–variance and model comparison · class imbalance, missing values, feature engineering and leakage · explaining predictions (permutation importance, partial dependence, SHAP, LIME)',
      desc: 'Learning a mapping from inputs to labeled outputs: regression, classification, how to measure and regularize a model, the classic models every practitioner should know, and why models fail.',
      scripts: ['js/widgets-ch04a.js', 'js/widgets-ch04b.js', 'js/widgets-ch04c.js', 'js/widgets-ch04d.js', 'js/widgets-ch04e.js', 'js/widgets-ch04f.js'],
      sections: [
        { slug: 'linear-regression', title: 'Linear regression and least squares', short: 'Linear regression' },
        { slug: 'gradient-descent', title: 'Gradient descent', short: 'Gradient descent' },
        { slug: 'logistic-regression', title: 'Logistic regression', short: 'Logistic regression' },
        { slug: 'classification-metrics', title: 'Evaluating classifiers', short: 'Evaluating classifiers' },
        { slug: 'cross-validation', title: 'Cross-validation and model selection', short: 'Cross-validation' },
        { slug: 'regularization', title: 'Regularization: ridge and lasso', short: 'Ridge and lasso' },
        { slug: 'knn', title: 'k-nearest neighbors', short: 'k-NN' },
        { slug: 'decision-trees', title: 'Decision trees', short: 'Decision trees' },
        { slug: 'ensembles', title: 'Random forests and gradient boosting', short: 'Ensembles' },
        { slug: 'svm', title: 'Support vector machines', short: 'SVMs' },
        { slug: 'naive-bayes', title: 'Naive Bayes', short: 'Naive Bayes' },
        { slug: 'bias-variance', title: 'The bias–variance tradeoff', short: 'Bias and variance' },
        { slug: 'model-comparison', title: 'Comparing models, and other supervised models', short: 'Comparing models' },
        { slug: 'messy-data', title: 'Messy real-world data: imbalance, missing values, features and leakage', short: 'Messy data' },
        { slug: 'explainability', title: 'Explaining predictions: feature importance, SHAP and LIME', short: 'Explainability' }
      ] },
    { exam: true, week: 'After W4', title: 'Exam 1 · Machine learning' },
    { n: 5, w: [5, 6], title: 'Unsupervised machine learning',
      topics: 'k-means, hierarchical clustering, DBSCAN, Gaussian mixtures · association rules · PCA, t-SNE, UMAP · anomaly detection',
      desc: 'Finding structure in data without labels: clusters, association rules, low-dimensional views and anomalies.',
      scripts: ['js/widgets-ch05a.js', 'js/widgets-ch05b.js'],
      sections: [
        { slug: 'kmeans', title: 'k-means clustering', short: 'k-means' },
        { slug: 'hierarchical', title: 'Hierarchical clustering', short: 'Hierarchical clustering' },
        { slug: 'dbscan', title: 'DBSCAN: density-based clustering', short: 'DBSCAN' },
        { slug: 'gmm', title: 'Gaussian mixture models', short: 'Gaussian mixtures' },
        { slug: 'association-rules', title: 'Association rule mining', short: 'Association rules' },
        { slug: 'pca', title: 'Principal component analysis', short: 'PCA' },
        { slug: 'manifold', title: 't-SNE and UMAP', short: 't-SNE and UMAP' },
        { slug: 'anomaly-detection', title: 'Anomaly detection', short: 'Anomaly detection' }
      ] },
    { n: 6, w: [7, 7], title: 'Neural network fundamentals',
      topics: 'Perceptrons and MLPs · forward propagation · activation and loss functions',
      desc: 'From a single artificial neuron to multi-layer networks: what each piece computes and why it is there.',
      scripts: ['js/widgets-ch06.js', 'js/widgets-ch06b.js'],
      sections: [
        { slug: 'perceptron', title: 'The perceptron', short: 'Perceptron' },
        { slug: 'mlp', title: 'Multi-layer perceptrons and the forward pass', short: 'MLPs and the forward pass' },
        { slug: 'activations', title: 'Activation functions', short: 'Activations' },
        { slug: 'losses', title: 'Loss functions', short: 'Loss functions' }
      ] },
    { n: 7, w: [8, 9], title: 'Training neural networks', due: 'Project proposal (Fri, W8)',
      topics: 'Backpropagation · batch, stochastic and mini-batch GD · epochs and learning curves · vanishing/exploding gradients · initialization and normalization · momentum, RMSProp, Adam, schedules · federated learning and differential privacy',
      desc: 'How neural networks are actually trained, and the tricks that make deep ones trainable: backpropagation, mini-batches, healthy gradients, adaptive optimizers and schedules.',
      scripts: ['js/widgets-ch07.js', 'js/widgets-ch07b.js', 'js/widgets-ch07c.js'],
      sections: [
        { slug: 'backpropagation', title: 'Backpropagation', short: 'Backpropagation' },
        { slug: 'minibatch-sgd', title: 'Batch, stochastic and mini-batch gradient descent', short: 'Mini-batch SGD' },
        { slug: 'learning-curves', title: 'Epochs, batches and learning curves', short: 'Learning curves' },
        { slug: 'vanishing-gradients', title: 'Vanishing and exploding gradients', short: 'Vanishing gradients' },
        { slug: 'initialization', title: 'Weight initialization and normalization', short: 'Initialization' },
        { slug: 'optimizers', title: 'Momentum, RMSProp and Adam', short: 'Optimizers' },
        { slug: 'lr-schedules', title: 'Learning-rate schedules', short: 'LR schedules' },
        { slug: 'private-learning', title: 'Learning without sharing data: federated learning and differential privacy', short: 'Private learning' }
      ] },
    { n: 8, w: [10, 10], title: 'Generalization in deep networks',
      topics: 'Dropout, early stopping and data augmentation · overparameterization and double descent · uncertainty, calibration and conformal prediction',
      desc: 'The network trains; will it work on new data? Regularizers built for networks, and why very large networks can still generalize.',
      scripts: ['js/widgets-ch04c.js', 'js/widgets-ch08.js'],
      sections: [
        { slug: 'regularizing-networks', title: 'Regularizing neural networks: dropout, early stopping and augmentation', short: 'Regularizing networks' },
        { slug: 'double-descent', title: 'Overparameterization and double descent', short: 'Double descent' },
        { slug: 'calibration', title: 'Uncertainty and calibration: when to trust a prediction', short: 'Calibration' }
      ] },
    { n: 9, w: [11, 11], title: 'Deep learning architectures',
      topics: 'CNNs · RNNs, LSTMs, GRUs · graph neural networks · physics-informed neural networks · transfer learning and fine-tuning · object detection and segmentation · time-series forecasting · self-supervised and contrastive learning · deployment: ONNX, quantization, TinyML, serving and drift',
      desc: 'Architectures that build in structure: convolutions for images, recurrence for sequences, message passing for graphs, and physical laws in the loss. Then the working engineer\'s toolkit: adapting pretrained networks, finding objects in images, forecasting sensor data, learning without labels, and putting a model on a device and keeping it healthy.',
      scripts: ['js/widgets-ch09.js', 'js/widgets-ch09b.js', 'js/widgets-ch09c.js', 'js/widgets-ch09d.js', 'js/widgets-ch09e.js', 'js/widgets-ch09f.js', 'js/widgets-ch09g.js'],
      sections: [
        { slug: 'cnn', title: 'Convolutional neural networks', short: 'CNNs' },
        { slug: 'rnn', title: 'Recurrent networks: RNNs, LSTMs and GRUs', short: 'RNNs' },
        { slug: 'gnn', title: 'Graph neural networks', short: 'GNNs' },
        { slug: 'pinns', title: 'Physics-informed neural networks', short: 'PINNs' },
        { slug: 'transfer-learning', title: 'Transfer learning: adapting a pretrained network', short: 'Transfer learning' },
        { slug: 'detection-segmentation', title: 'Object detection and segmentation', short: 'Detection and segmentation' },
        { slug: 'time-series', title: 'Time-series forecasting', short: 'Time series' },
        { slug: 'self-supervised', title: 'Self-supervised and contrastive learning', short: 'Self-supervised learning' },
        { slug: 'deployment', title: 'Deploying models: export, edge devices, serving and drift', short: 'Deployment' }
      ] },
    { n: 10, selfStudy: true, week: 'Self-study', title: 'Reinforcement learning',
      topics: 'Markov decision processes · value functions and the Bellman equation · temporal difference and Q-learning · deep Q-networks · policy gradients, actor–critic and PPO · reinforcement learning in practice',
      desc: 'Learning to act from rewards: the agent–environment loop made precise, values and the Bellman equation, Q-learning from experience, and the deep versions, deep Q-networks and proximal policy optimization, behind game-playing agents, robots and the alignment of language models.',
      scripts: ['js/widgets-ch10.js', 'js/widgets-ch03c.js'],  // ch03c: the grid world of 3.2 (W.c3clib), reused by every section
      sections: [
        { slug: 'mdp', title: 'Markov decision processes: states, actions, rewards and returns', short: 'MDPs' },
        { slug: 'bellman', title: 'Value functions and the Bellman equation', short: 'Bellman equation' },
        { slug: 'q-learning', title: 'Learning from experience: temporal difference and Q-learning', short: 'Q-learning' },
        { slug: 'dqn', title: 'Deep Q-networks', short: 'DQN' },
        { slug: 'policy-gradients', title: 'Policy gradients, actor–critic and PPO', short: 'Policy gradients' },
        { slug: 'rl-practice', title: 'Reinforcement learning in practice', short: 'RL in practice' }
      ] },
    { exam: true, week: 'After W11', title: 'Exam 2 · Deep learning' },
    { n: 11, w: [12, 13], title: 'Transformers and large language models',
      scripts: ['js/widgets-ch11a.js', 'js/widgets-ch11b.js', 'js/widgets-ch11c.js', 'js/widgets-ch11d.js', 'js/widgets-ch11e.js', 'js/widgets-ch11f.js', 'js/widgets-ch11g.js', 'js/widgets-ch11h.js', 'js/widgets-ch11i.js', 'js/widgets-ch11j.js', 'js/widgets-ch11k.js', 'js/widgets-ch11l.js', 'js/widgets-ch11m.js'],
      topics: 'Tokens and embeddings · self-attention (Q, K, V) and multi-head attention · positional encoding · the transformer block · encoder/decoder models · pretraining · fine-tuning and alignment · decoding · efficient inference · reasoning models · a tiny GPT · mixture-of-experts and state-space models (Mamba)',
      desc: 'How a transformer reads text and how a chatbot is built from it: tokens become vectors, attention lets every token look at every other, blocks stack into deep models trained on next-token prediction and tuned to follow instructions.',
      sections: [
        { slug: 'tokens-embeddings', title: 'Tokens and embeddings', short: 'Tokens and embeddings' },
        { slug: 'self-attention', title: 'Self-attention: queries, keys and values', short: 'Self-attention' },
        { slug: 'multi-head-attention', title: 'Multi-head attention', short: 'Multi-head attention' },
        { slug: 'positional-encoding', title: 'Positional encoding', short: 'Positional encoding' },
        { slug: 'transformer-block', title: 'The transformer block: residuals, layer norm and feed-forward', short: 'Transformer block' },
        { slug: 'encoder-decoder', title: 'Encoder, decoder and encoder–decoder models', short: 'Encoders and decoders' },
        { slug: 'pretraining', title: 'Pretraining: next-token prediction at scale', short: 'Pretraining' },
        { slug: 'fine-tuning', title: 'Fine-tuning, instruction tuning and alignment', short: 'Fine-tuning' },
        { slug: 'decoding', title: 'Decoding: temperature, top-k and top-p', short: 'Decoding' },
        { slug: 'efficient-inference', title: 'Efficient inference: KV cache, quantization and long context', short: 'Efficient inference' },
        { slug: 'reasoning-models', title: 'Reasoning models: thinking before answering', short: 'Reasoning models' },
        { slug: 'tiny-gpt', title: 'Build a tiny GPT from scratch', short: 'Tiny GPT' },
        { slug: 'moe-ssm', title: 'Beyond the dense transformer: mixture-of-experts and state-space models', short: 'MoE and Mamba' }
      ] },
    { n: 12, w: [14, 14], title: 'Generative models: VAEs, GANs and diffusion',
      topics: 'Learning a distribution and sampling from it · autoencoders and VAEs · GANs · diffusion models · guidance, latent diffusion and text-to-image · evaluating generated content',
      desc: 'Models that create images, audio and more: learn a compact space, play a forger against a critic, or learn to remove noise step by step.',
      scripts: ['js/widgets-ch12a.js', 'js/widgets-ch12b.js', 'js/data-ch12-digits.js', 'js/widgets-ch12c.js', 'js/widgets-ch12d.js', 'js/widgets-ch12e.js', 'js/widgets-ch12f.js'],
      sections: [
        { slug: 'generative-modeling', title: 'What generative models learn', short: 'Generative modeling' },
        { slug: 'autoencoders-vae', title: 'Autoencoders and variational autoencoders', short: 'VAEs' },
        { slug: 'gans', title: 'Generative adversarial networks', short: 'GANs' },
        { slug: 'diffusion', title: 'Diffusion models', short: 'Diffusion' },
        { slug: 'text-to-image', title: 'Guidance, latent diffusion and text-to-image', short: 'Text-to-image' },
        { slug: 'evaluating-generative', title: 'Evaluating generative models', short: 'Evaluating generation' }
      ] },
    { n: 13, w: [14, 14], title: 'Multimodal and agentic AI',
      topics: 'Vision transformers and CLIP · vision–language, speech and audio models · embeddings and vector search · retrieval-augmented generation · tool calling, MCP and skills · agent workflows, reasoning and memory · multi-agent systems, evaluation and safety',
      desc: 'Models that see, hear, look things up and act: shared spaces for text, images and sound, retrieval of your own documents, and agents that use tools, plan, remember and work in teams, with honest ways to test them and keep them safe.',
      scripts: ['js/widgets-ch13a.js', 'js/widgets-ch13b.js', 'js/widgets-ch13c.js', 'js/widgets-ch13d.js', 'js/widgets-ch13e.js', 'js/widgets-ch13f.js', 'js/widgets-ch13g.js'],
      sections: [
        { slug: 'vit-clip', title: 'Images and text in one space: vision transformers and CLIP', short: 'ViT and CLIP' },
        { slug: 'vlm-audio', title: 'Vision–language, speech and audio models', short: 'VLMs and audio' },
        { slug: 'vector-search', title: 'Embeddings and vector search', short: 'Vector search' },
        { slug: 'rag', title: 'Retrieval-augmented generation', short: 'RAG' },
        { slug: 'tools-mcp', title: 'Tools, function calling, MCP and skills', short: 'Tools and MCP' },
        { slug: 'agent-patterns', title: 'Agent workflows, reasoning and memory', short: 'Agent patterns' },
        { slug: 'multi-agent', title: 'Multi-agent systems, evaluation and safety', short: 'Multi-agent and safety' }
      ] },
    { exam: true, week: 'After W14', title: 'Exam 3 · Advanced techniques' },
    { n: 14, w: [15, 15], title: 'Project development', topics: 'Data, baselines and evaluation · building a demo · reporting results',
      desc: 'A practical guide for the final project: pick a baseline, evaluate honestly, and wrap the model in a small app others can try.',
      sections: [
        { slug: 'baselines-evaluation', title: 'Data, baselines and honest evaluation', short: 'Baselines' },
        { slug: 'demo-app', title: 'Building a demo app', short: 'Demo app' },
        { slug: 'reporting', title: 'Reporting results and limitations', short: 'Reporting' }
      ] },
    { n: 15, w: [16, 16], title: 'Final presentations and wrap-up', topics: 'Project showcase · future learning and careers in AI',
      sections: [] }
  ],
  // Section files that exist. Generated by tools/update_ready.py; a section not listed here shows as "coming soon".
  ready: ['1.1', '1.2', '1.3', '1.4', '1.5', '1.6', '1.7', '1.8', '1.9', '1.10', '1.11', '1.12', '1.13', '2.1', '2.2', '2.3', '2.4', '2.5', '3.1', '3.2', '3.3', '3.4', '3.5', '3.6', '4.1', '4.2', '4.3', '4.4', '4.5', '4.6', '4.7', '4.8', '4.9', '4.10', '4.11', '4.12', '4.13', '4.14', '4.15', '5.1', '5.2', '5.3', '5.4', '5.5', '5.6', '5.7', '5.8', '6.1', '6.2', '6.3', '6.4', '7.1', '7.2', '7.3', '7.4', '7.5', '7.6', '7.7', '7.8', '8.1', '8.2', '8.3', '9.1', '9.2', '9.3', '9.4', '9.5', '9.6', '9.7', '9.8', '9.9', '10.1', '10.2', '10.3', '10.4', '10.5', '10.6', '11.1', '11.2', '11.3', '11.4', '11.5', '11.6', '11.7', '11.8', '11.9', '11.10', '11.11', '11.12', '11.13', '12.1', '12.2', '12.3', '12.4', '12.5', '12.6', '13.1', '13.2', '13.3', '13.4', '13.5', '13.6', '13.7']
};
