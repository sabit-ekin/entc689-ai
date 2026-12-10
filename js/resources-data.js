/* Resources page: videos, interactive tools, courses, papers, books and sites for learning more.
   Rendered by renderResources() in js/app.js (loaded only when the Resources page opens).
   Group fields: id, title, color (figure palette name), sec (slug of a section in js/course-plan.js;
   the page shows "Goes with Chapter N" resolved at run time, so renumbering is safe), blurb, logos
   (true: items are logo tiles; the 6th item field is the data-logo key, see js/logos.js), items.
   Item: [type, title, by, url, note, logo]; a plain string is a small subheading inside the group.
   Types are the keys of types. Playground: a sandbox you set up and run yourself (your own points, network,
   settings); Explainer: an interactive page that leads you through one idea in order. Use the same split across the site.
   Every URL is checked by tools/check_links.py.
   Write every note in your own words (this page is public). */
window.COURSE_RESOURCES = {
  types: {
    video: ['Video', 'rose'],
    playground: ['Playground', 'teal'],
    explainer: ['Explainer', 'purple'],
    course: ['Course', 'gold'],
    notes: ['Lecture notes', 'orange'],
    paper: ['Paper', 'blue'],
    book: ['Book', 'purple'],
    article: ['Article', 'slate'],
    code: ['Code', 'green'],
    tool: ['Tool', 'blue']
  },
  groups: [
    {
      id: 'start', title: 'Start here', color: 'gold',
      blurb: 'If you only open a few links, open these. Each one explains a big idea of the course visually.',
      items: [
        ['video', 'Neural networks (series)', '3Blue1Brown', 'https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi', 'Animated videos that go from one neuron to gradient descent, backpropagation, transformers and how large language models (LLMs) store facts.'],
        ['video', 'Neural Networks / Deep Learning (playlist)', 'StatQuest with Josh Starmer', 'https://www.youtube.com/playlist?list=PLblh5JKOoLUIxGDQs4LFFD--41Vzf-ME1', 'Slow, clear explanations with small worked numbers, from the first neuron to transformers.'],
        ['playground', 'TensorFlow Playground', 'Google', 'https://playground.tensorflow.org/', 'Train a small neural network in your browser and watch the decision boundary form as you change layers and features.'],
        ['article', 'The Illustrated Transformer', 'Jay Alammar', 'https://jalammar.github.io/illustrated-transformer/', 'The classic picture-by-picture tour of attention and the transformer.'],
        ['explainer', 'Transformer Explainer', 'Polo Club, Georgia Tech', 'https://poloclub.github.io/transformer-explainer/', 'A small GPT-2 (generative pre-trained transformer) running in your browser: type a prompt and follow it from tokens to next-token probabilities.'],
        ['video', 'Neural Networks: Zero to Hero', 'Andrej Karpathy', 'https://karpathy.ai/zero-to-hero.html', 'Build backpropagation, a character-level language model and finally GPT from scratch in Python.'],
        ['course', 'Hugging Face LLM Course', 'Hugging Face', 'https://huggingface.co/learn/llm-course', 'Free course on using, fine-tuning and sharing transformer models with the Hugging Face libraries.']
      ]
    },
    {
      id: 'ml', title: 'Machine learning', color: 'blue', sec: 'what-is-ml',
      blurb: 'Classic machine learning: regression, classification, clustering and how to evaluate a model.',
      items: [
        'Courses and notes',
        ['notes', 'Introduction to Machine Learning (I2ML)', 'LMU Munich', 'https://slds-lmu.github.io/i2ml/', 'Free course with slides, videos and exercises on the core ideas of supervised learning.'],
        ['notes', 'Machine Learning for Engineers', 'Joaquin Vanschoren, TU Eindhoven', 'https://ml-course.github.io/master/', 'Lecture notebooks with Python code, from linear models and trees to neural networks.'],
        ['notes', 'Introduction to Machine Learning (10-401), lectures', 'Maria-Florina Balcan, Carnegie Mellon', 'https://www.cs.cmu.edu/~ninamf/courses/401sp18/lectures.shtml', 'Lecture slides from an undergraduate course, with more of the theory of learning.'],
        ['course', 'Machine Learning Crash Course', 'Google', 'https://developers.google.com/machine-learning/crash-course', 'Short, practical lessons with interactive exercises on regression, classification and data.'],
        'Try it in the browser',
        ['playground', 'Linear Regression Simulator', 'MLaddict', 'https://www.mladdict.com/linear-regression-simulator', 'Watch linear regression fit a line to points in your browser.'],
        ['playground', 'Linear regression in Desmos', 'Desmos', 'https://www.desmos.com/calculator/pkxnkzztei', 'Type your own data into the table and Desmos fits the least-squares line y = mx + b.'],
        ['playground', 'Least-Squares Regression', 'PhET, University of Colorado Boulder', 'https://phet.colorado.edu/sims/html/least-squares-regression/latest/least-squares-regression_all.html', 'Guess a best-fit line, then compare it with the least-squares line and its residuals.'],
        ['playground', 'Machine Learning Playground', 'ml-playground.com', 'https://ml-playground.com/', 'Click points of two classes, then train k-nearest neighbors, a perceptron, a support vector machine (SVM), a small neural network or a decision tree on them.'],
        ['playground', 'Classifier Playground', 'Chris Deotte', 'https://www.ccom.ucsd.edu/~cdeotte/programs/classify.html', 'Click points and compare k-nearest neighbors, a decision tree, naive Bayes, logistic regression and a linear SVM.'],
        ['playground', 'MNIST digit recognizer', 'Chris Deotte', 'https://www.ccom.ucsd.edu/~cdeotte/programs/MNIST.html', 'Draw a digit and watch a network trained on MNIST (Modified National Institute of Standards and Technology handwritten digits) classify it.'],
        ['playground', 'Teachable Machine', 'Google', 'https://teachablemachine.withgoogle.com/', 'Train an image, sound or pose classifier with your webcam, no code needed.'],
        ['explainer', 'Seeing Theory', 'Brown University', 'https://seeing-theory.brown.edu/', 'A visual introduction to probability and statistics, a good companion to the probability review.']
      ]
    },
    {
      id: 'unsup', title: 'Unsupervised learning: clustering and dimensionality reduction', color: 'orange', sec: 'kmeans',
      blurb: 'Finding groups and low-dimensional views in data without labels. Most of these run in the browser: add points and watch the algorithm work.',
      items: [
        'Clustering',
        ['playground', 'Visualizing k-means clustering', 'Naftali Harris', 'https://www.naftaliharris.com/blog/visualizing-k-means-clustering/', 'Pick a dataset and a way to place the first centroids, then step through k-means one update at a time.'],
        ['playground', 'Visualizing DBSCAN clustering', 'Naftali Harris', 'https://www.naftaliharris.com/blog/visualizing-dbscan-clustering/', 'Set epsilon and the minimum number of points, then watch DBSCAN (density-based spatial clustering of applications with noise) grow clusters and leave noise points out.'],
        ['playground', 'k-means clustering demo', 'Akif Akkus, Middle East Technical University', 'https://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/', 'Draw your own 2D points, choose the number of clusters and iterate k-means step by step.'],
        ['playground', 'Clustering Visualizer', 'clustering-visualizer.web.app', 'https://clustering-visualizer.web.app/kmeans', 'Place points on a canvas and animate k-means, DBSCAN, hierarchical and mean-shift clustering on them.'],
        ['playground', 'Clustering comparison: k-means and DBSCAN', 'Cartography Playground', 'https://cartography-playground.gitlab.io/playgrounds/clustering-comparison/', 'Run k-means and DBSCAN on the same points and see where centroid-based and density-based clustering disagree.'],
        'Dimensionality reduction',
        ['explainer', 'Principal component analysis explained visually', 'Victor Powell and Lewis Lehe, Setosa', 'https://setosa.io/ev/principal-component-analysis/', 'Drag points in 2D and 3D and watch the principal components turn to follow the spread of the data.'],
        ['playground', 'Interactive t-SNE online', 'JEFworks Lab', 'https://jefworks.github.io/tsne-online/', 'Run t-SNE (t-distributed stochastic neighbor embedding) on example or pasted data and see how perplexity and other settings change the picture.'],
        ['playground', 'A 3D playground for t-SNE', 'wedadanbtawi95.github.io', 'https://wedadanbtawi95.github.io/tsne/', 'Run t-SNE on 3D shapes such as a sphere, a torus or linked rings, and change perplexity and step size.'],
        ['explainer', 'Understanding UMAP', 'Andy Coenen and Adam Pearce, Google PAIR', 'https://pair-code.github.io/understanding-umap/', 'An interactive article on how UMAP (uniform manifold approximation and projection) works, how its settings matter and how it compares with t-SNE.'],
        ['playground', 'UMAP Playground', 'John Alexis Guerra Gómez', 'https://johnguerra.co/viz/umapPlayground/', 'Load your own table of data and run UMAP on it live in the browser.'],
        ['explainer', 'An interactive introduction to autoencoders', 'Donald Bertucci, Oregon State University', 'https://introduction-to-autoencoders.vercel.app/', 'Train a small autoencoder in your browser and see how it squeezes data down and rebuilds it.']
      ]
    },
    {
      id: 'nn', title: 'Neural networks and deep learning', color: 'teal', sec: 'perceptron',
      blurb: 'How a network computes, how it learns by gradient descent and backpropagation, and the main architectures.',
      items: [
        'Videos',
        ['video', 'But what is a neural network?', '3Blue1Brown · Deep learning, chapter 1', 'https://www.youtube.com/watch?v=aircAruvnKk', 'Neurons, layers and weights, built up on a digit-recognition example.'],
        ['video', 'Gradient descent, how neural networks learn', '3Blue1Brown · Deep learning, chapter 2', 'https://www.youtube.com/watch?v=IHZwWFHWa-w', 'The cost function and walking downhill on it.'],
        ['video', 'Backpropagation, intuitively', '3Blue1Brown · Deep learning, chapter 3', 'https://www.youtube.com/watch?v=Ilg3gGewQ5U', 'What backpropagation does, without the formulas.'],
        ['video', 'Backpropagation calculus', '3Blue1Brown · Deep learning, chapter 4', 'https://www.youtube.com/watch?v=tIeHLnjs5U8', 'The chain rule behind backpropagation, one weight at a time.'],
        ['video', 'Universal approximation theorem', 'Serrano Academy', 'https://www.youtube.com/watch?v=wen3221_3gU', 'Why one hidden layer with enough neurons can approximate any continuous function.'],
        ['video', 'Visualization of the universal approximation theorem', 'Hugo Mougard', 'https://www.youtube.com/watch?v=Ln8pV1AXAgQ', 'A short animation of the universal approximation theorem at work.'],
        ['video', 'Neural network 3D simulation', 'Denis Dmitriev', 'https://www.youtube.com/watch?v=3JQ3hYko51Y', 'A 3D view of the activations in a digit-recognition network.'],
        ['video', 'The moment we stopped understanding AI [AlexNet]', 'Welch Labs', 'https://www.youtube.com/watch?v=UZDiGooFs54', 'What AlexNet learned in 2012 and why deep networks became hard to interpret, a turning point for artificial intelligence (AI).'],
        ['video', 'Neural Networks (playlist)', 'Serrano Academy', 'https://www.youtube.com/playlist?list=PLs8w1Cdi-zvavXlPXEAsWIh4Cgh83pZPO', 'Friendly, picture-first explanations of neural networks and how they train.'],
        'Try it in the browser',
        ['playground', 'A Machine Learning Playground', 'Scienxlab', 'https://playground.scienxlab.org/', 'An extended TensorFlow Playground with regression and a choice of loss functions.'],
        ['playground', 'Neural Network Playground', 'Chris Deotte', 'https://www.ccom.ucsd.edu/~cdeotte/programs/neuralnetwork.html', 'Click points and watch a one-hidden-layer network combine straight boundaries into curved ones.'],
        ['playground', 'Neural Network Simulator', 'MLaddict', 'https://www.mladdict.com/neural-network-simulator', 'A small feed-forward network trained by backpropagation in your browser.'],
        ['playground', 'Neural Network Playground (Hugging Face Space)', 'ameerazam08', 'https://huggingface.co/spaces/ameerazam08/neural-network-playground', 'Build a network by dragging in layers, change the settings and watch data flow forward and gradients flow back.'],
        ['explainer', 'Neural network animations', 'Neural Networks from Scratch (sentdex)', 'https://nnfs.io/neural_network_animations', 'Short animations of the forward pass, backpropagation and optimizers.'],
        ['explainer', 'CNN Explainer', 'Polo Club, Georgia Tech', 'https://poloclub.github.io/cnn-explainer/', 'Click through every layer of a small convolutional neural network (CNN) classifying an image.'],
        ['playground', '3D visualization of a convolutional network', 'Adam Harley', 'https://adamharley.com/nn_vis/cnn/3d.html', 'Draw a digit and fly around a 3D view of every activation in a small convolutional network that reads it.'],
        ['explainer', 'Loss Landscape', 'losslandscape.com', 'https://losslandscape.com/', 'Videos and images of the loss surfaces that training moves across, between research and art.'],
        'Reading and code',
        ['article', 'The Neural Network Zoo', 'Fjodor van Veen, Asimov Institute', 'https://www.asimovinstitute.org/neural-network-zoo/', 'One chart of dozens of network types, each with a short description.'],
        ['article', 'Six types of neural networks to know about', 'SabrePC', 'https://www.sabrepc.com/blog/Deep-Learning-and-AI/6-types-of-neural-networks-to-know-about', 'A short vendor-blog overview of six common network types.'],
        ['article', 'Neural network architecture visualization', 'Kaggle discussion', 'https://www.kaggle.com/discussions/general/442364', 'A community post listing tools for drawing network architectures.'],
        ['code', 'Tools to design or visualize the architecture of a neural network', 'Ashish Patel (GitHub)', 'https://github.com/ashishpatel26/Tools-to-Design-or-Visualize-Architecture-of-Neural-Network', 'A list of tools for drawing network diagrams for reports and slides.'],
        ['notes', 'Introduction to neural networks (slides)', 'Philipp Koehn, Johns Hopkins', 'http://mt-class.org/jhu/slides/lecture-nn-intro.pdf', 'Lecture slides on neurons, layers and training.'],
        ['notes', 'Machine Translation (course)', 'Philipp Koehn, Johns Hopkins', 'http://mt-class.org/jhu/syllabus.html', 'A full course that goes from neural networks to attention and neural machine translation.'],
        'Physics-informed neural networks',
        ['paper', 'Physics informed deep learning (Part I)', 'Raissi, Perdikaris and Karniadakis', 'https://arxiv.org/abs/1711.10561', 'The paper that named the method: one network fitted to data and to the residual of a differential equation at once.'],
        ['code', 'DeepXDE', 'Lu Lu and contributors', 'https://deepxde.readthedocs.io/', 'A Python library for physics-informed networks: describe the equation, the region and the conditions, and it builds the loss and trains.'],
        ['tool', 'PhysicsNeMo', 'NVIDIA', 'https://developer.nvidia.com/physicsnemo', 'An open-source framework for physics-informed models and neural operators on engineering-size problems.']
      ]
    },
    {
      id: 'rl', title: 'Reinforcement learning', color: 'green', sec: 'mdp',
      blurb: 'In reinforcement learning (RL), an agent learns to act by trial and error from rewards: Markov decision processes, Q-learning and policy methods.',
      items: [
        ['playground', 'The Beginner\'s RL Playground', 'Arthur Juliani', 'https://awjuliani.github.io/web-rl-playground/', 'Build a small grid world with goals and hazards, then watch Q-learning, SARSA (state, action, reward, state, action), Monte Carlo or actor-critic learn it, changing the learning rate, discount and exploration as you go.'],
        ['course', 'Deep Reinforcement Learning Course', 'Hugging Face', 'https://huggingface.co/learn/deep-rl-course', 'Free course from Q-learning to proximal policy optimization (PPO), with hands-on agents.'],
        ['book', 'Reinforcement Learning: An Introduction (2nd ed.)', 'Sutton & Barto, MIT Press, 2018', 'http://incompleteideas.net/book/the-book-2nd.html', 'The standard reinforcement-learning text; free PDF.']
      ]
    },
    {
      id: 'llm', title: 'Transformers and large language models', color: 'purple', sec: 'self-attention',
      blurb: 'Tokens, embeddings, attention and the transformer, and how large language models are built.',
      items: [
        'Videos',
        ['video', 'Large language models explained briefly', '3Blue1Brown', 'https://www.youtube.com/watch?v=LPZh9BOjkQs', 'An eight-minute overview of what an LLM is and how it is trained.'],
        ['video', 'Transformers, the tech behind LLMs', '3Blue1Brown · Deep learning, chapter 5', 'https://www.youtube.com/watch?v=wjZofJX0v4M', 'Embeddings, the flow of data through a transformer and the final softmax.'],
        ['video', 'Attention in transformers, step-by-step', '3Blue1Brown · Deep learning, chapter 6', 'https://www.youtube.com/watch?v=eMlx5fFNoYc', 'Queries, keys and values, drawn out.'],
        ['video', 'How might LLMs store facts', '3Blue1Brown · Deep learning, chapter 7', 'https://www.youtube.com/watch?v=9-Jl0dxWQs8', 'What the feed-forward layers of a transformer may be doing.'],
        ['video', 'How positional encoding works in transformers', 'BrainDrain', 'https://www.youtube.com/watch?v=T3OT8kqoqjc', 'Why a transformer needs position information and how positional encodings add it.'],
        ['video', "Let's build GPT: from scratch, in code, spelled out", 'Andrej Karpathy', 'https://www.youtube.com/watch?v=kCc8FmEb1nY', 'Two hours of writing a small GPT in PyTorch, line by line.'],
        ['video', 'Large Language Models (playlist)', 'Serrano Academy', 'https://www.youtube.com/playlist?list=PLs8w1Cdi-zva4fwKkl9EK13siFvL9Wewf', 'Attention, transformers and LLMs explained with simple pictures.'],
        'Try it in the browser',
        ['playground', 'Tokenizer', 'OpenAI', 'https://platform.openai.com/tokenizer', 'Paste text and see how it splits into tokens and how many there are.'],
        ['explainer', 'LLM Visualization', 'Brendan Bycroft', 'https://bbycroft.net/llm', 'A 3D walk through every step of a small GPT, matrix by matrix.'],
        ['explainer', 'Transformer Explainer', 'Polo Club, Georgia Tech', 'https://poloclub.github.io/transformer-explainer/', 'A live GPT-2 with temperature and sampling controls you can change.'],
        'Reading and code',
        ['paper', 'Attention is all you need', 'Vaswani et al., 2017', 'https://arxiv.org/abs/1706.03762', 'The paper that introduced the transformer.'],
        ['paper', 'Transformer Explainer: learning LLM transformers with interactive visual explanation and experimentation', 'Cho et al., 2024', 'https://arxiv.org/abs/2408.04619', 'The paper behind the Transformer Explainer tool.'],
        ['notes', 'The transformer architecture: a visual guide', 'Hendrik Erz', 'https://www.hendrik-erz.de/storage/app/media/pdf/Transformers_v1.1.pdf', 'A long illustrated PDF that follows data through a transformer.'],
        ['paper', 'Language models are few-shot learners (GPT-3)', 'Brown et al., 2020', 'https://arxiv.org/abs/2005.14165', 'Scaling a language model to 175 billion parameters and prompting it with examples.'],
        ['paper', 'LLaMA: open and efficient foundation language models', 'Touvron et al., 2023', 'https://arxiv.org/abs/2302.13971', 'The first LLaMA models, trained only on public data.'],
        ['article', 'GPT in 60 lines of NumPy', 'Jay Mody', 'https://jaykmody.com/blog/gpt-from-scratch/', 'A complete GPT-2 forward pass in plain NumPy, explained line by line.'],
        ['code', 'nanoGPT', 'Andrej Karpathy (GitHub)', 'https://github.com/karpathy/nanoGPT', 'A small, readable code base for training and fine-tuning GPT models.'],
        ['code', 'LLMs from scratch', 'Sebastian Raschka (GitHub)', 'https://github.com/rasbt/LLMs-from-scratch', 'Code notebooks for building, pretraining and fine-tuning a GPT-like model step by step.'],
        ['course', 'How Transformer LLMs Work', 'DeepLearning.AI with Jay Alammar and Maarten Grootendorst', 'https://www.deeplearning.ai/courses/how-transformer-llms-work', 'Short course on tokenizers, attention and the transformer block, with code.'],
        ['course', 'Attention in Transformers: Concepts and Code in PyTorch', 'DeepLearning.AI with StatQuest', 'https://www.deeplearning.ai/courses/attention-in-transformers-concepts-and-code-in-pytorch', 'Short course that codes self-attention and masked attention in PyTorch.'],
        ['course', 'Pretraining LLMs', 'DeepLearning.AI with Upstage', 'https://www.deeplearning.ai/courses/pretraining-llms', 'Short course on data preparation and pretraining a small LLM.']
      ]
    },
    {
      id: 'prompt', title: 'Prompt engineering', color: 'orange', sec: 'prompting',
      blurb: 'How to write prompts that work, and the prompting methods behind reasoning and tool use.',
      items: [
        ['course', 'ChatGPT Prompt Engineering for Developers', 'DeepLearning.AI with OpenAI', 'https://www.deeplearning.ai/courses/chatgpt-prompt-eng', 'Short course on clear instructions, iterating on prompts and common tasks such as summarizing and transforming text.'],
        ['course', 'Building Systems with the ChatGPT API', 'DeepLearning.AI with OpenAI', 'https://www.deeplearning.ai/courses/chatgpt-building-system', 'Short course on calling a model through its application programming interface (API): chaining prompts, checking outputs and evaluating a small LLM application.'],
        ['article', 'Prompt engineering overview', 'Anthropic (Claude documentation)', 'https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview', 'Official guide to writing prompts for Claude models.'],
        ['code', 'Interactive prompt engineering tutorial', 'Anthropic (GitHub)', 'https://github.com/anthropics/prompt-eng-interactive-tutorial', 'Notebook lessons with exercises, from basic structure to complex prompts.'],
        ['article', 'Prompt engineering guide', 'OpenAI', 'https://developers.openai.com/api/docs/guides/prompt-engineering', 'Official guide to prompting OpenAI models.'],
        ['article', 'Prompt Engineering Guide', 'DAIR.AI', 'https://www.promptingguide.ai/', 'Open guide to prompting techniques, with examples and links to the papers.'],
        ['paper', 'Chain-of-thought prompting elicits reasoning in large language models', 'Wei et al., 2022', 'https://arxiv.org/abs/2201.11903', 'Showing worked reasoning steps in the prompt improves answers on math and logic problems.'],
        ['paper', 'PAL: program-aided language models', 'Gao et al., 2022', 'https://arxiv.org/abs/2211.10435', 'The model writes a short program and a Python interpreter computes the answer.']
      ]
    },
    {
      id: 'tune', title: 'Fine-tuning and alignment', color: 'green', sec: 'fine-tuning',
      blurb: 'Adapting a pretrained model: parameter-efficient fine-tuning, instruction tuning, reinforcement learning from human feedback (RLHF) and preference optimization.',
      items: [
        'Fine-tuning',
        ['course', 'Finetuning Large Language Models', 'DeepLearning.AI with Lamini', 'https://www.deeplearning.ai/courses/finetuning-large-language-models', 'Short course on when to fine-tune, preparing data, training and evaluating.'],
        ['paper', 'LoRA: low-rank adaptation of large language models', 'Hu et al., 2021', 'https://arxiv.org/abs/2106.09685', 'Freeze the model and train two small matrices per layer instead.'],
        ['paper', 'QLoRA: efficient finetuning of quantized LLMs', 'Dettmers et al., 2023', 'https://arxiv.org/abs/2305.14314', 'LoRA on a 4-bit model, so large models fit on one graphics processing unit (GPU).'],
        ['paper', 'DoRA: weight-decomposed low-rank adaptation', 'Liu et al., 2024', 'https://arxiv.org/abs/2402.09353', 'Splits each weight into a size and a direction and adapts them separately.'],
        ['paper', 'The power of scale for parameter-efficient prompt tuning', 'Lester et al., 2021', 'https://arxiv.org/abs/2104.08691', 'Learn a few "soft prompt" vectors and keep the model frozen.'],
        ['paper', 'Scaling down to scale up: a guide to parameter-efficient fine-tuning', 'Lialin et al., 2023', 'https://arxiv.org/abs/2303.15647', 'A survey that sorts the many parameter-efficient methods into families.'],
        ['paper', 'On the effectiveness of parameter-efficient fine-tuning', 'Fu et al., 2022', 'https://arxiv.org/abs/2211.15583', 'Why tuning only a few parameters can still work well.'],
        ['paper', 'Scaling instruction-finetuned language models (Flan)', 'Chung et al., 2022', 'https://arxiv.org/abs/2210.11416', 'Fine-tuning on many tasks phrased as instructions makes models follow new instructions better.'],
        ['article', 'Introducing FLAN: more generalizable language models with instruction fine-tuning', 'Google Research blog, 2021', 'https://research.google/blog/introducing-flan-more-generalizable-language-models-with-instruction-fine-tuning/', 'A readable summary of instruction tuning and FLAN (Fine-tuned Language Net).'],
        'Learning from human feedback',
        ['course', 'Reinforcement Learning from Human Feedback', 'DeepLearning.AI with Google Cloud', 'https://www.deeplearning.ai/courses/reinforcement-learning-from-human-feedback', 'Short course on preference data, reward models and tuning an LLM with RLHF.'],
        ['video', 'Reinforcement learning from human feedback: from zero to ChatGPT', 'Hugging Face', 'https://www.youtube.com/watch?v=EAd4oQtEJOM', 'A recorded live session that walks through the whole RLHF pipeline.'],
        ['video', 'RLHF for training language models (playlist)', 'Serrano Academy', 'https://www.youtube.com/playlist?list=PLs8w1Cdi-zvYviYYw_V3qe6SINReGF5M-', 'RLHF, PPO and direct preference optimization (DPO) explained with pictures.'],
        ['video', 'Proximal policy optimization (PPO): how to train large language models', 'Serrano Academy', 'https://www.youtube.com/watch?v=TjHH_--7l8g', 'The reinforcement-learning algorithm used in classic RLHF.'],
        ['article', 'Fine-tuning 20B LLMs with RLHF on a 24GB consumer GPU', 'Hugging Face blog', 'https://huggingface.co/blog/trl-peft', 'Combining the TRL (Transformer Reinforcement Learning) and PEFT (parameter-efficient fine-tuning) libraries to run RLHF on modest hardware.'],
        ['paper', 'Training language models to follow instructions with human feedback (InstructGPT)', 'Ouyang et al., 2022', 'https://arxiv.org/abs/2203.02155', 'The RLHF recipe behind ChatGPT: demonstrations, a reward model, then PPO.'],
        ['paper', 'Learning to summarize from human feedback', 'Stiennon et al., 2020', 'https://arxiv.org/abs/2009.01325', 'An early, clear use of a learned reward model to improve summaries.'],
        ['paper', 'Proximal policy optimization algorithms', 'Schulman et al., 2017', 'https://arxiv.org/abs/1707.06347', 'The PPO algorithm.'],
        ['paper', 'Direct preference optimization: your language model is secretly a reward model', 'Rafailov et al., 2023', 'https://arxiv.org/abs/2305.18290', 'Learn from preference pairs directly, with no reward model and no reinforcement learning loop.']
      ]
    },
    {
      id: 'gen', title: 'Generative models: VAEs, GANs and diffusion', color: 'rose', sec: 'diffusion',
      blurb: 'Models that generate images and other data: variational autoencoders (VAEs), generative adversarial networks (GANs) and diffusion.',
      items: [
        ['paper', 'Auto-encoding variational Bayes (VAE)', 'Kingma & Welling, 2013', 'https://arxiv.org/abs/1312.6114', 'The paper that introduced the variational autoencoder.'],
        ['paper', 'Generative adversarial networks', 'Goodfellow et al., 2014', 'https://arxiv.org/abs/1406.2661', 'A generator and a discriminator trained against each other.'],
        ['paper', 'Deep unsupervised learning using nonequilibrium thermodynamics', 'Sohl-Dickstein et al., 2015', 'https://arxiv.org/abs/1503.03585', 'The first diffusion model: slowly add noise, then learn to remove it.'],
        ['paper', 'Denoising diffusion probabilistic models (DDPM)', 'Ho et al., 2020', 'https://arxiv.org/abs/2006.11239', 'The simpler training recipe that made diffusion models practical.'],
        ['explainer', 'Diffusion Explainer', 'Polo Club, Georgia Tech', 'https://poloclub.github.io/diffusion-explainer/', 'Watch Stable Diffusion turn noise into an image, step by step, from a prompt.'],
        ['playground', 'GAN Lab', 'Polo Club, Georgia Tech, with Google', 'https://poloclub.github.io/ganlab/', 'Train a small GAN in the browser and watch the generator and discriminator compete.'],
        ['video', 'Stanford CS236: Deep Generative Models (2023)', 'Stefano Ermon, Stanford Online', 'https://www.youtube.com/playlist?list=PLoROMvodv4rPOWA-omMM6STXaWW4FvJT8', 'A full graduate course on autoregressive models, VAEs, flows, GANs and diffusion.'],
        ['course', 'How Diffusion Models Work', 'DeepLearning.AI', 'https://www.deeplearning.ai/courses/diffusion-models', 'Short course that builds and trains a small diffusion model.'],
        ['course', 'Generative AI with Diffusion Models', 'NVIDIA Deep Learning Institute', 'https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-14+V1', 'Self-paced course on building a diffusion model with a U-Net.'],
        ['course', 'Generative Adversarial Networks (GANs) Specialization', 'DeepLearning.AI', 'https://www.deeplearning.ai/specializations/generative-adversarial-networks-gans', 'A three-course series on building and training GANs.']
      ]
    },
    {
      id: 'agents', title: 'Retrieval, agents and AI applications', color: 'blue', sec: 'rag',
      blurb: 'Grounding answers in your own documents, giving models tools, and frameworks for building LLM applications.',
      items: [
        'Retrieval-augmented generation',
        ['paper', 'Retrieval-augmented generation for knowledge-intensive NLP tasks', 'Lewis et al., 2020', 'https://arxiv.org/abs/2005.11401', 'The paper that named retrieval-augmented generation (RAG) for natural language processing (NLP): retrieve passages, then generate an answer from them.'],
        ['course', 'Building Agentic RAG with LlamaIndex', 'DeepLearning.AI with LlamaIndex', 'https://www.deeplearning.ai/courses/building-agentic-rag-with-llamaindex', 'Short course on agents that decide what to retrieve and how to answer over your documents.'],
        ['course', 'LangChain: Chat with Your Data', 'DeepLearning.AI with LangChain', 'https://www.deeplearning.ai/courses/langchain-chat-with-your-data', 'Short course on loading, splitting, embedding and retrieving documents for a chatbot.'],
        ['course', 'Multimodal RAG: Chat with Videos', 'DeepLearning.AI with Intel', 'https://www.deeplearning.ai/courses/multimodal-rag-chat-with-videos', 'Short course on retrieval over video frames and transcripts.'],
        ['course', 'Building RAG Agents with LLMs', 'NVIDIA Deep Learning Institute', 'https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-15+V1', 'Self-paced course on building and deploying a retrieval agent.'],
        ['course', 'Augment your LLM Using Retrieval-Augmented Generation', 'NVIDIA Deep Learning Institute', 'https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-16+V1', 'A one-hour introduction to the parts of a RAG pipeline.'],
        ['course', 'Techniques for Improving the Effectiveness of RAG Systems', 'NVIDIA Deep Learning Institute', 'https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-20+V1', 'Self-paced course on making retrieval more accurate.'],
        'Agents',
        ['paper', 'ReAct: synergizing reasoning and acting in language models', 'Yao et al., 2022', 'https://arxiv.org/abs/2210.03629', 'The model alternates between reasoning steps and tool calls.'],
        ['notes', 'Large Language Model Agents (MOOC, Fall 2024)', 'UC Berkeley', 'https://llmagents-learning.org/f24', 'A massive open online course (MOOC): recorded lectures by researchers who build agents, with slides and readings.'],
        ['notes', 'LLM Agents Hackathon', 'Berkeley RDI', 'https://rdi.berkeley.edu/llm-agents-hackathon/', 'The hackathon that ran with the MOOC, with project tracks and resources.'],
        ['course', 'Hugging Face Agents Course', 'Hugging Face', 'https://huggingface.co/learn/agents-course', 'Free course on how agents work and how to build them with several frameworks.'],
        ['article', 'Model Context Protocol', 'modelcontextprotocol.io', 'https://modelcontextprotocol.io/', 'The open standard for connecting AI applications to tools and data sources.'],
        ['course', 'Multi AI Agent Systems with crewAI', 'DeepLearning.AI with crewAI', 'https://www.deeplearning.ai/courses/multi-ai-agent-systems-with-crewai', 'Short course on teams of agents with roles, tools and tasks.'],
        ['course', 'Practical Multi AI Agents and Advanced Use Cases with crewAI', 'DeepLearning.AI with crewAI', 'https://www.deeplearning.ai/courses/practical-multi-ai-agents-and-advanced-use-cases-with-crewai', 'Short follow-up course with larger multi-agent projects.'],
        ['course', 'AI Agentic Design Patterns with AutoGen', 'DeepLearning.AI with Microsoft and Penn State', 'https://www.deeplearning.ai/courses/ai-agentic-design-patterns-with-autogen', 'Short course on reflection, tool use, planning and multi-agent conversation.'],
        ['course', 'AI Agents in LangGraph', 'DeepLearning.AI with LangChain and Tavily', 'https://www.deeplearning.ai/courses/ai-agents-in-langgraph', 'Short course that builds an agent from scratch, then with LangGraph.'],
        ['course', 'LLMs as Operating Systems: Agent Memory', 'DeepLearning.AI with Letta', 'https://www.deeplearning.ai/courses/llms-as-operating-systems-agent-memory', 'Short course on giving agents long-term memory they manage themselves.'],
        ['course', 'Building Your Own Database Agent', 'DeepLearning.AI with Microsoft', 'https://www.deeplearning.ai/courses/building-your-own-database-agent', 'Short course on an agent that answers questions by querying tables.'],
        'Frameworks for LLM applications',
        ['course', 'LangChain for LLM Application Development', 'DeepLearning.AI with LangChain', 'https://www.deeplearning.ai/courses/langchain', 'Short course on models, prompts, memory, chains and agents in LangChain.'],
        ['course', 'Functions, Tools and Agents with LangChain', 'DeepLearning.AI with LangChain', 'https://www.deeplearning.ai/courses/functions-tools-agents-langchain', 'Short course on function calling and building a conversational agent.'],
        ['course', 'Building AI Applications with Haystack', 'DeepLearning.AI with deepset', 'https://www.deeplearning.ai/courses/building-ai-applications-with-haystack', 'Short course on pipelines and agents in the Haystack framework.'],
        ['video', 'Compound AI systems and the DSPy framework', 'Omar Khattab, Berkeley LLM Agents MOOC', 'https://www.youtube.com/watch?v=JEMYuzrKLUw', 'A lecture by the creator of DSPy on programming, not prompting, LLM pipelines.'],
        ['course', 'Open Source Models with Hugging Face', 'DeepLearning.AI with Hugging Face', 'https://www.deeplearning.ai/courses/open-source-models-hugging-face', 'Short course on running open models for text, audio and images with a few lines of code.'],
        ['course', 'Building Generative AI Applications with Gradio', 'DeepLearning.AI with Hugging Face', 'https://www.deeplearning.ai/courses/huggingface-gradio', 'Short course on quick web demos for models with Gradio.'],
        'Safety and operations',
        ['course', 'Red Teaming LLM Applications', 'DeepLearning.AI with Giskard', 'https://www.deeplearning.ai/courses/red-teaming-llm-applications', 'Short course on finding the ways an LLM application can be made to fail.'],
        ['course', 'Safe and Reliable AI via Guardrails', 'DeepLearning.AI with Guardrails AI', 'https://www.deeplearning.ai/courses/safe-and-reliable-ai-via-guardrails', 'Short course on validating inputs and outputs of an LLM application.'],
        ['course', 'LLMOps', 'DeepLearning.AI with Google Cloud', 'https://www.deeplearning.ai/courses/llmops', 'Short course on LLM operations (LLMOps): pipelines for tuning, deploying and monitoring LLMs.']
      ]
    },
    {
      id: 'frontier', title: 'Scaling, efficiency and research frontiers', color: 'slate', sec: 'pretraining',
      blurb: 'Why bigger models keep getting better, mixtures of experts, state-space models, and a few papers worth knowing beyond the course.',
      items: [
        ['paper', 'Scaling laws for neural language models', 'Kaplan et al., 2020', 'https://arxiv.org/abs/2001.08361', 'Loss falls as a smooth power law in model size, data and compute.'],
        ['video', "AI can't cross this line and we don't know why", 'Welch Labs', 'https://www.youtube.com/watch?v=5eqRuVp65eY', 'A visual tour of scaling laws and the compute-efficient frontier.'],
        ['video', 'A visual guide to mixture of experts (MoE) in LLMs', 'Maarten Grootendorst', 'https://www.youtube.com/watch?v=sOPDGQjFcuM', 'How a router sends each token to a few expert sub-networks.'],
        ['article', 'A visual guide to mixture of experts (MoE)', 'Maarten Grootendorst', 'https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts', 'The same ideas as the video, as an illustrated article.'],
        ['paper', 'Mamba: linear-time sequence modeling with selective state spaces', 'Gu and Dao, 2023', 'https://arxiv.org/abs/2312.00752', 'A recurrent state-space layer that scales linearly with sequence length.'],
        ['article', 'A visual guide to Mamba and state space models', 'Maarten Grootendorst', 'https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state', 'From RNNs to state-space models and Mamba, in pictures.'],
        ['paper', 'A survey on mixture of experts in large language models', 'Cai et al., 2024', 'https://arxiv.org/abs/2407.06204', 'A map of MoE designs, training methods and applications.'],
        ['paper', 'On the opportunities and risks of foundation models', 'Bommasani et al., 2021', 'https://arxiv.org/abs/2108.07258', 'The Stanford report that named foundation models and surveyed their uses and risks.'],
        ['paper', 'Harnessing the power of LLMs in practice: a survey on ChatGPT and beyond', 'Yang et al., 2023', 'https://arxiv.org/abs/2304.13712', 'A practical guide to choosing and using LLMs for different tasks.'],
        ['paper', 'Flamingo: a visual language model for few-shot learning', 'Alayrac et al., 2022', 'https://arxiv.org/abs/2204.14198', 'An early model that takes images and text together.'],
        ['paper', 'Large concept models: language modeling in a sentence representation space', 'LCM team (Meta), 2024', 'https://arxiv.org/abs/2412.08821', 'Predicting the next sentence embedding instead of the next token.'],
        ['paper', 'Best-of-N jailbreaking', 'Hughes et al., 2024', 'https://arxiv.org/abs/2412.03556', 'Random small changes to a prompt, tried many times, can get past safety training.'],
        ['paper', 'A tutorial on energy-based learning', 'LeCun et al., 2006', 'http://yann.lecun.com/exdb/publis/orig/lecun-06.pdf', 'Learning as shaping an energy function, a different view of many models.'],
        ['video', 'The energy-based learning model', 'Yann LeCun, Mathematical Picture Language seminar', 'https://www.youtube.com/watch?v=4lthJd3DNTM', 'A talk on energy-based models and self-supervised learning.'],
        ['paper', 'TensorFlow: a system for large-scale machine learning', 'Abadi et al., OSDI 2016', 'https://www.usenix.org/conference/osdi16/technical-sessions/presentation/abadi', 'How a deep-learning framework is built to run on many machines.'],
        ['notes', 'Large Language Model Systems (11-868)', 'Carnegie Mellon University', 'https://llmsystem.github.io/llmsystem2025spring/docs/Syllabus/', 'A course on the systems side of LLMs: GPUs, distributed training and fast inference.']
      ]
    },
    {
      id: 'practice-data', title: 'Real-world data: imbalance, missing values and leakage', color: 'orange', sec: 'messy-data',
      blurb: 'Most projects fail on the data, not on the choice of model. Guides to the traps and the tools that avoid them.',
      items: [
        ['article', 'Common pitfalls and recommended practices', 'scikit-learn', 'https://scikit-learn.org/stable/common_pitfalls.html', 'How preprocessing outside a pipeline leaks test information, with fixes.'],
        ['article', 'Imputation of missing values', 'scikit-learn', 'https://scikit-learn.org/stable/modules/impute.html', 'Simple, nearest-neighbor and iterative ways to fill gaps, and missing-value indicators.'],
        ['tool', 'imbalanced-learn', 'scikit-learn-contrib', 'https://imbalanced-learn.org/', 'Over- and under-sampling (including SMOTE) that plugs into scikit-learn pipelines.'],
        ['article', 'Column transformer with mixed types', 'scikit-learn', 'https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html', 'One pipeline that scales numbers, encodes categories and fills gaps.']
      ]
    },
    {
      id: 'explain', title: 'Explainability, uncertainty and privacy', color: 'gold', sec: 'explainability',
      blurb: 'Why a model decided something, how far to trust its confidence, and how to learn from data you cannot collect in one place.',
      items: [
        'Explaining predictions',
        ['book', 'Interpretable Machine Learning', 'Christoph Molnar', 'https://christophm.github.io/interpretable-ml-book/', 'A free book on permutation importance, partial dependence, LIME, Shapley values and their limits.'],
        ['tool', 'SHAP', 'Scott Lundberg and contributors', 'https://shap.readthedocs.io/', 'Shapley-value explanations for any model, with fast exact versions for tree ensembles.'],
        ['article', 'Permutation feature importance', 'scikit-learn', 'https://scikit-learn.org/stable/modules/permutation_importance.html', 'Shuffle a column, watch the score drop, and the caveats with correlated features.'],
        ['article', 'Partial dependence and individual conditional expectation', 'scikit-learn', 'https://scikit-learn.org/stable/modules/partial_dependence.html', 'How the prediction changes as one feature moves, on average and for each example.'],
        ['tool', 'Captum', 'PyTorch', 'https://captum.ai/', 'Saliency maps, integrated gradients and other attributions for PyTorch models.'],
        'Uncertainty and calibration',
        ['article', 'Probability calibration', 'scikit-learn', 'https://scikit-learn.org/stable/modules/calibration.html', 'Reliability curves, Platt scaling and isotonic regression.'],
        ['paper', 'On calibration of modern neural networks', 'Guo et al., 2017', 'https://arxiv.org/abs/1706.04599', 'Deep networks are overconfident, and one temperature parameter fixes much of it.'],
        ['paper', 'A gentle introduction to conformal prediction', 'Angelopoulos and Bates', 'https://arxiv.org/abs/2107.07511', 'Prediction sets with a coverage guarantee, explained with code.'],
        'Privacy-preserving learning',
        ['paper', 'Communication-efficient learning of deep networks from decentralized data', 'McMahan et al., 2017', 'https://arxiv.org/abs/1602.05629', 'The paper that introduced federated averaging.'],
        ['paper', 'Deep learning with differential privacy', 'Abadi et al., 2016', 'https://arxiv.org/abs/1607.00133', 'DP-SGD: clip each example\'s gradient, add noise, and count the privacy spent.'],
        ['tool', 'Flower', 'Flower Labs', 'https://flower.ai/', 'An open-source framework for federated learning with PyTorch, TensorFlow and others.'],
        ['tool', 'Opacus', 'PyTorch', 'https://opacus.ai/', 'Train PyTorch models with differential privacy in a few lines.'],
        ['tool', 'InterpretML', 'Microsoft', 'https://interpret.ml/', 'Glass-box models (explainable boosting) and black-box explainers in one package.'],
        ['tool', 'LIME', 'Ribeiro, Singh and Guestrin', 'https://github.com/marcotcr/lime', 'The reference code for local surrogate explanations.'],
        ['tool', 'MAPIE', 'scikit-learn-contrib', 'https://mapie.readthedocs.io/', 'Conformal prediction intervals and sets for any scikit-learn model.'],
        ['tool', 'OpenDP', 'OpenDP project', 'https://opendp.org/', 'Open-source building blocks for differentially private statistics.'],
        ['tool', 'TensorFlow Federated', 'Google', 'https://www.tensorflow.org/federated', 'Federated learning experiments on TensorFlow.']
      ]
    },
    {
      id: 'vision', title: 'Computer vision in practice: transfer, detection and segmentation', color: 'blue', sec: 'transfer-learning',
      blurb: 'Start from a pretrained network, find objects, outline them pixel by pixel, and learn features without labels.',
      items: [
        ['notes', 'Transfer learning', 'CS231n, Stanford University', 'https://cs231n.github.io/transfer-learning/', 'When to freeze a pretrained network and when to fine-tune it, by dataset size and similarity.'],
        ['tool', 'torchvision models', 'PyTorch', 'https://pytorch.org/vision/stable/models.html', 'Pretrained classification, detection and segmentation networks with their preprocessing.'],
        ['tool', 'timm (PyTorch Image Models)', 'Hugging Face', 'https://huggingface.co/docs/timm/index', 'Hundreds of pretrained image backbones behind one function call.'],
        ['tool', 'Ultralytics YOLO', 'Ultralytics', 'https://docs.ultralytics.com/', 'Train and run YOLO detectors and segmenters; check its license before commercial use.'],
        ['playground', 'Segment Anything demo', 'Meta AI', 'https://segment-anything.com/', 'Click on any photo and watch a promptable model outline the object.'],
        ['paper', 'U-Net: convolutional networks for biomedical image segmentation', 'Ronneberger et al., 2015', 'https://arxiv.org/abs/1505.04597', 'The encoder-decoder with skip connections used far beyond medicine.'],
        ['paper', 'A simple framework for contrastive learning of visual representations', 'Chen et al., 2020', 'https://arxiv.org/abs/2002.05709', 'SimCLR: two augmented views of one image should land close together.'],
        ['article', 'Contrastive representation learning', 'Lilian Weng', 'https://lilianweng.github.io/posts/2021-05-31-contrastive/', 'A careful tour of contrastive losses and methods.'],
        ['tool', 'CVAT', 'CVAT.ai', 'https://www.cvat.ai/', 'Open-source tool for labeling boxes, polygons and masks.'],
        ['tool', 'Label Studio', 'HumanSignal', 'https://labelstud.io/', 'Open-source labeling for images, text and audio.'],
        ['tool', 'LightlySSL', 'Lightly', 'https://docs.lightly.ai/self-supervised-learning/', 'Self-supervised learning (SimCLR, MoCo, BYOL, DINO) in PyTorch.'],
        ['article', 'COCO detection evaluation', 'COCO consortium', 'https://cocodataset.org/#detection-eval', 'How AP and AP at different IoU thresholds are defined.']
      ]
    },
    {
      id: 'timeseries', title: 'Time-series forecasting', color: 'green', sec: 'time-series',
      blurb: 'Baselines, lags, seasonality and honest backtesting for sensor and demand data.',
      items: [
        ['book', 'Forecasting: Principles and Practice (3rd ed.)', 'Hyndman and Athanasopoulos', 'https://otexts.com/fpp3/', 'The free standard text: decomposition, baselines, exponential smoothing, ARIMA and evaluation.'],
        ['tool', 'statsmodels: time series analysis', 'statsmodels', 'https://www.statsmodels.org/stable/tsa.html', 'Autocorrelation, ARIMA and exponential smoothing in Python.'],
        ['tool', 'sktime', 'sktime', 'https://www.sktime.net/', 'A unified scikit-learn-style interface for forecasting and time-series learning.'],
        ['article', 'Time-related feature engineering', 'scikit-learn', 'https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html', 'Lags, calendar features and time-ordered cross-validation on bike-sharing demand.'],
        ['tool', 'Darts', 'Unit8', 'https://unit8co.github.io/darts/', 'One interface for classical and neural forecasting models, with backtesting.'],
        ['tool', 'Prophet', 'Meta', 'https://meta.github.io/prophet/', 'Additive trend-plus-seasonality forecasting for business series.']
      ]
    },
    {
      id: 'deploy', title: 'Deployment, edge AI and monitoring', color: 'teal', sec: 'deployment',
      blurb: 'From a notebook to a device or a service: export, shrink, serve and watch a model once it is live.',
      items: [
        ['tool', 'ONNX', 'Linux Foundation AI and Data', 'https://onnx.ai/', 'An open file format for models, so one framework can train and another can run.'],
        ['tool', 'ONNX Runtime', 'Microsoft', 'https://onnxruntime.ai/', 'Runs ONNX models fast on CPUs, GPUs, phones and the browser.'],
        ['playground', 'Netron', 'Lutz Roeder', 'https://netron.app/', 'Open a saved model file and see its layers and shapes as a graph.'],
        ['tool', 'LiteRT', 'Google AI Edge', 'https://ai.google.dev/edge/litert', 'The runtime formerly called TensorFlow Lite, for phones, embedded devices and microcontrollers.'],
        ['tool', 'Edge Impulse', 'Edge Impulse', 'https://edgeimpulse.com/', 'Collect sensor data, train a small model and deploy it to a microcontroller.'],
        ['tool', 'FastAPI', 'Sebastian Ramirez and contributors', 'https://fastapi.tiangolo.com/', 'Wrap a model in a web API with a few lines of Python.'],
        ['tool', 'MLflow', 'Linux Foundation', 'https://mlflow.org/', 'Track experiments, version models and package them for serving.'],
        ['tool', 'Evidently', 'Evidently AI', 'https://www.evidentlyai.com/', 'Reports and tests for data drift and model quality in production.'],
        ['course', 'Made With ML', 'Goku Mohandas', 'https://madewithml.com/', 'A free course on designing, testing, deploying and monitoring ML systems.']
      ]
    },
    {
      id: 'policy', title: 'AI policy, law and licenses', color: 'slate', sec: 'ai-policy-law',
      blurb: 'Official sources on AI regulation, copyright and licenses. Read the source, not a summary of a summary; none of this is legal advice.',
      items: [
        ['article', 'Regulation (EU) 2024/1689 (the AI Act)', 'EUR-Lex, European Union', 'https://eur-lex.europa.eu/eli/reg/2024/1689/oj', 'The official text of the EU Artificial Intelligence Act.'],
        ['article', 'AI Act', 'European Commission', 'https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai', 'The Commission\'s overview of the risk tiers and the timeline.'],
        ['article', 'AI Risk Management Framework', 'NIST', 'https://www.nist.gov/itl/ai-risk-management-framework', 'A voluntary US framework for mapping, measuring and managing AI risks.'],
        ['article', 'Copyright and artificial intelligence', 'U.S. Copyright Office', 'https://www.copyright.gov/ai/', 'Reports and guidance on AI training data and the copyright of AI-assisted works.'],
        ['article', 'The Open Source AI Definition', 'Open Source Initiative', 'https://opensource.org/ai/open-source-ai-definition', 'What a model must release to be called open source, beyond open weights.'],
        ['tool', 'Choose a License', 'GitHub', 'https://choosealicense.com/', 'Plain-language summaries of software licenses: what each permits and requires.'],
        ['article', 'About CC licenses', 'Creative Commons', 'https://creativecommons.org/share-your-work/cclicenses/', 'The six Creative Commons licenses used for data, images and text.'],
        ['article', 'Model cards', 'Hugging Face', 'https://huggingface.co/docs/hub/model-cards', 'Where a model\'s license, training data and limits are written down.'],
        ['article', 'Regulation (EU) 2026/1744 (the AI Act amendment)', 'EUR-Lex', 'https://eur-lex.europa.eu/eli/reg/2026/1744/oj', 'The 2026 amendment that moved the high-risk application dates.'],
        ['tool', 'AI Act Service Desk', 'European Commission', 'https://ai-act-service-desk.ec.europa.eu/', 'Official guidance and a compliance checker for the AI Act.'],
        ['article', 'SPDX License List', 'Linux Foundation', 'https://spdx.org/licenses/', 'Standard short identifiers for open-source licenses.']
      ]
    },
    {
      id: 'tools', title: 'Platforms and tools', color: 'teal', sec: 'tools', logos: true,
      blurb: 'Where to write and run code, try models, build applications and compare models, including what Texas A&M and others give students for free.',
      items: [
        'Write and run code',
        ['tool', 'Google Colab', '', 'https://colab.research.google.com/', 'Free Python notebooks in the browser, with GPUs.', 'googlecolab'],
        ['tool', 'Jupyter', '', 'https://jupyter.org/', 'Notebooks on your own computer.', 'jupyter'],
        ['tool', 'VS Code', '', 'https://code.visualstudio.com/', 'Code editor with Python and notebook support.', 'vscode'],
        ['tool', 'GitHub', '', 'https://github.com/', 'Host code, track versions and share projects.', 'github'],
        ['tool', 'Kaggle', '', 'https://www.kaggle.com/', 'Datasets, free notebooks and competitions.', 'kaggle'],
        ['tool', 'Replit', '', 'https://replit.com/', 'Code and deploy small apps in the browser.', 'replit'],
        'Try and call models',
        ['tool', 'Hugging Face', '', 'https://huggingface.co/', 'Open models, datasets and demo Spaces.', 'huggingface'],
        ['tool', 'OpenAI Platform', '', 'https://platform.openai.com/playground', 'Playground and API for OpenAI models.', 'openai'],
        ['tool', 'Google AI Studio', '', 'https://aistudio.google.com/', 'Try Gemini models and get an API key.', 'aistudio'],
        ['tool', 'Claude Developer Platform', '', 'https://platform.claude.com/', 'Console and API for Claude models.', 'anthropic'],
        'Run models on your own computer',
        ['tool', 'Ollama', '', 'https://ollama.com/', 'Download and run open models from the command line.', 'ollama'],
        ['tool', 'LM Studio', '', 'https://lmstudio.ai/', 'Desktop app to find and chat with local models.', 'lmstudio'],
        ['tool', 'AnythingLLM', '', 'https://anythingllm.com/', 'Desktop app to chat with your documents, locally.', 'anythingllm'],
        ['tool', 'Open WebUI', '', 'https://openwebui.com/', 'Self-hosted chat interface for local or API models.', 'openwebui'],
        'Build LLM applications',
        ['tool', 'LangChain', '', 'https://www.langchain.com/', 'Framework for chaining models, tools and data.', 'langchain'],
        ['tool', 'LangGraph', '', 'https://www.langchain.com/langgraph', 'Agents as graphs of steps with state.', 'langgraph'],
        ['tool', 'LlamaIndex', '', 'https://www.llamaindex.ai/', 'Framework for RAG and document agents.', 'llamaindex'],
        ['tool', 'DSPy', '', 'https://dspy.ai/', 'Program LLM pipelines and let it tune the prompts.', 'dspy'],
        ['tool', 'crewAI', '', 'https://www.crewai.com/', 'Teams of agents with roles and tasks.', 'crewai'],
        ['tool', 'AutoGen', '', 'https://microsoft.github.io/autogen/', 'Multi-agent conversations, from Microsoft.', 'autogen'],
        ['tool', 'Gradio', '', 'https://www.gradio.app/', 'Web demos for models in a few lines of Python.', 'gradio'],
        ['tool', 'Weights & Biases', '', 'https://wandb.ai/', 'Track and compare training runs.', 'weightsandbiases'],
        'At Texas A&M',
        ['tool', 'TAMU AI Services', '', 'https://www.it.tamu.edu/ai/index.html', 'University-approved AI tools, free with your NetID.', 'tamu'],
        ['tool', 'TAMU AI Chat', '', 'https://www.it.tamu.edu/ai/tools/standard-ai.html', 'GPT, Claude and Gemini in one secure university chat.', 'tamu'],
        ['tool', 'TAMU AI Gateway', '', 'https://www.it.tamu.edu/ai/tools/developer-ai.html', 'The same models from your code and coding agents, with a free daily allowance.', 'tamu'],
        ['tool', 'HPRC', '', 'https://hprc.tamu.edu/', 'The university clusters with GPUs, free for coursework and research.', 'tamu'],
        ['tool', 'HPRC Portal', '', 'https://hprc.tamu.edu/kb/User-Guides/Portal/', 'JupyterLab on the clusters, in your browser.', 'tamu'],
        ['tool', 'Data classification', '', 'https://www.it.tamu.edu/security-and-policy/it-policy/it-policy-guides/data-classification.html', 'Which data may go into which AI tool.', 'tamu'],
        'Free for students',
        ['tool', 'GitHub Student Developer Pack', '', 'https://education.github.com/pack', 'Copilot and partner offers for verified students.', 'github'],
        ['tool', 'NVIDIA API catalog', '', 'https://build.nvidia.com/', 'Try open models through a free API.', 'nvidia'],
        ['tool', 'NVIDIA Deep Learning Institute', '', 'https://www.nvidia.com/en-us/training/', 'Free self-paced courses.', 'nvidia'],
        ['tool', 'OpenRouter', '', 'https://openrouter.ai/models?max_price=0', 'Open models with a free tier behind one API.', 'openrouter'],
        ['tool', 'Azure for Students', '', 'https://azure.microsoft.com/en-us/free/students/', 'Cloud credit with a school email, no card.', 'azure'],
        ['tool', 'AWS Educate', '', 'https://aws.amazon.com/education/awseducate/', 'Free cloud training and hands-on labs.', 'aws'],
        'Compare models',
        ['tool', 'Arena', '', 'https://arena.ai/', 'Leaderboard from people voting between two anonymous answers.', 'arena'],
        ['tool', 'LiveBench', '', 'https://livebench.ai/', 'Benchmark with new questions added over time.', 'livebench']
      ]
    },
    {
      id: 'courses', title: 'More online courses', color: 'gold',
      blurb: 'Longer courses and course collections. Topic-specific short courses are listed in the groups above.',
      items: [
        'Free courses',
        ['course', 'Practical Deep Learning for Coders', 'fast.ai', 'https://course.fast.ai/', 'Top-down course: train real models first, then learn how they work.'],
        ['course', 'MIT 6.S191: Introduction to Deep Learning', 'MIT', 'https://introtodeeplearning.com/', 'Lectures and labs from MIT\'s short deep-learning course.'],
        ['course', 'Deep Reinforcement Learning Course', 'Hugging Face', 'https://huggingface.co/learn/deep-rl-course', 'Free course from Q-learning to PPO, with hands-on agents.'],
        ['course', 'Kaggle Learn', 'Kaggle', 'https://www.kaggle.com/learn', 'Short, free lessons on Python, machine learning and deep learning, in notebooks.'],
        ['course', 'OpenAI Academy', 'OpenAI', 'https://academy.openai.com/', 'Free videos and guides on using AI tools.'],
        ['notes', 'CS229: Machine Learning', 'Stanford University', 'https://cs229.stanford.edu/', 'Stanford\'s machine learning course, with lecture notes.'],
        ['notes', 'CS231n: Deep Learning for Computer Vision', 'Stanford University', 'https://cs231n.stanford.edu/', 'Stanford\'s course on convolutional networks and vision, with well-known notes.'],
        ['notes', 'CS224n: Natural Language Processing with Deep Learning', 'Stanford University', 'https://web.stanford.edu/class/cs224n/', 'Stanford\'s course on word vectors, transformers and LLMs.'],
        'NVIDIA Deep Learning Institute',
        ['course', 'Getting Started with Deep Learning', 'NVIDIA DLI', 'https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-01+V1', 'Hands-on introduction to training neural networks on GPUs.'],
        ['course', 'Generative AI Explained', 'NVIDIA DLI', 'https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-07+V1', 'A short, non-technical overview of generative AI.'],
        ['course', 'Introduction to Transformer-Based Natural Language Processing', 'NVIDIA DLI', 'https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-08+V1', 'Self-paced course on transformers for text tasks.'],
        ['course', 'Building LLM Applications with Prompt Engineering', 'NVIDIA DLI', 'https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-12+V2', 'Self-paced course on building applications with prompting and LangChain.'],
        ['course', 'Rapid Application Development with Large Language Models', 'NVIDIA DLI', 'https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-26+V1', 'Self-paced course from model basics to an LLM application.'],
        ['course', 'Synthetic Tabular Data Generation Using Transformers', 'NVIDIA DLI', 'https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-09+V1', 'Self-paced course on generating realistic tables of data.'],
        ['video', 'The Fast Path to Developing with LLMs', 'NVIDIA On-Demand', 'https://www.nvidia.com/en-us/on-demand/session/llmdevday23-01/', 'A one-hour talk on the quickest ways to start building with LLMs (free NVIDIA Developer login).'],
        ['video', 'Running Your Own LLM', 'NVIDIA On-Demand', 'https://www.nvidia.com/en-us/on-demand/session/llmdevday23-04/', 'A one-hour talk on hosting an open model yourself (free NVIDIA Developer login).'],
        'Coursera and other platforms',
        ['course', 'Generative AI with Large Language Models', 'Coursera · DeepLearning.AI and AWS', 'https://www.coursera.org/learn/generative-ai-with-llms', 'The LLM lifecycle: pretraining, fine-tuning, RLHF and deployment.'],
        ['course', 'Introduction to Generative AI', 'Coursera · Duke University', 'https://www.coursera.org/learn/intro-gen-ai', 'An introduction to generative AI and its uses.'],
        ['course', 'Generative AI for Software Development', 'Coursera · DeepLearning.AI', 'https://www.coursera.org/professional-certificates/generative-ai-for-software-development', 'Using LLMs to write, test and document code.'],
        ['course', 'IBM Generative AI Engineering', 'Coursera · IBM', 'https://www.coursera.org/professional-certificates/ibm-generative-ai-engineering', 'A long certificate program from Python to transformers, RAG and agents.'],
        ['course', 'Federated Learning', 'DeepLearning.AI with Flower', 'https://www.deeplearning.ai/courses/intro-to-federated-learning', 'Short course on training models across devices without moving the data.'],
        ['course', 'Pair Programming with a Large Language Model', 'DeepLearning.AI with Google', 'https://www.deeplearning.ai/courses/pair-programming-llm', 'Short course on using an LLM to write, explain and debug code.'],
        ['course', 'Reasoning with o1', 'DeepLearning.AI with OpenAI', 'https://www.deeplearning.ai/courses/reasoning-with-o1', 'Short course on prompting reasoning models.'],
        ['course', 'Collaborative Writing and Coding with OpenAI Canvas', 'DeepLearning.AI with OpenAI', 'https://www.deeplearning.ai/courses/collaborative-writing-and-coding-with-openai-canvas', 'Short course on editing documents and code side by side with a model.'],
        ['course', 'Build Long-Context AI Apps with Jamba', 'DeepLearning.AI with AI21 Labs', 'https://www.deeplearning.ai/courses/build-long-context-ai-apps-with-jamba', 'Short course on a hybrid transformer and state-space model for long inputs.']
      ]
    },
    {
      id: 'cheat', title: 'Cheatsheets', color: 'slate',
      blurb: 'Dense, illustrated summaries of whole courses, for review before an exam or a quick lookup. Each has a web version and a PDF.',
      items: [
        ['notes', 'CS 229 Machine Learning cheatsheets', 'Afshine and Shervine Amidi, Stanford', 'https://stanford.edu/~shervine/teaching/cs-229/', 'Supervised and unsupervised learning, deep learning, and tips on metrics and model selection, plus refreshers on probability and statistics and on linear algebra and calculus.'],
        ['notes', 'CS 230 Deep Learning cheatsheets', 'Afshine and Shervine Amidi, Stanford', 'https://stanford.edu/~shervine/teaching/cs-230/', 'Convolutional and recurrent networks, and practical tips such as data augmentation, batch normalization and initialization.'],
        ['notes', 'CS 221 Artificial Intelligence cheatsheets', 'Afshine and Shervine Amidi, Stanford', 'https://stanford.edu/~shervine/teaching/cs-221/', 'Reflex models, search and Markov decision processes, constraint satisfaction and Bayesian networks, and logic.']
      ]
    },
    {
      id: 'channels', title: 'YouTube channels', color: 'rose', logos: true,
      blurb: 'Channels that explain machine learning and AI well. Many have playlists on the topics of this course.',
      items: [
        ['video', '3Blue1Brown', '', 'https://www.youtube.com/@3blue1brown', 'Visual math, including the neural-network series.', 'yt-3blue1brown'],
        ['video', 'StatQuest', '', 'https://www.youtube.com/@statquest', 'Statistics and machine learning, one idea at a time.', 'yt-statquest'],
        ['video', 'Serrano Academy', '', 'https://www.youtube.com/@SerranoAcademy', 'Friendly explanations of machine learning (ML) and LLMs.', 'yt-serrano'],
        ['video', 'Andrej Karpathy', '', 'https://www.youtube.com/@AndrejKarpathy', 'Build neural networks and GPT from scratch.', 'yt-karpathy'],
        ['video', 'Jay Alammar', '', 'https://www.youtube.com/@arp_ai', 'Illustrated explanations of transformers and LLMs.', 'yt-alammar'],
        ['video', 'sentdex', '', 'https://www.youtube.com/@sentdex', 'Python and neural networks from scratch.', 'yt-sentdex'],
        ['video', 'Welch Labs', '', 'https://www.youtube.com/@WelchLabs', 'Deep dives into how AI models work.', 'yt-welchlabs'],
        ['video', 'Hugging Face', '', 'https://www.youtube.com/@HuggingFace/playlists', 'Course videos and talks on open models.', 'huggingface'],
        ['video', 'Stanford Online', '', 'https://www.youtube.com/@stanfordonline', 'Full Stanford AI and ML course lectures.', 'yt-stanford'],
        ['video', 'Prompt Engineering', '', 'https://www.youtube.com/@engineerprompt', 'Hands-on videos on new LLM tools and models.', 'yt-promptengineering']
      ]
    },
    {
      id: 'books', title: 'Books', color: 'purple',
      blurb: 'The four course books first, then other books worth having. Several are free to read online.',
      items: [
        'The course books',
        ['book', 'Machine Learning Refined (2nd ed.)', 'Watt, Borhani & Katsaggelos, Cambridge University Press, 2020', 'https://github.com/neonwatty/machine-learning-refined', 'Course book. Machine learning from optimization up, with Python notebooks (link: the book\'s code repository).'],
        ['book', 'Deep Learning: Foundations and Concepts', 'C. M. Bishop & H. Bishop, Springer, 2024', 'https://www.bishopbook.com/', 'Course book. A modern, careful treatment of deep learning; free to read online.'],
        ['book', 'Deep Learning', 'Goodfellow, Bengio & Courville, MIT Press, 2016', 'https://www.deeplearningbook.org/', 'Course book. The classic deep-learning text; free to read online.'],
        ['book', 'Generative Deep Learning (2nd ed.)', 'D. Foster, O\'Reilly, 2023', 'https://github.com/davidADSP/Generative_Deep_Learning_2nd_Edition', 'Course book. VAEs, GANs, diffusion and transformers with code (link: the book\'s code repository).'],
        'Free online books',
        ['book', 'Dive into Deep Learning', 'Zhang, Lipton, Li & Smola', 'https://d2l.ai/', 'Interactive book with runnable code for every chapter.'],
        ['book', 'Understanding Deep Learning', 'S. J. D. Prince, MIT Press, 2023', 'https://udlbook.github.io/udlbook/', 'Clear figures and Python notebooks; free PDF.'],
        ['book', 'Mathematics for Machine Learning', 'Deisenroth, Faisal & Ong, Cambridge University Press, 2020', 'https://mml-book.github.io/', 'The linear algebra, calculus and probability behind ML; free PDF.'],
        ['book', 'An Introduction to Statistical Learning, with Applications in Python', 'James, Witten, Hastie, Tibshirani & Taylor, Springer, 2023', 'https://www.statlearning.com/', 'Gentle, practical statistical learning with Python labs; free PDF.'],
        ['book', 'Reinforcement Learning: An Introduction (2nd ed.)', 'Sutton & Barto, MIT Press, 2018', 'http://incompleteideas.net/book/the-book-2nd.html', 'The standard reinforcement-learning text; free PDF.'],
        ['book', 'Speech and Language Processing (3rd ed. draft)', 'Jurafsky & Martin', 'https://web.stanford.edu/~jurafsky/slp3/', 'Language processing from n-grams to transformers and LLMs; free draft chapters.'],
        'More books',
        ['book', 'Hands-On Large Language Models', 'J. Alammar & M. Grootendorst, O\'Reilly, 2024', 'https://www.llm-book.com/', 'Visual, code-first guide to using and fine-tuning LLMs.'],
        ['book', 'Build a Large Language Model (From Scratch)', 'S. Raschka, Manning, 2024', 'https://www.manning.com/books/build-a-large-language-model-from-scratch', 'Write a GPT-like model in PyTorch, chapter by chapter.'],
        ['book', 'Deep Generative Modeling (2nd ed.)', 'J. M. Tomczak, Springer, 2024', 'https://link.springer.com/book/10.1007/978-3-031-64087-2', 'Autoregressive models, flows, VAEs, GANs and diffusion with code.'],
        ['book', 'The Coming Wave', 'M. Suleyman, 2023', 'https://the-coming-wave.com/', 'A non-technical book on how AI may change society, by a co-founder of DeepMind.']
      ]
    },
    {
      id: 'follow', title: 'Blogs, newsletters and people to follow', color: 'green',
      blurb: 'To keep up after the course: writers who explain new ideas clearly, and trackers of where the field is going.',
      items: [
        ['article', 'Sebastian Raschka', 'sebastianraschka.com', 'https://sebastianraschka.com/', 'Books, articles and code on deep learning and LLMs.'],
        ['article', 'Ahead of AI (newsletter)', 'Sebastian Raschka', 'https://magazine.sebastianraschka.com/', 'Long, careful write-ups of new LLM research.'],
        ['article', 'Jay Alammar\'s blog', 'jalammar.github.io', 'https://jalammar.github.io/', 'Illustrated guides to transformers, BERT (Bidirectional Encoder Representations from Transformers), GPT and more.'],
        ['article', 'Maarten Grootendorst', 'maartengrootendorst.com', 'https://www.maartengrootendorst.com/', 'Visual guides to LLM topics such as quantization and mixtures of experts.'],
        ['article', 'Lil\'Log', 'Lilian Weng', 'https://lilianweng.github.io/', 'Thorough survey posts on agents, diffusion, RLHF and more.'],
        ['article', 'Chip Huyen\'s blog', 'Chip Huyen', 'https://huyenchip.com/blog/', 'Building and running real AI systems.'],
        ['article', 'Simon Willison\'s weblog', 'Simon Willison', 'https://simonwillison.net/', 'Daily, hands-on notes on new models and tools.'],
        ['article', 'The Batch', 'DeepLearning.AI', 'https://www.deeplearning.ai/the-batch/', 'Weekly AI news with short explanations.'],
        ['article', 'Distill', 'distill.pub', 'https://distill.pub/', 'Interactive research articles on how neural networks work (archive).'],
        ['article', 'Polo Club of Data Science', 'Georgia Tech', 'https://poloclub.github.io/', 'The lab behind CNN Explainer, Transformer Explainer, Diffusion Explainer and GAN Lab; its page lists more interactive explainers.'],
        ['article', 'Epoch AI', 'epoch.ai', 'https://epoch.ai/', 'Data and charts on compute, model size and AI progress.'],
        ['article', 'AI Index Report', 'Stanford HAI', 'https://hai.stanford.edu/ai-index', 'A yearly report on AI research, industry, policy and public opinion.'],
        ['article', 'Mustafa Suleyman on the future of AI', 'TED Radio Hour, NPR', 'https://www.npr.org/2024/12/20/g-s1177-38654/ai-pioneer-mustafa-suleyman-shares-his-vision-for-the-future-of-ai', 'A radio episode with his talk and an interview on where AI is heading.']
      ]
    },
    {
      id: 'data', title: 'Datasets and finding papers', color: 'orange', sec: 'data',
      blurb: 'For your project: where to find data, and how to find and read papers.',
      items: [
        ['tool', 'Hugging Face Datasets', 'Hugging Face', 'https://huggingface.co/datasets', 'Hundreds of thousands of datasets that load in one line of Python.'],
        ['tool', 'UCI Machine Learning Repository', 'UC Irvine', 'https://archive.ics.uci.edu/', 'Classic tabular datasets with descriptions.'],
        ['tool', 'Kaggle Datasets', 'Kaggle', 'https://www.kaggle.com/datasets', 'Datasets shared by the community, often with example notebooks.'],
        ['tool', 'Hugging Face Papers', 'Hugging Face', 'https://huggingface.co/papers', 'Daily list of new AI papers, with links to code and models.'],
        ['tool', 'arXiv: machine learning, recent', 'arXiv', 'https://arxiv.org/list/cs.LG/recent', 'Where most ML papers appear first, free to read.']
      ]
    }
  ]
};
