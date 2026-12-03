"""What each section's mind map shows (see secmaps.py). Key: lecture path without .html.
Each part: (palette color, title, picture name from secmaps.PICS, branch label, [(unit id or its last part, entry label), ...]).
Four parts: left-top, right-top, left-bottom, right-bottom. Five parts: the first goes on top (one entry), then the same four.
Order the parts as the section teaches them. Budgets: side titles 13 characters, top title 20, entries 21, branch labels 15."""
SPECS = {}
def S(path, parts, **kw): SPECS[path] = dict(parts=parts, **kw)

# ------------------------------------------------------------------ Chapter 1
S('ch01/01-what-is-ai', [
    ('p-slate', 'Why it matters', 'people', 'start here', [('demand', 'Demand for AI skills')]),
    ('p-blue', 'Four words', 'layers', 'name them', [('words', 'One picture'), ('nest', 'Nested circles'), ('terms', 'Ring by ring')]),
    ('p-teal', 'Rules or data', 'code', 'how it learns', [('rules', 'Written or learned'), ('ingredients', 'Three ingredients')]),
    ('p-purple', 'Three kinds', 'tree', 'sort them', [('kinds', 'Three kinds'), ('discgen', 'Two model types')]),
    ('p-orange', 'Choosing', 'checklist', 'choose', [('estmap', 'Estimator map'), ('cheat', 'Step by step'), ('sort', 'Sort it')]),
])
S('ch01/02-history', [
    ('p-slate', 'The big picture', 'timeline', 'start here', [('timeline', 'The timeline')]),
    ('p-blue', 'Early years', 'neuron', 'it begins', [('booms', 'Booms and winters'), ('birth', 'A name, a machine'), ('perceptron', 'One perceptron'), ('winters', 'Two winters')]),
    ('p-teal', 'Comebacks', 'net', 'it returns', [('revival', 'Hidden layers train'), ('games', 'Champions beaten'), ('alexnet', '2012: AlexNet')]),
    ('p-orange', 'Deep learning', 'bars', 'it scales', [('imagenet', 'ImageNet errors'), ('order', 'Put it in order')]),
    ('p-purple', 'Transformers', 'icon:tf', 'today', [('transformer', '2017 to today'), ('everywhere', 'Everywhere'), ('family', 'The family'), ('family2', 'Model by model')]),
])
S('ch01/03-genai-today', [
    ('p-slate', 'Why it took off', 'people', 'start here', [('million', 'Why everyone noticed')]),
    ('p-blue', 'Next word', 'seq', 'one operation', [('loop', 'One operation'), ('tokens', 'Tokens'), ('bigram', 'Smallest model'), ('sim', 'Try it')]),
    ('p-teal', 'Sampling', 'dice', 'add chance', [('temp', 'Temperature')]),
    ('p-gold', 'Training', 'layers', 'two stages', [('pretrain', 'Pretraining'), ('finetune', 'Fine-tuning'), ('stack', 'The AI stack')]),
    ('p-rose', 'Limits', 'warning', 'know limits', [('makes', 'What it makes')]),
])
S('ch01/04-responsible-ai', [
    ('p-slate', 'Risks at a glance', 'warning', 'start here', [('risks', 'Limits and risks')]),
    ('p-blue', 'Fairness', 'balance', 'be fair', [('bias', 'Sources of bias'), ('rates', 'Two groups'), ('sim', 'One threshold'), ('fairness', 'Many definitions')]),
    ('p-teal', 'Privacy', 'lock', 'be safe', [('privacy', 'Privacy'), ('security', 'Prompt injection')]),
    ('p-orange', 'Wrong answers', 'qmark', 'check it', [('syco', 'Agreeing too readily'), ('limits', 'Hallucination'), ('whyhal', 'Why it happens'), ('sense', 'Zebra or crosswalk?')]),
    ('p-purple', 'Society', 'people', 'look wider', [('society', 'Wider costs'), ('jobs', 'Jobs'), ('principles', 'Core principles'), ('integrity', 'Academic integrity')]),
])
S('ch01/05-prompting', [
    ('p-blue', 'The prompt', 'icon:prompt', 'start here', [('what', 'All the model has')]),
    ('p-teal', 'Structure', 'chat', 'structure it', [('anatomy', 'Anatomy'), ('builder', 'Build a prompt'), ('beforeafter', 'Before and after')]),
    ('p-gold', 'Techniques', 'checklist', 'add examples', [('shots', 'Zero- and few-shot'), ('steps', 'Ask for steps')]),
    ('p-rose', 'Refinement', 'loop', 'check it', [('iterate', 'Iterate, verify'), ('failures', 'Failure patterns')]),
])
S('ch01/06-tools', [
    ('p-slate', 'Python ecosystem', 'code', 'start here', [('ecosystem', 'Libraries at a glance')]),
    ('p-blue', 'Write and run', 'chip', 'run it', [('where', 'Where code runs'), ('libs', 'Fit and predict'), ('gpu', 'Why GPUs')]),
    ('p-gold', 'Hugging Face', 'hflogo', 'open models', [('hub', 'The Hub'), ('modelcard', 'Model cards'), ('hubtasks', 'Find a model'), ('hflibs', 'Its libraries')]),
    ('p-purple', 'Assistants', 'chat', 'help you code', [('assistants', 'Coding assistants')]),
    ('p-teal', 'Choose a tool', 'checklist', 'pick one', [('match', 'Which tool when'), ('learn', 'Keep learning')]),
])

S('ch01/07-leaderboards', [
    ('p-blue', 'Where to look', 'podium', 'start here', [('sites', 'Ranking sites'), ('live', 'Live rankings')]),
    ('p-teal', 'Three ways', 'balance', 'compare', [('ways', 'Three ways to rank'), ('aa', 'Speed and price')]),
    ('p-gold', 'Arenas', 'people', 'vote', [('arena', 'How an arena works'), ('elo', 'The Elo update')]),
    ('p-orange', 'Benchmarks', 'checklist', 'test', [('bench', 'Common benchmarks'), ('more', 'By task'), ('critical', 'Read critically')]),
    ('p-green', 'Choose', 'funnel', 'decide', [('pick', 'For your task')]),
])
S('ch01/09-agent-platforms', [
    ('p-slate', 'An agent', 'icon:agent', 'start here', [('agents', 'An agent at work')]),
    ('p-blue', 'How it works', 'spark', 'the loop', [('agentparts', 'The parts'), ('agentcaps', 'What agents add'), ('agentprops', 'Why organizations')]),
    ('p-teal', 'Designs', 'graph', 'organize', [('agenttypes', 'Kinds of agents'), ('agentarch', 'System designs'), ('agentkit', 'Agents, workflows')]),
    ('p-gold', 'Three ways', 'layers', 'build one', [('nocode', 'No-code'), ('hosted', 'Hosted platforms'), ('code', 'Code frameworks')]),
    ('p-purple', 'Choose', 'checklist', 'pick one', [('ways', 'Three ways'), ('choose', 'For your project')]),
])
S('ch01/08-building-apis', [
    ('p-blue', 'The API', 'icon:api', 'start here', [('api', 'Request, response'), ('providers', 'Every provider'), ('first', 'Your first call')]),
    ('p-teal', 'Routes', 'graph', 'direct or not', [('openrouter', 'OpenRouter'), ('direct', 'Direct or router?'), ('switch', 'Comparing prices')]),
    ('p-gold', 'Cost, format', 'bars', 'plan it', [('cost', 'What a call costs'), ('structured', 'Readable replies')]),
    ('p-rose', 'Safety', 'icon:sec', 'stay safe', [('safety', 'Keys, limits, data')]),
])
S('ch01/10-vibe-coding', [
    ('p-slate', 'The idea', 'chat', 'start here', [('what', 'What it means')]),
    ('p-teal', 'Tools', 'icon:tool', 'pick a tool', [('spectrum', 'Autocomplete to agent'), ('tools', 'The tools'), ('artifacts', 'Artifacts')]),
    ('p-purple', 'Agents', 'icon:agent', 'watch it', [('loop', 'The agent loop'), ('session', 'An agent at work')]),
    ('p-orange', 'Good habits', 'checklist', 'habits', [('goodbad', 'Shines and fails'), ('habits', 'Good habits'), ('example', 'Write a spec')]),
    ('p-blue', 'Second view', 'people', 'check it', [('codex', 'Codex review'), ('advisor', 'The advisor'), ('second', 'Which one when')]),
])
S('ch01/11-github', [
    ('p-slate', 'A repository', 'book', 'start here', [('what', 'One page')]),
    ('p-blue', 'Get it', 'code', 'copy it', [('git', 'Clones and forks'), ('read', 'Read it first'), ('get', 'Five ways to get it'), ('data', 'Data files')]),
    ('p-purple', 'With an agent', 'icon:agent', 'hand it over', [('agent', 'The prompt'), ('session', 'An agent at work'), ('cloud', 'Cloud agents')]),
    ('p-teal', 'Good repos', 'globe', 'find them', [('learn', 'For learning'), ('tools', 'Tools and data'), ('example', 'Page to code')]),
    ('p-rose', 'Use it well', 'lock', 'stay honest', [('license', 'Licenses'), ('safety', 'Stay safe'), ('yours', 'Your own repo')]),
])
S('ch15/01-applications', [
    ('p-slate', 'One recipe', 'fan', 'start here', [('map', 'Many domains'), ('pattern', 'Propose, verify')]),
    ('p-rose', 'Health', 'people', 'heal', [('med', 'Medicine'), ('bio', 'Life sciences')]),
    ('p-teal', 'The world', 'globe', 'model it', [('mat', 'Materials'), ('weather', 'Weather'), ('gencast', 'A real typhoon')]),
    ('p-blue', 'Computing', 'code', 'compute', [('math', 'Math, algorithms'), ('code', 'Software'), ('research', 'Research itself')]),
    ('p-orange', 'Engineering', 'gear', 'build', [('robot', 'Robotics'), ('design', 'Design'), ('net', 'Networks, signals')]),
])

# ------------------------------------------------------------------ Chapter 2
S('ch02/01-vectors-matrices', [
    ('p-blue', 'Vectors', 'vectors', 'start here', [('vec', 'Two views'), ('dot', 'Dot product'), ('angle', 'Angle, projection'), ('sim1', 'Two vectors')]),
    ('p-teal', 'Norms', 'rings', 'measure', [('norms', 'Norms, distance')]),
    ('p-gold', 'Matrices', 'grid', 'act on them', [('mat', 'Table or function'), ('rows', 'Row by row'), ('colview', 'Column by column'), ('prod', 'Products, order')]),
    ('p-purple', 'Inverses', 'arrows', 'undo it', [('det', 'Determinant'), ('inv', 'Inverse'), ('sim2', 'Move the plane')]),
])
S('ch02/02-eigen-svd', [
    ('p-blue', 'Eigenvectors', 'vectors', 'start here', [('idea', 'Only stretched'), ('sim1', 'Find them'), ('find', 'Eigenvalues')]),
    ('p-teal', 'Symmetric', 'grid', 'special case', [('sym', 'Symmetric matrices')]),
    ('p-gold', 'The SVD', 'arrows', 'any matrix', [('svd', 'Rotate, stretch'), ('sim2', 'Three steps')]),
    ('p-purple', 'Low rank', 'image', 'compress', [('lowrank', 'Low-rank approx.'), ('sim3', 'Image by pieces'), ('later', 'Where they return')]),
])
S('ch02/03-calculus', [
    ('p-blue', 'Slopes', 'ucurve', 'start here', [('slope', 'A slope'), ('sim1', 'Secant, tangent')]),
    ('p-teal', 'Many inputs', 'contour', 'go multivariate', [('partial', 'Partial derivatives'), ('grad', 'The gradient'), ('sim2', 'Contour map')]),
    ('p-orange', 'Chain rule', 'pipeline', 'compose', [('chain', 'The chain rule'), ('jac', 'The Jacobian')]),
    ('p-purple', 'More tools', 'grid', 'go further', [('hess', 'The Hessian'), ('num', 'Numerical check')]),
])
S('ch02/04-probability', [
    ('p-purple', 'Random variables', 'rv', 'start here', [('rv', 'Mass, density')]),
    ('p-teal', 'Summaries', 'sum', 'summarize it', [('exp', r'Expectation \(\mathbb{E}[X]\)'), ('spread', r'Spread \(\sigma^2\)'), ('cov', 'Covariance')]),
    ('p-blue', 'Two variables', 'two', 'two at once', [('joint', 'Joint, conditional'), ('indep', 'Independent or not'), ('bayes', "Bayes' rule")]),
    ('p-orange', 'Distributions', 'bell', 'name its shape', [('dists', 'Five you will meet'), ('normal', 'Normal 68–95–99.7'), ('galton', 'Peg board'), ('sim1', 'Sample from them')]),
    ('p-gold', 'Averages', 'avg', 'average many', [('lln', 'Trust an average'), ('run', 'Watch one settle'), ('sim2', 'Sample means')]),
], caption='The section as a mind map: start from random variables, then summarize them, look at two at once, name their shape, and average many. Each entry shows its subsection number; click one to go there.',
   notes="A random variable is the starting point. You can summarize it with a few numbers (its expectation and spread), study how two of them move together (joint and conditional probability, independence, Bayes' rule), or name its shape (the common distributions). The last part brings these together: the average of many draws has a predictable mean and spread, and a bell shape whatever the original distribution. That fact is why measured accuracies and mini-batch gradients can be trusted later in the course.",
   speaker='The center appears first; each click adds one branch: start here, summarize it, two at once, name its shape, average many. One sentence per branch. Come back to this slide at the averages.')

S('ch02/05-likelihood-entropy', [
    ('p-blue', 'Likelihood', 'bell', 'start here', [('lik', 'Likelihood'), ('sim1', 'A coin')]),
    ('p-teal', 'Maximizing', 'ucurve', 'take logs', [('log', 'Work with logs'), ('normal', 'Normal mean')]),
    ('p-gold', 'Losses', 'decay', 'derive', [('losses', 'Two losses')]),
    ('p-purple', 'Information', 'bars', 'measure', [('entropy', 'Entropy'), ('kl', 'Cross-entropy, KL'), ('sim2', 'Two distributions')]),
])

# ------------------------------------------------------------------ Chapter 3
S('ch03/01-what-is-ml', [
    ('p-blue', 'Two ways', 'code', 'start here', [('classifier', 'A spam classifier'), ('two-ways', 'One task, two ways'), ('flip', 'Programs vs. learning'), ('why', 'Where it pays off'), ('sim', 'Rules vs. learning')]),
    ('p-teal', 'Definition', 'book', 'define it', [('def', 'What learning means'), ('ingredients', 'Three ingredients'), ('sweep', 'Training is a search')]),
    ('p-gold', 'Curve fitting', 'scatter', 'fit', [('degrees', 'Degree 0 to 3'), ('curve', 'Just curve fitting?'), ('curve2', 'Fitting vs. learning')]),
    ('p-purple', 'Neighbors', 'graph', 'relate', [('fields', 'Stats, optimization'), ('myths', 'Misconceptions'), ('gigo', 'Garbage in, out')]),
])
S('ch03/02-types-of-ml', [
    ('p-blue', 'Supervised', 'icon:sup', 'with labels', [('tree', 'The overview'), ('supervised', 'With labels'), ('suppics', 'Labeled pictures'), ('house', 'A house price'), ('regclass', 'Regression, classes')]),
    ('p-teal', 'Unsupervised', 'clusters', 'no labels', [('unsup', 'Three tasks'), ('cluster', 'Clustering'), ('dimred3', 'Fewer dimensions'), ('selfsup', 'Self-supervised')]),
    ('p-gold', 'Reinforcement', 'bandit', 'rewards', [('rlinside', 'Learn by reward'), ('rlloop', 'Step by step'), ('explore', 'Explore, exploit')]),
    ('p-purple', 'Which kind', 'checklist', 'pick one', [('guide', 'Three kinds'), ('flow', 'Which kind fits?'), ('hybrid', 'Combine them'), ('mindmap', 'Applications')]),
])
S('ch03/06-scoping', [
    ('p-rose', 'Why stall', 'warning', 'start here', [('stall', 'Four traps')]),
    ('p-blue', 'The question', 'checklist', 'narrow it', [('funnel', 'Topic to question'), ('question', 'A testable question')]),
    ('p-teal', 'Check it', 'bars', 'check it', [('data', 'Data you can get'), ('yardstick', 'The yardstick'), ('genai', 'Language models')]),
    ('p-gold', 'The plan', 'layers', 'write it', [('example', 'A plan on one page'), ('game', 'Sort the ideas')]),
    ('p-purple', 'The work', 'clock', 'finish it', [('work', 'Plan the work')]),
])
S('ch03/03-pipeline', [
    ('p-slate', 'A process', 'pipeline', 'start here', [('process', 'A loop of stages'), ('sim', 'The pipeline'), ('formulate', 'Formulate')]),
    ('p-teal', 'Data', 'icon:data', 'prepare', [('data', 'Collect'), ('clean', 'Clean'), ('features', 'Features')]),
    ('p-gold', 'Modeling', 'descent', 'fit', [('baseline', 'Baselines first'), ('models', 'Model families'), ('train', 'Train')]),
    ('p-purple', 'Evaluation', 'twocurves', 'judge', [('eval', 'Evaluate'), ('metrics', 'Metrics')]),
    ('p-orange', 'Production', 'gear', 'ship', [('deploy', 'Deploy, monitor'), ('drift', 'A model ages'), ('fail', 'Where it fails')]),
])
S('ch03/04-data', [
    ('p-blue', 'The table', 'grid', 'start here', [('why', 'Data come first'), ('table', 'Features, labels'), ('matrix', 'Design matrix')]),
    ('p-purple', 'To numbers', 'bars', 'encode', [('kinds', 'Kinds of data'), ('onehot', 'Encode categories')]),
    ('p-teal', 'Preparation', 'gear', 'clean it', [('scale', 'Standardize'), ('units', 'Why scale matters'), ('missing', 'Missing values')]),
    ('p-gold', 'Splits', 'split', 'hold out', [('split', 'Train, valid, test'), ('sim', 'Splits and leaks'), ('dups', 'Duplicates')]),
    ('p-rose', 'Leakage', 'warning', 'avoid it', [('leak', 'Data leakage'), ('time', 'Split by time'), ('safe', 'The safe order')]),
])
S('ch03/05-generalization', [
    ('p-blue', 'Two errors', 'magnifier', 'start here', [('errors', 'Train vs. test'), ('memorize', 'Not learning'), ('memgen', 'Memorize or learn')]),
    ('p-rose', 'Overfitting', 'icon:overfit', 'beware', [('three', 'Three models'), ('overfit', 'Overfitting'), ('grow', 'Complexity grows')]),
    ('p-orange', 'Two curves', 'twocurves', 'measure', [('sim', 'Memorize or not'), ('curves', 'Two curves'), ('gap', 'The gap')]),
    ('p-gold', 'Validation', 'split', 'validate', [('valid', 'Validation picks'), ('valcurve', 'Pick the degree'), ('peek', 'Not the test set')]),
    ('p-purple', 'Tradeoff', 'ucurve', 'balance', [('tradeoff', 'A first look'), ('diagnose', 'Read the errors')]),
])

# ------------------------------------------------------------------ Chapter 4
S('ch04/01-linear-regression', [
    ('p-blue', 'The model', 'scatter', 'start here', [('model', 'A line'), ('resid', 'Residuals')]),
    ('p-teal', 'The loss', 'ucurve', 'score it', [('mse', 'Mean squared error'), ('sim', 'Beat the formula')]),
    ('p-gold', 'One feature', 'hand', 'set slope to 0', [('closed', 'Zero gradient'), ('worked', 'Worked example')]),
    ('p-purple', 'Many features', 'grid', 'use matrices', [('matrix', 'Matrix form'), ('normal', 'Normal equations'), ('limits', 'Limits')]),
])
S('ch04/02-gradient-descent', [
    ('p-blue', 'The goal', 'descent', 'start here', [('loss', 'Minimize a loss')]),
    ('p-teal', 'The rule', 'arrows', 'one step', [('rule', 'The update rule'), ('story', 'Step by step')]),
    ('p-orange', 'Step size', 'zigzag', 'tune it', [('eta', r'Choosing \(\eta\)'), ('thm', 'When it converges')]),
    ('p-purple', 'Workbench', 'gear', 'play', [('lab', 'Workbench')]),
])

S('ch04/03-logistic-regression', [
    ('p-blue', 'The sigmoid', 'sigmoid', 'start here', [('why', 'Numbers to classes'), ('sigmoid', 'The sigmoid')]),
    ('p-teal', 'The model', 'margin', 'draw a line', [('model', 'Model, boundary'), ('sim1', 'w, b and the curve')]),
    ('p-gold', 'Training', 'descent', 'fit it', [('loss', 'Log loss'), ('grad', 'Gradient'), ('train', 'Train in 2-D')]),
    ('p-purple', 'Softmax', 'bars', 'many classes', [('softmax', 'More classes'), ('softsim', 'Softmax')]),
])
S('ch04/04-classification-metrics', [
    ('p-blue', 'Counts', 'grid', 'start here', [('conf', 'Confusion matrix'), ('acc', 'Accuracy')]),
    ('p-teal', 'Two rates', 'balance', 'trade off', [('pr', 'Precision, recall'), ('f1', 'F1 score')]),
    ('p-gold', 'Threshold', 'thresh', 'move it', [('thr', 'A choice'), ('sim', 'Move it')]),
    ('p-purple', 'Curves', 'roc', 'sweep it', [('roc', 'ROC and AUC'), ('prc', 'PR curve'), ('multi', 'More classes')]),
])
S('ch04/07-knn', [
    ('p-blue', 'The idea', 'clusters', 'start here', [('idea', 'Ask the neighbors'), ('algo', 'The algorithm')]),
    ('p-teal', 'Distance', 'icon:knn', 'measure', [('dist', 'Measuring distance'), ('scale', 'Scale features')]),
    ('p-gold', 'Choosing k', 'ucurve', 'tune', [('sim', 'k-NN regions'), ('k', 'Choosing k')]),
    ('p-purple', 'Extensions', 'chip', 'go further', [('weighted', 'Weights, regression'), ('cost', 'Cost, dimensions')]),
])
S('ch04/08-decision-trees', [
    ('p-blue', 'Questions', 'tree', 'start here', [('questions', 'A tree of questions')]),
    ('p-teal', 'Impurity', 'bars', 'measure', [('impurity', 'Measuring it'), ('curves', 'Three curves')]),
    ('p-gold', 'Splits', 'split', 'choose', [('split', 'By hand'), ('movesplit', 'Move the split')]),
    ('p-purple', 'Growing', 'twocurves', 'stop in time', [('grow', 'Grow and stop'), ('overfit', 'Grow a tree'), ('regression', 'Regression trees'), ('proscons', 'Pros and cons')]),
])
S('ch04/09-ensembles', [
    ('p-slate', 'Wisdom of crowds', 'people', 'start here', [('crowd', 'Why averaging helps')]),
    ('p-blue', 'Bagging', 'folds', 'resample', [('bagging', 'Bagging')]),
    ('p-green', 'Forests', 'icon:forest', 'add randomness', [('forest', 'Random forests'), ('forestsim', 'Tree vs. forest'), ('importance', 'Importance')]),
    ('p-orange', 'Boosting', 'arrows', 'fix errors', [('boosting', 'Fit what is left'), ('boostsim', 'Stage by stage'), ('gb', 'Gradient boosting')]),
    ('p-purple', 'Comparison', 'balance', 'choose', [('compare', 'Bagging vs. boosting')]),
])
S('ch04/10-svm', [
    ('p-blue', 'The margin', 'margin', 'start here', [('idea', 'Best line?'), ('problem', 'Maximum margin')]),
    ('p-teal', 'Soft margin', 'outlier', 'allow errors', [('soft', 'Soft margin, C'), ('hinge', 'Hinge loss'), ('sim1', 'Support vectors')]),
    ('p-gold', 'Kernels', 'rings', 'lift', [('lift', 'Circle to line'), ('kernels', 'Kernel trick'), ('sim2', 'RBF kernel')]),
    ('p-purple', 'Practice', 'checklist', 'use it', [('practice', 'In practice')]),
])
S('ch04/11-naive-bayes', [
    ('p-blue', "Bayes' rule", 'two', 'start here', [('bayes', 'As a classifier'), ('naive', 'Naive assumption')]),
    ('p-teal', 'Gaussian', 'bell', 'numbers', [('gaussian', 'Gaussian version'), ('sim1', 'Try it')]),
    ('p-gold', 'Words', 'icon:token', 'count', [('words', 'A spam filter'), ('smoothing', 'Laplace smoothing'), ('sim2', 'Spam calculator')]),
    ('p-purple', 'In practice', 'checklist', 'use it', [('logs', 'Log space'), ('when', 'When to use it')]),
])
S('ch04/13-model-comparison', [
    ('p-blue', 'Assumptions', 'clusters', 'start here', [('bias', 'Every model assumes'), ('gallery', 'Six models')]),
    ('p-teal', 'Tables', 'grid', 'compare', [('table1', 'What each assumes'), ('table2', 'Cost, tuning')]),
    ('p-gold', 'First choice', 'checklist', 'pick', [('recipe', 'A first model'), ('nfl', 'No free lunch')]),
    ('p-purple', 'Fair tests', 'balance', 'test fairly', [('fair', 'Fair comparison'), ('beyond', 'Beyond')]),
])

# ------------------------------------------------------------------ Chapter 5
S('ch05/05-association-rules', [
    ('p-blue', 'Baskets', 'basket', 'start here', [('baskets', 'Itemsets')]),
    ('p-teal', 'Measures', 'bars', 'score rules', [('support', 'Support'), ('conf', 'Confidence, lift'), ('critical', 'Worthless rules')]),
    ('p-gold', 'Explosion', 'warning', 'prune', [('explosion', 'Why not count all?')]),
    ('p-purple', 'Apriori', 'tree', 'search', [('principle', 'The principle'), ('algo', 'Level by level'), ('sim', 'Apriori')]),
])
S('ch05/06-pca', [
    ('p-blue', 'Motivation', 'layers', 'start here', [('why', 'Fewer dimensions'), ('variance', 'Variance')]),
    ('p-teal', 'Axes', 'vectors', 'find axes', [('sim1', 'Principal axes'), ('center', 'Center, scale'), ('cov', 'Covariance')]),
    ('p-gold', 'Projection', 'scatter', 'compress', [('project', 'Project, rebuild')]),
    ('p-purple', 'Components', 'bars', 'choose', [('evr', 'Explained variance'), ('sim2', 'Scree plot'), ('uses', 'Uses, limits')]),
])
S('ch05/07-manifold', [
    ('p-blue', 'Curved data', 'wave', 'start here', [('curved', 'Beyond flat')]),
    ('p-teal', 't-SNE', 'clusters', 'keep neighbors', [('tsne', 'Neighbors as odds'), ('sim-tsne', 'Next to PCA')]),
    ('p-purple', 'Reading it', 'checklist', 'trust wisely', [('misread', 'What it hides'), ('rules', 'Read it well')]),
    ('p-gold', 'UMAP', 'graph', 'faster', [('umap', 'UMAP')]),
])
S('ch05/08-anomaly-detection', [
    ('p-blue', 'The problem', 'outlier', 'start here', [('what', 'What is one?'), ('hard', 'Why it is hard')]),
    ('p-teal', 'Statistics', 'bell', 'threshold', [('zscore', 'The z-score')]),
    ('p-gold', 'Detectors', 'clusters', 'compare', [('knn', 'Distance-based'), ('lof', 'Local density'), ('iforest', 'Isolation forest'), ('sim', 'Three detectors')]),
    ('p-purple', 'Evaluate', 'checklist', 'choose', [('other', 'Other methods'), ('eval', 'Evaluate, threshold')]),
])

# ------------------------------------------------------------------ Chapter 6
S('ch06/01-perceptron', [
    ('p-blue', 'The neuron', 'neuron', 'start here', [('neuron', 'An artificial neuron'), ('geometry', 'It draws a line')]),
    ('p-teal', 'Learning', 'loop', 'learn', [('rule', 'Learn from mistakes'), ('sim', 'The rule'), ('separable', 'When it stops')]),
    ('p-rose', 'XOR', 'warning', 'its limit', [('xorsim', 'Four points'), ('xor', 'Why impossible')]),
    ('p-purple', 'History', 'timeline', 'context', [('history', 'A short history')]),
])
S('ch06/02-mlp', [
    ('p-blue', 'Layers', 'net', 'start here', [('layers', 'Neurons to layers'), ('xor', 'XOR solved'), ('xorsim', 'Two spaces'), ('features', 'Learned features')]),
    ('p-teal', 'Bookkeeping', 'grid', 'count', [('notation', 'Notation'), ('shapes', 'Shapes'), ('params', 'Parameters'), ('cost', 'What it costs')]),
    ('p-gold', 'Forward pass', 'arrows', 'compute', [('what', 'What it is'), ('hand', 'By hand'), ('sim', 'Step through'), ('batch', 'Many at once')]),
    ('p-purple', 'Capacity', 'spark', 'how big', [('play', 'Playground'), ('depth', 'Width and depth'), ('uat', 'Approximation')]),
])
S('ch06/03-activations', [
    ('p-blue', 'Nonlinearity', 'curves3', 'start here', [('why', 'Why nonlinear?'), ('want', 'What we want')]),
    ('p-teal', 'Smooth ones', 'sigmoid', 'squash', [('smooth', 'Sigmoid, tanh'), ('sim', 'Explorer')]),
    ('p-gold', 'ReLU', 'relu', 'cut at zero', [('relu', 'ReLU family'), ('saturation', 'Saturation')]),
    ('p-purple', 'Outputs', 'bars', 'choose', [('softmax', 'Softmax'), ('choose', 'Which one?')]),
])
S('ch06/04-losses', [
    ('p-blue', 'The role', 'descent', 'start here', [('what', 'What it does')]),
    ('p-teal', 'Regression', 'scatter', 'numbers', [('sqabs', 'Squared, absolute'), ('huber', 'Huber'), ('simreg', 'One outlier')]),
    ('p-gold', 'Classes', 'sigmoid', 'categories', [('bce', 'Two classes'), ('simclass', 'Confident, wrong'), ('cce', 'K classes')]),
    ('p-purple', 'Matching', 'checklist', 'match', [('match', 'Output and loss'), ('mle', 'Where they come from')]),
])

# ------------------------------------------------------------------ Chapter 7
S('ch07/01-backpropagation', [
    ('p-blue', 'The question', 'qmark', 'start here', [('problem', 'Which weight?')]),
    ('p-teal', 'Graphs', 'graph', 'chain rule', [('graph', 'On a graph'), ('graphsim', 'Forward, back')]),
    ('p-gold', 'Equations', 'neuron', 'derive', [('neuron', 'One neuron'), ('four', 'Four equations'), ('hand', 'By hand'), ('bpsim', 'Backpropagation')]),
    ('p-purple', 'At scale', 'layers', 'automate', [('batch', 'Any depth'), ('autodiff', 'Autodiff')]),
])
S('ch07/02-minibatch-sgd', [
    ('p-blue', 'The problem', 'bars', 'start here', [('why', 'Why not all data?')]),
    ('p-teal', 'Mini-batches', 'icon:batch', 'sample a few', [('mb', 'Mini-batch gradient')]),
    ('p-orange', 'Batch size', 'zigzag', 'choose it', [('predict', 'Predict first'), ('lab', 'Try batch sizes')]),
    ('p-purple', 'Schedules', 'decay', 'then slow down', [('sched', 'Never settles')]),
])
S('ch07/03-learning-curves', [
    ('p-blue', 'Vocabulary', 'split', 'start here', [('vocab', 'Batch, epoch'), ('epochsim', 'One epoch')]),
    ('p-teal', 'The loop', 'icon:epoch', 'repeat', [('shuffle', 'Shuffle'), ('loop', 'Training loop')]),
    ('p-gold', 'Curves', 'twocurves', 'read them', [('curve', 'What it plots'), ('shapes', 'Reading them'), ('curvesim', 'Learning curves')]),
    ('p-purple', 'Stopping', 'clock', 'stop early', [('early', 'Early stopping')]),
])

# ------------------------------------------------------------------ Chapter 8
S('ch07/04-vanishing-gradients', [
    ('p-blue', 'The product', 'decay', 'start here', [('product', 'Many numbers'), ('chain', 'From the chain rule'), ('numbers', '0.25 or 1.5')]),
    ('p-teal', 'Layers', 'layers', 'go deep', [('matrix', 'Whole layers'), ('sim', 'Depth, gradients')]),
    ('p-rose', 'Symptoms', 'warning', 'spot it', [('symptoms', 'In training')]),
    ('p-purple', 'Fixes', 'residual', 'fix it', [('fixes', 'What helps'), ('residual', 'Residuals'), ('clip', 'Clipping')]),
])
S('ch07/05-initialization', [
    ('p-blue', 'Start values', 'dice', 'start here', [('zeros', 'Not all zeros'), ('scale', 'Small or large')]),
    ('p-teal', 'Variance', 'bell', 'keep steady', [('variance', 'Keep it steady'), ('rules', 'Xavier and He'), ('sim', 'Try it')]),
    ('p-gold', 'Inputs', 'scatter', 'standardize', [('inputs', 'Standardize')]),
    ('p-purple', 'Normalize', 'bars', 'each layer', [('bn', 'Batch norm'), ('bntest', 'At test time'), ('ln', 'Layer norm')]),
])
S('ch07/06-optimizers', [
    ('p-blue', 'The problem', 'zigzag', 'start here', [('limits', 'Where SGD struggles')]),
    ('p-teal', 'Momentum', 'arrows', 'build speed', [('momentum', 'Momentum'), ('nesterov', 'Nesterov')]),
    ('p-gold', 'Per parameter', 'bars', 'adapt', [('adagrad', 'AdaGrad'), ('rmsprop', 'RMSProp'), ('adam', 'Adam')]),
    ('p-purple', 'In practice', 'checklist', 'choose', [('sim', 'Optimizer race'), ('adamw', 'AdamW'), ('practice', 'Choosing one')]),
])
S('ch07/07-lr-schedules', [
    ('p-blue', 'Motivation', 'qmark', 'start here', [('why', 'A compromise')]),
    ('p-teal', 'Decays', 'decay', 'shrink', [('decays', 'Three decays'), ('cosine', 'Cosine'), ('warmup', 'Warm-up'), ('sim', 'Schedules')]),
    ('p-gold', 'Adaptive', 'cosine', 'react', [('plateau', 'On plateau'), ('onecycle', 'One-cycle')]),
    ('p-purple', 'In practice', 'checklist', 'combine', [('together', 'With optimizers'), ('recipe', 'A recipe')]),
])

# ------------------------------------------------------------------ Chapter 9
S('ch04/12-bias-variance', [
    ('p-blue', 'Many draws', 'scatter', 'start here', [('draws', 'One draw'), ('sim', 'Many fits')]),
    ('p-teal', 'Decomposition', 'bars', 'split error', [('decomp', 'The decomposition'), ('meaning', 'Each term'), ('moves', 'What moves them')]),
    ('p-gold', 'Tradeoff', 'ucurve', 'balance', [('ucurve', 'The U-curve'), ('capacity', 'Capacity'), ('curse', 'The curse')]),
    ('p-purple', 'One run', 'twocurves', 'diagnose', [('two', 'Two numbers'), ('fix', 'What to do'), ('lc', 'Learning curves'), ('lcsim', 'Try it')]),
])
S('ch08/02-double-descent', [
    ('p-blue', 'The puzzle', 'qmark', 'start here', [('puzzle', 'The puzzle')]),
    ('p-teal', 'The curve', 'double', 'see it', [('threshold', 'Interpolation'), ('curve', 'Double descent'), ('sim', 'Computed live')]),
    ('p-gold', 'Explanations', 'ucurve', 'explain', [('peak', 'The peak'), ('minnorm', 'The second drop')]),
    ('p-purple', 'In practice', 'checklist', 'apply', [('honest', 'What is known'), ('advice', 'What changes')]),
])
S('ch04/05-cross-validation', [
    ('p-blue', 'One split', 'dice', 'start here', [('noisy', 'Noisy measure')]),
    ('p-teal', 'k-fold', 'folds', 'rotate', [('kfold', 'k-fold'), ('sim', 'Folds take turns'), ('variants', 'Variants, k')]),
    ('p-gold', 'Model choice', 'ucurve', 'tune', [('select', 'Hyperparameters'), ('selsim', 'Pick a degree'), ('nested', 'Nested')]),
    ('p-purple', 'Pitfalls', 'clock', 'report', [('time', 'Time order'), ('report', 'Mean and spread')]),
])
S('ch04/06-regularization', [
    ('p-blue', 'The idea', 'balance', 'start here', [('idea', 'Prefer simple'), ('overfit', r'Calmed by \(\lambda\)')]),
    ('p-teal', 'L2: ridge', 'rings', 'shrink', [('l2', 'Ridge, weight decay')]),
    ('p-purple', 'L1: lasso', 'grid', 'select', [('l1', 'Exact zeros')]),
    ('p-gold', 'Seeing it', 'scatter', 'explore', [('geo', 'Diamond, circle'), ('paths', r'What \(\lambda\) does')]),
])
S('ch08/01-regularizing-networks', [
    ('p-blue', 'Penalties', 'rings', 'start here', [('wd', 'Weight decay')]),
    ('p-teal', 'Stop early', 'clock', 'stop', [('early', 'Early stopping')]),
    ('p-gold', 'Dropout', 'icon:drop', 'drop', [('dropout', 'Train and test'), ('dropsim', 'Regularize a net')]),
    ('p-purple', 'More data', 'image', 'augment', [('more', 'Augmentation')]),
])

# ------------------------------------------------------------------ Chapter 10
S('ch09/01-cnn', [
    ('p-slate', 'Why convolution', 'qmark', 'start here', [('why', 'Not a dense layer')]),
    ('p-blue', 'Convolution', 'icon:cnn', 'slide a filter', [('conv', 'The operation'), ('sim', 'Convolve'), ('filters', 'Detectors')]),
    ('p-teal', 'Settings', 'grid', 'configure', [('stride', 'Stride, padding'), ('channels', 'Channels'), ('pool', 'Pooling')]),
    ('p-gold', 'Stacking', 'layers', 'stack', [('stack', 'Standard pattern'), ('rf', 'Receptive field'), ('equiv', 'Equivariance')]),
    ('p-purple', 'In practice', 'podium', 'reuse', [('nets', 'Landmark nets'), ('transfer', 'Transfer learning')]),
])
S('ch09/02-rnn', [
    ('p-blue', 'Sequences', 'icon:rnn', 'start here', [('seq', 'Order matters'), ('rec', 'Recurrence'), ('unroll', 'Unrolling'), ('tasks', 'Task types')]),
    ('p-teal', 'Training', 'arrows', 'go back', [('bptt', 'Through time'), ('memory', 'Memory length')]),
    ('p-gold', 'Gates', 'gear', 'remember', [('lstm', 'The LSTM cell'), ('lstmsim', 'Inside a cell'), ('gru', 'The GRU')]),
    ('p-purple', 'Variants', 'layers', 'extend', [('deep', 'Stacked, two-way'), ('limits', 'Limits')]),
])
S('ch09/03-gnn', [
    ('p-blue', 'Graphs', 'graph', 'start here', [('graphs', 'Graphs as data'), ('matrix', 'Two matrices'), ('why', 'Why not a CNN?')]),
    ('p-teal', 'Messages', 'arrows', 'pass them', [('mp', 'Message passing'), ('gcn', 'Graph convolution'), ('hand', 'By hand'), ('sim', 'Try it')]),
    ('p-gold', 'Depth', 'layers', 'stack', [('depth', 'Over-smoothing')]),
    ('p-purple', 'Uses', 'globe', 'apply', [('tasks', 'Node, edge, graph'), ('uses', 'Where used')]),
])

# ------------------------------------------------------------------ Chapter 10 (reinforcement learning)
S('ch10/01-mdp', [
    ('p-slate', 'Acting to learn', 'loop', 'start here', [('why', 'Feedback is a score')]),
    ('p-blue', 'The MDP', 'grid', 'set it up', [('loop', 'The loop'), ('grid', 'The grid world'), ('trans', 'Transitions'), ('mdp', 'Five parts')]),
    ('p-teal', 'Assumptions', 'eye', 'check it', [('markov', 'Markov property'), ('partial', 'Hidden state'), ('reward', 'Rewards'), ('episodes', 'Episodes')]),
    ('p-gold', 'The return', 'bars', 'add it up', [('return', 'Discounting'), ('recur', 'Step by step'), ('example', 'Short or detour?'), ('builder', 'Build a return')]),
    ('p-purple', 'Policies', 'arrows', 'choose', [('policy', 'Two kinds'), ('expect', 'Expected return'), ('explorer', 'Explore'), ('framing', 'Frame a problem')]),
])

# ------------------------------------------------------------------ Chapter 11
S('ch11/01-tokens-embeddings', [
    ('p-blue', 'Tokens', 'text', 'start here', [('next', 'Next-token machine'), ('pipe', 'Text to prediction'), ('why', 'Pieces of words'), ('bpe', 'Byte-pair encoding'), ('bpesim', 'Merge by merge')]),
    ('p-teal', 'In practice', 'code', 'use them', [('example', 'Count by hand'), ('tools', 'Real tokenizers'), ('see', 'Tokenizer pages'), ('special', 'Special tokens'), ('quirks', 'Why tokens matter')]),
    ('p-gold', 'Embeddings', 'vectors', 'make vectors', [('onehot', 'IDs to vectors'), ('emb', 'Embedding matrix'), ('lookup', 'A lookup'), ('size', 'Table size'), ('learned', 'Learned, not set')]),
    ('p-purple', 'Meaning', 'cosine', 'compare them', [('cosine', 'The cosine'), ('embsim', 'A map of words'), ('analogy', 'Directions'), ('context', 'The limit')]),
])
S('ch11/02-self-attention', [
    ('p-slate', 'Why attention', 'seq', 'start here', [('ngram', 'n-gram window'), ('rnn', 'One memory vector'), ('seq', 'Steps or all at once'), ('insight', 'Look at everything')]),
    ('p-blue', 'Q, K, V', 'vectors', 'set it up', [('avg', 'A weighted average'), ('qkv', 'Three roles'), ('proj', 'Projections'), ('scores', 'Scores QKᵀ')]),
    ('p-gold', 'Weights', 'bars', 'compute', [('scale', 'Divide by √dₖ'), ('scalesim', 'See the scaling'), ('softmax', 'Softmax rows'), ('output', 'Mix the values'), ('example', 'By hand')]),
    ('p-purple', 'The layer', 'grid', 'use it', [('formula', 'One line'), ('attnsim', 'Row by row'), ('perm', 'Blind to order'), ('cost', 'T² scores'), ('compare', 'Versus recurrence')]),
])
S('ch11/03-multi-head-attention', [
    ('p-slate', 'Why heads', 'seq', 'start here', [('need', 'Several questions'), ('blur', 'One head blends'), ('rel', 'Kinds of relations')]),
    ('p-blue', 'The layer', 'grid', 'build it', [('idea', 'Heads side by side'), ('split', 'Split d into h'), ('concat', 'Concat and W_O'), ('formula', 'Two lines'), ('example', 'By hand')]),
    ('p-gold', 'What heads do', 'vectors', 'look inside', [('pred', 'Which heads change?'), ('mhasim', 'Three heads'), ('real', 'Trained heads'), ('induction', 'Induction heads')]),
    ('p-purple', 'Cost', 'bars', 'scale it', [('params', 'Same parameters'), ('splitsim', 'More heads'), ('models', 'Real models'), ('kv', 'Shared keys, values'), ('kvcost', 'What sharing saves')]),
])
S('ch11/04-positional-encoding', [
    ('p-slate', 'Why position', 'text', 'start here', [('order', 'Order is ignored'), ('add', 'Add a vector'), ('tries', 'Ideas that fail'), ('binary', 'Binary counter')]),
    ('p-blue', 'Sinusoids', 'wave', 'build it', [('sinus', 'Sines and cosines'), ('waves', 'Fast and slow'), ('pesim', 'Patterns'), ('example', 'By hand')]),
    ('p-gold', 'Why it works', 'clock', 'distance', [('pred', 'Near or far on?'), ('dot', 'Only distance'), ('rotate', 'Shift = rotation'), ('clocks', 'Clocks')]),
    ('p-purple', 'Other schemes', 'bars', 'compare', [('learned', 'Learned table'), ('alibi', 'ALiBi'), ('rope', 'Rotary (RoPE)'), ('models', 'Who uses what'), ('longer', 'Longer inputs')]),
])
S('ch11/05-transformer-block', [
    ('p-slate', 'The block', 'layers', 'start here', [('two', 'Two jobs'), ('paper', 'Add & Norm'), ('blocksim', 'Step by step'), ('stream', 'Residual stream'), ('whole', 'Two lines')]),
    ('p-teal', 'Feed-forward', 'net', 'each token', [('ffn', 'Expand, contract'), ('ffnex', 'By hand'), ('mem', 'Keys and values'), ('acts', 'GELU and Swish'), ('glu', 'SwiGLU')]),
    ('p-gold', 'Norms', 'residual', 'keep it stable', [('ln', 'Per token'), ('lnex', 'Normalize by hand'), ('rms', 'RMSNorm'), ('prepost', 'Pre or post'), ('depthsim', 'Deep stacks')]),
    ('p-purple', 'Size', 'bars', 'count it', [('stack', 'Real models'), ('count', '12d² per block'), ('gpt2ex', 'Count GPT-2'), ('paramsim', 'Any model'), ('viz', 'See a model')]),
])

S('ch11/06-encoder-decoder', [
    ('p-slate', 'Families', 'split', 'start here', [('three', 'Three shapes'), ('bert', 'Fill in the blank'), ('encuse', 'Encoders at work')]),
    ('p-blue', 'Decoders', 'lock', 'only the past', [('mask', 'Causal mask'), ('maskmath', 'Mask in the formula'), ('maskex', 'Mask by hand'), ('masksim', 'Change one word'), ('parallel', 'Train all at once')]),
    ('p-purple', 'Both stacks', 'arrows', 'translate', [('cross', 'Cross-attention'), ('crossmath', 'Shapes'), ('decblock', 'Three sublayers'), ('gen', 'Translate a phrase'), ('countex', 'Count the 2017 model')]),
    ('p-gold', 'Which won', 'timeline', 'since 2018', [('bleu', '2017 results'), ('t5', 'Everything as text'), ('timeline', 'Family tree'), ('why', 'Why decoders won'), ('thennow', '2017 and 2024')]),
])

S('ch11/07-pretraining', [
    ('p-slate', 'Objective', 'text', 'one task', [('free', 'Labels for free'), ('chain', 'The chain rule'), ('lmhead', 'To probabilities'), ('loss', 'Loss is surprise')]),
    ('p-blue', 'The loss', 'ucurve', 'read it', [('surp', 'Token by token'), ('lossex', 'Loss by hand'), ('ppl', 'Perplexity'), ('train', 'Train a tiny model')]),
    ('p-teal', 'Data, compute', 'book', 'trillions', [('data', 'What the text is'), ('clean', 'Cleaning the web'), ('tokens', 'How much text'), ('compute', 'C = 6ND'), ('moe', 'Mixture of experts')]),
    ('p-gold', 'Scale', 'decay', 'how big', [('laws', 'Scaling laws'), ('scalesim', 'Spend a budget'), ('chin', 'Chinchilla'), ('over', 'Past the optimum'), ('base', 'A base model')]),
])
S('ch11/08-fine-tuning', [
    ('p-slate', 'Post-training', 'pipeline', 'start here', [('pipe', 'Base to assistant'), ('spectrum', 'How much to change'), ('sft', 'Fine-tune on chats'), ('lima', '1,000 examples'), ('forget', 'Forgetting')]),
    ('p-teal', 'Cheaper', 'layers', 'fewer weights', [('memex', 'The memory bill'), ('lora', 'LoRA'), ('flow', 'Where updates go'), ('lorasim', 'Fit a low rank'), ('qlora', 'The LoRA family')]),
    ('p-purple', 'Preferences', 'balance', 'align it', [('align', 'What to align'), ('rm', 'Reward model'), ('rlhf', 'RLHF with PPO'), ('beta', 'The KL penalty'), ('hack', 'Reward hacking')]),
    ('p-gold', 'Newer ways', 'spark', 'and when', [('dpo', 'DPO'), ('rlaif', 'AI feedback'), ('distill', 'Distillation'), ('kinds', 'Three kinds of data'), ('when', 'Which tool when')]),
])
S('ch11/09-decoding', [
    ('p-slate', 'Search', 'tree', 'likely text', [('loop', 'The decoding loop'), ('greedy', 'Greedy decoding'), ('beam', 'Beam search'), ('beamsim', 'Watch the beam'), ('dull', 'Likely is dull')]),
    ('p-teal', 'Sampling', 'dice', 'add chance', [('sample', 'Sampling'), ('temp', 'Temperature'), ('tempsim', 'Softmax with T'), ('topk', 'Top-k'), ('topp', 'Top-p (nucleus)')]),
    ('p-purple', 'Control', 'funnel', 'shape it', [('minp', 'Min-p'), ('filtersim', 'Cut the tail'), ('penalty', 'Penalties'), ('write', 'Write with a model'), ('mask', 'Constrained output')]),
    ('p-gold', 'In practice', 'gear', 'use it', [('stop', 'When to stop'), ('repro', 'Same answer?'), ('spec', 'Faster decoding'), ('practice', 'Settings by task'), ('params', 'Parameter names')]),
])
