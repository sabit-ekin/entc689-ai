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
    ('p-orange', 'Choosing', 'checklist', 'choose', [('estmap', 'Estimator map'), ('cheat', 'Step by step'), ('atlas', 'The whole map'), ('sort', 'Sort it'), ('practice', 'Practice')]),
])
S('ch01/02-history', [
    ('p-slate', 'The big picture', 'timeline', 'start here', [('timeline', 'The timeline')]),
    ('p-blue', 'Early years', 'neuron', 'it begins', [('booms', 'Booms and winters'), ('birth', 'A name, a machine'), ('perceptron', 'One perceptron'), ('winters', 'Two winters')]),
    ('p-teal', 'Comebacks', 'net', 'it returns', [('revival', 'Hidden layers train'), ('games', 'Champions beaten'), ('alexnet', '2012: AlexNet')]),
    ('p-orange', 'Deep learning', 'bars', 'it scales', [('imagenet', 'ImageNet errors'), ('order', 'Put it in order')]),
    ('p-purple', 'Transformers', 'icon:tf', 'today', [('transformer', '2017 to today'), ('everywhere', 'Everywhere'), ('family', 'The family'), ('family2', 'Model by model'), ('practice', 'Practice')]),
])
S('ch01/03-genai-today', [
    ('p-slate', 'Why it took off', 'people', 'start here', [('million', 'Why everyone noticed')]),
    ('p-blue', 'Next word', 'seq', 'one operation', [('loop', 'One operation'), ('tokens', 'Tokens'), ('bigram', 'Smallest model'), ('sim', 'Try it')]),
    ('p-teal', 'Sampling', 'dice', 'add chance', [('temp', 'Temperature')]),
    ('p-gold', 'Training', 'layers', 'two stages', [('pretrain', 'Pretraining'), ('finetune', 'Fine-tuning'), ('stack', 'The AI stack')]),
    ('p-rose', 'Limits', 'warning', 'know limits', [('makes', 'What it makes'), ('practice', 'Practice')]),
])
S('ch01/04-responsible-ai', [
    ('p-slate', 'Risks at a glance', 'warning', 'start here', [('risks', 'Limits and risks')]),
    ('p-blue', 'Fairness', 'balance', 'be fair', [('bias', 'Sources of bias'), ('rates', 'Two groups'), ('sim', 'One threshold'), ('fairness', 'Many definitions')]),
    ('p-teal', 'Privacy', 'lock', 'be safe', [('privacy', 'Privacy'), ('security', 'Prompt injection')]),
    ('p-orange', 'Wrong answers', 'qmark', 'check it', [('syco', 'Agreeing too readily'), ('limits', 'Hallucination'), ('whyhal', 'Why it happens'), ('sense', 'Zebra or crosswalk?')]),
    ('p-purple', 'Society', 'people', 'look wider', [('society', 'Wider costs'), ('jobs', 'Jobs'), ('principles', 'Core principles'), ('integrity', 'Academic integrity'), ('practice', 'Practice')]),
])
S('ch01/05-prompting', [
    ('p-blue', 'The prompt', 'icon:prompt', 'start here', [('what', 'All the model has')]),
    ('p-teal', 'Structure', 'chat', 'structure it', [('anatomy', 'Anatomy'), ('builder', 'Build a prompt'), ('beforeafter', 'Before and after')]),
    ('p-gold', 'Techniques', 'checklist', 'add examples', [('shots', 'Zero- and few-shot'), ('steps', 'Ask for steps')]),
    ('p-rose', 'Refinement', 'loop', 'check it', [('iterate', 'Iterate, verify'), ('failures', 'Failure patterns'), ('practice', 'Practice')]),
])
S('ch01/06-tools', [
    ('p-slate', 'Python ecosystem', 'code', 'start here', [('ecosystem', 'Libraries at a glance')]),
    ('p-blue', 'Write and run', 'chip', 'run it', [('where', 'Where code runs'), ('libs', 'Fit and predict'), ('gpu', 'Why GPUs'), ('tamu', 'At Texas A&M'), ('free', 'Free for students')]),
    ('p-gold', 'Hugging Face', 'hflogo', 'open models', [('hub', 'The Hub'), ('modelcard', 'Model cards'), ('hubtasks', 'Find a model'), ('hflibs', 'Its libraries')]),
    ('p-purple', 'Assistants', 'chat', 'help you code', [('assistants', 'Coding assistants')]),
    ('p-teal', 'Choose a tool', 'checklist', 'pick one', [('match', 'Which tool when'), ('learn', 'Keep learning'), ('practice', 'Practice')]),
])

S('ch01/07-leaderboards', [
    ('p-blue', 'Where to look', 'podium', 'start here', [('sites', 'Ranking sites'), ('live', 'Live rankings')]),
    ('p-teal', 'Three ways', 'balance', 'compare', [('ways', 'Three ways to rank'), ('aa', 'Speed and price')]),
    ('p-gold', 'Arenas', 'people', 'vote', [('arena', 'How an arena works'), ('elo', 'The Elo update')]),
    ('p-orange', 'Benchmarks', 'checklist', 'test', [('bench', 'Common benchmarks'), ('more', 'By task'), ('critical', 'Read critically')]),
    ('p-green', 'Choose', 'funnel', 'decide', [('pick', 'For your task'), ('practice', 'Practice')]),
])
S('ch01/09-agent-platforms', [
    ('p-slate', 'An agent', 'icon:agent', 'start here', [('agents', 'An agent at work')]),
    ('p-blue', 'How it works', 'spark', 'the loop', [('agentparts', 'The parts'), ('agentcaps', 'What agents add'), ('agentprops', 'Why organizations')]),
    ('p-teal', 'Designs', 'graph', 'organize', [('agenttypes', 'Kinds of agents'), ('agentarch', 'System designs'), ('agentkit', 'Agents, workflows'), ('proactive', 'Proactive agents')]),
    ('p-gold', 'Three ways', 'layers', 'build one', [('nocode', 'No-code'), ('hosted', 'Hosted platforms'), ('code', 'Code frameworks')]),
    ('p-purple', 'Choose', 'checklist', 'pick one', [('ways', 'Three ways'), ('choose', 'For your project'), ('practice', 'Practice')]),
])
S('ch01/08-building-apis', [
    ('p-blue', 'The API', 'icon:api', 'start here', [('api', 'Request, response'), ('providers', 'Every provider'), ('first', 'Your first call')]),
    ('p-teal', 'Routes', 'graph', 'direct or not', [('openrouter', 'OpenRouter'), ('direct', 'Direct or router?'), ('switch', 'Comparing prices')]),
    ('p-gold', 'Cost, format', 'bars', 'plan it', [('cost', 'What a call costs'), ('structured', 'Readable replies')]),
    ('p-rose', 'Safety', 'icon:sec', 'stay safe', [('safety', 'Keys, limits, data'), ('practice', 'Practice')]),
])
S('ch01/10-vibe-coding', [
    ('p-slate', 'The idea', 'chat', 'start here', [('what', 'What it means')]),
    ('p-teal', 'Tools', 'icon:tool', 'pick a tool', [('spectrum', 'Autocomplete to agent'), ('tools', 'The tools'), ('artifacts', 'Artifacts')]),
    ('p-purple', 'Agents', 'icon:agent', 'watch it', [('loop', 'The agent loop'), ('session', 'An agent at work')]),
    ('p-orange', 'Good habits', 'checklist', 'habits', [('goodbad', 'Shines and fails'), ('habits', 'Good habits'), ('example', 'Write a spec')]),
    ('p-blue', 'Second view', 'people', 'check it', [('codex', 'Codex review'), ('review', 'Code Review'), ('advisor', 'The advisor'), ('second', 'Which one when'), ('practice', 'Practice')]),
])
S('ch01/11-github', [
    ('p-slate', 'A repository', 'book', 'start here', [('what', 'One page')]),
    ('p-blue', 'Get it', 'code', 'copy it', [('git', 'Clones and forks'), ('read', 'Read it first'), ('get', 'Five ways to get it'), ('data', 'Data files')]),
    ('p-purple', 'With an agent', 'icon:agent', 'hand it over', [('agent', 'The prompt'), ('session', 'An agent at work'), ('cloud', 'Cloud agents')]),
    ('p-teal', 'Good repos', 'globe', 'find them', [('learn', 'For learning'), ('tools', 'Tools and data'), ('example', 'Page to code')]),
    ('p-rose', 'Use it well', 'lock', 'stay honest', [('license', 'Licenses'), ('safety', 'Stay safe'), ('yours', 'Your own repo'), ('practice', 'Practice')]),
])
S('ch01/12-applications', [
    ('p-slate', 'One recipe', 'fan', 'start here', [('map', 'Many domains'), ('pattern', 'Propose, verify')]),
    ('p-rose', 'Health', 'people', 'heal', [('med', 'Medicine'), ('bio', 'Life sciences')]),
    ('p-teal', 'The world', 'globe', 'model it', [('mat', 'Materials'), ('weather', 'Weather'), ('gencast', 'A real typhoon')]),
    ('p-blue', 'Computing', 'code', 'compute', [('math', 'Math, algorithms'), ('code', 'Software'), ('research', 'Research itself')]),
    ('p-orange', 'Engineering', 'gear', 'build', [('robot', 'Robotics'), ('design', 'Design'), ('net', 'Networks, signals'), ('practice', 'Practice')]),
])
S('ch01/13-ai-policy-law', [('p-slate','Why it matters','qmark','start here',[('why','Four kinds of rules')]),('p-orange','Risk tiers','shield','classify',[('tiers','Four tiers'),('predict','Predict a tier'),('classify','Classify a system')]),('p-blue','Roles, dates','people','who and when',[('roles','Providers, deployers'),('timeline','When rules apply'),('frameworks','NIST and ISO')]),('p-purple','Copyright','book','who owns it',[('training','Training data'),('outputs','Who owns outputs')]),('p-teal','Licenses','checklist','can I use it',[('licenses','Code, data, models'),('canuse','Can I use it?'),('checklist','Project checklist'),('practice','Practice')])])

# ------------------------------------------------------------------ Chapter 2
S('ch02/01-vectors-matrices', [
    ('p-blue', 'Vectors', 'vectors', 'start here', [('vec', 'Two views'), ('dot', 'Dot product'), ('angle', 'Angle, projection'), ('sim1', 'Two vectors')]),
    ('p-teal', 'Norms', 'rings', 'measure', [('norms', 'Norms, distance')]),
    ('p-gold', 'Matrices', 'grid', 'act on them', [('mat', 'Table or function'), ('rows', 'Row by row'), ('colview', 'Column by column'), ('prod', 'Products, order')]),
    ('p-purple', 'Inverses', 'arrows', 'undo it', [('det', 'Determinant'), ('inv', 'Inverse'), ('sim2', 'Move the plane'), ('practice', 'Practice')]),
])
S('ch02/02-eigen-svd', [
    ('p-blue', 'Eigenvectors', 'vectors', 'start here', [('idea', 'Only stretched'), ('sim1', 'Find them'), ('find', 'Eigenvalues')]),
    ('p-teal', 'Symmetric', 'grid', 'special case', [('sym', 'Symmetric matrices')]),
    ('p-gold', 'The SVD', 'arrows', 'any matrix', [('svd', 'Rotate, stretch'), ('sim2', 'Three steps')]),
    ('p-purple', 'Low rank', 'image', 'compress', [('lowrank', 'Low-rank approx.'), ('sim3', 'Image by pieces'), ('later', 'Where they return'), ('practice', 'Practice')]),
])
S('ch02/03-calculus', [
    ('p-blue', 'Slopes', 'ucurve', 'start here', [('slope', 'A slope'), ('sim1', 'Secant, tangent')]),
    ('p-teal', 'Many inputs', 'contour', 'go multivariate', [('partial', 'Partial derivatives'), ('grad', 'The gradient'), ('sim2', 'Contour map')]),
    ('p-orange', 'Chain rule', 'pipeline', 'compose', [('chain', 'The chain rule'), ('jac', 'The Jacobian')]),
    ('p-purple', 'More tools', 'grid', 'go further', [('hess', 'The Hessian'), ('num', 'Numerical check'), ('practice', 'Practice')]),
])
S('ch02/04-probability', [
    ('p-purple', 'Random variables', 'rv', 'start here', [('rv', 'Mass, density')]),
    ('p-teal', 'Summaries', 'sum', 'summarize it', [('exp', r'Expectation \(\mathbb{E}[X]\)'), ('spread', r'Spread \(\sigma^2\)'), ('cov', 'Covariance')]),
    ('p-blue', 'Two variables', 'two', 'two at once', [('joint', 'Joint, conditional'), ('indep', 'Independent or not'), ('bayes', "Bayes' rule")]),
    ('p-orange', 'Distributions', 'bell', 'name its shape', [('dists', 'Five you will meet'), ('normal', 'Normal 68–95–99.7'), ('galton', 'Peg board'), ('sim1', 'Sample from them')]),
    ('p-gold', 'Averages', 'avg', 'average many', [('lln', 'Trust an average'), ('run', 'Watch one settle'), ('sim2', 'Sample means'), ('practice', 'Practice')]),
], caption='The section as a mind map: start from random variables, then summarize them, look at two at once, name their shape, and average many. Each entry shows its subsection number; click one to go there.',
   notes="A random variable is the starting point. You can summarize it with a few numbers (its expectation and spread), study how two of them move together (joint and conditional probability, independence, Bayes' rule), or name its shape (the common distributions). The last part brings these together: the average of many draws has a predictable mean and spread, and a bell shape whatever the original distribution. That fact is why measured accuracies and mini-batch gradients can be trusted later in the course.",
   speaker='The center appears first; each click adds one branch: start here, summarize it, two at once, name its shape, average many. One sentence per branch. Come back to this slide at the averages.')

S('ch02/05-likelihood-entropy', [
    ('p-blue', 'Likelihood', 'bell', 'start here', [('lik', 'Likelihood'), ('sim1', 'A coin')]),
    ('p-teal', 'Maximizing', 'ucurve', 'take logs', [('log', 'Work with logs'), ('normal', 'Normal mean')]),
    ('p-gold', 'Losses', 'decay', 'derive', [('losses', 'Two losses')]),
    ('p-purple', 'Information', 'bars', 'measure', [('entropy', 'Entropy'), ('kl', 'Cross-entropy, KL'), ('sim2', 'Two distributions'), ('practice', 'Practice')]),
])

# ------------------------------------------------------------------ Chapter 3
S('ch03/01-what-is-ml', [
    ('p-blue', 'Two ways', 'code', 'start here', [('classifier', 'A spam classifier'), ('two-ways', 'One task, two ways'), ('flip', 'Programs vs. learning'), ('why', 'Where it pays off'), ('sim', 'Rules vs. learning')]),
    ('p-teal', 'Definition', 'book', 'define it', [('def', 'What learning means'), ('ingredients', 'Three ingredients'), ('sweep', 'Training is a search')]),
    ('p-gold', 'Curve fitting', 'scatter', 'fit', [('degrees', 'Degree 0 to 3'), ('curve', 'Just curve fitting?'), ('curve2', 'Fitting vs. learning')]),
    ('p-purple', 'Neighbors', 'graph', 'relate', [('fields', 'Stats, optimization'), ('myths', 'Misconceptions'), ('gigo', 'Garbage in, out'), ('practice', 'Practice')]),
])
S('ch03/02-types-of-ml', [
    ('p-blue', 'Supervised', 'icon:sup', 'with labels', [('tree', 'The overview'), ('supervised', 'With labels'), ('suppics', 'Labeled pictures'), ('house', 'A house price'), ('regclass', 'Regression, classes')]),
    ('p-teal', 'Unsupervised', 'clusters', 'no labels', [('unsup', 'Three tasks'), ('cluster', 'Clustering'), ('dimred3', 'Fewer dimensions'), ('selfsup', 'Self-supervised')]),
    ('p-gold', 'Reinforcement', 'bandit', 'rewards', [('rlinside', 'Learn by reward'), ('rlloop', 'Step by step'), ('explore', 'Explore, exploit')]),
    ('p-purple', 'Which kind', 'checklist', 'pick one', [('guide', 'Three kinds'), ('flow', 'Which kind fits?'), ('hybrid', 'Combine them'), ('mindmap', 'Applications'), ('practice', 'Practice')]),
])
S('ch03/06-scoping', [
    ('p-rose', 'Why stall', 'warning', 'start here', [('stall', 'Four traps')]),
    ('p-blue', 'The question', 'checklist', 'narrow it', [('funnel', 'Topic to question'), ('question', 'A testable question')]),
    ('p-teal', 'Check it', 'bars', 'check it', [('data', 'Data you can get'), ('yardstick', 'The yardstick'), ('genai', 'Language models')]),
    ('p-gold', 'The plan', 'layers', 'write it', [('example', 'A plan on one page'), ('game', 'Sort the ideas')]),
    ('p-purple', 'The work', 'clock', 'finish it', [('work', 'Plan the work'), ('practice', 'Practice')]),
])
S('ch03/03-pipeline', [
    ('p-slate', 'A process', 'pipeline', 'start here', [('process', 'A loop of stages'), ('sim', 'The pipeline'), ('formulate', 'Formulate')]),
    ('p-teal', 'Data', 'icon:data', 'prepare', [('data', 'Collect'), ('clean', 'Clean'), ('features', 'Features')]),
    ('p-gold', 'Modeling', 'descent', 'fit', [('baseline', 'Baselines first'), ('models', 'Model families'), ('train', 'Train')]),
    ('p-purple', 'Evaluation', 'twocurves', 'judge', [('eval', 'Evaluate'), ('metrics', 'Metrics')]),
    ('p-orange', 'Production', 'gear', 'ship', [('deploy', 'Deploy, monitor'), ('drift', 'A model ages'), ('fail', 'Where it fails'), ('practice', 'Practice')]),
])
S('ch03/04-data', [
    ('p-blue', 'The table', 'grid', 'start here', [('why', 'Data come first'), ('table', 'Features, labels'), ('matrix', 'Design matrix')]),
    ('p-purple', 'To numbers', 'bars', 'encode', [('kinds', 'Kinds of data'), ('onehot', 'Encode categories')]),
    ('p-teal', 'Preparation', 'gear', 'clean it', [('scale', 'Standardize'), ('units', 'Why scale matters'), ('missing', 'Missing values')]),
    ('p-gold', 'Splits', 'split', 'hold out', [('split', 'Train, valid, test'), ('sim', 'Splits and leaks'), ('dups', 'Duplicates')]),
    ('p-rose', 'Leakage', 'warning', 'avoid it', [('leak', 'Data leakage'), ('time', 'Split by time'), ('safe', 'The safe order'), ('practice', 'Practice')]),
])
S('ch03/05-generalization', [
    ('p-blue', 'Two errors', 'magnifier', 'start here', [('errors', 'Train vs. test'), ('memorize', 'Not learning'), ('memgen', 'Memorize or learn')]),
    ('p-rose', 'Overfitting', 'icon:overfit', 'beware', [('three', 'Three models'), ('overfit', 'Overfitting'), ('grow', 'Complexity grows')]),
    ('p-orange', 'Two curves', 'twocurves', 'measure', [('sim', 'Memorize or not'), ('curves', 'Two curves'), ('gap', 'The gap')]),
    ('p-gold', 'Validation', 'split', 'validate', [('valid', 'Validation picks'), ('valcurve', 'Pick the degree'), ('peek', 'Not the test set')]),
    ('p-purple', 'Tradeoff', 'ucurve', 'balance', [('tradeoff', 'A first look'), ('diagnose', 'Read the errors'), ('practice', 'Practice')]),
])

# ------------------------------------------------------------------ Chapter 4
S('ch04/01-linear-regression', [
    ('p-blue', 'The model', 'scatter', 'start here', [('roster', 'Chapter models'), ('model', 'A line'), ('resid', 'Residuals')]),
    ('p-teal', 'The loss', 'ucurve', 'score it', [('mse', 'Squared error'), ('shrink', 'Squares shrink'), ('gauss', 'Gaussian noise')]),
    ('p-gold', 'One feature', 'hand', 'solve it', [('closed', 'Cov over var'), ('derive', 'Derivation'), ('worked', 'Worked example')]),
    ('p-purple', 'Many features', 'grid', 'use matrices', [('matrix', 'Design matrix'), ('plane', 'A plane'), ('normal', 'Normal equations')]),
    ('p-green', 'In practice', 'checklist', 'judge it', [('r2', 'R squared'), ('why', 'Everywhere'), ('limits', 'Limits'), ('practice', 'Practice')]),
])
S('ch04/02-gradient-descent', [
    ('p-blue', 'The idea', 'descent', 'start here', [('why', 'Why iterate'), ('search', 'Trial and error'), ('picture', 'In one picture')]),
    ('p-teal', 'The rule', 'arrows', 'one step', [('loss', 'Minimize a loss'), ('rule', 'The update rule'), ('grads', 'The gradient')]),
    ('p-gold', 'The algorithm', 'loop', 'repeat it', [('algo', 'Flow chart'), ('story', 'Step by step'), ('worked', 'Worked example')]),
    ('p-orange', 'Step size', 'zigzag', 'tune it', [('lcurve', 'Learning curve'), ('eta', r'Choosing \(\eta\)'), ('thm', 'When it converges')]),
    ('p-purple', 'In practice', 'gear', 'use it', [('versus', 'Formula or steps'), ('variants', 'Three variants'), ('practice', 'Practice')]),
])

S('ch04/03-logistic-regression', [
    ('p-blue', 'The sigmoid', 'sigmoid', 'start here', [('why', 'Numbers to classes'), ('picture', 'In one picture'), ('sigmoid', 'The sigmoid')]),
    ('p-teal', 'The model', 'margin', 'a line', [('model', 'Model, boundary'), ('neuron', 'As a neuron'), ('bound2d', 'Two features')]),
    ('p-gold', 'The loss', 'ucurve', 'score it', [('likeli', 'Likelihood'), ('loss', 'Log loss'), ('grad', 'Gradient')]),
    ('p-orange', 'Training', 'loop', 'fit it', [('worked', 'One step by hand'), ('fit', 'Watch it fit'), ('train', 'Train in 2-D')]),
    ('p-purple', 'Softmax', 'bars', 'many classes', [('softmax', 'More classes'), ('onehot', 'One-hot labels'), ('regions', 'Class regions'), ('practice', 'Practice')]),
])
S('ch04/04-classification-metrics', [
    ('p-blue', 'Counts', 'grid', 'start here', [('setup', 'Scores to decisions'), ('conf', 'Confusion matrix'), ('acc', 'Accuracy')]),
    ('p-teal', 'Two rates', 'balance', 'weigh it', [('pr', 'Precision, recall'), ('f1', 'F1 score'), ('f1map', 'F1 in a picture')]),
    ('p-gold', 'Threshold', 'thresh', 'move it', [('thr', 'A choice'), ('sim', 'Move it'), ('rates', 'TPR and FPR')]),
    ('p-purple', 'ROC and AUC', 'roc', 'sweep it', [('roc3', 'Reading ROC'), ('aucp', 'Area under it'), ('pairs', 'AUC as ranking')]),
    ('p-orange', 'In practice', 'checklist', 'choose', [('prc', 'PR curve'), ('rocpr', 'ROC or PR?'), ('multi', 'More classes'), ('practice', 'Practice')]),
])
S('ch04/07-knn', [
    ('p-blue', 'The idea', 'clusters', 'start here', [('idea', 'Ask the neighbors'), ('algo', 'Step by step')]),
    ('p-green', 'Lazy learning', 'clock', 'store', [('train', 'No training loop'), ('lazy', 'Eager vs lazy'), ('when', 'When to use')]),
    ('p-teal', 'Distance', 'icon:knn', 'measure', [('dist', 'Measuring distance'), ('scale', 'Scale features')]),
    ('p-gold', 'Choosing k', 'ucurve', 'tune', [('knnpred', 'k-NN regions'), ('k', 'Small k, large k'), ('cvk', 'Cross-validation')]),
    ('p-purple', 'Beyond', 'chip', 'go further', [('weighted', 'Weighted votes'), ('regress', 'Regression'), ('cost', 'Many features'), ('practice', 'Practice')]),
])
S('ch04/08-decision-trees', [
    ('p-blue', 'The model', 'tree', 'start here', [('questions', 'A flowchart'), ('parts', 'Its parts')]),
    ('p-teal', 'Impurity', 'bars', 'measure', [('impurity', 'Entropy'), ('gini', 'Gini'), ('curves', 'Three curves')]),
    ('p-gold', 'Splits', 'split', 'choose', [('boxes', 'Leaves are boxes'), ('split', 'Worked example'), ('movesplit', 'Move the split')]),
    ('p-purple', 'Growing', 'twocurves', 'stop in time', [('grow', 'Greedy search'), ('stop', 'When to stop'), ('treepred', 'Overfitting')]),
    ('p-green', 'In practice', 'chip', 'use it', [('regression', 'Regression'), ('unstable', 'Instability'), ('proscons', 'When to use'), ('practice', 'Practice')]),
])
S('ch04/09-ensembles', [
    ('p-slate', 'Many trees', 'people', 'start here', [('whynot', 'Why not one tree?')]),
    ('p-blue', 'Forests', 'folds', 'average', [('crowd', 'Why averaging helps'), ('vote', 'A forest votes'), ('bagging', 'Bootstrap samples'), ('random', 'Rows and columns')]),
    ('p-green', 'At work', 'icon:forest', 'measure', [('forest', 'The algorithm'), ('forestpred', 'Tree vs. forest'), ('biasvar', 'Why it works'), ('impscores', 'Importance')]),
    ('p-orange', 'Boosting', 'arrows', 'fix errors', [('seq', 'Parallel or in turn'), ('boosting', 'Fit what is left'), ('boostpred', 'Stage by stage'), ('gb', 'Gradient boosting')]),
    ('p-purple', 'Choosing', 'balance', 'choose', [('hyper', 'Settings'), ('whenrf', 'When to use a forest'), ('xgb', 'Why XGBoost'), ('compare', 'Forest or boosting?'), ('practice', 'Practice')]),
])
S('ch04/10-svm', [
    ('p-slate', 'An SVM', 'margin', 'start here', [('what', 'Hyperplane, margin')]),
    ('p-blue', 'Max margin', 'thresh', 'widest band', [('idea', 'Which line?'), ('geom', 'Margin geometry'), ('problem', 'Hard margin'), ('solve', 'How it is solved')]),
    ('p-teal', 'Soft margin', 'outlier', 'allow errors', [('soft', 'Slack variables'), ('cvals', 'The role of C'), ('hinge', 'Hinge loss'), ('whyhinge', 'Why the hinge?')]),
    ('p-gold', 'Kernels', 'rings', 'lift', [('lift', 'Lift to 3D'), ('kernels', 'Kernel trick'), ('decision', 'Decision function'), ('kernelex', 'Kernels by hand'), ('rbf', 'RBF bumps')]),
    ('p-purple', 'In practice', 'checklist', 'use it', [('whichk', 'Which kernel?'), ('practice', 'Scale and tune'), ('uses', 'Where it is used'), ('vslog', 'SVM or logistic?'), ('selfcheck', 'Practice')]),
])
S('ch04/11-naive-bayes', [
    ('p-slate', 'Naive Bayes', 'two', 'start here', [('what', 'Most probable class')]),
    ('p-blue', 'Classifier', 'checklist', 'score', [('bayes', "Bayes' rule"), ('classify', 'Train and predict'), ('naive', 'Naive assumption'), ('tennis', 'A table by hand')]),
    ('p-teal', 'Gaussian', 'bell', 'numbers', [('gaussian', 'Bell curves'), ('bound', 'Line or curve'), ('sim1', 'Try it')]),
    ('p-gold', 'Words', 'icon:token', 'count', [('kinds', 'Three kinds'), ('words', 'A spam filter'), ('smoothing', 'Laplace smoothing'), ('logs', 'Log space')]),
    ('p-purple', 'In practice', 'balance', 'use it', [('when', 'Strengths, limits'), ('uses', 'Where it is used'), ('compare', 'Five classifiers'), ('practice', 'Practice')]),
])
S('ch04/13-model-comparison', [
    ('p-blue', 'Assumptions', 'clusters', 'start here', [('bias', 'Every model assumes'), ('galpred', 'Who fails on XOR?'), ('gallery', 'Six models'), ('scores', 'Scoreboard')]),
    ('p-teal', 'Compare', 'grid', 'side by side', [('nfl', 'No free lunch'), ('table1', 'What each assumes'), ('table2', 'Cost, tuning')]),
    ('p-gold', 'First choice', 'checklist', 'pick', [('recipe', 'A first model'), ('beyond', 'Other models'), ('families', 'Big picture')]),
    ('p-purple', 'Fair tests', 'balance', 'test fairly', [('fair', 'Fair comparison'), ('noise', '91% or 90%?'), ('winner', 'Test-set choice'), ('practice', 'Practice')]),
])
S('ch04/14-messy-data', [('p-slate','Why it fails','qmark','start here',[('why','Where projects fail')]),('p-rose','Imbalance','bars','rebalance',[('imb','When accuracy lies'),('imbsim','Rebalance it'),('fixes','Four fixes')]),('p-gold','Gaps, inputs','grid','fill, engineer',[('missing','Why values go missing'),('impute','Filling the holes'),('features','Better inputs'),('cyclic','Time on a circle')]),('p-purple','Leakage','warning','stop leaks',[('leak','Four leaks'),('leakpred','Noise or signal?'),('leaksim','Select in each fold'),('groups','Same machine twice'),('pipe','Pipeline per fold')]),('p-green','Checklist','checklist','pre-flight',[('checklist','Pre-flight checklist'),('practice','Practice')])])
S('ch04/15-explainability', [('p-slate','Why explain','qmark','start here',[('why','Reasons and kinds')]),('p-blue','Global','bars','whole model',[('coef','Coefficient traps'),('permpred','Permutation'),('perm','Shuffle a column'),('pdp','PDP and ICE')]),('p-teal','Shapley','puzzle','share fairly',[('shapley','A fair share'),('shapsim','Waterfall'),('shap','SHAP in practice')]),('p-gold','Local','magnifier','zoom in',[('lime','LIME'),('beyond','Saliency, what-ifs')]),('p-rose','Limits','warning','beware',[('pitfalls','What they miss'),('practice','Practice')])])

# ------------------------------------------------------------------ Chapter 5
S('ch05/01-kmeans', [
    ('p-slate', 'The chapter', 'layers', 'start here', [('chapter', 'Four jobs'), ('what', 'Clustering'), ('uses', 'Uses')]),
    ('p-blue', 'Objective', 'scatter', 'define', [('objective', 'WCSS'), ('loop', 'Assign, update'), ('steps', 'Why it stops')]),
    ('p-teal', 'See it work', 'loop', 'simulate', [('voronoi', 'Straight borders'), ('example', 'By hand'), ('wcss', 'Objective falls')]),
    ('p-gold', 'Start and k', 'checklist', 'choose', [('init', 'Local minima'), ('kpp', 'k-means++'), ('choosek', 'Elbow, silhouette')]),
    ('p-purple', 'Use it well', 'warning', 'beware', [('scaling', 'Scaling'), ('limits', 'Failures'), ('practice', 'Checklist'), ('selfcheck', 'Practice')]),
])
S('ch05/02-hierarchical', [
    ('p-slate', 'The idea', 'tree', 'start here', [('idea', 'One tree'), ('uses', 'Uses'), ('twoways', 'Two ways')]),
    ('p-blue', 'The algorithm', 'loop', 'build it', [('steps', 'Merge the closest'), ('anatomy', 'Dendrogram'), ('example', 'By hand')]),
    ('p-teal', 'Linkage', 'graph', 'compare', [('linkage', 'Five rules'), ('merge', 'Chaining'), ('linkgrid', 'Four data sets')]),
    ('p-gold', 'Cut the tree', 'thresh', 'choose', [('wardmath', "Ward's method"), ('cut', 'Largest gap'), ('cutsim', 'Cut it')]),
    ('p-purple', 'In practice', 'warning', 'beware', [('distance', 'Distances'), ('cost', 'Cost n²'), ('vskmeans', 'vs k-means'), ('practice', 'Practice')]),
])
S('ch05/03-dbscan', [
    ('p-slate', 'The idea', 'scatter', 'start here', [('idea', 'Dense regions'), ('uses', 'Uses'), ('params', 'ε and MinPts')]),
    ('p-blue', 'Three kinds', 'graph', 'define', [('kinds', 'Core, border, noise'), ('reach', 'Reachable'), ('algo', 'Algorithm')]),
    ('p-teal', 'Run it', 'loop', 'by hand', [('example', 'By hand'), ('sim', 'Step by step'), ('shapes', 'vs k-means')]),
    ('p-gold', 'Choose ε', 'thresh', 'tune', [('choose', 'k-distance plot'), ('epssim', 'Choose ε'), ('density', 'Densities')]),
    ('p-purple', 'In practice', 'warning', 'beware', [('distance', 'Dimensions'), ('compare', 'Compare'), ('proscons', 'When to use'), ('practice', 'Practice')]),
])
S('ch05/04-gmm', [
    ('p-slate', 'The model', 'scatter', 'start here', [('why', 'Beyond k-means'), ('mix1d', 'Bell curves'), ('cov2d', 'Covariance')]),
    ('p-blue', 'Soft clusters', 'dice', 'assign', [('recipe', 'A recipe'), ('soft', 'Soft'), ('example', 'By hand')]),
    ('p-teal', 'EM', 'loop', 'fit', [('emloop', 'E and M'), ('emsteps', 'In action'), ('sim', 'Step by step')]),
    ('p-gold', 'Choices', 'thresh', 'tune', [('loglik', 'Restarts'), ('covtypes', 'Covariance types'), ('bic', 'BIC')]),
    ('p-purple', 'In practice', 'warning', 'beware', [('density', 'Density'), ('compare', 'Compare'), ('proscons', 'When to use'), ('practice', 'Practice')]),
])
S('ch05/05-association-rules', [
    ('p-slate', 'The data', 'basket', 'start here', [('uses', 'Uses'), ('baskets', 'Itemsets'), ('support', 'Support')]),
    ('p-blue', 'Rule quality', 'bars', 'score', [('conf', 'Confidence'), ('lift', 'Lift'), ('critical', 'Worthless rules')]),
    ('p-teal', 'By hand', 'checklist', 'examples', [('deck', 'Lift above 1'), ('exneg', 'Lift below 1'), ('deckrun', 'Apriori by hand')]),
    ('p-gold', 'Apriori', 'tree', 'search', [('principle', 'The principle'), ('algo', 'Level by level'), ('run', 'Worked run')]),
    ('p-purple', 'In practice', 'warning', 'use it', [('rules', 'To rules'), ('sim', 'Simulation'), ('beyond', 'FP-growth, Eclat'), ('practice', 'Practice')]),
])
S('ch05/06-pca', [
    ('p-slate', 'Why PCA', 'icon:feat', 'start here', [('why', 'Fewer dimensions'), ('uses', 'Uses'), ('variance', 'Variance')]),
    ('p-blue', 'The recipe', 'icon:flow', 'five steps', [('recipe', 'Five steps'), ('center', 'Center, scale'), ('cov', 'Covariance')]),
    ('p-teal', 'The math', 'icon:sigma', 'eigenvectors', [('opt', 'Max variance'), ('kth', 'More components'), ('toy', 'Four points')]),
    ('p-gold', 'Compress', 'icon:pca', 'project', [('project', 'Project, rebuild'), ('recon', 'Lost variance'), ('svd', 'Via the SVD')]),
    ('p-purple', 'Choose k', 'bars', 'and limits', [('evr', 'Scree plot'), ('sim2', 'Digit images'), ('limits', 'Where it fails'), ('practice', 'Practice')]),
])
S('ch05/07-manifold', [
    ('p-slate', 'Why nonlinear', 'wave', 'start here', [('curved', 'A rolled sheet'), ('idea', 'Keep neighbors')]),
    ('p-blue', 't-SNE', 'clusters', 'how it works', [('steps', 'Four steps'), ('math', 'The formulas'), ('tail', 'Heavy tail')]),
    ('p-teal', 'Reading it', 'checklist', 'trust wisely', [('perp', 'Perplexity'), ('misread', 'What it hides'), ('rules', 'Read it well')]),
    ('p-gold', 'UMAP', 'graph', 'faster', [('umap', 'Its steps'), ('umapparams', 'Settings'), ('vs', 'New points')]),
    ('p-purple', 'In practice', 'icon:emb', 'choose', [('umapuse', 'UMAP or t-SNE'), ('ae', 'Autoencoders'), ('apps', 'Where used'), ('practice', 'Practice')]),
])
S('ch05/08-anomaly-detection', [
    ('p-slate', 'The problem', 'outlier', 'start here', [('what', 'Three kinds'), ('uses', 'Where used'), ('hard', 'Why it is hard')]),
    ('p-blue', 'Distance', 'scatter', 'how far', [('neighbors', 'Have neighbors?'), ('three', 'Three scores'), ('choosek', 'Choosing k')]),
    ('p-teal', 'Pitfalls', 'warning', 'watch out', [('scaling', 'Scaling'), ('dims', 'Many features'), ('lof', 'Mixed density')]),
    ('p-gold', 'Other methods', 'tree', 'no distance', [('iforest', 'Isolation'), ('ocsvm', 'Boundary'), ('recon', 'Reconstruction')]),
    ('p-purple', 'Evaluate', 'checklist', 'choose', [('choose', 'Which family'), ('eval', 'Precision, recall'), ('threshold', 'The threshold'), ('practice', 'Practice')]),
])

# ------------------------------------------------------------------ Chapter 6
S('ch06/01-perceptron', [
    ('p-blue', 'The neuron', 'neuron', 'start here', [('bio', 'A real neuron'), ('neuron', 'An artificial neuron'), ('geometry', 'It draws a line')]),
    ('p-teal', 'Learning', 'loop', 'learn', [('rule', 'Learn from mistakes'), ('sim', 'The rule'), ('separable', 'When it stops')]),
    ('p-rose', 'XOR', 'warning', 'its limit', [('xorsim', 'Four points'), ('xor', 'Why impossible')]),
    ('p-purple', 'History', 'timeline', 'context', [('history', 'A short history'), ('practice', 'Practice')]),
])
S('ch06/02-mlp', [
    ('p-blue', 'Layers', 'net', 'start here', [('layers', 'Neurons to layers'), ('xor', 'XOR solved'), ('xorsim', 'Two spaces'), ('features', 'Learned features')]),
    ('p-teal', 'Bookkeeping', 'grid', 'count', [('notation', 'Notation'), ('shapes', 'Shapes'), ('params', 'Parameters'), ('cost', 'What it costs')]),
    ('p-gold', 'Forward pass', 'arrows', 'compute', [('what', 'What it is'), ('hand', 'By hand'), ('sim', 'Step through'), ('batch', 'Many at once')]),
    ('p-purple', 'Capacity', 'spark', 'how big', [('play', 'Playground'), ('depth', 'Width and depth'), ('uat', 'Approximation'), ('zoo', 'Network zoo'), ('practice', 'Practice')]),
])
S('ch06/03-activations', [
    ('p-blue', 'Nonlinearity', 'curves3', 'start here', [('why', 'Why nonlinear?'), ('want', 'What we want')]),
    ('p-teal', 'Smooth ones', 'sigmoid', 'squash', [('smooth', 'Sigmoid, tanh'), ('sim', 'Explorer')]),
    ('p-gold', 'ReLU', 'relu', 'cut at zero', [('relu', 'ReLU family'), ('saturation', 'Saturation')]),
    ('p-purple', 'Outputs', 'bars', 'choose', [('softmax', 'Softmax'), ('choose', 'Which one?'), ('practice', 'Practice')]),
])
S('ch06/04-losses', [
    ('p-blue', 'The role', 'descent', 'start here', [('what', 'What it does')]),
    ('p-teal', 'Regression', 'scatter', 'numbers', [('sqabs', 'Squared, absolute'), ('huber', 'Huber'), ('simreg', 'One outlier')]),
    ('p-gold', 'Classes', 'sigmoid', 'categories', [('bce', 'Two classes'), ('simclass', 'Confident, wrong'), ('cce', 'K classes')]),
    ('p-purple', 'Matching', 'checklist', 'match', [('match', 'Output and loss'), ('mle', 'Where they come from'), ('practice', 'Practice')]),
])

# ------------------------------------------------------------------ Chapter 7
S('ch07/01-backpropagation', [
    ('p-blue', 'The question', 'qmark', 'start here', [('problem', 'Which weight?')]),
    ('p-teal', 'Graphs', 'graph', 'chain rule', [('graph', 'On a graph'), ('graphsim', 'Forward, back')]),
    ('p-gold', 'Equations', 'neuron', 'derive', [('neuron', 'One neuron'), ('four', 'Four equations'), ('hand', 'By hand'), ('bpsim', 'Backpropagation')]),
    ('p-purple', 'At scale', 'layers', 'automate', [('batch', 'Any depth'), ('autodiff', 'Autodiff'), ('practice', 'Practice')]),
])
S('ch07/02-minibatch-sgd', [
    ('p-blue', 'The problem', 'bars', 'start here', [('why', 'Why not all data?')]),
    ('p-teal', 'Mini-batches', 'icon:batch', 'sample a few', [('mb', 'Mini-batch gradient')]),
    ('p-orange', 'Batch size', 'zigzag', 'choose it', [('predict', 'Predict first'), ('lab', 'Try batch sizes')]),
    ('p-purple', 'Schedules', 'decay', 'then slow down', [('sched', 'Never settles'), ('practice', 'Practice')]),
])
S('ch07/03-learning-curves', [
    ('p-blue', 'Vocabulary', 'split', 'start here', [('vocab', 'Batch, epoch'), ('epochsim', 'One epoch')]),
    ('p-teal', 'The loop', 'icon:epoch', 'repeat', [('shuffle', 'Shuffle'), ('loop', 'Training loop')]),
    ('p-gold', 'Curves', 'twocurves', 'read them', [('curve', 'What it plots'), ('shapes', 'Reading them'), ('curvesim', 'Learning curves')]),
    ('p-purple', 'Stopping', 'clock', 'stop early', [('early', 'Early stopping'), ('practice', 'Practice')]),
])

# ------------------------------------------------------------------ Chapter 8
S('ch07/04-vanishing-gradients', [
    ('p-blue', 'The product', 'decay', 'start here', [('product', 'Many numbers'), ('chain', 'From the chain rule'), ('numbers', '0.25 or 1.5')]),
    ('p-teal', 'Layers', 'layers', 'go deep', [('matrix', 'Whole layers'), ('sim', 'Depth, gradients')]),
    ('p-rose', 'Symptoms', 'warning', 'spot it', [('symptoms', 'In training')]),
    ('p-purple', 'Fixes', 'residual', 'fix it', [('fixes', 'What helps'), ('residual', 'Residuals'), ('clip', 'Clipping'), ('practice', 'Practice')]),
])
S('ch07/05-initialization', [
    ('p-blue', 'Start values', 'dice', 'start here', [('zeros', 'Not all zeros'), ('scale', 'Small or large')]),
    ('p-teal', 'Variance', 'bell', 'keep steady', [('variance', 'Keep it steady'), ('rules', 'Xavier and He'), ('sim', 'Try it')]),
    ('p-gold', 'Inputs', 'scatter', 'standardize', [('inputs', 'Standardize')]),
    ('p-purple', 'Normalize', 'bars', 'each layer', [('bn', 'Batch norm'), ('bntest', 'At test time'), ('ln', 'Layer norm'), ('practice', 'Practice')]),
])
S('ch07/06-optimizers', [
    ('p-blue', 'The problem', 'zigzag', 'start here', [('limits', 'Where SGD struggles')]),
    ('p-teal', 'Momentum', 'arrows', 'build speed', [('momentum', 'Momentum'), ('nesterov', 'Nesterov')]),
    ('p-gold', 'Per parameter', 'bars', 'adapt', [('adagrad', 'AdaGrad'), ('rmsprop', 'RMSProp'), ('adam', 'Adam')]),
    ('p-purple', 'In practice', 'checklist', 'choose', [('sim', 'Optimizer race'), ('adamw', 'AdamW'), ('practice', 'Choosing one'), ('selfcheck', 'Practice')]),
])
S('ch07/07-lr-schedules', [
    ('p-blue', 'Motivation', 'qmark', 'start here', [('why', 'A compromise')]),
    ('p-teal', 'Decays', 'decay', 'shrink', [('decays', 'Three decays'), ('cosine', 'Cosine'), ('warmup', 'Warm-up'), ('sim', 'Schedules')]),
    ('p-gold', 'Adaptive', 'cosine', 'react', [('plateau', 'On plateau'), ('onecycle', 'One-cycle')]),
    ('p-purple', 'In practice', 'checklist', 'combine', [('together', 'With optimizers'), ('recipe', 'A recipe'), ('practice', 'Practice')]),
])
S('ch07/08-private-learning', [('p-slate','Why privacy','lock','start here',[('why','Data stays put'),('leaks','Models remember')]),('p-blue','Federated','net','share models',[('fl','The loop'),('fedavg','FedAvg'),('predict','Predict first'),('fedsim','Non-IID clients'),('updates','Updates leak')]),('p-teal','Privacy math','dice','add noise',[('dpdef','Definition'),('rr','Randomized response'),('laplace','Laplace, Gaussian'),('dpsim','Privacy dial')]),('p-purple','Clip, noise','descent','clip and noise',[('dpsgd','DP-SGD'),('practice','Practice')])])

# ------------------------------------------------------------------ Chapter 9
S('ch04/12-bias-variance', [
    ('p-blue', 'Many draws', 'scatter', 'start here', [('draws', 'One draw'), ('sim', 'Many fits')]),
    ('p-teal', 'Decomposition', 'bars', 'split error', [('decomp', 'The decomposition'), ('meaning', 'Each term'), ('underfit', 'High bias'), ('overfit', 'High variance')]),
    ('p-gold', 'Tradeoff', 'ucurve', 'balance', [('moves', 'More data'), ('ucurve', 'The U-curve'), ('capacity', 'Capacity'), ('curse', 'The curse'), ('grid', 'Three fits')]),
    ('p-purple', 'One run', 'twocurves', 'diagnose', [('two', 'Two numbers'), ('fix', 'What to do'), ('lc', 'Learning curves'), ('lcsim', 'Try it'), ('practice', 'Practice')]),
])
S('ch08/02-double-descent', [
    ('p-blue', 'The puzzle', 'qmark', 'start here', [('puzzle', 'The puzzle')]),
    ('p-teal', 'The curve', 'double', 'see it', [('threshold', 'Interpolation'), ('curve', 'Double descent'), ('sim', 'Computed live')]),
    ('p-gold', 'Explanations', 'ucurve', 'explain', [('peak', 'The peak'), ('minnorm', 'The second drop')]),
    ('p-purple', 'In practice', 'checklist', 'apply', [('honest', 'What is known'), ('advice', 'What changes'), ('practice', 'Practice')]),
])
S('ch04/05-cross-validation', [
    ('p-blue', 'One split', 'dice', 'start here', [('holdout', 'Three sets'), ('noisy', 'Noisy measure')]),
    ('p-teal', 'k-fold', 'folds', 'rotate', [('kfold', 'k-fold'), ('sim', 'Folds take turns'), ('choosek', 'Choosing k')]),
    ('p-orange', 'Fit the data', 'clock', 'adapt', [('variants', 'Four variants'), ('time', 'Time order')]),
    ('p-gold', 'Model choice', 'ucurve', 'tune', [('select', 'The workflow'), ('gridtab', 'Grid search'), ('selsim', 'Pick a degree')]),
    ('p-purple', 'Honest score', 'avg', 'report', [('nested', 'Nested'), ('report', 'Mean and spread'), ('practice', 'Practice')]),
])
S('ch04/06-regularization', [
    ('p-blue', 'The idea', 'balance', 'start here', [('idea', 'Prefer simple'), ('overfit', r'Calmed by \(\lambda\)'), ('tradeoff', 'Bias for variance')]),
    ('p-green', 'L2: ridge', 'rings', 'shrink', [('l2', 'Ridge'), ('valley', 'One answer'), ('decay', 'Weight decay')]),
    ('p-purple', 'L1: lasso', 'grid', 'select', [('l1', 'Exact zeros'), ('shapes', 'Three shapes')]),
    ('p-gold', 'Seeing it', 'scatter', 'explore', [('geo', 'Diamond, circle'), ('paths', r'What \(\lambda\) does')]),
    ('p-orange', 'Tuning', 'ucurve', 'tune', [('choose', 'Cross-validation'), ('beyond', 'Beyond penalties'), ('practice', 'Practice')]),
])
S('ch08/01-regularizing-networks', [
    ('p-blue', 'Penalties', 'rings', 'start here', [('wd', 'Weight decay')]),
    ('p-teal', 'Stop early', 'clock', 'stop', [('early', 'Early stopping')]),
    ('p-gold', 'Dropout', 'icon:drop', 'drop', [('dropout', 'Train and test'), ('dropsim', 'Regularize a net')]),
    ('p-purple', 'More data', 'image', 'augment', [('more', 'Augmentation'), ('practice', 'Practice')]),
])
S('ch08/03-calibration', [('p-slate','Trust a number','qmark','start here',[('trust','What 80% should mean')]),('p-blue','Measure it','bars','measure',[('reliability','Reliability diagram'),('ece','Calibration error'),('scores','Brier and log loss')]),('p-teal','Fix it','sigmoid','recalibrate',[('overconf','Overconfident nets'),('temp','Temperature scaling'),('tsim','Slide T'),('platt','Platt and isotonic')]),('p-purple','Two kinds','fan','tell apart',[('kinds','Aleatoric, epistemic')]),('p-gold','Guarantees','shield','cover',[('conformal','Conformal prediction'),('confsim','Pick a miss rate'),('abstain',"Saying I don't know"),('practice','Practice')])])

# ------------------------------------------------------------------ Chapter 10
S('ch09/01-cnn', [
    ('p-slate', 'Why convolution', 'qmark', 'start here', [('why', 'Not a dense layer')]),
    ('p-blue', 'Convolution', 'icon:cnn', 'slide a filter', [('conv', 'The operation'), ('sim', 'Convolve'), ('filters', 'Detectors')]),
    ('p-teal', 'Settings', 'grid', 'configure', [('stride', 'Stride, padding'), ('channels', 'Channels'), ('pool', 'Pooling')]),
    ('p-gold', 'Stacking', 'layers', 'stack', [('stack', 'Standard pattern'), ('rf', 'Receptive field'), ('equiv', 'Equivariance')]),
    ('p-purple', 'In practice', 'podium', 'reuse', [('nets', 'Landmark nets'), ('transfer', 'Transfer learning'), ('practice', 'Practice')]),
])
S('ch09/02-rnn', [
    ('p-blue', 'Sequences', 'icon:rnn', 'start here', [('seq', 'Order matters'), ('rec', 'Recurrence'), ('unroll', 'Unrolling'), ('tasks', 'Task types')]),
    ('p-teal', 'Training', 'arrows', 'go back', [('bptt', 'Through time'), ('memory', 'Memory length')]),
    ('p-gold', 'Gates', 'gear', 'remember', [('lstm', 'The LSTM cell'), ('lstmsim', 'Inside a cell'), ('gru', 'The GRU')]),
    ('p-purple', 'Variants', 'layers', 'extend', [('deep', 'Stacked, two-way'), ('limits', 'Limits'), ('practice', 'Practice')]),
])
S('ch09/03-gnn', [
    ('p-blue', 'Graphs', 'graph', 'start here', [('graphs', 'Graphs as data'), ('matrix', 'Two matrices'), ('why', 'Why not a CNN?')]),
    ('p-teal', 'Messages', 'arrows', 'pass them', [('mp', 'Message passing'), ('gcn', 'Graph convolution'), ('hand', 'By hand'), ('sim', 'Try it')]),
    ('p-gold', 'Depth', 'layers', 'stack', [('depth', 'Over-smoothing')]),
    ('p-purple', 'Uses', 'globe', 'apply', [('tasks', 'Node, edge, graph'), ('uses', 'Where used'), ('practice', 'Practice')]),
])
S('ch09/04-pinns', [
    ('p-slate', 'Why physics', 'qmark', 'start here', [('gap', 'Few measurements')]),
    ('p-blue', 'The idea', 'icon:pinn', 'add the law', [('system', 'Spring and damper'), ('idea', 'Equation in the loss'), ('residual', 'Residual by hand')]),
    ('p-teal', 'Training', 'loop', 'train', [('colloc', 'Collocation points'), ('sim', 'Try it')]),
    ('p-gold', 'Inverse', 'gear', 'find c', [('inverse', 'Unknown damping')]),
    ('p-purple', 'In practice', 'checklist', 'judge', [('limits', 'Help or struggle'), ('practice', 'Practice')]),
])
S('ch09/05-transfer-learning', [('p-slate','Why reuse','qmark','start here',[('why','Why pretrained?')]),('p-blue','The recipe','layers','reuse',[('what','General to specific'),('recipe','Backbone, new head'),('stages','Freeze, unfreeze')]),('p-teal','How much','gear','adapt',[('probe','Probe or fine-tune'),('lr','Learning rates'),('predict','Predict: 30 examples'),('sim','How much to unfreeze')]),('p-gold','Choosing','grid','choose',[('grid','Size and similarity'),('prep','Preprocessing')]),('p-purple','In practice','checklist','apply',[('pitfalls','Four pitfalls'),('defect','300 photos'),('practice','Practice')])])
S('ch09/06-detection-segmentation', [('p-slate','The tasks','layers','start here',[('tasks','Six tasks')]),('p-blue','Boxes','grid','find objects',[('iou','IoU'),('anchors','Grids and anchors'),('families','Three families')]),('p-teal','Clean up','checklist','deduplicate',[('nms','The algorithm'),('nmssim','Run NMS')]),('p-gold','Scoring','bars','evaluate',[('ap','Precision and AP'),('apsim','AP vs IoU')]),('p-purple','Pixels','image','segment',[('semseg','U-Net'),('segloss','IoU and Dice'),('instance','Instance, SAM'),('apply','In practice'),('practice','Practice')])])
S('ch09/07-time-series', [('p-slate','A time series','wave','start here',[('anatomy','Trend, season, noise')]),('p-teal','Baselines','podium','beat these',[('base','Three baselines'),('sim','Forecast a sensor'),('metrics','MAE, RMSE, MAPE, MASE')]),('p-gold','As regression','icon:feat','add lags',[('acf','Autocorrelation'),('lags','Lag features')]),('p-blue','Ahead in time','folds','test honestly',[('split','Backtesting'),('multi','Recursive or direct')]),('p-purple','Models','layers','choose',[('classic','Smoothing and ARIMA'),('choose','Which model when'),('interval','Prediction intervals'),('practice','Practice')])])
S('ch09/08-self-supervised', [('p-slate','Why','qmark','start here',[('why','Labels are scarce')]),('p-blue','Hide, predict','image','hide it',[('pretext','Pretext tasks'),('masked','Masked modeling')]),('p-teal','Contrast','arrows','pull, push',[('contrast','Same or different'),('simclr','SimCLR'),('infonce','InfoNCE loss')]),('p-gold','Train it','layers','avoid collapse',[('predict','No negatives?'),('embedsim','Try it'),('batch','What matters'),('noncontrast','BYOL, DINO')]),('p-purple','Use it','podium','evaluate',[('eval','Probe and k-NN'),('links','Where it leads'),('practice','Practice')])])
S('ch09/09-deployment', [('p-blue','Package','layers','start here',[('gap','Notebook to product'),('export','Export, ONNX'),('hw','Hardware ladder')]),('p-teal','Shrink','grid','fit the device',[('quant','Scale, zero-point'),('quantpred','One scale?'),('quantsim','Per channel'),('shrink','QAT, pruning'),('tinyml','TinyML')]),('p-gold','Serve','globe','answer',[('serve','Batch or online')]),('p-purple','Watch','clock','monitor',[('drift','Two drifts'),('driftsim','Drift monitor'),('rollout','Shadow, canary'),('practice','Practice')])])

# ------------------------------------------------------------------ Chapter 10 (reinforcement learning)
S('ch10/01-mdp', [
    ('p-slate', 'Acting to learn', 'loop', 'start here', [('why', 'Feedback is a score')]),
    ('p-blue', 'The MDP', 'grid', 'set it up', [('loop', 'The loop'), ('grid', 'The grid world'), ('trans', 'Transitions'), ('mdp', 'Five parts')]),
    ('p-teal', 'Assumptions', 'eye', 'check it', [('markov', 'Markov property'), ('partial', 'Hidden state'), ('reward', 'Rewards'), ('episodes', 'Episodes')]),
    ('p-gold', 'The return', 'bars', 'add it up', [('return', 'Discounting'), ('recur', 'Step by step'), ('example', 'Short or detour?'), ('builder', 'Build a return')]),
    ('p-purple', 'Policies', 'arrows', 'choose', [('policy', 'Two kinds'), ('expect', 'Expected return'), ('explorer', 'Explore'), ('framing', 'Frame a problem'), ('practice', 'Practice')]),
])
S('ch10/02-bellman', [
    ('p-slate', 'Values', 'grid', 'start here', [('values', 'State values')]),
    ('p-blue', 'The equation', 'loop', 'relate', [('qvals', 'Action values'), ('bellman', 'One step ahead'), ('backup', 'Backup diagram'), ('example', 'Check by hand')]),
    ('p-teal', 'Evaluation', 'descent', 'compute', [('linear', 'Linear system'), ('evaluation', 'Sweeps'), ('sweeper', 'Watch it'), ('ripple', 'Values spread')]),
    ('p-gold', 'Best policy', 'podium', 'optimize', [('optimal', 'Optimality'), ('best', 'Beat 1.04'), ('vi', 'Value iteration'), ('vibench', 'Explore')]),
    ('p-purple', 'Solve it', 'gear', 'iterate', [('converge', 'Why it converges'), ('pi', 'Policy iteration'), ('improve', 'Why it improves'), ('limits', 'Its limits'), ('practice', 'Practice')]),
])
S('ch10/03-q-learning', [
    ('p-slate', 'No model', 'dice', 'start here', [('recap', 'Only samples')]),
    ('p-blue', 'Prediction', 'zigzag', 'estimate', [('mc', 'Monte Carlo'), ('nudge', 'Step size'), ('td', 'One step ahead'), ('mctd', 'Which is better')]),
    ('p-teal', 'Control', 'split', 'act', [('control', 'Learn Q'), ('sarsa', 'SARSA'), ('qlearning', 'Q-learning'), ('targets', 'Two targets')]),
    ('p-gold', 'The cliff', 'warning', 'race', [('cliffsim', 'Race them'), ('cliffmap', 'Two routes'), ('cliffcurve', 'Reward earned')]),
    ('p-purple', 'Back to q*', 'grid', 'converge', [('qsim', 'Watch it learn'), ('qtables', 'Learned vs q*'), ('qconv', 'How fast'), ('limits', 'Its limits'), ('practice', 'Practice')]),
])
S('ch10/04-dqn', [
    ('p-slate', 'Too big', 'grid', 'start here', [('recap', 'Tables stop')]),
    ('p-blue', 'A network', 'net', 'approximate', [('states', 'Count states'), ('tablenet', 'Table to net'), ('regress', 'Regression'), ('example', 'One update')]),
    ('p-rose', 'Two fixes', 'warning', 'stabilize', [('triad', 'Why unstable'), ('replay', 'Replay'), ('replaysim', 'The memory'), ('target', 'Target copy')]),
    ('p-teal', 'Does it work', 'loop', 'test', [('algo', 'The loop'), ('dqnsim', 'Corridor'), ('corrcurve', 'What helped')]),
    ('p-gold', 'Atari, beyond', 'image', 'scale up', [('atari', 'Atari'), ('atarires', '49 games'), ('overest', 'Optimism'), ('improve', 'Improvements'), ('practice', 'Practice')]),
])
S('ch10/05-policy-gradients', [
    ('p-slate', 'Why policies', 'bandit', 'start here', [('recap', 'Values stop')]),
    ('p-blue', 'The gradient', 'descent', 'derive', [('policynet', 'Policy net'), ('stochastic', 'Random wins'), ('trick', 'Score trick'), ('continuous', 'Continuous')]),
    ('p-rose', 'Less noise', 'bell', 'baseline', [('baseline', 'Baseline'), ('rfsim', 'Bandit race'), ('advantage', 'Advantage'), ('actorcritic', 'Actor–critic')]),
    ('p-teal', 'Safe steps', 'warning', 'clip', [('bigstep', 'Too far'), ('ppo', 'The clip'), ('pposim', 'Explorer')]),
    ('p-gold', 'PPO at work', 'chat', 'apply', [('pporeuse', 'Reuse data'), ('ppoloop', 'PPO loop'), ('uses', 'Where used'), ('rlhf', 'Chatbots'), ('practice', 'Practice')]),
])
S('ch10/06-rl-practice', [
    ('p-slate', 'Where RL works', 'timeline', 'start here', [('timeline', 'Milestones since 1992')]),
    ('p-blue', 'Successes', 'podium', 'cases', [('alphago', 'AlphaGo'), ('selfplay', 'Self-play'), ('science', 'Control and science'), ('llm', 'Language models')]),
    ('p-rose', 'Hacking', 'warning', 'pitfall', [('rewards', 'Rewards gone wrong'), ('hacksim', 'Simulation'), ('realhacks', 'Real cases'), ('shaping', 'Safe shaping')]),
    ('p-teal', 'Sim to real', 'gear', 'transfer', [('samples', 'Experience'), ('robots', 'Robots'), ('sim2real', 'Reality gap'), ('s2rsim', 'Simulation')]),
    ('p-gold', 'Doing it', 'checklist', 'build', [('truncation', 'Time limits'), ('seeds', 'Seeds'), ('workflow', 'Recipe'), ('tools', 'Tools'), ('practice', 'Practice')]),
])

# ------------------------------------------------------------------ Chapter 12
S('ch12/01-generative-modeling', [
    ('p-slate', 'Why generate', 'icon:gen', 'start here', [('makes', 'What models make')]),
    ('p-blue', 'The goal', 'contour', 'learn p(x)', [('discgen', 'Two questions'), ('goal', 'Learn, then sample'), ('fitsim', 'Fit and sample')]),
    ('p-teal', 'Fitting', 'bell', 'fit it', [('mle', 'Maximum likelihood'), ('kl', 'KL divergence'), ('klsim', 'Cover or seek')]),
    ('p-purple', 'Images', 'image', 'go big', [('hard', 'Why images are hard'), ('latent', 'Noise in, data out'), ('latentmap', 'A latent space')]),
    ('p-orange', 'Families', 'podium', 'compare', [('families', 'Five families'), ('familiesfig', 'Three, drawn'), ('trilemma', 'Pick two of three'), ('timeline', 'A decade'), ('practice', 'Practice')]),])
S('ch12/06-evaluating-generative', [
    ('p-slate', 'Why it is hard', 'checklist', 'start here', [('why', 'No single answer')]),
    ('p-blue', 'Scores', 'bars', 'measure', [('likelihood', 'Likelihood'), ('is', 'Inception Score'), ('fid', 'FID'), ('fidsim', 'Two Gaussians')]),
    ('p-teal', 'Coverage', 'clusters', 'separate', [('pr', 'Precision and recall'), ('prpred', 'Drop two clusters'), ('prsim', 'Try it')]),
    ('p-purple', 'Beyond pixels', 'eye', 'judge', [('clip', 'CLIP score'), ('human', 'Human votes'), ('memo', 'Copies?')]),
    ('p-orange', 'Using it well', 'shield', 'deploy', [('society', 'Fakes and provenance'), ('compare', 'Families compared'), ('practice', 'Practice')]),])
S('ch12/04-diffusion', [
  ('p-slate','The idea','image','start here',[('idea','Destroy, then undo')]),
  ('p-orange','Forward','cosine','add noise',[('forward','Add a little noise'),('jump','Jump to any step'),('schedsim','Noise schedules')]),
  ('p-blue','Reverse','net','learn to undo',[('reverse','Small steps back'),('loss','Predict the noise'),('algos','Train and sample'),('diffsim','Noise in, data out')]),
  ('p-teal','Scores','contour','go uphill',[('score','The score'),('langsim','Langevin sampling'),('dsm','Denoising = score'),('sde','SDE and ODE')]),
  ('p-purple','In practice','gear','go fast',[('fewsteps','Fewer steps'),('unet','The U-Net'),('compare','Against GANs, VAEs'),('practice','Practice')])])
S('ch12/02-autoencoders-vae', [
    ('p-slate', 'Autoencoders', 'icon:vae', 'start here', [('ae', 'Squeeze, then rebuild')]),
    ('p-teal', 'What they do', 'icon:pca', 'beyond copying', [('pca', 'A linear one is PCA'), ('dae', 'Denoising'), ('uses', 'What they are for')]),
    ('p-orange', 'Sampling', 'dice', 'make new ones', [('latentsim', 'Explore the codes'), ('holes', 'Holes in the space'), ('aevae', 'From point to cloud'), ('interp', 'Latent walks')]),
    ('p-purple', 'The ELBO', 'bell', 'the math', [('model', 'Three distributions'), ('elbo', 'Deriving the ELBO'), ('elbogap', 'How tight it is'), ('klform', 'KL in closed form')]),
    ('p-green', 'Train and use', 'icon:bp', 'make it work', [('reparam', 'Reparameterization'), ('arch', 'The whole VAE'), ('betasim', 'Sharp or full'), ('variants', 'The VAE family'), ('practice', 'Practice')]),])
S('ch12/05-text-to-image', [
 ('p-slate','Conditioning','icon:gen','start here',[('cond','One more input')]),
 ('p-blue','Guidance','icon:diff','steer',[('clsguide','Classifier guidance'),('cfg','Classifier-free'),('cfgsim','Guidance scale'),('tradeoff','Quality vs. variety')]),
 ('p-green','Latents','image','shrink',[('pixels','Why not pixels'),('ldm','The architecture'),('clip','CLIP'),('pipeline','Prompt to picture')]),
 ('p-rose','Editing','icon:map','control',[('img2img','Image-to-image'),('control','Inpaint, ControlNet')]),
 ('p-purple','Faster','icon:tf','today',[('dit','Transformer denoisers'),('flow','Flow matching'),('fast','Fewer steps'),('tools','Tools'), ('practice', 'Practice')]),])
S('ch12/03-gans', [
    ('p-slate', 'The game', 'icon:gen', 'start here', [('game', 'Forger and detective'), ('pipeline', 'Two networks')]),
    ('p-blue', 'The math', 'bell', 'the objective', [('minimax', 'Minimax objective'), ('dstarfig', 'Best discriminator'), ('js', 'What it minimizes')]),
    ('p-orange', 'Training', 'gear', 'take turns', [('loop', 'Take turns'), ('nonsat', 'Non-saturating loss'), ('gansim', 'A 1-D GAN')]),
    ('p-rose', 'Failures', 'dice', 'what breaks', [('failures', 'Why it is hard'), ('ringsim', 'Mode collapse'), ('wgan', 'Wasserstein GAN')]),
    ('p-purple', 'Variants', 'image', 'in practice', [('dcgan', 'DCGAN'), ('cgan', 'Conditional GANs'), ('stylegan', 'StyleGAN'), ('practice', 'Practice')]),])
# ------------------------------------------------------------------ Chapter 13
S('ch13/01-vit-clip', [
    ('p-slate', 'Multimodal', 'icon:multi', 'start here', [('modal', 'Many modalities')]),
    ('p-blue', 'Tokens', 'icon:token', 'one format', [('tokens', 'Everything is tokens'), ('embed', 'Cosine similarity')]),
    ('p-teal', 'ViT', 'image', 'see', [('patches', 'Patches as tokens'), ('patchsim', 'Patchify'), ('vit', 'The ViT pipeline'), ('data', 'Data or built-in bias')]),
    ('p-purple', 'CLIP', 'icon:emb', 'pair up', [('clip', 'Two encoders'), ('loss', 'Contrastive loss'), ('clipsim', 'Temperature'), ('siglip', 'SigLIP')]),
    ('p-orange', 'Use it', 'magnifier', 'apply', [('zeroshot', 'Zero-shot'), ('search', 'Search by text'), ('uses', 'What it powers'), ('limits', 'Limitations'), ('practice', 'Practice')]),])
S('ch13/02-vlm-audio', [
    ('p-slate', 'See and hear', 'icon:multi', 'start here', [('bridge', 'Four bridges')]),
    ('p-blue', 'Vision', 'eye', 'connect', [('llava', 'LLaVA up close'), ('train', 'Two stages'), ('tokens', 'Image tokens'), ('tokensim', 'Token budget')]),
    ('p-teal', 'Limits', 'warning', 'check it', [('good', 'What VLMs do well'), ('fail', 'Where they fail')]),
    ('p-gold', 'Sound', 'wave', 'listen', [('sound', 'Waveform to image'), ('specsim', 'Short or long window'), ('mel', 'The Mel scale'), ('whisper', 'Whisper')]),
    ('p-purple', 'Generate', 'chat', 'speak', [('codec', 'Audio tokens'), ('video', 'Video'), ('voice', 'Voice agents'), ('latency', 'Latency budget'), ('practice', 'Practice')]),])
S('ch13/03-vector-search', [
    ('p-slate', 'Embeddings', 'icon:emb', 'start here', [('meaning', 'Meaning as position')]),
    ('p-blue', 'Similarity', 'cosine', 'compare', [('pipeline', 'Search in three steps'), ('measures', 'Three measures'), ('example', 'Three winners'), ('mapsim', 'Cosine or distance?')]),
    ('p-teal', 'Embed text', 'text', 'train', [('models', 'Words to sentences'), ('contrastive', 'Contrastive training')]),
    ('p-orange', 'Fast search', 'graph', 'speed up', [('flat', 'Exact k-NN'), ('ivf', 'IVF cells'), ('hnsw', 'HNSW layers'), ('pq', 'Compress with PQ')]),
    ('p-purple', 'Choose a tool', 'checklist', 'choose', [('indexes', 'Four indexes'), ('db', 'Index or database'), ('tools', 'Tools'), ('practice', 'Practice')]),])
S('ch13/04-rag', [
    ('p-slate', 'Why retrieve', 'icon:hall', 'start here', [('why', 'Limits of a model')]),
    ('p-blue', 'The idea', 'icon:rag', 'look it up', [('idea', 'Look it up, answer'), ('compare', 'RAG or fine-tune?'), ('pipeline', 'The pipeline'), ('steps', 'Follow one question')]),
    ('p-teal', 'Indexing', 'icon:data', 'prepare', [('chunking', 'Five ways to cut'), ('chunksim', 'Size and overlap'), ('metadata', 'Metadata'), ('hier', 'Small to big')]),
    ('p-gold', 'Retrieval', 'icon:emb', 'search', [('sparse', 'Keywords or meaning'), ('hybrid', 'Hybrid search'), ('rerank', 'Before and after'), ('graph', 'Graph RAG')]),
    ('p-rose', 'Agents, tests', 'icon:eval', 'check it', [('agentic', 'Agentic RAG'), ('evalret', 'Scoring retrieval'), ('failures', 'Answers, failures'), ('practice', 'Practice')]),])
S('ch13/05-tools-mcp', [
    ('p-slate', 'Tool calls', 'icon:tool', 'start here', [('recap', 'Augmented model'), ('def', 'A tool definition'), ('round', 'The round trip')]),
    ('p-blue', 'Good calls', 'code', 'calls', [('parallel', 'Parallel, chained'), ('learned', 'How models learned'), ('design', 'Good tool design')]),
    ('p-teal', 'MCP', 'icon:api', 'share tools', [('nxm', 'N x M or N + M'), ('mcp', 'Host, client, server'), ('session', 'One MCP exchange')]),
    ('p-purple', 'A2A', 'icon:multiag', 'peers', [('a2a', 'MCP and A2A'), ('protocols', 'Compare protocols')]),
    ('p-gold', 'Skills', 'book', 'know-how', [('three', 'Three ways to extend'), ('skill', 'Inside a skill'), ('safety', 'Guardrails'), ('practice', 'Practice')]),])
S('ch13/06-agent-patterns', [
    ('p-slate', 'Who decides', 'split', 'start here', [('wfagent', 'Workflows or agents')]),
    ('p-blue', 'Patterns', 'icon:flow', 'fixed paths', [('patterns', 'Five patterns'), ('flowsim', 'Watch a request'), ('anatomy', 'Anatomy of an agent')]),
    ('p-teal', 'Reasoning', 'tree', 'think first', [('reasoning', 'One jump to search'), ('selfcons', 'When a vote helps'), ('votesim', 'Voting simulation'), ('tot', 'Tree of thoughts')]),
    ('p-purple', 'Agent loops', 'loop', 'act and check', [('react', 'ReAct trace'), ('plan', 'Plan, then replan'), ('reflect', 'Self-correction'), ('stop', 'Stop conditions')]),
    ('p-gold', 'Memory', 'icon:ctx', 'remember', [('memory', 'Kinds of memory'), ('memsim', 'A full window'), ('recall', 'Which to recall'), ('choose', 'Choosing a design'), ('practice', 'Practice')]),])
S('ch13/07-multi-agent', [
    ('p-slate', 'Why a team', 'icon:agent', 'start here', [('why', 'Breadth and cost')]),
    ('p-blue', 'Teams', 'people', 'organize', [('shapes', 'Four shapes'), ('research', 'A research team'), ('team', 'How many subagents'), ('frameworks', 'Frameworks')]),
    ('p-teal', 'Running them', 'chip', 'run them', [('computer', 'A computer of its own'), ('triggers', 'On call or always on')]),
    ('p-gold', 'Evaluation', 'checklist', 'grade them', [('grade', 'Outcome to safety'), ('once', 'Once is not enough'), ('reliab', 'pass@k and pass^k'), ('bench', 'Benchmarks')]),
    ('p-rose', 'Safety', 'icon:sec', 'stay safe', [('threats', 'The threat map'), ('inject', 'Lethal trifecta'), ('layers', 'Defenses in layers'), ('chapter', 'The chapter'), ('practice', 'Practice')]),])

# ------------------------------------------------------------------ Chapter 11
S('ch11/01-tokens-embeddings', [
    ('p-blue', 'Tokens', 'text', 'start here', [('next', 'Next-token machine'), ('pipe', 'Text to prediction'), ('why', 'Pieces of words'), ('bpe', 'Byte-pair encoding'), ('bpesim', 'Merge by merge')]),
    ('p-teal', 'In practice', 'code', 'use them', [('example', 'Count by hand'), ('tools', 'Real tokenizers'), ('see', 'Tokenizer pages'), ('special', 'Special tokens'), ('quirks', 'Why tokens matter')]),
    ('p-gold', 'Embeddings', 'vectors', 'make vectors', [('onehot', 'IDs to vectors'), ('emb', 'Embedding matrix'), ('lookup', 'A lookup'), ('size', 'Table size'), ('learned', 'Learned, not set')]),
    ('p-purple', 'Meaning', 'cosine', 'compare them', [('cosine', 'The cosine'), ('embsim', 'A map of words'), ('analogy', 'Directions'), ('context', 'The limit'), ('practice', 'Practice')]),])
S('ch11/02-self-attention', [
    ('p-slate', 'Why attention', 'seq', 'start here', [('ngram', 'n-gram window'), ('rnn', 'One memory vector'), ('seq', 'Steps or all at once'), ('insight', 'Look at everything')]),
    ('p-blue', 'Q, K, V', 'vectors', 'set it up', [('avg', 'A weighted average'), ('qkv', 'Three roles'), ('proj', 'Projections'), ('scores', 'Scores QKᵀ')]),
    ('p-gold', 'Weights', 'bars', 'compute', [('scale', 'Divide by √dₖ'), ('scalesim', 'See the scaling'), ('softmax', 'Softmax rows'), ('output', 'Mix the values'), ('example', 'By hand')]),
    ('p-purple', 'The layer', 'grid', 'use it', [('formula', 'One line'), ('attnsim', 'Row by row'), ('perm', 'Blind to order'), ('cost', 'T² scores'), ('compare', 'Versus recurrence'), ('practice', 'Practice')]),])
S('ch11/03-multi-head-attention', [
    ('p-slate', 'Why heads', 'seq', 'start here', [('need', 'Several questions'), ('blur', 'One head blends'), ('rel', 'Kinds of relations')]),
    ('p-blue', 'The layer', 'grid', 'build it', [('idea', 'Heads side by side'), ('split', 'Split d into h'), ('concat', 'Concat and W_O'), ('formula', 'Two lines'), ('example', 'By hand')]),
    ('p-gold', 'What heads do', 'vectors', 'look inside', [('pred', 'Which heads change?'), ('mhasim', 'Three heads'), ('real', 'Trained heads'), ('induction', 'Induction heads')]),
    ('p-purple', 'Cost', 'bars', 'scale it', [('params', 'Same parameters'), ('splitsim', 'More heads'), ('models', 'Real models'), ('kv', 'Shared keys, values'), ('kvcost', 'What sharing saves'), ('practice', 'Practice')]),])
S('ch11/04-positional-encoding', [
    ('p-slate', 'Why position', 'text', 'start here', [('order', 'Order is ignored'), ('add', 'Add a vector'), ('tries', 'Ideas that fail'), ('binary', 'Binary counter')]),
    ('p-blue', 'Sinusoids', 'wave', 'build it', [('sinus', 'Sines and cosines'), ('waves', 'Fast and slow'), ('pesim', 'Patterns'), ('example', 'By hand')]),
    ('p-gold', 'Why it works', 'clock', 'distance', [('pred', 'Near or far on?'), ('dot', 'Only distance'), ('rotate', 'Shift = rotation'), ('clocks', 'Clocks')]),
    ('p-purple', 'Other schemes', 'bars', 'compare', [('learned', 'Learned table'), ('alibi', 'ALiBi'), ('rope', 'Rotary (RoPE)'), ('models', 'Who uses what'), ('longer', 'Longer inputs'), ('practice', 'Practice')]),])
S('ch11/05-transformer-block', [
    ('p-slate', 'The block', 'layers', 'start here', [('two', 'Two jobs'), ('paper', 'Add & Norm'), ('blocksim', 'Step by step'), ('stream', 'Residual stream'), ('whole', 'Two lines')]),
    ('p-teal', 'Feed-forward', 'net', 'each token', [('ffn', 'Expand, contract'), ('ffnex', 'By hand'), ('mem', 'Keys and values'), ('acts', 'GELU and Swish'), ('glu', 'SwiGLU')]),
    ('p-gold', 'Norms', 'residual', 'keep it stable', [('ln', 'Per token'), ('lnex', 'Normalize by hand'), ('rms', 'RMSNorm'), ('prepost', 'Pre or post'), ('depthsim', 'Deep stacks')]),
    ('p-purple', 'Size', 'bars', 'count it', [('stack', 'Real models'), ('count', '12d² per block'), ('gpt2ex', 'Count GPT-2'), ('paramsim', 'Any model'), ('viz', 'See a model'), ('practice', 'Practice')]),])

S('ch11/06-encoder-decoder', [
    ('p-slate', 'Families', 'split', 'start here', [('three', 'Three shapes'), ('bert', 'Fill in the blank'), ('encuse', 'Encoders at work')]),
    ('p-blue', 'Decoders', 'lock', 'only the past', [('mask', 'Causal mask'), ('maskmath', 'Mask in the formula'), ('maskex', 'Mask by hand'), ('masksim', 'Change one word'), ('parallel', 'Train all at once')]),
    ('p-purple', 'Both stacks', 'arrows', 'translate', [('cross', 'Cross-attention'), ('crossmath', 'Shapes'), ('decblock', 'Three sublayers'), ('gen', 'Translate a phrase'), ('countex', 'Count the 2017 model')]),
    ('p-gold', 'Which won', 'timeline', 'since 2018', [('bleu', '2017 results'), ('t5', 'Everything as text'), ('timeline', 'Family tree'), ('why', 'Why decoders won'), ('thennow', '2017 and 2024'), ('practice', 'Practice')]),])

S('ch11/07-pretraining', [
    ('p-slate', 'Objective', 'text', 'one task', [('free', 'Labels for free'), ('chain', 'The chain rule'), ('lmhead', 'To probabilities'), ('loss', 'Loss is surprise')]),
    ('p-blue', 'The loss', 'ucurve', 'read it', [('surp', 'Token by token'), ('lossex', 'Loss by hand'), ('ppl', 'Perplexity'), ('train', 'Train a tiny model')]),
    ('p-teal', 'Data, compute', 'book', 'trillions', [('data', 'What the text is'), ('clean', 'Cleaning the web'), ('tokens', 'How much text'), ('compute', 'C = 6ND'), ('moe', 'Mixture of experts')]),
    ('p-gold', 'Scale', 'decay', 'how big', [('laws', 'Scaling laws'), ('scalesim', 'Spend a budget'), ('chin', 'Chinchilla'), ('over', 'Past the optimum'), ('base', 'A base model'), ('practice', 'Practice')]),])
S('ch11/08-fine-tuning', [
    ('p-slate', 'Post-training', 'pipeline', 'start here', [('pipe', 'Base to assistant'), ('spectrum', 'How much to change'), ('sft', 'Fine-tune on chats'), ('lima', '1,000 examples'), ('forget', 'Forgetting')]),
    ('p-teal', 'Cheaper', 'layers', 'fewer weights', [('memex', 'The memory bill'), ('lora', 'LoRA'), ('flow', 'Where updates go'), ('lorasim', 'Fit a low rank'), ('qlora', 'The LoRA family')]),
    ('p-purple', 'Preferences', 'balance', 'align it', [('align', 'What to align'), ('rm', 'Reward model'), ('rlhf', 'RLHF with PPO'), ('beta', 'The KL penalty'), ('hack', 'Reward hacking')]),
    ('p-gold', 'Newer ways', 'spark', 'and when', [('dpo', 'DPO'), ('rlaif', 'AI feedback'), ('ts', 'Distillation'), ('kinds', 'Three kinds of data'), ('when', 'Which tool when'), ('practice', 'Practice')]),
])
S('ch11/09-decoding', [
    ('p-slate', 'Search', 'tree', 'likely text', [('loop', 'The decoding loop'), ('greedy', 'Greedy decoding'), ('beam', 'Beam search'), ('beamsim', 'Watch the beam'), ('dull', 'Likely is dull')]),
    ('p-teal', 'Sampling', 'dice', 'add chance', [('sample', 'Sampling'), ('temp', 'Temperature'), ('tempsim', 'Softmax with T'), ('topk', 'Top-k'), ('topp', 'Top-p (nucleus)')]),
    ('p-purple', 'Control', 'funnel', 'shape it', [('minp', 'Min-p'), ('filtersim', 'Cut the tail'), ('penalty', 'Penalties'), ('write', 'Write with a model'), ('mask', 'Constrained output')]),
    ('p-gold', 'In practice', 'gear', 'use it', [('stop', 'When to stop'), ('spec', 'Faster decoding'), ('dials', 'Three dials'), ('practice', 'Settings by task'), ('seven', 'Seven settings'), ('selfcheck', 'Practice')]),
])
S('ch11/10-efficient-inference', [
    ('p-slate', 'Cost', 'clock', 'measure', [('phases', 'Prefill and decode'), ('bound', 'Memory-bound'), ('boundex', 'A speed limit'), ('weigh', 'What a model weighs'), ('fit', 'Will it fit?')]),
    ('p-orange', 'KV cache', 'layers', 'remember', [('kvanim', 'What it saves'), ('kvsize', 'Its size'), ('kvex', 'Llama 3 8B'), ('gqa', 'Grouped-query'), ('paged', 'Paged blocks')]),
    ('p-blue', 'Quantization', 'bars', 'fewer bits', [('quant', 'Quantization'), ('quantex', 'Eight weights'), ('quantsim', 'Outliers, groups'), ('formats', 'In practice'), ('quality', 'Enough bits?')]),
    ('p-teal', 'Scale up', 'chip', 'go big', [('flash', 'FlashAttention'), ('long', 'Long context'), ('moe', 'Experts'), ('batch', 'Batching'), ('chart', 'Which lever?'), ('practice', 'Practice')]),])
S('ch11/11-reasoning-models', [
    ('p-slate', 'Why think', 'spark', 'more passes', [('think', 'Think first'), ('passes', 'One more pass'), ('timeline', 'Prompt to training'), ('star', 'STaR'), ('prm', 'Grade each step')]),
    ('p-orange', 'Train with RL', 'loop', 'reward', [('rlvr', 'Checkable rewards'), ('grpo', 'GRPO'), ('grpoex', 'Eight answers'), ('grposim', 'Toy simulation'), ('r1zero', 'R1-Zero')]),
    ('p-blue', 'Test time', 'clock', 'spend', [('ttc', 'Two ways'), ('passk', 'pass@k'), ('snell', 'Compute-optimal'), ('force', 'Budget forcing'), ('cost', 'What it costs')]),
    ('p-teal', 'In practice', 'chat', 'use', [('r1', 'The R1 recipe'), ('distill', 'Distillation'), ('api', 'Using them'), ('faithful', 'Faithful?'), ('open', 'Open models'), ('practice', 'Practice')]),])
S('ch11/12-tiny-gpt', [
    ('p-blue', 'The model', 'layers', 'build', [('arch', 'What we build'), ('text', 'The text'), ('shift', 'Inputs, targets'), ('count', 'Parameters'), ('shapes', 'Shape by shape')]),
    ('p-purple', 'Training', 'descent', 'train', [('start', 'First loss'), ('backprop', 'Backprop, Adam'), ('pred', 'Predict: no mask'), ('sim', 'Train it')]),
    ('p-orange', 'Experiments', 'magnifier', 'probe', [('samples', 'What it writes'), ('nomask', 'No mask'), ('story', 'Too little text'), ('look', 'Inside'), ('distill', 'Distill it')]),
    ('p-teal', 'Scale up', 'seq', 'grow', [('scale', 'GPT-2, GPT-3'), ('build', 'Build it yourself'), ('practice', 'Practice')]),])
S('ch11/13-moe-ssm', [('p-slate','Why go beyond','qmark','start here',[('why','Three costs')]),('p-blue','Experts','net','route tokens',[('moe','Many experts'),('gating','Top-k gating'),('params','Total and active')]),('p-gold','Balancing','balance','share the load',[('pred','Predict: collapse'),('router','Route 64 tokens'),('balance','Capacity, balance'),('models','Models you will meet')]),('p-teal','State space','seq','fixed memory',[('ssm','A linear recurrence'),('modes','Convolve or recur'),('select','Selectivity')]),('p-purple','Trade-offs','bars','choose',[('trade','Costs and hybrids'),('practice','Practice')])])
