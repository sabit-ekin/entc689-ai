"""Section 3.3 in the Chapter 1 layout: each teaching slide is a heading, at most one line and one big visual;
the explanation stays in notes-only paragraphs. Figures and their numbers come from fig33.json (run fig33.py
first); the numbers of the c3drift animation come from its own pure logic in js/widgets-ch03d.js (via node).
Idempotent: every unit it touches is written in full, inserted units are replaced when present.
    cd site && python3 ../tools/figures/layout33.py"""
import json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from units import Units, card
F = json.load(open(os.path.join(HERE, 'fig33.json'))); N = F['nums']
U = Units('lectures/ch03/03-pipeline.html')

# numbers of the drift animation, from the widget's own logic
js = ("const L=require('./js/widgets-ch03d.js');const R=L.simulate();"
      "console.log(JSON.stringify({t0:R.t0,base:R.base,rows:R.rows.map(r=>({m:r.m,acc:r.acc,never:r.never,after:r.after,tNew:r.tNew}))}))")
D = json.loads(subprocess.check_output(['node', '-e', js], text=True))
RE = [r for r in D['rows'] if r.get('after') is not None]
pc = lambda v, d=1: f'{v * 100:.{d}f}%'

V = {  # every number the text quotes, formatted from the computations
    'outside': f"{N['bias_outside'] * 100:.0f}%", 'outside_n': str(round(N['bias_outside'] * 180)),
    'never_acc': f"{N['rare_never_acc'] * 100:.1f}%",
    'out_val': f"{N['clean_raw'][5]:.1f}", 'med': f"{N['clean_med']:.1f}", 'mad': f"{N['clean_mad']:.1f}", 'mad5': f"{5 * N['clean_mad']:.1f}",
    'fill': f"{N['clean_fill']:.2f}", 'mu': f"{N['clean_mu']:.2f}", 'sd': f"{N['clean_sd']:.2f}",
    'level': f"{N['rec_level']:.2f}", 'peak': f"{N['rec_peak']:.2f}", 'freq': f"{N['rec_freq']:.0f}", 'day': N['rec_day'],
    'vec': ', '.join(str(v) for v in N['rec_vec']), 'd': str(len(N['rec_vec'])),
    'base': f"{N['base'] * 100:.1f}%", 'acc_test': f"{N['acc_test'] * 100:.1f}%", 'gain': f"{N['cell_gain'] * 100:.0f}",
    'fail_pct': f"{N['fail_rate'] * 100:.0f}%",
    'gd_L0': f"{N['gd_L0']:.3f}", 'gd_L10': f"{N['gd_L10']:.3f}", 'gd_Lend': f"{N['gd_Lend']:.3f}", 'gd_steps': str(N['gd_steps']), 'gd_eta': f"{N['gd_eta']:g}",
    'gd_test': f"{N['gd_test_acc']:.3f}",
    'b_eta': f"{N['bowl_eta']:g}", 'b_w0': f"{N['bowl_w0']:g}", 'b_L0': f"{N['bowl_L'][0]:.3f}", 'b_k': str(N['bowl_steps']),
    'b_seq': ', '.join(f'{w:.2f}' for w in N['bowl_its'][1:4]), 'b_wend': f"{N['bowl_its'][-1]:.2f}", 'b_Lend': f"{N['bowl_L'][-1]:.3f}",
    'b_wstar': f"{N['bowl_wstar']:.2f}", 'b_Lstar': f"{N['bowl_Lstar']:.3f}",
    'nc_tr': f"{N['gaps'][0][1] * 100:.1f}%", 'nc_te': f"{N['gaps'][0][2] * 100:.1f}%", 'nc_gap': f"{N['gaps'][0][3] * 100:.1f}",
    'nn_tr': f"{N['gaps'][1][1] * 100:.1f}%", 'nn_te': f"{N['gaps'][1][2] * 100:.1f}%", 'nn_gap': f"{N['gaps'][1][3] * 100:.1f}",
    'acc3': f"{N['acc_test']:.3f}", 'drift3': f"{N['acc_drift']:.3f}", 'base3': f"{N['base']:.3f}",
    'tp': str(N['tp']), 'flag': str(N['tp'] + N['fp']), 'nfail': str(N['n_fail_test']),
    'prec': f"{N['precision']:.3f}", 'rec': f"{N['recall']:.3f}",
    'mt': f"{N['shift_mean_train']:.1f}", 'ml': f"{N['shift_mean_live']:.1f}",
    'd_start': pc(D['rows'][0]['acc']), 'd_r1m': str(RE[0]['m']), 'd_r1a': pc(RE[0]['acc']), 'd_r1b': pc(RE[0]['after']),
    'd_r2m': str(RE[1]['m']), 'd_r2a': pc(RE[1]['acc']), 'd_r2b': pc(RE[1]['after']),
    'd_never': pc(D['rows'][-1]['never']), 'd_base': pc(D['base']), 'd_t0': f"{D['t0']:.1f}",
    'd_seq': ', '.join(pc(r['acc']) for r in D['rows'][1:RE[0]['m'] + 1]),
}
def T(s):
    for k, v in F.items():
        if k != 'nums': s = s.replace('@' + k.upper() + '@', v)
    for k, v in V.items(): s = s.replace('@' + k + '@', v)
    left = re.findall(r'@[A-Za-z0-9_]+@', s)
    assert not left, left
    return s
def put(uid, anchor, html):
    """replace the unit if present, else insert it after `anchor`"""
    html = T(html)
    if U.has(uid): U.replace(uid, html)
    else: U.after(anchor, html)

# ---- meta: symbols used by the new units (idempotent) ----
PLIVE = '"plive": "p_live(x, y): the distribution of examples the model meets after deployment."'
NEW_SYMS = ('"eta": "η (eta): the learning rate, the size of each gradient-descent step.",\n'
            '    "gradL": "∇L(θ): the gradient of the loss, the direction in which the loss grows fastest. Training steps against it.",\n'
            '    "mu": "μ (mu): the mean of a feature, computed on the training rows.",\n'
            '    "sigma": "σ (sigma): the standard deviation of a feature, computed on the training rows.",\n'
            '    "D": "D: the dataset, n examples (x_i, y_i), each an input with its correct output.",\n'
            '    "yhat": "ŷ (y hat): the model\'s prediction for an example; y is the true value."')
if '"eta":' not in U.s:
    assert U.s.count(PLIVE) == 1
    U.s = U.s.replace(PLIVE, PLIVE + ',\n    ' + NEW_SYMS)

# ---- units ----
put('c03-s03-process', None, r'''<section class="unit" data-id="c03-s03-process" data-title="A process, not an algorithm">
  <h3 class="sub">A process, not an algorithm</h3>
  <figure>
    @RING@
    <figcaption><b>Figure.</b> The eight stages of a machine learning project, with the running example in the middle. The dashed arrow closes the loop: a deployed model brings new data and new questions.</figcaption>
  </figure>
  <p class="notes-only"><b>Running example.</b> A plant wants a warning before a pump fails.</p>
  <p class="notes-only">Between that sentence and a working warning system lie eight stages. Together they are the <dfn>pipeline</dfn>. Fitting the model is one of the eight. The stages form a loop: what you learn late sends you back to an earlier stage.</p>
  <p class="notes-only">Courses, this one included, spend most of their time on models and training, because that is where the mathematics is. Projects spend most of their time elsewhere: deciding what exactly to predict, getting data that represent the real situation, cleaning them, and checking that the result still holds after the model has been in use for a while. A weak model on good data with an honest evaluation is useful. A strong model on the wrong data, or with a flawed evaluation, is worse than useless, because it looks useful.</p>
  <p class="notes-only">The pump example runs through the whole section: sensors on each pump record bearing temperature and vibration, the maintenance log records failures, and the plant wants to know which pumps are likely to fail within 30 days.</p>
  <div class="speaker">Ask how they would start on the pump problem. Most answers begin with a model. Come back to this at the end.</div>
</section>''')

formulate_cards = ''.join([
    card('p-slate', 'clock', 'One example', 'One pump on one day.'),
    card('p-blue', 'wave', r'Input \(\class{sym-x}{x}\)', "That day's bearing temperature and vibration."),
    card('p-orange', 'warn', r'Output \(\class{sym-y}{y}\)', '1 if the pump fails within the next 30 days, otherwise 0.'),
    card('p-gold', 'bars', '<dfn>Metric</dfn>', 'The number that decides whether the model is good enough.')])
put('c03-s03-formulate', None, r'''<section class="unit" data-id="c03-s03-formulate" data-title="Formulate the problem">
  <h3 class="sub">Stage 1: formulate the problem</h3>
  <p class="f">"Warn before a pump fails" is a wish. A learning task needs four decisions:</p>
  <div class="ccards">''' + formulate_cards + r'''</div>
  <p class="f">Together they define the function to learn, \(\class{sym-f}{f}: \class{sym-x}{x} \mapsto \class{sym-y}{y}\), and how to judge it.</p>
  <p class="notes-only">Each decision could have gone another way. The output could be the number of days until failure (regression instead of classification). The window could be 7 days, which is easier to predict and leaves less time to act. The input could include the pump's age and type. None of these choices is a matter of mathematics. They follow from how the prediction will be used: who gets the warning, what they do with it, and what a false alarm and a missed failure each cost.</p>
  <div class="box pit notes-only"><b>Common pitfall</b><p>Predicting what is easy to measure instead of what the decision needs. A model that predicts tomorrow's vibration level very accurately does not tell the maintenance crew which pump to open. A poor formulation cannot be repaired by good data or a good model later.</p></div>
  <p class="notes-only">The choice of metric deserves the same care. Accuracy, the fraction of correct predictions, treats all mistakes alike. Here a missed failure may cost a day of production and a false alarm an hour of inspection, so the plant cares more about the share of real failures that are caught. Section 4.4 covers metrics for classifiers.</p>
  <div class="speaker">Have the class propose a different y for the same goal and say what it changes downstream.</div>
</section>''')

put('c03-s03-data', None, r'''<section class="unit" data-id="c03-s03-data" data-title="Collect data">
  <h3 class="sub">Stage 2: collect data</h3>
  <p class="f slides-only">Collect examples \(\class{sym-D}{D} = \{(\class{sym-x}{x}_i, \class{sym-y}{y}_i)\}_{i=1}^{n}\) that look like the cases the model will meet.</p>
  <figure class="f">
    @BIAS@
    <figcaption><b>Figure.</b> Sampling bias. The training data come from one pump type and fill a small region (dashed box). The pumps in use are of three types, and @outside@ of them lie outside the range of the training data.</figcaption>
  </figure>
  <p class="notes-only"><b>Collect</b> examples \(\class{sym-D}{D} = \{(\class{sym-x}{x}_i, \class{sym-y}{y}_i)\}_{i=1}^{n}\), \(n\) inputs with their correct outputs, that look like the cases the model will meet: all pump types, all seasons, failures included. The sources are sensors, logs, databases and sometimes people who label examples by hand.</p>
  <p class="notes-only">The most dangerous data problem is <dfn>sampling bias</dfn>: the collected examples differ in a systematic way from the cases the model will face. If all recorded failures come from one old pump type, the model learns to recognize that type, not failure. If the data were collected in winter, nothing is known about summer. More data of the same biased kind does not help.</p>
  <p class="notes-only">The figure shows the situation with simulated readings: 120 training pumps, all of one type, and 180 pumps in use, 60 of each of three types. @outside_n@ of the 180 pumps in use (@outside@) have a temperature or a vibration level outside the range seen in training. For those pumps the model has to extrapolate, and nothing in the training data says whether it does so well. A test set drawn from the same biased collection would not reveal the problem either, because it has the same blind spot.</p>
  <div class="speaker">Tell a data story of your own here. Everyone who has done a project has one.</div>
</section>''')

put('c03-s03-rare', 'c03-s03-data', r'''<section class="unit" data-id="c03-s03-rare" data-title="Rare cases">
  <h3 class="sub">Rare cases</h3>
  <p class="f slides-only">A large table can say very little about the case that matters.</p>
  <figure class="f">
    @RARE@
    <figcaption><b>Figure.</b> 1,000 pumps, 12 failures. A rule that always says "no failure" is @never_acc@ accurate and finds none of them.</figcaption>
  </figure>
  <p class="notes-only">Rare cases are the other risk: with 1,000 pumps and 12 failures, the dataset says very little about failures, however large it looks.</p>
  <p class="notes-only">Everything the data can teach about failure is in the 12 marked squares. The other 988 pumps teach what a healthy pump looks like, which is useful but not the question. The imbalance also makes accuracy misleading: a model that never predicts a failure is right on @never_acc@ of the pumps. Stage 5 comes back to this with the baseline, and section 4.4 gives the metrics that see through it.</p>
  <div class="speaker">Ask how many failures they would want before trusting a failure model. There is no fixed number, but 12 is not it.</div>
</section>''')

put('c03-s03-clean', 'c03-s03-rare', r'''<section class="unit" data-id="c03-s03-clean" data-title="Clean and preprocess">
  <h3 class="sub">Stage 3: clean and preprocess</h3>
  <p class="f slides-only">Fill the gaps, deal with outliers, then put each feature on a common scale: \(x' = (x - \class{sym-mu}{\mu})/\class{sym-sigma}{\sigma}\).</p>
  <figure class="f">
    @CLEAN@
    <figcaption><b>Figure.</b> Eight readings of one temperature sensor. The missing reading and the outlier are replaced by the median of the other six, @fill@; then every value is standardized.</figcaption>
  </figure>
  <p class="notes-only"><b>Clean:</b> fix units and typing errors, remove duplicates, decide what to do about missing readings and outliers.</p>
  <p class="notes-only"><b>Split</b> into training and test sets before computing anything from the data.</p>
  <p class="notes-only">In the figure one reading is missing and one reads @out_val@, ten times the others. The rule used here calls a reading an outlier when it lies more than five median absolute deviations from the median: the median is @med@, the median absolute deviation @mad@, so anything farther than @mad5@ from @med@ is flagged. Both bad readings are then replaced by the median of the six remaining ones, @fill@. Not every outlier is an error, though: a failing pump can produce truly extreme readings, so look at outliers before you replace them.</p>
  <p class="notes-only">The last column is standardized: subtract the mean \(\class{sym-mu}{\mu} = @mu@\) and divide by the standard deviation \(\class{sym-sigma}{\sigma} = @sd@\). Standardized values have mean 0 and standard deviation 1, so features measured in different units, degrees and millimeters per second, become comparable. In a real project \(\mu\), \(\sigma\) and the fill-in median are computed on the training rows only; the Python cell at the end of this section does exactly that.</p>
  <p class="notes-only">Section 3.4 treats this stage in detail: features and labels, encoding, scaling, missing values, splitting, and the ways information can leak from the test set into training.</p>
  <div class="speaker">Ask what the @out_val@ might be. A misplaced decimal point is likely, but the cleaning rule does not need to know.</div>
</section>''')

put('c03-s03-features', None, r'''<section class="unit" data-id="c03-s03-features" data-title="Engineer features">
  <h3 class="sub">Stage 4: engineer features</h3>
  <p class="f">A model needs numbers that carry the information. <dfn>Feature engineering</dfn> turns raw records into such numbers.</p>
  <figure class="f">
    @FFLOW@
    <figcaption><b>Figure.</b> From sources to insights. Feature engineering sits between the raw data and the model: select useful measurements, create new ones, combine and scale them.</figcaption>
  </figure>
  <p class="notes-only">Deep learning changes this stage without removing it. A neural network fed with raw images or raw signals learns its own internal features (Chapters 6 and 10), which is the main reason for its success on images, audio and text. For tables of measurements, which is what most engineering data look like, hand-built features remain the first thing to try.</p>
  <div class="speaker">Point at the three sources on the left: none of them is a feature yet. The next slide shows what one record turns into.</div>
</section>''')

put('c03-s03-record', 'c03-s03-features', r'''<section class="unit" data-id="c03-s03-record" data-title="From a record to features">
  <h3 class="sub">From a raw record to a feature vector</h3>
  <figure class="f">
    @RECORD@
    <figcaption><b>Figure.</b> Three raw fields of one pump-day become @d@ numbers, the feature vector \(\class{sym-x}{x} = [x_1, \dots, x_d]\). The vibration features are computed from the signal: overall level (root mean square) @level@ mm/s, largest peak @peak@ mm/s, strongest frequency @freq@ Hz.</figcaption>
  </figure>
  <p class="f">A better feature often helps more than a more complex model.</p>
  <p class="notes-only">The raw form of a record is rarely the form in which a model can use it. A time stamp as a single large number hides the fact that 2 a.m. on a Saturday differs from noon on a Tuesday. Ten thousand samples of a vibration signal are ten thousand inputs that mean nothing one by one, while three summary numbers computed from them can separate a healthy bearing from a worn one. Building such features takes knowledge of the application, which is why engineers with domain knowledge are valuable in machine learning projects.</p>
  <p class="notes-only">The figure does this for one record. The time stamp 2026-03-14 02:10 gives the hour (2), the day (@day@) and a weekend flag (1). The vibration signal, simulated here as a 50 Hz shaft vibration plus a weaker 157 Hz component and noise, gives its root-mean-square level @level@, its largest absolute value @peak@ and its strongest frequency @freq@ Hz, read off the spectrum. The pump type "gear" becomes three 0/1 columns, one per type. Leaving out the day name, which is text, the record becomes the vector \([@vec@]\) with \(d = @d@\) entries.</p>
  <div class="speaker">Ask for features from a raw record in their own field: a GPS track, a power-meter reading, a maintenance note.</div>
</section>''')

base = U.get('c03-s03-baseline')
FAM_PAR = '  <p class="notes-only">Model families differ along two lines that matter in practice. Simple models can be read and explained, flexible ones often cannot. Simple models need little data, flexible ones need much more and are easier to overfit (section 3.5). The right choice depends on the amount of data and on whether somebody must be able to say why the model made a prediction.</p>\n'
if FAM_PAR in base: U.replace('c03-s03-baseline', base.replace(FAM_PAR, ''))

put('c03-s03-baseline2', 'c03-s03-baseline', r'''<section class="unit" data-id="c03-s03-baseline2" data-title="A score next to its baseline">
  <h3 class="sub">A score next to its baseline</h3>
  <figure class="f">
    @BASEBARS@
    <figcaption><b>Figure.</b> Test accuracy of each model next to the rule "no pump ever fails". In the question the model adds nothing; on the pump data of the Python cell it adds @gain@ points.</figcaption>
  </figure>
  <p class="notes-only">In the question, 15% of pumps fail, so the trivial rule is right on 85% of them: exactly the score of the new model, which therefore adds nothing yet. On the simulated pump data of the Python cell at the end of this section, @fail_pct@ of the training pumps fail. The baseline scores @base@ on the test rows and the nearest-centroid model @acc_test@: a gain of @gain@ points, which is what that model is worth.</p>
  <div class="speaker">Reveal this after the vote on the previous slide. Point at the left bar of each pair first.</div>
</section>''')

put('c03-s03-models', 'c03-s03-baseline2', r'''<section class="unit" data-id="c03-s03-models" data-title="Model families">
  <h3 class="sub">Choosing a model family</h3>
  <p class="f slides-only">Interpretability against accuracy, simplicity against flexibility.</p>
  <figure class="f">
    @FAMILIES@
    <figcaption><b>Figure.</b> A rough guide to the families of Chapter 4 and to neural networks. The positions are qualitative: they show tendencies, not measurements.</figcaption>
  </figure>
  <p class="notes-only">Model families differ along two lines that matter in practice. Simple models can be read and explained, flexible ones often cannot. Simple models need little data, flexible ones need much more and are easier to overfit (section 3.5). The right choice depends on the amount of data and on whether somebody must be able to say why the model made a prediction.</p>
  <p class="notes-only">A family is a set of functions \(\class{sym-yhat}{\hat y} = \class{sym-f}{f}_{\class{sym-theta}{\theta}}(\class{sym-x}{x})\), one for each setting of the parameters. A linear model has one weight per feature and can be read off directly. A small decision tree is a short list of if-then questions. Nearest neighbors stores the training data and compares. Random forests and boosted trees combine hundreds of trees, and a neural network can have millions of parameters. Chapter 4 treats the first four in turn (sections 4.1 to 4.7), Chapter 6 the last. The map is a starting point, not a ranking: which family is most accurate depends on the data, which is why the baseline comes first and the comparison is done on held-out data.</p>
  <div class="speaker">Ask where a pump-failure model should sit if the maintenance crew must be able to see why it raised an alarm.</div>
</section>''')

put('c03-s03-train', None, r'''<section class="unit" data-id="c03-s03-train" data-title="Train">
  <h3 class="sub">Stage 6: train</h3>
  <div class="eq f">$$ \class{sym-theta}{\theta}^\star = \arg\min_{\theta}\ \frac{1}{n_{\text{train}}} \sum_{i \in \text{train}} \class{sym-ell}{\ell}\bigl(\class{sym-f}{f}_{\theta}(\class{sym-x}{x}_i),\, \class{sym-y}{y}_i\bigr) $$</div>
  <figure class="f">
    @GDLOSS@
    <figcaption><b>Figure.</b> Training is loss minimization on the 450 training pumps. Left: along one weight the loss is a bowl, and gradient descent rolls down it, with big steps where it is steep and small ones near the bottom. Right: with all three parameters \(\class{sym-theta}{\theta}\) moving, the loss falls from @gd_L0@ to @gd_Lend@ in @gd_steps@ steps.</figcaption>
  </figure>
  <p class="notes-only"><b>Train:</b> choose the parameters with the smallest average loss on the training examples.</p>
  <p class="notes-only">Training is the stage this course spends the most time on: the loss functions, the search by gradient descent (section 4.2), and what can go wrong with it. From the pipeline's point of view it is a box that takes training data and returns parameters.</p>
  <p class="notes-only">The search usually works by small steps. Start from some \(\class{sym-theta}{\theta}\), compute the gradient \(\class{sym-gradL}{\nabla L}(\theta)\), the direction in which the loss grows fastest, and step against it: \(\theta \leftarrow \theta - \class{sym-eta}{\eta}\, \nabla L(\theta)\), where the learning rate \(\eta\) sets the step size. The figure runs this on the pump data of the Python cell, with a logistic regression model (section 4.3), cross-entropy loss and \(\eta = @gd_eta@\). The loss starts at @gd_L0@ (the model says 50% for every pump), is down to @gd_L10@ after 10 steps, and reaches @gd_Lend@ after @gd_steps@. The trained model scores @gd_test@ on the test rows. Section 4.2 explains why the gradient points uphill and how to choose \(\eta\).</p>
  <p class="notes-only">The left panel shows the same search in one dimension, where it can be drawn. Hold the bias and the temperature weight at their trained values and vary only the weight on vibration, \(w\): the loss becomes a bowl with its lowest point, @b_Lstar@, at \(w = @b_wstar@\). Gradient descent with \(\eta = @b_eta@\) starts at \(w = @b_w0@\) (loss @b_L0@) and moves to @b_seq@, and after @b_k@ steps it is at @b_wend@ (loss @b_Lend@). The steps shrink by themselves, because the slope \(\nabla L\) shrinks near the bottom: the learning rate stays the same.</p>
  <div class="speaker">One sentence on the equation, one on the curve: training turns this formula into this falling line. The details wait for section 4.2.</div>
</section>''')

put('c03-s03-eval', 'c03-s03-train', r'''<section class="unit" data-id="c03-s03-eval" data-title="Evaluate">
  <h3 class="sub">Stage 7: evaluate</h3>
  <div class="eq f">$$ \text{generalization gap} \;=\; \class{sym-Etest}{E_{\text{test}}} - \class{sym-Etrain}{E_{\text{train}}} $$</div>
  <figure class="f">
    @GAP@
    <figcaption><b>Figure.</b> The pump data split once, and two models scored on both parts. Nearest centroid: gap @nc_gap@ points. 1-nearest neighbor: perfect on its training rows, gap @nn_gap@ points.</figcaption>
  </figure>
  <p class="notes-only"><b>Evaluate:</b> measure the error on test examples the model has never seen, once, and compare with the baseline.</p>
  <p class="notes-only">Evaluation answers the only question that matters to the user: how well will this work on cases it has not seen? The training error cannot answer it, because the parameters were chosen to make exactly that number small. The error on held-out test data can. The difference between the two is the <dfn>generalization gap</dfn>. A small gap with a high error means the model is too weak. A large gap means it has adapted to accidents of its training data. Section 3.5 is about telling these cases apart.</p>
  <p class="notes-only">The figure shows both kinds on the pump data of the Python cell, split into 450 training and 150 test rows. The nearest-centroid model errs on @nc_tr@ of the training rows and @nc_te@ of the test rows, a gap of @nc_gap@ points. The 1-nearest-neighbor model predicts the label of the closest training pump. On a training row the closest pump is that pump itself, so its training error is @nn_tr@; on the test rows it is @nn_te@, a gap of @nn_gap@ points. Its perfect training score says nothing about new pumps.</p>
  <div class="box pit notes-only"><b>Common pitfall</b><p>Evaluating many variants on the test set and reporting the best one. The winner is partly the luckiest, so its test score is too optimistic. Choices between variants belong on a separate validation set (sections 3.4 and 3.5).</p></div>
  <div class="speaker">Keep this slide short: sections 3.4 and 3.5 unpack the gap.</div>
</section>''')

metric_cards = ''.join([
    card('p-purple', 'ruler', 'Mean squared error', r'Regression: the average of \((\class{sym-y}{y} - \class{sym-yhat}{\hat y})^2\). Large misses count most.'),
    card('p-purple', 'ruler', 'Mean absolute error', r'Regression: the average of \(|\class{sym-y}{y} - \class{sym-yhat}{\hat y}|\), in the units of \(y\).'),
    card('p-blue', 'target', 'Accuracy', 'Share of correct predictions. Pump model: @acc3@.'),
    card('p-blue', 'search', 'Precision', 'Of the pumps flagged, the share that fail: @tp@ of @flag@.'),
    card('p-blue', 'eye', 'Recall', 'Of the pumps that fail, the share flagged: @tp@ of @nfail@.')])
put('c03-s03-metrics', 'c03-s03-eval', r'''<section class="unit" data-id="c03-s03-metrics" data-title="Which metric">
  <h3 class="sub">Metrics: which number to report</h3>
  <div class="ccards">''' + metric_cards + r'''</div>
  <p class="f">Choose the number that reflects what each kind of mistake costs.</p>
  <p class="notes-only">For a numeric output (regression) the error of one prediction is \(\class{sym-y}{y} - \class{sym-yhat}{\hat y}\), the true value minus the prediction. The mean squared error averages its square, so one large miss weighs as much as many small ones; the mean absolute error averages its size and is read in the units of \(y\). Section 4.1 uses the first.</p>
  <p class="notes-only">For a class (classification) the three cards give three views of the same predictions. On the 150 test pumps of the Python cell the nearest-centroid model is right on @acc3@ of them. It flags @flag@ pumps, of which @tp@ do fail: precision @tp@/@flag@ = @prec@. Of the @nfail@ pumps that fail it flags @tp@: recall @tp@/@nfail@ = @rec@. For the plant, where a missed failure costs far more than an inspection, recall is the number to watch. Section 4.4 treats these metrics and their tradeoff.</p>
  <div class="speaker">Ask which of the three the maintenance manager cares about, and which the person who has to open a flagged pump cares about.</div>
</section>''')

deploy_cards = ''.join([
    card('p-orange', 'cloud', 'Server', 'Other software calls it through an application programming interface (API).'),
    card('p-orange', 'antenna', 'Edge device', 'A small computer next to the pumps.'),
    card('p-orange', 'gear', 'Embedded', 'Inside the pump controller itself.'),
    card('p-rose', 'bars', 'Watch the error', 'Performance drift, once the true outcomes arrive.'),
    card('p-rose', 'wave', 'Watch the inputs', 'Data drift: do they still look like the training data?')])
put('c03-s03-deploy', None, r'''<section class="unit" data-id="c03-s03-deploy" data-title="Deploy and monitor">
  <h3 class="sub">Stage 8: deploy and monitor</h3>
  <div class="ccards">''' + deploy_cards + r'''</div>
  <p class="f">From then on the world keeps changing, and the model does not.</p>
  <p class="notes-only"><b><dfn>Deployment</dfn>:</b> the model runs where decisions are made, in a server, a phone or a controller.</p>
  <p class="notes-only"><b>Monitor</b> the inputs and, when true outcomes arrive, the error. Retrain when they move.</p>
  <p class="notes-only">Monitoring therefore watches two things. The inputs can be checked immediately: if the average temperature the model sees today is far from the average in its training data, something has changed. The error can be checked only when the truth arrives, here up to 30 days later. A monitored model also produces the data for its next version, which closes the loop in the diagram.</p>
  <div class="speaker">Ask what could change for the pump model over a year. Collect: new pump types, a hot summer, a replaced sensor, a changed maintenance policy.</div>
</section>''')

put('c03-s03-shift', 'c03-s03-deploy', r'''<section class="unit" data-id="c03-s03-shift" data-title="Distribution shift">
  <h3 class="sub">Distribution shift</h3>
  <div class="eq f">$$ \text{distribution shift:}\qquad \class{sym-plive}{p_{\text{live}}}(x, y) \;\neq\; \class{sym-ptrain}{p_{\text{train}}}(x, y) $$</div>
  <figure class="f">
    @SHIFT@
    <figcaption><b>Figure.</b> The 150 test pumps as the old sensor reads them and as a recalibrated sensor that reads 6 °C high reads them. Same pumps, same model: accuracy falls from @acc3@ to @drift3@, barely above the @base3@ baseline.</figcaption>
  </figure>
  <p class="notes-only">A trained model is a summary of its training data. It stays valid as long as new cases come from the same distribution. They rarely do for long: sensors are replaced or recalibrated, pumps age, operating conditions change with the season, users change their behavior. Any such change is a <dfn>distribution shift</dfn>. The model gives no warning. It keeps producing confident predictions, and they are wrong more often. The spam simulation in section 3.1 showed this, and the Python cell at the end of this section does it to the pump model: a recalibrated temperature sensor that reads 6 degrees high costs it 13 points of accuracy.</p>
  <p class="notes-only">The figure shows that case. The histogram of the temperature moves 6 degrees to the right, from a mean of @mt@ °C to @ml@ °C, while nothing about the pumps has changed. A shift in the inputs alone, \(p(x)\), is called data drift; a rise in the error, which follows from it here, is performance drift. Some texts write \(p_{\text{deploy}}\) for the live distribution.</p>
  <div class="speaker">Ask what the maintenance crew would see: more alarms, and more of them false. Nobody would suspect the sensor first.</div>
</section>''')

put('c03-s03-drift', 'c03-s03-shift', r'''<section class="unit" data-id="c03-s03-drift" data-title="A deployed model ages">
  <h3 class="sub">A deployed model ages</h3>
  <div class="bench" data-widget="c3drift" data-title="Animation · A year in the life of a deployed model"></div>
  <p class="notes-only">The animation follows a simplified pump model through its first year. The model is a single threshold on one sensor reading, learned from 1,000 labeled pumps before deployment ("fail if the reading is above @d_t0@ °C"). After deployment the sensor reads 0.75 °C higher every month. The pumps do not change, and neither does the model, but its accuracy on 2,000 live pumps does: @d_start@ at the start, then @d_seq@ by month @d_r1m@.</p>
  <p class="notes-only">Monitoring compares the accuracy with an alert level of 80%. In month @d_r1m@ it drops to @d_r1a@, the model is retrained on 1,000 freshly labeled pumps from that month, and accuracy is back at @d_r1b@. The drift goes on, so in month @d_r2m@ the alarm comes again (@d_r2a@) and a second retrain restores @d_r2b@. The dashed line is the same model never retrained: by month 12 it is right on only @d_never@ of the pumps, worse than the @d_base@ of the rule "no pump ever fails".</p>
  <p class="notes-only">Two simplifications hide real difficulties. The labels needed to measure accuracy arrive only when the 30-day window has passed, so a real monitor reacts late and watches the inputs in the meantime. And retraining needs freshly labeled data, which is the slow and expensive part.</p>
  <div class="speaker">Let it run once. Then ask: when would you have noticed without the accuracy chart? Watching the input distribution would have given the warning months earlier.</div>
</section>''')

truth_cards = ''.join([
    card('p-teal', 'table', 'More data', 'often beats a fancier model.'),
    card('p-teal', 'ruler', 'Better features', 'often beat a deeper network.'),
    card('p-teal', 'filter', 'Clean data', 'often beat a complex algorithm.')])
put('c03-s03-truth', 'c03-s03-drift', r'''<section class="unit" data-id="c03-s03-truth" data-title="The hard truth">
  <h3 class="sub">The hard truth: data matter more than models</h3>
  <div class="ccards">''' + truth_cards + r'''</div>
  <div class="box thm f"><b>Fact · Where the effort goes</b><p>A model can only be as good as its data. Most of the work in a project, and most of its failures, are in the data stages.</p></div>
  <p class="notes-only">Practitioners consistently report that data work takes far more of a project's time than modeling. No exact percentage deserves trust, but the reason is easy to see. Model code is short and reusable: in the Python cell at the end of this section, the model and its training take four lines. Data problems are particular to each project and have to be found by looking: a sensor that reports in Fahrenheit at one site, a failure log that was only kept since 2023, a database export that contains every record twice.</p>
  <p class="notes-only">The three cards are tendencies, not laws. A model that cannot represent the pattern at all will not be rescued by more data, and the deep learning chapters show tasks where a better architecture made the difference. But on a new project, time spent on the data stages usually pays off before time spent on a fancier model.</p>
  <div class="speaker">Ask which stage of this section's pump project they would spend an extra week on. Most answers should be data stages.</div>
</section>''')

fail_cards = ''.join([
    card('p-blue', 'target', 'The wrong question', '<i>Formulate.</i> A good score that nobody can use.'),
    card('p-teal', 'scale', 'Unrepresentative data', '<i>Collect.</i> Works in the lab, fails in the field.'),
    card('p-teal', 'copy', 'Data leakage', '<i>Clean, features.</i> Test results too good to be true.'),
    card('p-gold', 'net', 'Overfitting', '<i>Train.</i> Low training error, high test error.'),
    card('p-orange', 'eye', 'No monitoring', '<i>Deploy.</i> Accuracy decays and nobody notices.')])
put('c03-s03-fail', None, r'''<section class="unit" data-id="c03-s03-fail" data-title="Where pipelines fail">
  <h3 class="sub">Where pipelines fail</h3>
  <div class="ccards">''' + fail_cards + r'''</div>
  <p class="f">When a project fails, the cause is usually in the pipeline and rarely in the learning algorithm.</p>
  <p class="notes-only">The five cards have something in common: in each, the model itself may be perfectly fine. That is why "try a bigger model" is so seldom the right reaction to a disappointing result. The better questions are the ones on the cards. Is this the right target? Do the data look like the real cases? Could the test set have influenced training? Is the model fitting noise? Has the world changed since the data were collected?</p>
  <p class="notes-only">The next two sections take up the middle cards. Section 3.4 is about data: how to represent them, how to split them, and how leakage happens. Section 3.5 is about overfitting and what the training, validation and test errors tell you.</p>
  <div class="speaker">Return to the opening question. How would you start on the pump problem now? The answer should begin with the formulation and the data.</div>
</section>''')

U.save(); print('ok')
