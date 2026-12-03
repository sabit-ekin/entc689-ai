"""Section 4.5 in the Chapter 1 layout. The Supervised ML deck has no cross-validation slides; the pictures come from
the Deep Learning 2 deck (slides 131-137), recreated with the section's own data.
Keeps the section's own units, both simulations, the Python and the exercise. Replaces the hand-drawn figures (k-fold
rows, time-ordered splits) by computed palette figures and adds: three sets and their jobs, the noise of one split as
a picture, four variants, choosing k, what cross-validation chooses, the tuning workflow, grid search as a table,
nested cross-validation as a picture, and the mean, the spread and the one-standard-error rule.
Figures come from fig45.json (run fig45.py first).
Idempotent.    cd site && python3 ../tools/figures/layout45.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig45.json')))
PATH = 'lectures/ch04/05-cross-validation.html'
U = Units(PATH)
P = 'c04-s05-'
keep = {k: U.get(P + k) for k in ['head', 'glance', 'noisy', 'kfold', 'sim', 'variants', 'select', 'selsim', 'nested', 'time', 'report', 'check', 'sum']}
IDEMP = U.has(P + 'holdout')

def fill(s): return re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)
def newfig(unit, key, caption=None):
    """Replace the unit's first <svg class="fig...">...</svg> by @@key@@ (and optionally its caption)."""
    u = re.sub(r'<svg class="fig[^"]*".*?</svg>', '@@' + key + '@@', unit, count=1, flags=re.S)
    if caption: u = re.sub(r'<figcaption>.*?</figcaption>', '<figcaption><b>Figure.</b> ' + caption.replace('\\', '\\\\') + '</figcaption>', u, count=1, flags=re.S)
    return u
def sub1(s, old, new):
    if IDEMP and old not in s: return s          # already applied on an earlier run
    assert old in s, old[:60]
    return s.replace(old, new, 1)

HOLDOUT = r'''<section class="unit" data-id="c04-s05-holdout" data-title="Three sets, three jobs">
  <h3 class="sub">Three sets, three jobs</h3>
  <figure>@@holdout@@
    <figcaption><b>Figure.</b> The holdout recipe: one shuffle splits the labeled data into a training, a validation and a test set, and each has its own job.</figcaption>
  </figure>
  <p class="notes-only">This is the recipe of Section 3.5. The <b>training set</b> is what the optimizer sees: gradient descent (4.2) adjusts the weights to fit it. The <b>validation set</b> is used to make choices that training cannot make for itself, such as the degree of a polynomial, the strength of a penalty or the number of neighbors, and to compare different kinds of model. The <b>test set</b> plays no part in any choice. It is scored once, at the very end, and that score is what you report. A split of 70 % / 15 % / 15 % is a common starting point; with millions of examples the validation and test shares can be much smaller.</p>
  <p class="notes-only">Why not choose with the training error? Because it always favors the more complex model: a flexible model can fit its own training data almost perfectly. The training error falls with every extra degree of a polynomial, while the error on new data does not (3.5). A choice needs data the model was not fitted to.</p>
  <p class="notes-only">The recipe has one weakness, and it is the subject of this section: everything rests on a single random split. Shuffle differently and the validation score changes, sometimes by more than the difference between the models you are trying to compare.</p>
  <div class="speaker">Reveal the three jobs one at a time. Then the bottom line: the rest of the section is about that one sentence.</div>
</section>'''

NOISY = r'''<section class="unit" data-id="c04-s05-noisy" data-title="One split is a noisy measurement">
  <h3 class="sub">One split is a noisy measurement</h3>
  <figure>@@noisy@@
    <figcaption><b>Figure.</b> Left: how often each validation accuracy turns up for a model that is truly 90 % accurate, scored on 100 examples. Right: the same range for larger validation sets.</figcaption>
  </figure>
  <p class="notes-only">A validation error depends on which examples happened to land in the validation set. Shuffle differently and the number changes. Take a classifier that is truly 90 % accurate, measured on \(\class{sym-m}{m} = 100\) validation examples. The number of correct answers follows a binomial distribution, and the measured accuracy has a standard deviation of</p>
  <div class="eq notes-only">$$ \sqrt{\frac{0.9 \times 0.1}{100}} = 0.03 , $$</div>
  <p class="notes-only">the standard deviation of a proportion (2.4). In 97 % of validation sets the measured accuracy lands between 84 % and 96 %, so two models that differ by two points cannot be ranked on this evidence. Four times as many validation examples halve the spread: \(\pm 3\) points (two standard deviations) with \(m = 400\), \(\pm 1.9\) with 1000, \(\pm 0.6\) with 10,000. But those examples would have to be taken away from training, which makes the model worse. With plenty of data the conflict disappears. With a few hundred or a few thousand examples it is the central difficulty.</p>
  <p class="notes-only">The Python cell later in this section measures the same effect for regression: over 200 different shuffles of 40 points, the error of one 80/20 split ranges from 0.030 to 0.246.</p>
  <div class="speaker">Ask first: you tried two models and got 91 % and 89 % on a 100-example validation set. Which is better? Then reveal the two triangles: both sit well inside the band. Honest answer: this measurement cannot tell.</div>
</section>'''

kfold = newfig(keep['kfold'], 'kfold', 'Five-fold cross-validation of the cubic model on the 40 points of this section. Each example is used for validation exactly once and for training four times. The bars are the five validation errors.')
kfold = sub1(kfold, '<div class="box def f">', '<div class="box def notes-only">')
kfold = sub1(kfold, '<figure>\n    @@kfold@@', '<figure>@@kfold@@') if '<figure>\n    @@kfold@@' in kfold else kfold
kfold = sub1(kfold, 'The price is \\(k\\) training runs instead of one.</p>',
             'The price is \\(k\\) training runs instead of one.</p>\n  <p class="notes-only">In the figure the five validation errors of the cubic polynomial range from 0.073 to 0.137, almost a factor of two. Had you used only round 1 as your validation set you would have reported 0.073; with round 5, 0.137. Their average, 0.100, uses all 40 points.</p>') if 'In the figure the five validation errors' not in kfold else kfold
kfold = kfold.replace('<div class="speaker">Reveal the rounds one at a time. Then count:', '<div class="speaker">Reveal the rounds one at a time and read out each error. Then count:')

variants = r'''<section class="unit" data-id="c04-s05-variants" data-title="Variants of k-fold">
  <h3 class="sub">Variants of k-fold</h3>
  <figure>@@variants@@
    <figcaption><b>Figure.</b> Four variants of k-fold cross-validation. Gold marks the validation examples of a round, teal the training examples.</figcaption>
  </figure>
  <div class="tw notes-only"><table class="tbl">
    <tr><th>Variant</th><th>What changes</th><th>Use it when</th></tr>
    <tr><td>Stratified k-fold</td><td>each fold keeps the class proportions of the whole set</td><td>classification, above all with rare classes</td></tr>
    <tr><td>Leave-one-out</td><td>\(k = n\): validate on one example at a time</td><td>very small datasets and cheap models</td></tr>
    <tr><td>Repeated k-fold</td><td>run k-fold several times with new shuffles and average</td><td>you need a steadier estimate</td></tr>
    <tr><td>Group k-fold</td><td>all examples of one group stay in one fold</td><td>several rows per patient, machine or session</td></tr>
  </table></div>
  <p class="notes-only"><b>Stratified folds.</b> With 4 positives among 20 examples and five folds, a plain shuffle easily leaves a fold without a positive: in the figure two folds get none and one gets two. In such a fold recall or the area under the receiver operating characteristic (ROC) curve (AUC, 4.4) cannot even be computed. <dfn>Stratified k-fold</dfn> splits each class separately so every fold gets its share. scikit-learn uses it by default when you cross-validate a classifier.</p>
  <p class="notes-only"><b>Leave-one-out.</b> <dfn>Leave-one-out cross-validation</dfn> trains \(n\) models, each on \(n - 1\) examples. Its estimate is almost unbiased, because each model sees nearly all the data. It costs \(n\) training runs, it cannot be stratified, and for models that react strongly to single examples its estimate can itself be quite variable from one dataset to another. For a few model families, such as linear least squares, there are shortcut formulas that give the leave-one-out result from a single fit. Leaving out \(p\) examples at a time instead of one (leave-\(p\)-out) generalizes the idea, but the number of rounds grows very fast with \(p\).</p>
  <p class="notes-only"><b>Repeated k-fold.</b> In <dfn>repeated k-fold</dfn> you run k-fold several times, each time with a new shuffle, and average all the scores. Each repetition draws the fold boundaries differently, so the luck of one particular division averages out.</p>
  <p class="notes-only"><b>Group k-fold.</b> When several rows come from the same patient, machine or recording session, they resemble each other more than they resemble rows from other groups. If one group is spread over training and validation folds, the model is validated partly on examples it has nearly seen. The remedy, <dfn>group k-fold</dfn>, keeps every group inside one fold, as in the figure where patients A and B together form the first fold.</p>
  <div class="speaker">One panel per click. Group k-fold is the one students forget, and it connects to the leakage sources of 3.4: if one patient's scans are in both training and validation folds, the score is inflated.</div>
</section>'''

CHOOSEK = r'''<section class="unit" data-id="c04-s05-choosek" data-title="Choosing k">
  <h3 class="sub">Choosing k</h3>
  <figure>@@choosek@@
    <figcaption><b>Figure.</b> Left: the training share and the number of fits for four choices of \(k\). Right: the cross-validated error of the cubic model on the 40 points, repeated for 100 different shuffles, for each \(k\).</figcaption>
  </figure>
  <p class="notes-only">Each round trains on a fraction \((k-1)/k\) of the data: 50 % for \(k = 2\), 80 % for \(k = 5\), 90 % for \(k = 10\), and 39 of the 40 points for leave-one-out. A model trained on less data is a little worse, so small \(k\) makes the estimate pessimistic. In the figure the mean over 100 shuffles is 0.122 for \(k = 2\), 0.112 for \(k = 5\), 0.109 for \(k = 10\) and 0.109 for leave-one-out; the model fitted on all 40 points has a test error of 0.103.</p>
  <p class="notes-only">Small \(k\) is also jumpy. The standard deviation over the 100 shuffles is 0.028 for \(k = 2\), 0.010 for \(k = 5\), 0.006 for \(k = 10\), and exactly 0 for leave-one-out, because with \(k = n\) every shuffle produces the same folds. That zero only means the answer does not depend on the shuffle; it does not mean leave-one-out is exact. Large \(k\) removes the bias and multiplies the cost, so five or ten folds is the usual compromise.</p>
  <p class="notes-only">For large neural networks even five training runs are too expensive, and the datasets are big enough for one split to be reliable, so deep learning mostly uses a single fixed validation set (7.3), together with early stopping and regularization.</p>
  <div class="speaker">Left side first: cost grows with k. Then the right side: ask what happens to the dots as k grows (lower and steadier), and why leave-one-out has no bar at all.</div>
</section>'''

HYPER = r'''<section class="unit" data-id="c04-s05-hyper" data-title="What cross-validation chooses">
  <h3 class="sub">What cross-validation chooses</h3>
  <div class="ccards">
    ''' + card('p-blue', 'ruler', 'Penalty strength λ', 'ridge and lasso, the next section') + r'''
    ''' + card('p-teal', 'wave', 'Polynomial degree', 'and other feature choices') + r'''
    ''' + card('p-gold', 'cluster', 'Number of neighbors k', 'k-nearest neighbors (k-NN) and its distance (4.7)') + r'''
    ''' + card('p-green', 'net', 'Tree depth, number of trees', 'decision trees and ensembles (4.8, 4.9)') + r'''
    ''' + card('p-purple', 'gear', 'Learning rate, network depth', 'neural networks (Chapters 6 and 7)') + r'''
    ''' + card('p-orange', 'scale', 'Which model at all', 'logistic regression or a tree?') + r'''
  </div>
  <div class="eq f">$$ \lambda^\ast = \arg\min_{\lambda}\; \mathrm{CV}(\lambda) $$</div>
  <p class="notes-only">A <dfn>hyperparameter</dfn> is a setting that training does not learn: it is fixed before training starts, and the loss is minimized for that fixed value. Training cannot choose it, because the training loss always prefers the more flexible setting: the smallest penalty, the highest degree, \(k = 1\) neighbor. Cross-validation can, because each fold is scored on data the model was not fitted to. The rule in the equation is the same for every hyperparameter: compute the cross-validated error for each candidate value and keep the one where it is lowest.</p>
  <div class="speaker">Ask the class to add one from their own work. Then point at the equation: one rule for all of them.</div>
</section>'''

select = r'''<section class="unit" data-id="c04-s05-select" data-title="Choosing hyperparameters">
  <h3 class="sub">Choosing hyperparameters with cross-validation</h3>
  <figure>@@workflow@@
    <figcaption><b>Figure.</b> The workflow for choosing the polynomial degree of this section. Only the last step touches the test set, and only once.</figcaption>
  </figure>
  <ol class="notes-only">
    <li>Set the test set aside. Do not look at it.</li>
    <li>List candidate values of the hyperparameter: degrees 0 to 10, or penalties \(10^{-4}\) to \(10\).</li>
    <li>Cross-validate every candidate on the same folds.</li>
    <li>Keep the candidate with the best cross-validated score.</li>
    <li>Refit it on all the training data, then measure it <b>once</b> on the test set.</li>
  </ol>
  <p class="notes-only">Trying every value from a list is a <dfn>grid search</dfn>. With two hyperparameters the grid is every pair, so the cost multiplies: 5 degrees times 3 penalties times 5 folds is 75 training runs. Use the same folds for every candidate, so that differences between candidates are not differences between splits.</p>
  <p class="notes-only">Step 5 is the one that is most often broken. If you look at the test score, go back and change something, and look again, the test set has become a second validation set: your choices now depend on it, and its score is optimistic in the same way as the best of many validation scores (3.5).</p>
  <div class="speaker">Stress step 5 twice. "Once" means once: if you look at the test score, go back, and change something, the test set has become a validation set and you no longer have a test set.</div>
</section>'''

GRIDTAB = r'''<section class="unit" data-id="c04-s05-gridtab" data-title="Grid search, row by row">
  <h3 class="sub">Grid search, row by row</h3>
  <figure>@@gridtab@@
    <figcaption><b>Figure.</b> Every validation error of the grid search for the degree: one row per candidate, one column per fold, on the same five folds. Darker cells have larger errors.</figcaption>
  </figure>
  <p class="notes-only">Read the table by rows. Degrees 0 to 2 cannot bend enough to follow the sine wave and have large errors in every fold. From degree 3 on the errors are small, and from degree 6 they slowly grow again as the polynomial starts to follow the noise; degree 8 has one very bad fold, 0.393. The cross-validated error is the row mean and is lowest at degree 3 (0.1001).</p>
  <p class="notes-only">The training error falls all the way from 0.6635 at degree 0 to 0.0741 at degree 10, so it would choose the most complex model every time. The test error of the degree-3 model, refitted on all 40 points and measured once at the very end, is 0.1033.</p>
  <div class="speaker">Reveal the CV column, then the green row, then the training column. Ask: why does the training column keep falling? Because each larger model contains the smaller ones.</div>
</section>'''

nested = keep['nested']
nested = sub1(nested, '<p class="f">No separate test set, but you still need an honest performance estimate? Put one cross-validation inside another.</p>',
              '<figure>@@nested@@\n    <figcaption><b>Figure.</b> Nested cross-validation: five outer rounds, and inside each a complete inner cross-validation that chooses the hyperparameter.</figcaption>\n  </figure>\n  <p class="notes-only">No separate test set, but you still need an honest performance estimate? Put one cross-validation inside another.</p>')
nested = sub1(nested, '<ul>\n    <li class="f"><b>Outer loop</b>', '<ul class="notes-only">\n    <li><b>Outer loop</b>')
nested = nested.replace('<li class="f"><b>Inner loop</b>', '<li><b>Inner loop</b>').replace('<li class="f">Score that winner', '<li>Score that winner')

time_ = newfig(keep['time'], 'time', 'Forward-chaining splits. Every round trains on the past and validates on what comes next, as the deployed model will.')

report = r'''<section class="unit" data-id="c04-s05-report" data-title="Report the mean and the spread">
  <h3 class="sub">Report the mean and the spread</h3>
  <figure>@@report@@
    <figcaption><b>Figure.</b> Left: the five fold errors of the cubic model and their summary. Right: the cross-validated error for degrees 1 to 8, with bars of one standard error.</figcaption>
  </figure>
  <p class="f">Say what \(k\) was, whether the folds were stratified or grouped, and use the same folds for every model you compare.</p>
  <p class="notes-only">A cross-validated score is an estimate. Report it with its spread:</p>
  <div class="eq notes-only">$$ \class{sym-CV}{\mathrm{CV}} \;\pm\; \class{sym-s}{s}, \qquad \text{standard error} \approx \frac{\class{sym-s}{s}}{\sqrt{\class{sym-k}{k}}} $$</div>
  <p class="notes-only">Here \(s\) is the standard deviation of the \(k\) fold scores. In the from-scratch cell that was \(0.1001 \pm 0.0274\). The <dfn>standard error</dfn> \(s/\sqrt{k}\) describes the uncertainty of the mean, here \(0.0274/\sqrt{5} = 0.0123\). Treat it as a rough guide: the fold scores are not independent, because the training sets of different rounds overlap heavily, so the true uncertainty is usually somewhat larger.</p>
  <p class="notes-only">The spread changes how you choose. If two candidates differ by less than a standard error, the data do not distinguish them, and it is reasonable to take the simpler one. A common version is the <dfn>one-standard-error rule</dfn>: pick the simplest model whose score is within one standard error of the best score. Here the best is degree 3 with 0.1001 and a standard error of 0.0123, so the line sits at 0.112. Degrees 3, 4 and 5 are under it, and the rule picks the simplest of them, degree 3, the same as the plain minimum. On other data the two rules often differ, and the one-standard-error rule then prefers the simpler model.</p>
  <div class="speaker">The habit to build: never a bare number. "0.10 plus or minus 0.03 over 5 folds" tells the reader how seriously to take a difference of 0.01.</div>
</section>'''

sumu = keep['sum']
sumu = sumu.replace('<li class="f">One validation split is one noisy measurement. k-fold cross-validation averages k of them and uses every example once.</li>',
                    '<li class="f">Training, validation and test sets have three different jobs. One validation split is one noisy measurement.</li>\n    <li class="f">k-fold cross-validation averages k of them and uses every example for validation once.</li>')

teaching = [keep['head'], keep['glance'], HOLDOUT, NOISY, kfold, keep['sim'], variants, CHOOSEK, HYPER, select, GRIDTAB, keep['selsim'], nested, time_, report, keep['check'], sumu]
if IDEMP:   # second run: full-template units are rebuilt from the templates above; the others are taken as they are, with fresh figures
    cur = lambda k: U.get(P + k)
    def refig(u, key): return re.sub(r'<svg class="fig big[^"]*".*?</svg>', lambda m: F[key], u, count=1, flags=re.S)
    teaching = [cur('head'), cur('glance'), HOLDOUT, NOISY, refig(cur('kfold'), 'kfold'), cur('sim'), variants, CHOOSEK, HYPER, select, GRIDTAB,
                cur('selsim'), refig(cur('nested'), 'nested'), refig(cur('time'), 'time'), report, cur('check'), cur('sum')]
a = U.span(P + 'head')[0]; b = U.span(P + 'sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]

# "More Python for this section" lists the units its cells belong to
m = re.search(r'(<section class="unit py" data-id="c04-s05-morepy".*?</section>)', U.s, re.S)
assert 'Choosing hyperparameters with cross-validation' in m.group(1) and 'Report the mean and the spread' in m.group(1)

m = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
meta = json.loads(m.group(2))
meta['glossary'].update({
    'repeated k-fold': 'k-fold cross-validation run several times with a new shuffle each time; all the scores are averaged.',
    'group k-fold': 'k-fold cross-validation in which all examples of one group, such as one patient or one machine, stay in the same fold.',
    'one-standard-error rule': 'Among the candidates whose cross-validated error is within one standard error of the best, choose the simplest.',
})
m2 = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
U.s = U.s[:m2.start(2)] + '\n' + json.dumps(meta, indent=2, ensure_ascii=False) + '\n' + U.s[m2.end(2):]
U.save()
print('4.5: units rewritten' + (' (refresh)' if IDEMP else ''))
