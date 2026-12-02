"""Section 4.4 in the Chapter 1 layout, extended with the Supervised ML deck (slides 82-86).
Keeps the section's own units, the simulation, the Python and the exercise. Replaces the hand-drawn figures by computed
palette figures (confusion matrix, ten scores, ROC staircase, precision-recall curves) and adds the deck's material as
new units: scores to decisions, what 96% hides, precision and recall on the matrix, F1 in one picture, TPR and FPR,
reading an ROC curve, AUC as an area, AUC as a ranking, ROC or precision-recall, and a three-class matrix.
Figures come from fig44.json (run fig44.py first).
Idempotent.    cd site && python3 ../tools/figures/layout44.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig44.json')))
PATH = 'lectures/ch04/04-classification-metrics.html'
U = Units(PATH)
keep = {k: U.get('c04-s04-' + k) for k in ['head', 'glance', 'conf', 'acc', 'pr', 'f1', 'thr', 'sim', 'roc', 'prc', 'multi', 'check', 'sum']}

def fill(s): return re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)
def newfig(unit, key, caption=None):
    """Replace the unit's first <svg>...</svg> by @@key@@ (and optionally its caption)."""
    u = re.sub(r'<svg class="fig[^"]*".*?</svg>', '@@' + key + '@@', unit, count=1, flags=re.S)
    if caption: u = re.sub(r'<figcaption>.*?</figcaption>', '<figcaption><b>Figure.</b> ' + caption.replace('\\', '\\\\') + '</figcaption>', u, count=1, flags=re.S)
    return u

# ---- kept units with new figures ----
keep['conf'] = newfig(keep['conf'], 'conf', 'The confusion matrix of the inspection system. Green and teal cells are correct decisions; orange and gold cells are the two kinds of error.')
keep['thr'] = newfig(keep['thr'], 'thr', 'Ten scores: blue dots are actual positives (defects), rose dots actual negatives. Everything at or to the right of a threshold is called positive. P = precision, R = recall.')
keep['prc'] = newfig(keep['prc'], 'prc', 'The same model (class separation 2, ROC AUC 0.92) on balanced data and on data with 5% positives. Its ROC curve is identical in both cases. Its precision-recall curve is not.')
keep['prc'] = keep['prc'].replace('here it is about 0.92 on balanced data and 0.53 with 5% positives', 'here it is about 0.92 on balanced data and 0.54 with 5% positives')
assert '0.54 with 5% positives' in keep['prc']
keep['sum'] = keep['sum'].replace(
    '<li class="f">The threshold trades one for the other. ROC and precision-recall curves show every threshold.</li>',
    '<li class="f">The threshold trades one for the other. The ROC curve (TPR against FPR) and the precision-recall curve show every threshold.</li>\n'
    '    <li class="f">AUC is the area under the ROC curve: the chance that a positive scores higher than a negative.</li>')
assert 'the chance that a positive scores higher' in keep['sum']

SETUP = r'''<section class="unit" data-id="c04-s04-setup" data-title="From scores to decisions">
  <h3 class="sub">From scores to decisions</h3>
  <figure>@@setup@@
    <figcaption><b>Figure.</b> Four parts from the inspection line. The model scores each part, the threshold turns the score into a decision, and the decision together with the true label gives one of four outcomes.</figcaption>
  </figure>
  <p class="notes-only">The setup behind every metric in this section. Each example \(i\) has a true label \(y_i \in \{0, 1\}\), where 1 marks the class we are looking for (here, a defect). A classifier such as logistic regression (Section 4.3) outputs a score \(s_i\), often a probability \(s_i = p_i = P(y = 1 \mid \mathbf x_i)\). A decision threshold \(\class{sym-t}{t}\) turns the score into a decision: \(\hat y_i = 1\) if \(s_i \ge t\) and \(\hat y_i = 0\) otherwise.</p>
  <p class="notes-only">Comparing the decision with the truth gives four outcomes. Part 1 is defective and scores 0.91, so it is flagged: a true positive. Part 2 is defective but scores only 0.32 and passes: a false negative, a missed defect. Part 3 is a good part that scores 0.64 and is flagged: a false positive, a false alarm. Part 4 is good, scores 0.08 and passes: a true negative. Count these outcomes over all examples and you have the confusion matrix of the next subsection.</p>
  <div class="speaker">One row per click. Before each outcome appears, ask the class to name it. The naming rule at the bottom is worth saying twice.</div>
</section>'''

WAFFLE = r'''<section class="unit" data-id="c04-s04-waffle" data-title="What 96% hides">
  <h3 class="sub">What 96% accuracy hides</h3>
  <figure>@@waffle@@
    <figcaption><b>Figure.</b> Each square is one of the 1000 parts, colored by its cell of the confusion matrix. Left: the inspection system. Right: the rule that passes every part.</figcaption>
  </figure>
  <p class="notes-only">Both grids are almost all teal: the 920 or 950 good parts that are correctly passed. The difference that matters sits in the first two rows. The model finds 40 of the 50 defects; the lazy rule finds none. Accuracy sees 960 correct squares against 950, a difference of one percentage point, and cannot tell that one of the two is useless for the job it was built for.</p>
  <div class="speaker">Reveal the left grid, then the right one, and ask which of the two you would install on the line. Then point at the accuracy numbers in the titles.</div>
</section>'''

PR = r'''<section class="unit" data-id="c04-s04-pr" data-title="Precision and recall">
  <h3 class="sub">Precision and recall</h3>
  <figure>@@prrc@@
    <figcaption><b>Figure.</b> Precision divides the true positives by the flagged column, recall divides them by the defective row.</figcaption>
  </figure>
  <p class="f">Neither uses \(TN\), so the 920 easy negatives cannot hide a failure: the lazy rule has recall 0.</p>
  <div class="box def notes-only"><b>Definition · Precision and recall</b>
    <div class="eq">$$ \text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN} . $$</div>
  </div>
  <p class="notes-only"><dfn>Precision</dfn> looks down a column of the confusion matrix (everything the model flagged): when the model raises a flag, how often is it right? Here \(40/70 = 0.571\). <dfn>Recall</dfn> looks along a row (everything that really is positive): of the real defects, how many did it catch? Here \(40/50 = 0.80\). Which one matters more depends on the costs. For cancer screening or safety-critical inspection a miss is the expensive error, so you want high recall and accept false alarms. For a spam filter a false alarm (a real message thrown away) is the expensive error, so you want high precision.</p>
  <p class="notes-only">Either metric alone is easy to game. Flag every part and recall is 1.0, with a precision of only 0.05. Flag only the one part you are most sure about and precision is probably 1.0, with a recall of 0.02. A useful classifier needs both to be acceptable at the same time.</p>
  <aside class="aside"><b>Other names.</b> Recall is also called sensitivity, hit rate, or true positive rate (TPR). Precision is also called positive predictive value.</aside>
  <div class="speaker">First click: the column and precision. Second click: the row and recall. Ask which number the factory manager cares about, and which one the customer does.</div>
</section>'''

F1MAP = r'''<section class="unit" data-id="c04-s04-f1map" data-title="F1 in one picture">
  <h3 class="sub">F1 in one picture</h3>
  <figure>@@f1map@@
    <figcaption><b>Figure.</b> Left: F1 for every pair of precision and recall, in bands of 0.2. Right: F1 and the plain average of precision and recall for three models.</figcaption>
  </figure>
  <p class="notes-only">The bands bend toward the top-right corner. To reach \(F_1 = 0.8\), precision and recall must both be at least 0.667 (at the two ends of that band one of them is 1 and the other 0.667). The flag-every-part model has a plain average of 0.525 but \(F_1 = 0.095\); the flag-one-part model has an average of 0.51 and \(F_1 = 0.039\). For the inspection system, where precision 0.571 and recall 0.80 are close, the two summaries nearly agree: 0.686 against 0.667. The harmonic mean only punishes a model whose two numbers are far apart.</p>
  <div class="speaker">Reveal the three models one at a time. For each, ask the class to guess F1 from where the dot sits before the bar appears.</div>
</section>'''

RATES = r'''<section class="unit" data-id="c04-s04-rates" data-title="Two rates: TPR and FPR">
  <h3 class="sub">Two rates: TPR and FPR</h3>
  <figure>@@rates@@
    <figcaption><b>Figure.</b> The score distributions of the simulation's model (class separation 2) with the threshold at \(t = 1\). Each rate is the share of one class at or above the threshold.</figcaption>
  </figure>
  <p class="notes-only">The receiver operating characteristic (ROC) curve is built from two rates, each computed inside one class. The true positive rate (TPR) is recall: the share of actual positives at or above the threshold, the blue area, here 0.841. The <dfn>false positive rate</dfn> (FPR) is the share of actual negatives at or above it, the rose area, here 0.159. In the language of probability, \(\text{TPR} = P(\hat y = 1 \mid y = 1)\) and \(\text{FPR} = P(\hat y = 1 \mid y = 0)\).</p>
  <p class="notes-only">Lower the threshold and both areas grow; raise it and both shrink. As \(t\) moves from very high to very low, both rates go from 0 to 1. The two rates never mix the classes, which is why they do not change when positives become more or less common.</p>
  <div class="speaker">Point at the threshold and ask: if I move it left, which area grows? (Both.) That is the trade-off the ROC curve draws.</div>
</section>'''

ROC3 = r'''<section class="unit" data-id="c04-s04-roc3" data-title="Reading an ROC curve">
  <h3 class="sub">Reading an ROC curve</h3>
  <figure>@@roc3@@
    <figcaption><b>Figure.</b> ROC curves of three models whose class score distributions are \(d\) apart, as in the previous figure. The open circle is the threshold \(t = 1\) of that figure.</figcaption>
  </figure>
  <p class="notes-only">The <dfn>ROC curve</dfn> (receiver operating characteristic, a name inherited from radar engineering) plots TPR against FPR for every threshold. A very high threshold flags nothing: the point \((0, 0)\). A very low one flags everything: \((1, 1)\). In between, the curve shows how much TPR the model can buy at each FPR. A model whose scores carry no information flags positives and negatives at the same rate and lands on the diagonal.</p>
  <p class="notes-only">The further apart the two score distributions, the more the curve bows toward the top-left corner, where a perfect classifier sits: every positive found, no false alarms. For separations \(d = 0.5,\ 1\) and \(2\) the areas under the curves are 0.638, 0.760 and 0.921. For this score model the area has a closed form, \(\Phi(d/\sqrt 2)\), where \(\Phi\) is the standard normal distribution function.</p>
  <div class="speaker">Reveal the curves, then the reference points, then better and worse. Ask where a model that always outputs the same score would sit. (On the diagonal, at its two ends.)</div>
</section>'''

ROC = r'''<section class="unit" data-id="c04-s04-roc" data-title="An ROC curve by hand">
  <h3 class="sub">An ROC curve by hand: ten scores</h3>
  <p class="f">Read the ten scores from the highest to the lowest: each positive moves the curve one step up, each negative one step right.</p>
  <figure>@@stair@@
    <figcaption><b>Figure.</b> The ROC curve of the ten scores of the threshold figure. Its three thresholds are three corners of the staircase.</figcaption>
  </figure>
  <p class="notes-only">With five positives and five negatives each step is 0.2 long. The scores in decreasing order are 0.95 (positive), 0.90 (positive), 0.80 (negative), 0.70, 0.60 (positives), 0.50, 0.40 (negatives), 0.30 (positive), 0.20 and 0.10 (negatives), so the curve goes up, up, right, up, up, right, right, up, right, right. The threshold 0.85 stops after the first two steps, at \((0, 0.4)\); 0.55 at \((0.2, 0.8)\); and 0.25 at \((0.6, 1)\). The shaded area is 0.80.</p>
  <div class="speaker">Build the staircase on the board while the class reads out the scores from highest to lowest.</div>
</section>'''

AUCP = r'''<section class="unit" data-id="c04-s04-aucp" data-title="AUC: the area under the curve">
  <h3 class="sub">AUC: the area under the ROC curve</h3>
  <figure>@@aucp@@
    <figcaption><b>Figure.</b> The area under the ROC curve for a perfect classifier, for the model with separation 2, and for random guessing.</figcaption>
  </figure>
  <p class="f">One number for the whole curve: 1.0 is perfect, 0.5 is guessing.</p>
  <p class="notes-only">The <dfn>AUC</dfn> (area under the curve) is the integral of TPR over FPR, from 0 to 1. The perfect classifier's curve goes straight up to \((0, 1)\) and then across, so it encloses the whole unit square. Random guessing encloses the triangle below the diagonal, 0.5. The model with separation 2 encloses 0.921 (the trapezoid rule on the plotted curve gives 0.9213). AUC does not depend on a threshold, so it compares models before you have chosen one.</p>
  <aside class="aside"><b>Below 0.5?</b> An AUC under 0.5 means the scores are informative but upside down. Flip the sign of the score and you get 1 − AUC.</aside>
  <div class="speaker">Reveal the three panels left to right. Ask what an AUC of 0.3 would tell you. (The model is useful once you flip it.)</div>
</section>'''

PAIRS = r'''<section class="unit" data-id="c04-s04-pairs" data-title="AUC as a ranking">
  <h3 class="sub">AUC as a ranking</h3>
  <figure>@@pairs@@
    <figcaption><b>Figure.</b> Every positive of the ten scores against every negative. A check mark: the positive scores higher.</figcaption>
  </figure>
  <p class="notes-only">AUC has a second meaning: the probability that a randomly chosen positive scores higher than a randomly chosen negative, \(\text{AUC} = P(s^+ > s^-)\). For the ten scores, compare every positive with every negative: \(5 \times 5 = 25\) pairs. In 20 of them the positive has the higher score, so \(\text{AUC} = 20/25 = 0.80\), the area under the staircase. The two numbers always agree; a tie counts as half a pair. This reading explains why AUC does not depend on any threshold: it measures how well the model <b>ranks</b> the examples.</p>
  <p class="notes-only">AUC is useful for comparing models before a threshold has been chosen. It has limits. It summarizes the whole curve, including regions you would never operate in (a detector that raises false alarms on half the good parts is of no use, whatever its recall). And it says nothing about whether the scores are well-calibrated probabilities.</p>
  <div class="speaker">Find the five crosses together: they are the positive 0.70 and 0.60 against the negative 0.80, and the positive 0.30 against 0.80, 0.50 and 0.40.</div>
</section>'''

ROCPR = r'''<section class="unit" data-id="c04-s04-rocpr" data-title="ROC or precision-recall?">
  <h3 class="sub">ROC or precision-recall?</h3>
  <div class="ccards">
    ''' + card('p-purple', 'target', 'ROC curve and AUC', 'Free of any threshold. Measures how well the model ranks positives above negatives. Unchanged when the class balance changes.') + '''
    ''' + card('p-orange', 'filter', 'Precision-recall curve', 'Looks at the positives only. Shows how many alarms are false, which is what matters when positives are rare.') + '''
    ''' + card('p-teal', 'scale', 'Choose the threshold last', 'Pick the operating point from the cost of each error, on validation data, never on the test set.') + '''
    ''' + card('p-slate', 'bars', 'Report more than one number', 'For a rare class: precision and recall at your threshold, next to the ROC AUC and the average precision.') + '''
  </div>
  <p class="notes-only">The deck's practical notes in one place. Because TPR and FPR are computed inside one class each, the ROC curve and its AUC do not change when the share of positives changes. That is a strength when you compare models on datasets with different balance, and a weakness when the number of false alarms per true detection is what matters. On heavily imbalanced data, look at the precision-recall curve as well, as in the previous subsection.</p>
  <div class="speaker">One card per click. Ask for an example of each from their own field.</div>
</section>'''

MULTIMAT = r'''<section class="unit" data-id="c04-s04-multimat" data-title="A three-class confusion matrix">
  <h3 class="sub">A three-class confusion matrix</h3>
  <figure>@@multimat@@
    <figcaption><b>Figure.</b> The grading example: 100 parts in grades A, B and C. Left, the confusion matrix; right, F1 for each grade and the two averages.</figcaption>
  </figure>
  <p class="notes-only">Read the rows. Of the 80 grade-A parts, 72 are graded correctly; of the 15 grade-B parts, only 9; of the 5 grade-C parts, only 2. The off-diagonal cells show which mistakes happen: B is mostly confused with A (5 parts), and C is spread over A and B. Per grade, precision is 0.911, 0.562 and 0.400 and recall 0.900, 0.600 and 0.400. The weighted F1, 0.832, follows the large grade A and nearly equals the accuracy 0.83; the macro F1, 0.629, gives grade C the same weight as grade A and shows the problem.</p>
  <div class="speaker">Ask which cell an engineer responsible for grade C should look at first. (Row C: only 2 of 5 correct.)</div>
</section>'''

teaching = [keep['head'], keep['glance'], SETUP, keep['conf'], keep['acc'], WAFFLE, PR, keep['f1'], F1MAP, keep['thr'], keep['sim'],
            RATES, ROC3, ROC, AUCP, PAIRS, keep['prc'], ROCPR, keep['multi'], MULTIMAT, keep['check'], keep['sum']]
a = U.span('c04-s04-head')[0]; b = U.span('c04-s04-sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]

m = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
meta = json.loads(m.group(2))
meta['glossary'].update({
    'true positive rate': 'Of the examples that really are positive, the fraction the model called positive: TP / (TP + FN). The same as recall.',
})
U.s = U.s[:m.start(2)] + '\n' + json.dumps(meta, indent=2, ensure_ascii=False) + '\n' + U.s[m.end(2):]
U.save()
print('4.4: units rewritten')
