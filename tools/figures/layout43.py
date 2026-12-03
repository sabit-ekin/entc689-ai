"""Section 4.3 in the Chapter 1 layout, extended with the Supervised ML deck (slides 60-81).
Keeps the section's own units and widgets (why, sigmoid, model, sim1, loss, grad, train, softmax, softsim, check, sum,
the Python) and adds the deck's material as new units: logistic regression in one picture, the model as a neuron,
likelihood, the training loop, a worked step, the fit animation, the boundary with two features, two classes or
many, softmax step by step, one-hot labels, the matrix form, four-class regions and binary versus multiclass.
Figures come from fig43.json (run fig43.py first).
Idempotent.    cd site && python3 ../tools/figures/layout43.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig43.json')))
PATH = 'lectures/ch04/03-logistic-regression.html'
U = Units(PATH)
keep = {k: U.get('c04-s03-' + k) for k in ['head', 'glance', 'why', 'sigmoid', 'model', 'sim1', 'loss', 'grad', 'train',
                                            'softmax', 'softsim', 'check', 'sum']}

def fill(s): return re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)

# ---- edits to kept units ----
NOTATION = '''  <p class="notes-only"><b>Notation.</b> Many texts write the prediction as \\(\\hat y\\) or \\(h_\\theta(\\mathbf x)\\), the loss as \\(J\\), the learning rate as \\(\\alpha\\) and the number of examples as \\(m\\) or \\(N\\). Here they are \\(p\\), \\(L\\), \\(\\eta\\) and \\(n\\), as in Sections 4.1 and 4.2.</p>
'''
h = keep['head']
if 'Notation.' not in h:
    h = h.replace('  <div class="speaker">', NOTATION + '  <div class="speaker">', 1)
keep['head'] = h
# the class colors of this section: rose for class 0, blue for class 1 (as in every new figure)
keep['why'] = (keep['why'].replace('<g style="fill:var(--maroon-ink)"><circle', '<g style="fill:var(--p-rose)"><circle')
               .replace('<g style="fill:var(--ink-blue)"><circle', '<g style="fill:var(--p-blue)"><circle'))
# "where the loss comes from" is now its own unit (likelihood), so the loss unit only points back to it
OLD_WHERE = re.search(r'  <p class="notes-only"><b>Where it comes from\.</b>.*?</p>\n', keep['loss'], re.S)
NEW_WHERE = '  <p class="notes-only"><b>Where it comes from.</b> The log loss is the negative log-likelihood of the previous subsection divided by \\(n\\). Maximizing the likelihood and minimizing the log loss therefore pick the same \\(\\mathbf w\\) and \\(b\\). Section 2.5 covers likelihood and cross-entropy in general.</p>\n'
if OLD_WHERE: keep['loss'] = keep['loss'].replace(OLD_WHERE.group(0), NEW_WHERE)
# the paragraph about the code moves from the softmax unit to the Python at the end
MOVED = re.search(r'  <p class="notes-only">The loss starts at \\\(\\ln 3 = 1\.099\\\).*?</p>\n', keep['softmax'], re.S)
if MOVED: keep['softmax'] = keep['softmax'].replace(MOVED.group(0), '')

PICTURE = r'''<section class="unit" data-id="c04-s03-picture" data-title="Logistic regression in one picture">
  <h3 class="sub">Logistic regression in one picture</h3>
  <figure>@@picture@@
    <figcaption><b>Figure.</b> The 24 labeled points of this section and the best-fitting model, \(w = 1.64,\ b = -0.40\).</figcaption>
  </figure>
  <p class="notes-only">Read the four panels in order. (1) Each example has one feature \(x\) and a label 0 or 1. (2) The model first computes a score \(z = wx + b\), a straight line exactly as in linear regression. The score is negative to the left of \(x = 0.245\) and positive to the right. (3) The sigmoid squeezes the score into a probability \(p\) between 0 and 1. (4) A threshold at \(p = 0.5\), which is the same as \(z = 0\), turns the probability into a class. Here 21 of the 24 points (87.5%) land on the correct side; the other three sit where the classes overlap.</p>
  <p class="notes-only">The rest of the section takes the panels one at a time: the sigmoid, the score and its boundary, and then the banner at the bottom, how \(w\) and \(b\) are chosen.</p>
  <div class="speaker">One panel per click. Ask after panel 2: what is wrong with reading the score as a probability? (It is not between 0 and 1.)</div>
</section>'''

NEURON = r'''<section class="unit" data-id="c04-s03-neuron" data-title="The model as a neuron">
  <h3 class="sub">The model as a neuron</h3>
  <figure>@@neuron@@
    <figcaption><b>Figure.</b> Logistic regression drawn as one artificial neuron: a weighted sum, the sigmoid, and a threshold.</figcaption>
  </figure>
  <p class="f">Stack many of these units in layers and you have a neural network (Chapter 6).</p>
  <p class="notes-only">The diagram is the model equation drawn as a picture. Each feature \(x_j\) is multiplied by its weight \(w_j\). The node \(\Sigma\) adds the products and the bias \(b\) to give the score \(z\). The sigmoid turns \(z\) into the probability \(p\), and the threshold turns \(p\) into the predicted class \(\hat y\). A unit that computes a weighted sum and then a fixed nonlinear function is an <dfn>artificial neuron</dfn>. Rosenblatt's perceptron (1958) used a hard step in place of the sigmoid; the smooth sigmoid is what makes the model trainable by gradient descent, because a step has zero slope everywhere it is defined.</p>
  <div class="speaker">Point at each part and name its symbol. Then: the output layer of a classifier network is exactly this unit.</div>
</section>'''

LIKELI = r'''<section class="unit" data-id="c04-s03-likeli" data-title="Which curve is better? Likelihood">
  <h3 class="sub">Which curve is better? Likelihood</h3>
  <figure>@@likeli@@
    <figcaption><b>Figure.</b> The same 24 points under two curves. Each bar is the probability the curve gives to that point's own label: \(p\) for a blue point, \(1 - p\) for a rose point.</figcaption>
  </figure>
  <p class="f">A good curve makes every bar tall. Score it by the product of the bars: the <dfn>likelihood</dfn>.</p>
  <p class="notes-only">The model gives every example a probability for the label it actually has: \(p_i\) if \(y_i = 1\) and \(1 - p_i\) if \(y_i = 0\). Treating the examples as independent, the probability the model gives to the whole list of observed labels is the product of these numbers. That product is the likelihood of \(w\) and \(b\). For the poor curve (\(w = 0.5,\ b = 2\)) it is \(3.96\times 10^{-9}\); for the best curve it is \(5.88\times 10^{-4}\), about 150 000 times larger.</p>
  <p class="notes-only">A product of many numbers below 1 quickly becomes too small to compute with, so we take its logarithm. The <dfn>log-likelihood</dfn> \(\sum_i \ln(\text{bar}_i)\) is \(-19.35\) for the poor curve and \(-7.44\) for the best one. The logarithm turns the product into a sum and keeps the same winner, because it is an increasing function. Maximizing the log-likelihood is the same as minimizing its negative divided by \(n\), and that is the log loss of the next subsection: \(19.35/24 = 0.806\) for the poor curve and \(7.44/24 = 0.310\) for the best one.</p>
  <p class="notes-only">Look at the shortest bars. The poor curve gives one point only 0.071 for its own label; the best curve's shortest bar is 0.186. A single very short bar drags the whole product down. That is why the loss built from the likelihood punishes confident mistakes so hard.</p>
  <div class="speaker">Reveal the two panels one at a time. Ask: which bars are short on the left, and why? (Rose points on the right side, where the poor curve says p is near 1.)</div>
</section>'''

LOOP = r'''<section class="unit" data-id="c04-s03-loop" data-title="The training loop">
  <h3 class="sub">The training loop</h3>
  <figure>@@loop@@
    <figcaption><b>Figure.</b> One pass of batch gradient descent for logistic regression. The same four steps train every model in this course.</figcaption>
  </figure>
  <p class="notes-only">The loop is the gradient descent of Section 4.2 with the logistic model plugged in. <b>Predict</b> computes \(p_i\) for every example with the current weights. <b>Compare</b> forms the errors \(p_i - y_i\). <b>Gradient</b> averages error times input over the examples. <b>Update</b> moves \(\mathbf w\) and \(b\) a small step against the gradient. Then the loop starts again with the new weights, and the stopping rules of Section 4.2 decide when to end. Because the log loss is convex, a small enough \(\eta\) reaches its single minimum from any start (unless the classes can be separated perfectly; see the pitfall above).</p>
  <div class="speaker">Trace the circle with a finger once. Only box 1 differs from linear regression: the sigmoid.</div>
</section>'''

WORKED = r'''<section class="unit" data-id="c04-s03-worked" data-title="Worked example: one step of training">
  <h3 class="sub">Worked example: one step of training</h3>
  @@ex1@@
  <p class="notes-only">After the step the four probabilities are \(p = (0.3775,\ 0.4378,\ 0.5622,\ 0.6225)\): the step raised \(p\) for positive \(x\) and lowered it for negative \(x\). The bias gradient is zero because the errors cancel in pairs. Continuing the loop ends at \(w^\star = 0.4196,\ b^\star = 0\) with loss 0.642, only a little below \(\ln 2 = 0.693\). These four points are hard for one threshold: the boundary \(x = 0\) of the best model still puts \(x = -1\) and \(x = 1\) on the wrong side.</p>
  <div class="speaker">Do it on the board. Ask first: will w go up or down? The products (error)(x) are −1, 0.5, 0.5 and −1: the two outer points win, so the gradient is negative and w goes up.</div>
</section>'''

FIT = r'''<section class="unit" data-id="c04-s03-fit" data-title="Watch it fit">
  <h3 class="sub">Watch it fit</h3>
  <div class="bench" data-widget="c4lrfit" data-title="Explainer · Gradient descent fits the curve"></div>
  <p class="notes-only">The 24 points of this section, from a deliberately bad start: \(w = -1,\ b = 1.5\), a curve that slopes the wrong way, with loss 1.969 and accuracy 25%. Every step runs the loop once. The left view shows the curve after each step, with a faint trace of earlier curves. The right view is the log loss over \((w, b)\), one shade per band of loss, with the path of the parameters heading for the cross at the minimum \(w = 1.64,\ b = -0.40\). The bottom view is the learning curve.</p>
  <p class="notes-only">With \(\eta = 1\) the loss is 0.362 after 5 steps, 0.329 after 10, 0.313 after 20 and 0.3102 after 40, against the minimum 0.3099; accuracy jumps from 25% to 83% in the first two steps, as the curve turns around, and settles at 87.5% from step 10. Move the learning rate: \(\eta = 0.2\) is still at 0.339 after 40 steps, \(\eta = 3\) reaches the minimum within 20 steps, and \(\eta = 4\) overshoots on the first steps (0.349 after 5 steps, against 0.325 for \(\eta = 3\)) before it settles.</p>
  <div class="speaker">Let it play once. Point at the moment the curve flips from falling to rising: the accuracy jumps there while the loss keeps falling smoothly.</div>
</section>'''

BOUND2D = r'''<section class="unit" data-id="c04-s03-bound2d" data-title="Two features: a straight boundary">
  <h3 class="sub">Two features: the boundary is a straight line</h3>
  <figure>@@bound2d@@
    <figcaption><b>Figure.</b> 200 points of two classes (the data of the code at the end of this section) and the fitted model. The shading shows \(p\) in bands.</figcaption>
  </figure>
  <p class="notes-only">With two features the score is \(z = w_1 x_1 + w_2 x_2 + b\). The fitted values are \(\mathbf w = (1.879,\ 1.121)\) and \(b = 0.255\), with log loss 0.3027 and accuracy 87%. The points where \(z = 0\) form a straight line, and \(\mathbf w\) is perpendicular to it: moving one unit along \(\mathbf w\) raises the score by \(\lVert\mathbf w\rVert = 2.188\), the fastest possible rise.</p>
  <p class="notes-only">The dashed lines are where \(p = 0.25\) and \(p = 0.75\), that is \(z = \mp\ln 3\). They lie \(2\ln 3/\lVert\mathbf w\rVert = 1.004\) apart. Larger weights squeeze this band and make the model more confident; smaller weights widen it. The direction of \(\mathbf w\) sets where the boundary points, its length sets how sharp the change from one class to the other is.</p>
  <div class="speaker">Reveal the facts one at a time. Ask: what would doubling w and b do to this picture? (Same solid line, dashed lines twice as close.)</div>
</section>'''

BINMULTI = r'''<section class="unit" data-id="c04-s03-binmulti" data-title="Two classes or many">
  <h3 class="sub">Two classes or many</h3>
  <figure>@@binmulti@@
    <figcaption><b>Figure.</b> Left: two classes and the logistic-regression boundary. Right: three classes and the three regions of softmax regression (92.7% of the 150 points correct).</figcaption>
  </figure>
  <p class="notes-only">Many tasks have more than two classes: ten digits, a thousand object categories, tens of thousands of words. One option is to train one binary classifier per class against all the rest and pick the most confident. The standard option, and the one at the output of every neural-network classifier, is <dfn>softmax regression</dfn> (also called multinomial logistic regression): one score per class, turned into \(K\) probabilities that add up to 1. The rest of the section builds it.</p>
  <div class="speaker">Left: one line, one probability. Right: three scores, three regions. Ask how many lines the right panel needs. (Three edges, meeting in one point.)</div>
</section>'''

SOFTPIPE = r'''<section class="unit" data-id="c04-s03-softpipe" data-title="Softmax step by step">
  <h3 class="sub">Softmax step by step</h3>
  <figure>@@softpipe@@
    <figcaption><b>Figure.</b> Five classes A to E. Exponentiate each logit, then divide by the sum.</figcaption>
  </figure>
  <p class="notes-only">The exponential makes every value positive and stretches the gaps: the logits of B and C differ by \(5.1 - 2.2 = 2.9\), so their exponentials differ by a factor \(e^{2.9} \approx 18.2\) (164.02 against 9.03). Dividing by the sum 181.73 makes the five values add up to 1, and B receives 0.903. If B is the true class, the cross-entropy loss is \(-\ln 0.903 \approx 0.10\); if A is the true class (probability 0.0202), it is \(-\ln 0.0202 \approx 3.90\).</p>
  <div class="speaker">Ask before the last column: which class wins, and by roughly how much? Then show that the largest logit does not get probability 1.</div>
</section>'''

ONEHOT = r'''<section class="unit" data-id="c04-s03-onehot" data-title="Labels as one-hot vectors">
  <h3 class="sub">Labels as one-hot vectors</h3>
  <figure>@@onehot@@
    <figcaption><b>Figure.</b> Four days labeled sunny, cloudy or rainy, as integer codes and as one-hot vectors.</figcaption>
  </figure>
  <p class="notes-only">Integer codes are compact, but they invent an order and distances that the classes do not have: "rainy minus sunny equals 2" means nothing. A one-hot vector has one entry per class, all zero except a 1 at the true class. It has the same length as the probability vector \(\mathbf p\), so the two can be compared entry by entry: the cross-entropy is \(-\sum_k y_k \ln p_k = -\ln p_c\), and the gradient uses \(\mathbf p - \mathbf y\), the same "prediction minus truth" as before. Libraries such as scikit-learn accept integer labels and do the one-hot step internally.</p>
  <div class="speaker">Ask: what is the one-hot vector of day 3? (0, 1, 0.)</div>
</section>'''

MATRIX = r'''<section class="unit" data-id="c04-s03-matrix" data-title="All examples at once">
  <h3 class="sub">All examples at once: the matrix form</h3>
  <figure>@@matrix@@
    <figcaption><b>Figure.</b> Shapes in softmax regression with \(n\) examples, \(d\) features and \(K\) classes (drawn with \(n = 6,\ d = 2,\ K = 3\)).</figcaption>
  </figure>
  <p class="notes-only">Stack the examples as the rows of \(X\) and the class weight vectors as the columns of \(W\). Then \(Z = XW + \mathbf 1\mathbf b^\top\) holds all \(n \times K\) scores at once, and the softmax of each row gives the probability matrix \(P\). With the one-hot labels stacked as rows of \(Y\), the gradient is \(\nabla_W L = \frac1n X^\top(P - Y)\), which has the shape of \(W\), and \(\nabla_{\mathbf b} L\) is the average of the rows of \(P - Y\). Each is one line of NumPy; the code at the end of this section uses exactly these lines.</p>
  <div class="speaker">Check shapes out loud: n by d times d by K gives n by K. The gradient has to have the shape of W, and it does.</div>
</section>'''

REGIONS = r'''<section class="unit" data-id="c04-s03-regions" data-title="Four classes, four regions">
  <h3 class="sub">Four classes, four regions</h3>
  <figure>@@regions@@
    <figcaption><b>Figure.</b> 200 points of four classes and the regions of softmax regression after 20 000 gradient-descent steps with \(\eta = 0.5\).</figcaption>
  </figure>
  <p class="notes-only">The model predicts the class with the largest score. Two classes \(j\) and \(k\) share an edge where \(z_j = z_k\), that is where \((\mathbf w_j - \mathbf w_k)^\top \mathbf x + (b_j - b_k) = 0\), a straight line. So the regions are convex polygons with straight edges. Here the final loss is 0.1034 and 95.5% of the points are classified correctly; the mistakes lie where neighboring blobs overlap, and no straight edges could avoid them.</p>
  <div class="speaker">Ask: could softmax regression separate a ring of one class around a blob of another? (No: every region is convex. Chapter 6 fixes that with hidden layers.)</div>
</section>'''

BINVSMULTI = r'''<section class="unit" data-id="c04-s03-binvsmulti" data-title="Two classes and many">
  <h3 class="sub">Two classes and many, side by side</h3>
  <figure>@@binvsmulti@@
    <figcaption><b>Figure.</b> Binary and multiclass logistic regression, row by row.</figcaption>
  </figure>
  <p class="notes-only">Every row has the same structure in both columns. The only real change is the output: one probability from the sigmoid, or \(K\) from the softmax. With \(K = 2\) the softmax reduces to the sigmoid of the difference of the two scores, so the left column is a special case of the right one.</p>
  <div class="speaker">Use this as the recap before the poll. Cover one column and ask the class to fill it in.</div>
</section>'''

teaching = [keep['head'], keep['glance'], keep['why'], PICTURE, keep['sigmoid'], keep['model'], NEURON, keep['sim1'],
            LIKELI, keep['loss'], keep['grad'], LOOP, WORKED, FIT, BOUND2D, keep['train'], BINMULTI, keep['softmax'],
            SOFTPIPE, keep['softsim'], ONEHOT, MATRIX, REGIONS, BINVSMULTI, keep['check'], keep['sum']]
a = U.span('c04-s03-head')[0]; b = U.span('c04-s03-sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]

# the moved paragraph goes after the softmax-regression cell
mp = U.get('c04-s03-morepy')
if MOVED and 'The loss starts at' not in mp:
    mp2 = mp.replace('</script></div>\n  <div class="speaker">', '</script></div>\n' + MOVED.group(0).replace(
        'uses the fact you saw in the simulation', 'uses the fact you saw in the softmax simulation') + '  <div class="speaker">', 1)
    assert mp2 != mp, 'morepy: insertion point not found'
    U.replace('c04-s03-morepy', mp2)

# meta: glossary and references
m = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
meta = json.loads(m.group(2))
meta['glossary'].update({
    'artificial neuron': 'A unit that computes a weighted sum of its inputs plus a bias and passes it through a fixed nonlinear function, such as the sigmoid.',
    'likelihood': 'The probability a model gives to the observed data, viewed as a function of the model parameters. For independent examples it is the product of their probabilities.',
    'log-likelihood': 'The logarithm of the likelihood: a sum over the examples instead of a product. Maximizing it gives the same parameters as maximizing the likelihood.',
    'softmax regression': 'Logistic regression for K classes: one linear score per class, turned into K probabilities by the softmax and trained with cross-entropy. Also called multinomial logistic regression.',
})
meta['references'] = [
    {'text': 'J. Watt, R. Borhani, A. Katsaggelos, Machine Learning Refined, 2nd ed., Cambridge University Press, 2020. Chapter 6 (Linear two-class classification) and Chapter 7 (Linear multi-class classification).'},
    {'text': 'C. M. Bishop, H. Bishop, Deep Learning: Foundations and Concepts, Springer, 2024. Chapter 5 (Single-layer networks: classification).'},
    {'text': 'I. Goodfellow, Y. Bengio, A. Courville, Deep Learning, MIT Press, 2016. Section 6.2.2 (Output units: sigmoid and softmax).', 'url': 'https://www.deeplearningbook.org/'},
    {'text': 'T. Hastie, R. Tibshirani, J. Friedman, The Elements of Statistical Learning, 2nd ed., Springer, 2009. Section 4.4 (Logistic regression).'},
    {'text': 'scikit-learn user guide: Linear models, logistic regression.', 'url': 'https://scikit-learn.org/stable/modules/linear_model.html'},
]
U.s = U.s[:m.start(2)] + '\n' + json.dumps(meta, indent=2, ensure_ascii=False) + '\n' + U.s[m.end(2):]
U.save()
print('4.3: units rewritten')
