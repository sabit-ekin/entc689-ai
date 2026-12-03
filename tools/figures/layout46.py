"""Section 4.6 in the Chapter 1 layout. The pictures come from the Deep Learning 2 deck (slides 138-149 and 151),
recreated with the section's own data. Keeps the overfitting simulation, both c4reg simulations, the poll, the Python
and the exercise. Replaces the hand-drawn one-weight figure by a computed one and adds: fits with three penalty
strengths, error against lambda with its bias-variance split, the valley that L2 turns into a bowl, weight decay step
by step, the three penalty regions (with the elastic net), choosing lambda by cross-validation, and a pointer to the
regularizers of Chapter 8 (deck slides 150 and 152-154 belong there).
Figures come from fig46.json (run fig46.py first).
Idempotent.    cd site && python3 ../tools/figures/layout46.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig46.json')))
PATH = 'lectures/ch04/06-regularization.html'
U = Units(PATH)
P = 'c04-s06-'
IDEMP = U.has(P + 'tradeoff')
def fill(s): return re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)

HEAD = r'''<section class="unit section-head" data-id="c04-s06-head" data-title="Regularization: ridge and lasso">
  <h2>Regularization: ridge and lasso</h2>
  <p>When a model has more flexibility than its data can pin down, the fix is not always a smaller model. Regularization keeps the flexible model and tells training to prefer its simpler solutions. This section covers the two weight penalties used everywhere, L2 (ridge) and L1 (the lasso), their mix, the elastic net, and how to choose their strength.</p>
  <div class="goals f"><b>After this section you can</b>
    <ul>
      <li>write a regularized objective and explain how its strength λ trades variance for bias,</li>
      <li>compute ridge regression in closed form and recognize it as weight decay in gradient descent,</li>
      <li>explain why an L1 penalty produces exact zeros,</li>
      <li>choose the strength λ by cross-validation.</li>
    </ul>
  </div>
  <div class="speaker">This is the first "what to do about a model that is too flexible" section. A penalty lowers variance and raises bias a little. Section 4.5 gave the tool for deciding how much. Chapter 8 adds the regularizers made for neural networks.</div>
</section>'''

IDEA = r'''<section class="unit" data-id="c04-s06-idea" data-title="A preference for simpler solutions">
  <h3 class="sub">A preference for simpler solutions</h3>
  <figure>@@fits@@
    <figcaption><b>Figure.</b> The same degree-9 polynomial fitted to the same 15 points with three penalty strengths λ. Under each panel: the mean squared error (MSE) on the training points and on 400 new test points.</figcaption>
  </figure>
  <div class="eq f">$$ \class{sym-J}{J}(\class{sym-w}{\mathbf{w}}) = \underbrace{\class{sym-L}{L}(\mathbf{w})}_{\text{fit the data}} + \class{sym-lam}{\lambda}\,\underbrace{\class{sym-Om}{\Omega}(\mathbf{w})}_{\text{stay simple}} $$</div>
  <p class="notes-only">Many settings of the weights fit the training data about equally well. <dfn>Regularization</dfn> breaks the tie in favor of the simpler ones. Training no longer minimizes the data loss \(L\) alone but the objective \(J\) above: \(\Omega\) is a penalty that grows with the complexity of the model, and \(\lambda \ge 0\) sets how much it counts. \(\lambda = 0\) means fit only; a very large \(\lambda\) means simplicity only.</p>
  <p class="notes-only">The figure shows all three regimes on the data of the code at the end of this section: 15 noisy samples of \(\sin(2\pi x)\) and a polynomial of degree 9, with the L2 penalty of the next pages. With \(\lambda = 10^{-8}\), practically no penalty, the curve passes close to every point and swings between them: training error 0.034, test error 3.196. With \(\lambda = 0.1\) it follows the sine wave: 0.131 and 0.143. With \(\lambda = 10\) it is too flat to follow anything: both errors are about 0.41 (0.412 and 0.415). The model has nine coefficients in every panel; only the penalty changed.</p>
  <p class="notes-only">"Simple" needs a definition, and each choice of \(\Omega\) is one. The two classical choices measure the size of the weights, on the grounds that a function built from small weights changes gently with its inputs: the wild curve on the left needs a weight vector of length about 97, the one in the middle about 2.3. Other methods express the preference without a penalty term: stopping training early, injecting noise, or adding training examples. Chapter 8 covers them for neural networks. A useful working definition covers them all: regularization is any change to training that is meant to lower the error on new data, usually at the cost of a higher training error.</p>
  <div class="speaker">Show the left panel first and ask what is wrong: training error almost zero, test error 3.2. Then reveal the other two. Same model, same data, one knob. The equation is the knob.</div>
</section>'''

TRADEOFF = r'''<section class="unit" data-id="c04-s06-tradeoff" data-title="λ trades variance for bias">
  <h3 class="sub">λ trades variance for bias</h3>
  <figure>@@ucurve@@
    <figcaption><b>Figure.</b> Training and test error of the degree-9 fit, averaged over 500 training sets of 15 points, as λ falls from 100 to \(10^{-8}\) (left to right: the model may get more complex). The second view splits the test error into its three parts; \(\sigma^2 = 0.09\) is the noise variance.</figcaption>
  </figure>
  <p class="notes-only">This is the familiar picture of underfitting and overfitting, computed for the example of the previous page. On the left, with \(\lambda = 100\), the fits are nearly flat: the training error averages 0.55 and the test error 0.56. Moving right, the training error only falls, to 0.029 with almost no penalty. The test error falls to its lowest value, 0.14, near \(\lambda \approx 0.02\), and then climbs to 0.80. Left of the best value the model is too stiff (underfitting); right of it, the model fits the noise (overfitting).</p>
  <p class="notes-only">The second view explains the shape, using the equation under the figure. Draw many training sets from the same source and fit each one. The <b>variance</b> measures how much the fits differ from one training set to the next; the <b>squared bias</b> measures how far their average is from the truth; \(\sigma^2\) is the noise that no model can remove. Raising λ moves you left: bias up, variance down.</p>
  <figure class="notes-only">@@tradeoff@@
    <figcaption><b>Figure.</b> The same trade-off on log scales against λ itself. Left: training and test error for the single training set of the previous page. Right: the squared bias and the variance, averaged over the 500 training sets; the dashed curve is their sum plus \(\sigma^2\).</figcaption>
  </figure>
  <p class="notes-only">The log scales show what the linear one hides. Read the left panel from left to right. The training error only goes up: every increase of λ forbids some of the fits that were allowed before. The test error first falls, from 3.20 with almost no penalty to its lowest value, 0.135, near \(\lambda \approx 0.05\), and then rises again as the curve becomes too stiff. At \(\lambda = 100\) both are near 0.6, close to the error of a flat line through the sine wave: 0.5 from the wave plus 0.09 from the noise. Nothing below the noise level \(\sigma^2 = 0.09\) can be reached on new data.</p>
  <p class="notes-only">The right panel explains the shape. Draw many training sets from the same source and fit each one. The <b>variance</b> measures how much the fits differ from one training set to the next; the <b>squared bias</b> measures how far their average is from the truth. With a tiny λ the variance is 0.70 and the squared bias almost zero (0.0004): the fits are right on average but each one is wild. With \(\lambda = 100\) the variance has fallen to 0.006 and the squared bias has grown to 0.46. Their sum, plus the noise, is smallest near \(\lambda \approx 0.02\) (squared bias 0.006, variance 0.044, total 0.140). Section 4.12 derives this decomposition and its U-shape.</p>
  <div class="speaker">The picture they know from 4.5, with λ as the complexity knob: more λ means further left. First click: the test error split into bias², variance and noise. The question for the rest of the section: which penalty, and how do we find the bottom of the U without the test set?</div>
</section>'''

L2 = r'''<section class="unit" data-id="c04-s06-l2" data-title="L2: ridge regression">
  <h3 class="sub">L2: ridge regression</h3>
  <p class="f">Penalty: half the sum of the squared weights, \(\Omega(\mathbf{w}) = \tfrac12\lVert\mathbf{w}\rVert_2^2 = \tfrac12\sum_j w_j^2\).</p>
  <p class="f">For linear regression with \(L = \tfrac12\lVert \class{sym-X}{X}\mathbf{w} - \mathbf{y}\rVert^2\) the minimum has a formula. This is <dfn>ridge regression</dfn>:</p>
  <div class="eq f">$$ \mathbf{w}_{\text{ridge}} = (X^{\top}X + \lambda I)^{-1}X^{\top}\mathbf{y} $$</div>
  <p class="f">The only change from least squares (4.1) is \(\lambda I\). It shrinks the weights and makes the answer unique.</p>
  <p class="notes-only"><dfn>L2 regularization</dfn> adds \(\lambda\mathbf{w}\) to the gradient, since that is the derivative of \(\tfrac{\lambda}{2}\lVert\mathbf{w}\rVert^2\). Setting the gradient of \(J\) to zero for linear regression gives \(X^{\top}(X\mathbf{w} - \mathbf{y}) + \lambda\mathbf{w} = 0\), which is the ridge formula. As \(\lambda \to 0\) it becomes least squares; as \(\lambda \to \infty\) every weight goes to zero.</p>
  <ul class="notes-only">
    <li><b>Leave the bias out.</b> The intercept only shifts the output and does not make the function more wiggly, so it is not penalized. The code at the end of this section centers the columns, which takes care of it.</li>
    <li><b>Standardize first.</b> The penalty treats all weights alike, so features must be on the same scale (3.4). Otherwise a feature measured in millimeters is penalized differently from the same feature in meters.</li>
    <li><b>Mind the convention.</b> Some texts write the penalty without the factor ½, which doubles the effective λ. PyTorch's <code>weight_decay</code> and scikit-learn's <code>Ridge(alpha=...)</code> both match the formulas on this page.</li>
  </ul>
  <div class="speaker">Ask what happens to the ridge solution as λ goes to infinity (w goes to zero) and to zero (least squares). Then: why would least squares ever have no unique answer? The next slide shows it.</div>
</section>'''

VALLEY = r'''<section class="unit" data-id="c04-s06-valley" data-title="A valley becomes a bowl">
  <h3 class="sub">A valley becomes a bowl</h3>
  <div class="bench" data-widget="c4valley" data-title="Simulation · a valley becomes a bowl" data-sxx="@@v_sxx@@" data-sxy="@@v_sxy@@" data-syy="@@v_syy@@"></div>
  <figure class="notes-only">@@valley@@
    <figcaption><b>Figure.</b> The same two surfaces seen from above, as contour lines, with λ = 0.4 on the right. Without a penalty the minimum is a whole line; with an L2 penalty it is a single point.</figcaption>
  </figure>
  <p class="notes-only">Take 30 examples of a feature \(x_1\) with targets \(y \approx 2x_1\), and add a second feature \(x_2\) that is an exact copy of \(x_1\). The model \(w_1x_1 + w_2x_2 = (w_1 + w_2)\,x_1\) only depends on the sum of the two weights, so every pair with \(w_1 + w_2 = 1.95\), the least-squares slope for these data, fits equally well: (1.95, 0), (0.97, 0.97), and also (101.95, −100). The two columns of \(X\) are equal, \(X^{\top}X\) has no inverse, and the least-squares formula fails. Gradient descent still converges, but where it ends depends on where it started.</p>
  <p class="notes-only">Add the L2 penalty and the valley becomes a bowl. Among all pairs with the same sum, the penalty \(\tfrac12(w_1^2 + w_2^2)\) is smallest when the two weights are equal, and the bowl has a single bottom: \(w_1 = w_2 = 0.76\) for \(\lambda = 0.4\), well under half of 1.95, because the penalty also shrinks the sum. In matrix terms, \(X^{\top}X + \lambda I\) has every eigenvalue at least \(\lambda &gt; 0\), so it can always be inverted. Real data rarely contain exact copies, but strongly correlated features, or more features than examples, create the same long, flat valleys, and least squares then gives huge weights of opposite sign. This was the original motivation for ridge regression (Hoerl and Kennard, 1970).</p>
  <div class="speaker">Start at λ = 0 and turn the surface so the valley runs across the screen. Ask for the best pair. Most will say "about 1 and 1"; (101.95, −100) fits exactly as well. Then press "Add the penalty": the floor tilts up at both ends and one lowest point appears. The penalty breaks the tie toward small, equal weights.</div>
</section>'''

DECAY = r'''<section class="unit" data-id="c04-s06-decay" data-title="Weight decay">
  <h3 class="sub">Weight decay: L2 inside gradient descent</h3>
  <figure>@@decay@@
    <figcaption><b>Figure.</b> Left: gradient descent on two weights from the same start, with and without the L2 penalty (\(\eta = 0.25\), \(\lambda = 0.5\)); every second step is marked. Right: the first step with the penalty, enlarged.</figcaption>
  </figure>
  <p class="notes-only">Put the L2 gradient into a gradient step: \(\mathbf{w} - \class{sym-eta}{\eta}(\nabla L + \lambda\mathbf{w})\). Collecting the terms in \(\mathbf{w}\) gives the update in the figure, \(\mathbf{w} \leftarrow (1 - \eta\lambda)\,\mathbf{w} - \eta\,\nabla L(\mathbf{w})\). Each step first multiplies the weights by a number slightly below one, here \(1 - 0.25 \times 0.5 = 0.875\), and then takes the usual step. This is <dfn>weight decay</dfn>. It needs no formula for the minimum, so it works for any model trained by gradient descent, neural networks included.</p>
  <p class="notes-only">In the figure, plain gradient descent ends at the least-squares weights (1.42, 1.00). With weight decay it ends at the ridge weights (0.97, 0.81), exactly what the closed-form formula of the previous pages gives for the same data and λ. Weights that the data keep pushing up stay large. Weights the data do not care about fade away.</p>
  <p class="notes-only"><b>Adam is different.</b> With adaptive optimizers such as Adam, adding \(\lambda\mathbf{w}\) to the gradient is no longer the same as shrinking the weights directly, because the optimizer rescales the gradient. AdamW does the shrinking as a separate step (Loshchilov and Hutter; Section 7.6).</p>
  <div class="speaker">Right panel first: one step is "shrink, then step". Then the left panel: same start, two endpoints. The green end is the ridge solution; no formula was needed to get there.</div>
</section>'''

L1 = r'''<section class="unit" data-id="c04-s06-l1" data-title="L1: the lasso">
  <h3 class="sub">L1: the lasso</h3>
  <div class="ccards">
    <div class="ccard p-green"><b>L2: ridge</b>\(\Omega(\mathbf{w}) = \tfrac12\sum_j w_j^2\)<ul><li>shrinks every weight smoothly</li><li>lowers variance</li><li>rarely makes a weight exactly zero</li></ul>As a prior: Gaussian, peaked smoothly at 0</div>
    <div class="ccard p-purple f"><b>L1: lasso</b>\(\Omega(\mathbf{w}) = \lVert\mathbf{w}\rVert_1 = \sum_j |w_j|\)<ul><li>moves every weight toward zero by λ</li><li>sets small weights exactly to zero</li><li>selects features</li></ul>As a prior: Laplace, with a sharp peak at 0</div>
  </div>
  <figure class="notes-only">@@shrink@@
    <figcaption><b>Figure.</b> One weight, \(\lambda = 1\). Horizontal: the value \(\class{sym-a}{a}\) the weight would take without a penalty. Vertical: the value it takes with the penalty. L2 scales every weight by the same factor. L1 moves every weight toward zero by the same amount, and stops at zero.</figcaption>
  </figure>
  <p class="f">L1 sets small weights to <b>exactly</b> zero. The model becomes <dfn>sparse</dfn>: it selects features.</p>
  <p class="notes-only">The figure comes from the simplest possible case: one weight and the loss \(L(w) = \tfrac12(w - a)^2\), whose unpenalized minimum is \(w = a\). With the L2 penalty \(\tfrac{\lambda}{2}w^2\) the minimum moves to \(a/(1+\lambda)\). With the L1 penalty \(\lambda|w|\) it moves to \(a - \lambda\) if \(a &gt; \lambda\), to \(a + \lambda\) if \(a &lt; -\lambda\), and to exactly 0 in between. Take \(\lambda = 1\); the dots in the figure are the three rows of this table:</p>
  <div class="tw notes-only"><table class="tbl">
    <tr><th>Without penalty, \(a\)</th><th>With L2: \(a/(1+\lambda)\)</th><th>With L1: shift by \(\lambda\), or 0</th></tr>
    <tr><td>2</td><td>1</td><td>1</td></tr>
    <tr><td>0.5</td><td>0.25</td><td>0</td></tr>
    <tr><td>−3</td><td>−1.5</td><td>−2</td></tr>
  </table></div>
  <p class="notes-only">The difference is in the slope of the penalty near zero. The L2 penalty is flat at zero: its pull, \(\lambda w\), fades as the weight shrinks, so the weight gets small but never arrives. The L1 penalty pulls with the same force \(\lambda\) however small the weight is, so any weight whose data gradient is weaker than \(\lambda\) is pulled all the way to zero and held there.</p>
  <p class="notes-only">Linear regression with an L1 penalty is the <dfn>lasso</dfn> (least absolute shrinkage and selection operator, Tibshirani 1996), and <dfn>L1 regularization</dfn> in general is used when you believe that only a few of many features matter, or when you want a model that is easy to inspect. It has no closed-form solution, because \(|w|\) has a corner at zero; it is solved by iterative methods such as coordinate descent, which applies the rule of the table to one weight at a time.</p>
  <aside class="aside"><b>As a prior.</b> Read as a probability model (2.5), minimizing \(L + \lambda\Omega\) finds the most probable weights when the weights are assumed to come from a distribution centered at zero: a Gaussian for L2, a Laplace distribution for L1. The Laplace distribution has a sharp peak at zero, which is where the exact zeros come from.</aside>
  <div class="speaker">L2 recap on the left, then reveal L1. The key line is the second bullet: exact zeros. The notes have the one-weight picture (0.5 becomes 0.25 under L2 and exactly 0 under L1) if anyone asks why; the next figure shows it geometrically.</div>
</section>'''

SHAPES = r'''<section class="unit" data-id="c04-s06-shapes" data-title="Three penalty shapes">
  <h3 class="sub">Three penalty shapes</h3>
  <figure>@@regions@@
    <figcaption><b>Figure.</b> The weights each penalty allows within the same budget, and the same loss contours around the unpenalized minimum ✕. The solution, the blue dot, is where the smallest contour (blue) touches the region.</figcaption>
  </figure>
  <div class="eq f">$$ \text{elastic net:}\quad \Omega(\mathbf{w}) = \alpha\,\lVert\mathbf{w}\rVert_1 + (1-\alpha)\,\lVert\mathbf{w}\rVert_2^2 , \qquad 0 \le \alpha \le 1 $$</div>
  <p class="notes-only">Minimizing \(L + \lambda\Omega\) gives the same answer as minimizing \(L\) while keeping \(\Omega\) below some budget \(t\); a larger λ means a smaller budget. Each panel shades the region that budget allows. The circle of ridge has no corners, so the contact point is an ordinary point with both weights nonzero, here \((0.49, 0.87)\). The diamond of the lasso has corners on the axes, and the contours meet it first at the upper corner: \(w_1 = 0\) exactly. That is why L1 selects features; the next simulation lets you move the contours and see how often it happens.</p>
  <p class="notes-only">The <dfn>elastic net</dfn> mixes the two penalties with a weight \(\alpha\) (the figure uses \(\alpha = 0.5\)). Its region still has corners on the axes, so it can set weights to zero, but its sides bulge outward like a circle's. In this example its solution, \((0.37, 0.82)\), lies between the other two. The mix matters when features come in correlated groups: the lasso tends to keep one feature of a group and drop the others, more or less at random, while the elastic net keeps or drops the group together. scikit-learn's <code>ElasticNet</code> calls \(\alpha\) <code>l1_ratio</code> and puts a factor ½ on the squared term.</p>
  <div class="speaker">One panel per click. Ask before the lasso panel: where will the contours first touch a diamond? Then the elastic net as the compromise: corners, but rounded sides.</div>
</section>'''

CHOOSE = r'''<section class="unit" data-id="c04-s06-choose" data-title="Choosing λ by cross-validation">
  <h3 class="sub">Choosing λ by cross-validation</h3>
  <figure>@@cvlam@@
    <figcaption><b>Figure.</b> Five-fold cross-validation of the degree-9 ridge fit on the 15 points, for ten values of λ. Both axes are logarithmic. The band spans the five fold errors at each λ. The test error, faint and dashed, is shown only for comparison; in practice you would not have it.</figcaption>
  </figure>
  <p class="f">Cross-validation lands near the best λ, not exactly on it, and far from the disasters on the left.</p>
  <p class="notes-only">This is the recipe of Section 4.5 with λ as the hyperparameter. For each candidate value, fit on four folds, score on the fifth, rotate, and average. The band shows how much the five fold errors disagree. At \(\lambda = 10^{-8}\) they range from 0.76 to 171; at the chosen \(\lambda = 1\), from 0.09 to 0.57. With almost no penalty, a fold whose three validation points sit where the curve swings gives an enormous error. Their mean, the cross-validation error, is lowest at \(\lambda = 1\) (0.354). The test error is lowest at \(\lambda = 0.1\) (0.143) and is 0.252 at the chosen \(\lambda = 1\).</p>
  <p class="notes-only">So cross-validation did not find the best value, but it found a good one and avoided the disasters on the left, where the test error is more than ten times larger. With 15 points and three per fold this is about as noisy as a cross-validation can be; with more data the two curves agree much more closely. Search λ on a logarithmic grid, as here: what matters is its order of magnitude. The code at the end of this section computes every number of the figure.</p>
  <div class="speaker">Point at the wide gold band on the left first: one bad fold dominates the mean. Then the blue minimum against the rose one. Ask: is a factor of 10 in λ a big miss? Here it costs 0.25 against 0.14, compared with 3.2 without any penalty.</div>
</section>'''

BEYOND = r'''<section class="unit" data-id="c04-s06-beyond" data-title="Beyond weight penalties">
  <h3 class="sub">Beyond weight penalties</h3>
  <div class="ccards">
    ''' + card('p-blue', 'clock', 'Early stopping', 'stop training when the validation error turns up') + r'''
    ''' + card('p-teal', 'net', 'Dropout', 'switch off random units at every step') + r'''
    ''' + card('p-gold', 'image', 'Data augmentation', 'flip, crop and recolor the training images') + r'''
    ''' + card('p-purple', 'wave', 'Noise injection', 'add small noise to the inputs or the weights') + r'''
  </div>
  <figure class="f">@@dropout@@
    <figcaption><b>Figure.</b> Dropout: at every training step a different random set of units is switched off, here 2 of 5 in each hidden layer.</figcaption>
  </figure>
  <p class="f">All of them lower variance without shrinking the model. Section 8.1 covers them for neural networks.</p>
  <p class="notes-only">Weight penalties are the oldest regularizers and the only ones with a simple formula, but they are not the only way to prefer simpler solutions. Early stopping halts gradient descent before the weights grow large; for linear models it behaves much like an L2 penalty whose strength falls as training goes on. Dropout trains a network whose units are randomly switched off, so no unit can rely on any one other. Data augmentation adds transformed copies of the training examples, which tells the model what should not change its prediction. Noise injection adds small random perturbations; for linear regression, small noise on the inputs acts like an L2 penalty. Section 8.1 treats them for neural networks, where they matter most.</p>
  <div class="speaker">A pointer only. The common thread: each one makes it harder for the model to memorize the training set.</div>
</section>'''

summ = r'''<section class="unit" data-id="c04-s06-sum" data-title="Take-aways">
  <h3 class="sub">Take-aways</h3>
  <ul>
    <li class="f">Regularization keeps a flexible model and makes training prefer its simpler solutions: \(J = L + \lambda\Omega\). Raising λ trades variance for bias.</li>
    <li class="f">L2 shrinks all weights and makes the answer unique (ridge); in gradient descent it is weight decay.</li>
    <li class="f">L1 sets some weights exactly to zero (lasso) and so selects features. The elastic net mixes the two.</li>
    <li class="f">Choose λ on a logarithmic grid by cross-validation (4.5).</li>
    <li class="f"><b>Next section:</b> k-nearest neighbors, a classifier with no training at all.</li>
  </ul>
  <div class="speaker">Close the section: 4.5 gave the measuring tool, this section the first remedy for a model that is too flexible. Chapter 8 returns to regularization for neural networks: early stopping, dropout and data augmentation.</div>
</section>'''

g = lambda k: U.get(P + k)
teaching = [HEAD, g('glance'), IDEA, g('overfit'), TRADEOFF, L2, VALLEY, DECAY, L1, SHAPES, g('geo'), g('paths'), CHOOSE, BEYOND, g('check'), summ]
a = U.span(P + 'head')[0]; b = U.span(P + 'sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]

# the geometry simulation now follows the three-shapes figure; its notes say so instead of re-explaining the budget
geo_old = 'Minimizing \\(L + \\lambda\\Omega\\) gives the same answer as minimizing \\(L\\) while keeping \\(\\Omega\\) below some budget. The shaded region is that budget:'
geo_new = 'The simulation draws the lasso and ridge panels of the previous figure side by side. The shaded region is the budget:'
if geo_old in U.s: U.s = U.s.replace(geo_old, geo_new, 1)
else: assert IDEMP and geo_new in U.s

m = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
meta = json.loads(m.group(2))
meta['glossary']['weight decay'] = 'Shrinking every weight by a fixed fraction at each update step. For plain gradient descent it is the same thing as L2 regularization.'
meta['glossary']['elastic net'] = 'A penalty that mixes L1 and L2: it can set weights to zero, like the lasso, and treats groups of correlated features more steadily.'
U.s = U.s[:m.start(2)] + '\n' + json.dumps(meta, indent=2, ensure_ascii=False) + '\n' + U.s[m.end(2):]
U.save()
print('4.6: units rewritten' + (' (refresh)' if IDEMP else ''))
