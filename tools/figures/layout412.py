"""Section 4.12 in the Chapter 1 layout. The topics come from the Deep Learning 2 deck, slides 101-110 and 122-128, and the
Deep Learning 1 deck, slides 57-59, recreated with the section's running example (sin(2 pi x) plus noise 0.3).
Keeps both simulations (c4bv, c4lc), the decomposition with its derivation, both polls, the Python and the exercises.
Adds: four training sets with four different fits, the targets in palette colors, one slide each for high bias and high
variance (twenty fits, their average and the three error terms), variance against training-set size, the U-curve
computed from 2,000 training sets per degree, capacity in four model families, the curse of dimensionality as two bar
charts, the three diagnoses as bars with avoidable bias and gap marked, remedies as cards, and computed learning curves.
Figures and quoted numbers come from fig412.json (run fig412.py first).
Idempotent.    cd site && python3 ../tools/figures/layout412.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig412.json')))
PATH = 'lectures/ch04/12-bias-variance.html'
U = Units(PATH)
P = 'c04-s12-'
IDEMP = U.has(P + 'underfit')
def fill(s):
    s = re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)
    assert '@@' not in s
    return s

HEAD = r'''<section class="unit section-head" data-id="c04-s12-head" data-title="The bias–variance tradeoff">
  <h2>The bias–variance tradeoff</h2>
  <p>A model can be wrong on new data for three different reasons. It may be too rigid to follow the pattern. It may follow the accidents of the particular sample it was trained on. Or the labels may simply be noisy. This section separates the three, shows what moves each one, and ends with the practical version: how to tell from one training run which problem you have, and what to change.</p>
  <div class="goals f"><b>After this section you can</b>
    <ul>
      <li>write the expected squared test error as bias² + variance + noise and say what each term measures,</li>
      <li>spot high bias and high variance, and say how complexity, data and noise move each term,</li>
      <li>explain model capacity and the curse of dimensionality,</li>
      <li>diagnose underfitting and overfitting from the training and validation errors, and read a learning curve against training-set size.</li>
    </ul>
  </div>
  <div class="speaker">Section 3.5 showed the two error curves and named underfitting and overfitting. Today we open up the test error and see what it is made of. The rest of the section rests on one picture: many training sets, many fits.</div>
</section>'''

DRAWS = r'''<section class="unit" data-id="c04-s12-draws" data-title="One training set is one draw">
  <h3 class="sub">One training set is one draw</h3>
  <figure>@@draws@@</figure>
  <div class="eq f">$$ y = \class{sym-f}{f}(x) + \class{sym-eps}{\varepsilon}, \qquad \mathbb{E}[\varepsilon] = 0, \quad \operatorname{Var}[\varepsilon] = \class{sym-sig}{\sigma^2} $$</div>
  <p class="f">Is the average fit right? That is <dfn>bias</dfn>. How much do the fits disagree? That is <dfn>variance</dfn>.</p>
  <p class="notes-only">Your training set is a random sample, and a different sample would have given a different model. The figure repeats the study four times: draw a fresh training set \(\class{sym-D}{D}\) of \(\class{sym-n}{n} = 25\) examples, fit the same kind of model (a degree-3 polynomial), and keep its prediction \(\class{sym-yh}{\hat y_D(x)}\). The four fits differ from each other, and none of them is exactly the dashed curve.</p>
  <p class="notes-only">The equation is the assumption behind everything in this section. Each label is a fixed but unknown function \(f\) of the input, plus noise \(\varepsilon\) that averages to zero and has variance \(\sigma^2\). The noise stands for everything the features do not capture: measurement error, unrecorded causes, plain chance. A model trained on \(D\) is written \(\hat y_D\) to keep in view that it depends on the sample.</p>
  <p class="notes-only">In a real project you get one training set and you never see \(f\). You cannot tell from one fitted model whether you were unlucky with the sample or whether the model family is wrong. In a simulation you can: you choose \(f\), draw as many training sets as you like, and look at all the fits together. That is what the simulation on the next slide does.</p>
  <aside class="aside"><b>Scope.</b> The clean three-way split holds for regression with squared error. Classification behaves in a similar way, but its error does not split this neatly.</aside>
  <div class="speaker">Ask: if I gave each of you a different random sample of 25 points from the same process and you all fitted a curve, would you all get the same curve? No. How different? That depends on the model. That spread is the new idea today.</div>
</section>'''

MEANING = r'''<section class="unit" data-id="c04-s12-meaning" data-title="What each term means">
  <h3 class="sub">What each term means</h3>
  <figure>@@targets@@
    <figcaption><b>Figure.</b> The center of each target is the truth \(f(x)\). Each dot is the prediction of one model, trained on its own training set. Bias is how far the cloud sits from the center; variance is the size of the cloud.</figcaption>
  </figure>
  <p class="f"><b>Bias:</b> the average model is wrong. <b>Variance:</b> each model leans on its own sample. <b>Noise:</b> nobody can predict it.</p>
  <div class="tw notes-only"><table class="tbl">
    <tr><th>Term</th><th>The question it answers</th><th>What you see in practice</th><th>Typical cause</th></tr>
    <tr><td>Bias²</td><td>If I could average over endless training sets, would the answer be right?</td><td>Training error is already high. Retraining on new data gives the same mistakes.</td><td>The model family is too simple or too constrained for the pattern.</td></tr>
    <tr><td>Variance</td><td>How much does my answer depend on which sample I happened to get?</td><td>Training error is low, test error is much higher. Retraining on new data gives a visibly different model.</td><td>The model is flexible and the training set is small or noisy.</td></tr>
    <tr><td>Noise</td><td>How well could anyone do, knowing \(f\) exactly?</td><td>A floor that no model gets under.</td><td>Missing features, measurement error, chance.</td></tr>
  </table></div>
  <p class="notes-only">In a real project you throw one dart. One dart cannot tell you whether you aimed at the wrong place or were unlucky. The second half of this section gives the practical diagnosis, which compares training error with validation error instead of comparing many models.</p>
  <p class="notes-only">The noise term is called <dfn>irreducible noise</dfn> because no choice of model changes it. The only way to lower it is to change the problem: measure more carefully or add features that explain what is now treated as chance.</p>
  <div class="speaker">Reveal the targets one at a time. For each, ask which model from the simulation it looks like: the line is the gold target, degree 9 on 25 points is the blue one.</div>
</section>'''

UNDER = r'''<section class="unit" data-id="c04-s12-underfit" data-title="High bias: underfitting">
  <h3 class="sub">High bias: underfitting</h3>
  <figure>@@pile1@@</figure>
  <p class="f">Too simple for the pattern: every training set gives nearly the same wrong answer. Training and test error are both high.</p>
  <p class="notes-only">The bias term is \(\bigl(\mathbb{E}_D[\hat y_D(x)] - f(x)\bigr)^2\): it is large when the model class cannot represent \(f\), whatever the data. A straight line cannot bend into a sine wave, so its average over 2,000 training sets of 25 points still misses the curve, with bias² = @@b1@@. The lines agree with each other (variance @@v1@@), so retraining on new data would change almost nothing. The symptom you can see without knowing \(f\): the training error is already high (@@tr1@@) and the test error is barely higher (@@t1@@).</p>
  <p class="notes-only">Typical causes: a model that is too small, too much regularization (4.6), or features that do not carry the information the task needs. The figure shows the classic case, a linear model fitted to a nonlinear function.</p>
  <div class="speaker">The thin lines are almost on top of each other: low variance. The thick average is wrong: high bias. Ask: would 10 times more data help this model? No: the average line would stay where it is.</div>
</section>'''

OVER = r'''<section class="unit" data-id="c04-s12-overfit" data-title="High variance: overfitting">
  <h3 class="sub">High variance: overfitting</h3>
  <figure>@@pile9@@</figure>
  <p class="f">Flexible enough to follow the noise: each fit is shaped by its own sample. Training error is low, test error is much higher.</p>
  <p class="notes-only">The variance term is \(\mathbb{E}_D\bigl[(\hat y_D(x) - \mathbb{E}_D[\hat y_D(x)])^2\bigr]\): it is large when small changes in the training data cause large changes in the fit. A degree-9 polynomial has 10 coefficients for 25 points, so it bends to reach individual noisy labels, and each training set bends it differently. Averaged over 2,000 training sets the fits land on the curve (bias² = @@b9@@), but one by one they wander (variance = @@v9@@). The symptom: the training error (@@tr9@@) is far below the test error (@@t9@@), and even below the noise level 0.09, which no model can beat on new data.</p>
  <p class="notes-only">Typical causes: a model that is too complex for the amount of data, a small dataset, or too many parameters. The classic picture is a high-degree polynomial that passes through every training point.</p>
  <div class="speaker">Here the thin curves fly apart, but their average sits right on the dashed truth. Ask: what single change to the data would tighten this pile? (More points per training set.) That is the next slide.</div>
</section>'''

MOVES = r'''<section class="unit" data-id="c04-s12-moves" data-title="What moves each term">
  <h3 class="sub">What moves each term: more data</h3>
  <figure>@@moves@@</figure>
  <p class="f">More data cures variance. It does not cure bias.</p>
  <div class="tw notes-only"><table class="tbl">
    <tr><th>You change</th><th>Bias²</th><th>Variance</th><th>Noise</th></tr>
    <tr><td>A more flexible model</td><td>goes down</td><td>goes up</td><td>same</td></tr>
    <tr><td>More training data</td><td>about the same</td><td>goes down, roughly like \(1/n\)</td><td>same</td></tr>
    <tr><td>Noisier labels</td><td>same</td><td>goes up, in proportion to \(\sigma^2\)</td><td>goes up</td></tr>
  </table></div>
  <p class="notes-only">The figure uses 2,000 training sets for every setting. For the straight line the variance is @@v1n25@@ with 25 training points, @@v1n50@@ with 50, @@v1n100@@ with 100 and @@v1n200@@ with 200: it halves each time the data double, while its bias² stays at @@b1n@@. For the degree-9 polynomial the variance is @@v9n25@@, @@v9n50@@, @@v9n100@@ and @@v9n200@@. It falls faster than \(1/n\) at first, because 25 points barely pin down 10 coefficients, and then halves with each doubling as well. Doubling the noise from 0.3 to 0.6 at 25 points multiplies both variances by about four (to @@v1s6@@ for the line and @@v9s6@@ for degree 9) and leaves the line's bias where it was (@@b1s6@@).</p>
  <p class="notes-only">This is why large datasets matter most for flexible models. A flexible model has little bias to begin with, and data remove the variance that was holding it back. A rigid model gains almost nothing from the extra data, because its error was mostly bias.</p>
  <aside class="aside"><b>Why 1/n?</b> A fitted parameter is an average of noisy information from \(n\) examples, and the variance of an average falls like \(1/n\) (2.4).</aside>
  <div class="speaker">Both solid lines go down, the dashed gold line does not. Then ask: your model underfits; your manager offers to buy ten times more data. Good use of money?</div>
</section>'''

UCURVE = r'''<section class="unit" data-id="c04-s12-ucurve" data-title="The U-shaped curve">
  <h3 class="sub">The U-shaped curve</h3>
  <figure>@@ucurve@@</figure>
  <p class="f">This is the <dfn>bias–variance tradeoff</dfn>: too simple and bias dominates, too flexible and variance dominates.</p>
  <p class="notes-only">It is the U-shaped test-error curve from 3.5, now with an explanation. Each point is computed from 2,000 training sets of 25 points with noise 0.3. The expected test error by polynomial degree is @@T0@@ at degree 0, @@T1@@ at degree 1, @@T3@@ at degree 3, @@T5@@ at degree 5, @@T7@@ at degree 7, @@T9@@ at degree 9 and @@T10@@ at degree 10. The minimum is at degree @@best@@, with degrees 4 and 5 close behind. The left side of the U is steep, because a model that cannot represent the pattern pays a large bias; degree 2 adds nothing over degree 1 here because the sine wave is antisymmetric about its middle, so the even term does not help. The right side rises slowly at first and then faster, as each added parameter soaks up more noise.</p>
  <p class="notes-only">Where the minimum sits depends on the amount of data. With more training points the variance curve drops, so the minimum moves to the right: more data can afford a more flexible model.</p>
  <div class="box pit notes-only"><b>Not the whole story</b><p>The picture assumes that variance keeps rising as the model grows. For very large models trained in the usual way that is not always true. Section 8.2 shows what happens beyond the right edge of this plot, a second descent of the test error. The decomposition itself stays valid there.</p></div>
  <div class="speaker">Reveal bias, then variance, then the sum. Ask where the minimum moves with 10 times more data (variance curve drops, minimum moves right).</div>
</section>'''

CAPACITY = r'''<section class="unit" data-id="c04-s12-capacity" data-title="Model capacity">
  <h3 class="sub">Model capacity</h3>
  <figure>@@capacity@@</figure>
  <p class="f"><dfn>Model capacity</dfn> is the range of functions a model family can fit: the horizontal axis of the U-shaped curve. Every family has a knob for it.</p>
  <div class="tw notes-only"><table class="tbl">
    <tr><th>Model</th><th>Knob that raises capacity</th></tr>
    <tr><td>Polynomial regression</td><td>higher degree</td></tr>
    <tr><td>k-nearest neighbors (k-NN, 4.7)</td><td>smaller k</td></tr>
    <tr><td>Decision tree (4.8)</td><td>greater depth, smaller leaves</td></tr>
    <tr><td>Neural network (6.2)</td><td>more units, more layers</td></tr>
    <tr><td>Any model</td><td>weaker regularization (4.6)</td></tr>
  </table></div>
  <p class="notes-only">The figure fits the same 30 points with four families, each at a low setting (blue) and a high one (rose). Low capacity produces bias: the family does not contain anything close to \(f\). Capacity that is high for the amount of data produces variance: the family contains many functions that fit the training set equally well, and which one you get depends on the noise. A deep network sits at the high end. It has very little bias and, on a small dataset, potentially a great deal of variance.</p>
  <p class="notes-only">The number of parameters is a convenient proxy for capacity, and a rough one. The fourth panel makes the point: both curves are degree-12 polynomials with the same 13 coefficients, and only the strength of the penalty differs. What a trained model can actually represent also depends on the optimizer, on how long it trains and on regularization, which is why people speak of effective capacity. Section 8.2 shows a case where counting parameters gives the wrong prediction.</p>
  <div class="speaker">One panel per click. Ask for each which direction is "more flexible". k-NN is the one that trips people: k = 1 is the most flexible setting.</div>
</section>'''

CURSE = r'''<section class="unit" data-id="c04-s12-curse" data-title="The curse of dimensionality">
  <h3 class="sub">The curse of dimensionality</h3>
  <figure>@@curse@@</figure>
  <p class="f">With \(\class{sym-d}{d}\) features a fixed number of examples covers the space ever more thinly, and variance rises: the <dfn>curse of dimensionality</dfn>.</p>
  <p class="notes-only">The space a model must cover grows exponentially with the number of features. Ten cells per axis is \(10^d\) cells: 100 in two dimensions, ten billion in ten. To hold just 1 % of uniformly spread data, a cube-shaped neighborhood needs a side of \(0.01^{1/d}\) of the full range: @@side2@@ in 2 dimensions, @@side10@@ in 10 and @@side100@@ in 100. "Nearby" points are no longer near.</p>
  <p class="notes-only">Distances also stop discriminating. Among 500 random points in a unit cube, the farthest is about @@ratio2@@ times farther from a random query than the nearest in 2 dimensions; in 1,000 dimensions the ratio is @@ratio1000@@, so every point is roughly equally far away. Methods that rely on "the closest training examples", such as k-nearest neighbors (4.7) and kernel methods (4.10), lose their footing first.</p>
  <p class="notes-only">A third view uses volumes. The ball that just fits inside the unit cube has radius 1/2 and volume \(\dfrac{\pi^{d/2}}{\Gamma(d/2+1)}\,(1/2)^d\). It fills @@ball2@@ of the square in 2 dimensions, @@ball3@@ of the cube in 3 and only @@ball10@@ in 10: in high dimensions almost all the volume sits in the corners, near the boundary, far from the center.</p>
  <p class="notes-only">Real data are learnable in high dimensions because they are not spread uniformly. Images, speech and sensor records occupy a thin, lower-dimensional part of the space (5.7). Models that succeed there either are told the structure, as convolutional networks are (Chapter 9), or learn a representation in which the data are low-dimensional (6.2).</p>
  <div class="speaker">Do the 1 % cube on the board for d = 2: side 0.1. Then ask them to guess d = 100 before revealing the bar. The punchline: adding features without adding data makes the problem harder, not easier.</div>
</section>'''

TWO = r'''<section class="unit" data-id="c04-s12-two" data-title="From one training run: two numbers and a yardstick">
  <h3 class="sub">Two numbers and a yardstick</h3>
  <div class="eq f">$$ \underbrace{\class{sym-Etr}{E_{\text{train}}} - \class{sym-Etar}{E_{\text{target}}}}_{\text{avoidable bias}} \qquad\qquad \underbrace{\class{sym-Eva}{E_{\text{val}}} - E_{\text{train}}}_{\text{generalization gap (variance)}} $$</div>
  <figure>@@diag@@</figure>
  <p class="notes-only">After training you know the training error \(E_{\text{train}}\) and the validation error \(E_{\text{val}}\) (3.5). Add a yardstick: the error \(E_{\text{target}}\) you believe is achievable. The three cases in the figure read as follows.</p>
  <div class="tw notes-only"><table class="tbl">
    <tr><th>Training error</th><th>Validation error</th><th>Diagnosis</th></tr>
    <tr><td>high</td><td>high, close to training</td><td>underfitting (high bias)</td></tr>
    <tr><td>low</td><td>much higher</td><td>overfitting (high variance)</td></tr>
    <tr><td>near the target</td><td>close to training</td><td>a good fit</td></tr>
  </table></div>
  <p class="notes-only">"High" and "low" mean nothing without the yardstick. A training error of 10 % is excellent if the labels themselves are wrong 9 % of the time, and poor if a person gets 1 %. Good yardsticks are the noise floor when you can estimate it, human performance on the task, the best published result, or a strong simple baseline. The distance from the yardstick to the training error is the <dfn>avoidable bias</dfn>. The distance from the training error to the validation error is the <dfn>generalization gap</dfn>, and it is the visible trace of variance.</p>
  <p class="notes-only">The two differences are stand-ins for the bias and variance terms of the decomposition, and useful ones. A model with high bias cannot fit even its own training data, so the first difference is large. A model with high variance has fitted the accidents of its training data, which do not repeat in the validation data, so the second difference is large. Both can be large at once: a model that is too limited in one respect and too flexible in another has a high training error and a validation error that is higher still.</p>
  <div class="speaker">Underfitting and overfitting have the same validation error, 15 %, and opposite remedies. Only the training error and the target tell them apart.</div>
</section>'''

FIX = r'''<section class="unit" data-id="c04-s12-fix" data-title="What to do about each">
  <h3 class="sub">What to do about each</h3>
  <div class="ccards">
    ''' + card('p-gold', 'net', 'Underfitting: add capacity', '<ul><li>a larger or more flexible model</li><li>informative new features</li><li>weaker regularization</li><li>train longer</li></ul>', f=False) + r'''
    ''' + card('p-purple', 'filter', 'Overfitting: remove variance', '<ul><li>more data, or augmentation</li><li>stronger regularization</li><li>a smaller or simpler model</li><li>stop training earlier</li></ul>') + r'''
    ''' + card('p-rose', 'warn', 'Backfires', '<ul><li>more data for a biased model: no gain</li><li>a bigger model for an overfitted one: worse</li></ul>') + r'''
  </div>
  <p class="f">Diagnose first. Most remedies for one problem aggravate the other.</p>
  <div class="tw notes-only"><table class="tbl">
    <tr><th>Action</th><th>If the model underfits</th><th>If the model overfits</th></tr>
    <tr><td>Get more training data</td><td>does not help</td><td>helps</td></tr>
    <tr><td>Use a larger or more flexible model</td><td>helps</td><td>makes it worse</td></tr>
    <tr><td>Use a smaller or simpler model</td><td>makes it worse</td><td>helps</td></tr>
    <tr><td>Add informative features</td><td>helps</td><td>can help</td></tr>
    <tr><td>Strengthen regularization (4.6)</td><td>makes it worse</td><td>helps</td></tr>
    <tr><td>Train longer</td><td>helps while the loss still falls</td><td>makes it worse: stop earlier (7.3)</td></tr>
  </table></div>
  <p class="notes-only">A workable routine for a new model: first drive the training error down to the target, ignoring the validation error. That removes bias, and it also proves that the code, the data pipeline and the optimizer work. Then look at the gap and reduce it with data, regularization or a smaller model, checking that the training error does not drift back up. Fixing one thing at a time keeps you from changing three settings and not knowing which one mattered.</p>
  <p class="notes-only">Two rows deserve a comment. Adding features helps an underfitted model only if the features carry new information; adding irrelevant ones raises variance. And "more data" for an overfitted model includes data you manufacture: data augmentation (8.1) creates new training examples from the ones you have.</p>
  <div class="speaker">Show the first card, then ask the class for the remedies for overfitting before revealing the second. The rose card is the one people get wrong: more data does not fix bias.</div>
</section>'''

LC = r'''<section class="unit" data-id="c04-s12-lc" data-title="Learning curves against training-set size">
  <h3 class="sub">Learning curves against training-set size</h3>
  <figure>@@lc@@</figure>
  <p class="f">Training error rises with \(\class{sym-n}{n}\), validation error falls. Where and how they meet is the diagnosis.</p>
  <p class="notes-only">A <dfn>learning curve</dfn> in 7.3 had epochs on the horizontal axis and answered "should I keep training?". This one has the training-set size on the horizontal axis and answers "should I collect more data?". To draw it, train the model on, say, 10 %, 20 %, 40 % and 100 % of the training set and measure both errors each time. Each point in the figure is an average over 300 training sets of the running example.</p>
  <p class="notes-only">With high bias the two curves come together quickly and flatten at a level above your target. The straight line reaches a validation error of @@lc1@@ at 320 points, still @@lc1gap@@ above the noise floor: the model has learned everything it can represent, and more data only confirm it. With high variance the training error stays low, the validation error starts high and comes down slowly. The degree-8 polynomial goes from a validation error of @@lc8v12@@ at 12 points (off the chart) to @@lc8v320@@ at 320, where its training error is @@lc8t320@@: the two curves have nearly met at the noise floor. Extend the curves in your mind: if they are still converging, more data will keep lowering the validation error.</p>
  <div class="speaker">Reveal the right panel after discussing the left. The practical question is always: is the validation curve still falling at the right edge? If yes, data is a good investment.</div>
</section>'''

SIMPRED = r'''<section class="unit" data-id="c04-s12-simpred" data-title="Predict: two piles of fits">
  <h3 class="sub">Predict: two piles of fits</h3>
  <div data-widget="predict" data-answer="0" data-why="A line cannot bend, so every sample gives nearly the same wrong answer: high bias, low variance. A degree-9 polynomial can follow the noise of each sample: low bias, high variance.">
    <p class="pq">A straight line and a degree-9 polynomial are each fitted to 50 fresh training sets drawn from the same sine curve plus noise. Which description is right?</p>
    <ul>
      <li>The lines nearly coincide, but their average misses the curve. The degree-9 fits disagree with each other, but their average lies on the curve.</li>
      <li>The lines disagree with each other. The degree-9 fits nearly coincide.</li>
      <li>Both piles look the same. Only the training error differs.</li>
    </ul>
  </div>
  <div class="speaker">Take a quick vote, then go to the next slide and check it with the simulation: degree 1, Draw 50; then degree 9, Draw 50.</div>
</section>'''
SIM = r'''<section class="unit" data-id="c04-s12-sim" data-title="Simulation: many training sets, many fits">
  <h3 class="sub">Many training sets, many fits</h3>
  <div class="bench reveal-target" data-widget="c4bv" data-title="Playground · Bias and variance"></div>
  <p class="notes-only">Press <b>New training set</b> a few times and watch a new blue fit join the pile, then press <b>Draw 50</b>. With the starting settings (degree 1, 25 points, noise 0.3) the bars settle near 0.20 for bias² and 0.007 for variance: the lines agree and are wrong together. Move the degree to 9. Bias² drops to almost nothing and variance grows about tenfold, to roughly 0.07. The lower panel shows the three terms for every degree at once, computed from 150 training sets per degree. Then try the other two sliders: more training points squeeze the pile together, more noise spreads it out, and neither one moves the average of the lines.</p>
  <div class="speaker">Start at degree 1 and click "New training set" five times, slowly. Then "Draw 50". Ask what the bold average is doing. Move to degree 3 (both small), then 9 (average on the curve, pile wide). Then at degree 9 raise n from 25 to 80 and watch the pile tighten.</div>
</section>'''

LCSIM = r'''<section class="unit" data-id="c04-s12-lcsim" data-title="Simulation: learning curves">
  <h3 class="sub">Two models, one growing dataset</h3>
  <div class="bench" data-widget="c4lc" data-title="Playground · Learning curves against training-set size"></div>
  <p class="notes-only">Both panels use data from the sine curve of the first simulation in this section, the same setting as the figure above, now with sliders. The left model is a straight line. Its two curves meet almost at once and stay about 0.19 above the noise floor, however many points you add. The right model is a polynomial. At small \(n\) its training error is close to zero and its validation error is off the chart; as \(n\) grows the two approach each other and both head for the noise floor. Press <b>Grow the training set</b> to watch the fits change, then raise the degree of the complex model and see the gap at small \(n\) widen. Which model gains more when the training set grows from 20 to 320 points?</p>
  <div class="speaker">Press "Grow the training set". Narrate: the line never improves, the polynomial keeps improving. Then set the complex degree to 10 and repeat: the same picture, shifted right. More capacity needs more data.</div>
</section>'''

g = lambda k: U.get(P + k)
teaching = [HEAD, g('glance'), DRAWS, SIMPRED, SIM, g('decomp'), MEANING, UNDER, OVER, MOVES, UCURVE, CAPACITY, CURSE, TWO, FIX, LC,
            LCSIM, g('check'), g('check2'), g('sum')]
a = U.span(P + 'head')[0]; b = U.span(P + 'sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]
U.save()
print('4.12: units rewritten' + (' (refresh)' if IDEMP else ''))
