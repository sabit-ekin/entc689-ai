"""Section 4.9 in the Chapter 1 layout. The pictures come from the Supervised Machine Learning deck, slides 124-140
(random forests and XGBoost), recreated with the section's own data. Keeps the forest and boosting simulations, the
four-point boosting example, the poll, the Python and the exercise. Adds: why one tree is not enough (cards), the variance
of an average as curves, five trees voting on one query, the bootstrap as an animation (c4bagwalk), rows and columns as
the two sources of randomness, the algorithm as a flowchart, measured bias and variance of a tree, bagging and a forest,
the settings as cards, impurity against permutation importance, when to use a forest, parallel against sequential,
the boosting example drawn, the XGBoost objective, why XGBoost is popular, and the comparison table of slide 140.
Figures and quoted numbers come from fig49.json (run fig49.py first).
Idempotent.    cd site && python3 ../tools/figures/layout49.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig49.json')))
PATH = 'lectures/ch04/09-ensembles.html'
U = Units(PATH)
P = 'c04-s09-'
IDEMP = U.has(P + 'whynot')
def fill(s):
    s = re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)
    assert '@@' not in s
    return s

HEAD = r'''<section class="unit section-head" data-id="c04-s09-head" data-title="Random forests and gradient boosting">
  <h2>Random forests and gradient boosting</h2>
  <p>One decision tree is unstable. Many trees combined are among the most accurate models we have for tables of data. This section covers the two ways to combine them: grow many trees independently and let them vote, or add small trees one after another, each fixing what the previous ones got wrong.</p>
  <div class="goals f"><b>After this section you can</b>
    <ul>
      <li>explain why averaging reduces variance, and why correlation limits the benefit,</li>
      <li>describe the bootstrap, the two sources of randomness in a random forest and the out-of-bag error,</li>
      <li>read feature importances with their caveats, and say when a forest is a good choice,</li>
      <li>carry out one boosting stage on residuals, say what XGBoost adds, and choose between a forest and boosting.</li>
    </ul>
  </div>
  <div class="speaker">Link back to the last slides of 4.8: trees are unstable. Today we use that instability instead of fighting it.</div>
</section>'''

WHYNOT = r'''<section class="unit" data-id="c04-s09-whynot" data-title="Why not a single tree?">
  <h3 class="sub">Why not a single tree?</h3>
  <div class="ccards">
    ''' + card('p-rose', 'warn', 'One deep tree', '<ul><li>low bias: it can follow almost any boundary</li><li><b>high variance</b>: a small change in the data gives a different tree</li><li>sensitive to noisy labels</li></ul>', f=False) + r'''
    ''' + card('p-green', 'cluster', 'Many different trees', '<ul><li>train many trees on different samples of the data</li><li>force them to disagree</li><li>average their errors away: <b>variance falls</b>, bias stays about the same</li></ul>') + r'''
  </div>
  <p class="f">An <dfn>ensemble</dfn> combines the predictions of many models. A <dfn>random forest</dfn> is an ensemble of decision trees.</p>
  <p class="notes-only">Section 4.8 ended with two trees grown on two resamples of the same sixty points that asked different first questions. That is what high variance means: the model depends a lot on which sample of data it happened to see. A deep tree also has low bias, because with enough leaves it can follow almost any boundary. Low bias and high variance is exactly the situation in which averaging helps. Ask one person to guess the weight of an ox and the guess may be far off; average the guesses of a crowd and the errors largely cancel. An ensemble does the same with models.</p>
  <div class="speaker">Ask the class what they would do with a hundred unreliable trees. Someone will say "let them vote". That is the section.</div>
</section>'''

CROWD = r'''<section class="unit" data-id="c04-s09-crowd" data-title="Why averaging helps">
  <h3 class="sub">Why averaging helps, and where it stops</h3>
  <div class="eq">$$ \operatorname{Var}\Bigl(\tfrac1n\sum_{b=1}^{n} \hat y_b\Bigr) = \class{sym-rho}{\rho}\,\class{sym-sig}{\sigma^2} + \frac{(1-\rho)\,\sigma^2}{n} $$</div>
  <figure>@@avg@@
    <figcaption><b>Figure.</b> The variance of an average of \(n\) models, each with variance \(\sigma^2 = 1\), for four values of the correlation \(\rho\) between them. Dashed: the floor \(\rho\sigma^2\).</figcaption>
  </figure>
  <p class="notes-only">Average \(n\) predictions that each have variance \(\sigma^2\) and pairwise correlation \(\rho\). Independent models (\(\rho = 0\)) give \(\sigma^2/n\): fifty models leave @@v50_0@@ of the variance. Correlated models leave a floor that more models cannot remove: with \(\rho = 0.3\), fifty models still leave @@v50_3@@, and with \(\rho = 0.6\) they leave @@v50_6@@. Here "variance" means how much a model's prediction at a fixed input changes when the training set is replaced by another sample from the same source (the idea is developed in 4.12).</p>
  <p class="notes-only">The formula tells us what to engineer: many models (large \(n\)) that are as different from each other as possible (small \(\rho\)), without making each one much worse. Averaging does not change the bias: copies of the same kind of model are wrong in the same way on average, and averaging only removes the part of the error that differs from model to model.</p>
  <div class="speaker">The independent curve shows first; each click adds a more correlated one. At rho = 1 all models are identical and averaging does nothing. Point at the dashed floors.</div>
</section>'''

VOTE = r'''<section class="unit" data-id="c04-s09-vote" data-title="A forest votes">
  <h3 class="sub">A forest: many trees, one vote</h3>
  <figure>@@vote@@
    <figcaption><b>Figure.</b> The three stages of a random forest. Five deep trees, each grown on a different resample of the same sixty points, classify the same query (gold circle); the dashed tile stands for the rest of the \(B\) trees. Shaded: the class each tree predicts in each region.</figcaption>
  </figure>
  <p class="f">Classes: majority vote. Numbers: average of the trees.</p>
  <p class="notes-only">Each tree sees a different sample of the data (here @@vu@@ distinct points of the sixty; larger marks were drawn more than once), and at every split it may look at only one of the two features, chosen at random. So the five trees differ: they have @@vleaves@@ leaves, their regions disagree near the boundary, and on the query @@vqA@@ say class A and @@vqB@@ say class B. Their majority is class A. A real forest has hundreds of trees, and all of them vote. For regression the trees' numbers are averaged instead of counted.</p>
  <div class="speaker">The training set shows first, then the trees, then their votes. Name the three stages on the left: bootstrap, grow, aggregate. Ask why tree 1 disagrees: its sample missed some of the points near the query.</div>
</section>'''

BAGGING = r'''<section class="unit" data-id="c04-s09-bagging" data-title="Bagging">
  <h3 class="sub">Bagging: bootstrap samples, one tree each</h3>
  <div class="bench" data-widget="c4bagwalk" data-title="Explainer · Drawing a bootstrap sample"></div>
  <p class="f"><dfn>Bagging</dfn> = bootstrap aggregating. About 63.2% of the rows are drawn; the rest are <dfn>out-of-bag</dfn>.</p>
  <p class="notes-only">We have one training set, not fifty. A <dfn>bootstrap sample</dfn> fakes a new one: draw \(n\) points from the \(n\) training points <em>with replacement</em>. Some points are drawn twice or more, others not at all. Bagging trains one model per bootstrap sample, then lets the models vote (classification) or averages them (regression). The strip at the bottom of the animation grows by one sample, one tree, every time you press New sample.</p>
  <p class="notes-only">How many distinct points does a sample hold? The chance that a given point is missed by all \(n\) draws is \((1 - 1/n)^n\). For \(n = 10\) that is 0.349, so on average 65.1% of the rows are drawn; as \(n\) grows it tends to \(e^{-1} \approx 0.368\), so about 63.2% of the points appear at least once. For \(n = 100\) the exact value is 0.634. The rows a tree never saw are its out-of-bag rows, about 37% of the data, and they come back on the settings page.</p>
  <p class="notes-only">The trees in a bagged ensemble are grown deep and are not pruned. Each one overfits its own sample, and the vote averages the overfitting away.</p>
  <div class="speaker">Let the animation run once. Then press New sample a few times: each press adds a sample and its tree to the strip, and the average settles near 65%. Ask: which rows can be used to test this tree for free?</div>
</section>'''

RANDOM = r'''<section class="unit" data-id="c04-s09-random" data-title="Two sources of randomness">
  <h3 class="sub">Two sources of randomness: rows and columns</h3>
  <figure>@@random@@
    <figcaption><b>Figure.</b> Left: each tree trains on a bootstrap sample of the rows. Right: each split of each tree may choose only among \(\class{sym-mf}{m}\) features drawn at random.</figcaption>
  </figure>
  <p class="f">Typical choices: \(m = \sqrt{d}\) for classification, \(m = d/3\) for regression, where \(d\) is the number of features.</p>
  <p class="notes-only">Bagged trees are still alike: if one feature is very strong, every tree splits on it first, and their errors are correlated. Restricting each split to a random subset of the features breaks that habit. In the variance formula this trades a small increase in \(\sigma^2\) (each tree is a little worse) for a large decrease in \(\rho\) (the trees are much less alike), and the average wins. With \(m = d\) a forest is plain bagging; with \(m = 1\) every split uses a random feature, which gives very diverse but quite weak trees. In the figure, @@rdrawn@@ of the ten rows are drawn and @@rout@@ are out-of-bag.</p>
  <div class="speaker">Ask: what is a forest with m = d? Plain bagging. With m = 1? Very diverse trees, each quite weak.</div>
</section>'''

FOREST = r'''<section class="unit" data-id="c04-s09-forest" data-title="The random forest algorithm">
  <h3 class="sub">The random forest algorithm</h3>
  <figure>@@flow@@</figure>
  <div class="box def notes-only"><b>Definition · Random forest</b>
    <p>(1) Draw a bootstrap sample of the \(n\) training rows. (2) Grow a decision tree on it, but at <em>every split</em> choose the best split among only \(m\) features picked at random. (3) Grow the tree deep, without pruning, and store it. Repeat for \(b = 1,\dots,B\). Predict by majority vote (classification) or by averaging (regression).</p>
  </div>
  <p class="notes-only">Here \(\hat y^{(b)}(\mathbf{x})\) is the prediction of tree \(b\): one of the \(K\) classes \(1, \dots, K\) for classification, a number for regression. The indicator \(\mathbf{1}\{\cdot\}\) is 1 when the condition inside holds and 0 otherwise, so the sum counts the trees that vote for class \(k\), and \(\arg\max_k\) picks the class with the most votes. Prediction comes only after all \(B\) trees are grown. The trees are grown independently of each other, so they can be trained in parallel on many processor cores. Growing them deep (no pruning) keeps each tree's bias low; the averaging takes care of the variance.</p>
  <div class="speaker">Walk through steps 1 to 3, then point at the loop: the only thing that changes from tree to tree is the random sample of rows and the random features at each split. Then the two rules on the right, classification first.</div>
</section>'''

FORESTPRED = r'''<section class="unit" data-id="c04-s09-forestpred" data-title="Predict: one tree vs a forest">
  <h3 class="sub">Predict: one tree against a forest</h3>
  <div data-widget="predict" data-answer="2" data-why="On the starting data the first tree scores 79.2% on held-out points and the vote of 25 trees scores 92.0%. The trees err in different places, and the vote cancels many of those errors.">
    <p class="pq">Every tree in the forest is trained on a resampled copy of the same 140 points. Compared with one of its trees, the vote of 25 trees on held-out points is…</p>
    <ul><li>about the same: they saw the same data</li><li>worse: each tree saw less data</li><li>clearly better</li></ul>
  </div>
  <div class="speaker">Take a quick vote by show of hands, then go to the next slide and check with the simulation.</div>
</section>'''
FORESTSIM = r'''<section class="unit" data-id="c04-s09-forestsim" data-title="Simulation: one tree vs a forest">
  <h3 class="sub">Simulation: one tree against a forest</h3>
  <div class="bench reveal-target" data-widget="c4forest" data-title="Playground · One tree vs a random forest"></div>
  <p class="notes-only">Left: the jagged regions of the first tree. Right: the vote of the first \(B\) trees, shaded by how strongly they agree. Slide \(B\) from 1 upward: the boundary smooths out and the held-out accuracy climbs, then levels off. It does not come back down, which is why the number of trees is the easiest hyperparameter in machine learning. The out-of-bag tile is computed from the training set only; compare it with the held-out accuracy. The three small panels show which points each of the first three trees was trained on. Untick the box to switch off the random feature choice and see plain bagging.</p>
  <div class="speaker">Set B = 1, then 2 (ties go to class 0, so an even vote can dip), then sweep to 50. Point at the plateau in the chart.</div>
</section>'''

BIASVAR = r'''<section class="unit" data-id="c04-s09-biasvar" data-title="Why forests work">
  <h3 class="sub">Why forests work: the variance falls</h3>
  <figure>@@biasvar@@
    <figcaption><b>Figure.</b> Squared bias and variance of the predictions at 300 test points, measured over @@bv_reps@@ training sets of @@bv_n@@ points each (a regression problem with six features). Smaller is better.</figcaption>
  </figure>
  <p class="f">Variance falls from @@bt_v@@ (one tree) to @@bb_v@@ (bagging) and @@br_v@@ (forest). The squared bias moves much less: @@bt_b@@, @@bb_b@@, @@br_b@@.</p>
  <p class="notes-only">The experiment repeats the whole training procedure on @@bv_reps@@ fresh training sets drawn from the same source, \(y = 3\sin(\pi x_1) + 2.5x_2^2 + 1.5x_3 + x_4x_5 + \varepsilon\) with noise variance 1 and a sixth feature that is a near copy of \(x_1\). At each test point, the <em>variance</em> is how much the @@bv_reps@@ predictions scatter, and the <em>squared bias</em> is how far their average lies from the true value; both are averaged over the test points (Section 4.12 treats this decomposition in general). Each ensemble has @@bv_B@@ trees grown until a leaf holds 2 points or fewer; the forest tries \(m = 2\) of the 6 features per split.</p>
  <p class="notes-only">Bagging removes most of the variance of a single tree. The forest's random feature choice removes more, but it also makes each tree a little worse, so its bias rises: on this problem bagging and the forest end with nearly the same total error. On data with many correlated features, where bagged trees all split on the same strong feature, the forest's advantage is larger. The usual summary holds in the measurements: one tree has low bias and high variance, bagging lowers the variance, the forest lowers it most.</p>
  <div class="tw notes-only"><table class="tbl"><tr><th>Model</th><th>Squared bias</th><th>Variance</th></tr><tr><td>One deep tree</td><td>@@bt_b@@ (low)</td><td>@@bt_v@@ (high)</td></tr><tr><td>Bagged trees</td><td>@@bb_b@@ (low)</td><td>@@bb_v@@ (medium)</td></tr><tr><td>Random forest</td><td>@@br_b@@ (low)</td><td>@@br_v@@ (lowest)</td></tr></table></div>
  <div class="speaker">The single tree shows first, then bagging, then the forest. Point at the orange part shrinking while the gray part barely moves.</div>
</section>'''

HYPER = r'''<section class="unit" data-id="c04-s09-hyper" data-title="Settings that matter">
  <h3 class="sub">The settings that matter</h3>
  <div class="ccards">
    ''' + card('p-green', 'bars', 'Number of trees B', 'more helps until accuracy levels off<br><code>n_estimators</code>') + r'''
    ''' + card('p-blue', 'filter', 'Features per split m', 'smaller: more diverse, weaker trees<br><code>max_features</code>') + r'''
    ''' + card('p-gold', 'ruler', 'Tree size', 'limits on depth and leaf size<br><code>max_depth</code>, <code>min_samples_leaf</code>') + r'''
    ''' + card('p-purple', 'copy', 'Bootstrap', 'bagging, with a free out-of-bag score<br><code>bootstrap</code>, <code>oob_score</code>') + r'''
  </div>
  <p class="f">A forest is kept from overfitting by limits on its trees, not by a penalty term in a loss.</p>
  <p class="notes-only">The names on the cards are scikit-learn's. Each tree leaves out about 37% of the training points, so every training point has many trees that never saw it. Scoring each point with those trees only gives the <dfn>out-of-bag error</dfn>: it behaves like a validation score without setting any data aside. The number of trees is the easiest setting: more trees cost time and memory but do not hurt accuracy, so a forest does not overfit by having too many trees. The number of features per split matters most for accuracy; the limits on tree size matter most on small or noisy datasets.</p>
  <div class="speaker">One card per click. Ask which setting you could simply set large and forget (the number of trees).</div>
</section>'''

IMPSCORES = r'''<section class="unit" data-id="c04-s09-impscores" data-title="Feature importance: two scores">
  <h3 class="sub">Feature importance: two scores</h3>
  <div class="ccards">
    ''' + card('p-teal', 'bars', '1. Gini (impurity) importance', 'Add up the impurity removed by every split on feature \\(j\\), in every tree:<div class="eq">$$ \\text{Imp}(j) = \\sum_{\\text{splits on } j} \\Delta\\,\\text{impurity} $$</div>Built in, computed on the training data.', f=False) + r'''
    ''' + card('p-purple', 'cycle', '2. Permutation importance', '<ol><li>shuffle column \\(j\\) of held-out data</li><li>measure the drop in accuracy</li></ol>A big drop: the model relies on \\(j\\).') + r'''
  </div>
  <p class="notes-only">A forest is no longer readable like one tree, but it can still report a <dfn>feature importance</dfn> for each input column. The <b>Gini importance</b> (also called impurity importance or mean decrease in impurity) comes for free while the trees grow. Each split on feature \(j\) lowers the Gini impurity \(G\) of 4.8; weighted by the number of training rows \(n\) that reach the node and its two children, the decrease is \(\Delta\,\text{impurity} = n_t G_t - n_L G_L - n_R G_R\). Summing these decreases over every split on \(j\) in every tree, and dividing by the total over all features, gives scores that add up to 1.</p>
  <p class="notes-only"><dfn>Permutation importance</dfn> asks the model directly. Shuffle one column of held-out data, which breaks its link to the label while keeping its values, and measure how much the accuracy drops. Average over a few shuffles. A feature the model ignores costs nothing when shuffled.</p>
  <div class="speaker">Two definitions, one per card. The next slide computes both on the same forest and shows where they disagree.</div>
</section>'''

IMPORTANCE = r'''<section class="unit" data-id="c04-s09-importance" data-title="Feature importance">
  <h3 class="sub">Which features matter? Importance and its caveats</h3>
  <figure>@@imp@@
    <figcaption><b>Figure.</b> Both scores, computed from one forest of 100 trees. The label depends on \(x_1\) and \(x_3\); \(x_2\) is a noisy copy of \(x_1\); \(x_4\) and \(x_5\) are pure noise.</figcaption>
  </figure>
  <p class="f">Gini importance rewards the noise \(x_4\) and splits credit between copies; permutation importance does not.</p>
  <p class="notes-only">The Gini importances are @@i1@@, @@i2@@, @@i3@@, @@i4@@ and @@i5@@. They are computed on training data, so a noise feature with many distinct values (\(x_4\)) still collects credit from splits that only fit noise, while a 0/1 noise feature (\(x_5\)) has few splits to offer. Shuffling each column of 2,000 held-out rows lowers the accuracy (from @@i_base@@) by @@p1@@, @@p2@@, @@p3@@, @@p4@@ and @@p5@@: the noise features drop to almost nothing.</p>
  <div class="box pit notes-only"><b>Pitfall · Importance is not explanation</b>
    <p>Two correlated features share their importance, so each can look weaker than it is: shuffle \(x_2\) and the forest simply uses \(x_1\). Neither score says anything about cause and effect. Read them as "how much does this model rely on this column", not "how much does this quantity influence the outcome".</p>
  </div>
  <div class="speaker">Point at x4: pure noise, yet a tenth of the Gini importance. Example for the pitfall: height in centimeters and height in inches as two features.</div>
</section>'''

WHENRF = r'''<section class="unit" data-id="c04-s09-whenrf" data-title="When to use a forest">
  <h3 class="sub">When to use a random forest</h3>
  <div class="ccards">
    ''' + card('p-green', 'check', 'Strengths', '<ul><li>strong results with default settings</li><li>nonlinear patterns and interactions</li><li>robust to noise; no scaling needed</li></ul>', f=False) + r'''
    ''' + card('p-rose', 'warn', 'Weaknesses', '<ul><li>harder to interpret than one tree</li><li>slower to train and predict than one tree</li><li>large in memory: hundreds of deep trees</li></ul>') + r'''
  </div>
  <figure class="f" style="margin:0">@@rfchips@@</figure>
  <div class="ccards f" style="margin:.6em 0 0">''' + card('p-gold', None, 'If in doubt, try a random forest.', '', f=False) + r'''</div>
  <p class="notes-only">Use a forest when the data is a table, the patterns are nonlinear, you want a strong first model with feature importances, and you have little time for feature engineering. A forest inherits the comforts of trees: units and monotone rescaling of a feature do not matter, numeric and categorical features can sit side by side, and interactions are found automatically. Its costs are the ones of having many trees: the model cannot be drawn as one flowchart, training and every prediction run through all \(B\) trees, and the stored trees can take a lot of memory. Typical uses are credit scoring, fraud detection, medical risk scores and churn prediction, wherever the data comes as rows and columns.</p>
  <div class="speaker">For tabular project data, a forest is the first baseline to report.</div>
</section>'''

SEQ = r'''<section class="unit" data-id="c04-s09-seq" data-title="Parallel or sequential">
  <h3 class="sub">Parallel or sequential: bagging and boosting</h3>
  <figure>@@seq@@
    <figcaption><b>Figure.</b> Bagging grows deep trees side by side and votes or averages. Boosting grows small trees one after another; each one is trained on the errors of the sum so far, and the result is a weighted sum of the trees.</figcaption>
  </figure>
  <p class="f">Bagging: deep trees side by side. <dfn>Boosting</dfn>: small trees in turn, each fitted to the errors so far.</p>
  <p class="notes-only">The two families differ in almost every respect. Forest trees are deep, independent and equally important; any one of them is a reasonable model, and averaging them lowers the variance. Boosted trees are shallow (often a few levels), each depends on all the ones before it, and no single one is a good model: the sum is. Each new tree removes part of the remaining error, so boosting lowers the bias first. Each tree's contribution is scaled down by a <em>learning rate</em> and trained on a random subsample of the rows, and these two choices lower the variance as well. Because they are built in sequence, boosted trees cannot be trained in parallel, but each is small and fast.</p>
  <div class="speaker">Bagging shows first, then boosting. Ask: which of the two could you train on 100 machines at once?</div>
</section>'''

BOOSTING = r'''<section class="unit" data-id="c04-s09-boosting" data-title="Boosting: fit what is left over">
  <h3 class="sub">Boosting: fit what is left over</h3>
  <p class="f">Fit a small tree \(\class{sym-hm}{h_m}\) to the residuals \(\class{sym-ri}{r_i} = y_i - F(x_i)\), then add a fraction \(\class{sym-nu}{\nu}\) of it: \(\class{sym-Fm}{F_m}(x) = F_{m-1}(x) + \nu\, h_m(x)\).</p>
  <figure>@@boost@@
    <figcaption><b>Figure.</b> Four points, learning rate \(\nu = 0.5\), and a stump (one split, at 2.5) fitted to the residuals at each stage. The mean squared error (MSE) falls from @@m0@@ to @@m1@@ to @@m2@@.</figcaption>
  </figure>
  <div class="c4b-tbl notes-only"><table>
    <tr><th>x</th><td class="num">1</td><td class="num">2</td><td class="num">3</td><td class="num">4</td><th>MSE</th></tr>
    <tr><th>y</th><td class="num">1</td><td class="num">3</td><td class="num">8</td><td class="num">10</td><td></td></tr>
    <tr><th>F₀ = mean</th><td class="num">5.5</td><td class="num">5.5</td><td class="num">5.5</td><td class="num">5.5</td><td class="num">13.25</td></tr>
    <tr><th>residuals</th><td class="num">−4.5</td><td class="num">−2.5</td><td class="num">2.5</td><td class="num">4.5</td><td></td></tr>
    <tr><th>stump h₁ (split at 2.5)</th><td class="num">−3.5</td><td class="num">−3.5</td><td class="num">3.5</td><td class="num">3.5</td><td></td></tr>
    <tr><th>F₁ = F₀ + 0.5·h₁</th><td class="num">3.75</td><td class="num">3.75</td><td class="num">7.25</td><td class="num">7.25</td><td class="num">4.06</td></tr>
  </table></div>
  <p class="notes-only">The model starts as a constant, the mean of the targets. The table is one full stage with learning rate \(\nu = 0.5\) and a <dfn>decision stump</dfn> (a tree with one split) as the small model. The stump predicts the mean residual on each side of its threshold. A second stage repeats the recipe on the new residuals \(-2.75, -0.75, 0.75, 2.75\): the best stump again splits at 2.5 and predicts \(\mp 1.75\), giving \(F_2 = 2.875, 2.875, 8.125, 8.125\) and a mean squared error of 1.77. Each stage removes part of what is left.</p>
  <p class="notes-only">Multiplying by \(\nu &lt; 1\) is called <dfn>shrinkage</dfn>. With \(\nu = 1\) the first stage would jump straight to \(2, 2, 9, 9\) and a mean squared error of 1. That looks better on these four points, but large steps fit the noise in the training data quickly. Small steps need more stages and usually end at a better model.</p>
  <div class="speaker">Ask the class for the residuals before each stage shows. Stage 0, then 1, then 2: the red arrows shrink.</div>
</section>'''

BOOSTPRED = r'''<section class="unit" data-id="c04-s09-boostpred" data-title="Predict: the learning rate">
  <h3 class="sub">Predict: a smaller learning rate</h3>
  <div data-widget="predict" data-answer="2" data-why="With stumps, ν = 1 reaches a training error of 0.078 after 5 stages; ν = 0.1 needs 60 stages to reach 0.080. Smaller steps are slower, and that is the price of a smoother fit.">
    <p class="pq">You lower the learning rate from 1 to 0.1. To reach the same training error the model now needs…</p>
    <ul><li>fewer stages</li><li>the same number of stages</li><li>more stages</li></ul>
  </div>
  <div class="speaker">Take a quick vote by show of hands, then go to the next slide and run the stages to check.</div>
</section>'''
BOOSTSIM = r'''<section class="unit" data-id="c04-s09-boostsim" data-title="Simulation: boosting stage by stage">
  <h3 class="sub">Simulation: boosting stage by stage</h3>
  <div class="bench reveal-target" data-widget="c4boost" data-title="Playground · Gradient boosting on residuals"></div>
  <p class="notes-only">Top: 40 training points and the current model. Bottom: the residuals, and in blue the next small tree fitted to them. Press <b>Stage</b> to add that tree, scaled by the learning rate. The residuals shrink toward zero and the training error falls at every stage. The held-out error does not: with depth-2 trees and \(\nu = 0.3\) it is lowest at stage 14 (0.215) and climbs back to 0.245 by stage 60, while the training error has dropped to 0.002. With \(\nu = 1\) and depth-3 trees the best held-out error comes after a single stage. Unlike a forest, a boosted model can have too many trees, so the number of stages is chosen by <dfn>early stopping</dfn> on validation data.</p>
  <div class="speaker">Press Stage five times slowly and narrate: residuals, fit, add. Then +10 several times and watch the two error curves separate.</div>
</section>'''

GB = r'''<section class="unit" data-id="c04-s09-gb" data-title="Gradient boosting and XGBoost">
  <h3 class="sub">Gradient boosting, and the XGBoost objective</h3>
  <p class="f">For squared error the residual \(y - F\) is the negative gradient of the loss with respect to \(F\): each stage is a gradient descent step (4.2) on the predictions. <dfn>Gradient boosting</dfn> fits each tree to the negative gradient of any loss.</p>
  <div class="eq f">$$ \mathcal{L}^{(t)} = \sum_{i=1}^{n} \class{sym-ell}{\ell}\bigl(y_i,\ \hat y_i^{(t-1)} + \class{sym-ft}{f_t}(\mathbf{x}_i)\bigr) + \class{sym-Om}{\Omega}(f_t), \qquad \Omega(f) = \class{sym-gam}{\gamma}\, \class{sym-T}{T} + \tfrac12\, \class{sym-lam}{\lambda}\, \lVert \class{sym-w}{\mathbf{w}} \rVert^2 $$</div>
  <p class="f">XGBoost adds a penalty \(\Omega\) on each new tree: \(\gamma\) per leaf, \(\lambda\) on the leaf values. A split is made only when it pays for itself.</p>
  <p class="notes-only">In the objective, \(\ell\) is the loss of one point (squared error, or the log loss of 4.3 for classification), \(\hat y_i^{(t-1)}\) is the prediction of the first \(t-1\) trees, \(f_t\) is the tree added at stage \(t\), \(T\) is its number of leaves and \(\mathbf{w}\) the vector of its leaf values. For classification the "residual" of a point becomes its label minus the predicted probability, and nothing else in the procedure changes.</p>
  <p class="notes-only">XGBoost (extreme gradient boosting) is the best-known implementation. Besides the penalty it uses the second derivative of the loss as well as the gradient, which gives a closed-form best value for each leaf and a better score for comparing splits (a Newton step instead of a plain gradient step). The rest is engineering: fast approximate split finding, native handling of missing values, row and column subsampling, parallel computation inside each tree and built-in early stopping.</p>
  <div class="speaker">One line on each part of the objective: the loss of the old model plus the new tree, and the price of the new tree. Details of the split score are beyond this course.</div>
</section>'''

XGB = r'''<section class="unit" data-id="c04-s09-xgb" data-title="XGBoost">
  <h3 class="sub">XGBoost: extreme gradient boosting</h3>
  <p>A gradient boosting library: boosted decision trees, built one after another, each fixing the errors of the ones before.</p>
  <div class="ccards">
    ''' + card('p-blue', 'scale', 'Regularized', '\\(\\gamma\\) per leaf, \\(\\lambda\\) on the leaf values, shrinkage, subsampling of rows and columns') + r'''
    ''' + card('p-gold', 'clock', 'Fast', 'histogram split search, parallel threads, missing values handled natively, early stopping') + r'''
    ''' + card('p-purple', 'star', 'Proven', 'a long record of winning Kaggle competitions on tabular data') + r'''
  </div>
  <div class="logo-grid compact f" data-widget="logos"><a href="https://xgboost.readthedocs.io/" data-logo="xgboost"><b>XGBoost</b></a><a href="https://www.kaggle.com/" data-logo="kaggle"><b>Kaggle</b></a><a href="https://scikit-learn.org/stable/modules/ensemble.html" data-logo="scikitlearn"><b>scikit-learn</b></a></div>
  <p class="notes-only">In one sentence: XGBoost is gradient boosting plus regularization plus careful engineering. The penalties are the \(\gamma\) and \(\lambda\) of the objective on the previous slide; shrinkage is the learning rate. Histogram split search groups each feature's values into a few hundred bins, so the best split is found by scanning the bins instead of every value. Kaggle, a platform for machine learning competitions, is where its reputation was made. LightGBM and CatBoost are widely used alternatives built on the same ideas, and scikit-learn has its own <code>HistGradientBoostingClassifier</code>. The code at the end of this section shows typical XGBoost settings.</p>
  <div class="speaker">One card per click. Mention that boosting libraries also subsample rows and columns: the forest's trick, borrowed.</div>
</section>'''

COMPARE = r'''<section class="unit" data-id="c04-s09-compare" data-title="Forest or boosting?">
  <h3 class="sub">Random forest or gradient boosting?</h3>
  <div class="c4b-tbl f"><table>
    <tr><th></th><th>Random forest</th><th>Gradient boosting (XGBoost)</th></tr>
    <tr><th>Trees are built</th><td>independently, in parallel</td><td>in sequence, each on the errors so far</td></tr>
    <tr><th>Each tree is</th><td>deep: low bias, high variance</td><td>shallow: high bias, low variance</td></tr>
    <tr><th>Mainly reduces</th><td>variance</td><td>bias, then variance</td></tr>
    <tr><th>Regularization</th><td>indirect: limits on the trees</td><td>explicit: penalties, shrinkage</td></tr>
    <tr><th>More trees</th><td>never hurt; accuracy levels off</td><td>can overfit; stop early</td></tr>
    <tr><th>Tuning effort</th><td>low: defaults work well</td><td>higher: stages, rate and depth interact</td></tr>
    <tr><th>Best use</th><td>a quick, robust baseline</td><td>the last points of accuracy</td></tr>
  </table></div>
  <p class="f">Start with a random forest. Move to gradient boosting when you can afford to tune it.</p>
  <p class="notes-only">Both families inherit the comforts of trees: no feature scaling, mixed feature types, nonlinear patterns and interactions found automatically. On tables of data with a few dozen to a few hundred columns they are usually the models to beat, and well-tuned boosted trees are often stronger than neural networks there. On images, audio and text, where the raw features are pixels or tokens, neural networks win clearly (Chapter 6 onward).</p>
  <div class="speaker">Read two rows aloud and let the class fill in the rest from what they have seen today.</div>
</section>'''

SUM = r'''<section class="unit" data-id="c04-s09-sum" data-title="Take-aways">
  <h3 class="sub">Take-aways</h3>
  <ul>
    <li class="f">Averaging \(n\) models reduces variance to \(\rho\sigma^2 + (1-\rho)\sigma^2/n\): many models, as different as possible.</li>
    <li class="f">Random forest = deep trees on bootstrap samples + \(m\) random features at each split + a vote. More trees never hurt.</li>
    <li class="f">Read impurity importance with care; permutation importance on held-out data is the safer score.</li>
    <li class="f">Boosting adds small trees in sequence, each fitted to the residuals and scaled by \(\nu\). XGBoost adds penalties and speed. Stop early.</li>
    <li class="f"><b>Next section:</b> a different idea altogether, the widest possible margin between classes.</li>
  </ul>
  <div class="speaker">For tabular project data, a forest is the first baseline to report.</div>
</section>'''

g = lambda k: U.get(P + k)
teaching = [HEAD, g('glance'), WHYNOT, CROWD, VOTE, BAGGING, RANDOM, FOREST, FORESTPRED, FORESTSIM, BIASVAR, HYPER, IMPSCORES, IMPORTANCE, WHENRF,
            SEQ, BOOSTING, BOOSTPRED, BOOSTSIM, GB, XGB, COMPARE, g('check'), SUM]
a = U.span(P + 'head')[0]; b = U.span(P + 'sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]

m = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
meta = json.loads(m.group(2))
sy = meta['symbols']
sy['yb'] = 'ŷ⁽ᵇ⁾(x): the prediction of tree b for the input x.'
sy['ell'] = 'ℓ: the loss of one training point, for example the squared error or the log loss.'
sy['ft'] = 'f_t: the tree added at stage t of boosting.'
sy['Om'] = 'Ω (Omega): the penalty on the complexity of one tree.'
sy['gam'] = 'γ (gamma): the penalty for each leaf of a tree.'
sy['T'] = 'T: the number of leaves of the tree.'
sy['lam'] = 'λ (lambda): the penalty on the size of the leaf values.'
sy['w'] = 'w: the vector of leaf values of the tree, one number per leaf.'
gl = meta['glossary']
gl['out-of-bag'] = 'The training rows that a bootstrap sample did not draw, about 37% of them. A tree can be tested on its out-of-bag rows without any separate validation set.'
U.s = U.s[:m.start(2)] + '\n' + json.dumps(meta, indent=2, ensure_ascii=False) + '\n' + U.s[m.end(2):]
U.save()
print('4.9: units rewritten' + (' (refresh)' if IDEMP else ''))
