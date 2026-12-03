"""Section 4.8 in the Chapter 1 layout. The pictures come from the Supervised Machine Learning deck, slides 108-123,
recreated with the section's own data. Keeps the impurity-curve, move-the-split and grow-a-tree simulations (recolored),
the poll, the Python and the exercise. Adds: a table turned into a tree, the parts of a tree, leaves as boxes,
entropy drawn with groups of points, Gini as two random draws, the two loan splits drawn, the greedy split search as an
animation (c4dtscan), stopping rules as cards, regression trees as staircases, instability from two bootstrap samples,
and when to use a tree.
Figures and quoted numbers come from fig48.json (run fig48.py first).
Idempotent.    cd site && python3 ../tools/figures/layout48.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig48.json')))
PATH = 'lectures/ch04/08-decision-trees.html'
U = Units(PATH)
P = 'c04-s08-'
IDEMP = U.has(P + 'unstable')
def fill(s):
    s = re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)
    assert '@@' not in s
    return s

HEAD = r'''<section class="unit section-head" data-id="c04-s08-head" data-title="Decision trees">
  <h2>Decision trees</h2>
  <p>A decision tree predicts the way a careful clerk would: it asks one simple question at a time and follows the answers to a conclusion. Trees are easy to read, need almost no data preparation, and are the building block of the strongest models for tabular data in the next section.</p>
  <div class="goals f"><b>After this section you can</b>
    <ul>
      <li>read a tree as a flowchart of questions and as a set of boxes in feature space,</li>
      <li>compute entropy, Gini impurity and the gain of a split by hand,</li>
      <li>explain how a tree is grown greedily, when growth stops, and why a deep tree overfits,</li>
      <li>fit a regression tree, and name what trees are good at and where they are weak.</li>
    </ul>
  </div>
  <div class="speaker">Open with a question to the class: how would you decide whether to approve a loan with only two facts about the applicant? Most people answer with a rule of the form "if ... then ...". That is a tree.</div>
</section>'''

QUESTIONS = r'''<section class="unit" data-id="c04-s08-questions" data-title="A flowchart of questions">
  <h3 class="sub">A tree is a flowchart of questions</h3>
  <figure>@@golf@@
    <figcaption><b>Figure.</b> Fourteen days of weather and whether a game was played, and the tree learned from them. Every leaf is pure: its days all have the same answer.</figcaption>
  </figure>
  <p class="notes-only">A <dfn>decision tree</dfn> asks one question about one feature at a time and follows the answer down to a <dfn>leaf</dfn>, which holds the prediction. The setup is the usual one for supervised learning: a dataset \(\{(\mathbf{x}_i, y_i)\}_{i=1}^{n}\) of feature vectors \(\mathbf{x}_i \in \mathbb{R}^d\) and labels \(y_i\), which are classes \(\{1, \dots, K\}\) for classification or real numbers for regression. The goal is a sequence of decision rules that predicts \(y\) from \(\mathbf{x}\).</p>
  <p class="notes-only">The table is a classic small dataset from J. R. Quinlan's 1986 paper on tree induction. Nine of the fourteen days are "yes", so the root has entropy @@g_H@@ bits (entropy is defined a few pages on). Of the four features, outlook removes the most uncertainty (an information gain of @@g_out@@ bits, against @@g_hum@@ for humidity, @@g_wind@@ for wind and @@g_temp@@ for temperature), so the tree asks about outlook first. On sunny days humidity then decides, on rainy days the wind, and overcast days are always "yes". Temperature is never asked: the tree has picked out the features that matter. Outlook has three values, so its node has three branches; most libraries, scikit-learn among them, ask only yes/no questions (binary splits), and would ask "overcast?" and then "sunny?" instead. The rest of this section uses yes/no questions. The section explains how these choices are computed.</p>
  <div class="speaker">Read one path aloud: sunny and normal humidity, so yes. Ask which feature the tree never uses (temperature), and why that might be.</div>
</section>'''

PARTS = r'''<section class="unit" data-id="c04-s08-parts" data-title="The parts of a tree">
  <h3 class="sub">The parts of a tree</h3>
  <figure>@@parts@@
    <figcaption><b>Figure.</b> The vocabulary of trees. Trees in machine learning grow downward: the root is at the top.</figcaption>
  </figure>
  <p class="f">The <dfn>root</dfn> asks the first question, each decision node asks one more, and each leaf holds a prediction. The <dfn>depth</dfn> is the number of questions on the longest path.</p>
  <p class="notes-only">A decision node (also called an internal node) tests one feature, usually in the form \(x_j \le t\) for a number \(t\), or "is the outlook sunny?" for a feature with categories. Each outcome of the test is a branch. A tree of depth \(D\) whose nodes ask yes/no questions has at most \(2^D\) leaves, so depth is a direct measure of how complex the model is. Removing the branches below a node, so that the node becomes a leaf, is called <dfn>pruning</dfn>; it comes back on the page about stopping.</p>
  <div class="speaker">Click through the labels one at a time. The pruned branch is a preview: we will cut branches back to stop overfitting.</div>
</section>'''

BOXES = r'''<section class="unit" data-id="c04-s08-boxes" data-title="Every leaf owns a box">
  <h3 class="sub">Every leaf owns a box</h3>
  <figure>@@boxes@@
    <figcaption><b>Figure.</b> The same model drawn twice. Each question cuts one box of the plane in two with a line parallel to an axis; each leaf owns one of the final boxes.</figcaption>
  </figure>
  <p class="notes-only">Each question tests one feature against one threshold. That is an <dfn>axis-aligned split</dfn>, because its boundary is a line (in more dimensions, a flat sheet) parallel to the coordinate axes. A tree with \(L\) leaves cuts the feature space into \(L\) boxes (rectangles in two dimensions, hyper-rectangles in more) and predicts one constant value inside each box: the prediction is piecewise constant. Nothing about a tree is a formula with weights; the model is the list of questions itself, and learning means choosing the questions.</p>
  <div class="speaker">Four clicks, four cuts. After each, ask: how many leaves, how many boxes? They are always equal.</div>
</section>'''

IMPURITY = r'''<section class="unit" data-id="c04-s08-impurity" data-title="How mixed is a node?">
  <h3 class="sub">How mixed is a node? Entropy</h3>
  <figure>@@entropy@@
    <figcaption><b>Figure.</b> Entropy of a group of two classes against the fraction of one class, with groups of eight points drawn at five places on the curve.</figcaption>
  </figure>
  <p class="f">\(\class{sym-H}{H} = -\sum_k \class{sym-pk}{p_k} \log_2 p_k\) bits: 0 for a pure group, largest when the classes are equally common.</p>
  <p class="notes-only">A good question sends the classes to different sides. To score a question we first need a number for how mixed a group of labels is: its <dfn>impurity</dfn>. <dfn>Entropy</dfn> comes from information theory (see 2.5): it is the average number of bits you need to send the class of a point drawn at random from the group. If the group is pure you need no bits at all. With two equally common classes you need one bit; a group with 2 of 8 points in one class needs @@e2@@ bits on average. By convention \(0 \log_2 0 = 0\). With \(K\) classes the largest possible entropy is \(\log_2 K\) bits.</p>
  <p class="notes-only">A node with 6 repaid and 4 defaulted loans has \(H = -0.6 \log_2 0.6 - 0.4 \log_2 0.4 = 0.971\) bits: almost as mixed as it can be.</p>
  <div class="speaker">Walk along the arch: pure, mostly one class, half and half. Ask which group is hardest to guess the class of (the middle one).</div>
</section>'''

GINI = r'''<section class="unit" data-id="c04-s08-gini" data-title="Gini impurity">
  <h3 class="sub">Gini impurity: do two random draws disagree?</h3>
  <figure>@@gini@@
    <figcaption><b>Figure.</b> Two draws with replacement from a node with 6 yes and 4 no. The areas of the square are the probabilities of the four outcomes; the gold cells are the draws whose labels differ.</figcaption>
  </figure>
  <p class="f">\(\class{sym-G}{G} = 1 - \sum_k p_k^2\): the chance that two random draws from the node have different labels.</p>
  <aside class="aside"><b>Same shape.</b> With two classes \(G = 2p(1-p)\): a scaled-down arch, highest (0.5) at \(p = 0.5\).</aside>
  <p class="notes-only"><dfn>Gini impurity</dfn> has a direct meaning: \(\sum_k p_k^2\) is the chance that two independent draws agree, so \(G\) is the chance that they disagree. For the 6/4 node, \(G = 1 - 0.6^2 - 0.4^2 = 0.48\), while its entropy is 0.971 bits. Gini avoids logarithms, which makes it slightly cheaper to compute, and it is the default criterion of scikit-learn's decision trees. In practice Gini and entropy almost always choose the same splits.</p>
  <p class="notes-only">A third candidate is the misclassification error \(1 - \max_k p_k\), the fraction of the node that the majority vote gets wrong. It is what we finally care about, but it is a poor guide for choosing splits. Take a node with 400 points of each class. One split gives children with (300, 100) and (100, 300) points; another gives (200, 400) and (200, 0). Both leave 200 points misclassified, so the error cannot tell them apart. The weighted Gini is @@mis_a@@ for the first and @@mis_b@@ for the second: it prefers the split that produces a pure child, which needs no further work.</p>
  <div class="speaker">Do the 6/4 example on the board. Then ask for the Gini of an 8/2 node (0.32): it comes back in the poll.</div>
</section>'''

SPLIT = r'''<section class="unit" data-id="c04-s08-split" data-title="Choosing a split">
  <h3 class="sub">Choosing a split: balance or residence?</h3>
  <figure>@@split@@
    <figcaption><b>Figure.</b> Ten past applicants, 6 repaid and 4 defaulted, split two ways. Each child is scored by its Gini impurity, and the children are averaged with weights equal to their sizes.</figcaption>
  </figure>
  <p class="f"><b>Gain</b> = impurity of the parent − size-weighted impurity of the children. Balance wins, 0.32 to 0.08.</p>
  <div class="c4b-tbl notes-only"><table>
    <tr><th>Balance (thousands)</th><td class="num">12</td><td class="num">18</td><td class="num">25</td><td class="num">31</td><td class="num">38</td><td class="num">45</td><td class="num">52</td><td class="num">60</td><td class="num">71</td><td class="num">85</td></tr>
    <tr><th>Residence</th><td class="num">rent</td><td class="num">rent</td><td class="num">own</td><td class="num">rent</td><td class="num">rent</td><td class="num">own</td><td class="num">own</td><td class="num">rent</td><td class="num">own</td><td class="num">own</td></tr>
    <tr><th>Repaid?</th><td class="num n">N</td><td class="num n">N</td><td class="num n">N</td><td class="num y">Y</td><td class="num n">N</td><td class="num y">Y</td><td class="num y">Y</td><td class="num y">Y</td><td class="num y">Y</td><td class="num y">Y</td></tr>
  </table></div>
  <div class="box def notes-only"><b>Definition · Gain of a split</b>
    <div class="eq">$$ \class{sym-IG}{\text{gain}} = G(\text{parent}) - \Bigl[\tfrac{\class{sym-nL}{n_L}}{n}\,G(\text{left}) + \tfrac{n_R}{n}\,G(\text{right})\Bigr] $$</div>
  </div>
  <p class="notes-only">The details, from the table. The parent holds 6 Y and 4 N, so \(G = 0.48\). <b>Balance &lt; 41.5:</b> the left child has 1 Y and 4 N (\(G = 0.32\)) and the right child has 5 Y (\(G = 0\)); weighted by size, \((5 \times 0.32 + 5 \times 0)/10 = 0.16\), a gain of \(0.48 - 0.16 = 0.32\). <b>Residence:</b> the owners are 4 Y and 1 N (\(G = 0.32\)) and the renters 2 Y and 3 N (\(G = 0.48\)); weighted, 0.40, a gain of 0.08.</p>
  <p class="notes-only">The balance question removes four times as much impurity as the residence question, so the tree asks it first. With entropy in place of Gini the same comparison reads @@sp_balH@@ bits against @@sp_resH@@ bits, and the drop is then called the <dfn>information gain</dfn>. The two measures rank these splits the same way, which is the usual outcome.</p>
  <p class="notes-only">The children are weighted by their size on purpose. A split that peels off one single point makes a perfectly pure child, but that child holds a tenth of the data and barely lowers the weighted average. For a numeric feature the candidate thresholds are the midpoints between neighboring sorted values: nine candidates here, and 41.5 is the best of them. The runner-up is balance &lt; @@sp_second@@, with weighted Gini @@sp_second_w@@.</p>
  <div class="speaker">Reveal the balance split and work it on the board; then reveal residence and let students check the 0.40 in pairs. The numbers come back in the next simulation and in the exercise.</div>
</section>'''

MOVESPLIT = r'''<section class="unit" data-id="c04-s08-movesplit" data-title="Simulation: move the split">
  <h3 class="sub">Simulation: move the split</h3>
  <div class="bench" data-widget="c4impurity" data-view="split" data-title="Simulation · Where should the split go?"></div>
  <p class="notes-only">The dots are the ten applicants of the previous page, placed by balance. Drag the line or use the slider. The green curve is the gain of every possible threshold, so the best split is its highest point. Switch between Gini and entropy: the heights change, the winner does not. The gain is flat between two neighboring applicants, because moving the threshold there does not move any point to the other side.</p>
  <div class="speaker">Ask where the gain is zero (a threshold below 12 or above 85: everyone on one side). Then press the button to jump to the best split.</div>
</section>'''

GROW = r'''<section class="unit" data-id="c04-s08-grow" data-title="Growing a tree greedily">
  <h3 class="sub">Growing a tree: try every split, keep the best</h3>
  <div class="bench" data-widget="c4dtscan" data-title="Animation · growing a tree greedily" data-pts='@@scan_json@@'></div>
  <div class="box thm notes-only"><b>Algorithm · Recursive splitting</b>
    <p>1. Start with all training points in the root. 2. Try every feature and every threshold; keep the split with the largest gain. 3. Send the points to the two children. 4. Repeat inside each child. 5. Stop when a stopping rule says so; the node becomes a leaf that predicts its majority class.</p>
  </div>
  <p class="notes-only">The animation runs the algorithm on @@sc_n@@ points, @@sc_yes@@ of them yes. At the root it tries @@sc_cand@@ cuts, every midpoint of \(x_1\) and of \(x_2\). The best cut on \(x_1\) gains only @@sc_x1@@; the best overall is \(x_2 &lt; @@sc_t@@\), with a Gini gain of @@sc_gain@@. The box below that line is pure and becomes a leaf. The box @@sc_kside@@ it holds @@sc_kn@@ points and is still mixed, so the search runs again inside it and finds @@sc_kj@@ &lt; @@sc_kt@@ (gain @@sc_kgain@@). The finished tree has @@sc_leaves@@ leaves and classifies every training point correctly.</p>
  <p class="notes-only">This is a <dfn>greedy algorithm</dfn>: each split is the best one right now, and it is never reconsidered. Finding the smallest tree that fits a dataset is a hard combinatorial problem, so every practical method (the classification and regression trees (CART) algorithm of Breiman and colleagues, Quinlan's ID3 and C4.5) builds the tree top-down, one locally best split at a time. The price is that a split with little immediate gain is passed over even when it would set up an excellent split one level down. The exclusive or (XOR) dataset in the grow-a-tree simulation shows exactly that.</p>
  <div class="speaker">Let it run once. Point at the bars: teal for cuts on x1, purple for cuts on x2, the gold frame is the best so far. Then press Step to go phase by phase.</div>
</section>'''

STOP = r'''<section class="unit" data-id="c04-s08-stop" data-title="When to stop growing">
  <h3 class="sub">When to stop growing</h3>
  <div class="ccards">
    ''' + card('p-green', 'target', 'Pure node', 'all its points have the same label: nothing left to split') + r'''
    ''' + card('p-blue', 'bars', 'Maximum depth', 'no path longer than a set number of questions') + r'''
    ''' + card('p-gold', 'cluster', 'Too few points', 'a node or leaf below a minimum size is not split') + r'''
    ''' + card('p-purple', 'filter', 'Small gain', 'the best split removes too little impurity') + r'''
  </div>
  <p class="f">Without a stopping rule, a tree splits until every leaf is pure: on noisy data, one leaf per stray point.</p>
  <p class="notes-only">The stopping rules control the complexity of the model, and there are two families of them, both called <dfn>pruning</dfn>. Pre-pruning limits growth: a maximum depth, a minimum number of points per leaf, or a minimum gain. Post-pruning grows a large tree first and then removes the branches whose removal does not hurt accuracy on held-out data; cost-complexity pruning, which charges a fixed penalty per leaf, is the standard version. In scikit-learn these are the parameters <code>max_depth</code>, <code>min_samples_leaf</code>, <code>min_impurity_decrease</code> and <code>ccp_alpha</code>. All of them are hyperparameters: choose them on validation data or by cross-validation (see 4.5).</p>
  <div class="speaker">One card per click. Then ask: which of these would you tune first? Usually the maximum depth or the minimum leaf size.</div>
</section>'''

REGRESS = r'''<section class="unit" data-id="c04-s08-regression" data-title="Regression trees">
  <h3 class="sub">Regression trees: a staircase</h3>
  <figure>@@regr@@
    <figcaption><b>Figure.</b> Regression trees of depth 1, 2 and 5 fitted to the same forty points. Each leaf predicts the mean of its points, so the fit is a staircase with one step per leaf. Under each panel: the training mean squared error (MSE).</figcaption>
  </figure>
  <p class="f">A <dfn>regression tree</dfn> predicts the mean target of a leaf and picks the split that leaves the smallest squared error.</p>
  <div class="eq notes-only">$$ \hat y_{\text{leaf}} = \frac{1}{\lvert S \rvert} \sum_{i \in S} y_i , \qquad \text{cost of a split} = \sum_{i \in \text{left}} (y_i - \bar y_L)^2 + \sum_{i \in \text{right}} (y_i - \bar y_R)^2 . $$</div>
  <p class="notes-only">Here \(S\) is the set of training points in the leaf. Dividing the cost by the number of points gives the MSE of the split, so "minimize the squared error" and "minimize the MSE" choose the same split. A small example: targets 1, 3, 8, 10 in one leaf have squared error 53 around their mean 5.5; split into {1, 3} and {8, 10}, the squared error drops to 4.</p>
  <p class="notes-only">In the figure the training MSE falls from @@rg1@@ at depth 1 to @@rg2@@ at depth 2 and @@rg5@@ at depth 5, where @@rg5l@@ leaves chase single points. The noise added to these points has variance 0.12, so a training error below that is a sign of overfitting, just as with classification. A regression tree also cannot extrapolate: to the left and right of the data it keeps returning the value of the outermost leaf. Small regression trees are the pieces that gradient boosting adds together in the next section.</p>
  <div class="speaker">Ask what the depth-5 tree predicts at x = 12, past the data (the last step, flat). Then ask which of the three you would trust.</div>
</section>'''

UNSTABLE = r'''<section class="unit" data-id="c04-s08-unstable" data-title="Small change, different tree">
  <h3 class="sub">Small change in the data, a different tree</h3>
  <figure>@@unstable@@
    <figcaption><b>Figure.</b> Two samples drawn with replacement from the same sixty points, and the tree of depth 2 fitted to each. The gold line is the first question of each tree.</figcaption>
  </figure>
  <p class="f">One tree asks @@un1@@ first, the other @@un2@@. Trees have <b>high variance</b>.</p>
  <p class="notes-only">The true boundary here is the diagonal \(x_1 + x_2 = 1\), so both features are about equally useful at the root. Each sample draws sixty points with replacement from the same sixty (the first holds @@unq1@@ distinct points, the second @@unq2@@), and that small difference is enough to change the first question, and with it every question below. Statistically this is high variance: train the same algorithm on two samples from the same source and you get two quite different models. A single deep tree is therefore rarely the most accurate model. The next section turns this weakness into a strength by averaging many different trees: a random forest.</p>
  <div class="box pit notes-only"><b>Pitfall · Reading too much into one tree</b><p>Because trees are unstable, the particular features and thresholds near the top of one tree are not reliable facts about the data. Refit on a resampled dataset before you tell a story about them.</p></div>
  <div class="speaker">Ask: if each tree is unreliable on its own, what could you do with a hundred of them? That is the next section.</div>
</section>'''

WHEN = r'''<section class="unit" data-id="c04-s08-proscons" data-title="When to use a tree">
  <h3 class="sub">When to use a decision tree</h3>
  <div class="ccards">
    ''' + card('p-green', 'target', 'Strengths', '<ul><li>readable if-then rules</li><li>no feature scaling needed</li><li>nonlinear patterns, mixed feature types</li><li>fast predictions</li></ul>', f=False) + r'''
    ''' + card('p-rose', 'warn', 'Limits', '<ul><li>high variance: unstable</li><li>greedy, not the best tree overall</li><li>staircase boundaries</li><li>overfits when grown deep</li></ul>') + r'''
    ''' + card('p-blue', 'search', 'Good uses', '<ul><li>credit and risk decisions</li><li>medical triage rules</li><li>fraud and churn screening</li><li>the building block of forests and boosting</li></ul>') + r'''
  </div>
  <p class="notes-only">A split only compares one feature with a threshold, so the units of a feature and any rescaling that keeps its order do not matter: unlike k-nearest neighbors in 4.7, trees need no scaling. They handle numeric and categorical features side by side and pick up interactions between features on their own. On the other hand, a diagonal boundary has to be approximated by a staircase of axis-aligned cuts, and a single tree is unstable. Use a small tree when the model must be explained or checked by a person, as in credit decisions or clinical rules; when accuracy matters most, use many trees (next section).</p>
  <div class="speaker">Contrast with k-nearest neighbors from 4.7, which does need scaling, and with logistic regression from 4.3, which draws one straight boundary.</div>
</section>'''

SUM = r'''<section class="unit" data-id="c04-s08-sum" data-title="Take-aways">
  <h3 class="sub">Take-aways</h3>
  <ul>
    <li class="f">A tree is a flowchart of yes/no questions. Geometrically it cuts the feature space into boxes and predicts one value per box.</li>
    <li class="f">Splits are chosen greedily to lower impurity: entropy or Gini \(1-\sum_k p_k^2\), weighted by child size. Regression trees use squared error.</li>
    <li class="f">Depth is the complexity knob. Deep trees fit the training data perfectly and generalize worse; limit depth or leaf size, or prune.</li>
    <li class="f">Trees are readable and need no scaling, but they are unstable: a small change in the data can give a different tree.</li>
    <li class="f"><b>Next section:</b> averaging many trees (random forests) and adding many small ones (boosting).</li>
  </ul>
  <div class="speaker">Close by asking: if one tree is unstable, what could we do with a hundred different trees?</div>
</section>'''

g = lambda k: U.get(P + k)
teaching = [HEAD, g('glance'), QUESTIONS, PARTS, BOXES, IMPURITY, GINI, g('curves'), SPLIT, MOVESPLIT, GROW, STOP, g('overfit'), REGRESS, UNSTABLE, WHEN, g('check'), SUM]
a = U.span(P + 'head')[0]; b = U.span(P + 'sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]

m = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
meta = json.loads(m.group(2))
gl = meta['glossary']
gl['depth'] = 'The number of questions on the longest path from the root of a tree to a leaf.'
gl['decision tree'] = 'A model that predicts by asking a sequence of questions about the features, one feature at a time, and returning the answer stored in the leaf it reaches.'
refs = meta['references']
if not any('Quinlan' in r['text'] for r in refs):
    refs.insert(3, {'text': 'J. R. Quinlan, Induction of decision trees, Machine Learning 1(1), 81-106, 1986. The weather table of the first figure is its small training set.'})
U.s = U.s[:m.start(2)] + '\n' + json.dumps(meta, indent=2, ensure_ascii=False) + '\n' + U.s[m.end(2):]
U.save()
print('4.8: units rewritten' + (' (refresh)' if IDEMP else ''))
