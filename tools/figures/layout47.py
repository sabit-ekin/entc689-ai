"""Section 4.7 in the Chapter 1 layout. The pictures come from the Supervised Machine Learning deck, slides 88-106,
recreated with the section's own data. Keeps the k-NN simulation (recolored), the poll, the Python and the exercise.
Replaces the hand-drawn figures by computed ones and adds: the prediction step by step (animation c4knnwalk), what
"training" means for k-NN, eager versus lazy learning counted, the distance family, the motor example drawn to scale,
regions at k = 1, 15, 151, choosing k by cross-validation, weighted votes, k-NN regression, the curse of
dimensionality, and when to use the method.
Figures come from fig47.json (run fig47.py first).
Idempotent.    cd site && python3 ../tools/figures/layout47.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig47.json')))
PATH = 'lectures/ch04/07-knn.html'
U = Units(PATH)
P = 'c04-s07-'
IDEMP = U.has(P + 'cvk')
def fill(s): return re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)

HEAD = r'''<section class="unit section-head" data-id="c04-s07-head" data-title="k-nearest neighbors">
  <h2>k-nearest neighbors</h2>
  <p>To label a new example, find the stored examples most like it and let them vote. That is the whole method: no formula to fit, no training loop, and curved decision boundaries for free. It is the baseline every other classifier should beat.</p>
  <div class="goals f"><b>After this section you can</b>
    <ul>
      <li>classify a point by hand with k-nearest neighbors (k-NN), using Euclidean, Manhattan or other distances,</li>
      <li>explain what small and large values of k do to the decision boundary, and choose k by cross-validation,</li>
      <li>say why features must be scaled before distances are computed,</li>
      <li>describe the cost of a prediction and why the method struggles with many features.</li>
    </ul>
  </div>
  <div class="speaker">Contrast with 4.3: logistic regression compresses the data into a few weights and throws the data away. k-NN keeps all the data and has no weights.</div>
</section>'''

IDEA = r'''<section class="unit" data-id="c04-s07-idea" data-title="Ask the neighbors">
  <h3 class="sub">The idea: ask the neighbors</h3>
  <figure>@@idea@@
    <figcaption><b>Figure.</b> Eighteen labeled points and a new one, "?". Its 3 nearest neighbors (gold circle) answer B; its 7 nearest (purple circle) answer A.</figcaption>
  </figure>
  <p class="f">Nearby points tend to share a label. To classify "?", find the \(\class{sym-k}{k}\) closest training points and take a majority vote.</p>
  <p class="notes-only">This is <dfn>k-nearest neighbors</dfn>, k-NN for short. It rests on one assumption: examples that are close together in feature space usually have the same label. When that holds, the method works with any shape of class region, because it never commits to a line or a curve. When it fails (because the features do not capture what matters, or because "close" is measured badly) nothing can save it.</p>
  <p class="notes-only">In the figure the three nearest points are two triangles (class B) and one star (class A), so \(k = 3\) answers B. Widening the circle to seven neighbors brings in three more stars and one more triangle: 4 stars against 3 triangles, and the answer flips to A. The choice of \(k\) is part of the model.</p>
  <div class="speaker">Reveal the gold circle, ask for the vote, then the purple one. The flip is the motivation for the "choosing k" pages.</div>
</section>'''

ALGO = r'''<section class="unit" data-id="c04-s07-algo" data-title="One prediction, step by step">
  <h3 class="sub">One prediction, step by step</h3>
  <div class="bench" data-widget="c4knnwalk" data-title="Explainer · one k-NN prediction" data-pts='@@walk_json@@'></div>
  <p class="notes-only"><b>Training</b> stores the \(\class{sym-n}{n}\) labeled examples. <b>Prediction</b> for a query \(\class{sym-q}{\mathbf{q}}\) has four steps, the four lines next to the animation: compute the distance from \(\mathbf{q}\) to every stored example, sort the distances, keep the \(k\) closest (the set \(\class{sym-Nk}{N_k}(\mathbf{q})\)), and return the most common label among them:</p>
  <div class="eq notes-only">$$ \hat y = \arg\max_{c}\ \sum_{i \in N_k(\mathbf{q})} [\,y_i = c\,] $$</div>
  <p class="notes-only">The bracket \([\,y_i = c\,]\) is 1 when neighbor \(i\) has label \(c\) and 0 otherwise, so the sum counts the votes for class \(c\). In the animation 26 points are stored. The nearest is 0.58 away from the query, the fifth nearest 1.53 and the sixth 1.94. With \(k = 5\) the vote is 3 stars to 2 triangles, so the query is class A. Move the slider to \(k = 7\) and the vote becomes 3 to 4: class B. The vote shares double as rough probabilities: 3 of 5 neighbors in class A means \(P(A) \approx 0.6\).</p>
  <aside class="aside"><b>Ties.</b> With two classes, use an odd \(k\) so the vote cannot tie. With more classes ties are still possible; a common rule is to pick the class of the nearest neighbor among those tied.</aside>
  <div class="speaker">Let it run once: 26 distance lines, the sorted strip, five rings, the vote. Then set k = 7 and ask what changes before the result shows. Click somewhere else on the plot to move the query.</div>
</section>'''

TRAIN = r'''<section class="unit" data-id="c04-s07-train" data-title="Training without a training loop">
  <h3 class="sub">Training without a training loop</h3>
  <div class="ccards">
    ''' + card('p-teal', 'table', 'Collect', r'labeled examples \((\mathbf{x}_i, y_i)\)') + r'''
    ''' + card('p-blue', 'ruler', 'Scale', 'store each feature’s mean μ and spread σ') + r'''
    ''' + card('p-gold', 'gear', 'Choose', 'k, the distance and the vote, by cross-validation') + r'''
    ''' + card('p-purple', 'dbx', 'Store', 'every example: the data is the model') + r'''
  </div>
  <p class="f">No cost function, no gradient, no learned weights: k-NN is a <b>lazy learner</b>.</p>
  <p class="notes-only">Compare this with the models of Sections 4.1 and 4.3. Those are <dfn>eager learning</dfn> methods: they work hard during training to find a few parameters, and a prediction is then one dot product. k-NN is <dfn>lazy learning</dfn>: there is no loss function, no gradient and no weights, and all the work is postponed until a query arrives. It is also <dfn>non-parametric</dfn>: the "model" is the stored data itself, so it grows with the training set.</p>
  <p class="notes-only">"Training" still has real decisions in it. The features must be scaled, and the statistics used for scaling are learned from the training set and stored. The number of neighbors, the distance and the way votes are weighted are <dfn>hyperparameter</dfn> settings: they are not learned from the training set but selected by checking performance on validation data or by cross-validation (Section 4.5).</p>
  <div class="speaker">Ask: where is the training loop? There is none. Then ask what that means for the cost of a prediction; the next page counts it.</div>
</section>'''

LAZY = r'''<section class="unit" data-id="c04-s07-lazy" data-title="Eager versus lazy">
  <h3 class="sub">Eager versus lazy: who does the work?</h3>
  <figure>@@lazy@@
    <figcaption><b>Figure.</b> Rough operation counts for one million examples with 100 features: logistic regression trained by 100 passes of gradient descent, against k-NN. Logarithmic scale: each grid line is a factor of 100.</figcaption>
  </figure>
  <p class="f">Lazy learning moves the work from training to prediction.</p>
  <p class="notes-only">The counts take one multiply-add per feature per example. One pass of gradient descent for logistic regression computes every prediction and every gradient contribution, about \(2nd\) operations; 100 passes over \(n = 10^6\) examples with \(d = 100\) features make \(2 \times 10^{10}\). k-NN only computes a mean and a standard deviation per feature, \(2 \times 10^8\). The bill comes later. Logistic regression keeps 101 numbers (100 weights and a bias) and predicts with one dot product, 100 operations. k-NN keeps all \(1.01 \times 10^8\) numbers (every example with its label) and needs a distance to every example, \(10^8\) operations, for every single prediction.</p>
  <p class="notes-only">Search structures such as k-d trees and ball trees avoid computing every distance when there are few features, and approximate nearest-neighbor indexes trade a little accuracy for large speed-ups. Those indexes are what vector databases use to search millions of embedding vectors.</p>
  <div class="speaker">Read the third pair of bars: a million times more work per prediction. That is the price of skipping training. Fine for a thousand rows, a problem for a web service with a latency limit.</div>
</section>'''

DIST = r'''<section class="unit" data-id="c04-s07-dist" data-title="Measuring distance">
  <h3 class="sub">What does "nearest" mean? Distance metrics</h3>
  <figure>@@dist@@
    <figcaption><b>Figure.</b> Left: three distances between the same two points. Middle: the points at distance 1 from a center for each of them. Right: two distances for other kinds of data.</figcaption>
  </figure>
  <div class="eq f">$$ \class{sym-dist}{d}_p(\mathbf{a}, \mathbf{b}) = \Bigl(\sum_{j} \lvert a_j - b_j \rvert^p\Bigr)^{1/p} $$</div>
  <p class="f">\(p = 1\): Manhattan · \(p = 2\): Euclidean · \(p \to \infty\): Chebyshev.</p>
  <p class="notes-only"><dfn>Euclidean distance</dfn> is the straight line, \(\sqrt{3^2 + 4^2} = 5\) from \(\mathbf{a} = (1, 2)\) to \(\mathbf{b} = (4, 6)\). It is the default and suits continuous features measured on comparable scales. <dfn>Manhattan distance</dfn> is the walk along a street grid, \(3 + 4 = 7\). It adds the coordinate differences without squaring them, so one large difference in a single feature counts for less than under Euclidean distance. <dfn>Chebyshev distance</dfn> keeps only the largest difference, \(\max(3, 4) = 4\): two points are close only if they are close in every feature. All three belong to the Minkowski family above. The points at distance 1 from a center form a diamond for \(p = 1\), a circle for \(p = 2\) and a square for \(p \to \infty\).</p>
  <p class="notes-only">Other data call for other measures. <b>Cosine distance</b>, \(1 - \cos\theta\), compares directions and ignores lengths; it is common for text and embedding vectors. The vectors \((3, 1)\) and \((1, 2)\) in the figure are \(45°\) apart, so their cosine distance is \(1 - 0.707 = 0.29\). <b>Hamming distance</b> counts the positions where two strings differ; it suits binary or categorical features. The strings 1011010 and 1001011 differ in 2 positions. The distance is where your knowledge of the problem enters the method: different metrics can pick different neighbors, and so give different predictions.</p>
  <div class="speaker">Left panel first, one distance per click. Ask which of the three shapes in the middle belongs to which distance before revealing. The simulation two pages on switches between the circle and the diamond.</div>
</section>'''

SCALE = r'''<section class="unit" data-id="c04-s07-scale" data-title="Feature scaling matters">
  <h3 class="sub">Feature scaling matters</h3>
  <p class="f">A query motor runs at 1500 rpm and vibrates at 2.0 mm/s. Which stored motor is nearer?</p>
  <figure>@@scale@@
    <figcaption><b>Figure.</b> The query (gold) and two stored motors. Left: raw units, drawn to the same scale on both axes. Right: each feature divided by its standard deviation.</figcaption>
  </figure>
  <p class="f">Standardize every feature, with the training set’s μ and σ, before computing any distance.</p>
  <p class="notes-only">A motor is described by its speed in revolutions per minute (rpm) and its vibration in mm/s. In raw units the faulty motor 1 at \((1510,\ 8.0)\) is at distance \(\sqrt{10^2 + 6^2} = 11.7\) from the query, and the healthy motor 2 at \((1700,\ 2.2)\) at \(\sqrt{200^2 + 0.2^2} = 200.0\). Raw distances are ruled by the feature with the largest numbers: drawn to scale, the whole vibration range is a sliver, and the query is matched to a motor that vibrates four times as much.</p>
  <p class="notes-only">The cure is to put every feature on the same scale before computing distances. The usual choice is <dfn>standardization</dfn>: subtract the feature's mean and divide by its standard deviation, \(z_j = (x_j - \mu_j)/\sigma_j\). Suppose the training set has standard deviations of 500 rpm and 2.0 mm/s. In standardized units motor 1 is at distance \(\sqrt{0.02^2 + 3^2} = 3.00\) and motor 2 at \(\sqrt{0.4^2 + 0.1^2} = 0.41\). Now the healthy motor is the near one, which matches engineering sense.</p>
  <p class="notes-only">Two rules. Compute \(\mu_j\) and \(\sigma_j\) from the <b>training</b> set only, store them, and apply the same numbers to validation data, test data and every future query (otherwise information leaks from the test set, Section 3.5). And remember that scaling is a modeling decision: giving every feature equal weight is a sensible default, not a law. An irrelevant feature still adds noise to every distance, even after scaling. The second cell of the code at the end of this section repeats the experiment with data: test accuracy drops from 91.1% to 68.9% when one feature is recorded in units that make its numbers 100 times larger.</p>
  <aside class="aside"><b>Not only k-NN.</b> Any method built on distances or dot products is sensitive to feature scales: k-means (Chapter 5), support vector machines (Section 4.10), and gradient descent itself (Section 4.2).</aside>
  <div class="speaker">Ask which motor "should" be the neighbor before showing the figure. Left panel: the answer by raw distance. Right panel: the answer after standardizing.</div>
</section>'''

K = r'''<section class="unit" data-id="c04-s07-k" data-title="Small k, large k">
  <h3 class="sub">Small k overfits, large k underfits</h3>
  <figure>@@kreg@@
    <figcaption><b>Figure.</b> k-NN decision regions for 210 training points of two noisy moons, with accuracy on the training points and on 90 test points.</figcaption>
  </figure>
  <p class="f">Complexity runs backwards: the <b>smaller</b> \(k\), the more complex the model.</p>
  <p class="notes-only">Small \(k\) follows every training point, including the noisy ones: at \(k = 1\) every stray point owns an island, the training accuracy is 100% and the test accuracy 91.1%. That gap is the signature of overfitting. Large \(k\) averages over a wide area and blurs real structure: at \(k = 151\), most of the 210 points, the boundary is almost straight and cuts through both moons, with 81.0% on the training set and 73.3% on the test set. Low numbers on both sets are the signature of underfitting. In between, \(k = 15\) follows the moons: 92.4% and 92.2%. At \(k = n\) every query gets the same answer, the most common class.</p>
  <p class="notes-only">This is the bias-variance trade-off, treated properly in Section 4.12. A small \(k\) gives a flexible model whose predictions change a lot if the training set changes (high variance). A large \(k\) gives a stiff model that cannot follow the true boundary (high bias).</p>
  <div class="speaker">One panel per click. Stress the reversed direction: small k = complex model. Students expect bigger numbers to mean more complex.</div>
</section>'''

CVK = r'''<section class="unit" data-id="c04-s07-cvk" data-title="Choosing k by cross-validation">
  <h3 class="sub">Choosing k by cross-validation</h3>
  <figure>@@cvk@@
    <figcaption><b>Figure.</b> Error rate of k-NN on the two-moons data for every odd \(k\) from 1 to 151, with \(k\) falling from left to right so that the model gets more complex to the right. Cross-validation uses five folds of the 210 training points; the test error (90 points) is shown only for comparison.</figcaption>
  </figure>
  <p class="f">Pick \(k\) on validation data or by cross-validation, never by training accuracy.</p>
  <p class="notes-only">The training error falls to 0 at \(k = 1\) and says nothing about new data. The five-fold cross-validation error (Section 4.5) is 0.114 at \(k = 1\), falls to its lowest value, 0.071, at \(k = 9\), and rises to 0.233 at \(k = 151\). It is computed from the training set alone, so it can be used to choose \(k\). The chosen \(k = 9\) scores 0.089 on the test set (91.1% accuracy). The best value on the test set would have been \(k = 11\), with 0.078, but nobody gets to choose on the test set: cross-validation landed close to it without looking.</p>
  <p class="notes-only">In practice, try a range of odd values, measure each by cross-validation, and keep the best. A common starting point is \(k\) near \(\sqrt{n}\), here \(\sqrt{210} \approx 14.5\), which is a rule of thumb and no more.</p>
  <div class="speaker">The same U-shape as 4.5 and 4.6, with k as the knob. Point at the gold minimum, then at the faint test curve: close, but chosen without it.</div>
</section>'''

WEIGHTED = r'''<section class="unit" data-id="c04-s07-weighted" data-title="Weighted votes">
  <h3 class="sub">Weighted votes</h3>
  <div class="eq f">$$ \hat y = \arg\max_{c}\ \sum_{i \in N_k(\mathbf{q})} \frac{1}{d(\mathbf{q}, \mathbf{x}_i)}\,[\,y_i = c\,] $$</div>
  <figure class="f">@@weight@@
    <figcaption><b>Figure.</b> Three neighbors at distances 1, 2 and 4. A plain vote and a vote weighted by 1 / distance give different answers.</figcaption>
  </figure>
  <p class="f">One very close neighbor can outweigh two distant ones.</p>
  <p class="notes-only">In <dfn>distance-weighted voting</dfn> each neighbor's vote is multiplied by a weight that falls with distance, most often \(1/d\). In the figure the neighbors are A at distance 1 and B at distances 2 and 4. The plain vote is B, 2 to 1. Weighted, A gets \(1/1 = 1.0\) and B gets \(1/2 + 1/4 = 0.75\), so A wins. Weighting makes the result less sensitive to the exact value of \(k\): far neighbors are still counted, but they matter little. It also removes most ties. (A query that sits exactly on a training point has \(d = 0\); implementations then return that point's label.)</p>
  <div class="speaker">Ask for the plain vote first, then for the weighted one. Same neighbors, different answer.</div>
</section>'''

REGRESS = r'''<section class="unit" data-id="c04-s07-regress" data-title="k-NN for regression">
  <h3 class="sub">k-NN for regression</h3>
  <div class="eq f">$$ \hat y(\mathbf{q}) = \frac{1}{k} \sum_{i \in N_k(\mathbf{q})} y_i $$</div>
  <figure>@@regr@@
    <figcaption><b>Figure.</b> 25 noisy samples of a sine wave (teal) and the k-NN prediction at every \(x\). Mean squared error (MSE) on 400 new points: 0.140 for \(k = 1\), 0.086 for \(k = 5\).</figcaption>
  </figure>
  <p class="notes-only">To predict a number, average the neighbors' target values instead of voting. With weights the prediction is \(\hat y = \sum_i w_i y_i / \sum_i w_i\) with \(w_i = 1/d(\mathbf{q}, \mathbf{x}_i)\). Example: the three nearest neighbors have targets 10, 14 and 18 at distances 1, 2 and 4. The plain average is 14; the weighted average is \((10 + 7 + 4.5)/1.75 = 12.3\), pulled toward the closest neighbor.</p>
  <p class="notes-only">A k-NN regression curve is a staircase: it is constant wherever the set of neighbors does not change, and it jumps where it does. With \(k = 1\) it copies every point, noise included. With \(k = 5\) it follows the sine wave. With \(k = 25\), all the points, it is a flat line at their mean and the test error grows to 0.592. A k-NN regressor can never predict a value outside the range of the training targets, so it cannot extrapolate a trend.</p>
  <div class="speaker">The same small-k/large-k story as classification: the orange staircase copies the noise, the blue one follows the wave.</div>
</section>'''

COST = r'''<section class="unit" data-id="c04-s07-cost" data-title="The curse of dimensionality">
  <h3 class="sub">Many features: the curse of dimensionality</h3>
  <figure>@@curse@@
    <figcaption><b>Figure.</b> Blue: the distance from a random query to its nearest point divided by the distance to its farthest. Orange, dashed: the edge of the cube around the query that holds 1% of the data. Both against the number of features.</figcaption>
  </figure>
  <p class="f">In many dimensions the nearest point is almost as far as the farthest: "nearest" stops meaning much.</p>
  <p class="notes-only">This is the <dfn>curse of dimensionality</dfn>. Take 1000 random points in the unit cube and a random query, and divide the distance to the nearest point by the distance to the farthest; average over 20 queries. In 2 dimensions the ratio is 0.013: the nearest neighbor really is near. In 10 dimensions it is 0.26, in 100 dimensions 0.69, and in 1000 dimensions 0.90: the nearest neighbor is almost as far away as the farthest point. Another view: to enclose 1% of uniformly spread data, a cube around the query needs an edge of 0.10 in 2 dimensions, 0.63 in 10 dimensions and 0.955 in 100 dimensions. The "neighborhood" covers nearly the whole range of every feature.</p>
  <p class="notes-only">Real data are rarely spread uniformly. They often lie near a surface of much lower dimension, which is why k-NN works far better on, say, good embedding vectors than this experiment suggests. Still, the remedy is always the same: fewer, more informative features, by selecting them or by reducing the dimension first (Chapter 5).</p>
  <div class="speaker">Blue curve first: at 100 features the nearest point is 70% as far as the farthest. Then the orange one: a 1% neighborhood spans 96% of every feature's range.</div>
</section>'''

WHEN = r'''<section class="unit" data-id="c04-s07-when" data-title="When to use k-NN">
  <h3 class="sub">When to use k-NN</h3>
  <div class="ccards">
    ''' + card('p-green', 'target', 'Strengths', '<ul><li>no training: new data count at once</li><li>any boundary shape</li><li>easy to explain: “these five past cases”</li><li>one method for classes and numbers</li></ul>', f=False) + r'''
    ''' + card('p-rose', 'warn', 'Limits', '<ul><li>slow predictions, all data in memory</li><li>needs scaled, relevant features</li><li>weak with many features</li><li>small k copies label noise</li></ul>') + r'''
    ''' + card('p-blue', 'search', 'Good uses', '<ul><li>a quick baseline to beat</li><li>recommendations: “users like you”</li><li>anomalies: far from every neighbor</li><li>search over embeddings</li></ul>') + r'''
  </div>
  <p class="notes-only">Use k-NN for small or medium data sets with a modest number of meaningful features, as a quick baseline, and wherever "find similar cases" is the actual task: recommending items liked by similar users, flagging an example as unusual because even its nearest neighbors are far away, or retrieving the stored documents whose embedding vectors are closest to a question (Chapter 13). Avoid it for millions of rows with hard limits on prediction time, and for hundreds of raw features, unless the dimension is reduced first.</p>
  <div class="speaker">Strengths, limits, uses: one card per click. If a complicated model cannot beat k-NN, the complicated model is not earning its keep.</div>
</section>'''

SUM = r'''<section class="unit" data-id="c04-s07-sum" data-title="Take-aways">
  <h3 class="sub">Take-aways</h3>
  <ul>
    <li class="f">k-NN stores the data and predicts by a vote (or an average) of the \(k\) nearest examples: lazy learning.</li>
    <li class="f">The distance is the model: pick it with care and scale the features first.</li>
    <li class="f">Small \(k\) overfits, large \(k\) underfits. Choose \(k\) by cross-validation.</li>
    <li class="f">Training is free, prediction costs \(n\) distances, and many features make "nearest" meaningless.</li>
    <li class="f"><b>Next section:</b> decision trees, which learn a set of if-then rules.</li>
  </ul>
  <div class="speaker">k-NN is the baseline to beat. If a complicated model cannot beat it, the complicated model is not earning its keep.</div>
</section>'''

g = lambda k: U.get(P + k)
teaching = [HEAD, g('glance'), IDEA, ALGO, TRAIN, LAZY, DIST, SCALE, g('sim'), K, CVK, WEIGHTED, REGRESS, COST, WHEN, g('check'), SUM]
a = U.span(P + 'head')[0]; b = U.span(P + 'sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]

m = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
meta = json.loads(m.group(2))
gl = meta['glossary']
gl['eager learning'] = 'Learning that does its work at training time, compressing the data into parameters, so that predictions are cheap.'
gl['Chebyshev distance'] = 'The largest absolute coordinate difference between two points.'
U.s = U.s[:m.start(2)] + '\n' + json.dumps(meta, indent=2, ensure_ascii=False) + '\n' + U.s[m.end(2):]
U.save()
print('4.7: units rewritten' + (' (refresh)' if IDEMP else ''))
