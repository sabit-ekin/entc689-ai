"""Section 4.10 in the Chapter 1 layout. The pictures come from the Supervised Machine Learning deck, slides 141-162
(support vector machines), recreated with the section's own data. Keeps both c4svm simulations with their predictions,
the poll, the Python and the exercise. Adds: the SVM labeled (hyperplane, margin, support vectors), three lines and their
margins, the geometry of the margin, the boundary from the support vectors alone, the training procedure as a flowchart,
the slack of every violating point, three values of C, the hinge loss with its three zones and why it is used, the lift to
3D as an animation (c4svmlift), the kernel trick with the three common kernels, the deck's kernel examples worked by hand,
the RBF kernel as bumps, three kernels on the same data, where SVMs are used, and the comparison with logistic regression.
Figures and quoted numbers come from fig410.json (run fig410.py first).
Idempotent.    cd site && python3 ../tools/figures/layout410.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig410.json')))
PATH = 'lectures/ch04/10-svm.html'
U = Units(PATH)
P = 'c04-s10-'
IDEMP = U.has(P + 'what')
def fill(s):
    s = re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)
    assert '@@' not in s
    return s

HEAD = r'''<section class="unit section-head" data-id="c04-s10-head" data-title="Support vector machines">
  <h2>Support vector machines</h2>
  <p>When two classes can be separated by a line, infinitely many lines do the job. The support vector machine picks the one that stays as far as possible from both classes. A device called a kernel then lets the same idea draw curved boundaries.</p>
  <div class="goals f"><b>After this section you can</b>
    <ul>
      <li>state the maximum-margin problem, compute a margin width, and identify the support vectors,</li>
      <li>explain the soft margin, the role of \(C\), and why the hinge loss gives sparse solutions,</li>
      <li>evaluate linear, polynomial and radial basis function (RBF) kernels by hand, and explain the role of \(\gamma\),</li>
      <li>choose a kernel, and decide when a support vector machine (SVM) is a sensible choice.</li>
    </ul>
  </div>
  <div class="speaker">Recall logistic regression from 4.3: it also draws a line. Today's question is which line, and why.</div>
</section>'''

WHAT = r'''<section class="unit" data-id="c04-s10-what" data-title="What is an SVM?">
  <h3 class="sub">What is a support vector machine?</h3>
  <figure>@@what@@
    <figcaption><b>Figure.</b> An SVM trained on @@w_n@@ points. The solid line separates the classes; the shaded band between the dashed lines is the margin; the circled points are the support vectors.</figcaption>
  </figure>
  <p class="f">A <dfn>support vector machine</dfn> (SVM) separates two classes with the line that stays as far as possible from both. The empty band is the <dfn>margin</dfn>; the points on its edge are the <dfn>support vector</dfn>s.</p>
  <p class="notes-only">With two features the boundary is a line, with three a plane, and with \(d\) features a flat surface of dimension \(d - 1\), called a <dfn>hyperplane</dfn>. Everything in this section works the same in any number of dimensions; the pictures are two-dimensional because a page is. The model was introduced by Cortes and Vapnik in 1995, building on the maximum-margin classifier of Boser, Guyon and Vapnik (1992). The same idea also exists for regression (support vector regression), where the band is placed around a fitted line and errors smaller than the band are ignored; this section treats classification.</p>
  <p class="notes-only">In the figure only @@w_nsv@@ points touch the band. Remove any of the other points and nothing changes; move a circled point and the whole boundary moves. That is where the name comes from: the boundary rests on these few vectors.</p>
  <div class="speaker">Data first, then the line and band, then the labels. Ask: which points hold the line in place?</div>
</section>'''

IDEA = r'''<section class="unit" data-id="c04-s10-idea" data-title="Which line is best?">
  <h3 class="sub">Which line is best?</h3>
  <figure>@@idea@@
    <figcaption><b>Figure.</b> Three lines that classify every training point correctly, each with the widest empty band it allows. The band widths are computed from the data.</figcaption>
  </figure>
  <p class="f">All three lines make no training errors. The SVM picks the widest band: @@i3@@, against @@i1@@ and @@i2@@.</p>
  <p class="notes-only">Line 1 passes close to points of both classes. A new point that lands just beside one of them, a little noise in a measurement, can flip to the wrong side. The SVM line leaves the most room on both sides, so small disturbances of the inputs do not change its answers. That is the argument for a wide margin: a boundary that is robust to noise in the inputs, and, as statistical learning theory makes precise, one that tends to generalize well. For a fixed direction of the line, the widest band is found by sliding the line to the middle of the gap between the classes; the SVM also turns the line to the direction with the widest gap.</p>
  <div class="speaker">Ask the class to vote for line 1, 2 or 3 before revealing the widths. Then ask: which points could I delete without moving the third line?</div>
</section>'''

GEOM = r'''<section class="unit" data-id="c04-s10-geom" data-title="Margin and geometry">
  <h3 class="sub">Margin and geometry</h3>
  <p class="f">Labels \(y_i = \pm 1\), score \(\class{sym-f}{f}(\mathbf{x}) = \class{sym-w}{\mathbf{w}}^\top\mathbf{x} + \class{sym-b}{b}\), prediction \(\hat y = \operatorname{sign} f(\mathbf{x})\). Scale \(\mathbf{w}\) and \(b\) so that the closest points have \(|f| = 1\).</p>
  <figure>@@geom@@
    <figcaption><b>Figure.</b> \(\mathbf{w}\) is perpendicular to the boundary. The dashed lines \(f = \pm 1\) lie \(1/\lVert\mathbf{w}\rVert\) on either side of it, so the margin is \(2/\lVert\mathbf{w}\rVert\) wide.</figcaption>
  </figure>
  <p class="notes-only">Why the distance is \(|f(\mathbf{x})|/\lVert\mathbf{w}\rVert\): moving a point by a distance \(t\) along the unit vector \(\mathbf{w}/\lVert\mathbf{w}\rVert\) changes its score by \(t\lVert\mathbf{w}\rVert\), and the boundary is where the score is 0. A numerical check: with \(\mathbf{w} = (3, 4)\) and \(b = -10\), the point \((4, 2)\) has \(f = 12 + 8 - 10 = 10\) and \(\lVert\mathbf{w}\rVert = 5\), so it lies 2 units from the boundary.</p>
  <p class="notes-only">For the SVM in the figure, \(\mathbf{w} = @@w_w@@\), \(b = @@w_b@@\) and \(\lVert\mathbf{w}\rVert = @@w_nw@@\), so the margin is \(2/@@w_nw@@ = @@w_m@@\). The circled point has \(f = @@g_f@@\) and lies \(@@g_f@@/@@w_nw@@ = @@g_d@@\) from the boundary. The scaling step is the key trick: \(\mathbf{w}\) and \(b\) can be multiplied by any positive number without moving the line, so we are free to fix the closest score at 1. After that, "widest margin" and "shortest \(\mathbf{w}\)" are the same thing.</p>
  <div class="speaker">Draw w perpendicular to the line. Emphasize the scaling trick: we fix the closest score to 1, so "wide margin" becomes "short w".</div>
</section>'''

PROBLEM = r'''<section class="unit" data-id="c04-s10-problem" data-title="The hard-margin problem">
  <h3 class="sub">The hard-margin problem, and the support vectors</h3>
  <div class="eq f">$$ \min_{\mathbf{w},\,b}\ \tfrac12 \lVert \mathbf{w}\rVert^2 \quad\text{subject to}\quad y_i\,(\mathbf{w}^\top\mathbf{x}_i + b) \ge 1 \ \text{ for every } i $$</div>
  <figure>@@only@@
    <figcaption><b>Figure.</b> Left: the SVM trained on all the points. Right: trained on the support vectors alone. The solution is identical.</figcaption>
  </figure>
  <p class="notes-only">Widest margin means smallest \(\lVert\mathbf{w}\rVert\), and squaring it gives a smooth bowl. The constraints say every point is on its own side, at least on the margin line. This is the <dfn>hard margin</dfn>: no training point may enter the band, so it exists only for data that a line separates perfectly. Points with \(y_i f(\mathbf{x}_i) = 1\) exactly lie on the margin lines; these are the support vectors, and the figure shows that they alone determine \(\mathbf{w}\) and \(b\).</p>
  <p class="notes-only">The smallest example has one point per class: \(\mathbf{x}_+ = (2, 2)\) with \(y = +1\) and \(\mathbf{x}_- = (0, 0)\) with \(y = -1\). The solution is \(\mathbf{w} = (0.5, 0.5)\), \(b = -1\). Check: \(f(\mathbf{x}_+) = 1\) and \(f(\mathbf{x}_-) = -1\), so both constraints hold with equality and both points are support vectors. The margin is \(2/\lVert\mathbf{w}\rVert = 2.83\), exactly the distance between the two points: the boundary is their perpendicular bisector.</p>
  <aside class="aside"><b>One answer.</b> The objective is a bowl and the constraints are linear, so there is a single global minimum. No local minima, no dependence on a starting point.</aside>
  <div class="speaker">Left panel first, then the right one. Ask what would happen if we deleted a circled point instead.</div>
</section>'''

SOLVE = r'''<section class="unit" data-id="c04-s10-solve" data-title="How an SVM is trained">
  <h3 class="sub">How an SVM is trained and used</h3>
  <figure>@@flow@@</figure>
  <p class="f">Training solves a quadratic program (QP) with constraints, usually by sequential minimal optimization (SMO). No gradient descent over all the weights, as in neural networks.</p>
  <p class="notes-only">A <dfn>quadratic program</dfn> minimizes a quadratic function under linear constraints. The SVM is usually solved in its <em>dual</em> form, with one weight \(\class{sym-alpha}{\alpha_i} \ge 0\) per training point instead of the weight vector \(\mathbf{w}\); the support vectors are exactly the points with \(\alpha_i &gt; 0\). The standard algorithm is <dfn>sequential minimal optimization</dfn> (SMO, Platt 1998). The constraint \(\sum_i \alpha_i y_i = 0\) means one \(\alpha\) cannot change alone, so SMO picks the two that violate the optimality conditions most, solves that two-variable problem exactly in closed form, and repeats. The library LIBSVM, which scikit-learn's <code>SVC</code> uses, is built on this method, and so are the simulations in this section and the figures here: the SVM in the first figure needed @@w_nsv@@ support vectors and a handful of SMO steps.</p>
  <div class="speaker">Follow the arrows once. The settings box matters: C and gamma are chosen before solving, on validation data.</div>
</section>'''

SOFT = r'''<section class="unit" data-id="c04-s10-soft" data-title="Soft margin and slack">
  <h3 class="sub">Real data overlap: the soft margin</h3>
  <div class="eq f">$$ \min_{\mathbf{w},\,b,\,\xi}\ \tfrac12 \lVert \mathbf{w}\rVert^2 + \class{sym-C}{C}\sum_i \class{sym-xi}{\xi_i} \quad\text{subject to}\quad y_i\,(\mathbf{w}^\top\mathbf{x}_i + b) \ge 1 - \xi_i ,\ \ \xi_i \ge 0 $$</div>
  <figure>@@soft@@
    <figcaption><b>Figure.</b> A soft-margin SVM with \(C = 1\) on @@s_n@@ overlapping points. Every point that falls short of its own margin line gets a slack \(\xi_i\) and a segment that shows it.</figcaption>
  </figure>
  <p class="notes-only">If the classes overlap, no line satisfies every hard-margin constraint. The <dfn>soft margin</dfn> gives each point a <dfn>slack variable</dfn> \(\xi_i \ge 0\), how far it falls short of the margin, and charges \(C\) per unit of slack. The first term still asks for a wide margin; the second penalizes violations; \(C\) sets the exchange rate between them. In the figure @@s_n0@@ points have \(\xi = 0\), @@s_n1@@ are inside the band but on the correct side (\(0 &lt; \xi \le 1\)), and @@s_n2@@ is on the wrong side (\(\xi &gt; 1\)). The slacks add up to @@s_xi@@. Every point with \(\xi_i &gt; 0\) is a support vector, along with the points exactly on the margin lines: @@s_nsv@@ in all.</p>
  <div class="speaker">The equation first, then the picture. Point at the purple segment: that point is misclassified, and it costs more than one unit of slack.</div>
</section>'''

CVALS = r'''<section class="unit" data-id="c04-s10-cvals" data-title="The role of C">
  <h3 class="sub">The role of C</h3>
  <figure>@@cvals@@
    <figcaption><b>Figure.</b> The same @@s_n@@ points fitted with three values of \(C\). Circled: the support vectors.</figcaption>
  </figure>
  <ul>
    <li class="f"><b>Small \(C\):</b> violations are cheap. Wide margin, many support vectors, a smoother and more biased boundary.</li>
    <li class="f"><b>Large \(C\):</b> violations are expensive. Narrow margin, few support vectors, close to the hard margin.</li>
  </ul>
  <p class="notes-only">The numbers: at \(C = 0.01\) the margin is @@c1_m@@ wide and @@c1_sv@@ of the @@s_n@@ points are support vectors (@@c1_e@@ training errors); at \(C = 1\) it is @@c2_m@@ with @@c2_sv@@ support vectors (@@c2_e@@ error); at \(C = 100\) it is @@c3_m@@ with @@c3_sv@@ (@@c3_e@@ error). \(C\) plays the role that \(1/\lambda\) plays in regularized regression (4.6): large \(C\) means weak regularization. It is a hyperparameter, chosen on validation data, usually on a logarithmic grid such as 0.01, 0.1, 1, 10, 100.</p>
  <div class="speaker">One panel per click. Ask before each: wider or narrower than the last?</div>
</section>'''

HINGE = r'''<section class="unit" data-id="c04-s10-hinge" data-title="The hinge loss">
  <h3 class="sub">The same problem as a loss: the hinge</h3>
  <div class="eq f">$$ \min_{\mathbf{w},\,b}\ \tfrac12 \lVert \mathbf{w}\rVert^2 + C\sum_i \underbrace{\max\bigl(0,\ 1 - y_i f(\mathbf{x}_i)\bigr)}_{\text{hinge loss } \ell_i} $$</div>
  <figure>@@hinge@@
    <figcaption><b>Figure.</b> Four losses against \(y\,f(\mathbf{x})\): negative means misclassified, 0 to 1 means inside the margin, above 1 means safely beyond it. Only the hinge is exactly zero there.</figcaption>
  </figure>
  <p class="notes-only">At the optimum each slack is as small as its constraint allows, \(\xi_i = \max(0,\ 1 - y_i f(\mathbf{x}_i))\). Substituting gives the same problem with no constraints: a squared-norm penalty plus the <dfn>hinge loss</dfn>. Values: \(y f = 2.5\) costs 0, \(y f = 0.4\) costs 0.6 (correct, but inside the band), \(y f = -1\) costs 2. The logistic loss of 4.3 is never exactly zero (0.079 at \(y f = 2.5\)), and the squared loss \((1 - y f)^2\) even grows again for confident points: 2.25 at \(y f = 2.5\), more than the 0.6 of a point inside the margin.</p>
  <div class="speaker">The zones and the 0/1 loss show first, then the hinge, then the two other losses. The corner at 1 is the margin.</div>
</section>'''

WHYHINGE = r'''<section class="unit" data-id="c04-s10-whyhinge" data-title="Why the hinge?">
  <h3 class="sub">Why the hinge, and not the squared or log loss?</h3>
  <div class="ccards">
    ''' + card('p-green', 'ruler', 'It enforces a margin', '<ul><li>logistic loss keeps pushing every point</li><li>squared loss even punishes confident points</li><li>the hinge stops caring once \\(y f \\ge 1\\)</li></ul>', f=False) + r'''
    ''' + card('p-blue', 'filter', 'It gives sparse solutions', '<ul><li>zero loss beyond the margin</li><li>most points then have \\(\\alpha_i = 0\\)</li><li>the few others are the support vectors</li></ul>') + r'''
    ''' + card('p-orange', 'bowl', 'Convex, but not smooth', '<ul><li>convex: one global optimum</li><li>a corner at \\(y f = 1\\): no derivative there</li><li>so: QP solvers, SMO or subgradients</li></ul>') + r'''
  </div>
  <p class="notes-only">The three cards are one fact seen three ways. Because the hinge is flat beyond the margin, points there contribute nothing to the objective and nothing to the solution: this is the loss-function explanation of support vectors, and it keeps the model compact, since prediction needs only the support vectors. The price of the flat part is the corner at \(y f = 1\). The loss is still convex, so there is a single optimum, but plain gradient descent does not apply directly; the Python code at the end of this section uses subgradient steps, which treat the corner by picking one of the slopes on either side.</p>
  <div class="speaker">One card per click. Ask which card explains the name "support vector machine" (the middle one).</div>
</section>'''

SVMPRED = r'''<section class="unit" data-id="c04-s10-svmpred" data-title="Predict: dragging a point">
  <h3 class="sub">Predict: drag a point far from the boundary</h3>
  <div data-widget="predict" data-answer="2" data-why="Only the ringed points (the support vectors) enter the solution. A point outside the margin has zero hinge loss and zero weight, before and after the move.">
    <p class="pq">You drag a point that is far from the boundary a little further away. The boundary…</p>
    <ul><li>follows the point</li><li>moves away from the point</li><li>does not move at all</li></ul>
  </div>
  <div class="speaker">Take a quick vote by show of hands, then go to the next slide and drag the point.</div>
</section>'''
SVMSIM = r'''<section class="unit" data-id="c04-s10-svmsim" data-title="Simulation: margin and support vectors">
  <h3 class="sub">Simulation: margin and support vectors</h3>
  <div class="bench reveal-target" data-widget="c4svm" data-title="Playground · Maximum margin and support vectors"></div>
  <p class="notes-only">The solid line is \(f(\mathbf{x}) = 0\), the dashed lines are \(f(\mathbf{x}) = \pm 1\), and ringed points are support vectors. Drag a ringed point and the whole boundary swings; drag any other point and nothing happens until it crosses a dashed line. With the separable starting points and \(C = 100\) the margin is 1.67 wide and rests on 2 support vectors. Lower \(C\) to 0.01: the margin widens to 4.70 and 26 of the 30 points become support vectors, because they are now inside the band. Then choose "Overlapping": no setting of \(C\) removes all training errors, and that is fine.</p>
  <div class="speaker">Drag a far point, then a ringed one. Slide C across its range and read the margin width and the support-vector count aloud.</div>
</section>'''

LIFT = r'''<section class="unit" data-id="c04-s10-lift" data-title="Lift the data: a circle becomes a plane">
  <h3 class="sub">When no line works: add a feature</h3>
  <div class="bench" data-widget="c4svmlift" data-title="Explainer · Lifting a ring into three dimensions"></div>
  <p class="notes-only">One class sits inside a ring of the other, and no straight line separates them in the plane. Add the feature \(z = x_1^2 + x_2^2\), the squared distance from the center: it is small for the inner class and large for the ring, so in the three features \((x_1, x_2, z)\) a flat plane \(z = c\) separates them. Seen from above, that plane cuts the bowl along the circle \(x_1^2 + x_2^2 = c\). A boundary that is <em>linear in the new features</em> is curved in the original ones.</p>
  <p class="notes-only">This is the general recipe for nonlinear classification with a linear method: map each point \(\mathbf{x}\) to a longer vector of features \(\class{sym-phi}{\varphi}(\mathbf{x})\) and separate linearly there. The difficulty is choosing the features. For a ring the right one is obvious. For real data it is not, and listing all products of the original features quickly becomes enormous: with 100 features there are 5,050 products of two of them and 171,700 products of three.</p>
  <div class="speaker">Let the animation run once. Before step 2 ask what feature would make the ring separable. Someone always says "the radius".</div>
</section>'''

KERNELS = r'''<section class="unit" data-id="c04-s10-kernels" data-title="The kernel trick">
  <h3 class="sub">The kernel trick</h3>
  <p class="f">The SVM uses the data only through dot products \(\mathbf{x}_i^\top\mathbf{x}_j\). Replace each by a <dfn>kernel</dfn> \(\class{sym-k}{k}(\mathbf{x}_i, \mathbf{x}_j) = \varphi(\mathbf{x}_i)^\top\varphi(\mathbf{x}_j)\):</p>
  <div class="eq f">$$ f(\mathbf{x}) = \sum_{i \,\in\, \text{support vectors}} \class{sym-alpha}{\alpha_i}\, y_i\, k(\mathbf{x}_i, \mathbf{x}) + b $$</div>
  <div class="ccards">
    ''' + card('p-slate', 'scale', 'Linear', '\\(k(\\mathbf{x},\\mathbf{z}) = \\mathbf{x}^\\top\\mathbf{z}\\)<br>a straight boundary') + r'''
    ''' + card('p-gold', 'wave', 'Polynomial', '\\(k(\\mathbf{x},\\mathbf{z}) = (\\mathbf{x}^\\top\\mathbf{z} + c)^p\\)<br>all products of up to \\(p\\) features') + r'''
    ''' + card('p-green', 'target', 'RBF (Gaussian)', '\\(k(\\mathbf{x},\\mathbf{z}) = e^{-\\gamma\\lVert\\mathbf{x}-\\mathbf{z}\\rVert^2}\\)<br>similarity by distance') + r'''
  </div>
  <p class="notes-only">The <dfn>kernel trick</dfn> trains in the feature space without ever building it: every place the algorithm needs \(\varphi(\mathbf{x}_i)^\top\varphi(\mathbf{x}_j)\), the kernel computes it from the original vectors. In the decision function above, \(\mathbf{x}_i\) are the training points, \(\mathbf{x}\) is the new point, \(\alpha_i\) is the weight each training point gets in training (zero for all but the support vectors), \(y_i = \pm 1\) its label and \(b\) the bias. The kernel decides the shape of the boundary: the <dfn>polynomial kernel</dfn> gives smooth curves, and the <dfn>RBF kernel</dfn> local, flexible ones. The RBF kernel is often written \(\exp(-\lVert\mathbf{x}-\mathbf{z}\rVert^2 / 2\sigma^2)\), which is the same with \(\gamma = 1/(2\sigma^2)\).</p>
  <div class="speaker">The key sentence: the algorithm only ever asks "how similar are these two points?", so we are free to change what similar means.</div>
</section>'''

KERNELEX = r'''<section class="unit" data-id="c04-s10-kernelex" data-title="Kernels by hand">
  <h3 class="sub">Three kernels, worked by hand</h3>
  <div class="example" data-title="Three kernels on the same pair of points">
    <div class="ex-prob"><p>Take \(\mathbf{x} = (1, 2)\), \(\mathbf{z} = (3, 4)\). Compute the linear kernel, the polynomial kernel (\(c = 1, p = 2\)), and the RBF kernel (\(\gamma = 0.5\)) between \(\mathbf{x}\) and a near point \((1.5, 2.2)\) and a far point \((5, 6)\).</p></div>
    <div class="ex-sol"><ol class="ex-steps">
      <li><span>Linear: \(\mathbf{x}^\top\mathbf{z} = 1\cdot 3 + 2\cdot 4 = 11\).</span></li>
      <li><span>Polynomial: \((11 + 1)^2 = 144\), equal to \(\varphi(\mathbf{x})^\top\varphi(\mathbf{z}) = 1 + 6 + 16 + 9 + 48 + 64\) for six features \(\varphi\).</span></li>
      <li><span>RBF: \(k = e^{-0.5\cdot @@e_dn@@} = @@e_kn@@\) for the near point, \(k = e^{-0.5\cdot @@e_df@@} \approx @@e_kf@@\) for the far one.</span></li>
    </ol><p class="ex-ans">11, 144, 0.865 (very similar) and practically 0 (no influence).</p></div>
  </div>
  <p class="notes-only">The six features are \(\varphi(\mathbf{v}) = (1, \sqrt2 v_1, \sqrt2 v_2, v_1^2, \sqrt2 v_1v_2, v_2^2)\), so \(\varphi(\mathbf{x}) = (1, \sqrt2, 2\sqrt2, 1, 2\sqrt2, 4)\) and \(\varphi(\mathbf{z}) = (1, 3\sqrt2, 4\sqrt2, 9, 12\sqrt2, 16)\), and their dot product is the sum in step 2. The squared distances in step 3 are \(0.5^2 + 0.2^2 = @@e_dn@@\) and \(4^2 + 4^2 = @@e_df@@\). The polynomial kernel computed a six-dimensional dot product from two-dimensional inputs, with one dot product and one squaring. The feature \(x_1^2 + x_2^2\) that solved the ring is a combination of entries of \(\varphi\), so this kernel can draw circles. The RBF kernel's feature space has infinitely many dimensions, which is no obstacle, because we never go there.</p>
  <div class="speaker">Do the polynomial step on the board both ways. The point: same number, one line of work instead of six features.</div>
</section>'''

RBF = r'''<section class="unit" data-id="c04-s10-rbf" data-title="RBF: a bump on every support vector">
  <h3 class="sub">The RBF kernel: a bump on every support vector</h3>
  <figure>@@rbf@@
    <figcaption><b>Figure.</b> Left: the RBF kernel falls from 1 to 0 with distance, faster for larger \(\gamma\). Right: an RBF SVM on @@r_n@@ points on a line (\(\gamma = 1\), \(C = 10\)); its @@r_nsv@@ support vectors each carry a bump, and \(f(x)\) is their sum.</figcaption>
  </figure>
  <p class="f">\(\class{sym-gamma}{\gamma}\) sets the width of the bumps. Large \(\gamma\): narrow bumps, a wiggly boundary (overfitting). Small \(\gamma\): wide bumps, a smooth one.</p>
  <p class="notes-only">Each support vector contributes \(\alpha_i y_i\, k(\mathbf{x}_i, \mathbf{x})\) to the score: a bump centered on itself, up for class B and down for class A, with height set by its weight \(\alpha_i\). The score \(f(\mathbf{x})\) is the sum of the bumps plus \(b\), and the boundary is where it crosses zero. In the 1-D example the middle class is fenced in by two crossings, something no single threshold on \(x\) could do. A very large \(\gamma\) makes each bump so narrow that the boundary wraps around single training points; a very small \(\gamma\) makes the bumps so wide that the boundary is nearly straight.</p>
  <div class="speaker">Left panel first: one formula, four widths. Then the right panel: the dashed bumps add up to the solid curve.</div>
</section>'''

RBFPRED = r'''<section class="unit" data-id="c04-s10-rbfpred" data-title="Predict: raising gamma">
  <h3 class="sub">Predict: raise γ</h3>
  <div data-widget="predict" data-answer="2" data-why="At γ = 1 the ring is fitted with 14 support vectors. At γ = 10 the bumps are so narrow that 32 of the 36 points must each carry their own: the model is memorizing.">
    <p class="pq">The ring data are fitted with an RBF kernel at γ = 1. You raise γ to 10. The number of support vectors…</p>
    <ul><li>drops to a handful</li><li>stays about the same</li><li>rises to nearly all the points</li></ul>
  </div>
  <div class="speaker">Take a quick vote by show of hands, then go to the next slide and slide gamma.</div>
</section>'''
RBFSIM = r'''<section class="unit" data-id="c04-s10-rbfsim" data-title="Simulation: the RBF kernel">
  <h3 class="sub">Simulation: the RBF kernel and γ</h3>
  <div class="bench reveal-target" data-widget="c4svm" data-kernel="rbf" data-set="ring" data-title="Playground · RBF kernel on a ring"></div>
  <p class="notes-only">Switch to "Linear" first: the best straight line misclassifies 13 of the 36 points. Back on the RBF kernel, lower \(\gamma\) and the boundary relaxes into a smooth loop; raise it and the boundary tightens around individual points. \(C\) and \(\gamma\) interact, so in practice they are tuned together on a grid.</p>
  <div class="speaker">Sweep γ from 0.1 to 10 and narrate smooth → wiggly. Then drag an inner point outward through the ring.</div>
</section>'''

WHICHK = r'''<section class="unit" data-id="c04-s10-whichk" data-title="Linear, polynomial or RBF?">
  <h3 class="sub">Linear, polynomial or RBF?</h3>
  <figure>@@kern3@@
    <figcaption><b>Figure.</b> Three kernels on the same 80 training points (\(C = 1\)), scored on 1,000 held-out points from the same source.</figcaption>
  </figure>
  <p class="notes-only">The linear kernel draws one straight line and misses the tips of the moons (@@k_l@@% held-out accuracy). The cubic polynomial bends the line into an S (@@k_p@@%), and the RBF kernel follows the moons most closely (@@k_r@@%), with @@k_lsv@@, @@k_psv@@ and @@k_rsv@@ support vectors. In practice: try the linear kernel first when there are many features, as with text, where the classes are often already nearly linearly separable; otherwise the RBF kernel is the usual default, with \(C\) and \(\gamma\) tuned together. Polynomial kernels of high degree produce very large kernel values, which makes them numerically delicate and prone to overfitting; degrees above about 5 are rarely useful.</p>
  <div class="speaker">One panel per click. Ask the class to predict the shape of each boundary before it appears.</div>
</section>'''

PRACTICE = r'''<section class="unit" data-id="c04-s10-practice" data-title="Using SVMs in practice">
  <h3 class="sub">Using SVMs in practice</h3>
  <div class="box pit f"><b>Pitfall · Scale the features</b>
    <p>Margins and RBF similarities are built from distances. A feature measured in large units dominates them, as it did for k-nearest neighbors (k-NN) in 4.7. Standardize every feature, using the mean and standard deviation of the training set only.</p>
  </div>
  <ul>
    <li class="f"><b>Good fit:</b> small to medium datasets, many features, a reasonably clean separation.</li>
    <li class="f"><b>Poor fit:</b> very large datasets (kernel training time grows roughly with the square to the cube of the number of points), heavy class overlap, or when you need probabilities.</li>
    <li class="f"><b>To tune:</b> \(C\), and \(\gamma\) for the RBF kernel, together on a logarithmic grid.</li>
  </ul>
  <p class="notes-only">An SVM outputs a score, not a probability. Libraries can convert scores to probabilities with an extra fitting step, but if calibrated probabilities are the goal, logistic regression is the more direct tool. For very large or very high-dimensional sparse data, such as word counts, a <em>linear</em> SVM is fast and remains a strong baseline. For kernels, both training and prediction get slower as the number of support vectors grows.</p>
  <div class="speaker">Historical note: before deep learning took over image recognition around 2012, SVMs on hand-designed features were a standard approach in that field.</div>
</section>'''

USES = r'''<section class="unit" data-id="c04-s10-uses" data-title="Where SVMs are used">
  <h3 class="sub">Where SVMs are used</h3>
  <div class="ccards">
    ''' + card('p-blue', 'mail', 'Text and spam', 'a linear SVM on word counts: thousands of features, a clean margin') + r'''
    ''' + card('p-purple', 'image', 'Images', 'classifiers on hand-designed image features, the standard before deep learning') + r'''
    ''' + card('p-rose', 'heart', 'Medicine and biology', 'diagnosis from many measurements and few patients') + r'''
    ''' + card('p-gold', 'gear', 'Fault detection', 'healthy or faulty from sensor features of machines') + r'''
  </div>
  <div class="logo-grid compact f" data-widget="logos"><a href="https://scikit-learn.org/stable/modules/svm.html" data-logo="scikitlearn"><b>scikit-learn SVC</b></a></div>
  <p class="notes-only">The common thread: many features, a moderate number of examples, and classes that are close to separable once the features are well chosen. Gene-expression data is the extreme case, with thousands of measurements per patient and often only a few hundred patients. In scikit-learn the kernel SVM is <code>SVC</code> and the fast linear version is <code>LinearSVC</code>; the code at the end of this section uses <code>SVC</code>.</p>
  <div class="speaker">One card per click. Ask the class for a problem from their own field with many features and few examples.</div>
</section>'''

VSLOG = r'''<section class="unit" data-id="c04-s10-vslog" data-title="SVM or logistic regression?">
  <h3 class="sub">SVM or logistic regression?</h3>
  <div class="c4b-tbl f"><table>
    <tr><th></th><th>Logistic regression (4.3)</th><th>Support vector machine</th></tr>
    <tr><th>Objective</th><td>fit probabilities</td><td>maximize the margin</td></tr>
    <tr><th>Loss</th><td>log loss (cross-entropy)</td><td>hinge loss</td></tr>
    <tr><th>Output</th><td>a probability</td><td>a score; its sign is the class</td></tr>
    <tr><th>Points that matter</th><td>all of them, weighted</td><td>only the support vectors</td></tr>
    <tr><th>Boundary</th><td>linear, unless you add features</td><td>linear, or curved with a kernel</td></tr>
    <tr><th>Large datasets</th><td>easy</td><td>linear: easy; kernel: slow</td></tr>
  </table></div>
  <p class="f">Need probabilities: logistic regression. Need a curved boundary on a medium-sized dataset: an RBF SVM.</p>
  <p class="notes-only">With a linear kernel the two models are close relatives: both minimize a squared-norm penalty plus a loss of \(y f(\mathbf{x})\), and they differ only in the loss (compare the hinge figure above). On many datasets their accuracies are nearly the same. The differences that matter in practice are the ones in the table: probabilities, sparsity in the training points, and the kernel.</p>
  <div class="speaker">Read two rows aloud and let the class fill in the rest from what they have seen today.</div>
</section>'''

SUM = r'''<section class="unit" data-id="c04-s10-sum" data-title="Take-aways">
  <h3 class="sub">Take-aways</h3>
  <ul>
    <li class="f">An SVM is a geometric classifier: the boundary with the widest margin, \(2/\lVert\mathbf{w}\rVert\). Only the support vectors determine it.</li>
    <li class="f">Soft margin: \(\tfrac12\lVert\mathbf{w}\rVert^2 + C\sum_i \max(0, 1 - y_i f(\mathbf{x}_i))\). \(C\) trades margin width against violations.</li>
    <li class="f">The kernel trick swaps dot products for a similarity \(k(\mathbf{x},\mathbf{z})\) and makes the boundary curved. For the RBF kernel, \(\gamma\) sets how local the model is.</li>
    <li class="f">Scale the features. Tune \(C\) and \(\gamma\) together on validation data.</li>
    <li class="f"><b>Next section:</b> naive Bayes, a classifier built from probabilities instead of geometry.</li>
  </ul>
  <div class="speaker">One-sentence summary: logistic regression asks how probable, the SVM asks how far.</div>
</section>'''

g = lambda k: U.get(P + k)
teaching = [HEAD, g('glance'), WHAT, IDEA, GEOM, PROBLEM, SOLVE, SOFT, CVALS, HINGE, WHYHINGE, SVMPRED, SVMSIM,
            LIFT, KERNELS, KERNELEX, RBF, RBFPRED, RBFSIM, WHICHK, PRACTICE, USES, VSLOG, g('check'), SUM]
a = U.span(P + 'head')[0]; b = U.span(P + 'sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]

m = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
meta = json.loads(m.group(2))
sy = meta['symbols']
sy['w'] = 'w: the weight vector. It is perpendicular to the decision boundary, and the margin is 2/‖w‖ wide.'
sy['f'] = 'f(x) = wᵀx + b: the decision score. Its sign is the predicted class; its size grows with the distance from the boundary.'
sy['alpha'] = 'α_i: the weight of training point i in the dual solution. It is zero for every point that is not a support vector.'
sy['k'] = 'k(x, z): a kernel. It returns the dot product of x and z after both have been mapped to a new feature space.'
gl = meta['glossary']
gl['hyperplane'] = 'A flat boundary of dimension d − 1 in a space of d features: a line in the plane, a plane in three dimensions.'
gl['quadratic program'] = 'An optimization problem with a quadratic objective and linear constraints. Training an SVM is one.'
gl['sequential minimal optimization'] = 'The standard SVM training algorithm (SMO): repeatedly pick two dual weights and solve for them exactly.'
U.s = U.s[:m.start(2)] + '\n' + json.dumps(meta, indent=2, ensure_ascii=False) + '\n' + U.s[m.end(2):]
U.save()
print('4.10: units rewritten' + (' (refresh)' if IDEMP else ''))
