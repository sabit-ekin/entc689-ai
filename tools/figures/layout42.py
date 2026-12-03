"""Section 4.2 in the Chapter 1 layout, extended with the Supervised ML deck (slides 42-59).
Keeps the section's own units and widgets (loss, rule, story, eta, thm, lab, check, the Python) and adds the deck's
material as new units: why iterate, gradient descent in one picture, the loss and the line moving together, the
gradient of the squared error, the algorithm, the worked example and its first three steps, learning curves,
least squares versus gradient descent, and the three variants. Figures come from fig42.json (run fig42.py first).
Idempotent.    cd site && python3 ../tools/figures/layout42.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig42.json')))
PATH = 'lectures/ch04/02-gradient-descent.html'
U = Units(PATH)
keep = {k: U.get(k) for k in ['l4-glance', 'l4-loss', 'l4-rule', 'l4-story', 'l4-eta', 'l4-thm', 'l4-lab', 'l4-check']}

def fill(s): return re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)

HEAD = r'''<section class="unit section-head" data-id="l4-sec-gd" data-title="Gradient descent">
  <h2>Gradient descent</h2>
  <p>Least squares has a formula for the best line. Almost no other model does. Gradient descent finds the minimum of a loss by walking downhill, one small step at a time, and it is the engine behind nearly every model in this course.</p>
  <div class="goals f"><b>After this section you can</b>
    <ul><li>explain why an iterative method is needed even when a formula exists,</li><li>write the update rule and compute the gradient of a squared-error loss, by hand and in vector form,</li><li>run gradient descent step by step on a small example,</li><li>choose a learning rate and a stopping rule, and predict when a run diverges,</li><li>tell batch, stochastic and mini-batch gradient descent apart, and explain what momentum adds.</li></ul>
  </div>
  <div class="speaker">Section opener: Section 4.1 found the best line with a formula. This section finds the same line by walking downhill, a method that works for every model that follows.</div>
</section>'''

WHY = r'''<section class="unit" data-id="c04-s02-why" data-title="Why not always use the formula?">
  <h3 class="sub">Why not always use the formula?</h3>
  <div class="ccards">@@cards_why@@</div>
  <p class="notes-only">Section 4.1 solved linear regression in one shot: set the gradient of the loss to zero and solve the normal equations \(X^\top X\,\mathbf w = X^\top \mathbf y\). That route has three costs. It needs every example in memory at the same time. Forming and solving the \((d+1)\times(d+1)\) system takes about \(nd^2 + d^3\) operations, which is fine for ten features and hopeless for a million. And it exists only because the squared error of a linear model happens to have a gradient that is linear in the parameters: for logistic regression (Section 4.3) or a neural network (Chapter 6), "gradient = 0" has no algebraic solution.</p>
  <p class="notes-only"><dfn>Gradient descent</dfn> avoids all three. It needs only the gradient at the current parameters, which it can compute from all the data or from a small batch, and it works for any loss that can be differentiated. For linear regression the loss is convex, so gradient descent reaches the same answer as the formula; it simply approaches it step by step instead of jumping there.</p>
  <div class="speaker">Recall the limits slide at the end of 4.1. Gradient descent is the answer to all three cards.</div>
</section>'''

RSPIC = r'''<section class="unit" data-id="c04-s02-rspic" data-title="Trial and error, pictured">
  <h3 class="sub">Trial and error, pictured</h3>
  <figure>@@rspic@@
    <figcaption><b>Figure.</b> A bowl-shaped loss \(J(\mathbf{w})\) above its contour map. From each point, try a few directions and keep the one that lowers the loss most.</figcaption>
  </figure>
  <p class="notes-only">Think of the loss as a bowl over the plane of parameters \(\mathbf{w} = (w_1, w_2)\); the contour map below it is the bowl seen from above, and the bottom of the bowl sits over the centre of the map. Here the bowl is \(J(\mathbf{w}) = w_1^2 + 2w_2^2\). From \(\mathbf{w}^0\) the search tries five random directions, each a step of length 1 (dotted), and keeps the one that lowers \(J\) most (solid). Only two of the five go downhill at each step, yet keeping the best is enough: \(J\) falls from 8.34 at \(\mathbf{w}^0\) to 4.59 at \(\mathbf{w}^1\) and 1.51 at \(\mathbf{w}^2\). The simulation that follows runs the same idea on the loss of the 40 course points.</p>
  <div class="speaker">Point at the dotted arrows first: most directions are wasted. Then ask what would tell us the best direction without trying any (the gradient).</div>
</section>'''

SEARCH = r'''<section class="unit" data-id="c04-s02-search" data-title="Trial and error">
  <h3 class="sub">Trial and error: try directions, keep the best</h3>
  <div class="bench" data-widget="c4search" data-title="Playground · Random search on the loss map"></div>
  <p class="notes-only">Before using any calculus, here is the simplest way to walk downhill. From the current parameters \((w, b)\), try a few random directions, each a step of length \(\alpha\). Compute the loss at the end of each one and move to the best of them if it is lower than where you stand. If none is lower, stay and halve \(\alpha\). Repeat. This is <dfn>random search</dfn>, a zero-order method: it uses only values of the loss, never its derivatives. The map is the loss of the 40 course points over the slope \(w\) and the intercept \(b\); the cross marks the minimum.</p>
  <p class="notes-only">With two parameters it works well. With 8 directions per step the run reaches the minimum loss 0.340 within 10 steps, at a cost of 80 loss evaluations; gradient descent with \(\eta = 0.1\) needs about the same budget (loss 0.351 after 80 steps). Check the box to see the steepest direction \(-\nabla L\) in blue and how far the kept direction is from it.</p>
  <p class="notes-only">The trouble starts in high dimensions. Half of all directions still go downhill, but a random direction is almost perpendicular to the steepest one. The cosine between the best of 8 random directions and \(-\nabla L\) averages 0.90 with 2 parameters, 0.45 with 10, 0.14 with 100 and 0.045 with 1000. A cosine near zero means a step that barely lowers the loss, so random search slows to a crawl on models with thousands or millions of parameters. The gradient gives the steepest direction directly, at a cost comparable to one loss evaluation. That is the idea of the rest of this section.</p>
  <div class="speaker">Let it play once. Ask: what does each step cost? (8 loss evaluations.) Then tick the box: the blue arrow is what the gradient would give in one computation. Close with the dimension argument from the notes.</div>
</section>'''

PICTURE = r'''<section class="unit" data-id="c04-s02-picture" data-title="Gradient descent in one picture">
  <h3 class="sub">Gradient descent in one picture</h3>
  <figure>@@picture@@
    <figcaption><b>Figure.</b> Gradient descent on the 40 course points, starting from the line \(\hat y = -0.5x + 4\) with learning rate 0.1.</figcaption>
  </figure>
  <p class="notes-only">Read the four panels in order. (1) Start from any line: here a poor guess that slopes the wrong way. (2) The loss \(L(w, b)\) scores it; the panel shows the loss along the slope \(w\) with the intercept held at its best value, a bowl with the first line high up its side. (3) One step computes the gradient, the direction in which the loss rises fastest, and moves the parameters a little the other way. (4) Repeating the step turns the line toward the data while the loss falls: from 6.556 at the start to 3.149 after one step, 2.264 after five and 1.024 after twenty, on its way to the minimum 0.340 of Section 4.1.</p>
  <div class="speaker">One panel per click. The bottom-right curve is the learning curve; we come back to it when we choose a stopping rule.</div>
</section>'''

SYNC = r'''<section class="unit" data-id="c04-s02-sync" data-title="The loss and the line move together">
  <h3 class="sub">The loss and the line move together</h3>
  <div class="bench" data-widget="c4gdsync" data-title="Explainer · One parameter, two views"></div>
  <p class="notes-only">To see one step clearly, drop the intercept: the model is \(\hat y = \theta x\) with a single parameter \(\theta\), fitted to 20 points. The left panel is the loss \(L(\theta) = \frac1n\sum_i (\theta x_i - y_i)^2\), a parabola in \(\theta\); the right panel is the line \(\theta x\) through the data. Every step moves the dot on the left and turns the line on the right. The dotted tangent at the dot has slope \(L'(\theta)\), and the step is \(-\eta L'(\theta)\): where the bowl is steep the step is long, near the bottom it is short. That is why gradient descent slows down as it arrives, with no change of \(\eta\).</p>
  <p class="notes-only">The bottom is at \(\theta^\star = \sum_i x_i y_i / \sum_i x_i^2 \approx 1.87\). The curvature of this parabola is \(L'' = \frac2n\sum_i x_i^2 \approx 0.57\), so gradient descent converges for \(\eta < 2/L'' \approx 3.54\). Try \(\eta = 0.8\) (steady), \(3.0\) (overshoots back and forth but settles) and \(3.7\) (each overshoot is larger than the last).</p>
  <div class="speaker">Let it play once at η = 0.8. Then drag η to 3.0 and to 3.7 and ask what changed. The slope on the left and the line on the right are the same information.</div>
</section>'''

GRADS = r'''<section class="unit" data-id="c04-s02-grads" data-title="The gradient of the squared error">
  <h3 class="sub">The gradient of the squared error</h3>
  <div class="box def f"><b>Update rules for a line</b>
    <div class="eq">$$ w \leftarrow w - \class{sym-eta}{\eta}\,\frac{2}{n}\sum_{i} r_i\,x_i, \qquad b \leftarrow b - \class{sym-eta}{\eta}\,\frac{2}{n}\sum_{i} r_i, \qquad r_i = w x_i + b - y_i $$</div>
  </div>
  <div class="box thm f"><b>Many features: one line of linear algebra</b>
    <div class="eq">$$ \class{sym-grad}{\nabla L}(\mathbf w) = \frac{2}{n}\,X^\top (X\mathbf w - \mathbf y), \qquad \mathbf w \leftarrow \mathbf w - \class{sym-eta}{\eta}\,\frac{2}{n}\,X^\top (X\mathbf w - \mathbf y) $$</div>
  </div>
  <p class="f">The same rule trains one feature, a thousand features, and every layer of a neural network.</p>
  <p class="notes-only">The scalar rules come from the chain rule, exactly as in Section 4.1: the derivative of \(r_i^2\) is \(2r_i\) times the derivative of \(r_i\), which is \(x_i\) for \(w\) and 1 for \(b\). Each update is a weighted sum of residuals: points the line misses by a lot pull hardest, and points with large \(x_i\) pull hardest on the slope.</p>
  <p class="notes-only">In matrix form (with the column of ones in \(X\) for the bias, Section 4.1), \(X\mathbf w - \mathbf y\) is the vector of residuals and \(X^\top\) sums each feature against them. One step costs two matrix-vector products, about \(2n(d+1)\) multiplications, and needs no matrix inverse. Setting this gradient to zero gives back the normal equations; gradient descent walks toward that same point instead of solving for it.</p>
  <p class="notes-only"><b>Notation.</b> Many texts write the loss as \(J = \frac{1}{2m}\sum (\dots)^2\) with \(m\) examples and the learning rate \(\alpha\). The \(\frac12\) removes the 2 from the gradient, so their \(\alpha\) is twice our \(\eta\) for the same step: \(\alpha = 0.1\) there is \(\eta = 0.05\) here.</p>
  <div class="speaker">Point at the two boxes: the top one is what you would code for one feature, the bottom one is what libraries code. Same rule.</div>
</section>'''

ALGO = r'''<section class="unit" data-id="c04-s02-algo" data-title="The algorithm">
  <h3 class="sub">The algorithm: batch gradient descent</h3>
  <figure>@@algo@@
    <figcaption><b>Figure.</b> Batch gradient descent as a flow chart. "Batch" means every step uses all \(n\) examples.</figcaption>
  </figure>
  <p class="notes-only">The whole method is a loop. Start from some parameters \(\theta_0\): zeros, or small random numbers (random starts matter for neural networks, where all-zero weights would make every unit learn the same thing). Then repeat two lines, compute the gradient and take a step, until a stopping rule fires.</p>
  <p class="notes-only">There are three common stopping rules, and practical code uses all of them at once. <b>The loss stops falling:</b> stop when \(L(\theta_t) - L(\theta_{t+1})\) is below a small tolerance, such as \(10^{-6}\) times the loss. <b>The gradient is nearly zero:</b> stop when \(\lVert\nabla L(\theta_t)\rVert\) is below a tolerance; at the minimum of a smooth loss the gradient vanishes. <b>A step budget:</b> stop after a maximum number of steps, so that a run that diverges or crawls still ends.</p>
  <div class="speaker">Trace the loop with a finger. Ask: which stopping rule protects us from a learning rate that is too large? (The step budget, and a check that the loss went up.)</div>
</section>'''

WORKED = r'''<section class="unit" data-id="c04-s02-worked" data-title="Worked example: one step by hand">
  <h3 class="sub">Worked example: one step by hand</h3>
  <div class="example" data-title="The first step of gradient descent">
    <div class="ex-prob"><p>Fit \(\hat y = wx + b\) to the three points \((1,2),\ (2,3),\ (3,5)\) of Section 4.1 by gradient descent. Start at \(w_0 = b_0 = 0\) with \(\eta = 0.05\). Compute \(w_1\) and \(b_1\).</p></div>
    <div class="ex-sol"><ol class="ex-steps">
      <li><span>Residuals at the start: \(r = \hat y - y = (0-2,\ 0-3,\ 0-5)\) \(= (-2,\ -3,\ -5)\).</span></li>
      <li><span>Slope gradient: \(\frac{2}{3}\bigl[(-2)(1) + (-3)(2) + (-5)(3)\bigr]\) \(= \frac23(-23) = -15.3333\).</span></li>
      <li><span>Intercept gradient: \(\frac{2}{3}(-2 - 3 - 5)\) \(= \frac23(-10) = -6.6667.\)</span></li>
      <li><span>Step: \(w_1 = 0 - 0.05(-15.3333)\) \(= 0.7667,\) \(b_1 = 0 - 0.05(-6.6667)\) \(= 0.3333.\)</span></li>
    </ol>
    <p class="ex-ans">\(w_1 = 0.7667,\ b_1 = 0.3333\). The loss falls from 12.6667 to 2.5652.</p></div>
  </div>
  <p class="notes-only">Both gradients are negative: raising \(w\) or \(b\) would lower the loss, so the step raises both. The loss is \(L = \frac13(4 + 9 + 25) = 12.6667\) at the start and \(\frac13\bigl(0.9^2 + 1.1333^2 + 2.3667^2\bigr)\) \(= 2.5652\) after one step.</p>
  <p class="notes-only">With the \(\frac{1}{2m}\) loss and \(\alpha = 0.1\) used in many texts the numbers are the same, because \(\alpha\cdot\frac1m = \eta\cdot\frac2n\) when \(\alpha = 2\eta\).</p>
  <div class="speaker">Do this on the board with the class. Ask first: will w and b go up or down? Both residual sums are negative, so both go up.</div>
</section>'''

WORKED2 = r'''<section class="unit" data-id="c04-s02-worked2" data-title="Worked example: the second step">
  <h3 class="sub">Worked example: the second step</h3>
  @@ex2@@
  <p class="notes-only">The gradients are less than half as large as in the first step, because the line is closer to the points. The step shrinks by itself even though \(\eta\) stays fixed: near the bottom of the bowl the slope is gentler.</p>
  <div class="speaker">Same four moves as step 1: predictions, residuals, two gradients, update. Let the class do the residuals.</div>
</section>'''

WORKED3 = r'''<section class="unit" data-id="c04-s02-worked3" data-title="Worked example: the third step">
  <h3 class="sub">Worked example: the third step</h3>
  @@ex3@@
  <p class="notes-only">The intercept is now \(b_3 = 0.5436\), above the least-squares value \(b^\star = 0.3333\), and it keeps rising for three more steps before it turns back. Each step follows the steepest direction at the current point, not the straight line to the answer.</p>
  <div class="speaker">Ask: is b getting closer to the least-squares 0.333? (No, it moves away for now.) The next slide shows why.</div>
</section>'''

LCURVE = r'''<section class="unit" data-id="c04-s02-lcurve" data-title="The learning curve">
  <h3 class="sub">One run, three views: the learning curve</h3>
  <figure>@@lcurve@@
    <figcaption><b>Figure.</b> Ten steps of the worked example in three views. Each color is one step.</figcaption>
  </figure>
  <p class="notes-only">The three views show the same ten steps. On the surface the dots run down into a long, narrow trough; on the map they cross the contours quickly and then creep along the trough floor; on the bottom plot the loss drops from 12.67 to 2.57, 0.56 and 0.16 in the first three steps and then flattens: 0.0640 after ten steps, still above the minimum 0.0556, because \((w_{10}, b_{10}) = (1.393, 0.576)\) is still far from \((1.5, 0.333)\) along the trough.</p>
  <p class="notes-only">The bottom plot is a <dfn>learning curve</dfn>: the loss against the step number. It is the one view you always have, whatever the number of parameters, and the first thing to look at in any training run. A curve that falls and flattens has converged or is crawling; a curve that rises has diverged.</p>
  <div class="speaker">Point at the green dot in all three views, then the red one. The bowl and the map need two parameters; the learning curve works for a million.</div>
</section>'''

ITERS = r'''<section class="unit" data-id="c04-s02-iters" data-title="Three steps toward least squares">
  <h3 class="sub">Three steps toward least squares</h3>
  <figure>@@iters@@
    <figcaption><b>Figure.</b> The first three steps of the worked example. Each line is closer to the dashed least-squares line \(\hat y = 1.5x + 0.3333\).</figcaption>
  </figure>
  <p class="notes-only">After three steps the loss has fallen from 12.67 to 0.164, close to the least-squares minimum 0.0556, but the parameters are not there yet: \(b_3 = 0.5436\) has even overshot \(b^\star = 0.3333\). Slope and intercept are coupled, and the slow direction of the bowl takes many more steps: both parameters are within 0.01 of the least-squares values only after 274 steps. The two eigenvalues of the curvature (Hessian) matrix here are 0.240 and 11.09, a ratio of 46, which is what makes the valley long and narrow. A larger \(\eta\) helps up to the limit \(2/11.09 \approx 0.18\).</p>
  <div class="speaker">Reveal the lines one at a time; the table rows come with them. Point out that b overshoots: steps follow the gradient, not the straight path to the answer.</div>
</section>'''

CURVES = r'''<section class="unit" data-id="c04-s02-curves" data-title="Comparing learning rates">
  <h3 class="sub">Comparing learning rates with learning curves</h3>
  <figure>@@curves@@
    <figcaption><b>Figure.</b> The loss after each step on the 40 course points, from the same start, for four learning rates. The vertical axis is logarithmic.</figcaption>
  </figure>
  <p class="notes-only">Learning curves are also how you choose \(\eta\). On a logarithmic axis, steady progress is a straight downward line. With \(\eta = 0.02\) the loss is still 1.541 after 60 steps; with \(\eta = 0.10\) it reaches 0.383; with \(\eta = 0.15\) it reaches 0.345, close to the minimum 0.340. Just above the limit, \(\eta = 0.16\) makes the loss grow: 10.18 after 10 steps, 978 after 60.</p>
  <p class="notes-only">In practice you rarely know the limit. Try learning rates on a logarithmic grid such as \(10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\), keep the largest one whose learning curve falls steadily, and stop with the rules of the flow chart: when the curve flattens, when the gradient is tiny, or when the step budget runs out. Scaling the features to similar ranges (standardizing, Section 3.4) makes the bowl rounder and lets a larger \(\eta\) work.</p>
  <div class="speaker">Ask before revealing the rose curve: what will η = 0.16 look like? Then connect it to the 2/λmax limit two slides later.</div>
</section>'''

VERSUS = r'''<section class="unit" data-id="c04-s02-versus" data-title="Least squares or gradient descent?">
  <h3 class="sub">Least squares or gradient descent?</h3>
  <figure>@@versus@@
    <figcaption><b>Figure.</b> Two routes to the same minimum for linear regression. Here \(n\) is the number of examples and \(d\) the number of features.</figcaption>
  </figure>
  <p class="notes-only">For linear regression with the squared error both routes end at the same parameters, because the loss is convex with a single minimum: gradient descent is a numerical method for reaching the optimum that the formula writes down. Which to use is a question of size. With up to a few thousand features, the formula (in practice <code>np.linalg.lstsq</code>, which avoids forming the inverse) is fast and exact. With millions of examples that do not fit in memory, millions of features, or any model other than a linear one, gradient descent is the only practical choice.</p>
  <div class="speaker">Row by row, ask the class which column wins for a phone-sized problem and for a web-sized one.</div>
</section>'''

VARIANTS = r'''<section class="unit" data-id="c04-s02-variants" data-title="Three variants">
  <h3 class="sub">Three variants: batch, stochastic, mini-batch</h3>
  <figure>@@variants@@
    <figcaption><b>Figure.</b> The variants differ only in how many examples feed one step.</figcaption>
  </figure>
  <p class="notes-only"><dfn>Batch gradient descent</dfn>, used so far, computes the exact gradient from all \(n\) examples at every step. <dfn>Stochastic gradient descent</dfn> (SGD) uses one randomly chosen example per step: each step is \(n\) times cheaper but noisy, because one example's gradient only points roughly downhill. <dfn>Mini-batch gradient descent</dfn> uses a random batch of \(B\) examples, typically 32 to 512, which averages away most of the noise while keeping steps cheap and fits the parallel hardware of a graphics processing unit (GPU). All three follow the same rule \(\theta \leftarrow \theta - \eta\,\nabla L\); only the estimate of \(\nabla L\) changes. Neural networks are almost always trained with mini-batches; Section 7.2 studies them in detail.</p>
  <div class="speaker">The one-sentence take-away of the whole section: gradient descent minimizes a loss by repeatedly stepping against its gradient; the variants only change how the gradient is estimated.</div>
</section>'''

SUM = r'''<section class="unit" data-id="l4-sum" data-title="Take-aways">
  <h3 class="sub">Take-aways</h3>
  <ul>
    <li class="f">Gradient descent: \(\theta \leftarrow \theta - \eta\nabla L\), repeated until the loss stops falling. It works for any differentiable loss.</li>
    <li class="f">For a line: \(\nabla L = \frac2n X^\top(X\mathbf w - \mathbf y)\). No matrix inverse, about \(nd\) work per step.</li>
    <li class="f">\(\eta\) too small is slow; too large diverges. The steepest direction sets the limit \(2/\lambda_{\max}\). Watch the learning curve.</li>
    <li class="f">On a convex loss such as least squares it reaches the same answer as the formula.</li>
    <li class="f">Batch, stochastic and mini-batch differ only in how many examples estimate the gradient. Momentum smooths zig-zags.</li>
  </ul>
  <div class="speaker">Next: logistic regression, the first model in this chapter with no formula at all, so gradient descent is the only way to train it.</div>
</section>'''

WORKEDPY = r'''<section class="unit py" data-id="c04-s02-workedpy" data-title="The worked example in code">
  <h3 class="sub">The worked example in code</h3>
  <p class="notes-only">The three hand-computed steps of the worked example, then the run continued until it agrees with least squares.</p>
  <div class="cell" data-cell="c04-s02-worked"><script type="text/x-python">
import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 3.0, 5.0])
w, b, eta = 0.0, 0.0, 0.05

def loss(w, b):
    return np.mean((w * x + b - y) ** 2)

for k in range(1, 301):
    r = w * x + b - y                      # residuals
    gw, gb = 2 * np.mean(r * x), 2 * np.mean(r)
    w, b = w - eta * gw, b - eta * gb
    if k <= 3 or k % 100 == 0:
        print(f"step {k:3d}:  w = {w:.4f}  b = {b:.4f}  loss = {loss(w, b):.4f}")

A = np.column_stack([x, np.ones_like(x)])
ws, bs = np.linalg.lstsq(A, y, rcond=None)[0]
print(f"least squares: w = {ws:.4f}  b = {bs:.4f}  loss = {loss(ws, bs):.4f}")
</script></div>
  <div class="speaker">Change eta to 0.15 and then to 0.2 and run again: 0.2 is above the limit 2/11.09 = 0.18.</div>
</section>'''

cards_why = ''.join([card('p-orange', 'dbx', 'All data at once', 'The formula needs every example in memory.'),
                     card('p-rose', 'clock', 'Too costly', r'About \(nd^2 + d^3\) work: impossible for a million features.'),
                     card('p-purple', 'net', 'No formula at all', 'Logistic regression and neural networks have none.')])
cards_same = ''.join([card('p-blue', 'target', 'One feature', r'\(X\) has two columns: \(x\) and ones.'),
                      card('p-teal', 'table', 'A thousand features', r'Same rule; \(X\) has 1001 columns.'),
                      card('p-green', 'net', 'Neural networks', 'Every layer is updated by this same step.')])
F.update(cards_why=cards_why, cards_same=cards_same)

teaching = [HEAD, keep['l4-glance'], WHY, RSPIC, SEARCH, PICTURE, keep['l4-loss'], keep['l4-rule'], SYNC, GRADS, ALGO, keep['l4-story'],
            WORKED, WORKED2, WORKED3, ITERS, LCURVE, CURVES, keep['l4-eta'], keep['l4-thm'], VERSUS, VARIANTS, keep['l4-lab'], keep['l4-check'], SUM]
a = U.span('l4-sec-gd')[0]; b = U.span('l4-sum')[1]
U.s = U.s[:a] + '\n\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]
if U.has('c04-s02-workedpy'): U.replace('c04-s02-workedpy', WORKEDPY)
else: U.after('l4-code', WORKEDPY)

# meta: glossary and references
m = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
meta = json.loads(m.group(2))
meta['glossary'].update({
    'gradient descent': 'An iterative method that minimizes a function by repeatedly stepping against its gradient.',
    'random search': 'A zero-order method: try a few random directions from the current point and move to the best one if it lowers the loss.',
    'learning curve': 'The loss plotted against the training step (or epoch). It shows whether and how fast training converges.',
    'batch gradient descent': 'Gradient descent in which every step uses the exact gradient over all training examples.',
    'stochastic gradient descent': 'Gradient descent in which each step uses the gradient of one randomly chosen example (SGD).',
    'mini-batch gradient descent': 'Gradient descent in which each step uses the average gradient of a small random batch of examples.',
})
meta['references'] = [
    {'text': 'J. Watt, R. Borhani, A. Katsaggelos, Machine Learning Refined, 2nd ed., Cambridge University Press, 2020. Chapter 3 (First-order optimization techniques).'},
    {'text': 'C. M. Bishop, H. Bishop, Deep Learning: Foundations and Concepts, Springer, 2024. Chapter 7 (Gradient descent).'},
    {'text': 'I. Goodfellow, Y. Bengio, A. Courville, Deep Learning, MIT Press, 2016. Section 4.3 (Gradient-based optimization).', 'url': 'https://www.deeplearningbook.org/'},
    {'text': 'scikit-learn user guide: Stochastic gradient descent.', 'url': 'https://scikit-learn.org/stable/modules/sgd.html'},
]
U.s = U.s[:m.start(2)] + '\n' + json.dumps(meta, indent=2, ensure_ascii=False) + '\n' + U.s[m.end(2):]
U.save()
print('4.2: units rewritten')
