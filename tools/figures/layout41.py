"""Section 4.1 in the Chapter 1 layout: each teaching slide is a heading, at most one line and one big visual;
the explanation stays in notes-only paragraphs. Figures come from fig41.json (run fig41.py first).
Rewrites every teaching unit (head .. take-aways) in place; the glance unit and the Python units are kept.
Idempotent.    cd site && python3 ../tools/figures/layout41.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig41.json')))
PATH = 'lectures/ch04/01-linear-regression.html'
U = Units(PATH)
glance = U.get('c04-s01-glance')

def fill(s):
    return re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)

HEAD = r'''<section class="unit section-head" data-id="c04-s01-head" data-title="Linear regression and least squares">
  <h2>Linear regression and least squares</h2>
  <p>Linear regression predicts a number as a weighted sum of its inputs. It is the simplest supervised model and one of the few whose best parameters come from a formula. Its three-part recipe returns in every model of this chapter.</p>
  <figure class="f">@@recipe@@</figure>
  <div class="goals f notes-only"><b>After this section you can</b>
    <ul><li>write the linear model for one feature and for many, and read its slope and intercept,</li><li>compute residuals, the mean squared error and \(R^2\) of a fit,</li><li>derive and use the least-squares formulas, by hand and in matrix form,</li><li>explain least squares as a projection and as maximum likelihood under Gaussian noise,</li><li>say when the formula is impractical and gradient descent takes over.</li></ul>
  </div>
  <p class="notes-only">Every supervised model in this chapter is built from the same three parts. A <b>model</b> is a family of functions with adjustable numbers, its parameters. A <b>loss</b> scores one choice of parameters on the training data. A <b>minimizer</b> finds the parameters with the smallest loss. Linear regression is the cleanest case of all three: the model is a straight line, the loss is the mean squared error, and the minimizer is a formula you can work out by hand.</p>
  <div class="speaker">Open with the recipe: model, loss, minimizer. Tell them every model in the chapter will be introduced by answering these three questions.</div>
</section>'''

ROSTER = r'''<section class="unit" data-id="c04-s01-roster" data-title="The models of this chapter">
  <h3 class="sub">The models of this chapter</h3>
  <figure>@@roster@@
    <figcaption><b>Figure.</b> The supervised models of this chapter, plus neural networks (Chapter 6). Dots show relative cost: one is very low, four is high.</figcaption>
  </figure>
  <p class="notes-only">This table is a map for the whole chapter; each row gets its own section. Read it across. <b>What it learns</b> is what training stores: two numbers for a line, a set of questions for a tree, nothing at all for k-nearest neighbors, which simply keeps the training data and does its work at prediction time. <b>Task</b> says whether the model predicts numbers (regression), categories (classification) or both. Several models named after one task have a version for the other: there are regression trees, support vector regression and k-nearest-neighbor regression.</p>
  <p class="notes-only">A <dfn>parametric model</dfn> has a fixed number of parameters, decided before training, however much data you have: a line always has two. A <dfn>non-parametric model</dfn> grows with the data: a tree adds questions, k-nearest neighbors keeps every point. Parametric models are small and fast and make a strong assumption about the shape of the answer; non-parametric models assume less and need more data. A support vector machine is listed as "either": a linear SVM is parametric, while a kernel SVM keeps a subset of the training points (its support vectors), so its size grows with the data.</p>
  <p class="notes-only"><b>Cost.</b> Training cost is what you pay once; prediction cost is what you pay for every new input. k-nearest neighbors is the extreme case: no training at all, and a search through the whole training set for every prediction. Ensembles of hundreds of trees are slow to train and moderately slow to predict. A line costs almost nothing either way. The dots compare typical cases on medium-sized tabular data; they are rough guides, not measurements.</p>
  <div class="speaker">Do not teach the table now. Point out the columns, then say: by the end of the chapter you should be able to fill in every cell yourself and defend it.</div>
</section>'''

MODEL = r'''<section class="unit" data-id="c04-s01-model" data-title="A line as a model">
  <h3 class="sub">A line as a model</h3>
  <p class="f slides-only">\(\class{sym-yhat}{\hat y} = \class{sym-w}{w}\,x + \class{sym-b}{b}\): two numbers, learned from the data.</p>
  <figure class="f">@@anatomy@@
    <figcaption><b>Figure.</b> Thirteen points and their least-squares line. The intercept, the slope and one residual are marked.</figcaption>
  </figure>
  <p class="notes-only">We are given a training set of \(\class{sym-n}{n}\) examples \((x_i, y_i)\), \(i = 1, \dots, n\): an input \(x_i\), a real number, and the output \(y_i\) we want to predict, also a real number. <dfn>Linear regression</dfn> with one input assumes the output is close to a straight line in the input:</p>
  <div class="eq notes-only">$$ \class{sym-yhat}{\hat y} \;=\; \class{sym-w}{w}\,x + \class{sym-b}{b} . $$</div>
  <p class="notes-only">The <dfn>weight</dfn> \(w\) is the slope: how much the prediction changes when \(x\) grows by one unit. The <dfn>bias</dfn> \(b\) is the intercept: the prediction at \(x = 0\). These two numbers are the parameters, and training means choosing them from the data. In the figure the fitted line is \(\hat y = 0.61x + 1.84\): each extra unit of \(x\) adds 0.61 to the prediction, and the line starts at 1.84.</p>
  <p class="notes-only">Examples of the problem: predicting a house's price from its floor area, the received signal strength in decibels from the logarithm of the distance to a transmitter, or a machine's energy use from its hours of operation. In each case one measured number is used to predict another, and a straight line is the first thing to try.</p>
  <p class="notes-only">"Linear" refers to the parameters: the prediction is a weighted sum of them. That is what makes the mathematics of this section work, and it still holds when we add more features, or features such as \(x^2\), later in this section.</p>
  <aside class="aside"><b>Vocabulary.</b> Input = feature = independent variable = predictor. Output = target = label = dependent variable = response. Different fields use different words for the same thing.</aside>
  <div class="speaker">Ask for the units of w and b in the energy example: kilowatt-hours per hour of operation, and kilowatt-hours. Students who can state the units understand the model.</div>
</section>'''

RESID = r'''<section class="unit" data-id="c04-s01-resid" data-title="Residuals">
  <h3 class="sub">Residuals: how wrong is a line?</h3>
  <div class="eq f">$$ \class{sym-r}{r_i} \;=\; \hat y_i - y_i \;=\; w x_i + b - y_i $$</div>
  <figure class="f">@@resid@@
    <figcaption><b>Figure.</b> A guessed line \(\hat y = 0.4x + 0.6\) through five points. Each residual is a vertical gap; the square drawn on it has area \(r_i^2\).</figcaption>
  </figure>
  <p class="notes-only">For each example, compare the prediction with the truth. The gap is the <dfn>residual</dfn> \(r_i = \hat y_i - y_i\) (some books use the opposite sign; nothing below depends on it). A residual is negative when the point lies above the line and positive when it lies below. It is measured vertically, along \(y\), because \(y\) is the quantity we predict; the input \(x\) is taken as known.</p>
  <p class="notes-only">We need one number that says how bad the whole line is. Adding the residuals does not work, because positive and negative gaps cancel: a terrible line can have residuals that sum to zero. Squaring each gap first removes the sign. In the figure the five residuals are \(-0.9,\ 0.3,\ -1.1,\ 0.2,\ -0.4\); their squares are \(0.81,\ 0.09,\ 1.21,\ 0.04,\ 0.16\), and their mean is 0.462.</p>
  <div class="speaker">Reveal the squares last. Ask why we cannot just add up the residuals: they cancel.</div>
</section>'''

MSE = r'''<section class="unit" data-id="c04-s01-mse" data-title="The mean squared error">
  <h3 class="sub">The loss: mean squared error</h3>
  <div class="box def f"><b>Definition · Mean squared error (MSE)</b>
    <div class="eq">$$ \class{sym-L}{L}(w,b) \;=\; \frac{1}{n}\sum_{i=1}^{n} \bigl(w x_i + b - y_i\bigr)^2 $$</div>
  </div>
  <div class="ccards">@@cards_mse@@</div>
  <p class="notes-only">The <dfn>mean squared error</dfn> (MSE) is the average area of the squares in the last figure. The data are fixed; the loss is a function of the parameters. Every choice of \((w, b)\) gets one number, and smaller is better. Choosing the parameters that minimize a sum of squares is called <dfn>least squares</dfn>.</p>
  <p class="notes-only"><b>Three properties make it the default.</b> It is smooth, so we can take derivatives anywhere. It is <dfn>convex</dfn>: as a function of \((w, b)\) it is a bowl with a single lowest point, so a point where the slope is zero is the answer. And it punishes large misses much more than small ones: an error of 3 costs nine times an error of 1.</p>
  <p class="notes-only"><b>A small example.</b> Take three points \((1,2),\ (2,3),\ (3,5)\) and guess the line \(\hat y = x + 1\). The predictions are \(2, 3, 4\), the residuals are \(0, 0, -1\), and \(L = (0 + 0 + 1)/3 \approx 0.333\). We will beat this guess below.</p>
  <p class="notes-only"><b>A factor of one half.</b> Many texts write the loss as \(\frac{1}{2n}\sum_i r_i^2\). The extra \(\frac12\) cancels the 2 that appears when the square is differentiated. Scaling a loss by a positive constant does not move its minimum, so both versions give the same line.</p>
  <div class="box pit notes-only"><b>Pitfall · Outliers</b><p>Because errors are squared, a single point that is 10 units off costs as much as 100 points that are 1 unit off. One bad measurement can drag the whole line. Always look at a scatter plot before trusting a fit. If outliers are expected, the mean absolute error \(\frac1n\sum_i |r_i|\) is more robust, but it has no closed-form minimizer.</p></div>
  <div class="speaker">Stress that L is a function of (w, b), not of x. The picture of a bowl over the (w, b) plane comes back twice in this section and all through Section 4.2.</div>
</section>'''

SHRINK = r'''<section class="unit" data-id="c04-s01-shrink" data-title="Watch the squares shrink">
  <h3 class="sub">Watch the squares shrink</h3>
  <div class="bench" data-widget="c4squares" data-title="Animation · From a guess to the least-squares line"></div>
  <p class="notes-only">The animation starts from a poor guess, \(\hat y = -0.35x + 3.3\), whose five squares add up to 5.89. The line then turns and slides to the least-squares line \(\hat y = 0.31x + 1.25\), where the total area is 1.51. Some squares grow on the way while others shrink; only the total matters, and no line leaves less orange than the last one.</p>
  <div class="speaker">Let it play once, then ask: which square got bigger on the way? The point near x = 2 does. Least squares minimizes the total, not every square.</div>
</section>'''

GAUSS = r'''<section class="unit" data-id="c04-s01-gauss" data-title="Why squares? Gaussian noise">
  <h3 class="sub">Why squares? Gaussian noise</h3>
  <p class="f slides-only">If the noise around the line is Gaussian, least squares finds the most likely line.</p>
  <figure class="f">@@gauss@@
    <figcaption><b>Figure.</b> Points generated as a line plus normal noise with the same spread everywhere. The bell curves show the distribution of \(y\) at four values of \(x\).</figcaption>
  </figure>
  <p class="notes-only">Squared error has a statistical justification as well as a convenient shape. Suppose the data really are a line plus random noise, \(y_i = w x_i + b + \varepsilon_i\), where the noise terms \(\varepsilon_i\) are independent and each follows a normal (Gaussian) distribution with mean 0 and variance \(\sigma^2\). Then, for given \(w\) and \(b\), the probability density of observing \(y_i\) is</p>
  <div class="eq notes-only">$$ p(y_i \mid x_i; w, b) \;=\; \frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\Bigl(-\frac{(y_i - w x_i - b)^2}{2\sigma^2}\Bigr). $$</div>
  <p class="notes-only">The <dfn>likelihood</dfn> of the parameters is the product of these densities over all examples: how probable the observed data are if \((w, b)\) were the truth. Taking the logarithm turns the product into a sum:</p>
  <div class="eq notes-only">$$ \log \prod_{i=1}^{n} p(y_i \mid x_i; w, b) \;=\; -\,n \log\bigl(\sqrt{2\pi}\,\sigma\bigr) \;-\; \frac{1}{2\sigma^2} \sum_{i=1}^{n} (w x_i + b - y_i)^2 . $$</div>
  <p class="notes-only">The first term does not depend on \(w\) or \(b\). So making the likelihood as large as possible is the same as making the sum of squared residuals as small as possible. The least-squares line is the <dfn>maximum-likelihood</dfn> line under Gaussian noise. This is the first example of a pattern that returns often: a loss function is a probability model in disguise. Logistic regression in Section 4.3 gets its loss the same way.</p>
  <p class="notes-only">The assumption is visible in the figure: the bells have the same width everywhere. When the noise grows with \(x\), or has heavy tails that produce outliers, squared error is no longer the natural choice, although it often still works well.</p>
  <div class="speaker">The figure says it all: same bell everywhere, centered on the line. Write the log-likelihood on the board only if the class has seen likelihood before.</div>
</section>'''

TWOWAYS = r'''<section class="unit" data-id="c04-s01-twoways" data-title="Two ways to the bottom">
  <h3 class="sub">Two ways to the bottom of the bowl</h3>
  <figure class="f">@@twoways@@
    <figcaption><b>Figure.</b> The mean squared error of the chapter's 40 points as contour lines over \((w, b)\). Both methods reach the same minimum; one in a single step, the other in many.</figcaption>
  </figure>
  <p class="notes-only">There are two common ways to find the bottom of the bowl. The <b>closed form</b>, also called <dfn>ordinary least squares</dfn> (OLS), sets the derivatives to zero and solves the resulting equations exactly; the next units do this. <b>Gradient descent</b> starts anywhere and repeatedly takes a small step downhill; Section 4.2 develops it. For linear regression both reach the same answer: here \(w^\star = 1.65\), \(b^\star = 0.54\), with a minimum MSE of 0.340.</p>
  <p class="notes-only">The contours are long, thin ellipses because the loss changes much faster in some directions than in others. Gradient descent with step size 0.12, drawn in blue, bounces across the narrow valley and creeps along it: it needs 44 steps to close 99% of the gap to the minimum. The closed form pays for its single jump with a matrix computation that becomes expensive for many features, as the last units of this section explain.</p>
  <div class="tw notes-only"><table class="tbl"><thead><tr><th></th><th>Closed form (least squares)</th><th>Gradient descent</th></tr></thead><tbody>
    <tr><td>Steps</td><td>one, exact</td><td>many, approximate</td></tr>
    <tr><td>Needs</td><td>a matrix inverse or a linear solve</td><td>only gradients</td></tr>
    <tr><td>Data size</td><td>fast for small and medium data</td><td>scales to huge data and streams</td></tr>
    <tr><td>Models</td><td>linear models only</td><td>almost any model, including neural networks</td></tr>
    <tr><td>Settings</td><td>none</td><td>a learning rate and a stopping rule</td></tr>
  </tbody></table></div>
  <div class="speaker">Click once for the jump, once for the zigzag. One sentence each, then promise the zigzag its own section.</div>
</section>'''

CLOSED = r'''<section class="unit" data-id="c04-s01-closed" data-title="Covariance over variance">
  <h3 class="sub">The closed form: covariance over variance</h3>
  <div class="box thm f"><b>Result · The least-squares line</b>
    <div class="eq">$$ w^\star = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sum_i (x_i - \bar x)^2}, \qquad b^\star = \bar y - w^\star \bar x $$</div>
  </div>
  <figure class="f">@@centroid@@
    <figcaption><b>Figure.</b> The numerator of \(w^\star\) is the signed area of the rectangles each point spans with the mean point: teal counts plus, rose counts minus.</figcaption>
  </figure>
  <p class="notes-only">Here \(\bar x = \frac1n\sum_i x_i\) and \(\bar y = \frac1n\sum_i y_i\) are the means. This is a <dfn>closed-form solution</dfn>: two formulas, no iteration, nothing to tune. The next unit shows where they come from.</p>
  <p class="notes-only"><b>Reading the slope.</b> The numerator adds up the products \((x_i - \bar x)(y_i - \bar y)\). A point up and to the right of the mean point, or down and to the left, gives a positive product (teal); a point in the other two quadrants gives a negative one (rose). When teal dominates, \(x\) and \(y\) rise together and the slope is positive. Divided by \(n\), the numerator is the <dfn>sample covariance</dfn> \(\operatorname{Cov}(x, y)\) and the denominator is the <dfn>sample variance</dfn> \(\operatorname{Var}(x)\), so</p>
  <div class="eq notes-only">$$ w^\star = \frac{\operatorname{Cov}(x, y)}{\operatorname{Var}(x)} = \rho_{xy}\,\frac{\sigma_y}{\sigma_x}, $$</div>
  <p class="notes-only">where \(\rho_{xy}\) is the correlation coefficient and \(\sigma_x, \sigma_y\) are the standard deviations. It does not matter whether covariance and variance use \(1/n\) or \(1/(n-1)\): the factor cancels. In the figure, \(\bar x = 3.86\) and \(\bar y = 3.81\); the teal rectangles add up to 21.71 and the rose ones to \(-2.05\), so the numerator is 19.66; the denominator is 28.76; and \(w^\star = 19.66 / 28.76 = 0.684\).</p>
  <p class="notes-only"><b>Reading the intercept.</b> \(b^\star = \bar y - w^\star \bar x\) says \(\bar y = w^\star \bar x + b^\star\): the least-squares line always passes through the mean point \((\bar x, \bar y)\), the centroid of the data. The slope decides the tilt, the centroid decides where the line is pinned.</p>
  <div class="speaker">Point at the gold dot: the line always goes through it. Then the rectangles: teal wins, so the slope is positive. That is covariance, drawn.</div>
</section>'''

DERIVE = r'''<section class="unit" data-id="c04-s01-derive" data-title="Where the formulas come from">
  <h3 class="sub">Where the formulas come from</h3>
  <figure>@@derive@@
    <figcaption><b>Figure.</b> Set both derivatives of the loss to zero. The first equation gives \(b\); substituting it into the second gives \(w\).</figcaption>
  </figure>
  <p class="notes-only">At the bottom of the bowl the loss is flat in both directions, so both partial derivatives are zero. Differentiate \(L(w, b) = \frac1n\sum_i (w x_i + b - y_i)^2\) with the chain rule: the derivative of a square \(u^2\) is \(2u\) times the derivative of \(u\), and the derivative of \(u_i = w x_i + b - y_i\) is 1 with respect to \(b\) and \(x_i\) with respect to \(w\). So</p>
  <div class="eq notes-only">$$ \frac{\partial L}{\partial b} = \frac{2}{n}\sum_{i} (w x_i + b - y_i), \qquad \frac{\partial L}{\partial w} = \frac{2}{n}\sum_{i} (w x_i + b - y_i)\,x_i . $$</div>
  <p class="notes-only">In the second derivative each residual is weighted by its input \(x_i\): a large error at a large \(x\) has more say over the slope than the same error near the origin. This gradient is also exactly what gradient descent uses in Section 4.2.</p>
  <p class="notes-only"><b>Solve for \(b\).</b> Setting the first derivative to zero and dividing by 2 gives \(w \sum_i x_i + n b = \sum_i y_i\). Divide by \(n\): \(w \bar x + b = \bar y\), so \(b = \bar y - w \bar x\). This also says that the residuals of the best line add up to zero.</p>
  <p class="notes-only"><b>Solve for \(w\).</b> Put \(b = \bar y - w\bar x\) into the second equation: \(\sum_i \bigl(w(x_i - \bar x) - (y_i - \bar y)\bigr)x_i = 0\), that is, \(w \sum_i (x_i - \bar x)\,x_i = \sum_i (y_i - \bar y)\,x_i\). Because \(\sum_i (x_i - \bar x) = 0\) and \(\sum_i (y_i - \bar y) = 0\), we may replace the last factor \(x_i\) by \(x_i - \bar x\) on both sides without changing either sum (each side changes by \(\bar x\) times a sum that is zero). Dividing gives the formula for \(w^\star\).</p>
  <aside class="aside"><b>Why a minimum?</b> A zero gradient could also be a maximum or a saddle. Here it cannot: the loss is convex. Its second derivatives, \(2\), \(\frac2n\sum_i x_i^2\) and \(\frac2n\sum_i x_i\), form a matrix that is positive definite whenever the \(x_i\) are not all equal.</aside>
  <div class="speaker">Walk the left column on the board: it is two lines. For the right column give only the idea, substitute and simplify, and leave the algebra to the notes.</div>
</section>'''

WORKED = r'''<section class="unit" data-id="c04-s01-worked" data-title="A worked example">
  <h3 class="sub">A worked example by hand</h3>
  <div class="example" data-title="Least squares for three points">
    <div class="ex-prob"><p>Find the least-squares line for the points \((1,2),\ (2,3),\ (3,5)\), and its mean squared error.</p></div>
    <div class="ex-sol"><ol class="ex-steps">
      <li><span><b>Means.</b> \(\bar x = (1 + 2 + 3)/3 = 2\), \(\ \bar y = (2 + 3 + 5)/3 = 10/3\).</span></li>
      <li><span><b>Deviations.</b> \(x_i - \bar x = -1,\ 0,\ 1\) and \(y_i - \bar y = -4/3,\ -1/3,\ 5/3\).</span></li>
      <li><span><b>Slope.</b> \(w^\star = \dfrac{(-1)(-4/3) + 0 + (1)(5/3)}{1 + 0 + 1} = \dfrac{3}{2} = 1.5\).</span></li>
      <li><span><b>Intercept.</b> \(b^\star = 10/3 - 1.5 \times 2 = 1/3\).</span></li>
      <li><span><b>Check.</b> Predictions \(11/6,\ 10/3,\ 29/6\); residuals \(-1/6,\ 1/3,\ -1/6\), which add up to zero.</span></li>
    </ol>
    <p class="ex-ans">\(\hat y = 1.5x + 1/3\), with MSE \(= \frac13\bigl(\frac1{36} + \frac19 + \frac1{36}\bigr) = \frac1{18} \approx 0.056\).</p></div>
  </div>
  <p class="notes-only">The guess \(\hat y = x + 1\) from before had an MSE of 0.333. The least-squares line cuts that by a factor of six, and no other line does better. The residuals add up to zero, as the first normal equation promised.</p>
  <p class="notes-only"><b>The chapter's 40 points.</b> For the data used in the simulation above and in Section 4.2: \(\bar x = 2.118\), \(\bar y = 4.038\), the covariance sum divided by \(n\) is 1.790 and the variance is 1.085, so \(w^\star = 1.790 / 1.085 = 1.650\) and \(b^\star = 4.038 - 1.650 \times 2.118 = 0.543\). The minimum MSE is 0.340. These are the values gradient descent crawls toward in Section 4.2.</p>
  <div class="speaker">Have students compute the slope before revealing it. The numerator terms are 4/3, 0 and 5/3.</div>
</section>'''

MATRIX = r'''<section class="unit" data-id="c04-s01-matrix" data-title="Many features: matrix form">
  <h3 class="sub">Many features: the design matrix</h3>
  <p class="f slides-only">One row per example, a column of ones for the bias: all predictions at once, \(\hat{\mathbf y} = X\mathbf w\).</p>
  <figure class="f">@@design@@
    <figcaption><b>Figure.</b> The shapes of \(\hat{\mathbf y} = X\mathbf{w}\). The column of ones multiplies the bias \(b\).</figcaption>
  </figure>
  <p class="notes-only">Real problems have several inputs. A house has a floor area, a number of rooms and an age. With \(d\) features, each gets its own weight, and the prediction for example \(i\) is</p>
  <div class="eq notes-only">$$ \hat y_i = b + w_1 x_{i1} + w_2 x_{i2} + \dots + w_d x_{id} , $$</div>
  <p class="notes-only">where \(x_{ij}\) is feature \(j\) of example \(i\). Stack the examples as rows of a <dfn>design matrix</dfn> and the parameters into one vector, bias first:</p>
  <div class="eq notes-only">$$ \class{sym-X}{X} = \begin{bmatrix} 1 & x_{11} & \cdots & x_{1d} \\ \vdots & \vdots & & \vdots \\ 1 & x_{n1} & \cdots & x_{nd} \end{bmatrix}, \qquad \class{sym-wv}{\mathbf{w}} = \begin{bmatrix} b \\ w_1 \\ \vdots \\ w_d \end{bmatrix}, \qquad \hat{\mathbf{y}} = X\mathbf{w}, \qquad L(\mathbf{w}) = \frac1n \lVert X\mathbf{w} - \mathbf{y} \rVert^2 . $$</div>
  <p class="notes-only"><b>Dimension check.</b> \(X\) has \(n\) rows and \(d + 1\) columns, \(\mathbf{w}\) has \(d + 1\) entries, so \(X\mathbf{w}\) has \(n\) entries: one prediction per example. The column of ones is a bookkeeping trick. It multiplies \(b\), so the bias no longer needs separate treatment. Row \(i\) of \(X\), the <em>augmented feature vector</em> \(\mathbf{x}_i = (1, x_{i1}, \dots, x_{id})\), gives the prediction as a dot product, \(\hat y_i = \mathbf{x}_i^\top \mathbf{w}\).</p>
  <p class="notes-only">\(\lVert \mathbf{v} \rVert^2 = \sum_i v_i^2\) is the squared length of a vector. So \(\lVert X\mathbf{w} - \mathbf{y} \rVert^2\) is the sum of squared residuals, and the loss is the same MSE as before, written for all examples at once. For the three points of the worked example there is one feature, so \(X\) has two columns: \(X = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix}\) and \(\mathbf{y} = (2, 3, 5)\).</p>
  <aside class="aside"><b>Polynomials too.</b> The columns can be any fixed functions of the inputs, such as \(x\) and \(x^2\). The model stays linear in the parameters, so everything in this section still applies. Section 4.12 uses this to study overfitting.</aside>
  <div class="speaker">Do the dimension check out loud: n by (d+1) times (d+1) by 1 gives n by 1.</div>
</section>'''

PLANE = r'''<section class="unit" data-id="c04-s01-plane" data-title="Two features: a plane">
  <h3 class="sub">Two features: a plane through the points</h3>
  <figure class="f">@@plane@@
    <figcaption><b>Figure.</b> Thirty points with two inputs each, and their least-squares plane. Each stick is a residual; points below the plane are drawn fainter.</figcaption>
  </figure>
  <p class="notes-only">With one feature the model is a line; with two it is a plane over the \((x_1, x_2)\) floor; with \(d\) features it is a <dfn>hyperplane</dfn> in \(d + 1\) dimensions, which we cannot draw but which behaves the same way. The residuals are still vertical gaps, measured along \(y\), and least squares still makes the sum of their squares as small as possible.</p>
  <p class="notes-only">The points in the figure were generated as \(y = 1 + 1.6x_1 + 1.0x_2\) plus normal noise with standard deviation 0.38. The fitted plane is \(\hat y = 0.97 + 1.62x_1 + 1.01x_2\), close to the truth, with an MSE of 0.121. Each weight is read like a slope, with the other feature held fixed: \(w_1 = 1.62\) is the change in \(\hat y\) when \(x_1\) grows by one and \(x_2\) stays the same.</p>
  <div class="speaker">Ask: what is the one-feature picture of this? A line through a cloud. Same idea, one more dimension.</div>
</section>'''

NORMAL = r'''<section class="unit" data-id="c04-s01-normal" data-title="The normal equations">
  <h3 class="sub">The normal equations</h3>
  <div class="box thm f"><b>Result · Normal equations</b>
    <div class="eq">$$ X^\top X\,\mathbf{w}^\star = X^\top \mathbf{y} \qquad\Longrightarrow\qquad \mathbf{w}^\star = (X^\top X)^{-1} X^\top \mathbf{y} $$</div>
  </div>
  <figure class="f">@@proj@@
    <figcaption><b>Figure.</b> Least squares picks the point \(X\mathbf{w}\) closest to \(\mathbf{y}\): the perpendicular shadow of \(\mathbf y\).</figcaption>
  </figure>
  <p class="notes-only">The gradient of the matrix-form loss is \(\nabla L = \frac{2}{n} X^\top (X\mathbf{w} - \mathbf{y})\); its \(j\)-th entry is the one-feature derivative from before, with \(x_{ij}\) in place of \(x_i\). Setting it to zero gives the <dfn>normal equations</dfn>: \(d + 1\) linear equations in \(d + 1\) unknowns. When \(X^\top X\) is invertible the solution is \(\mathbf{w}^\star = (X^\top X)^{-1} X^\top \mathbf{y}\), the least-squares estimator.</p>
  <p class="notes-only"><b>Why "normal".</b> Normal means perpendicular. Rewrite the equations as \(X^\top (\mathbf{y} - X\mathbf{w}^\star) = \mathbf{0}\): the residual vector has zero dot product with every column of \(X\). The predictions \(X\mathbf{w}\) can only reach vectors that are combinations of the columns of \(X\), a flat subspace called the <dfn>column space</dfn>. The closest reachable vector to \(\mathbf{y}\) is its perpendicular projection onto that subspace, and the leftover part, the residual, sticks straight out of it. That is why the method is called least squares: it minimizes the squared Euclidean distance between \(\mathbf y\) and the column space.</p>
  <p class="notes-only"><b>The three points again.</b> \(X^\top X = \begin{bmatrix} 3 & 6 \\ 6 & 14 \end{bmatrix}\), \(X^\top \mathbf{y} = \begin{bmatrix} 10 \\ 23 \end{bmatrix}\). The determinant is \(3 \times 14 - 6 \times 6 = 6\), so \((X^\top X)^{-1} = \frac16 \begin{bmatrix} 14 & -6 \\ -6 & 3 \end{bmatrix}\) and \(\mathbf{w}^\star = \frac16 \begin{bmatrix} 140 - 138 \\ -60 + 69 \end{bmatrix} = \begin{bmatrix} 1/3 \\ 3/2 \end{bmatrix}\). Bias \(1/3\) and slope 1.5: the same line as before. With one feature the matrix formula reduces to the covariance-over-variance formula.</p>
  <aside class="aside"><b>Check the first column.</b> The first column of \(X\) is all ones, so perpendicularity to it says the residuals sum to zero.</aside>
  <aside class="aside"><b>In code, solve; do not invert.</b> <code>np.linalg.solve(X.T @ X, X.T @ y)</code> or <code>np.linalg.lstsq(X, y)</code> is faster and more accurate than forming the inverse.</aside>
  <div class="speaker">The picture is the whole idea: predictions live in a plane, y usually does not, and the best we can do is drop a perpendicular.</div>
</section>'''

COVFORM = r'''<section class="unit" data-id="c04-s01-covform" data-title="The covariance form">
  <h3 class="sub">The covariance form</h3>
  <div class="ccards">@@cards_cov@@</div>
  <p class="f">One feature: \(\Sigma_{xx} = \operatorname{Var}(x)\) and \(\Sigma_{xy} = \operatorname{Cov}(x, y)\), so \(w = \operatorname{Cov}(x,y)/\operatorname{Var}(x)\) again.</p>
  <p class="notes-only">The normal equations can be written without the column of ones. Subtract each feature's mean from its column, and \(\bar y\) from \(\mathbf y\). The centered matrix \(\tilde X = X_{\text{feat}} - \mathbf{1}\bar{\mathbf x}^\top\) holds the features only (\(n \times d\)), \(\bar{\mathbf x}\) is the vector of feature means and \(\mathbf 1\) a vector of ones. Then</p>
  <div class="eq notes-only">$$ \Sigma_{xx} = \frac1n \tilde X^\top \tilde X, \qquad \Sigma_{xy} = \frac1n \tilde X^\top \tilde{\mathbf y}, \qquad \mathbf{w} = \Sigma_{xx}^{-1}\,\Sigma_{xy}, \qquad b = \bar y - \bar{\mathbf x}^\top \mathbf{w} . $$</div>
  <p class="notes-only">\(\Sigma_{xx}\) is the \(d \times d\) <dfn>covariance matrix</dfn> of the features: its diagonal holds each feature's variance, its off-diagonal entries how pairs of features vary together. \(\Sigma_{xy}\) holds the covariance of each feature with the output. The weights come out exactly as from the normal equations, and the bias puts the hyperplane through the centroid, as in one dimension. For the 30 points of the plane figure this route gives \(w_1 = 1.616\), \(w_2 = 1.012\), \(b = 0.975\), identical to the normal equations.</p>
  <p class="notes-only">The covariance form separates the bias from the geometry. It is also where trouble shows: if two features are nearly copies of each other, \(\Sigma_{xx}\) is nearly singular and its inverse is huge, so tiny changes in the data swing the weights wildly. The next unit names this problem.</p>
  <div class="speaker">The message: same formula as one dimension, with matrices. Covariance of inputs with output, divided by covariance of inputs with themselves.</div>
</section>'''

R2 = r'''<section class="unit" data-id="c04-s01-r2" data-title="How good is the fit? R²">
  <h3 class="sub">How good is the fit? \(R^2\)</h3>
  <figure class="f">@@r2@@
    <figcaption><b>Figure.</b> The same eight points measured twice: their spread around the mean \(\bar y\), and the part the line leaves unexplained.</figcaption>
  </figure>
  <p class="notes-only">The MSE has the units of \(y\) squared, so on its own it does not say whether a fit is good. The <dfn>coefficient of determination</dfn> \(R^2\) compares the line with the simplest possible prediction, the constant \(\bar y\):</p>
  <div class="eq notes-only">$$ R^2 \;=\; 1 - \frac{\sum_i (\hat y_i - y_i)^2}{\sum_i (y_i - \bar y)^2} . $$</div>
  <p class="notes-only">The denominator is the total variation of \(y\); the numerator is what the model fails to explain. \(R^2 = 1\) is a perfect fit and \(R^2 = 0\) means the model is no better than predicting the mean. In the figure the total variation is 21.43, the residuals leave 8.00, and \(R^2 = 1 - 8.00/21.43 = 0.63\): the line explains 63% of the variation of \(y\). With one feature and an intercept, \(R^2\) equals the squared correlation \(\rho_{xy}^2\); here \(0.627\) both ways. For the chapter's 40 points \(R^2 = 0.897\).</p>
  <div class="box pit notes-only"><b>Pitfall · \(R^2\) on training data</b><p>Adding a feature can never lower the training \(R^2\), even a feature of pure noise, because least squares can always set its weight to zero. Report \(R^2\) on held-out test data, where it can drop, and even go negative for a model worse than the mean.</p></div>
  <div class="speaker">Left panel first: how much is there to explain. Click: how much is left. R squared is the fraction that went away.</div>
</section>'''

WHY = r'''<section class="unit" data-id="c04-s01-why" data-title="Why least squares is everywhere">
  <h3 class="sub">Why least squares is everywhere</h3>
  <div class="ccards">@@cards_why@@</div>
  <p class="notes-only"><b>Best linear unbiased.</b> The Gauss–Markov theorem says that if the data follow a linear model with noise that has mean zero, equal variance for every example and no correlation between examples, then among all estimators that are linear in \(\mathbf y\) and unbiased, ordinary least squares has the smallest variance. It is the <dfn>best linear unbiased estimator</dfn> (BLUE). The theorem does not need Gaussian noise; Gaussian noise adds the maximum-likelihood interpretation.</p>
  <p class="notes-only"><b>Multicollinearity.</b> When features are strongly correlated with each other (temperature in degrees Celsius and in Fahrenheit, with rounding), \(X^\top X\) is nearly singular. The fit still predicts well, but individual weights become unstable and meaningless: one can be large and positive, its twin large and negative. Remedies: drop one of the features, or add a penalty on the size of the weights, which is ridge regression in Section 4.6.</p>
  <p class="notes-only"><b>The same matrix, elsewhere.</b> The covariance matrix \(\Sigma_{xx}\) is the starting point of principal component analysis (Chapter 5), which looks for the directions in which the features vary most. Ridge and lasso (Section 4.6) are least squares plus a penalty. A layer of a neural network (Chapter 6) computes \(X\mathbf w\) for many weight vectors at once, and a network that predicts a number usually ends with a linear-regression layer trained on squared error. Least squares is also the workhorse of signal estimation: channel estimation, curve fitting to sensor data and calibration are all least-squares problems.</p>
  <div class="speaker">One card per click. The point: you will meet this matrix and this loss again in almost every chapter.</div>
</section>'''

LIMITS = r'''<section class="unit" data-id="c04-s01-limits" data-title="When the formula is not enough">
  <h3 class="sub">When the formula is not enough</h3>
  <div class="ccards">@@cards_lim@@</div>
  <p class="f">One remedy covers all three: walk downhill step by step. That is <b>gradient descent</b>, the next section.</p>
  <p class="notes-only"><b>Cost.</b> Building \(X^\top X\) takes about \(n d^2\) operations and solving the system about \(d^3\). With \(d = 100{,}000\) features, \(X^\top X\) has \(10^{10}\) entries: 80 GB in double precision. <b>No unique answer.</b> \(X^\top X\) cannot be inverted when features are copies or combinations of each other, or when there are more parameters than examples, \(d + 1 > n\). <b>No formula at all.</b> For other models and losses (logistic regression, neural networks) the equations "gradient = 0" cannot be solved by algebra.</p>
  <p class="notes-only">For a few hundred features and any number of examples that fits in memory, the closed form is the right tool: it is exact and has nothing to tune. The trouble starts when \(d\) is large, when the data arrive as a stream, or when the model is no longer linear in its parameters.</p>
  <div class="speaker">Bridge to 4.2: same loss, same data, same answer (w = 1.65, b = 0.54), but found by iteration. Gradient descent is the method that still works when these three limits bite.</div>
</section>'''

SUM = r'''<section class="unit" data-id="c04-s01-sum" data-title="Take-aways">
  <h3 class="sub">Take-aways</h3>
  <ul>
    <li class="f">Linear regression: \(\hat y = wx + b\), or \(\hat{\mathbf{y}} = X\mathbf{w}\) with many features.</li>
    <li class="f">The loss is the mean squared residual: a convex bowl with one minimum, and the maximum-likelihood choice under Gaussian noise.</li>
    <li class="f">One feature: slope = covariance / variance, and the line passes through \((\bar x, \bar y)\).</li>
    <li class="f">Many features: solve \(X^\top X\,\mathbf{w} = X^\top \mathbf{y}\); the fit is the projection of \(\mathbf y\) onto the column space of \(X\).</li>
    <li class="f">\(R^2\) is the fraction of the variation of \(y\) the model explains. Measure it on test data.</li>
    <li class="f"><b>Next section:</b> gradient descent, for when the formula is too costly or does not exist.</li>
  </ul>
  <div class="speaker">Recap the recipe: model, loss, minimizer. Only the minimizer changes in the next section.</div>
</section>'''

cards_mse = ''.join([card('p-blue', 'wave', 'Smooth', 'Derivatives exist everywhere.'),
                     card('p-teal', 'bowl', 'Convex', 'One bowl, one lowest point.'),
                     card('p-rose', 'warn', 'Big misses cost more', 'An error of 3 costs nine times an error of 1.')])
cards_cov = ''.join([card('p-blue', 'target', '1 · Center', r'Subtract the means: \(\tilde X\), \(\tilde{\mathbf y}\).'),
                     card('p-teal', 'table', '2 · Covariances', r'\(\Sigma_{xx} = \tfrac1n\tilde X^\top\tilde X\), \(\ \Sigma_{xy} = \tfrac1n\tilde X^\top\tilde{\mathbf y}\)'),
                     card('p-gold', 'gear', '3 · Solve', r'\(\mathbf w = \Sigma_{xx}^{-1}\Sigma_{xy}\), \(\ b = \bar y - \bar{\mathbf x}^\top\mathbf w\)')])
cards_why = ''.join([card('p-gold', 'star', 'Best linear unbiased', 'Gauss–Markov: the lowest variance among linear unbiased estimators.'),
                     card('p-teal', 'bell', 'Maximum likelihood', 'The most likely line when the noise is Gaussian.'),
                     card('p-rose', 'warn', 'Multicollinearity', r'Near-copies of features make \(X^\top X\) nearly singular.'),
                     card('p-blue', 'scale', 'Ridge and lasso', 'Least squares plus a penalty on the weights (Section 4.6).'),
                     card('p-purple', 'compress', 'Principal component analysis', r'Built on the same covariance matrix \(\Sigma_{xx}\) (Chapter 5).'),
                     card('p-green', 'net', 'Neural networks', r'Every layer computes \(X\mathbf w\); many end in a linear layer.')])
cards_lim = ''.join([card('p-orange', 'clock', 'Too costly', r'About \(nd^2 + d^3\) operations; \(X^\top X\) alone can need gigabytes.'),
                     card('p-rose', 'warn', 'No unique answer', r'\(X^\top X\) is singular for duplicate features or \(d + 1 > n\).'),
                     card('p-purple', 'net', 'No formula at all', 'Other losses and models: "gradient = 0" has no algebraic solution.')])
F.update(cards_mse=cards_mse, cards_cov=cards_cov, cards_why=cards_why, cards_lim=cards_lim)

SIM = U.get('c04-s01-sim')
if 'phet.colorado.edu' not in SIM:
    SIM = SIM.replace('  <div class="speaker">', '''  <aside class="aside"><b>More to play with.</b> The <a href="https://phet.colorado.edu/en/simulations/least-squares-regression">PhET least-squares regression simulation</a> (University of Colorado) lets you place points and compare your line with the best one, with the squares drawn.</aside>
  <div class="speaker">''', 1)
CHECK = U.get('c04-s01-check')

teaching = [HEAD, glance, ROSTER, MODEL, RESID, MSE, SHRINK, GAUSS, SIM, TWOWAYS, CLOSED, DERIVE, WORKED, MATRIX, PLANE, NORMAL, COVFORM, R2, WHY, LIMITS, CHECK, SUM]
a = U.span('c04-s01-head')[0]; b = U.span('c04-s01-sum')[1]
U.s = U.s[:a] + '\n\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]
U.save()
print('4.1: units rewritten')
