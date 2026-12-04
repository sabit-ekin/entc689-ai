"""Section 4.13 in the Chapter 1 layout. The deck has two text slides for this section (Supervised Machine Learning,
slides 193-194: other well-known models, and the families they fall into); those become the six-ideas map and the
family cards with tool logos. Everything else is recreated from the section's own content:
the five assumptions as five small panels, the gallery prediction on its own slide, the gallery scoreboard as a
shaded table, no free lunch as a picture, both comparison tables as symbol matrices, the recipe as a flowchart,
the three-way split as a pipeline, the noise in a validation score (exact binomial), and the inflation from
choosing on the test set (exact distribution of the best of ten).
Keeps the gallery simulation, the poll, the take-aways, the Python and the exercise.
Figures and quoted numbers come from fig413.json (run fig413.py first).
Idempotent.    cd site && python3 ../tools/figures/layout413.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig413.json')))
PATH = 'lectures/ch04/13-model-comparison.html'
U = Units(PATH)
P = 'c04-s13-'
IDEMP = U.has(P + 'winner')
def fill(s):
    s = re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)
    assert '@@' not in s
    return s

HEAD = r'''<section class="unit section-head" data-id="c04-s13-head" data-title="Comparing models, and other supervised models">
  <h2>Comparing models, and other supervised models</h2>
  <p>This chapter introduced seven kinds of model, each with its own assumptions. This section compares them, gives an honest procedure for choosing one, and names other well-known supervised models.</p>
  <div class="goals f"><b>After this section you can</b>
    <ul><li>predict the shape of the decision boundary each model draws,</li><li>compare the models on scaling, readability, cost and hyperparameters,</li><li>pick a sensible first model for a new problem,</li><li>run a fair comparison that does not leak the test set, and judge whether a difference in scores is real,</li><li>recognize other well-known supervised models and know when people use them.</li></ul>
  </div>
  <div class="speaker">This is the review section of the chapter. Everything here refers back to 4.1 to 4.11; the last two slides name the models beyond it.</div>
</section>'''

OPINION = r'''<section class="unit" data-id="c04-s13-bias" data-title="Every model has an opinion">
  <h3 class="sub">Every model has an opinion</h3>
  <figure>@@opinion@@</figure>
  <p class="f">No model learns from data alone. Each one assumes what the answer looks like: its <dfn>inductive bias</dfn>.</p>
  <ul class="notes-only">
    <li><b>Logistic regression:</b> one straight line separates the classes.</li>
    <li><b>k-nearest neighbors (k-NN):</b> points that are close have the same label. The query in the second panel takes the vote of its five nearest neighbors, here 3 to 2.</li>
    <li><b>Trees and forests:</b> the classes live in boxes with sides parallel to the axes.</li>
    <li><b>Support vector machine (SVM) with a radial basis function (RBF) kernel:</b> the boundary is smooth, with as much room around it as possible. The ringed points on the dashed margin are the support vectors.</li>
    <li><b>Naive Bayes:</b> each feature gives evidence on its own, independent of the others. Each class is a product of one bell curve per feature, so its contours are ellipses aligned with the axes.</li>
  </ul>
  <p class="notes-only">When the assumption fits the data, the model learns quickly from few examples. When it does not, no amount of data fixes it: logistic regression will never separate a ring from its center, however many points you collect. A flexible model with weak assumptions (k-NN, a deep tree) can fit anything, and pays for that with a need for more data and a tendency to fit noise. Section 4.12 made this trade-off precise.</p>
  <div class="speaker">One panel per model. Ask the class to name a dataset shape that would defeat each assumption before showing the gallery.</div>
</section>'''

GALPRED = r'''<section class="unit" data-id="c04-s13-galpred" data-title="Predict: who fails on XOR?">
  <h3 class="sub">Predict: who fails on XOR?</h3>
  <div data-widget="predict" data-answer="1" data-why="On XOR, logistic regression scores 50.7% and Gaussian naive Bayes 54.7% on held-out points; the other four are above 97%. One line cannot cut XOR, and each feature on its own carries no information about the class.">
    <p class="pq">In the exclusive or (XOR) data the class depends on whether the two features have the same sign. Which two models will be close to 50%?</p>
    <ul><li>k-nearest neighbors (k-NN) and the decision tree</li><li>logistic regression and naive Bayes</li><li>the support vector machine (SVM) and the random forest</li></ul>
  </div>
  <div class="speaker">Take a vote, then check it on the next slide: choose XOR in the gallery.</div>
</section>'''

GALLERY = r'''<section class="unit" data-id="c04-s13-gallery" data-title="Simulation: one dataset, six models">
  <h3 class="sub">One dataset, six models</h3>
  <div class="bench reveal-target" data-widget="c4gallery" data-title="Playground · Model gallery"></div>
  <p class="notes-only">Every panel shows the same 160 training points and the regions one model has learned from them; the number is its accuracy on 600 held-out points. The settings are fixed and untuned. Switch between the four datasets, press <b>New sample</b> to see how much the numbers move from one sample to the next, and raise the noise: the flexible models lose their lead as the classes begin to overlap.</p>
  <div class="speaker">Go through the four datasets in order. For each, ask who will win and who will lose before clicking.</div>
</section>'''

SCORES = r'''<section class="unit" data-id="c04-s13-scores" data-title="The scoreboard">
  <h3 class="sub">The scoreboard: no model wins every row</h3>
  <figure>@@heat@@</figure>
  <p class="f">No model is best on every dataset. Each wins where its assumption matches the data.</p>
  <p class="notes-only">These are the gallery's values for the first sample of each dataset at noise 1. Read the table by rows: on the linear data the simplest model wins and the single tree is last, because its staircase is a poor copy of a diagonal line. Read it by columns: naive Bayes handles the circles, where the two classes have different spreads, and fails on XOR, where they do not. Logistic regression is at a coin flip on both circles and XOR, because neither can be cut by one straight line. The flexible models (k-NN, the forest, the SVM) are never far from the top, which is why they are popular, but none of them wins every row.</p>
  <div class="speaker">Point at the gold frames: four rows, three different winners, and a tie. Then at the rose cells: those are assumption failures, not bad luck.</div>
</section>'''

NFL = r'''<section class="unit" data-id="c04-s13-nfl" data-title="No free lunch">
  <h3 class="sub">No free lunch</h3>
  <div class="box thm f"><b>Fact · No free lunch theorem</b>
    <p>Averaged over all possible problems, every learning algorithm has the same performance on unseen data. No model is best in general.</p>
  </div>
  <figure class="f">@@nfl@@</figure>
  <p class="notes-only">A model does well on a problem because its assumptions match that problem, not because it is a better model. The practical meaning: use what you know about the data to choose candidates, then let validation data decide.</p>
  <p class="notes-only">The <dfn>no free lunch theorem</dfn> sounds discouraging, but "all possible problems" includes every arbitrary assignment of labels to inputs, most of which have no pattern at all. The figure is a cartoon of that statement: across all problems, every gain of one model is paid for by a loss somewhere else. Real problems are not arbitrary, though. Nearby inputs tend to have similar outputs, and a few features tend to matter more than the rest. Those are the problems we actually meet (the gold band), and models whose assumptions match them do well there. Large empirical comparisons on real tabular datasets consistently place random forests and boosted trees near the top, but not at the top of every dataset. The scoreboard showed the same in miniature.</p>
  <div class="speaker">Two minutes. The theorem is the formal reason why this section has a procedure and not a ranking.</div>
</section>'''

MATRIX1 = r'''<section class="unit" data-id="c04-s13-table1" data-title="Comparison: what each model assumes">
  <h3 class="sub">Side by side: assumptions and usability</h3>
  <figure>@@matrix1@@</figure>
  <div class="tw notes-only"><table class="tbl">
    <tr><th>Model</th><th>Core assumption</th><th>Needs scaling?</th><th>Readable?</th><th>Nonlinear boundary?</th></tr>
    <tr><td>Linear, logistic regression (4.1, 4.3)</td><td>output is a weighted sum of the features</td><td>recommended</td><td>yes: one weight per feature</td><td>only with added features</td></tr>
    <tr><td>k-NN (4.7)</td><td>nearby points share a label</td><td>yes</td><td>by example: "these are its neighbors"</td><td>yes</td></tr>
    <tr><td>Decision tree (4.8)</td><td>classes sit in axis-parallel boxes</td><td>no</td><td>yes, if the tree is small</td><td>yes</td></tr>
    <tr><td>Random forest (4.9)</td><td>an average of many different trees</td><td>no</td><td>partly: feature importances</td><td>yes</td></tr>
    <tr><td>Gradient boosting (4.9)</td><td>a sum of many small trees</td><td>no</td><td>partly: feature importances</td><td>yes</td></tr>
    <tr><td>SVM (4.10)</td><td>widest margin; the kernel sets the shape</td><td>yes</td><td>linear: weights. Kernel: no</td><td>yes, with a kernel</td></tr>
    <tr><td>Naive Bayes (4.11)</td><td>features independent within a class</td><td>no</td><td>yes: one distribution per feature</td><td>curved, but no interactions</td></tr>
  </table></div>
  <p class="notes-only">The table spells out what the symbols summarize. Scaling matters whenever a model measures distances or penalizes the size of weights: k-NN, SVMs, and regularized or gradient-trained linear models. Models that only compare one feature with a threshold (trees and their ensembles), or that model each feature separately (naive Bayes), do not care about units. A single tree is marked "partly" readable because it is readable only while it is small; a depth-15 tree is as opaque as a forest.</p>
  <div class="speaker">Do not read the rows aloud. Pick two, for example k-NN and the tree, and contrast them column by column.</div>
</section>'''

MATRIX2 = r'''<section class="unit" data-id="c04-s13-table2" data-title="Comparison: cost and tuning">
  <h3 class="sub">Side by side: cost and tuning</h3>
  <figure>@@matrix2@@</figure>
  <div class="tw notes-only"><table class="tbl">
    <tr><th>Model</th><th>Training cost</th><th>Prediction cost</th><th>Main hyperparameters</th></tr>
    <tr><td>Linear, logistic regression</td><td>low</td><td>very low: one dot product</td><td>regularization strength</td></tr>
    <tr><td>k-NN</td><td>none: it stores the data</td><td>high: a distance to every stored point</td><td>k, distance measure</td></tr>
    <tr><td>Decision tree</td><td>low</td><td>very low: a few comparisons</td><td>maximum depth, minimum leaf size</td></tr>
    <tr><td>Random forest</td><td>medium, easy to parallelize</td><td>medium: hundreds of trees</td><td>number of trees, features per split</td></tr>
    <tr><td>Gradient boosting</td><td>medium to high, sequential</td><td>low to medium</td><td>number of stages, learning rate, depth</td></tr>
    <tr><td>SVM with kernel</td><td>high for large datasets</td><td>grows with the number of support vectors</td><td>C, kernel, γ</td></tr>
    <tr><td>Naive Bayes</td><td>very low: one pass of counting</td><td>very low</td><td>smoothing α</td></tr>
  </table></div>
  <p class="notes-only">The meters are rough and relative, not measured times. Training cost and prediction cost are separate concerns. A model that is trained once a month and queried a million times a day should be cheap to query: k-NN is the wrong shape for that job, a linear model or a tree the right one. The number of hyperparameters is also a cost: every extra one multiplies the number of settings that must be tried on validation data.</p>
  <div class="speaker">Ask where each model's cost goes: k-NN pays at prediction time, kernel SVMs and boosting at training time, naive Bayes almost nowhere.</div>
</section>'''

RECIPE = r'''<section class="unit" data-id="c04-s13-recipe" data-title="Choosing a first model">
  <h3 class="sub">A recipe for choosing a first model</h3>
  <figure>@@recipe@@</figure>
  <ol class="notes-only">
    <li><b>Set a <dfn>baseline</dfn>.</b> Always predict the majority class (or the mean). Every later number is judged against it.</li>
    <li><b>Fit a simple model.</b> Logistic or linear regression. Fast, readable, hard to get wrong.</li>
    <li><b>Match candidates to the data.</b> For a table of mixed features, try a random forest, then gradient boosting if you have time to tune. For small, clean, numeric data, try an SVM or k-NN with scaled features. For text as word counts, naive Bayes or logistic regression. For images, audio and free text at scale, the raw features are pixels and tokens, and the methods of Chapter 6 onward take over.</li>
    <li><b>Keep the simplest model whose validation score is within noise of the best.</b></li>
  </ol>
  <p class="notes-only">The order goes from cheap and readable to expensive and opaque, and each step tells you something even if you do not keep its model. If the forest is far ahead of the linear model, the data contain nonlinear structure or interactions. If nothing beats the baseline, the features carry little information about the target and no change of model will help; go back to the data (3.4). If the decision must be explained to a person, a small tree or a linear model may be the right final choice even at some cost in accuracy. "Within noise" has a precise meaning, which the next slides give.</p>
  <div class="speaker">Stress step 1. A project report without a baseline number cannot be evaluated.</div>
</section>'''

FAIR = r'''<section class="unit" data-id="c04-s13-fair" data-title="A fair comparison">
  <h3 class="sub">Comparing fairly</h3>
  <figure>@@fair@@</figure>
  <p class="f">Same splits for every model, comparable tuning effort, and the metric chosen before you look (4.4).</p>
  <ul class="notes-only">
    <li><b>Same data for everyone.</b> One training set, one validation set, one test set, shared by all models.</li>
    <li><b>Tune on validation only.</b> Give each model a comparable tuning effort; a tuned forest against an untuned SVM is not a comparison of models.</li>
    <li><b>Fit preprocessing on the training set only,</b> including the scaling. A scaler fitted on all the data has seen the validation and test rows.</li>
    <li><b>Choose the metric before you look</b> (4.4). Accuracy misleads when classes are unbalanced.</li>
    <li><b>Open the test set once,</b> for the one model you selected.</li>
  </ul>
  <p class="notes-only">Using held-out data to choose among models is called <dfn>model selection</dfn>. Information from the validation or test data that reaches training, through the scaler, through repeated peeking or through tuning, is <dfn>data leakage</dfn>, and it makes every number you report too optimistic. The proportions 60/20/20 are a common default, not a rule; with little data, cross-validation (4.5) replaces the single validation split.</p>
  <div class="speaker">The most common mistake in student projects is the last box: the test set opened more than once. Say it twice.</div>
</section>'''

NOISE = r'''<section class="unit" data-id="c04-s13-noise" data-title="Is 91% better than 90%?">
  <h3 class="sub">Is 91% better than 90%?</h3>
  <figure>@@noise@@</figure>
  <div class="eq f">$$ \class{sym-se}{\text{SE}} \approx \sqrt{\frac{\class{sym-phat}{\hat p}\,(1-\hat p)}{\class{sym-n}{n}}} , \qquad \sqrt{\frac{0.9 \times 0.1}{200}} = @@se200@@ $$</div>
  <p class="notes-only">A validation score is itself a measurement, with random error. An accuracy \(\class{sym-phat}{\hat p}\) measured on \(\class{sym-n}{n}\) examples has a <dfn>standard error</dfn> of about \(\sqrt{\hat p(1-\hat p)/n}\). The figure makes it concrete. Model A is truly 90% accurate and model B truly 91%, both are scored on 200 validation examples, and the calculation treats their mistakes as independent. With 200 examples (standard error @@se200@@) the worse model A measures at least as high as B in @@pge200@@% of draws. With 2,000 examples (standard error @@se2000@@) it still ties or wins in @@pge2000@@% of draws. The curves are exact binomial distributions, not simulations. Real models tend to miss the same hard examples, so on a shared validation set their scores move together and the comparison is somewhat less noisy than this, but the noise does not go away.</p>
  <p class="notes-only">So with 200 validation points, 91% against 90% is not a difference you can trust; the uncertainty is about two percentage points either way. Cross-validation (4.5) averages over several splits to shrink this noise, and it is the standard tool when data are scarce. When two models are within noise of each other, prefer the simpler, cheaper or more readable one: that is step 4 of the recipe.</p>
  <div class="speaker">Ask before showing: with 200 validation points, how often would the worse model look at least as good? Most students guess under 10%. It is @@pge200@@%.</div>
</section>'''

WINNER = r'''<section class="unit" data-id="c04-s13-winner" data-title="Choosing on the test set">
  <h3 class="sub">Choosing on the test set inflates the score</h3>
  <figure>@@winner@@</figure>
  <p class="f">Ten models, all truly 85% accurate. Report the best test score and you claim about @@w_mean@@.</p>
  <div class="box pit notes-only"><b>Pitfall · Choosing on the test set</b>
    <p>If you compare ten models on the test set and report the best, that number is biased upward: you have picked the model that was luckiest on those particular examples. This is a form of data leakage. The test score is an honest estimate only for a model chosen without it.</p>
  </div>
  <p class="notes-only">The figure computes the size of the effect exactly. Each of ten equally good models (true accuracy 0.85) is scored on 200 test examples, and their mistakes are treated as independent. One model's score averages @@w_mean1@@, as it should. The best of the ten averages @@w_mean@@, @@w_d@@ percentage points too high, and it exceeds the true 0.85 in @@w_over@@% of cases; in @@w_q90@@% it reaches 0.90 or more. Real models make many of the same mistakes, which shrinks the effect, but it never vanishes. Nothing about the models changed: the selection alone produced the gain. The same inflation affects the validation score of the model you chose, which is why that score is not the number you report.</p>
  <div class="speaker">This is the picture behind the fifth bullet of the fair comparison. The test score is honest only if it did not take part in the choice.</div>
</section>'''

IDEAS = r'''<section class="unit" data-id="c04-s13-beyond" data-title="Other supervised models">
  <h3 class="sub">Other well-known supervised models</h3>
  <div class="ccards">
    ''' + card('p-green', 'table', 'Tree ensembles', '<ul><li>gradient boosting machines (GBMs)</li><li>AdaBoost (adaptive boosting)</li><li>LightGBM</li><li>CatBoost</li></ul>', f=False) + r'''
    ''' + card('p-rose', 'net', 'Neural networks', '<ul><li>multilayer perceptrons (MLPs)</li><li>convolutional neural networks (CNNs)</li><li>recurrent neural networks (RNNs): long short-term memory (LSTM), gated recurrent units (GRUs)</li><li>transformers</li></ul>') + r'''
    ''' + card('p-orange', 'bell', 'Probabilistic and Bayesian', '<ul><li>linear discriminant analysis (LDA)</li><li>quadratic discriminant analysis (QDA)</li><li>Gaussian processes (GPs)</li><li>Bayesian linear and logistic regression</li></ul>') + r'''
  </div>
  <p class="notes-only">Most of these are variations, extensions or combinations of ideas you now know. Gradient boosting machines, AdaBoost, LightGBM and CatBoost belong to the boosting family of 4.9; they differ in how each new tree is fitted and in their engineering. The neural networks learn the features as well as the boundary: MLPs on tables of numbers, CNNs on images, RNNs and their LSTM and GRU variants on sequences, and transformers on text and almost everything else (Chapters 6, 9 and 11). LDA and QDA model each class as a Gaussian with a full covariance matrix, shared between the classes (LDA, whose boundary is a straight line, so it is also a weighted sum) or separate (QDA): naive Bayes without the independence assumption. Gaussian processes are kernel methods that also report how uncertain each prediction is. Bayesian linear and logistic regression put a probability distribution on the weights instead of a single best value.</p>
  <figure class="notes-only">@@ideas@@
    <figcaption><b>Figure.</b> The same models placed on six ideas from this chapter. When you meet a new method, ask which of these ideas it builds on and what it assumes about the data. Stacking trains a small model on the outputs of several others.</figcaption>
  </figure>
  <div class="speaker">No details here. One card per family; the point is that the map of the field is smaller than the list of names suggests (the six-idea map is in the notes).</div>
</section>'''

LG = lambda items, n: ('<div class="logo-grid compact" data-widget="logos" style="margin:.4em 0 0' + (f';grid-template-columns:repeat({n},minmax(0,1fr))' if n > 1 else '') + '">'
                       + ''.join(f'<a href="{u}" data-logo="{k}"><b>{t}</b></a>' for k, t, u in items) + '</div>')
SK = ('scikitlearn', 'scikit-learn', 'https://scikit-learn.org/')
FAMILIES = r'''<section class="unit" data-id="c04-s13-families" data-title="The big picture">
  <h3 class="sub">How these fit in the big picture</h3>
  <div class="ccards" style="margin:.4em 0 .6em">
    ''' + card('p-green', 'table', 'Ensembles', 'Many weak models, one strong one. The default for tables.' + LG([('xgboost', 'XGBoost', 'https://xgboost.ai/'), ('lightgbm', 'LightGBM', 'https://lightgbm.readthedocs.io/'), ('catboost', 'CatBoost', 'https://catboost.ai/')], 3)) + r'''
    ''' + card('p-rose', 'net', 'Deep learning', 'Learns its own features: vision, speech, language.' + LG([('pytorch', 'PyTorch', 'https://pytorch.org/')], 1)) + r'''
    ''' + card('p-orange', 'bell', 'Probabilistic', 'Models uncertainty, for when confidence matters.' + LG([SK], 1)) + r'''
    ''' + card('p-purple', 'copy', 'Hybrids', 'Bagging, boosting, stacking on simpler base models.' + LG([SK], 1)) + r'''
  </div>
  <figure class="f" style="margin:0">@@chips@@</figure>
  <p class="f" style="margin:.4em 0 0"><em>"You do not need to know all of these now, but you should recognize their names and know when people use them."</em></p>
  <p class="notes-only">Most supervised models are variations, extensions or combinations of a few core ideas: linear models, trees, distances, kernels and neural networks. For a table of data, the usual toolkit is scikit-learn for everything in this chapter plus one of the three gradient-boosting libraries; deep learning is usually done in PyTorch (Chapter 6 onward). All of them are free and open source, and the tabular libraries follow the same fit-then-predict pattern as the code at the end of this section.</p>
  <div class="speaker">Four cards, one sentence each. The logos are the libraries students will actually install. End on the quote.</div>
</section>'''

g = lambda k: U.get(P + k)
teaching = [HEAD, g('glance'), OPINION, GALPRED, GALLERY, SCORES, NFL, MATRIX1, MATRIX2, RECIPE, FAIR, NOISE, WINNER, IDEAS, FAMILIES,
            g('check'), g('sum')]
a = U.span(P + 'head')[0]; b = U.span(P + 'sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]
U.save()
print('4.13: units rewritten' + (' (refresh)' if IDEMP else ''))
