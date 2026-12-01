"""Section 3.5 in the Chapter 1 layout: each teaching slide is a heading, at most one line and one big visual;
the explanation stays in notes-only paragraphs. Figures come from fig35.json (run fig35.py first).
Idempotent: every unit it touches is written in full, inserted units are guarded.
    cd site && python3 ../tools/figures/layout35.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig35.json')))
U = Units('lectures/ch03/05-generalization.html')
def T(s, **kw):
    """Template without f-string braces (the TeX keeps its own): %%NAME%% is replaced by kw[NAME]."""
    for k, v in kw.items(): s = s.replace(f'%%{k}%%', v)
    assert '%%' not in s
    return s

U.replace('c03-s05-errors', T(r'''<section class="unit" data-id="c03-s05-errors" data-title="Training error and test error">
  <h3 class="sub">Training error and test error</h3>
  <div class="eq f">$$ \class{sym-Etrain}{E_{\text{train}}} = \frac{1}{\class{sym-ntrain}{n_{\text{train}}}} \sum_{i \in \text{train}} \class{sym-ell}{\ell}\bigl(\class{sym-f}{f}(x_i), y_i\bigr), \qquad \class{sym-Etest}{E_{\text{test}}} = \frac{1}{\class{sym-ntest}{n_{\text{test}}}} \sum_{i \in \text{test}} \class{sym-ell}{\ell}\bigl(\class{sym-f}{f}(x_i), y_i\bigr) $$</div>
  <figure class="f">
    %%FIG%%
    <figcaption><b>Figure.</b> One model, two numbers. The degree-4 polynomial was fitted to the 15 blue points; the 500 test points (orange, 100 drawn) were kept away from it.</figcaption>
  </figure>
  <p class="f"><dfn>Generalization</dfn> means that \(E_{\text{test}}\) is small too.</p>
  <ul class="notes-only">
    <li>Same model \(f\), same loss, different examples.</li>
    <li>Training chose \(f\) to make \(E_{\text{train}}\) small. Nothing chose it to make \(E_{\text{test}}\) small.</li>
  </ul>
  <p class="notes-only">The <dfn>training error</dfn> is measured on the examples the model was fitted to. The <dfn>test error</dfn> is measured on examples that were kept away from training. The test examples are a stand-in for all the cases the model will meet in use, so the test error estimates what we care about: the average error on future data from the same source.</p>
  <p class="notes-only">The two numbers are not on an equal footing. The parameters were adjusted until the training error was small, which makes it a biased measurement, in the same way that a student's score on questions they have already seen with the answers says little about what they know. The test error was not optimized by anyone, so it is an honest estimate, with some randomness because the test set is finite. The difference \(E_{\text{test}} - E_{\text{train}}\) is the <dfn>generalization gap</dfn>. It is usually positive.</p>
  <p class="notes-only">The figure shows the example that runs through this section: 15 noisy measurements of a smooth trend, and a polynomial of degree 4 fitted to them by least squares. Its training error is 0.045 and its test error, on 500 new points from the same source, is 0.073. Both are mean squared errors, so \(\ell\) is the squared difference between prediction and truth.</p>
  <aside class="aside"><b>"From the same source"</b> is a real restriction. A model tested on data like its training data can still fail when the world changes. That is distribution shift (section 3.3), a different problem from the one treated here.</aside>
  <div class="speaker">Stress the asymmetry: one number was optimized, the other was only measured.</div>
</section>''', FIG=F['errfit']))

U.replace('c03-s05-memorize', T(r'''<section class="unit" data-id="c03-s05-memorize" data-title="Memorizing is not learning">
  <h3 class="sub">Memorizing is not learning</h3>
  <p class="f slides-only">A lookup table has zero training error on any dataset. Is it a good model?</p>
  <figure class="f">
    %%FIG%%
    <figcaption><b>Figure.</b> Left: a "model" that stores the 15 training points and answers 0 for any other input. Middle: the degree-4 polynomial. Below each: mean squared error on the 15 training points and on the 500 test points. Right: training and test error of polynomials of degree 0 to 14 on the same data, shown full size later in this section.</figcaption>
  </figure>
  <p class="notes-only">Here is a "model" with zero training error on any dataset:</p>
  <ul class="notes-only">
    <li>Store every training pair \((x_i, y_i)\) in a table.</li>
    <li>If the input is in the table, return the stored answer.</li>
    <li>If it is not, return anything.</li>
  </ul>
  <p class="notes-only">It is perfect on the training set and useless everywhere else. This is <dfn>memorization</dfn>.</p>
  <p class="notes-only">The figure puts numbers on it. The lookup table on the left answers 0 for every input it has not stored, and none of the 500 test inputs is stored. Its training error is exactly 0, and its test error is 0.677: worse than the constant model that always predicts the average of the training labels (0.367). The degree-4 polynomial in the middle is wrong on every training point, by a little, and is far better on new data.</p>
  <p class="notes-only">The right panel shows the same contrast for a whole family of models. As the polynomial degree grows, the training error falls at every step and reaches zero at degree 14, where the curve passes through all 15 points like the lookup table. The test error falls only until degree 4 (0.073) and then rises, to 24.6 at degree 14. Left of the best degree the models underfit; right of it they increasingly memorize. "Two error curves" below draws this figure full size.</p>
  <p class="notes-only">The lookup table makes the central point of this chapter in its purest form: the training error can be driven to zero without learning anything. A student who memorizes the answers to last year's exam does the same, and fails as soon as the questions change.</p>
  <p class="notes-only">Real models are rarely pure lookup tables, but flexible models can behave like one. A polynomial with as many coefficients as there are data points passes through every point exactly. So does a nearest-neighbor model that answers with the label of the closest training example: in section 3.4 it scored 0.933 on a test set that contained copies of its training rows, and 0.699 on new data. In both cases the model has stored the training set, noise included, instead of the pattern behind it.</p>
  <p class="notes-only">What separates learning from memorizing is not the training error. It is what happens between and beyond the training points. To do well there, a model has to capture the regularity in the data and ignore the accidents of the particular sample.</p>
  <div class="speaker">Ask: how would you catch a student who memorized last year's exam? Give new questions. That is a test set.</div>
</section>''', FIG=F['lookup']))

memgen = ''.join([
    card('p-rose', 'copy', 'Memorization', '<ul><li>excellent on the training data</li><li>fails on data it has not seen</li></ul>'),
    card('p-green', 'target', 'Generalization', '<ul><li>performs well on unseen data</li><li>the real goal of machine learning</li></ul>')])
if not U.has('c03-s05-memgen'):
    U.after('c03-s05-memorize', '<section class="unit" data-id="c03-s05-memgen"></section>')
U.replace('c03-s05-memgen', f'''<section class="unit" data-id="c03-s05-memgen" data-title="Memorization vs. generalization">
  <h3 class="sub">Memorization vs. generalization</h3>
  <div class="ccards">{memgen}</div>
  <p class="f">The training error cannot tell the two apart. Only data the model has not seen can.</p>
  <p class="notes-only">Both a memorizer and a model that generalizes can have a low training error, so that number cannot be used to tell them apart. The difference shows only on new inputs, which is why every honest evaluation in this course is made on data that played no part in training.</p>
  <div class="speaker">Two cards, one sentence each. The second card is the goal of the whole course.</div>
</section>''')

U.replace('c03-s05-three', T(r'''<section class="unit" data-id="c03-s05-three" data-title="One dataset, three models">
  <h3 class="sub">One dataset, three models</h3>
  <p class="f slides-only">The same 15 noisy points, fitted by polynomials of degree 1, 4 and 14:</p>
  <figure class="f">
    %%FIG%%
    <figcaption><b>Figure.</b> Fifteen noisy measurements of a smooth trend, fitted by polynomials of degree 1, 4 and 14. Below each panel: mean squared error on the 15 training points and on 500 test points.</figcaption>
  </figure>
  <p class="notes-only"><dfn>Underfitting</dfn> (left): the model cannot follow the trend. Both errors are high.</p>
  <p class="notes-only"><dfn>Overfitting</dfn> (right): the model follows the noise. Training error is tiny, test error is large.</p>
  <p class="notes-only">The data come from a smooth curve plus random measurement noise. The straight line has two parameters and cannot bend, so it misses the shape of the data. Its training and test errors are both high and close to each other: the problem is not the particular sample, it is the model.</p>
  <p class="notes-only">The polynomial of degree 14 has fifteen parameters for fifteen points, enough to pass through each one. Its training error is zero. To hit every noisy point it has to swing sharply between them, most of all near the ends, and at new inputs its predictions are far off: the test error is several hundred times that of the middle model. It has memorized.</p>
  <p class="notes-only">The polynomial of degree 4 does neither. It is flexible enough for the trend and too stiff to chase individual points. Its training error of 0.045 is not zero, and should not be: the noise in these data has variance \(\class{sym-sigma2}{\sigma^2} = 0.0625\), and no model can beat that on new data on average. A model whose training error is far below the noise level is fitting the noise.</p>
  <div class="speaker">Cover the numbers and ask which fit they would trust for a new x. Then show that the training error ranks the three in exactly the wrong order for the last one.</div>
</section>''', FIG=F['three']))

over = ''.join([
    card('p-rose', 'gear', 'Too complex', '15 parameters for 15 points.'),
    card('p-orange', 'wave', 'Learns the noise', 'It swings between points to hit every one.'),
    card('p-gold', 'warn', 'Fails in real use', 'Test error 24.6, against 0.073 for degree 4.')])
if not U.has('c03-s05-overfit'):
    U.after('c03-s05-three', '<section class="unit" data-id="c03-s05-overfit"></section>')
U.replace('c03-s05-overfit', f'''<section class="unit" data-id="c03-s05-overfit" data-title="What overfitting looks like">
  <h3 class="sub">What overfitting looks like</h3>
  <div class="ccards">{over}</div>
  <p class="f">A perfect record of the past does not guarantee good predictions of the future.</p>
  <p class="notes-only">The three cards describe the right-hand panel of the previous figure. The model has more freedom than the data can pin down, so it spends the extra freedom on the noise: the part of each measurement that is particular to this sample and will not be there in the next one. The trend, the signal, is what new data will share with the training data, and it is the only part worth learning.</p>
  <p class="notes-only">The degree-14 polynomial is a perfect record of its 15 measurements, and that record is exactly what makes it a poor forecaster. The same happens with any flexible model trained on too little data, from a deep decision tree to a large neural network.</p>
  <div class="speaker">Read the last line slowly. Ask for an example from outside machine learning: a stock-picking rule fitted to last year's prices is a good one.</div>
</section>''')

if not U.has('c03-s05-grow'):
    U.after('c03-s05-overfit', '<section class="unit" data-id="c03-s05-grow"></section>')
U.replace('c03-s05-grow', '''<section class="unit" data-id="c03-s05-grow" data-title="Model complexity, step by step">
  <h3 class="sub">Animation: model complexity, step by step</h3>
  <div class="bench" data-widget="c3complexity" data-title="Animation · Polynomial degree from 0 to 14"></div>
  <p class="notes-only">The animation fits polynomials of degree 0, 1, 2, up to 14 to the same 15 training points, one degree at a time. On the left you see the fitted curve; on the right its training error (blue) and its test error on the 500 test points (orange) are added as each degree is fitted. The training error falls at every step and reaches zero at degree 14. The test error falls to its lowest value, 0.073 at degree 4, stays within 15% of that from degree 3 to degree 6, and then climbs: 0.122 at degree 7, 0.158 at degree 12, 2.61 at degree 13 and 24.6 at degree 14, far off the chart. The end state shades the three regions and shows the degree-4 curve again.</p>
  <p class="notes-only">Watch the left panel between degrees 6 and 8. The curve starts to bend toward individual points, and the test error jumps at the same moment. From there on the extra parameters buy a lower training error and nothing else.</p>
  <div class="speaker">Let it run once in silence. On the replay, stop talking at degree 7 and ask what the curve on the left is doing.</div>
</section>''')

TBL = '''<div class="tw notes-only"><table class="tbl">
    <tr><th>Degree</th><th>Parameters</th><th>Training error</th><th>Test error</th><th></th></tr>
    <tr><td>0</td><td>1</td><td>0.383</td><td>0.367</td><td>underfitting</td></tr>
    <tr><td>1</td><td>2</td><td>0.304</td><td>0.263</td><td>underfitting</td></tr>
    <tr><td>3</td><td>4</td><td>0.049</td><td>0.078</td><td></td></tr>
    <tr><td><b>4</b></td><td><b>5</b></td><td><b>0.045</b></td><td><b>0.073</b></td><td><b>lowest test error</b></td></tr>
    <tr><td>9</td><td>10</td><td>0.003</td><td>0.142</td><td>overfitting</td></tr>
    <tr><td>14</td><td>15</td><td>0.000</td><td>24.6</td><td>memorizing</td></tr>
  </table></div>'''
U.replace('c03-s05-curves', T(r'''<section class="unit" data-id="c03-s05-curves" data-title="Two error curves">
  <h3 class="sub">Two error curves</h3>
  <figure>
    %%FIG%%
    <figcaption><b>Figure.</b> Training error (15 points) and test error (500 points) of polynomials of degree 0 to 14. Shaded: degrees whose test error is within 15% of the lowest (3 to 6), and the underfitting and overfitting regions on either side.</figcaption>
  </figure>
  <p class="notes-only">Training error only falls as the model gets more flexible. Test error falls, reaches a minimum, and rises again.</p>
  %%TBL%%
  <p class="notes-only">The table and the figure extend the three panels to more degrees (the code at the end of this section computes ten of them; the figure adds degrees 6, 8, 10, 12 and 13, computed the same way). Read the two columns separately. The training error goes down at every step, because a polynomial of higher degree can do everything a lower one can, and more. Used as a guide, it would always recommend the most flexible model.</p>
  <p class="notes-only">The test error tells a different story. Up to degree 4 the extra flexibility captures real structure, and the test error falls with the training error. Beyond that the extra flexibility is spent on noise: the training error keeps improving while the test error gets worse, slowly at first (0.142 at degree 9) and then dramatically. The best model is the one at the bottom of the test-error curve, and the training error alone gives no hint of where that is.</p>
  <p class="notes-only">The shading in the figure uses the same rule as the simulation: a degree counts as "about right" when its test error is within 15% of the lowest one, which holds for degrees 3 to 6 (0.078, 0.073, 0.073 and 0.074). The dotted line is the noise level \(\sigma^2 = 0.0625\). The test error never goes below it, while the training error crosses it at degree 3 and keeps falling.</p>
  <div class="speaker">Have students say where they would stop, curve by curve. The training curve says "never stop". The test curve says "degree 4".</div>
</section>''', FIG=F['errcurve'], TBL=TBL))

if not U.has('c03-s05-gap'):
    U.after('c03-s05-curves', '<section class="unit" data-id="c03-s05-gap"></section>')
U.replace('c03-s05-gap', T(r'''<section class="unit" data-id="c03-s05-gap" data-title="The generalization gap">
  <h3 class="sub">The generalization gap</h3>
  <p class="f slides-only">Gap \(= E_{\text{test}} - E_{\text{train}}\): small on the left, large on the right.</p>
  <figure class="f">
    %%FIG%%
    <figcaption><b>Figure.</b> The shaded band between the two curves is the generalization gap, for degrees 0 to 12 (at degrees 13 and 14 it is 2.61 and 24.6).</figcaption>
  </figure>
  <p class="notes-only">The gap between the two curves is the generalization gap. It is small on the left (about 0.03 at degree 4) and grows on the right (0.14 at degree 9). A small gap with large errors signals underfitting. A large gap signals overfitting.</p>
  <p class="notes-only">At degrees 0 to 2 the test error happens to be slightly below the training error (by 0.041 at degree 1), so the gap there is negative. With only 15 training points, chance decides which points are easy, and a model that is too simple to fit any of them well can come out a little better on the test set. The gap is usually positive, and it is the size of a positive gap that warns of overfitting.</p>
  <div class="speaker">Point at the two brackets: same training error scale, very different gaps. Ask which of the two models they would ship.</div>
</section>''', FIG=F['gap']))

sets = ''.join([
    card('p-blue', 'gear', 'Training set', 'Fits the parameters of every candidate.'),
    card('p-gold', 'filter', 'Validation set', r'Chooses the setting: the lowest \(\class{sym-Eval}{E_{\text{val}}}\) wins.'),
    card('p-orange', 'lock', 'Test set', 'Measured once, at the end, and reported.')])
U.replace('c03-s05-valid', T(r'''<section class="unit" data-id="c03-s05-valid" data-title="The validation set chooses">
  <h3 class="sub">The validation set chooses the setting</h3>
  <div class="ccards">%%CARDS%%</div>
  <p class="f">The degree is a hyperparameter: a setting that training itself does not fit.</p>
  <ul class="notes-only">
    <li>The degree is not fitted by training. Such a setting is a <dfn>hyperparameter</dfn>.</li>
    <li>Fit one model per candidate value on the training set.</li>
    <li>Keep the candidate with the lowest error on the <b>validation</b> set: \(\class{sym-Eval}{E_{\text{val}}}\).</li>
    <li>Measure that one model on the <b>test</b> set, once, and report it.</li>
  </ul>
  <p class="notes-only">Choosing the degree by training error would always pick the highest degree. So the choice needs held-out data. This is the job of the validation set from section 3.4, and the procedure is called <dfn>model selection</dfn>. Every learning method has settings of this kind: the degree here, the number of neighbors in section 4.7, the depth of a tree in section 4.8, the size of a neural network and its learning rate in Chapters 6 and 7.</p>
  <div class="speaker">Three sets, three jobs: fit, choose, report. Ask what would go wrong with only two sets.</div>
</section>''', CARDS=sets))

if not U.has('c03-s05-valcurve'):
    U.after('c03-s05-valid', '<section class="unit" data-id="c03-s05-valcurve"></section>')
U.replace('c03-s05-valcurve', T(r'''<section class="unit" data-id="c03-s05-valcurve" data-title="Choosing the degree">
  <h3 class="sub">Choosing the degree on validation data</h3>
  <p class="f slides-only">Ten candidate degrees, fitted on the training set and compared on 15 validation points:</p>
  <figure class="f">
    %%FIG%%
    <figcaption><b>Figure.</b> Training and validation error of the ten candidates. The lowest validation error picks degree 4; only then is that one model measured on the test set.</figcaption>
  </figure>
  <p class="notes-only">The validation errors are 0.489, 0.368, 0.114, 0.068, 0.059, 0.060, 0.116, 0.111, 0.135 and 2.867 for the ten degrees. The lowest is at degree 4, which is then measured on the test set: 0.0728. Here the validation set happens to pick the same degree that the test set would have picked. With only 15 validation points that is not guaranteed, and degree 5 would have been an equally sensible outcome. What the procedure does guarantee is that the reported 0.0728 is an honest estimate, because the 500 test points played no part in any decision.</p>
  <div class="speaker">Cover the box and ask which degree they would choose from the gold curve alone. Then reveal the box: the test set enters only at the very end.</div>
</section>''', FIG=F['valcurve']))

U.replace('c03-s05-peek', T(r'''<section class="unit" data-id="c03-s05-peek" data-title="Why not choose with the test set?">
  <h3 class="sub">Why not choose with the test set?</h3>
  <p class="f slides-only">Labels are coin flips, so there is nothing to learn. Pick the best of 200 random guessers on the test set:</p>
  <figure class="f">
    %%FIG%%
    <figcaption><b>Figure.</b> Test accuracy of 200 models that guess at random, on 50 coin-flip labels. The best one scores 68% on the test set and 49.9% on new data: the extra 18 points were luck that the selection picked out.</figcaption>
  </figure>
  <p class="notes-only"><b>An experiment.</b> Labels are coin flips, so there is nothing to learn. 200 "models" each guess at random.</p>
  <p class="notes-only">On a test set of 50 examples the average model scores 50%, as it must. The <b>best of the 200 scores 68%</b>.</p>
  <p class="notes-only">Reporting that 68% would be reporting luck. On new data the same model is back at 50%.</p>
  <p class="notes-only">Every score measured on a finite set has some luck in it. One model's luck is as likely to be bad as good, so its test score is fair. The best of many scores is different: it was selected for being high, so it is high partly because of luck. The more candidates are compared and the smaller the set they are compared on, the bigger the effect. The simulation in section 3.4 showed the same thing with real models: choosing among 13 settings on the test set inflated the reported accuracy by about 6 points.</p>
  <p class="notes-only">The validation set suffers from exactly this optimism, and that is acceptable, because the validation score is only used to make a choice and is never reported. The test set is the one measurement that has to stay clean. Hence the rule: use it once, at the end. If you look at the test score, go back, change the model and test again, the test set has become a second validation set, and you no longer have an honest estimate.</p>
  <div class="speaker">Ask how many variants a typical project tries: often hundreds. Then ask what the best of them would score on a small test set by luck alone.</div>
</section>''', FIG=F['peek']))

U.replace('c03-s05-tradeoff', T(r'''<section class="unit" data-id="c03-s05-tradeoff" data-title="A first look at the tradeoff">
  <h3 class="sub">A first look at the tradeoff</h3>
  <p class="f slides-only">The typical picture: the best model sits between the two failures.</p>
  <figure class="f">
    %%FIG%%
    <figcaption><b>Figure.</b> A sketch of the typical picture, not measured data. Too little flexibility and the model misses the pattern. Too much and it fits the noise. The best model sits in between.</figcaption>
  </figure>
  <p class="notes-only">Too simple, and the model misses the pattern. Too flexible, and it fits the noise. Choosing a model means finding the balance, with held-out data as the judge.</p>
  <p class="notes-only">Where the best model sits depends on the data. With more training examples, a flexible model has less room to fit noise, and the minimum moves to the right, as the 48-point setting of the simulation showed. With noisier data it moves to the left. This is why no model is best in general, and why the choice is always made by measurement on held-out data.</p>
  <p class="notes-only">This section has only described the phenomenon. Chapters 4 and 8 explain and extend it:</p>
  <ul class="notes-only">
    <li>Section 4.5 covers cross-validation, which gets more out of a small dataset than a single validation split.</li>
    <li>Section 4.6 covers regularization: ways to keep a flexible model from fitting noise without making it smaller. Section 8.1 adds the regularizers made for neural networks.</li>
    <li>Section 4.12 splits the test error into bias, variance and noise, which makes "too simple" and "too flexible" precise, and gives a fuller toolkit for diagnosing underfitting and overfitting.</li>
    <li>Section 8.2 shows that very large models can behave differently from this sketch: past the point of memorization the test error can fall again (double descent). The U-shaped curve is the classical picture, and a good first guide, but not the whole story.</li>
  </ul>
  <div class="speaker">Be clear that the picture is a sketch. Mention double descent in one sentence so that nobody is surprised in Chapter 8.</div>
</section>''', FIG=F['tradeoff']))

diag = ''.join([
    card('p-purple', 'ruler', 'Underfitting', 'Both errors high and close. Try a more flexible model, better features.'),
    card('p-rose', 'warn', 'Overfitting', 'Low training error, much higher held-out error. Try more data, a simpler model.'),
    card('p-green', 'target', 'A good fit', 'Both low and close. Stop, and report the test error.')])
if not U.has('c03-s05-diagnose'):
    U.after('c03-s05-tradeoff', '<section class="unit" data-id="c03-s05-diagnose"></section>')
U.replace('c03-s05-diagnose', f'''<section class="unit" data-id="c03-s05-diagnose" data-title="Reading the two errors">
  <h3 class="sub">Reading the two errors</h3>
  <div class="ccards">{diag}</div>
  <p class="f">Compare training error with held-out error before changing anything.</p>
  <p class="notes-only">The two errors together say which way to move. High training error means the model cannot even fit the data it has seen, so more flexibility or better features are needed; more data will not help much. Low training error with much higher held-out error means the model fits its sample too closely; more data, a simpler model or regularization (section 4.6) will help, and more flexibility will make it worse. When both are low and close, stop tuning and report the test error.</p>
  <div class="speaker">This is the slide to come back to in every project. The poll that follows is exactly this diagnosis.</div>
</section>''')

U.save(); print('ok')
