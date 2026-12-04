"""Section 4.11 in the Chapter 1 layout. The pictures come from the Supervised Machine Learning deck, slides 163-178
(naive Bayes), recreated with the section's own data. Keeps both c4nb simulations with their predictions, the poll, the
Python and the exercise. Adds: naive Bayes on three classes with the posterior of one point, Bayes' rule on a Venn diagram
with its four parts named, the training and prediction procedure, the parameter count that makes the naive assumption
necessary, the bell curves at one reading, straight and curved boundaries, the deck's tennis table worked by hand and as
a step-by-step explainer (c4nbwalk), the three kinds of naive Bayes, word probabilities before and after smoothing,
underflow, strengths and limits, applications, and the comparison with the other classifiers of the chapter.
Figures and quoted numbers come from fig411.json (run fig411.py first).
Idempotent.    cd site && python3 ../tools/figures/layout411.py      then    cd ../tools/figures && python3 secmaps.py ch04"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card, ic
def rowcard(col, icon, title, lines, f=True):
    """A full-width card: icon and title on the left, one short line per item on the right."""
    body = '<br>'.join('• ' + x for x in lines)
    return (f'<div class="ccard {col}{" f" if f else ""}" style="display:grid;grid-template-columns:8.5em minmax(0,1fr);column-gap:1em;align-items:center">'
            f'<b style="display:flex;align-items:center;gap:.5em;margin:0">{ic(icon)}{title}</b><div>{body}</div></div>')
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig411.json')))
PATH = 'lectures/ch04/11-naive-bayes.html'
U = Units(PATH)
P = 'c04-s11-'
IDEMP = U.has(P + 'what')
def fill(s):
    s = re.sub(r'@@(\w+)@@', lambda m: F[m.group(1)], s)
    assert '@@' not in s
    return s

HEAD = r'''<section class="unit section-head" data-id="c04-s11-head" data-title="Naive Bayes">
  <h2>Naive Bayes</h2>
  <p>Naive Bayes classifies by asking which class makes the observed features most probable. It rests on one bold simplification, trains by counting, and is still a standard baseline for text.</p>
  <div class="goals f"><b>After this section you can</b>
    <ul>
      <li>name the four parts of Bayes' rule and turn it into a classifier: prior times likelihood,</li>
      <li>state the naive assumption and explain why the classifier works anyway,</li>
      <li>compute a naive Bayes prediction by hand from a table, from bell curves and from word counts,</li>
      <li>explain Laplace smoothing, why scores are added as logarithms, and when naive Bayes is a good choice.</li>
    </ul>
  </div>
  <div class="speaker">This is the only model in the chapter that is trained without any optimization: no gradients, no search, only counting and averaging.</div>
</section>'''

WHAT = r'''<section class="unit" data-id="c04-s11-what" data-title="What is naive Bayes?">
  <h3 class="sub">What is naive Bayes?</h3>
  <figure>@@what@@
    <figcaption><b>Figure.</b> Gaussian naive Bayes trained on 42 points of three classes. For a new point it computes the probability of every class with Bayes' rule and predicts the largest.</figcaption>
  </figure>
  <p class="f"><dfn>Naive Bayes</dfn>: predict the most probable class; fast enough for spam and text classification.</p>
  <p class="notes-only">Naive Bayes uses Bayes' rule to compute \(P(\text{class}\mid\mathbf{x})\) for every class, under one "naive" assumption: the features are independent within each class. For the point marked in the figure the three probabilities are @@q_a@@, @@q_b@@ and @@q_c@@, so the prediction is class A, with a fair amount of doubt. Unlike the k-nearest neighbors (k-NN), decision tree and support vector machine (SVM) classifiers of 4.7 to 4.10, naive Bayes always produces such a probability for every class, and the decision is simply the most probable class. The regions in the figure show the decision at every location; their boundaries are curved, for a reason we will see below. Because training only counts and averages, the method is fast enough for millions of emails, which is why it became the classic spam filter.</p>
  <div class="speaker">Data first, then the regions, then the new point and its three bars. Ask: which class would you guess, and how sure are you? Then the rule on the right: the next three slides take it apart.</div>
</section>'''

BAYES = r'''<section class="unit" data-id="c04-s11-bayes" data-title="Bayes' rule">
  <h3 class="sub">Bayes' rule, part by part</h3>
  <div class="eq">$$ P(A\mid B) = \frac{P(B\mid A)\,P(A)}{P(B)} \qquad\text{because}\qquad P(A\cap B) = P(A\mid B)\,P(B) = P(B\mid A)\,P(A) $$</div>
  <div style="display:flex;flex-wrap:wrap;gap:.2em 1.6em;align-items:center">
    <figure class="f" style="flex:1 1 12em;min-width:0;margin:0">@@venn@@
      <figcaption><b>Figure.</b> 100 emails: 40 spam, 25 containing "free", 15 both.</figcaption>
    </figure>
    <div style="flex:1.8 1 22em;min-width:0">
      <div class="eq f">$$ \underbrace{\class{sym-post}{P(\text{spam}\mid\text{free})}}_{\text{posterior } @@v_sf@@} = \frac{\overbrace{\class{sym-lik}{P(\text{free}\mid\text{spam})}}^{\text{likelihood } @@v_fs@@}\ \cdot\ \overbrace{\class{sym-prior}{P(\text{spam})}}^{\text{prior } @@v_ps@@}}{\underbrace{P(\text{free})}_{\text{evidence } @@v_pf@@}} $$</div>
      <p class="f">Evidence: \(P(\text{free}) = @@v_fs@@\cdot @@v_ps@@ + \tfrac{@@v_fhq_n@@}{@@v_fhq_d@@}\cdot @@v_ph@@ = @@v_pf@@\)</p>
      <p class="f">\(\text{posterior} \;\propto\; \text{likelihood} \times \text{prior}\)</p>
    </div>
  </div>
  <p class="notes-only">The rule follows from writing the probability that both \(A\) and \(B\) happen in two ways and dividing by \(P(B)\). In words: the <dfn>posterior</dfn> \(\class{sym-post}{P(c \mid x)}\) is the <dfn>likelihood</dfn> \(\class{sym-lik}{P(x \mid c)}\) times the <dfn>prior</dfn> \(\class{sym-prior}{P(c)}\), divided by the <dfn>evidence</dfn> \(P(x)\). The prior is what you believe before looking at the data, the likelihood says how well the data fit the hypothesis, and the posterior is the updated belief. The evidence sums likelihood times prior over all the hypotheses, here spam (15 of 40 spam emails contain "free") and ham (@@v_fhq@@ of the other emails do). It is the same for every hypothesis and only makes the posteriors add up to 1, which is why the posterior is proportional to likelihood times prior. Counting directly in the overlap gives the same answer, 15 of the 25 emails with "free" are spam. Bayes' rule was reviewed in 2.4.</p>
  <div class="speaker">The general rule first, then the diagram; ask for P(spam | free) by counting. Then the spam version of the rule with its four parts, and check that it gives the same 0.60.</div>
</section>'''

CLASSIFY = r'''<section class="unit" data-id="c04-s11-classify" data-title="Bayes' rule as a classifier">
  <h3 class="sub">Bayes' rule as a classifier</h3>
  <p>Data \(\mathcal D = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}\), \(\mathbf{x}_i = (x_{i1},\dots,x_{id})\), \(y_i \in \{1,\dots,K\}\); goal: the class of a new \(\mathbf{x}\).</p>
  <div style="display:flex;flex-wrap:wrap;justify-content:center;align-items:center;column-gap:2.5em">
    <div class="eq">$$ \class{sym-post}{P(c \mid \mathbf{x})} = \frac{\class{sym-lik}{P(\mathbf{x} \mid c)}\ \class{sym-prior}{P(c)}}{P(\mathbf{x})} $$</div>
    <div class="eq f">$$ \Longrightarrow\quad \hat y = \arg\max_{c}\ P(c)\ P(\mathbf{x} \mid c) \qquad (P(\mathbf{x}) \text{ is the same for every class}) $$</div>
  </div>
  <figure class="f">@@flow@@</figure>
  <p class="notes-only">The data are \(N\) labeled examples \((\mathbf{x}_i, y_i)\), each with \(d\) features and one of \(K\) classes. The prior of class \(c\) is its share of the training data, \(P(c) = N_c/N\). The likelihood \(P(\mathbf{x}\mid c)\) describes what examples of class \(c\) look like. The evidence \(P(\mathbf{x})\) divides every class score by the same number, so it does not change which class is largest: the prediction is the class with the largest prior times likelihood. We only need the evidence to report posteriors that add up to 1. A model built this way is a <dfn>generative classifier</dfn>: it describes how each class generates its features and then inverts that description with Bayes' rule. Logistic regression (4.3), a <dfn>discriminative classifier</dfn>, models \(P(c\mid\mathbf{x})\) directly instead.</p>
  <div class="speaker">Setup, then Bayes' rule, then the argmax. Follow the top row of the chart once (training), then the bottom row (prediction). Everything now depends on how we model the likelihood box.</div>
</section>'''

NAIVE = r'''<section class="unit" data-id="c04-s11-naive" data-title="The naive assumption">
  <h3 class="sub">The naive assumption</h3>
  <div class="eq">$$ P(\mathbf{x} \mid c) = \prod_{j=1}^{d} P(\class{sym-xj}{x_j} \mid c) \qquad\Longrightarrow\qquad \hat y = \arg\max_c\ P(c)\prod_{j=1}^{d} P(x_j \mid c) $$</div>
  <p class="f">Features are <b>independent given the class</b>.</p>
  <p class="f">A strong assumption, often violated, that works surprisingly well.</p>
  <figure class="f">@@params@@
    <figcaption><b>Figure.</b> Numbers to estimate per class for \(d\) yes/no features. Without the assumption, a table of all \(2^d\) combinations; with it, one probability per feature.</figcaption>
  </figure>
  <p class="notes-only">The assumption is <dfn>conditional independence</dfn>: once you know the class, knowing one feature tells you nothing more about another. Without it, the likelihood of \(d\) yes/no features is a table with a probability for every combination, \(2^d - 1\) numbers per class: @@p30@@ for 30 features, and more than the 1,000 examples of a modest training set from \(d = @@pcross@@\) on. Most combinations would never occur in the training data at all. With the assumption, each feature gets its own small model, 30 numbers per class.</p>
  <p class="notes-only">The assumption is almost never true. In an email the words "win" and "prize" travel together, which is where the name <dfn>naive Bayes</dfn> comes from. Why does it still classify well? A classifier only needs the correct class to get the highest score: the scores can be badly off as long as their order is right, and dependence between features often inflates the scores of all classes in a similar way. The model also has very few parameters, so it has low variance and can be estimated from little data. The price is paid in the probabilities: correlated features are counted as separate pieces of evidence, so naive Bayes tends to be overconfident, with posteriors pushed toward 0 and 1.</p>
  <div class="speaker">Ask: are "win" and "prize" independent in spam? No. Then ask: does the filter need the exact probability, or only the decision?</div>
</section>'''

GAUSS = r'''<section class="unit" data-id="c04-s11-gaussian" data-title="Gaussian naive Bayes">
  <h3 class="sub">Numeric features: Gaussian naive Bayes</h3>
  <div class="eq">$$ p(x_j \mid c) = \mathcal N\bigl(x_j;\,\class{sym-mu}{\mu_{jc}},\class{sym-sig}{\sigma^2_{jc}}\bigr) = \exp\!\bigl(-(x_j - \mu_{jc})^2 / 2\sigma_{jc}^2\bigr) \big/ \sqrt{2\pi\sigma^2_{jc}} $$</div>
  <p class="f">Training: \(P(c) = N_c/N\); \(\mu_{jc}\) and \(\sigma^2_{jc}\) per feature and class. Nothing is optimized.</p>
  <figure>@@gauss@@
    <figcaption><b>Figure.</b> The likelihood of a reading is the height of each class's bell curve at that reading.</figcaption>
  </figure>
  <p class="notes-only">Training <dfn>Gaussian naive Bayes</dfn> means computing a mean \(\mu_{jc}\) and a variance \(\sigma^2_{jc}\) for every feature \(j\) within every class \(c\), plus the class shares \(N_c/N\) for the priors, where \(N_c\) is the number of training examples of class \(c\).</p>
  <p class="notes-only"><b>A worked example.</b> A monitoring system classifies a machine as normal or faulty from two sensor readings. From past data, @@g_prpct@@% of readings come from normal machines. Temperature is distributed as \(@@g_tn@@\) for normal and \(@@g_tf@@\) for faulty machines; vibration as \(@@g_vibn@@\) and \(@@g_vibf@@\). A new reading shows @@g_xq@@ °C and @@g_vq@@ mm/s.</p>
  <div class="c4b-tbl notes-only"><table>
    <tr><th>Class</th><th class="num">prior</th><th class="num">p(@@g_xq@@ | class)</th><th class="num">p(@@g_vq@@ | class)</th><th class="num">product</th><th class="num">posterior</th></tr>
    <tr><th>normal</th><td class="num">@@g_prn@@</td><td class="num">@@g_hn@@</td><td class="num">@@g_vn@@</td><td class="num">@@g_sn@@</td><td class="num">@@g_pn2@@</td></tr>
    <tr><th>faulty</th><td class="num">@@g_prf@@</td><td class="num">@@g_hf@@</td><td class="num">@@g_vf@@</td><td class="num">@@g_sf@@</td><td class="num">@@g_pf@@</td></tr>
  </table></div>
  <p class="notes-only">The prior favors "normal" nine to one, and the temperature alone favors "faulty" by a factor of @@g_ratio@@, so with the temperature alone it is nearly a tie: \(P(\text{faulty}) = @@g_pft@@\). The vibration reading is also far more typical of a faulty machine, and the two features multiplied give \(P(\text{faulty}) = @@g_pf@@\).</p>
  <div class="speaker">Reveal the reading and the two heights. The prior is 9 to 1 against "faulty"; the likelihood ratio from this one sensor is about 10 to 1 in favor, so it is nearly a tie until the second sensor is included.</div>
</section>'''

BOUND = r'''<section class="unit" data-id="c04-s11-bound" data-title="Straight or curved boundary">
  <h3 class="sub">What the boundary looks like</h3>
  <figure>@@bound@@
    <figcaption><b>Figure.</b> Gaussian naive Bayes on two datasets. Left: the variances are shared by both classes. Right: each class has its own.</figcaption>
  </figure>
  <p class="f">Each feature adds \(-(x_j-\mu_{jc})^2/2\sigma^2_{jc}\) to the log score; a shared \(\sigma\) cancels the squares: a line.</p>
  <p class="notes-only">In more detail: take the logarithm of the class score; each feature adds \(-(x_j - \mu_{jc})^2/(2\sigma^2_{jc})\) plus a constant. When both classes share the variance of each feature, the \(x_j^2\) terms are the same for both classes and cancel in the difference of the scores, which is then linear in \(\mathbf{x}\): the boundary is a straight line (a hyperplane in more dimensions). When the variances differ, the squares do not cancel and the boundary is a quadratic curve, here bending around the tight class. The ellipses show the fitted bell curves: they are always aligned with the axes, because each feature is modeled on its own, without any correlation between features.</p>
  <div class="speaker">Left panel, then right. Point at the ellipses: never tilted. That is the naive assumption made visible, and it matters in the next simulation.</div>
</section>'''

GPRED = r'''<section class="unit" data-id="c04-s11-gpred" data-title="Predict: correlated features">
  <h3 class="sub">Predict: when the features are correlated</h3>
  <div data-widget="predict" data-answer="1" data-why="It scores 90.8% on held-out points, where a linear boundary that follows the stripes reaches 98.3%. Each bell curve looks along one axis only, so the tilt of the stripes is invisible to the model.">
    <p class="pq">In the "Correlated features" data the two classes are long, parallel, diagonal stripes. Naive Bayes will…</p>
    <ul><li>separate them as well as any linear model</li><li>do clearly worse than a line along the stripes</li><li>fail completely (50%)</li></ul>
  </div>
  <div class="speaker">Take a quick vote by show of hands, then go to the next slide and choose "Correlated features".</div>
</section>'''
GSIM = r'''<section class="unit" data-id="c04-s11-sim1" data-title="Simulation: Gaussian naive Bayes">
  <h3 class="sub">Simulation: bell curves on the axes</h3>
  <div class="bench reveal-target" data-widget="c4nb" data-view="gauss" data-title="Explainer · Gaussian naive Bayes"></div>
  <p class="notes-only">The model consists of the eight numbers drawn on the axes: for each class, a bell curve for \(x_1\) along the bottom and one for \(x_2\) along the left edge. Click anywhere to place a query point. The read-out multiplies the prior by the two curve heights for each class, exactly as in the sensor table. With "Round blobs" the assumption holds and the boundary is close to the best possible (97.3% on held-out points). With "Unequal spread" the boundary bends around the tighter class, something a linear model cannot do (91.5% against 87.5% for logistic regression on the same points). With "Correlated features" the assumption fails and accuracy suffers.</p>
  <div class="speaker">Click a point between the stripes in the correlated data and read the two scores: the model is unsure where the answer is obvious to the eye.</div>
</section>'''

TENNIS = r'''<section class="unit" data-id="c04-s11-tennis" data-title="Categories: a table by hand">
  <h3 class="sub">Categorical features: a table by hand</h3>
  <figure>@@tennis@@
    <figcaption><b>Figure.</b> Ten days of weather, wind, and whether tennis was played. For categories, every likelihood is a count: of the days in a class, how many had this value?</figcaption>
  </figure>
  <p class="notes-only">For a categorical feature the likelihood \(P(x_j = v\mid c)\) is the share of class-\(c\) examples whose feature \(j\) equals \(v\). For the new day only two such shares per class are needed, one for the weather and one for the wind, and the gold squares count them: 1 of the 6 "Yes" days was sunny, 3 of the 4 "No" days were. The table is small enough to see everything, which makes it the best place to check the method by hand.</p>
  <div class="speaker">Ask the class to count before revealing the tallies: how many Yes days were sunny? How many No days?</div>
</section>'''

TENNISEX = r'''<section class="unit" data-id="c04-s11-tennisex" data-title="The table, worked out">
  <h3 class="sub">The table, worked out</h3>
  <div class="example" data-title="Play tennis on a sunny, windy day?">
    <div class="ex-prob"><p>Use the ten-day table to predict Play? for a day with Weather = Sunny and Wind = Strong, with naive Bayes and no smoothing.</p></div>
    <div class="ex-sol"><ol class="ex-steps">
      <li><span>Priors: 6 Yes and 4 No days, so \(P(\text{Yes}) = 0.6\), \(P(\text{No}) = 0.4\).</span></li>
      <li><span>Yes: \(P(\text{Sunny}\mid\text{Yes}) = 1/6\), \(P(\text{Strong}\mid\text{Yes}) = 1/6\), score \(0.6 \times \tfrac16 \times \tfrac16 = @@t_sy@@\).</span></li>
      <li><span>No: \(P(\text{Sunny}\mid\text{No}) = 3/4\), \(P(\text{Strong}\mid\text{No}) = 3/4\), score \(0.4 \times \tfrac34 \times \tfrac34 = @@t_sn@@\).</span></li>
      <li><span>Normalize: \(P(\text{No}\mid\text{day}) = @@t_sn@@ / (@@t_sn@@ + @@t_sy@@) = @@t_pn@@\).</span></li>
    </ol><p class="ex-ans">Predict No, with posterior @@t_pn@@.</p></div>
  </div>
  <p class="notes-only">The two scores are not probabilities: they leave out the evidence \(P(\text{Sunny}, \text{Strong})\). Dividing each by their sum puts it back, so the posteriors are @@t_pn@@ for No and @@t_py@@ for Yes. Notice what the naive assumption did: there are only two sunny and windy days in the table (days 2 and 9), both No, too few to estimate \(P(\text{Sunny}, \text{Strong}\mid c)\) directly. The product of two one-feature shares uses all ten days instead.</p>
  <div class="speaker">Work it on the board one step per click. Then ask: what if the day were Overcast? The No class has never seen an overcast day. That is the next slide.</div>
</section>'''

WALK = r'''<section class="unit" data-id="c04-s11-walk" data-title="Explainer: the table step by step">
  <h3 class="sub">Step by step, for any day</h3>
  <div class="bench" data-widget="c4nbwalk" data-title="Explainer · Naive Bayes on the ten-day table"></div>
  <p class="notes-only">Choose a day and step through the computation: the priors, the share of each class that matches the weather, the share that matches the wind, the product, and the normalized posteriors. Try Overcast with Strong wind: no "No" day was overcast, so \(P(\text{Overcast}\mid\text{No}) = 0\) and the No score is 0 whatever the wind says. Tick Laplace smoothing (explained below with words) and every share becomes (count + 1) / (class size + number of values): the No score is no longer zero, and \(P(\text{Yes}\mid\text{day})\) drops from 1 to @@to_py@@. For the sunny, windy day, smoothing moves the posterior of No from @@t_pn@@ to @@tl_pn@@.</p>
  <div class="speaker">Step through Sunny + Strong once, then switch to Overcast and stop at the weather step: the zero is the problem.</div>
</section>'''

KINDS = r'''<section class="unit" data-id="c04-s11-kinds" data-title="Three kinds of naive Bayes">
  <h3 class="sub">Three kinds of naive Bayes</h3>
  <figure>@@kinds@@</figure>
  <p class="notes-only">The classifier is always the same, \(\arg\max_c P(c)\prod_j P(x_j\mid c)\); only the model of one feature changes with the kind of data. Numeric features use bell curves (Gaussian naive Bayes, above). Count features such as word frequencies use <dfn>multinomial naive Bayes</dfn>, with one probability \(\class{sym-theta}{\theta_{jc}}\) per word and class; a word that occurs \(x_j\) times contributes its probability \(x_j\) times. Yes/no features use <dfn>Bernoulli naive Bayes</dfn>, which also counts the absence of a word as evidence: \(\theta^{x}(1-\theta)^{1-x}\) is \(\theta\) when the word is there and \(1 - \theta\) when it is not. The categorical table above is the general case of Bernoulli, with more than two values per feature. In scikit-learn these are <code>GaussianNB</code>, <code>MultinomialNB</code>, <code>BernoulliNB</code> and <code>CategoricalNB</code>.</p>
  <div class="speaker">One panel per click. Ask for one feature from their own field for each kind.</div>
</section>'''

WORDS = r'''<section class="unit" data-id="c04-s11-words" data-title="Word counts: a spam filter">
  <h3 class="sub">Word counts: a spam filter by hand</h3>
  <figure>@@words@@
    <figcaption><b>Figure.</b> Word probabilities counted from 4 spam messages (10 words) and 6 ham messages (12 words).</figcaption>
  </figure>
  <p class="f">New message <b>"free today"</b>: spam \(0.4 \times \tfrac{3}{10} \times \tfrac{2}{10} = @@s_ft_s@@\), ham \(0.6 \times \tfrac{1}{12} \times \tfrac{3}{12} = @@s_ft_h@@\), so \(P(\text{spam}) = @@s_pft@@\).</p>
  <p class="notes-only">A message is described by how often each word occurs, a <dfn>bag of words</dfn>; word order is ignored. Each class has one probability per word, \(\theta_{wc}\) = the share of word \(w\) among all the words of class \(c\), and the class score multiplies them, once per occurrence of the word:</p>
  <div class="eq notes-only">$$ \text{score}(c) = P(c)\ \prod_{w} \theta_{wc}^{\,\class{sym-nw}{n_w}}, \qquad \theta_{wc} = \frac{\class{sym-Nwc}{N_{wc}}}{\class{sym-Nc}{N_c}} = \frac{\text{count of } w \text{ in class } c}{\text{total words in class } c}. $$</div>
  <div class="c4b-tbl notes-only"><table>
    <tr><th>Word</th><th class="num">free</th><th class="num">win</th><th class="num">money</th><th class="num">meeting</th><th class="num">lunch</th><th class="num">today</th><th class="num">total</th></tr>
    <tr><th>count in 4 spam messages</th><td class="num">3</td><td class="num">2</td><td class="num">3</td><td class="num">0</td><td class="num">0</td><td class="num">2</td><td class="num">10</td></tr>
    <tr><th>count in 6 ham messages</th><td class="num">1</td><td class="num">0</td><td class="num">0</td><td class="num">4</td><td class="num">4</td><td class="num">3</td><td class="num">12</td></tr>
  </table></div>
  <p class="notes-only">"Ham" is the customary name for mail that is not spam. The priors are 4/10 and 6/10, the shares of the training messages. Training is one pass over the data to count words, which is why this model scales to millions of documents and vocabularies of hundreds of thousands of words.</p>
  <div class="speaker">Do "free today" on the board from the bars. Then ask the class to try "win money lunch" and wait for someone to notice the zeros.</div>
</section>'''

SMOOTH = r'''<section class="unit" data-id="c04-s11-smoothing" data-title="Zero counts and Laplace smoothing">
  <h3 class="sub">Zero counts are fatal: Laplace smoothing</h3>
  <div class="eq">$$ \class{sym-theta}{\theta_{wc}} = \frac{\class{sym-Nwc}{N_{wc}} + \class{sym-alpha}{\alpha}}{\class{sym-Nc}{N_c} + \alpha \class{sym-V}{V}}, \qquad \alpha = 1 \text{ (Laplace)},\ V = 6 $$</div>
  <p class="f">\(N_{wc}\): count of word \(w\) in class \(c\); \(N_c\): all words in class \(c\); \(V\): words in the vocabulary.</p>
  <figure class="f">@@smooth@@
    <figcaption><b>Figure.</b> After smoothing (filled) against before (dashed). The red 0s mark the probabilities that were zero; none is zero any more.</figcaption>
  </figure>
  <p class="f">"win money lunch": unsmoothed, both classes score 0; smoothed, \(P(\text{spam}) = @@s_pwml@@\).</p>
  <p class="notes-only">Without smoothing, the message "win money lunch" gets a spam score of 0, because "lunch" never occurred in spam, and a ham score of 0, because "win" never occurred in ham. One unseen word vetoes all other evidence. A count of zero in a small training set does not mean the event is impossible, only that we have not seen it yet. <dfn>Laplace smoothing</dfn> acts as if every word had been seen once more in every class than it really was; the probabilities still add up to 1 because the denominator grows by \(\alpha V\). Now spam scores \(0.4 \times \tfrac{3}{16} \times \tfrac{4}{16} \times \tfrac{1}{16} = @@s_wml_s@@\) and ham \(0.6 \times \tfrac{1}{18} \times \tfrac{1}{18} \times \tfrac{5}{18} = @@s_wml_h@@\), so \(P(\text{spam}) = @@s_pwml@@\). Other values of \(\alpha\), such as 0.1, give lighter smoothing; \(\alpha\) is a hyperparameter. Words that are not in the vocabulary at all are usually ignored at prediction time.</p>
  <div class="speaker">The smoothed spam score is dominated by "win" and "money"; "lunch" now merely lowers it by a factor of 16 instead of erasing it.</div>
</section>'''

WPRED = r'''<section class="unit" data-id="c04-s11-wpred" data-title="Predict: free free free lunch">
  <h3 class="sub">Predict: "free free free lunch"</h3>
  <div data-widget="predict" data-answer="1" data-why="P(lunch | spam) = 0 multiplies the whole spam score down to 0, so ham wins with any positive score. With Laplace smoothing the same message gets P(spam) = @@s_fffl@@.">
    <p class="pq">The message is "free free free lunch". Without smoothing, naive Bayes answers…</p>
    <ul><li>spam, because "free" occurs three times</li><li>ham, because "lunch" never occurred in spam</li><li>nothing: both scores are zero</li></ul>
  </div>
  <div class="speaker">Take a quick vote by show of hands, then go to the next slide and build the message.</div>
</section>'''
WSIM = r'''<section class="unit" data-id="c04-s11-sim2" data-title="Simulation: spam calculator">
  <h3 class="sub">Simulation: build a message</h3>
  <div class="bench reveal-target" data-widget="c4nb" data-view="words" data-title="Explainer · Spam calculator with Laplace smoothing"></div>
  <p class="notes-only">The table holds the training counts from this section. Press "add" to append words to the message and watch the two products. Then tick the smoothing box: every probability in the table changes a little, the zeros disappear, and the decision can flip.</p>
  <div class="speaker">Build "free free free lunch" live: clear, add free three times, add lunch. Toggle smoothing on and off.</div>
</section>'''

LOGS = r'''<section class="unit" data-id="c04-s11-logs" data-title="Work in log space">
  <h3 class="sub">Multiply by adding: work in log space</h3>
  <div class="eq">$$ \hat y = \arg\max_c\ \Bigl[\log P(c) + \sum_{j=1}^{d} \log P(x_j \mid c)\Bigr] $$</div>
  @@logtbl@@
  <p class="f">\(\log\) is increasing, so the winner is the same, and the sum never underflows.</p>
  <p class="notes-only">The table scores a message of \(n\) words, each with probability 0.01, in ordinary double-precision floating point. A real document has hundreds of words. The product of 200 probabilities of size 0.01 is \(10^{-400}\), smaller than any number a computer's floating point can hold. Multiplied one word at a time, the product reaches \(10^{-322}\) at 161 words and becomes exactly 0.0 at @@u_zero@@ words. This is <dfn>underflow</dfn>, and once both class scores are 0.0 they can no longer be compared. The sum of the logarithms is an ordinary number, @@u_200@@ at 200 words, and because the logarithm is increasing the class with the largest log score is still the winner. For "win money lunch" with smoothing, the log scores are \(@@s_ls@@\) for spam and \(@@s_lh@@\) for ham. The posterior comes from their difference without leaving log space: \(P(\text{spam}) = 1/(1 + e^{-(@@s_dl@@)}) = @@s_pwml3@@\), the same value as before.</p>
  <p class="notes-only">The log form shows something else. For word counts the log score is a constant plus a weighted sum of the counts \(n_w\), with weights \(\log\theta_{wc}\). So multinomial naive Bayes is a <em>linear</em> classifier in the count features, like logistic regression (4.3). The two differ in how the weights are obtained: by counting here, by minimizing the log loss there.</p>
  <div class="speaker">Type 0.01 ** 162 in a Python cell: it prints 0.0. Then 200 * log(0.01).</div>
</section>'''

WHEN = r'''<section class="unit" data-id="c04-s11-when" data-title="Strengths and limits">
  <h3 class="sub">Strengths, limits and when to use it</h3>
  <div class="ccards" style="grid-template-columns:minmax(0,1fr)">
    ''' + rowcard('p-green', 'clock', 'Strengths', ['very fast: training is counting', 'many features, little data', 'little to tune: \\(\\alpha\\) and the model kind'], f=False) + r'''
    ''' + rowcard('p-rose', 'warn', 'Limits', ['correlated features count twice', 'overconfident probabilities', 'less expressive than discriminative models']) + r'''
    ''' + rowcard('p-blue', 'target', 'Use it for', ['text, documents, spam', 'high-dimensional, sparse data', 'a first baseline for any task']) + r'''
  </div>
  <p class="notes-only">Less expressive means that naive Bayes cannot represent an interaction, a pattern that only shows when two features are looked at together, while discriminative models such as trees, neural networks or logistic regression with interaction features can. The exclusive or (XOR) data in 4.13 is the extreme case: each feature alone says nothing about the class, so naive Bayes does no better than guessing there. Because training is counting, the model can also be updated one example at a time, which is convenient for streams of data such as incoming mail. As a baseline, it answers a useful question cheaply: if a complex model cannot beat naive Bayes, look at the data again.</p>
  <div class="speaker">One card per click. Keep it short; the gallery in 4.13 shows these limits side by side with the other models.</div>
</section>'''

USES = r'''<section class="unit" data-id="c04-s11-uses" data-title="Where naive Bayes is used">
  <h3 class="sub">Where naive Bayes is used</h3>
  <figure>@@pipe@@
    <figcaption><b>Figure.</b> The spam filter of this section as a pipeline: the email's words, the bag of words, the naive Bayes posterior, the tag.</figcaption>
  </figure>
  <div style="font-size:1.12em"><div class="ccards c4-apps">
    ''' + card('p-rose', 'mail', 'Spam', 'the classic, since the 1990s') + r'''
    ''' + card('p-gold', 'chat', 'Sentiment', 'positive or negative reviews') + r'''
    ''' + card('p-blue', 'docs', 'Topics', 'news, support tickets') + r'''
    ''' + card('p-teal', 'heart', 'Diagnosis', 'symptoms as features') + r'''
  </div></div>
  <div class="logo-grid compact f" data-widget="logos"><a href="https://scikit-learn.org/stable/modules/naive_bayes.html" data-logo="scikitlearn"><b>scikit-learn naive Bayes</b></a></div>
  <p class="notes-only">The email "Get it free today!" contains two words of the six-word vocabulary, so it is the message "free today" of the spam calculation above, with \(P(\text{spam}) = @@p_spam_pipe@@\). The common thread of the applications is many features, each weak on its own, and a need for speed. Text is the typical case: tens of thousands of possible words, most absent from any one message. Sentiment analysis classifies reviews as positive or negative from their words, topic classification sorts news or support tickets into categories, and in diagnosis symptoms and test results are the features and the posteriors serve as an aid. Probabilistic spam filters of this kind were popularized in the early 2000s and are still part of many filtering systems, now usually next to other models. The code at the end of this section uses scikit-learn's <code>GaussianNB</code>.</p>
  <div class="speaker">The strip first: the same "free today" numbers as before. Then one tile per click. Ask: in which of these would overconfident probabilities be a problem? (Diagnosis.)</div>
</section>'''

COMPARE = r'''<section class="unit" data-id="c04-s11-compare" data-title="Five classifiers, five ideas">
  <h3 class="sub">Five classifiers, five ideas</h3>
  <div class="tw f"><table class="tbl" style="font-size:1.12em;line-height:1.35">
    <tr><th>Model</th><th>Key idea</th><th>Learns by</th><th>Boundary</th><th>Section</th></tr>
    <tr><th style="vertical-align:middle">Naive Bayes</th><td style="vertical-align:middle">generative, probabilistic</td><td style="vertical-align:middle">counting</td><td style="padding:.25em .5em">@@th_nb@@</td><td style="vertical-align:middle">4.11</td></tr>
    <tr><th style="vertical-align:middle">Logistic regression</th><td style="vertical-align:middle">discriminative, probabilistic</td><td style="vertical-align:middle">gradient descent on the log loss</td><td style="padding:.25em .5em">@@th_lr@@</td><td style="vertical-align:middle">4.3</td></tr>
    <tr><th style="vertical-align:middle">Support vector machine</th><td style="vertical-align:middle">widest margin</td><td style="vertical-align:middle">a quadratic program</td><td style="padding:.25em .5em">@@th_svm@@</td><td style="vertical-align:middle">4.10</td></tr>
    <tr><th style="vertical-align:middle">k-nearest neighbors</th><td style="vertical-align:middle">distance to stored examples</td><td style="vertical-align:middle">storing the data</td><td style="padding:.25em .5em">@@th_knn@@</td><td style="vertical-align:middle">4.7</td></tr>
    <tr><th style="vertical-align:middle">Decision tree</th><td style="vertical-align:middle">if-then rules</td><td style="vertical-align:middle">greedy splits</td><td style="padding:.25em .5em">@@th_tree@@</td><td style="vertical-align:middle">4.8</td></tr>
  </table></div>
  <p class="notes-only">Each idea brings its own assumption about the data, and the boundary column sketches the typical result. Naive Bayes assumes independent features within a class and draws a curved (quadratic) boundary, or a straight one when the variances are shared. Logistic regression and a linear SVM assume a straight boundary; the SVM puts it in the middle of the widest margin. k-NN assumes that nearby points share a class, so its boundary follows the training points. A tree assumes that the classes can be carved out by axis-aligned cuts, a staircase. 4.13 puts all of them on the same datasets.</p>
  <div class="speaker">Read the first column aloud and let the class fill in the key idea and the shape of the boundary from memory.</div>
</section>'''

SUM = r'''<section class="unit" data-id="c04-s11-sum" data-title="Take-aways">
  <h3 class="sub">Take-aways</h3>
  <ul>
    <li class="f">Classify by prior times likelihood: \(\hat y = \arg\max_c P(c)\prod_j P(x_j\mid c)\).</li>
    <li class="f">The naive assumption (features independent within a class) is wrong but useful: few parameters, training by counting.</li>
    <li class="f">Gaussian, multinomial or Bernoulli per kind of feature; smooth the counts and add logs.</li>
    <li class="f">Simple, fast and surprisingly effective: a strong baseline, especially for text.</li>
    <li class="f"><b>Next section:</b> the bias–variance tradeoff, the two ways any of these models can fail.</li>
  </ul>
  <div class="speaker">Naive Bayes is the baseline to beat on any text classification project.</div>
</section>'''

F['v_fhq_n'], F['v_fhq_d'] = F['v_fhq'].split('/')
g = lambda k: U.get(P + k)
teaching = [HEAD, g('glance'), WHAT, BAYES, CLASSIFY, NAIVE, GAUSS, BOUND, GPRED, GSIM, TENNIS, TENNISEX, WALK,
            KINDS, WORDS, SMOOTH, WPRED, WSIM, LOGS, WHEN, USES, COMPARE, g('check'), SUM]
a = U.span(P + 'head')[0]; b = U.span(P + 'sum')[1]
U.s = U.s[:a] + '\n'.join(fill(t) if '@@' in t else t for t in teaching) + U.s[b:]

m = re.search(r'(<script type="application/json" class="lecture-meta">)(.*?)(</script>)', U.s, re.S)
meta = json.loads(m.group(2))
gl = meta['glossary']
gl['evidence'] = 'In Bayes\' rule, the overall probability of the observed data, P(x). It is the same for every class and only normalizes the posteriors.'
gl['discriminative classifier'] = 'A classifier that models P(c | x) directly, such as logistic regression, instead of modeling how each class produces its features.'
meta['symbols']['Nwc'] = 'N_wc: how many times the word w occurs in the training messages of class c.'
meta['symbols']['Nc'] = 'N_c: the total number of words in the training messages of class c.'
gl['Bernoulli naive Bayes'] = 'Naive Bayes for yes/no features, such as whether each word occurs, in which the absence of a feature also counts as evidence.'
U.s = U.s[:m.start(2)] + '\n' + json.dumps(meta, indent=2, ensure_ascii=False) + '\n' + U.s[m.end(2):]
U.save()
print('4.11: units rewritten' + (' (refresh)' if IDEMP else ''))
