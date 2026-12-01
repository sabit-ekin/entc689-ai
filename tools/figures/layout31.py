"""Section 3.1 in the Chapter 1 layout: each teaching slide is a heading, at most one line and one big visual;
the explanation stays in notes-only paragraphs. Figures come from fig31.json (run fig31.py first).
Idempotent: every unit it touches is written in full.    cd site && python3 ../tools/figures/layout31.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, card
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig31.json')))
U = Units('lectures/ch03/01-what-is-ml.html')

U.replace('c03-s01-two-ways', f'''<section class="unit" data-id="c03-s01-two-ways" data-title="One task, two ways">
  <h3 class="sub">One task, two ways</h3>
  <p class="f slides-only">Flag spam from one number, links per 100 words: guess the threshold, or learn it from 200 marked messages.</p>
  <figure class="f">
    {F['spamhist']}
    <figcaption><b>Figure.</b> 2,000 new messages that neither rule has seen. A threshold written by hand (6 links) gets 62% of them right; the threshold learned from 200 marked messages (3.73 links) gets 85%.</figcaption>
  </figure>
  <p class="notes-only"><b>The task.</b> Flag spam email using one measurement: the number of links per 100 words.</p>
  <p class="notes-only"><b>By hand.</b> A programmer guesses a rule: "more than 6 links per 100 words is spam".</p>
  <p class="notes-only"><b>By learning.</b> Take 200 messages that people already marked as spam or not spam. Let the computer try every threshold and keep the one that makes the fewest mistakes on them. It picks 3.73.</p>
  <p class="notes-only"><b>The test.</b> On 2,000 new messages the hand rule is right 62% of the time, the learned rule 85%.</p>
  <aside class="aside"><b>Where the numbers come from.</b> The Python cell at the end of this section produces them. Run it and change the guess.</aside>
  <p class="notes-only">Nothing about the learned rule is clever. The computer did what a patient person would do: it looked at examples with known answers and chose the setting that fits them best. What changed is who does the choosing. The programmer no longer decides the threshold. The programmer decides what to measure, which kind of rule to consider, and how to score a rule, and then lets the data decide the rest.</p>
  <p class="notes-only">A person could of course guess better than 6. The point is not that people guess badly. The point is that the learned rule comes with evidence, and that it can be produced again, without new thinking, whenever the mail changes.</p>
  <div class="speaker">Show the histogram first and ask where they would put the line. Then reveal the two rules. Both have the same form; the only difference is where the number 3.73 came from.</div>
</section>''')

U.replace('c03-s01-flip', f'''<section class="unit" data-id="c03-s01-flip" data-title="Programming vs. learning">
  <h3 class="sub">Rules in, or rules out?</h3>
  <figure>
    {F['flip3']}
    <figcaption><b>Figure.</b> In traditional programming a person writes the rules. In machine learning the computer is given examples with their answers and produces the rules (the model), which a program then applies to new data.</figcaption>
  </figure>
  <p class="notes-only">Section 1.1 showed the first two rows. The third row is the part that is easy to forget: a trained model is used exactly like a hand-written program. It takes new inputs and returns answers, and from the outside nobody can tell which kind of rule is inside. The difference is how the rule was made, and what you must do when it stops working.</p>
  <p class="notes-only">Learning pays off when nobody can write the rule down, but examples are easy to collect. Try to write rules that tell a cat from a dog in a photograph, in terms of pixel values. Nobody can, although every child can do the task. The same holds for recognizing speech, reading handwriting, or judging from a vibration signal whether a bearing is worn. For these problems examples are easy to get and rules are close to impossible to state.</p>
  <p class="notes-only">Learning is also the better tool when the right rule keeps changing (spam, fraud, prices) or differs from user to user (recommendations). It is the wrong tool when the rule is known exactly and is simple. Nobody should learn sales tax from examples.</p>
  <aside class="aside"><b>A <dfn>label</dfn></b> is the known answer for one example: "spam" for a message, a price for a house. Labels are usually the expensive part of the data, because a person or a slow process has to produce them.</aside>
  <div class="speaker">One row per click. At the second row ask what moved: "rules" went from input to output. At the third, stress that a model is used like any other program.</div>
</section>''')

why = ''.join([
    card('p-blue', 'mail', 'Spam filtering', 'Spammers change tactics every week.'),
    card('p-rose', 'heart', 'Medical diagnosis', 'Patterns in scans and lab values.'),
    card('p-teal', 'car', 'Driver assistance', 'Lanes, signs and pedestrians in camera images.'),
    card('p-gold', 'star', 'Recommendations', 'What this viewer will watch next.'),
    card('p-purple', 'search', 'Search ranking', 'Which result answers the query.'),
    card('p-green', 'mic', 'Voice assistants', 'Speech to text, text to intent.'),
    card('p-orange', 'card', 'Fraud detection', 'One odd purchase among millions.'),
    card('p-slate', 'gear', 'Predictive maintenance', 'Vibration that signals a failing pump.')])
U.after('c03-s01-flip', f'''<section class="unit" data-id="c03-s01-why" data-title="Where learning pays off">
  <h3 class="sub">Where learning pays off</h3>
  <div class="ccards c4">{why}</div>
  <p class="f">Common thread: the rule is too complex to write, examples are plentiful, and the world keeps changing.</p>
  <p class="notes-only">Every card is a problem with many inputs (pixels, words, transactions, sensor samples), no rule anyone can write down, and a steady supply of examples. Several also change over time, so a fixed rule would decay. These are the conditions under which learning beats writing rules, and they are worth checking before starting any project: if the rule is short and stable, write it; if it is not, and examples exist, learn it.</p>
  <div class="speaker">Ask which of the eight they used today. Most students have used at least four.</div>
</section>''') if not U.has('c03-s01-why') else None

U.after('c03-s01-why', f'''<section class="unit" data-id="c03-s01-patterns" data-title="Patterns learned from examples">
  <h3 class="sub">Patterns learned from examples</h3>
  <p class="f slides-only">The same recipe works whatever the input is: pixels, signals or words.</p>
  <figure class="f">
    {F['patterns']}
    <figcaption><b>Figure.</b> Three learned models. None of them was given a rule; each was fitted to examples of inputs with their answers.</figcaption>
  </figure>
  <p class="notes-only">A learned model finds relationships that are hidden in the raw numbers and that a person could not state as rules: which arrangements of dark pixels make a 7, which mix of frequencies in a vibration signal goes with a worn bearing, which words make a review positive. It also scales beyond what a person can look at. A model can weigh thousands of measurements at once and apply the result to millions of inputs a day.</p>
  <p class="notes-only">The recipe is identical in the three rows. What changes is how the input is turned into numbers, the subject of section 3.4, and how flexible the model must be, the subject of most of this course. Images, signals and text need the flexible models of the deep learning chapters; a table of measurements is often well served by the classic models of Chapter 4.</p>
  <div class="speaker">Ask for one more row from their own field: what goes in, what comes out?</div>
</section>''') if not U.has('c03-s01-patterns') else None

U.replace('c03-s01-def', f'''<section class="unit" data-id="c03-s01-def" data-title="What learning means">
  <h3 class="sub">What "learning" means here</h3>
  <div class="box def f"><b>Definition · Machine learning</b>
    <p>A program learns when its performance at a task, measured by a number we choose, improves as it is given more experience. <dfn>Machine learning</dfn> is the study of such programs.</p>
  </div>
  <div class="ccards">{card('p-blue', 'target', 'Task', 'Decide whether a message is spam.')}{card('p-teal', 'docs', 'Experience', 'Messages whose answer is known.')}{card('p-gold', 'bars', 'Performance', 'Fraction of new messages classified correctly.')}</div>
  <p class="notes-only">This way of stating it goes back to Tom Mitchell's textbook. It is deliberately modest. It says nothing about understanding or thinking. A spam filter that improves with more marked messages is learning in this sense, and so is a language model trained on a large part of the internet. The definition also tells you what to ask about any learning system: what is the task, what counts as experience, and how is performance measured? If one of the three is vague, the project is in trouble before any code is written.</p>
  <div class="speaker">Have students name task, experience and performance for a self-driving car's lane keeping, and for a movie recommender.</div>
</section>''')

U.replace('c03-s01-ingredients', f'''<section class="unit" data-id="c03-s01-ingredients" data-title="Three ingredients">
  <h3 class="sub">Three ingredients: data, model, loss</h3>
  <figure class="f">
    {F['loop']}
    <figcaption><b>Figure.</b> The training loop. The model turns inputs into predictions, the loss scores them against the labels, and the parameters are changed to make the loss smaller.</figcaption>
  </figure>
  <div class="eq f">$$ \\class{{sym-L}}{{L}}(\\class{{sym-theta}}{{\\theta}}) = \\frac{{1}}{{\\class{{sym-n}}{{n}}}} \\sum_{{i=1}}^{{n}} \\class{{sym-ell}}{{\\ell}}\\bigl(\\class{{sym-f}}{{f}}_{{\\theta}}(\\class{{sym-x}}{{x}}_i),\\, \\class{{sym-y}}{{y}}_i\\bigr), \\qquad \\text{{training: find the }} \\theta \\text{{ that makes }} L \\text{{ small.}} $$</div>
  <ul class="notes-only">
    <li><b>Data:</b> \\(\\class{{sym-n}}{{n}}\\) examples \\((\\class{{sym-x}}{{x}}_i, \\class{{sym-y}}{{y}}_i)\\), an input and its correct output.</li>
    <li><b><dfn>Model</dfn>:</b> a family of rules \\(\\class{{sym-f}}{{f}}_{{\\class{{sym-theta}}{{\\theta}}}}\\) with adjustable numbers \\(\\theta\\).</li>
    <li><b><dfn>Loss</dfn>:</b> a number that says how wrong the model is on the data.</li>
  </ul>
  <p class="notes-only">In the spam example the data are 200 pairs (links, spam or not). The model is the family of rules "spam if links \\(> \\class{{sym-t}}{{t}}\\)", and its single <dfn>parameter</dfn> is the threshold \\(t\\). The per-example loss \\(\\ell\\) is 1 for a mistake and 0 for a correct answer, so \\(L(t)\\) is the fraction of mistakes. <dfn>Training</dfn> tried every sensible \\(t\\) and kept the best one: the next slide shows that search as it happens.</p>
  <p class="notes-only">Every method in this course fits this pattern. What changes is the content of the three boxes, and the way the search is carried out:</p>
  <ul class="notes-only">
    <li><b>Data</b> is the subject of section 3.4: features, labels, and how to split data so that results can be trusted.</li>
    <li><b>Models</b> start with a straight line (section 4.1), continue with trees, nearest neighbors and other classic models in Chapter 4, and become neural networks in Chapter 6.</li>
    <li><b>Losses</b> start with squared error (section 4.1) and cross-entropy (section 4.3); section 6.4 collects them.</li>
    <li><b>The search</b> cannot try every setting when a model has millions of parameters. Gradient descent (section 4.2) is the search method used for almost everything that follows.</li>
  </ul>
  <aside class="aside"><b>Hover the symbols.</b> Every symbol in an equation explains itself when you point at it.</aside>
  <div class="speaker">Write the three words on the board and keep them there for the whole chapter. Every later model is a new entry in one of the three columns.</div>
</section>''')

U.after('c03-s01-ingredients', '''<section class="unit" data-id="c03-s01-sweep" data-title="Training is a search">
  <h3 class="sub">Training is a search</h3>
  <div class="bench" data-widget="c3sweep" data-title="Animation · Searching for the threshold with the fewest mistakes"></div>
  <p class="notes-only">The animation is the spam learner at work. A candidate threshold sweeps from 0 to 9 links per 100 words. At each position the 200 labeled messages are classified by the rule "spam if links &gt; t", the misclassified ones are ringed, and the fraction of mistakes \\(L(t)\\) is plotted below. At \\(t = 0\\) every message is flagged, so all 100 good ones are mistakes (50%). At \\(t = 9\\) nothing is flagged and all 100 spam messages are missed (50% again). In between the curve dips to its lowest point, 11.5% mistakes at \\(t = 3.73\\): that threshold is the learned rule.</p>
  <p class="notes-only">Trying every value works here because there is one parameter. With two parameters the curve becomes a surface, with a million parameters it is a landscape nobody can draw, and the search has to follow the slope downhill instead of trying everything. That is gradient descent, the subject of section 4.2.</p>
  <div class="speaker">Let it run once without comment, then replay and stop talking at the dip. Ask: what would you do if there were two thresholds to choose?</div>
</section>''') if not U.has('c03-s01-sweep') else None

curve = U.get('c03-s01-curve')
curve = curve.replace('<svg class="fig" viewBox="0 0 440 204"', '<svg class="fig big" viewBox="0 0 440 204"')
curve = curve.replace('<g style="fill:var(--maroon-ink)">', '<g class="p-blue" style="fill:var(--pc)">')
curve = curve.replace('<g style="fill:none;stroke:var(--ink-blue);stroke-width:2">', '<g class="p-orange" style="fill:none;stroke:var(--pc);stroke-width:2">')
curve = curve.replace('<p class="f"><b>Yes:</b>', '<p class="f"><b>Yes:</b>').replace('The hollow points are 8 new', 'The hollow orange points are 8 new')
U.replace('c03-s01-curve', curve)

U.after('c03-s01-curve', f'''<section class="unit" data-id="c03-s01-curve2" data-title="Curve fitting vs. machine learning">
  <h3 class="sub">Curve fitting and machine learning, side by side</h3>
  <div class="ccards">
    <div class="ccard p-slate f"><svg class="ic" viewBox="0 0 24 24"><path d="M3 19c4 0 4-13 9-13s5 13 9 13"/><path d="M3 19h18"/></svg><b>Classic curve fitting</b><ul><li>a few variables, small data</li><li>a fixed formula chosen in advance</li><li>summarize the points you measured</li><li>judged by the fit to those points</li></ul></div>
    <div class="ccard p-blue f"><svg class="ic" viewBox="0 0 24 24"><circle cx="5" cy="7" r="2"/><circle cx="5" cy="17" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="7" r="2"/><circle cx="19" cy="17" r="2"/><path d="M7 7.6l3.2 3.2M7 16.4l3.2-3.2M14 11l3.2-3M14 13l3.2 3"/></svg><b>Machine learning</b><ul><li>thousands of inputs, large data</li><li>flexible model families</li><li>predict cases nobody has measured</li><li>judged on data held back: validation and test</li></ul></div>
  </div>
  <p class="f">Machine learning is curve fitting with one strict rule: it must generalize.</p>
  <p class="notes-only">The left column describes the fit you may have done in a physics lab: a handful of points, a formula from theory (a line, an exponential decay), and a result that summarizes the measurements. The right column is the same mathematics under different conditions. The inputs are many (every pixel of an image), the model family is chosen for flexibility rather than from theory, and the result is worth something only if it holds on inputs nobody has measured yet. That last demand brings in the tools of sections 3.4 and 3.5: held-back data, validation, and restraint on purpose (regularization, Chapter 9).</p>
  <div class="speaker">Ask who has fitted a curve in a lab. Which column did that fit live in? What would change if they had to predict the next experiment?</div>
</section>''') if not U.has('c03-s01-curve2') else None

U.replace('c03-s01-fields', f'''<section class="unit" data-id="c03-s01-fields" data-title="Statistics, optimization and ML">
  <h3 class="sub">How it relates to statistics and optimization</h3>
  <figure class="f">
    {F['venn']}
    <figcaption><b>Figure.</b> Machine learning draws on statistics, optimization and computing, and sits where the three overlap. What sets it apart is how success is judged: by the error on data the rule has not seen.</figcaption>
  </figure>
  <p class="f">Machine learning = data + optimization + the demand to generalize.</p>
  <div class="ccards notes-only">
    {card('p-purple', 'bell', 'Statistics', '<i>What can we conclude about the process behind the data?</i> Judged by sound conclusions, with their uncertainty.', f=False)}
    {card('p-orange', 'bowl', 'Optimization', '<i>Which choice makes a given objective smallest?</i> Judged by the value of that objective.', f=False)}
    {card('p-blue', 'net', 'Machine learning', '<i>Which rule will predict well on new cases?</i> Judged by the error on data the rule has not seen.', f=False)}
  </div>
  <p class="notes-only"><b>Statistics.</b> Machine learning borrows most of its mathematics from statistics: averages, variance, likelihood, and the idea that data are samples from a process. The emphasis differs. A statistician fitting a line often wants to know whether the slope is really different from zero, and how sure we can be. A machine learning engineer fitting the same line wants the predictions to be accurate next month. The first goal favors simple models whose parts can be interpreted, smaller data sets and explicit assumptions. The second accepts any model that predicts well, including ones nobody can interpret, and usually has far more data. Many real projects need both views, and the border between the fields is not sharp.</p>
  <p class="notes-only"><b>Optimization.</b> Training is an optimization problem: minimize the loss over the parameters. But the loss on the training data is only a stand-in for what we care about, which is the loss on future data. An optimizer that drives the training loss to zero has solved its own problem perfectly and may have produced the left curve of the curve-fitting figure. Optimization is the engine of machine learning, not its destination.</p>
  <p class="notes-only"><b>Computing.</b> The third circle is what made the field practical: data in large amounts, and hardware fast enough to fit models with millions of parameters to them (Section 1.1, "Three ingredients").</p>
  <div class="speaker">Point at the middle of the diagram, then at the line below it: only machine learning is judged on data it has not seen.</div>
</section>''')

U.replace('c03-s01-myths', f'''<section class="unit" data-id="c03-s01-myths" data-title="Common misconceptions">
  <h3 class="sub">Four common misconceptions</h3>
  <div class="ccards">
    {card('p-purple', 'chat', '"The model understands."', 'It reproduces patterns in its training data.')}
    {card('p-rose', 'scale', '"The model is objective."', 'It copies the data, biases included.')}
    {card('p-gold', 'target', '"High accuracy means it is right."', 'Some predictions are wrong, and the score depends on the test data.')}
    {card('p-slate', 'dbx', '"A better algorithm fixes bad data."', 'No learner finds a pattern the data do not contain.')}
  </div>
  <p class="notes-only"><b>"The model understands."</b> It reproduces patterns in its training data. Whether that deserves the word is a separate question. <b>"The model is objective."</b> It copies the data, including the biases in how the data were collected and labeled. <b>"High accuracy means it is right."</b> Predictions are estimates. Some will be wrong, and the score depends on which data it was measured on. <b>"A better algorithm fixes bad data."</b> No learner can find a pattern that the data do not contain.</p>
  <div class="box pit notes-only"><b>Common pitfall</b><p>Treating a trained model as finished. A learned rule describes the data it was trained on. When the world changes, as in the simulation above, the rule silently gets worse. Section 3.3 makes monitoring a stage of the pipeline for this reason.</p></div>
  <p class="notes-only">None of this makes learned models less useful. A weather forecast is also approximate, probabilistic and dependent on its data, and still worth having. It does mean that the working attitude is the one you bring to any measuring instrument: know what it was calibrated on, check it against known cases, and do not trust it outside its range. Section 1.4 discusses bias and fairness in detail.</p>
  <div class="speaker">Ask for a real example of each. For the second, a hiring model trained on past hiring decisions works well.</div>
</section>''')

GIGO = f'''<section class="unit" data-id="c03-s01-gigo" data-title="Garbage in, garbage out">
  <h3 class="sub">Garbage in, garbage out</h3>
  <p class="f slides-only">The same learner, the same 200 messages, three sets of labels. Scores on 2,000 new messages:</p>
  <div class="media f" style="grid-template-columns:minmax(0,1fr) minmax(7em,15em)">
    <figure style="margin:0">
      {F['gigo']}
      <figcaption><b>Figure.</b> Random mistakes in the labels barely hurt: they push the threshold both ways and mostly cancel. A labeler with a systematic bias is copied exactly: the learner reproduces the labeler's rule of 6 links and its 62%.</figcaption>
    </figure>
    <figure class="photo"><img src="img/ch03-gigo.jpg" alt="Illustration: a pile of garbage goes into a machine of gears and comes out as garbage." width="1280" height="712" loading="lazy" style="max-height:9em"><figcaption>Garbage in, garbage out. <span class="credit">Illustration from R. Girdhar, "Machine learning: garbage in, garbage out", Medium; via the instructor's slides.</span></figcaption></figure>
  </div>
  <p class="notes-only">The experiment repeats the spam learner three times. With the correct labels it learns \\(t = 3.73\\) and gets 84.8% of new messages right. Flipping 30% of the labels at random, so that every third message has the wrong answer, moves the threshold only to 3.83 and the score to 84.4%. A labeler who marks a message as spam only when it has more than 6 links per 100 words is a different matter: the learner finds that labeler's rule, \\(t = 6.00\\), and scores 62.3% on the true labels, exactly as badly as the hand-written rule.</p>
  <p class="notes-only">The lesson is the one in the second card of the previous slide. A learner imitates its labels, so whatever is systematic in them, a habit, a blind spot or a prejudice, becomes part of the model. Random noise is a nuisance; systematic bias is inherited. No choice of algorithm can undo it, because from the learner's point of view the biased labels are the truth.</p>
  <div class="speaker">Before revealing the bars, ask which they expect to hurt more: 30% random errors or one careless labeler. Most expect the random errors.</div>
</section>'''
if U.has('c03-s01-gigo'): U.replace('c03-s01-gigo', GIGO)
else: U.after('c03-s01-myths', GIGO)

# a spam filter is a classifier (new unit before "One task, two ways")
CLS = f'''<section class="unit" data-id="c03-s01-classifier" data-title="A spam filter is a classifier">
  <h3 class="sub">A spam filter is a classifier</h3>
  <figure class="f">
    {F['classifier']}
    <figcaption><b>Figure.</b> Every incoming message goes through a classifier that reads a few measurements of it and decides: inbox or spam folder. The question of this section is where the classifier's rule comes from.</figcaption>
  </figure>
  <p class="notes-only">A spam filter is the standard first example of a learning problem. Its input is a message, described by measurements such as the number of links, the sender and the formatting. Its output is one of two classes, spam or not spam. Spam is a good case for learning because the rules keep changing, as spammers adapt to whatever filter is in use, and because there are enormous numbers of messages, many of which people have already marked.</p>
  <div class="speaker">Ask who has had a good message land in the spam folder. That mistake is the subject of the exercise at the end of the section.</div>
</section>'''
if U.has('c03-s01-classifier'): U.replace('c03-s01-classifier', CLS)
else: U.after('c03-s01-glance', CLS)

# polynomial fits of degree 0 to 3 (new unit before "Is it just curve fitting?")
DEG = f'''<section class="unit" data-id="c03-s01-degrees" data-title="Fitting a curve">
  <h3 class="sub">Fitting a curve: degree 0 to 3</h3>
  <p class="f slides-only">Curve fitting chooses a function \\(f(x)\\) from a family and makes its error on the points small.</p>
  <figure class="f">
    {F['degrees']}
    <figcaption><b>Figure.</b> The same nine points fitted by least squares with polynomials of degree 0 (a constant), 1 (a line), 2 (a parabola) and 3 (a cubic), one per panel. Each family contains the previous one, so the error on these points can only go down as the degree grows.</figcaption>
  </figure>
  <p class="notes-only">The figure is curve fitting in its classic form: a family of functions (polynomials up to some degree), an error to minimize (the mean squared vertical distance to the points), and the best member of the family. The training errors fall from 1.430 for the constant to 0.246 for the line, 0.165 for the parabola and 0.151 for the cubic. The constant is clearly too simple. Whether the cubic is better than the line cannot be told from these numbers alone, because they are measured on the same points the curves were fitted to. The next slide shows what happens when the degree keeps growing.</p>
  <div class="speaker">Ask which curve they would trust for a new x between the points, and which for x = 6, beyond them.</div>
</section>'''
if U.has('c03-s01-degrees'): U.replace('c03-s01-degrees', DEG)
else: U.after('c03-s01-sweep', DEG)

# section opener: a small hub figure (data, algorithm, model, prediction)
head = U.get('c03-s01-head')
if 'data-fig="hub"' not in head:
    k = head.index('  <div class="goals f">')
    head = head[:k] + f'''  <figure class="f" data-fig="hub">{F['hub']}</figure>\n''' + head[k:]
else:
    a = head.index('<figure class="f" data-fig="hub">'); b = head.index('</figure>', a) + 9
    head = head[:a] + f'''<figure class="f" data-fig="hub">{F['hub']}</figure>''' + head[b:]
U.replace('c03-s01-head', head)

U.save(); print('ok')
