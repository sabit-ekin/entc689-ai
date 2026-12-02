"""Section 3.2 in the Chapter 1 layout: each teaching slide is a heading, at most one line and one big visual
(a computed figure, colored cards or an animation); the explanation stays in notes-only paragraphs.
Figures and numbers come from fig32.json (run fig32.py first). Idempotent: every unit it touches is written
in full, and inserted units are replaced in place when they already exist.
    cd site && python3 ../tools/figures/layout32.py"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from units import Units, card, ic, IC
IC.update({
    'home': '<path d="M3 11l9-7 9 7"/><path d="M5 10v10h14V10"/><path d="M10 20v-6h4v6"/>',
    'globe': '<circle cx="12" cy="12" r="8.5"/><path d="M3.5 12h17M12 3.5c3 3 3 14 0 17M12 3.5c-3 3-3 14 0 17"/>',
    'coin': '<ellipse cx="12" cy="7" rx="7" ry="3"/><path d="M5 7v5c0 1.7 3.1 3 7 3s7-1.3 7-3V7M5 12v5c0 1.7 3.1 3 7 3s7-1.3 7-3v-5"/>',
    'route': '<circle cx="6" cy="18" r="2"/><circle cx="18" cy="6" r="2"/><path d="M8 18h6a3 3 0 0 0 0-6h-4a3 3 0 0 1 0-6h6"/>',
    'pointer': '<path d="M5 3l14 7-6 2-2 6z"/>',
    'layers': '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
    'scatter': '<path d="M4 20h16M4 20V4"/><circle cx="8" cy="15" r="1.3"/><circle cx="12" cy="11.5" r="1.3"/><circle cx="16" cy="9" r="1.3"/><path d="M6 17.5l13-11"/>',
})
F = json.load(open(os.path.join(HERE, 'fig32.json'))); N = F['_nums']
U = Units('lectures/ch03/02-types-of-ml.html')

def put(prev, uid, html):
    """Write unit uid in full: in place if it exists, else right after unit prev."""
    html = html.strip('\n')
    for k, v in F.items():
        if not k.startswith('_'): html = html.replace('@@' + k + '@@', v)
    assert '@@' not in html, uid
    if U.has(uid): U.replace(uid, html)
    else: U.after(prev, html)
def ucard(col, icon, title, items, lead=''):
    return (f'<div class="ccard {col} f">{ic(icon)}<b>{title}</b>{lead}<ul>'
            + ''.join(f'<li>{i}</li>' for i in items) + '</ul></div>')

# ---------------------------------------------------------------- section head (a link back to Section 1.1)
put(None, 'c03-s02-head', r'''<section class="unit section-head" data-id="c03-s02-head" data-title="Supervised, unsupervised and reinforcement learning">
  <h2>Supervised, unsupervised and reinforcement learning</h2>
  <p>Learning problems are sorted by the feedback the learner gets. It may be told the right answer for every example, it may get no answers at all, or it may only receive a score after it acts. These three situations call for different methods, and recognizing which one you are in is the first step of any project.</p>
  <div class="goals f"><b>After this section you can</b>
    <ul>
      <li>tell supervised, unsupervised and reinforcement learning apart by the feedback available,</li>
      <li>distinguish regression from classification, and name three unsupervised tasks,</li>
      <li>describe the reinforcement-learning loop and the exploration-exploitation tradeoff,</li>
      <li>choose the right kind of learning for a problem described in words.</li>
    </ul>
  </div>
  <p class="notes-only">Section 1.1 gave a first look at the three kinds and a map for choosing a method. This section starts from an overview of all three and goes further. For each kind it shows what the learner is given, what it produces and where it struggles, with small computed examples, and it ends with a way to tell from a problem described in words which kind you are facing.</p>
  <div class="speaker">Framing question for the whole section: what does the learner get told? Everything else follows from that.</div>
</section>''')

# ---------------------------------------------------------------- supervised
put(None, 'c03-s02-supervised', r'''<section class="unit" data-id="c03-s02-supervised" data-title="Supervised learning">
  <h3 class="sub">Supervised learning: examples with answers</h3>
  <div class="box def f"><b>Definition · Supervised learning</b>
    <p>Given examples \((\class{sym-x}{x}_i, \class{sym-y}{y}_i)\) of inputs with their correct outputs, find a mapping \(\class{sym-f}{f}\) with \(f(x) \approx y\) that also works for new inputs. This is <dfn>supervised learning</dfn>.</p>
  </div>
  <figure class="f">
    @@supflow@@
    <figcaption><b>Figure.</b> Training turns labeled examples into a model. Using the model turns a new input into a prediction. The numbers are the house example two slides on.</figcaption>
  </figure>
  <p class="notes-only">The "supervisor" is the column of known answers. Each wrong prediction on a training example tells the learner how to adjust.</p>
  <p class="notes-only">Producing a sensible output for an input that was never seen is the whole purpose.</p>
  <p class="notes-only">Supervised learning is the most widely used kind of machine learning, because so many useful questions have this form: from an email, predict whether it is spam; from an image, the object in it; from sensor readings, the remaining life of a part. Its price is the labels. Somebody, or some slow and costly process, must provide the correct output for every training example.</p>
  <div class="speaker">Ask what the label would cost in three cases: spam (free, users click a button), tumor images (a radiologist's time), time to failure (you must wait for machines to fail).</div>
</section>''')

labeled = ''.join([
    card('p-blue', 'mail', 'Email → spam or not', 'Features: words, sender, links. Label: spam or not spam.'),
    card('p-teal', 'home', 'House → sale price', 'Features: size, location, age. Label: the price it sold for.'),
    card('p-purple', 'image', 'Image → object', 'Features: pixel values. Label: cat, dog, car, ...'),
    card('p-orange', 'wave', 'Vibration → time to failure', 'Features: signal samples. Label: hours until the part failed.')])
put('c03-s02-supervised', 'c03-s02-suppics', r'''<section class="unit" data-id="c03-s02-suppics" data-title="Learning from labeled pictures">
  <h3 class="sub">Learning from labeled pictures</h3>
  <p class="f slides-only">Show the model pictures with their names; it then names a picture it has never seen.</p>
  <figure class="f">
    @@supicons@@
    <figcaption><b>Figure.</b> Supervised learning in pictures. Labeled images train a model; the trained model gives a label to a new image that came without one.</figcaption>
  </figure>
  <p class="notes-only">The same two steps as the house example, with images instead of numbers. During training the model sees many pictures, each with its label (apple, car, house, tree), and adjusts itself until its outputs agree with the labels. After training it is shown a new picture with no label, here a car of a different color than any it was trained on, and it outputs the label it finds most likely. Real image classifiers are trained on thousands to millions of labeled pictures, and the model is a neural network (Chapters 6 and 7), but the shape of the problem is exactly this.</p>
  <div class="speaker">Ask what the model would say for a picture of a bicycle, a class it never saw. It can only answer with one of the four labels it knows.</div>
</section>''')

put('c03-s02-suppics', 'c03-s02-labeled', f'''<section class="unit" data-id="c03-s02-labeled" data-title="Labeled data">
  <h3 class="sub">Labeled data: features in, a label out</h3>
  <div class="ccards">{labeled}</div>
  <p class="f">Each example pairs its features (the inputs) with a label (the correct output).</p>
  <p class="notes-only">The features are the measurements or attributes the model may look at. The label is the ground truth for that example, the answer the model should learn to give. The four cards are the same kind of problem with different inputs: words, house attributes, pixel values, samples of a vibration signal. What makes all four supervised is the second half of each pair. Somebody, or some process, recorded the right answer: users who clicked "spam", sales records, people who tagged photographs, a maintenance log that says when each part failed. Section 3.4 looks closely at features and labels, and at how to split labeled data so that results can be trusted.</p>
  <div class="speaker">Ask for a fifth card from the students' own field: what are the features, and what is the label?</div>
</section>''')

put('c03-s02-labeled', 'c03-s02-house', r'''<section class="unit" data-id="c03-s02-house" data-title="Example: a house price">
  <h3 class="sub">Example: predicting a house price</h3>
  <p class="f slides-only">Five past sales. What should a house of 1,800 square feet cost?</p>
  <figure class="f">
    @@house@@
    <figcaption><b>Figure.</b> The five sales and the line that fits them best. The line also answers for a size that was never sold: about 333 thousand dollars at 1,800 square feet.</figcaption>
  </figure>
  <div class="example notes-only" data-title="Predicting a house price">
    <div class="ex-prob"><p>Five past house sales give size and price. Predict the price of a house of 1,800 square feet, which is not in the data.</p>
    <div class="tw"><table class="tbl">
    <tr><th>House</th><th>Size \(x\) (sq ft)</th><th>Price \(y\) (thousand dollars)</th></tr>
    <tr><td>1</td><td>1,000</td><td>200</td></tr>
    <tr><td>2</td><td>1,400</td><td>265</td></tr>
    <tr><td>3</td><td>1,600</td><td>300</td></tr>
    <tr><td>4</td><td>2,000</td><td>370</td></tr>
    <tr><td>5</td><td>2,400</td><td>430</td></tr>
  </table></div></div>
    <div class="ex-sol">
      <p>The line that fits these five points best is \(\hat y = 0.166\,x + 34.2\) (section 4.1 shows how to find it). Each extra 100 square feet adds about 16.6 thousand dollars.</p>
      <p>For \(x = 1800\): \(\hat y = 0.16592 \times 1800 + 34.25 = 332.9\).</p>
      <p class="ex-ans">About 333 thousand dollars, for a house size that was never in the data.</p>
    </div>
  </div>
  <div class="speaker">Ask for a guess before the line appears. Then ask what the same line says for 10,000 square feet, and whether anyone would trust it.</div>
</section>''')

# ---------------------------------------------------------------- regression and classification
put(None, 'c03-s02-regclass', r'''<section class="unit" data-id="c03-s02-regclass" data-title="Regression and classification">
  <h3 class="sub">Regression and classification</h3>
  <figure>
    @@regclass@@
    <figcaption><b>Figure.</b> Regression fits a curve through the outputs. Classification finds a boundary between groups of inputs.</figcaption>
  </figure>
  <p class="notes-only"><dfn>Regression</dfn>: the output is a number (price, temperature, hours to failure).</p>
  <p class="notes-only"><dfn>Classification</dfn>: the output is one of a fixed set of categories (spam or not, one of ten digits).</p>
  <p class="notes-only">The two share everything except the type of output, and therefore the way errors are measured. In regression an error has a size: predicting 330 when the truth is 300 is off by 30, and squared error is the usual loss (section 4.1). In classification a prediction is either the right category or a wrong one. A classifier divides the input space into regions, one per class, and the surface between two regions is the <dfn>decision boundary</dfn>. Most classifiers also output a probability for each class, which says how sure they are (section 4.3). Measuring the quality of a classifier takes more care than counting correct answers, and section 4.4 is devoted to it.</p>
  <div class="speaker">Regression first; the classification panel comes on the next click. Point out the axes: in regression the vertical axis is the output, in classification both axes are inputs and the output is the color.</div>
</section>''')

regvs = (ucard('p-blue', 'scatter', 'Regression', ['output: a number, continuous', 'asks: how much? how many?', 'example: a house price', 'picture: a curve through the points', 'an error has a size']) +
         ucard('p-purple', 'tag', 'Classification', ['output: one of a few classes', 'asks: which class?', 'example: spam or not spam', 'picture: a boundary between groups', 'an answer is right or wrong']))
put('c03-s02-regclass', 'c03-s02-regvscls', f'''<section class="unit" data-id="c03-s02-regvscls" data-title="A number or a class?">
  <h3 class="sub">A number or a class?</h3>
  <div class="ccards">{regvs}</div>
  <p class="f">Same learning pipeline, different output. Quick test: does the average of two outputs make sense?</p>
  <p class="notes-only">A quick test for your own problem: would it make sense to average two outputs? The average of two prices is a price, so price prediction is regression. The average of "cat" and "dog" is nothing, so it is classification. Be careful with categories that happen to be written as numbers, such as zip codes or part numbers.</p>
  <div class="speaker">Quick round: house price, tumor benign or malignant, tomorrow's temperature, which word was spoken, star rating from 1 to 5 (a good argument: it can be treated either way).</div>
</section>''')

# ---------------------------------------------------------------- unsupervised
put(None, 'c03-s02-unsup', r'''<section class="unit" data-id="c03-s02-unsup" data-title="Unsupervised learning">
  <h3 class="sub">Unsupervised learning: structure without answers</h3>
  <figure>
    @@unsup3@@
    <figcaption><b>Figure.</b> The three main unsupervised tasks, each on computed data with no labels, with the methods most often used for each.</figcaption>
  </figure>
  <div class="box def notes-only"><b>Definition · Unsupervised learning</b>
    <p>Given inputs \(\class{sym-x}{x}_i\) only, with no correct outputs, find structure in them: groups, a simpler description, or points that do not fit. This is <dfn>unsupervised learning</dfn>.</p>
  </div>
  <p class="notes-only">The methods under each panel are the ones you will meet most often. Clustering: k-means, density-based spatial clustering of applications with noise (DBSCAN) and hierarchical clustering (Chapter 5). Dimensionality reduction: principal component analysis (PCA), t-distributed stochastic neighbor embedding (t-SNE) for pictures of high-dimensional data, and autoencoders, neural networks trained to squeeze their input through a few numbers and rebuild it. Anomaly detection: autoencoders again (a point they rebuild badly is unusual), clustering (a point far from every cluster), k-nearest neighbors (k-NN) (a point whose nearest neighbors are far away) and the one-class support vector machine (SVM), which draws a boundary around the normal data.</p>
  <p class="notes-only">Unlabeled data are everywhere: customer behavior logs, sensor measurements, network traffic, images nobody has annotated. Only the inputs are there, with no target column. Unsupervised learning is often exploratory rather than predictive. Its key question is not "what is the output for this input?" but "what structure is in these data?". The next slides take the three panels one at a time and then add a fourth idea, self-supervised learning.</p>
  <div class="speaker">Name the three panels before explaining any of them: groups, a shorter description, the odd ones out.</div>
</section>''')

c0 = [c for c in N['seg_centers']]
order = sorted(range(3), key=lambda j: -c0[j][0])
seg_txt = ', '.join(f'{c0[j][0]:.1f} visits and {c0[j][1]:.0f} dollars' for j in order)
cnts = sorted(set(int(c) for c in N['seg_counts']))
assert cnts == [30], cnts
put('c03-s02-unsup', 'c03-s02-cluster', f'''<section class="unit" data-id="c03-s02-cluster" data-title="Clustering">
  <h3 class="sub">Clustering: customer segments</h3>
  <p class="f"><dfn>Clustering</dfn> puts similar points in the same group. Nobody says what the groups are.</p>
  <figure class="f">
    @@segments@@
    <figcaption><b>Figure.</b> 90 customers described by two numbers each. None carries a label. Told only to find three groups, k-means finds the three segments; the circles mark the group centers.</figcaption>
  </figure>
  <p class="notes-only">Customer segmentation is the classic use. The method here is k-means, the simplest clustering algorithm: it alternates between assigning each point to the nearest of k group centers and moving each center to the average of its group (the one-dimensional example below shows the two steps). A store knows for each customer how often they visit and how much they spend per visit (in practice also what they buy, how they browse and where they live). There is no correct segment to learn from. The algorithm groups customers who are close in these numbers, and people then decide what each group means and what to do with it: a loyalty reward for the frequent small spenders, a reminder for the rare big spenders. Here k-means finds three groups of 30 customers each, with centers at {seg_txt} per visit. The two features were first put on a common scale, because dollars would otherwise swamp visits in the distance between customers (section 3.4 discusses such scaling).</p>
  <figure class="notes-only">
    @@kmeans1d@@
    <figcaption><b>Figure.</b> Six customers by monthly spending. Nobody labeled them, yet two groups are plain to see, and two steps of k-means find them.</figcaption>
  </figure>
  <div class="example notes-only" data-title="Two groups of customers">
    <div class="ex-prob"><p>Six customers spend 12, 15, 18, 60, 66 and 72 dollars per month. Split them into two groups, starting from the guesses 12 and 72 for the group centers.</p></div>
    <div class="ex-sol">
      <ol class="ex-steps">
        <li><span>Assign each customer to the nearer center: 12, 15 and 18 go to the first, 60, 66 and 72 to the second.</span></li>
        <li><span>Move each center to the average of its group: \\((12+15+18)/3 = 15\\) and \\((60+66+72)/3 = 66\\).</span></li>
        <li><span>Assign again: nothing changes, so the procedure stops.</span></li>
      </ol>
      <p class="ex-ans">Groups {{12, 15, 18}} with center 15 and {{60, 66, 72}} with center 66.</p>
    </div>
  </div>
  <p class="notes-only">This is the k-means algorithm in one dimension. Section 5.1 develops it for many dimensions, and the rest of Chapter 5 covers other ways to cluster (hierarchical clustering, density-based spatial clustering of applications with noise (DBSCAN), Gaussian mixtures).</p>
  <p class="notes-only">Unsupervised learning matters because most data have no labels. Logs, sensor streams, documents and images pile up at no cost, while labels need people. The price is that there is no answer key. A clustering cannot be "92% correct", because nobody defined the correct groups. Whether the two groups above are useful depends on what you do with them, for example sending them different offers.</p>
  <div class="speaker">Ask: are the three segments "right"? There is no answer key. The test is whether the grouping is useful, for example for choosing offers.</div>
</section>''')

put('c03-s02-cluster', 'c03-s02-dimred3', f'''<section class="unit" data-id="c03-s02-dimred3" data-title="Three numbers to two to one">
  <h3 class="sub">Fewer dimensions: three numbers, two, one</h3>
  <div class="bench" data-widget="c3project" data-title="Interactive · Three numbers to two to one"></div>
  <figure class="notes-only">
    @@dimred3d@@
    <figcaption><b>Figure.</b> {N['dimred3d_n']:.0f} readings of three sensors, drawn in an oblique view. They lie close to a tilted plane. Describing each point by its two coordinates in that plane keeps {N['dimred3d_keep']*100:.0f}% of the spread. The colors mark the four quarters of the plane in both views.</figcaption>
  </figure>
  <p class="notes-only">In the interactive view, drag the three-dimensional cloud to see its depth. <b>2D</b> drops each point onto the best plane and turns the plane to face you; <b>1D</b> drops each point once more, onto the first direction, a line. The figure shows the three- and two-dimensional views side by side. Each point is one moment of a machine, measured by three sensors. The three readings move together, so the points do not fill the space: they lie close to a plane. The plane is found by principal component analysis: its two directions are those in which the points spread most. The {N['dimred3d_n']:.0f} points sit a little above or below it; in the left view the {N['dimred3d_front']:.0f} points in front of the plane have a short line down to it, and those behind it are drawn fainter. Replacing each point by its position in the plane, two numbers instead of three, keeps {N['dimred3d_keep']*100:.0f}% of the spread (the total variance) of the data. The right view is that description, and it is a picture you can read at a glance, which the three-dimensional cloud only barely is.</p>
  <p class="notes-only">The one-dimensional step keeps only the position along the first direction, the direction of largest spread. That single number keeps {N['dimred1d_keep']*100:.0f}% of the spread: the points spread along the second direction too, so a line throws away much more than the plane did. How many numbers to keep is a choice between a short description and a faithful one, and section 5.6 shows how to make it.</p>
  <div class="speaker">Ask what was lost: only the small distance of each point from the plane. The next slide does the same thing one dimension lower.</div>
</section>''')

put(None, 'c03-s02-dimred', f'''<section class="unit" data-id="c03-s02-dimred" data-title="Dimensionality reduction">
  <h3 class="sub">Dimensionality reduction</h3>
  <p class="f"><dfn>Dimensionality reduction</dfn> describes each point with fewer numbers while keeping most of the information.</p>
  <figure class="f">
    @@dimred@@
    <figcaption><b>Figure.</b> Two sensors that rise and fall together carry little more than one number's worth of information. Keeping the position along the dashed line and dropping the small distance from it halves the description and keeps {N['dimred_keep']*100:.0f}% of the spread.</figcaption>
  </figure>
  <p class="notes-only">Real data often have hundreds or thousands of measurements per example, and many of them move together. A plant with 300 sensors does not have 300 independent things going on. If three underlying quantities drive most of the readings, three well-chosen numbers summarize each moment, and an operator can plot the state of the plant on a screen. The benefits are pictures of data you could not otherwise look at, less noise, and faster learning for whatever model comes next.</p>
  <p class="notes-only">The figure shows the simplest version: find the direction along which the data spread most, and describe each point by its position along it. That method is principal component analysis (section 5.6). Section 5.7 covers methods that follow curved structure, which are mainly used to draw high-dimensional data in two dimensions.</p>
  <div class="speaker">Everyday version: height in centimeters and height in inches are two columns and one number. Real cases are noisier but the same idea.</div>
</section>''')

# the anomaly unit (definition and worked example) stays as it is; a figure unit follows it
z1, z2 = N['z']
put('c03-s02-anomaly', 'c03-s02-fences', f'''<section class="unit" data-id="c03-s02-fences" data-title="Two rules for far from normal">
  <h3 class="sub">Two ways to say "far from normal"</h3>
  <p class="f slides-only">The same sensor readings, judged by a band around the average and by box-plot fences.</p>
  <figure class="f">
    @@fences@@
    <figcaption><b>Figure.</b> Left: the band of plus or minus three standard deviations around the average. Right: a box plot with fences 1.5 interquartile ranges beyond the quartiles. Both rules pass 20.4 and flag 21.2.</figcaption>
  </figure>
  <p class="notes-only">The z-score rule of the previous slide draws a band around the average: \\(\\class{{sym-mu}}{{\\mu}} \\pm 3\\class{{sym-sigma}}{{\\sigma}}\\), from {N['mu']-3*N['sd']:.2f} to {N['mu']+3*N['sd']:.2f}. A box plot uses quartiles instead. A quarter of the eight normal readings lie below the first quartile, Q1 = {N['q1']:.3f}, and a quarter above the third quartile, Q3 = {N['q3']:.3f} (computed by linear interpolation between the sorted readings, the default of NumPy's <code>percentile</code>). The interquartile range (IQR) is Q3 − Q1 = {N['iqr']:.2f}, and the usual fences lie 1.5 IQR beyond the quartiles, at {N['lof']:.2f} and {N['hif']:.2f}. Both rules agree here: 20.4 (\\(z = {z1:.1f}\\)) is normal and 21.2 (\\(z = {z2:.1f}\\)) is an anomaly.</p>
  <p class="notes-only">The fences have one advantage. A single wild reading among the "normal" data barely moves the quartiles, but it can inflate the standard deviation enough to hide itself inside a wider band. That is why box plots are a common first look at a column of measurements.</p>
  <div class="speaker">Ask which rule they would trust if one of the eight "normal" readings were itself a fault.</div>
</section>''')

put(None, 'c03-s02-selfsup', f'''<section class="unit" data-id="c03-s02-selfsup" data-title="Self-supervised learning">
  <h3 class="sub">Self-supervised learning: labels for free</h3>
  <figure class="f">
    @@selfsup@@
    <figcaption><b>Figure.</b> Hide a word, and the hidden word is the label. This sentence of {N['selfsup_words']:.0f} words gives {N['selfsup_words']:.0f} training examples, one per hidden word, and nobody had to label anything.</figcaption>
  </figure>
  <p class="f"><dfn>Self-supervised learning</dfn> turns unlabeled data into a supervised problem. It is how large language models are trained.</p>
  <p class="notes-only">Take any sentence and hide a word: <i>"The pump failed because the bearing was ___."</i> The hidden word is the label. The data supplied it, and no person had to.</p>
  <p class="notes-only">Labels are the bottleneck of supervised learning, and unlabeled text, images and audio exist in enormous amounts. Self-supervised learning connects the two. The method is supervised in every technical respect (inputs, correct outputs, a loss), but the correct outputs are cut out of the data themselves: the next word of a sentence, a masked word, a hidden patch of an image. A billion sentences give many billions of training examples without any labeling effort.</p>
  <p class="notes-only">To predict a hidden word well, a model has to pick up grammar, facts and some reasoning about what is plausible. That is why a model trained only to predict the next word turns out to be useful for translation, summarizing and answering questions. Chapter 10 builds such models. For now, file the idea in the right place: by the data it needs, it is unsupervised; by the way it learns, it is supervised.</p>
  <div class="speaker">Let the class fill in the blank before showing the labels. Their guesses (worn, damaged, dry) show how much knowledge the task needs.</div>
</section>''')

supvs = (ucard('p-blue', 'tag', 'Supervised', ['labels: required', 'goal: predict outputs', 'tasks: regression, classification', 'example: spam detection']) +
         ucard('p-teal', 'cluster', 'Unsupervised', ['labels: not needed', 'goal: discover structure', 'tasks: clustering, fewer dimensions, anomalies', 'example: customer segmentation']))
put('c03-s02-selfsup', 'c03-s02-supvsun', f'''<section class="unit" data-id="c03-s02-supvsun" data-title="Supervised vs. unsupervised">
  <h3 class="sub">Supervised vs. unsupervised, side by side</h3>
  <div class="ccards">{supvs}</div>
  <p class="f">Labels are the dividing line: they cost effort, and they make the answer checkable.</p>
  <p class="notes-only">With labels, a model can be scored: compare its outputs with the known answers on examples it has not seen. Without labels there is no answer key, and an unsupervised result is judged by whether it helps with what comes next. Self-supervised learning sits on the border: it needs only unlabeled data, but it trains like a supervised learner.</p>
  <div class="speaker">Ask which column a spam filter trained on user clicks belongs to, and which column a filter that groups similar messages belongs to.</div>
</section>''')

# ---------------------------------------------------------------- reinforcement learning

parts = ''.join([
    card('p-gold', 'robot', 'Agent', 'The learner and decision maker. Thermostat: its controller.'),
    card('p-slate', 'globe', 'Environment', 'Everything the agent acts on: the room, the weather.'),
    card('p-teal', 'eye', 'State', 'What the agent observes now: the room temperature.'),
    card('p-gold', 'pointer', 'Action', 'A choice it makes: heating on or off.'),
    card('p-green', 'coin', 'Reward', 'A number after each action: comfort minus energy cost.'),
    card('p-purple', 'route', 'Policy', 'Its rule from state to action: the thing that is learned.')])
put('c03-s02-supvsun', 'c03-s02-rlinside', r'''<section class="unit" data-id="c03-s02-rlinside" data-title="Reinforcement learning">
  <h3 class="sub">Reinforcement learning: inside the agent</h3>
  <figure class="f">
    <svg class="fig big" viewBox="0 0 640 292" role="img" aria-label="Reinforcement learning, inside the agent. The agent box holds a policy, which maps the state to an action, and a learning algorithm. The environment sends the state, or observation, to the policy and to the learning algorithm, and sends the reward to the learning algorithm. The policy sends the action to the environment. The learning algorithm updates the policy."><g class="p-gold"><rect class="pf" x="150" y="8" width="340" height="164" rx="14" style="fill-opacity:.5"/><text class="pt h" x="162" y="30">Agent</text></g><g class="p-purple"><rect class="pd" x="330" y="38" width="146" height="54" rx="10"/><text x="403" y="62" text-anchor="middle" style="fill:var(--surface);font:700 15px var(--ui)">Policy</text><text x="403" y="80" text-anchor="middle" style="fill:var(--surface);font:500 11px var(--ui)">state → action</text></g><g class="p-gold"><rect class="pd" x="168" y="104" width="150" height="56" rx="10"/><text x="243" y="128" text-anchor="middle" style="fill:var(--surface);font:700 15px var(--ui)">Learning</text><text x="243" y="146" text-anchor="middle" style="fill:var(--surface);font:500 11px var(--ui)">algorithm</text></g><g class="p-gold"><line class="ps" x1="318" y1="124" x2="371.9" y2="97.9" style="stroke-width:2.2"/><path class="pd" d="M380,94 L373.7,101.6 L370.1,94.3 z"/><text class="pt sm" x="356" y="128">policy update</text></g><g class="p-slate"><rect class="pf" x="222" y="222" width="196" height="52" rx="10"/><text class="pt h" x="320" y="245" text-anchor="middle">Environment</text><text class="sm" x="320" y="262" text-anchor="middle">everything it acts on</text></g><g class="p-gold"><path class="ps" d="M476,65 L560,65 L560,248 L428,248" style="fill:none;stroke-width:2.6"/><line class="ps" x1="440" y1="248" x2="429" y2="248" style="stroke-width:2.6"/><path class="pd" d="M420,248 L429,243.9 L429,252.1 z"/><text class="pt h" x="568" y="160">action</text></g><g class="p-teal"><path class="ps" d="M222,262 L60,262 L60,65 L318,65" style="fill:none;stroke-width:2.6"/><line class="ps" x1="310" y1="65" x2="319" y2="65" style="stroke-width:2.6"/><path class="pd" d="M328,65 L319,69 L319,61 z"/><path class="ps" d="M60,120 L156,120" style="fill:none;stroke-width:2.6"/><line class="ps" x1="150" y1="120" x2="157" y2="120" style="stroke-width:2.6"/><path class="pd" d="M166,120 L157,124 L157,116 z"/><text class="pt h" x="68" y="284">state (observation)</text></g><g class="p-green"><path class="ps" d="M222,236 L100,236 L100,146 L156,146" style="fill:none;stroke-width:2.6"/><line class="ps" x1="150" y1="146" x2="157" y2="146" style="stroke-width:2.6"/><path class="pd" d="M166,146 L157,150.1 L157,141.9 z"/><text class="pt h" x="108" y="228">reward</text></g><g class="p-gold"><svg class="licon" x="498" y="4" width="34" height="34" viewBox="0 0 24 24" aria-hidden="true"><circle class="i-s" cx="12" cy="12" r="4.6" style="stroke:none"/><path d="M19 12a7 7 0 1 1-2.05-4.95"/><path d="M16.95 4.25V7.05H14.15"/><path class="i-f" d="M12 8.6l1 2.4 2.4 1-2.4 1-1 2.4-1-2.4-2.4-1 2.4-1z"/></svg><text class="pt h" x="538" y="19">Reinforcement</text><text class="pt h" x="538" y="36">learning</text></g></svg>
    <figcaption><b>Figure.</b> The agent holds a policy, which turns the state into an action, and a learning algorithm, which uses the states and rewards to improve the policy.</figcaption>
  </figure>
  <p class="f">In reinforcement learning, an <dfn>agent</dfn> acts on an <dfn>environment</dfn>. Its only feedback is a <dfn>reward</dfn>. It never sees the "correct" action.</p>
  <p class="notes-only">In <dfn>reinforcement learning</dfn> the learner is not given a table of examples. It produces its own data by acting. At each step it observes the state \(\class{sym-s}{s}\) (what it can see of the situation), chooses an action \(\class{sym-a}{a}\), and receives a reward \(\class{sym-r}{r}\) and a new state. Steps are counted with a subscript: in state \(S_t\) the agent takes action \(A_t\), and the environment answers with the reward \(R_{t+1}\) and the next state \(S_{t+1}\). Its goal is a <dfn>policy</dfn>, a rule for choosing actions, that collects as much reward as possible over time.</p>
  <p class="notes-only">Looking inside the agent separates two jobs. The policy acts: given the current state (or observation, when the agent cannot see everything), it picks the action that goes out to the environment. The learning algorithm watches: it receives the same states and the rewards that follow the actions, and from them it updates the policy so that actions that led to more reward become more likely. In the bandit of this section the policy is epsilon-greedy and the learning algorithm is the running-average update of \(\class{sym-Q}{Q}\); in the grid world it is Q-learning.</p>
  <div class="speaker">Point at the two incoming arrows of the learning algorithm: it needs the state and the reward. The policy needs only the state.</div>
</section>''')

put('c03-s02-rlinside', 'c03-s02-rlparts', f'''<section class="unit" data-id="c03-s02-rlparts" data-title="The parts of the loop">
  <h3 class="sub">The parts of the loop</h3>
  <div class="ccards">{parts}</div>
  <p class="notes-only">Every reinforcement-learning problem is described by these six parts, and naming them is the first step of setting one up. The thermostat is a small example: the controller is the agent, the room is the environment, the temperature it reads is the state, switching the heating is the action, and the reward rewards comfort and penalizes energy use. Rewards can be positive (encouragement) or negative (a penalty), and they may arrive long after the action that earned them. The policy is the output of learning, in the way a fitted line is the output of regression.</p>
  <div class="speaker">Do the six cards for a second example from the class, for instance a cruise control or a video game character.</div>
</section>''')

put('c03-s02-rlparts', 'c03-s02-rlloop', '''<section class="unit" data-id="c03-s02-rlloop" data-title="The loop, step by step">
  <h3 class="sub">The loop, step by step</h3>
  <div class="bench" data-widget="c3rlloop" data-title="Animation · An agent in a grid world"></div>
  <p class="notes-only">The grid world is about the smallest environment worth the name. The state is the agent's cell and the actions are the four moves. Every move costs 1, also a move into the wall or the edge, which leaves the agent where it was. The goal pays +10 and the pit −10, and either one ends the try. The animation runs the loop one phase at a time: the agent observes its state, chooses an action, the environment moves it (or not), and a reward comes back and is added to the running total.</p>
  <p class="notes-only">"First try" is the agent before it knows anything. It moves at random, bumps into the edge and the wall, and after 9 steps walks into the pit, for a total of −18. It then plays 30 tries in all, each time nudging its estimate of how good every move is in every cell (the rule is called Q-learning, and one move in five is chosen at random to keep exploring; Sutton and Barto explain it). "After 30 tries" shows it following those estimates: 5 steps straight to the goal, a total of +6, the best possible. The small faint arrows in the cell corners are its policy, the move it now picks in each cell. On the trail, a move into the wall or the edge shows as a short stub that ends in a bar, and the step's reward appears in the panel. Of the 30 tries, 26 reached the goal, including all of the last 10. Nobody told the agent the way; the rewards did.</p>
  <div class="speaker">Play the first try and narrate the four phases aloud for two steps, then let it run. Ask what the agent should conclude from the pit. Then show "After 30 tries".</div>
</section>''')

ex_unused = (ucard('p-gold', 'robot', 'Walking robot', ['agent: the controller', "environment: the robot's body and the floor", 'action: motor commands', 'reward: distance covered without falling']) +
      ucard('p-purple', 'game', 'Board game', ['agent: the player program', 'environment: board and opponent', 'action: a move', 'reward: win or loss at the end']) +
      ucard('p-teal', 'antenna', 'Network scheduler', ['agent: the scheduler', 'environment: users and the radio channel', 'action: who transmits next, and at what power', 'reward: throughput and fairness']))
put('c03-s02-rlloop', 'c03-s02-rlex', f'''<section class="unit" data-id="c03-s02-rlex" data-title="Where reinforcement learning is used">
  <h3 class="sub">Robots, games and schedulers</h3>
  <figure class="f">
    @@rlex3@@
    <figcaption><b>Figure.</b> Three agent-environment loops: a walking robot, a board game and a network scheduler, each with its own action, state and reward.</figcaption>
  </figure>
  <p class="f">Same loop each time; only the meaning of state, action and reward changes.</p>
  <ul class="notes-only">
    <li><b>Walking robot:</b> the agent is the controller; the environment is the robot's body and the floor; an action is a set of motor commands; the reward is the distance covered without falling.</li>
    <li><b>Board game:</b> the agent is the player program; the environment is the board and the opponent; an action is a move; the reward is a win or a loss at the end.</li>
    <li><b>Network scheduler:</b> the agent is the scheduler; the environment is the users and the radio channel; an action is who transmits next, and at what power; the reward is throughput and fairness.</li>
  </ul>
  <p class="notes-only">The three loops are the classic application areas: robotics, games, and the allocation of resources such as bandwidth, transmit power or time slots. A robot's physics is hard to model exactly, and its control is a continuous interaction, which favors learning from experience. A game has a clear reward and needs a long-term strategy, since a move that looks bad now may win later. A scheduler in a wireless network decides again many times a second, and its reward mixes how much data gets through with how fairly the users are served.</p>
  <div class="speaker">For each card ask what the state is: what does the agent observe before it acts?</div>
</section>''')

expl_unused = ''.join([
    card('p-purple', 'search', 'Explore', 'Try actions whose value is uncertain, to learn more.'),
    card('p-gold', 'target', 'Exploit', 'Choose the best-looking action, to collect reward now.'),
    card('p-rose', 'warn', 'Never explore', 'Lock onto a safe choice and miss a better one.')])
put(None, 'c03-s02-explore', f'''<section class="unit" data-id="c03-s02-explore" data-title="Exploration vs. exploitation">
  <h3 class="sub">Exploration vs. exploitation</h3>
  <div class="bench" data-widget="c3explore" data-title="Interactive · Explore or exploit?"></div>
  <p class="f slides-only">Exploit: pull the best-looking machine. Explore: pull one at random. ε is the share of random pulls.</p>
  <p class="notes-only">In the interactive view every pull is labeled. A purple <b>EXPLORE</b> pull is a machine chosen at random, which happens with probability ε; a gold <b>EXPLOIT</b> pull is the machine whose estimate is highest so far. The bars are the estimates, the running averages of each machine's payouts, and "Show the true payout rates" draws the hidden rates across them. The strip keeps the last 40 pulls; a filled square paid a coin. Reset replays the same sequence. Try ε = 0, where every pull exploits and the player can lock onto a machine that is not the best, and ε = 1, where every pull explores and the estimates become accurate but the reward stays near the average of the four rates.</p>
  <figure class="notes-only">
    @@banditcurve@@
    <figcaption><b>Figure.</b> Left: average reward per pull over 2,000 players for each setting, smoothed over {N['bandit_win']:.0f} pulls. A player who never explores (ε = 0) settles at about {N['bandit_eps0.0'][0]:.2f}; one who only explores (ε = 1) stays at the average of the four rates; a little exploration (ε = 0.1) climbs toward the best machine. Right: the share of all pulls that went to the best machine.</figcaption>
  </figure>
  <p class="notes-only">Four slot machines pay with unknown probabilities. You want as many coins as possible. Do you keep pulling the machine that has paid best so far (<dfn>exploitation</dfn>), or try the others to learn more (<dfn>exploration</dfn>)?</p>
  <ul class="notes-only">
    <li><b>Explore:</b> try actions whose value is uncertain, to learn more.</li>
    <li><b>Exploit:</b> choose the best-looking action, to collect reward now.</li>
    <li><b>Never explore:</b> lock onto a safe choice and miss a better one.</li>
  </ul>
  <p class="notes-only">The figure plays the four machines of this section (payout rates 0.20, 0.35, 0.50 and 0.70) with the epsilon-greedy player defined on the next slide: 500 pulls for each of 2,000 independent players per setting, with the reward of each pull averaged over the players (and smoothed over {N['bandit_win']:.0f} pulls for the drawing). Over all 500 pulls the average reward is {N['bandit_eps0.0'][0]:.3f} for ε = 0, {N['bandit_eps0.1'][0]:.3f} for ε = 0.1 and {N['bandit_eps1.0'][0]:.3f} for ε = 1, and the share of pulls that go to the best machine is {N['bandit_eps0.0'][1]*100:.0f}%, {N['bandit_eps0.1'][1]*100:.0f}% and {N['bandit_eps1.0'][1]*100:.0f}%. The Python cell at the end of the section repeats the experiment with 100 players, so its numbers differ slightly.</p>
  <p class="notes-only">The tradeoff is real in both directions. An agent that never explores can lock onto a mediocre choice forever, because it never gathers the evidence that would change its mind. An agent that always explores learns the value of every action precisely and never uses that knowledge. Every reinforcement learner, and many everyday decisions (which restaurant tonight?), must balance the two: learn, or earn. A problem with a single state and several actions, like the slot machines, is called a multi-armed bandit, and it isolates exactly this tradeoff.</p>
  <div class="speaker">Restaurant version: always go to your favorite, or sometimes try a new one?</div>
</section>''')

put('c03-s02-explore', 'c03-s02-epsgreedy', r'''<section class="unit" data-id="c03-s02-epsgreedy" data-title="Epsilon-greedy">
  <h3 class="sub">Epsilon-greedy: a simple balance</h3>
  <div class="box def f"><b>Definition · Epsilon-greedy</b>
    <p>With probability \(\class{sym-eps}{\varepsilon}\) choose an action at random. Otherwise choose the action with the highest estimate \(\class{sym-Q}{Q}(a)\). After a reward \(\class{sym-r}{r}\), update the average of the chosen action:</p>
    <div class="eq">$$ \class{sym-N}{N}(a) \leftarrow N(a) + 1, \qquad \class{sym-Q}{Q}(a) \leftarrow Q(a) + \frac{\class{sym-r}{r} - Q(a)}{\class{sym-N}{N}(a)} . $$</div>
  </div>
  <p class="f"><b>Worked step.</b> A machine paid 2 times in 4 pulls, so \(Q = 0.5\). The fifth pull pays 1: \(Q = 0.5 + (1 - 0.5)/5 = 0.6\).</p>
  <p class="notes-only">The update is only a running average written so that old rewards need not be stored: after five pulls with three payouts the average is \(3/5 = 0.6\), and the formula gives the same number. The strategy is called <dfn>epsilon-greedy</dfn>. With \(\varepsilon = 0.1\) and four machines, the best-looking machine is chosen with probability \(1 - 0.1 + 0.1/4 = 0.925\), and each of the others with probability \(0.025\).</p>
  <div class="speaker">Show that the update formula is just the average: three payouts in five pulls is 0.6 either way.</div>
</section>''')

hard = ''.join([
    card('p-gold', 'clock', 'Delayed rewards', 'A game is won after many moves. Which ones earned it?'),
    card('p-rose', 'warn', 'Risky exploration', 'A bad action on a real machine can break it.'),
    card('p-purple', 'layers', 'Huge state spaces', 'Joint angles and camera images give countless states.'),
    card('p-slate', 'wave', 'Unstable training', 'What the agent learns changes the data it sees next.')])
put('c03-s02-bandit', 'c03-s02-rlhard', f'''<section class="unit" data-id="c03-s02-rlhard" data-title="Why reinforcement learning is hard">
  <h3 class="sub">Why reinforcement learning is hard</h3>
  <div class="ccards">{hard}</div>
  <p class="f">Powerful, but harder than supervised learning, and often trained in simulation first.</p>
  <p class="notes-only">Two things make this harder than supervised learning. First, the reward says how good the outcome was, not what the best action would have been. Second, rewards are often delayed: a game is won or lost after many moves, and the learner must work out which of them deserve the credit. On top of that, exploring can be expensive or dangerous on a real machine, which is why much reinforcement learning is done in simulation first. This course does not develop the methods further. The reference by Sutton and Barto is the standard place to continue.</p>
  <p class="notes-only">Two more difficulties appear in larger problems. A grid world has 12 cells, but a robot with a dozen joints and a camera has more states than it could ever visit, so the agent must generalize from the states it has seen to similar ones, which brings in the models of the later chapters. And the data are not fixed: as the policy changes, so do the states the agent visits, which can make training unstable.</p>
  <div class="speaker">Connect each card back to the grid world: the pit came after several moves (delay), and the first try was random (exploration).</div>
</section>''')

# ---------------------------------------------------------------- which kind fits?
kinds_unused = (ucard('p-blue', 'tag', 'Supervised', ['have: inputs with correct outputs', 'feedback: the right answer', 'goal: predict a value or class', 'time: does not matter'], '<i>What is the output for this new input?</i>') +
         ucard('p-teal', 'cluster', 'Unsupervised', ['have: inputs only', 'feedback: none', 'goal: discover structure', 'time: does not matter'], '<i>What structure is in these data?</i>') +
         ucard('p-gold', 'cycle', 'Reinforcement', ['have: a system to act on', 'feedback: rewards, often delayed', 'goal: decide, with a policy', 'time: actions in sequence'], '<i>What should I do next?</i>'))
put(None, 'c03-s02-guide', f'''<section class="unit" data-id="c03-s02-guide" data-title="Which kind fits?">
  <h3 class="sub">Which kind of learning fits my problem?</h3>
  <figure class="f">
    @@triangle@@
    <figcaption><b>Figure.</b> The three kinds of learning, told apart by their feedback and their goal. Self-supervised learning sits between supervised and unsupervised.</figcaption>
  </figure>
  <p class="f">Start from the problem and its feedback, not from an algorithm you like.</p>
  <ul class="notes-only">
    <li><b>Supervised</b> (<i>What is the output for this new input?</i>): you have inputs with correct outputs; the feedback is the right answer; the goal is to predict a value or a class; time does not matter.</li>
    <li><b>Unsupervised</b> (<i>What structure is in these data?</i>): you have inputs only; there is no feedback; the goal is to discover structure; time does not matter.</li>
    <li><b>Reinforcement</b> (<i>What should I do next?</i>): you have a system to act on; the feedback is rewards, often delayed; the goal is to decide, with a policy; actions come in sequence.</li>
  </ul>
  <p class="notes-only">The three corners summarize the section. They differ in what you have, in the feedback the learner gets, in what it produces (a value or a class, a structure, a policy) and in whether time matters. The full version of each card: a supervised learner has inputs with correct outputs and gets the right answer for every training example; an unsupervised learner has inputs only and gets no feedback; a reinforcement learner has a system it can act on and gets a reward after each action, often delayed. Only reinforcement learning deals with a sequence of decisions in which each action changes what happens next.</p>
  <div class="speaker">Name the three corners, then follow the flowchart on the next slide.</div>
</section>''')

put('c03-s02-guide', 'c03-s02-flow', r'''<section class="unit" data-id="c03-s02-flow" data-title="Which kind? A flowchart">
  <h3 class="sub">Which kind? Ask in this order</h3>
  <figure>
    @@flow@@
    <figcaption><b>Figure.</b> Two questions sort most problems. With labels, the type of output picks regression or classification. Without them, rewards for a sequence of decisions mean reinforcement learning; otherwise the task is unsupervised.</figcaption>
  </figure>
  <p class="notes-only">Four questions settle most cases:</p>
  <ul class="notes-only">
    <li><b>Do I have the correct output for past cases?</b> If yes, the problem is supervised. Then ask whether the output is a number (regression) or a category (classification).</li>
    <li><b>If not, could I get it?</b> A week of labeling often pays off better than a clever unsupervised method. If the labels can be cut out of the data, think of self-supervised learning.</li>
    <li><b>Am I predicting or deciding?</b> If the system's own actions change what happens next, and success shows only over a sequence of actions, the problem is reinforcement learning.</li>
    <li><b>Do I only want to understand the data?</b> Grouping, summarizing and spotting oddities are unsupervised.</li>
  </ul>
  <div class="speaker">Run two examples through the chart: a fault detector with repair logs (labels, a class: classification), and a heating controller tuned by the energy bill (rewards over time: reinforcement learning).</div>
</section>''')

put('c03-s02-flow', 'c03-s02-hybrid', r'''<section class="unit" data-id="c03-s02-hybrid" data-title="Real systems combine them">
  <h3 class="sub">Real systems combine them</h3>
  <p class="f slides-only">One online store, three kinds of learning, one after the other.</p>
  <figure class="f">
    @@hybrid@@
    <figcaption><b>Figure.</b> Cluster the customers (the segments of the clustering slide), predict what each will buy (a supervised model), and learn which offer to show from the clicks (a bandit; the bar heights reuse the four payout rates of the Python cell at the end of this section).</figcaption>
  </figure>
  <p class="notes-only">Real systems often combine the three. An online store may cluster its customers (unsupervised), predict for each cluster what a customer will buy (supervised), and tune which offer to show by observing which ones get clicks (reinforcement). The kind of learning is a property of each subproblem, not of the product.</p>
  <div class="speaker">Ask for another product that uses at least two kinds. A music service is a good one: group listeners, predict ratings, and choose what to play next.</div>
</section>''')

put(None, 'c03-s02-sort', '''<section class="unit" data-id="c03-s02-sort" data-title="Game: sort the tasks">
  <h3 class="sub">Game: sort the tasks</h3>
  <div class="bench" data-widget="c3sort" data-title="Simulation · Which kind of learning?"></div>
  <p class="notes-only">Fourteen short tasks. For each, decide which kind of learning fits. The feedback after each card gives the reason in one line. If you miss one, the usual cause is looking at the application area ("it is about robots, so it must be reinforcement learning") instead of at the feedback the learner gets.</p>
  <div class="speaker">Play as a class: read the card aloud, take a show of hands, then click the majority answer.</div>
</section>''')

U.save(); print('ok')
