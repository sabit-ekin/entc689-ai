"""Section 3.4 in the Chapter 1 layout: each teaching slide is a heading, at most one line and one big visual;
the explanation stays in notes-only paragraphs. Figures come from fig34.json (run fig34.py first).
Idempotent: every unit it touches is written in full (new units are replaced if present, else inserted).
    cd site && python3 ../tools/figures/layout34.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import Units, IC, ic, card
IC.update({'home': '<path d="M3 11l9-7 9 7"/><path d="M5 9.5V20h14V9.5"/><path d="M10 20v-6h4v6"/>'})
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig34.json')))
U = Units('lectures/ch03/04-data.html')

def put(uid, html, after):
    """Replace unit uid if it exists, else insert it after unit `after`."""
    if U.has(uid): U.replace(uid, html)
    else: U.after(after, html)

def fig(name, caption, f=True):
    return f'  <figure{" class=" + chr(34) + "f" + chr(34) if f else ""}>\n    {F[name]}\n    <figcaption><b>Figure.</b> {caption}</figcaption>\n  </figure>\n'

# ---- meta: two symbols for the dataset notation ----
import re
U.s = re.sub(r'\n    "[DY]set": "[^\n]*",(?=\n)', '', U.s)       # drop old copies, then insert the current text
if True:
    U.s = U.s.replace('''    "xij": "xᵢⱼ: the value of feature j for example i.",''',
                      '''    "xij": "xᵢⱼ: the value of feature j for example i.",
    "Dset": "D (script D): the dataset, the set of the n pairs (xᵢ, yᵢ).",
    "Yset": "Y (script Y): the set of possible labels, such as {0, 1} for a yes/no label or the real numbers for a price.",''', 1)
    assert '"Dset"' in U.s

# ---- why data come first (new) ----
put('c03-s04-why', '''<section class="unit" data-id="c03-s04-why" data-title="Why data come first">
  <h3 class="sub">Why data come first</h3>
  <div class="ccards">''' + card('p-gold', 'dbx', 'The data set the ceiling', 'No model finds a pattern the data do not contain.')
    + card('p-rose', 'warn', 'Failures often start here', 'Wrong labels, leaked answers, samples unlike real use.')
    + card('p-teal', 'eye', 'Know the data first', 'What each column means, and how it was collected.') + '''</div>
  <p class="f">This section: turn data into numbers, prepare them, and hold some back.</p>
  <p class="notes-only">A model can only be as good as the data it learns from. Section 3.1 showed a clear case: a learner given labels from a biased labeler copied that labeler's rule exactly. The same holds for a dataset that misses the situations the model will meet in use, or one that lets the answer slip into the inputs. None of these problems produces an error message. They produce a model that looks good in testing and disappoints in use.</p>
  <p class="notes-only">That is why understanding the data comes before choosing a model. You need to know what each column measures, which values are possible, how the rows were collected, and which of them the model will actually have when it is used. The rest of this section turns that understanding into three habits: write the data as arrays of numbers, prepare those numbers carefully, and keep part of the data aside so that the result can be checked honestly.</p>
  <div class="speaker">Ask for a project they know that failed. Was the cause the model or the data? When was it found?</div>
</section>''', 'c03-s04-glance')

# ---- features and labels: the pump table ----
U.replace('c03-s04-table', '''<section class="unit" data-id="c03-s04-table" data-title="Features and labels">
  <h3 class="sub">Features and labels</h3>
''' + fig('table', 'Six pumps of a plant. Pump 3 is one example.') + '''  <p class="f">Each row is an <dfn>example</dfn>. The columns the model sees are <dfn>features</dfn>. The orange column, which the model must predict, is the <dfn>label</dfn>.</p>
  <p class="notes-only">Which column is the label is a decision, not a property of the table. If the plant wanted to estimate vibration from temperature and type, vibration would be the label and the failure column could not be used at all, because it is not known at the time of prediction. A column is a legitimate feature only if its value is available at the moment the model is asked for a prediction. That test sounds trivial, and failing it is one of the most common errors in practice (see data leakage below).</p>
  <p class="notes-only">Features come in two kinds that need different treatment. Temperature and vibration are numeric: the values can be ordered and subtracted. Pump type is categorical: the values are names, and "gear minus piston" means nothing.</p>
  <div class="speaker">Ask which of these would be legitimate extra features: pump age (yes), date of the repair (no: only known after the failure), operator's name (available, but ask what the model would learn from it).</div>
</section>''')

# ---- features and labels in four tasks (new) ----
lab = lambda feat, y: f'<i>Features:</i> {feat}<br><i>Label:</i> {y}'
put('c03-s04-examples', '''<section class="unit" data-id="c03-s04-examples" data-title="Features and labels in practice">
  <h3 class="sub">Features and labels in practice</h3>
  <div class="ccards">''' + card('p-blue', 'mail', 'Spam detection', lab('word counts', 'spam or not spam'))
    + card('p-green', 'home', 'Price prediction', lab('size, location', 'the price'))
    + card('p-purple', 'image', 'Image classification', lab('pixel values', 'the object class'))
    + card('p-slate', 'gear', 'Pump maintenance', lab('temperature, vibration, type', 'failed within 30 days')) + '''</div>
  <p class="f">A category as the label makes classification; a number makes regression.</p>
  <p class="notes-only">The same split into inputs and one output appears in every supervised task. In spam detection the features are counts of words or links in a message and the label is spam or not spam. In price prediction they are properties of a house, such as its floor area and its location, and the label is the sale price. In image classification the features are the pixel values and the label names the object in the picture. The kind of label decides the kind of task (section 3.2): a label from a fixed list of categories makes a classification problem, a label that is a number makes a regression problem.</p>
  <p class="notes-only">The features differ a lot in how directly a model can use them. Counts and sizes are already numbers. A location or a pump type must first be encoded, and the pixels of an image must be arranged into a vector. The next units show how.</p>
  <div class="speaker">Ask for one more card from their own field: what are the features, what is the label, and is it classification or regression?</div>
</section>''', 'c03-s04-table')

# ---- the design matrix ----
U.replace('c03-s04-matrix', r'''<section class="unit" data-id="c03-s04-matrix" data-title="The design matrix">
  <h3 class="sub">The design matrix X and the target y</h3>
  <p class="f slides-only">Rows are examples, columns are features: <code>X.shape == (n, d)</code> and <code>y.shape == (n,)</code>.</p>
''' + fig('matrix', 'The six pumps as numbers. Temperature and vibration, then three one-hot columns for the type (the encoding comes a few units later), and the label as 1 for failed, 0 for not. Row 3 of \\(X\\) and entry 3 of \\(y\\) belong together.') + r'''  <div class="eq notes-only">$$ \class{sym-X}{X} = \begin{bmatrix} x_{11} & x_{12} & \cdots & x_{1d} \\ x_{21} & x_{22} & \cdots & x_{2d} \\ \vdots & & & \vdots \\ x_{n1} & x_{n2} & \cdots & x_{nd} \end{bmatrix} \in \mathbb{R}^{\class{sym-n}{n} \times \class{sym-d}{d}}, \qquad \class{sym-yv}{y} = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{bmatrix} \in \mathbb{R}^{n} $$</div>
  <ul class="notes-only">
    <li>Row \(i\) of \(X\) is the feature vector \(\class{sym-xi}{x_i}\) of example \(i\). Entry \(\class{sym-xij}{x_{ij}}\) is its feature \(j\).</li>
    <li>\(n\) examples, \(d\) features. In NumPy: <code>X.shape == (n, d)</code> and <code>y.shape == (n,)</code>.</li>
    <li>Row \(i\) of \(X\) and entry \(i\) of \(y\) belong together. Shuffle one, shuffle the other the same way.</li>
  </ul>
  <p class="notes-only">Written as a set, the same data are \(\class{sym-Dset}{\mathcal{D}} = \{(x_i, y_i)\}_{i=1}^{n}\), with each \(x_i \in \mathbb{R}^d\) and each label \(y_i\) in a set \(\class{sym-Yset}{\mathcal{Y}}\) of possible labels: \(\{0, 1\}\) for the pumps, the real numbers for a price.</p>
  <p class="notes-only">The <dfn>design matrix</dfn> is the form in which every method in this course receives its data, whether the method is a straight line or a neural network. For the pump table, after the type column is turned into three numeric columns (next units), \(n = 6\) and \(d = 5\). For a classification task the entries of \(y\) are class numbers such as 0 and 1. For regression they are real numbers.</p>
  <p class="notes-only">Checking shapes is the cheapest debugging tool in machine learning. A surprising number of bugs are a matrix that is \(d \times n\) instead of \(n \times d\), a \(y\) of shape \((n, 1)\) where \((n,)\) was expected, or an \(X\) and a \(y\) that were filtered or shuffled separately, so that row \(i\) no longer matches label \(i\). The last one produces no error message, only a model that learns nothing. Section 2.1 reviews vectors and matrices.</p>
  <div class="speaker">Point at one row and one column of the figure. Rows are examples: say it three times.</div>
</section>''')

# ---- structured and unstructured data ----
U.replace('c03-s04-kinds', r'''<section class="unit" data-id="c03-s04-kinds" data-title="Structured and unstructured data">
  <h3 class="sub">Structured and unstructured data</h3>
''' + fig('kinds', 'Structured data come as tables with fixed columns; unstructured data must first be turned into vectors.') + r'''  <p class="f">Either way, the model receives a vector of numbers per example: \(x_i = \varphi(\text{raw object}_i) \in \mathbb{R}^d\).</p>
  <div class="tw notes-only"><table class="tbl">
    <tr><th></th><th>Structured</th><th>Unstructured</th></tr>
    <tr><td><b>Looks like</b></td><td>a table with named columns</td><td>images, text, audio, video</td></tr>
    <tr><td><b>One example</b></td><td>a row of \(d\) values</td><td>a grid of pixels, a sequence of words</td></tr>
    <tr><td><b>To get a row of \(X\)</b></td><td>encode and scale the columns</td><td>apply a feature map \(\class{sym-phi}{\varphi}\): flatten, summarize, or let a network learn it</td></tr>
  </table></div>
  <p class="notes-only"><dfn>Structured data</dfn> are what a database or a spreadsheet holds. The columns have fixed meanings, and turning a row into a feature vector takes only encoding and scaling. <dfn>Unstructured data</dfn> have no columns. A gray-scale image of 28 by 28 pixels is a grid of 784 brightness values, and the simplest feature map lists them in one long vector of length 784, which is what the first neural networks of Chapter 6 take as input. A sentence is a sequence of words of varying length. It is first cut into tokens, and each token is replaced by a vector (Chapter 10).</p>
  <div class="speaker">Ask which kind their own project data are. Many will have both: a table of measurements plus free-text notes or photos.</div>
</section>''')

# ---- raw data to numbers (new) ----
put('c03-s04-raw', '''<section class="unit" data-id="c03-s04-raw" data-title="From raw data to numbers">
  <h3 class="sub">From raw data to numbers</h3>
  <p class="f slides-only">An image is already a grid of numbers; a sentence becomes a sequence of token ids.</p>
''' + fig('raw', 'A 7 × 7 image read row by row is a vector of 49 numbers. A sentence becomes token ids from a (toy) vocabulary.') + '''  <p class="notes-only">The figure shows the first step for the two most common kinds of unstructured data. An image is numbers from the start: each pixel stores one value, here the amount of ink from 0 to 255. Reading the grid row by row gives a vector, and a 7 by 7 image becomes a point in \\(\\mathbb{R}^{49}\\). A color image stores three such grids, one each for red, green and blue, so it is an array with three axes, height × width × 3. Deep learning libraries call such arrays, with any number of axes, tensors.</p>
  <p class="notes-only">Text is different: a sentence is a sequence of words, and its length changes from one sentence to the next. It is cut into tokens, and each token is looked up in a vocabulary and replaced by its number. The figure uses a toy vocabulary of 11 words numbered in alphabetical order; real systems use much larger vocabularies, often of word pieces rather than whole words (Chapter 10). The ids are names, not quantities: token 7 is not "more" than token 5. That is the problem of the next unit, and the answer for words is to replace each id by a learned vector.</p>
  <p class="notes-only">For unstructured data the feature map carries most of the difficulty. Single pixels mean almost nothing, and useful features (edges, shapes, objects) are combinations of many of them. Classic systems used hand-designed feature maps. Deep learning learns the feature map together with the model, which is why it dominates on images, audio and text, while methods that work directly on columns remain strong on tables.</p>
  <div class="speaker">Ask: two sentences of different length give sequences of different length. How could a model with a fixed number of inputs take both? (Padding, or a model that reads a sequence, such as the transformers of Chapter 10.)</div>
</section>''', 'c03-s04-kinds')

# ---- one-hot encoding ----
U.replace('c03-s04-onehot', '''<section class="unit" data-id="c03-s04-onehot" data-title="Encoding categories">
  <h3 class="sub">Encoding categorical features</h3>
''' + fig('onehot', 'Codes 1, 2, 3 invent an order and unequal gaps; one-hot columns keep every pair of types \\(\\sqrt{2} \\approx 1.41\\) apart.') + '''  <p class="f"><dfn>One-hot encoding</dfn>: one 0/1 column per category, with a single 1 in each row.</p>
  <p class="notes-only">Do not number the categories 1, 2, 3. That would tell the model that piston is "more" than gear and that gear lies halfway between the other two.</p>
  <p class="notes-only">A model does arithmetic on its inputs. If pump types are coded as centrifugal = 1, gear = 2, piston = 3, a linear model must treat the step from centrifugal to gear exactly like the step from gear to piston, and a distance-based model considers centrifugal and piston twice as far apart as centrifugal and gear. None of that is true of the pumps. With one-hot columns every pair of categories is equally far apart, and the model can give each category its own effect.</p>
  <p class="notes-only">Two practical remarks. Categories that do have an order (low, medium, high) can reasonably be coded 0, 1, 2. And a feature with thousands of categories, such as a zip code or a product number, would produce thousands of mostly empty columns. Such features are grouped into fewer categories first, or represented by learned vectors called embeddings, which Chapter 10 introduces for words.</p>
  <div class="speaker">Ask how to encode: day of the week (one-hot, 7 columns), shirt size S/M/L (ordered, numbers are fine), country (one-hot, or group the rare ones).</div>
</section>''')

# ---- standardization: definition and worked example ----
U.replace('c03-s04-scale', r'''<section class="unit" data-id="c03-s04-scale" data-title="Scaling numeric features">
  <h3 class="sub">Scaling numeric features</h3>
  <div class="box def f"><b>Definition · Standardization</b>
    <p>Replace each value of feature \(j\) by its distance from the training mean, in units of the training standard deviation:</p>
    <div class="eq">$$ \class{sym-z}{z_{ij}} = \frac{x_{ij} - \class{sym-mu}{\mu_j}}{\class{sym-sigma}{\sigma_j}} $$</div>
  </div>
  <div class="example f" data-title="Standardizing temperatures">
    <div class="ex-prob"><p>Training temperatures are 60, 70, 80 and 90. Standardize them, and a new reading of 100.</p></div>
    <div class="ex-sol">
      <p>Mean and standard deviation of the training values: \(\mu = 75\), \(\sigma = 11.18\).</p>
      <p class="ex-ans">The four become \(-1.34,\ -0.45,\ 0.45,\ 1.34\); the new reading of 100 becomes \(2.24\).</p>
    </div>
  </div>
  <p class="notes-only">After <dfn>standardization</dfn> every feature has mean 0 and standard deviation 1 on the training set, so no feature dominates only because of its units. The next two units show what this does to the numbers, and why it matters.</p>
  <div class="speaker">Work the example on the board before revealing it: mean 75, standard deviation 11.18 (divide by n, not n - 1, as NumPy does by default).</div>
</section>''')

# ---- before and after scaling (new) ----
put('c03-s04-scaled', '''<section class="unit" data-id="c03-s04-scaled" data-title="Before and after scaling">
  <h3 class="sub">Before and after scaling</h3>
  <p class="f slides-only">Scaling changes the numbers on the ruler, not the points: order and spacing stay.</p>
''' + fig('scaled', 'The example on three rulers. Every ruler is set by the training values only; the new reading may land outside their range.') + '''  <p class="notes-only">The other common choice is min-max scaling, \\((x - \\min)/(\\max - \\min)\\), which maps the training values to the interval from 0 to 1 (the four temperatures become 0, 0.33, 0.67, 1). It is simple, and sensitive to a single extreme value. Whichever you use, \\(\\mu\\) and \\(\\sigma\\) (or min and max) are computed from the training set and then applied unchanged to validation data, test data and every future input. The reading of 100 above was scaled with the training mean of 75, not with a mean that includes it.</p>
  <p class="notes-only">Both rescalings are straight-line maps, so they keep the order of the values and the proportions of the gaps between them: on every ruler the gap from 60 to 70 is one third of the gap from 60 to 90. Only the unit of measurement changes, so no information is lost. What changes is how a feature compares with the other features, and that is the subject of the next unit.</p>
  <div class="speaker">Ask why the new reading may land outside 0 to 1 and whether that is a problem (no: it is simply hotter than any training pump).</div>
</section>''', 'c03-s04-scale')

# ---- why scale matters (new) ----
put('c03-s04-units', '''<section class="unit" data-id="c03-s04-units" data-title="Why scale matters">
  <h3 class="sub">Why scale matters</h3>
  <p class="f slides-only">Two pumps differ by 10 °C and by 0.5 mm/s. Which difference does a distance notice?</p>
''' + fig('units', 'In raw units vibration is invisible. Divided by the standard deviations (8 °C and 1 mm/s), both features count.') + '''  <p class="notes-only">Why does scale matter? Take two pumps that differ by 10 °C and by 0.5 mm/s. In raw units their distance is \\(\\sqrt{10^2 + 0.5^2} = 10.01\\): the vibration difference is invisible, although for a pump 0.5 mm/s may matter more than 10 degrees. If the features have standard deviations 8 and 1, the standardized differences are 1.25 and 0.5 and the distance is 1.35, with both features contributing. Any method based on distances (nearest neighbors in section 4.7, clustering in Chapter 5) behaves this way. Gradient descent is affected too: features on very different scales produce the long narrow valleys of section 4.2, which force a small learning rate.</p>
  <div class="speaker">Do the distance example on the board: 10 degrees and 0.5 mm/s. Then ask what happens if temperature is switched to Kelvin (nothing) or to millikelvin (everything, for raw distances).</div>
</section>''', 'c03-s04-scaled')

# ---- missing values ----
U.replace('c03-s04-missing', '''<section class="unit" data-id="c03-s04-missing" data-title="Missing values">
  <h3 class="sub">Missing values</h3>
  <p class="f">Real tables have holes: a sensor dropped out, a field was left empty. Three standard responses:</p>
''' + fig('missing', 'Five vibration readings with one hole. Drop the row, fill in the median of the four observed values (3.0), or fill in and add a 0/1 column that records where the hole was.') + '''  <ul class="notes-only">
    <li><b>Drop</b> the rows (or the column). Simple, and safe only if few values are missing and they are missing at random.</li>
    <li><b>Fill in</b> a substitute, such as the median of the training values of that feature. This is called <dfn>imputation</dfn>.</li>
    <li><b>Flag</b> it: add a 0/1 feature "was missing". Sometimes the hole is itself informative.</li>
  </ul>
  <p class="notes-only">Example: vibration readings 3.1, missing, 2.7, 3.4, 2.9. The median of the four observed values is 3.0, so the hole becomes 3.0. The median is preferred to the mean because one wild reading cannot drag it away.</p>
  <p class="notes-only">Before choosing, ask why the value is missing. If a vibration sensor tends to drop out when the pump shakes violently, the missing readings are not a random sample, dropping those rows removes exactly the interesting cases, and the "was missing" flag may be the best predictor in the table. And watch for missing values in disguise: a temperature of 0 or -999 is often a code for "no reading", and a model will happily treat it as a very cold pump. As with scaling, the fill-in value is computed from the training set only.</p>
  <div class="speaker">Ask for reasons a value could be missing in their own data, and whether "missing" tells you something in each case.</div>
</section>''')

# ---- the split ----
U.replace('c03-s04-split', '''<section class="unit" data-id="c03-s04-split" data-title="Train, validation, test">
  <h3 class="sub">Splitting: train, validation, test</h3>
''' + fig('split', 'The default split of the simulation below: 120 examples cut 60/20/20. Training usually gets 60 to 80% of the data, validation and test 10 to 20% each.', f=False) + '''  <p class="f">A model must be judged on examples it did not learn from. So some data are held back, and they are held back twice.</p>
  <p class="notes-only">The <dfn>training set</dfn> is what the learning algorithm sees. The error on it says little about future performance, since the parameters were chosen to make that error small (section 3.1 showed a curve with zero error on its own points and a large error on new ones).</p>
  <p class="notes-only">The <dfn>test set</dfn> stands in for the future. It is put aside before anything else is done and is used once, when the work is finished, to report how good the final model is. For that number to be honest, nothing about the test set may have influenced any decision.</p>
  <p class="notes-only">That is the reason for the third part. Building a model involves many decisions that are not made by the learning algorithm: which features to use, which kind of model, how flexible to make it. Each is settled by trying the alternatives and comparing their scores. If those comparisons used the test set, the test set would have shaped the model, and its score would no longer be a fair estimate. The comparisons are made on the <dfn>validation set</dfn> instead. Section 3.5 shows this at work, and section 4.5 covers cross-validation, which reuses the data more efficiently when there are few.</p>
  <p class="notes-only">How large should the parts be? A larger training set gives a better model. Larger validation and test sets give more reliable estimates: a test set of 20 examples can only produce scores in steps of 5 points. With a few thousand examples, a 60/20/20 or 70/15/15 split is common. With millions, 1% for testing is already tens of thousands of examples and is plenty.</p>
  <div class="speaker">Analogy that works: homework (training), practice exam (validation), final exam (test). Practising on the final exam ruins it as a measurement.</div>
</section>''')

# ---- data leakage: definition and symptom ----
U.replace('c03-s04-leak', '''<section class="unit" data-id="c03-s04-leak" data-title="Data leakage">
  <h3 class="sub">Data leakage</h3>
  <div class="box def f"><b>Definition · Data leakage</b><p><dfn>Data leakage</dfn> happens when information that will not be available at prediction time, usually from the test set or from the future, reaches the model during training. The test score then looks better than the model is.</p></div>
  <p class="f">The symptom: a test score too good to be true, often almost as good as the training score.</p>
  <p class="notes-only">A flexible model is fitted closely to its training data, so it usually scores better there than on data it has not seen. When its test score is about as good as its training score, or better than anything comparable you know of, look for a leak before celebrating. (A simple model fitted to plenty of data can legitimately score the same on both; the warning applies when the agreement is a surprise.) The next units name four ways a leak happens and show two of them with numbers.</p>
  <div class="speaker">For each of the four sources on the next slide, ask how you would notice. Common thread: a result that is better than you had any right to expect.</div>
</section>''')

# ---- four sources of leakage (new) ----
put('c03-s04-sources', '''<section class="unit" data-id="c03-s04-sources" data-title="Four sources of leakage">
  <h3 class="sub">Four sources of leakage</h3>
  <div class="ccards">''' + card('p-orange', 'filter', 'Preprocessing before splitting', 'Scaling, filling in or selecting features using all rows.')
    + card('p-rose', 'tag', 'A feature that encodes the answer', 'A repair code in a model that predicts failure.')
    + card('p-purple', 'copy', 'Duplicates across the split', 'The same record, or the same machine or patient, on both sides.')
    + card('p-blue', 'clock', 'Time leakage', 'Shuffling time-ordered data, so the model trains on the future.') + '''</div>
  <p class="notes-only"><b>Preprocessing before splitting.</b> If the mean and standard deviation used for scaling are computed from all rows, the test rows have influenced the training inputs. For plain scaling the damage is usually small: in the pump pipeline of section 3.3, scaling with all rows instead of the training rows leaves the test accuracy at 0.820. The habit matters because the same mistake with a stronger step is severe. Choosing the "most promising" features by looking at all the labels, and only then splitting, can make a model look accurate on data that are pure noise (Hastie, Tibshirani and Friedman give a famous example in their section 7.10.2).</p>
  <p class="notes-only"><b>A feature that encodes the answer.</b> Some columns are filled in only after the outcome is known: a repair code, a discharge note, an account status of "closed". A model given such a column finds it immediately and looks almost perfect. In use the column is empty and the model is worthless. The warning sign is a result that is too good, with one feature doing all the work.</p>
  <p class="notes-only">The other two sources are easiest to see with numbers, in the next two units.</p>
  <div class="speaker">For each of the four, ask how you would notice. Common thread: a result that is better than you had any right to expect.</div>
</section>''', 'c03-s04-leak')

# ---- duplicates: too good to be true (new) ----
put('c03-s04-dups', '''<section class="unit" data-id="c03-s04-dups" data-title="Duplicates: too good to be true">
  <h3 class="sub">Duplicates: a score too good to be true</h3>
  <p class="f slides-only">A nearest-neighbor model, before and after a merge that copied every row.</p>
''' + fig('dups', 'With every row twice, the test score climbs toward the training score; the score on 3,000 new examples does not.') + '''  <p class="notes-only"><b>Duplicates across the split.</b> A test example that also sits in the training set tests memory, not prediction. The code at the end of this section doubles every row of a dataset, as a careless merge would, and a nearest-neighbor model then scores 0.933 on its test set and 0.699 on new data. Near-duplicates do the same harm: ten recordings of one pump, twenty images of one patient. The cure is to split by group, so that all rows of one pump are on the same side.</p>
  <p class="notes-only">The figure is that experiment. The model predicts the label of the closest training point, so it scores 1.000 on its own training rows in both cases. On clean data its test score, 0.693, is close to its score on 3,000 new examples, 0.711: the test set is doing its job. After the duplication 73% of the test rows have an identical twin in the training set, the test score jumps to 0.933, and the score on new data stays at 0.699. The gap between training and test accuracy shrinks from 0.307 to 0.067. That shrinking gap is the symptom of the definition, and the score on new data shows that nothing real improved.</p>
  <div class="speaker">Cover the green bars first and ask which dataset gives the better model. Then reveal: the same model, and the "better" one is an artifact.</div>
</section>''', 'c03-s04-sources')

# ---- data in time (new) ----
put('c03-s04-timesplit', '''<section class="unit" data-id="c03-s04-timesplit" data-title="Shuffled or by time">
  <h3 class="sub">Two ways to split data in time</h3>
''' + fig('timetable', 'The first 8 days of the temperature series in the next figure. A shuffled split mixes past and future; a split by time keeps the test days last.') + '''  <p class="notes-only">The table shows both splits on the first 8 days of the bearing-temperature series used in the next figure. The shuffled split of these 8 days sends days 0 and 6 to the test set. The model is then trained on day 7, which comes after test day 6, and on days 1 to 5, which come after test day 0: it learns from the future of the days it is tested on. Split by time, days 0 to 5 are for training and days 6 and 7 for testing, so every test day lies after the last training day, exactly as tomorrow's reading will when the model is in use.</p>
  <div class="speaker">Ask which split matches how the model will be used. Then ask what the model could learn from day 7 that helps it with day 6.</div>
</section>''', 'c03-s04-dups')

put('c03-s04-time', '''<section class="unit" data-id="c03-s04-time" data-title="Data in time">
  <h3 class="sub">Data in time: split by time</h3>
''' + fig('time', "Sixty days of one pump's bearing temperature (simulated). A shuffled split tests filling gaps; a split by time tests forecasting, the job done in use.") + '''  <p class="notes-only"><b>Time leakage.</b> With data ordered in time, a random split puts next week's examples in the training set and last week's in the test set. The model is then tested on filling gaps in the past, which is far easier than predicting the future. Split by time instead: train on everything up to a date, test on what comes after it.</p>
  <p class="notes-only">The figure makes this concrete with simulated data: 60 days of bearing temperature that rises slowly and follows a weekly cycle. The model is deliberately simple. It predicts the temperature of a test day by drawing a straight line between the nearest training days before and after it, and after the last training day it repeats the last known value. In the shuffled split almost every test day has training days on both sides, and the mean error is 0.51 °C; over 500 different shuffles it averages 0.61 °C, and the worst of them gives 1.14 °C. In the split by time the model has to forecast the last 12 days from the first 48, which is the job it would do in use, and the mean error is 1.49 °C. The shuffled split did not lie about the model's skill at filling gaps; it answered a question nobody asked.</p>
  <div class="speaker">Ask what "the future" means for their data: next week, the next machine, the next patient? The split should copy how the model will be used.</div>
</section>''', 'c03-s04-timesplit')

# ---- the safe order ----
U.replace('c03-s04-safe', '''<section class="unit" data-id="c03-s04-safe" data-title="The safe order">
  <h3 class="sub">The safe order of operations</h3>
''' + fig('safe', 'The safe order. Step 2 is the one to remember: every number used to prepare the data comes from the training rows.', f=False) + '''  <ol class="notes-only">
    <li><b>Split first.</b> Remove duplicates, then set the test set aside. Split by group or by time if the data call for it.</li>
    <li><b>Fit every preprocessing step on the training set only:</b> fill-in values, means, standard deviations, category lists.</li>
    <li><b>Apply</b> those fitted steps unchanged to validation data, test data and future inputs.</li>
    <li><b>Choose</b> with the validation set. <b>Report</b> with the test set, once.</li>
  </ol>
  <p class="notes-only">The scaler's stored mean equals the mean of the training rows, (-0.11, 0.05), and not the mean of all rows, (-0.08, 1.98): the test rows did not take part. The example also shows why scaling is worth the trouble. With one feature blown up by a factor of 50, the unscaled nearest-neighbor model scores 0.707 on the test set. Inside the pipeline, with scaling, the same model scores 0.840.</p>
  <div class="speaker">Six boxes, four habits to memorize. If students remember only one thing from this section, it should be step 2.</div>
</section>''')

U.save(); print('ok')
