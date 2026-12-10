/* Logo tiles for tools and companies.
   Markup (in a section file):
     <div class="logo-grid" data-widget="logos">
       <a href="https://pytorch.org/" data-logo="pytorch"><b>PyTorch</b><span>Deep-learning framework</span></a>
     </div>
   Each element with data-logo inside the widget gets a tile (brand-colored icon on a light tile,
   or on a dark tile when the brand color is too light to read on white). Logo shapes come from
   js/logo-data.js (Simple Icons, CC0). A tool missing there uses its official logo, saved in img/logos/
   and listed in IMG below and in img/CREDITS.md (instructor, Nov 2026); a lettered badge is the last resort.
   Links open in a new tab. */
(function () {
  'use strict';
  const W = (window.Widgets = window.Widgets || {});
  const NS = 'http://www.w3.org/2000/svg';
  // official logos (key: data-logo value; value: file in img/logos/)
  const IMG = {
    adobefirefly: 'adobefirefly.png', blackforestlabs: 'blackforestlabs.svg', comfyui: 'comfyui.svg', midjourney: 'midjourney.png',
    runway: 'runway.png', stabilityai: 'stabilityai.png',
    a2a: 'a2a.svg', agentskills: 'agentskills.svg',
    aistudio: 'aistudio.png', anaconda: 'anaconda.png', anythingllm: 'anythingllm.png', anthropic: 'anthropic.png', antigravity: 'antigravity.svg',
    arena: 'arena.svg', artificialanalysis: 'artificialanalysis.svg', arxiv: 'arxiv.png', autogen: 'autogen.png',
    bbycroft: 'bbycroft.png', catboost: 'catboost.png', 'transformer-explainer': 'transformer-explainer.png',
    aws: 'aws.png', azure: 'azure.svg', chatgpt: 'chatgpt.svg', chroma: 'chroma.png', claude: 'claude.svg',
    claudecode: 'claude.svg', codex: 'codex.svg', copilotms: 'copilotms.png', cursor: 'cursor.svg', deepeval: 'deepeval.svg',
    dify: 'dify.svg', dlai: 'dlai.png', dspy: 'dspy.png', elasticsearch: 'elasticsearch.png', elevenlabs: 'elevenlabs.svg',
    epochai: 'epochai.svg', faiss: 'faiss.png', github: 'github.svg',
    git: 'git.svg', githubcopilot: 'githubcopilot.svg', google: 'google.png', googlecloud: 'googlecloud.png', googlecolab: 'googlecolab.png',
    googlegemini: 'googlegemini.png', grok: 'grok.svg', gymnasium: 'gymnasium.svg', huggingface: 'huggingface.svg', jax: 'jax.png',
    jules: 'jules.svg', jupyter: 'jupyter.svg', langchain: 'langchain.png', langflow: 'langflow.png', langgraph: 'langgraph.png',
    lightgbm: 'lightgbm.png', livebench: 'livebench.png', llamaindex: 'llamaindex.svg', llava: 'llava.png', lmstudio: 'lmstudio.png', matplotlib: 'matplotlib.png',
    meta: 'meta.png', metagpt: 'metagpt.png', milvus: 'milvus.svg', mistralai: 'mistralai.png',
    modelcontextprotocol: 'modelcontextprotocol.svg', msagentframework: 'msagentframework.svg', mujoco: 'mujoco.png',
    numpy: 'numpy.svg', ollama: 'ollama.png', openai: 'openai.svg', opencv: 'opencv.svg', openrouter: 'openrouter.png', openwebui: 'openwebui.png',
    pandas: 'pandas.svg', perplexity: 'perplexity.svg', pettingzoo: 'pettingzoo.svg', pinecone: 'pinecone.svg',
    python: 'python.png', pytorch: 'pytorch.webp', qdrant: 'qdrant.png', qwen: 'qwen.png', ragas: 'ragas.png', replit: 'replit.png',
    scaleai: 'scaleai.svg', scikitlearn: 'scikitlearn.png', scipy: 'scipy.svg', stablebaselines3: 'stablebaselines3.png',
    swebench: 'swebench.png', tensorboard: 'tensorflow.png', tensorflow: 'tensorflow.png', trulens: 'trulens.png',
    v0: 'v0.svg', vllm: 'vllm.svg', vscode: 'vscode.png', weaviate: 'weaviate.png',
    windsurf: 'windsurf.svg', xgboost: 'xgboost.png', 'yt-3blue1brown': 'yt-3blue1brown.jpg', 'yt-alammar': 'yt-alammar.jpg', 'yt-karpathy': 'yt-karpathy.jpg', 'yt-promptengineering': 'yt-promptengineering.jpg',
    'yt-sentdex': 'yt-sentdex.jpg', 'yt-stanford': 'yt-stanford.jpg', 'yt-welchlabs': 'yt-welchlabs.jpg',
    'yt-serrano': 'yt-serrano.jpg', 'yt-statquest': 'yt-statquest.jpg', zapier: 'zapier.png',
    captum: 'captum.svg', choosealicense: 'choosealicense.png', cvat: 'cvat.png', darts: 'darts.png', interpretml: 'interpretml.png',
    labelstudio: 'labelstudio.svg', lightly: 'lightly.png', litert: 'litert.png', mapie: 'mapie.png', onnxruntime: 'onnxruntime.svg',
    opacus: 'opacus.svg', opendp: 'opendp.png', prophet: 'prophet.svg', shap: 'shap.svg', sktime: 'sktime.png', statsmodels: 'statsmodels.svg',
    // projects without a mark of their own use their maker's logo
    segmentanything: 'meta.png', timm: 'huggingface.svg',
    // Texas A&M services use the university's own mark (img/tamu-box.png)
    tamu: '../tamu-box.png'
  };
  function lum(hex) {
    const v = [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).map(c => (c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)));
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
  }
  function tile(key) {
    const L = (window.LOGO_DATA || {})[key];
    const t = document.createElement('span');
    t.className = 'lt';
    t.setAttribute('aria-hidden', 'true');
    if (IMG[key]) {
      const im = document.createElement('img');
      im.src = 'img/logos/' + IMG[key]; im.alt = ''; im.width = 24; im.height = 24; im.decoding = 'async';
      t.classList.add('img'); if (L) t.title = L.t;
      t.appendChild(im);
      return t;
    }
    if (!L) { t.textContent = '?'; return t; }
    t.title = L.t;
    if (L.d) {
      if ((1.05) / (lum(L.c) + 0.05) < 1.9) t.classList.add('dark');
      const s = document.createElementNS(NS, 'svg');
      s.setAttribute('viewBox', '0 0 24 24');
      const p = document.createElementNS(NS, 'path');
      p.setAttribute('d', L.d);
      p.setAttribute('fill', '#' + L.c);
      s.appendChild(p);
      t.appendChild(s);
    } else {
      const m = document.createElement('span');
      m.className = 'mono';
      m.textContent = L.m;
      m.style.background = '#' + L.c;
      t.appendChild(m);
    }
    return t;
  }
  W.logos = function (el) {
    el.querySelectorAll('[data-logo]').forEach(a => {
      if (a.querySelector(':scope > .lt')) return;
      a.prepend(tile(a.dataset.logo));
      if (a.tagName === 'A') { a.target = '_blank'; a.rel = 'noopener'; }
    });
    return { redraw() {} };
  };
  window.Logos = { tile };
})();
