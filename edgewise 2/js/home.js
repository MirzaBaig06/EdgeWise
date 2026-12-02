/* Home page: sensor fault demo and model explorer */
(() => {
  const $ = id => document.getElementById(id);
  const N = 126, base = Array.from({ length: N }, (_, i) => { const x = i * 8; return 48 + 22 * Math.sin(x / 55) + 8 * Math.sin(x / 23); });
  // fixed pseudo-random numbers so the picture is stable while the slider moves
  const rand = i => { const v = Math.sin(i * 127.1 + 11.7) * 43758.5453; return v - Math.floor(v); };
  const TEXT = {
    clean: 'A healthy sensor. Most models do well on data like this.',
    noise: 'Noise: readings jump around, for example from electrical interference or a cheap sensor.',
    missing: 'Missing readings: gaps appear when a connection drops or a battery is weak. The site fills each gap with a typical value.',
    frozen: 'Frozen sensor: the same value repeats. It looks normal at a glance, so it can mislead a model.'
  };
  let mode = 'clean';
  function draw() {
    const s = $('strength').value / 100;
    let path = '', pen = false;
    base.forEach((y, i) => {
      let v = y;
      if (mode === 'noise') v = Math.max(4, Math.min(92, y + (rand(i) - 0.5) * 70 * s));
      if (mode === 'missing' && rand(Math.floor(i / 3)) < s * 0.8) { pen = false; return; }
      if (mode === 'frozen' && i > N * (1 - s)) v = base[Math.floor(N * (1 - s))];
      path += (pen ? 'L' : 'M') + (i * 8) + ',' + v.toFixed(1); pen = true;
    });
    $('signal').setAttribute('d', path);
    $('signal').setAttribute('stroke', mode === 'clean' ? 'var(--signal)' : 'var(--fault)');
    $('signalText').textContent = TEXT[mode];
    $('strength').disabled = mode === 'clean';
    document.querySelectorAll('[data-fault]').forEach(b => b.setAttribute('aria-pressed', b.dataset.fault === mode));
  }
  document.querySelectorAll('[data-fault]').forEach(b => b.onclick = () => { mode = b.dataset.fault; draw(); });
  $('strength').oninput = draw;

  const MODELS = [
    ['Linear regression', 'Predicts numbers', 'Fits a straight-line relationship between the inputs and a number.', 'Very small and easy to explain.', 'Misses curved patterns.'],
    ['Logistic regression', 'Predicts categories', 'Weighs each input and turns the total into a share for each class.', 'Small, fast and a good first choice.', 'Struggles when classes are not separated by a straight boundary.'],
    ['k-Nearest neighbours', 'Both', 'Looks up the most similar past rows and lets them vote or averages them.', 'Simple idea with no real training step.', 'Must store the training data, so it grows with the dataset.'],
    ['Naive Bayes', 'Predicts categories', 'Uses probability, treating each input as independent.', 'Very small and fast.', 'Inputs are often related, which breaks its assumption.'],
    ['Linear SVM', 'Predicts categories', 'Finds a boundary that leaves a wide margin between classes.', 'Small once trained.', 'This version only draws straight boundaries.'],
    ['Decision tree', 'Both', 'Asks a series of yes or no questions about the inputs.', 'Easy to read and explain.', 'Can change a lot when the data changes slightly.'],
    ['Random forest', 'Both', 'Combines the answers of many different decision trees.', 'Often accurate and steady.', 'Larger than a single tree.'],
    ['AdaBoost', 'Predicts categories', 'Adds small trees one at a time, each focusing on earlier mistakes.', 'Strong results from simple parts.', 'Can be affected by wrongly labelled rows.'],
    ['Neural network', 'Both', 'Passes inputs through a layer of connected units that learn patterns.', 'Can learn curved patterns.', 'Hard to explain.']
  ];
  $('modelTabs').innerHTML = MODELS.map((m, i) => `<button data-model="${i}">${m[0]}</button>`).join('');
  function pick(i) {
    const [name, use, how, good, weak] = MODELS[i];
    $('modelInfo').innerHTML = `<h3>${name}</h3><p class="mut">${use === 'Both' ? 'Predicts numbers or categories' : use}</p><p>${how}</p><p><b>Strength:</b> ${good}</p><p><b>Weakness:</b> ${weak}</p>`;
    document.querySelectorAll('[data-model]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.model === i));
  }
  document.querySelectorAll('[data-model]').forEach(b => b.onclick = () => pick(+b.dataset.model));
  draw(); pick(5);
})();
