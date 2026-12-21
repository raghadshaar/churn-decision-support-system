// Churn DSS form behaviour: locked dependent fields, slider sync, auto TotalCharges, presets
(function () {
  const form = document.getElementById('churn-form');
  if (!form) return;

  const radio = (name) => form.querySelector(`input[name="${name}"]:checked`);
  const setRadio = (name, value) => {
    const el = form.querySelector(`input[name="${name}"][value="${CSS.escape(value)}"]`);
    if (el) el.checked = true;
  };

  // ---- dependent fields (e.g. PhoneService = No  ->  MultipleLines = No phone service)
  function applyLocks() {
    form.querySelectorAll('.field[data-parent]').forEach((field) => {
      const name = field.dataset.field;
      const parent = radio(field.dataset.parent);
      const locked = parent && parent.value === field.dataset.parentValue;
      field.classList.toggle('locked', locked);
      field.querySelectorAll('input').forEach((inp) => {
        inp.disabled = locked && inp.value !== field.dataset.locked;
      });
      const current = radio(name);
      if (locked) setRadio(name, field.dataset.locked);
      else if (!current || current.value === field.dataset.locked) setRadio(name, 'No');
    });
  }

  // ---- sliders <-> number boxes
  form.querySelectorAll('input[type=range][data-sync]').forEach((range) => {
    const box = document.getElementById(range.dataset.sync);
    range.addEventListener('input', () => { box.value = range.value; updateTotal(); });
    box.addEventListener('input', () => { range.value = box.value; updateTotal(); });
  });

  // ---- TotalCharges = tenure * MonthlyCharges while "auto" is on
  const auto = document.getElementById('auto-total');
  const total = document.getElementById('TotalCharges');
  function updateTotal() {
    if (!auto || !auto.checked) return;
    const t = parseFloat(document.getElementById('tenure').value) || 0;
    const m = parseFloat(document.getElementById('MonthlyCharges').value) || 0;
    total.value = (t * m).toFixed(2);
  }
  if (total) total.addEventListener('input', () => { auto.checked = false; });
  if (auto) auto.addEventListener('change', updateTotal);

  // ---- presets
  document.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = window.PRESETS[btn.dataset.preset];
      Object.entries(p).forEach(([k, v]) => {
        if (typeof v === 'number') {
          const box = document.getElementById(k);
          box.value = v;
          const range = form.querySelector(`input[data-sync="${k}"]`);
          if (range) range.value = v;
        } else {
          setRadio(k, v);
        }
      });
      if (auto) auto.checked = false;   // keep the preset's own TotalCharges
      applyLocks();
    });
  });

  form.addEventListener('change', (e) => { if (e.target.type === 'radio') applyLocks(); });
  applyLocks();
})();
