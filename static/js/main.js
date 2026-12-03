// Copy the paper citation.
(function () {
  // BibTeX copy
  document.querySelectorAll('button.copy').forEach(b => {
    b.addEventListener('click', async () => {
      const text = document.getElementById(b.dataset.target).textContent;
      try { await navigator.clipboard.writeText(text); b.textContent = 'Copied'; }
      catch (e) { b.textContent = 'Select & copy'; }
      setTimeout(() => { b.textContent = 'Copy'; }, 1600);
    });
  });
})();
