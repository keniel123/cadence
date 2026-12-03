(() => {
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.querySelectorAll('[data-comparison]').forEach(card => {
    const stage = card.querySelector('.comparison-stage');
    const output = card.querySelector('.comparison-output');
    const input = card.querySelector('.comparison-input video');
    const slider = card.querySelector('.comparison-slider');
    const toggle = card.querySelector('.comparison-toggle');
    const status = card.querySelector('.comparison-status');
    const videos = [output, input];
    const name = card.querySelector('figcaption span').textContent.replace('Sign-language sequence ', '');
    let manuallyPaused = false;
    let visible = false;
    let starting = false;
    slider.addEventListener('input', () => {
      stage.style.setProperty('--split', `${slider.value}%`);
      slider.setAttribute('aria-valuetext', `${slider.value}% input, ${100 - slider.value}% CADENCE overlay`);
    });
    const updateButton = () => {
      toggle.textContent = output.paused ? 'Play' : 'Pause';
      toggle.setAttribute('aria-label', `${output.paused ? 'Play' : 'Pause'} sequence ${name}`);
    };
    const pause = () => { videos.forEach(video => video.pause()); updateButton(); };
    const play = async () => {
      if (starting) return;
      starting = true;
      try {
        if (Math.abs(input.currentTime - output.currentTime) > 0.08) input.currentTime = output.currentTime;
        await Promise.all(videos.map(video => video.play()));
      } catch (error) {
        pause();
        if (videos.some(video => video.error)) status.hidden = false;
      } finally { starting = false; updateButton(); }
    };
    toggle.addEventListener('click', () => {
      manuallyPaused = !output.paused;
      if (output.paused) play(); else pause();
    });
    videos.forEach(video => {
      video.addEventListener('error', () => { status.hidden = false; pause(); });
    });
    output.addEventListener('timeupdate', () => {
      if (input.readyState >= 2 && Math.abs(input.currentTime - output.currentTime) > 0.08) input.currentTime = output.currentTime;
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) pause(); else if (visible && !manuallyPaused && !reducedMotion) play();
    });
    const observer = new IntersectionObserver(entries => {
      visible = entries[0].isIntersecting;
      if (visible && !manuallyPaused && !reducedMotion && !document.hidden) play(); else if (!visible) pause();
    }, { threshold: 0.25 });
    observer.observe(card);
  });
})();
