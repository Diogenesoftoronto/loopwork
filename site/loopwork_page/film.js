(() => {
  'use strict';
  const page = document.querySelector('.lw');
  const filters = page.querySelector('.lw-filters');
  const rows = [...page.querySelectorAll('tbody[data-run]')];
  const report = page.querySelector('#lw-status');
  function compare() {
    const fields = new FormData(filters);
    const key = ['game', 'host', 'passes'].map(k => fields.get(k)).join('-');
    for (const group of rows) {
      group.hidden = group.dataset.run !== key;
      if (!group.hidden) {
        const scores = [...group.rows].map(row => {
          const [model, ...values] = row.cells;
          return model.textContent + ', ' + values.map(cell => (
            (cell.dataset.label || '') + ' ' + cell.textContent.trim()
          )).join(', ');
        });
        report.textContent = [group.getAttribute('aria-label'), ...scores].join('. ');
      }
    }
  }
  filters.addEventListener('change', compare);
  filters.hidden = false;
  compare();

  const screen = page.querySelector('#film');
  const player = screen.querySelector('video');
  const cover = screen.querySelector('.lw-play');
  const picker = screen.querySelector('select');
  const notice = screen.querySelector('.lw-error');
  const transcript = page.querySelector('#transcript');
  const stills = [...page.querySelectorAll('.lw-still')];
  const starts = [...picker.options].slice(1).map(o => Number(o.value));
  let active = -1;
  function sync() {
    const index = starts.findLastIndex(start => start <= player.currentTime + 0.001) + 1;
    if (index === active) return;
    active = index;
    picker.selectedIndex = index;
    for (const tile of stills) {
      if (Number(tile.dataset.chapter) === index) tile.setAttribute('aria-current', 'true');
      else tile.removeAttribute('aria-current');
    }
  }

  function showPlayer() {
    cover.hidden = true;
    player.controls = true;
    notice.hidden = true;
  }

  function seek(index, play) {
    if (!Number.isInteger(index) || index < 1 || index > starts.length) return;
    showPlayer();
    player.preload = 'metadata';
    player.currentTime = starts[index - 1];
    if (play) player.play().catch(e => {
      if (e.name !== 'AbortError') notice.hidden = false;
    });
    picker.selectedIndex = index;
    screen.scrollIntoView({ block: 'nearest' });
    player.focus({ preventScroll: true });
  }

  function go(index) {
    history.replaceState(null, '', '#film-' + String(index).padStart(2, '0'));
    seek(index, true);
  }

  function fromHash() {
    const chapter = /^#film-(\d{1,2})$/.exec(location.hash);
    if (chapter) seek(Number(chapter[1]), false);
    if (location.hash === '#transcript') transcript.open = true;
  }

  page.addEventListener('click', event => {
    const link = event.target.closest('a[data-chapter]');
    if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button) return;
    event.preventDefault();
    go(Number(link.dataset.chapter));
  });
  picker.addEventListener('change', () => go(picker.selectedIndex));
  cover.addEventListener('click', () => go(1));
  player.addEventListener('play', showPlayer);
  player.addEventListener('error', () => {
    showPlayer();
    notice.hidden = false;
  });
  for (const name of ['timeupdate', 'seeked', 'loadedmetadata']) player.addEventListener(name, sync);
  window.addEventListener('hashchange', fromHash);
  for (const link of page.querySelectorAll('a[href="#transcript"]')) {
    link.addEventListener('click', () => { transcript.open = true; });
  }
  picker.options[0].disabled = true;
  picker.parentElement.hidden = false;
  if (player.paused && !player.currentTime && !player.error) {
    player.controls = false;
    cover.hidden = false;
  }
  fromHash();
})();
