/**
 * A drop-down that looks like the rest of the app (a native <select>'s list is drawn by the system and can't be
 * styled): a button that opens a list, used with the mouse or the keyboard as a <select> is.
 */
export interface Choice {
  readonly id: string;
  readonly label: string;
}

const icon = (cls: string, path: string) =>
  `<svg class="${cls}" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${path}"/></svg>`;

export function dropdown(name: string, choices: readonly Choice[], selected: string, onPick: (id: string) => void): HTMLElement {
  const root = document.createElement('div');
  root.className = 'dropdown';
  const current = choices.find((c) => c.id === selected)!;

  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'dropdown__button';
  btn.setAttribute('aria-haspopup', 'listbox');
  btn.setAttribute('aria-expanded', 'false');
  btn.setAttribute('aria-label', `${name}: ${current.label}`);
  btn.innerHTML = `<span>${current.label}</span>${icon('dropdown__chevron', 'm6 9 6 6 6-6')}`;

  const list = document.createElement('ul');
  list.className = 'dropdown__list';
  list.setAttribute('role', 'listbox');
  list.setAttribute('aria-label', name);
  list.tabIndex = -1;
  list.hidden = true;
  const items = choices.map((c) => {
    const li = document.createElement('li');
    li.id = `dropdown-${name}-${c.id}`;
    li.className = 'dropdown__option';
    li.setAttribute('role', 'option');
    li.setAttribute('aria-selected', String(c.id === selected));
    li.innerHTML = `<span>${c.label}</span>${icon('dropdown__tick', 'M20 6 9 17l-5-5')}`;
    list.append(li);
    return li;
  });

  /** The option the pointer or the arrow keys are on. */
  let active = 0;
  const setActive = (i: number) => {
    active = (i + items.length) % items.length;
    items.forEach((li, k) => li.classList.toggle('is-active', k === active));
    list.setAttribute('aria-activedescendant', items[active].id);
  };
  const open = () => {
    list.hidden = false;
    btn.setAttribute('aria-expanded', 'true');
    setActive(choices.indexOf(current));
    list.focus();
  };
  const close = () => {
    list.hidden = true;
    btn.setAttribute('aria-expanded', 'false');
  };
  const pick = (i: number) => {
    close();
    btn.focus();
    if (choices[i].id !== selected) onPick(choices[i].id);
  };

  // Pressing on the button or the list leaves the focus where it is, so that "focus left" means "clicked elsewhere".
  for (const el of [btn, list]) el.addEventListener('mousedown', (e) => e.preventDefault());
  btn.addEventListener('click', () => (list.hidden ? open() : close()));
  list.addEventListener('focusout', close);
  items.forEach((li, i) => {
    li.addEventListener('pointermove', () => setActive(i));
    li.addEventListener('click', () => pick(i));
  });
  // The keys used here go no further: the app's own shortcuts (Space, the arrows) must not act too.
  root.addEventListener('keydown', (e) => {
    const k = e.key;
    if (list.hidden) {
      if (k === 'ArrowDown' || k === 'ArrowUp') open();
      else if (k !== 'Enter' && k !== ' ') return;
      // (Enter and Space press the button themselves.)
      else return e.stopPropagation();
    } else if (k === 'ArrowDown') setActive(active + 1);
    else if (k === 'ArrowUp') setActive(active - 1);
    else if (k === 'Home') setActive(0);
    else if (k === 'End') setActive(items.length - 1);
    else if (k === 'Enter' || k === ' ') pick(active);
    else if (k === 'Escape') {
      close();
      btn.focus();
    } else {
      if (k === 'Tab') btn.focus(); // Tab moves on from the button
      return;
    }
    e.preventDefault();
    e.stopPropagation();
  });

  root.append(btn, list);
  return root;
}
