import { App } from './app';
import { CheckScreen } from './check';
import { PhotosScreen } from './photos';
import { curvy } from './puzzles/curvy';
import { maltese } from './puzzles/maltese';
import { megaminx } from './puzzles/megaminx';
import { tangram } from './puzzles/tangram';
import { SolveScreen } from './solve';
import './style.css';

// Light / dark theme (index.html sets the saved one before the first paint).
const themeBtn = document.getElementById('theme-toggle')!;
themeBtn.addEventListener('click', () => {
  const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  const apply = () => {
    document.documentElement.dataset.theme = t;
  };
  localStorage.setItem('theme-choice', t);
  // Fade the whole page from one theme to the other (style.css sets how long); older browsers just switch.
  if (document.startViewTransition) document.startViewTransition(apply);
  else apply();
});

const app = new App([maltese, tangram, curvy, megaminx], { photos: new PhotosScreen(), check: new CheckScreen(), solve: new SolveScreen() });
app.go('photos');
void app.checkFiles();
setInterval(() => void app.refreshHealth(), 15000);
